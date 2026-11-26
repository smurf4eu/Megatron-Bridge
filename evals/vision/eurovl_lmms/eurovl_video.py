# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""lmms-eval model ``eurovl_video``: EuroVL through the vLLM plugin's native ``video`` modality.

The stock ``vllm`` chat backend sends a video as qwen-vl-utils frames, i.e. as images, with
lmms-eval's frame policy. This backend instead feeds each clip the way training did:

* frames and timestamps come from the training sampler, ``MoonViTVideoProcessor.decode_video_bytes``
  (fps 1, 2-64 frames, uniform target times, keyframe seeks), built with the checkpoint's
  ``training_video_policy`` -- so a CornerAttentionPool arm samples with its 378 px floor and
  3x3 budget, and a stock arm with the 2x2 defaults;
* the prompt is the checkpoint's own chat template with one ``<|vision_start|><video><|vision_end|>``
  block, which the plugin expands into the training's per-frame ``<t seconds>`` blocks;
* the request goes to ``LLM.generate`` as ``{"video": (frames, {"timestamps": [...]})}``.

No frame-policy knob is accepted (``fps``, ``nframes``, ``max_frame_num``, ...): a run either
follows the training policy or it is not this backend. The one exception is an explicit test-time
frame experiment, ``test_time_max_frames`` / ``test_time_fps`` / ``test_time_seq_length``: forwarded to vLLM as ``hf_overrides``
(``eval_video_max_frames`` / ``eval_video_fps``) so the server and this sampler agree, with the pixel
budget scaled to keep each frame at its training size (``video_policy.training_video_policy``). Only single-video, text+video tasks are
supported; anything else raises rather than being silently reshaped. The frames-as-images path
(``--model vllm``) is unchanged.

Select it with ``--model eurovl_video``; it is registered by the ``vllm-euro-vl`` distribution
(``pip install -e evals/vision``).
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

from lmms_eval.api.instance import GenerationResult, Instance
from lmms_eval.models.chat.vllm import VLLM as VLLMChat
from lmms_eval.models.chat.vllm import WORKERS
from lmms_eval.protocol import ChatMessages
from loguru import logger as eval_logger
from tqdm import tqdm
from vllm_euro_vl.video_policy import decode_clip, training_video_policy


# Frame-policy arguments of the stock backends. Any of them here would mean the run does not
# follow the training policy, so they are refused instead of ignored.
_FRAME_POLICY_ARGS = ("fps", "nframes", "max_frame_num", "total_pixels", "min_frames", "max_pixels", "is_qwen3_vl")

# Same policy and knobs as evals/vision/sitecustomize (which only covers qwen-vl-utils): a GPFS open
# under several concurrent shards can fail transiently, and one such failure ends the whole lmms-eval
# process. Job 2487958 lost a 10-subtask MVBench shard to a FileNotFoundError on a clip that exists.
_READ_ATTEMPTS = int(os.environ.get("EUROVL_VIDEO_READ_ATTEMPTS", "4"))
_READ_BACKOFF = float(os.environ.get("EUROVL_VIDEO_READ_BACKOFF", "1.5"))


def _decode_with_retry(processor, path: str):
    """``decode_clip`` with backoff on OSError; the last failure is re-raised unchanged."""
    for attempt in range(1, _READ_ATTEMPTS + 1):
        try:
            return decode_clip(processor, path)
        except OSError as exc:
            if attempt == _READ_ATTEMPTS:
                raise
            delay = _READ_BACKOFF * attempt
            eval_logger.warning(
                f"eurovl_video: reading {path} failed (attempt {attempt}/{_READ_ATTEMPTS}), retrying in {delay:.1f}s: {exc}"
            )
            time.sleep(delay)


class EuroVLVideo(VLLMChat):
    """vLLM chat backend whose videos go through EuroVL's native, training-matched video path."""

    is_simple = False

    def __init__(
        self,
        model: str,
        test_time_max_frames: int | None = None,
        test_time_fps: float | None = None,
        test_time_seq_length: int | None = None,
        **kwargs,
    ) -> None:
        refused = sorted(set(kwargs) & set(_FRAME_POLICY_ARGS))
        if refused:
            raise ValueError(f"eurovl_video follows the checkpoint's training video policy; drop {refused}")
        overrides = {}
        if test_time_max_frames is not None:
            overrides["eval_video_max_frames"] = int(test_time_max_frames)
        if test_time_fps is not None:
            overrides["eval_video_fps"] = float(test_time_fps)
        if test_time_seq_length is not None:
            overrides["eval_video_seq_length"] = int(test_time_seq_length)
        if overrides:
            if "hf_overrides" in kwargs:
                raise ValueError("pass test_time_* or hf_overrides, not both")
            kwargs["hf_overrides"] = overrides
        # One video per prompt is all the plugin serves, and no image: these are video tasks.
        kwargs.setdefault("limit_mm_per_prompt", {"image": 0, "video": 1})
        super().__init__(model=model, **kwargs)

        from transformers import AutoConfig
        from vllm_euro_vl import register

        register()
        from vllm_euro_vl.modeling import processor_class_for

        config = AutoConfig.from_pretrained(model)
        for key, value in overrides.items():
            setattr(config, key, value)
        policy = training_video_policy(config)
        self._processor = processor_class_for(config).from_pretrained(model, **policy)
        vp = self._processor.video_processor
        if overrides:
            eval_logger.warning(f"eurovl_video: TEST-TIME frame override {overrides} (not the training policy)")
        eval_logger.info(
            f"eurovl_video: video_pool={getattr(config, 'video_pool', None)} policy={policy} "
            f"merge={vp.merge_kernel_size} total_pixels={vp.total_pixels} min_pixels={vp.min_pixels} "
            f"frames=[{vp.min_frames},{vp.max_frames}] fps={vp.fps}"
        )

    def make_one_request(self, request: Instance) -> tuple[dict, dict]:
        """Build one ``LLM.generate`` prompt (chat-templated text + the decoded clip) and its sampling params."""
        _, doc_to_messages, gen_kwargs, doc_id, task, split = request.arguments
        chat = ChatMessages(messages=doc_to_messages(self.task_dict[task][split][doc_id]))

        messages, videos = [], []
        for message in chat.messages:
            content = []
            for part in message.content:
                if part.type == "text":
                    content.append({"type": "text", "text": part.text})
                elif part.type == "video":
                    if part.start_time is not None or part.end_time is not None:
                        raise ValueError(f"{task}/{doc_id}: video segments are not supported by eurovl_video")
                    if not isinstance(part.url, str):
                        raise ValueError(f"{task}/{doc_id}: expected a video file path, got {type(part.url).__name__}")
                    content.append({"type": "video"})
                    videos.append(part.url)
                else:
                    raise ValueError(f"{task}/{doc_id}: eurovl_video serves text+video only, got a {part.type!r} part")
            messages.append({"role": message.role, "content": content})
        if len(videos) != 1:
            raise ValueError(f"{task}/{doc_id}: expected exactly one video, got {len(videos)}")

        prompt = self._processor.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, chat_template=self.chat_template
        )
        frames, timestamps = _decode_with_retry(self._processor, videos[0])

        gen = dict(gen_kwargs or {})
        gen["max_new_tokens"] = self._select_max_new_tokens(gen.get("max_new_tokens"))
        gen.setdefault("temperature", 0)
        gen.setdefault("top_p", 0.95)
        inputs = {"prompt": prompt, "multi_modal_data": {"video": (frames, {"timestamps": timestamps})}}
        return inputs, self._build_sampling_params_dict(gen)

    def generate_until(self, requests) -> List[GenerationResult]:
        """Decode a batch of clips in threads, then generate the batch in one ``LLM.generate`` call."""
        from vllm import SamplingParams

        results: list[GenerationResult] = []
        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
        batch_size = self.batch_size_per_gpu
        elapsed = 0.0
        for start in range(0, len(requests), batch_size):
            batch = requests[start : start + batch_size]
            with ThreadPoolExecutor(max_workers=WORKERS) as executor:
                built = list(executor.map(self.make_one_request, batch))

            def _run(items: list[tuple[dict, dict]]) -> list[str]:
                outputs = self.client.generate(
                    [inputs for inputs, _ in items],
                    sampling_params=[SamplingParams(**params) for _, params in items],
                    use_tqdm=False,
                )
                return [output.outputs[0].text for output in outputs]

            tic = time.time()
            texts = self._run_tp_synced(built, _run)
            elapsed += time.time() - tic
            if len(texts) != len(batch):
                raise RuntimeError(f"got {len(texts)} outputs for {len(batch)} requests")
            results.extend(GenerationResult(text=text, token_counts=None) for text in texts)
            pbar.update(len(batch))
        pbar.close()
        eval_logger.info(f"eurovl_video: {len(requests)} requests, {elapsed:.0f} s in generate")
        return results

    def generate_until_multi_round(self, requests) -> Optional[list]:
        """Not supported: the core video tasks are single-turn."""
        raise NotImplementedError("eurovl_video is single-turn")
