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

"""``qwen3vl_video``: Qwen3-VL video benchmarks in the model's own release-time video format.

Builds on lmms-eval's ``vllm_generate`` (real video + frame metadata, so Qwen3-VL's processor writes
its own per-temporal-patch ``<t seconds>`` markers), with three fixes against the official Qwen3-VL
pipeline (QwenLM/Qwen3-VL README, transformers 4.57 ``processing_qwen3_vl.py``):

* ``qwen_vl_utils.fetch_video(..., image_patch_size=16)``. Its default 14 is Qwen2.5-VL's, so frames
  were resized onto a 28-px grid and then again onto Qwen3-VL's 32-px grid.
* ``do_resize=False`` for the processor: qwen-vl-utils already sized the frames, and the processor's
  own clip budget would otherwise shrink them a second time. The clip budget is set once, by
  ``total_pixels`` (visual tokens x 32 x 32).
* The chat template's ``<|vision_start|><|video_pad|><|vision_end|>`` becomes a bare ``<|video_pad|>``.
  The release processor replaced that whole triplet with the per-patch
  ``<t seconds><|vision_start|>...<|vision_end|>`` sequence; transformers >= 5.10 (and vLLM, which
  follows it) expand only the pad token and keep the outer pair, two tokens training never had.

Video-only: a request carrying images raises, since image prompts are not what this backend checks.
"""

import logging
from typing import Tuple

from lmms_eval.api.instance import Instance
from lmms_eval.models.chat.vllm_generate import VLLMGenerate, fetch_video
from lmms_eval.protocol import ChatMessages


logger = logging.getLogger(__name__)

_TEMPLATE_VIDEO = "<|vision_start|><|video_pad|><|vision_end|>"
_BARE_VIDEO = "<|video_pad|>"
_QWEN3_VL_PATCH = 16


def build_video_inputs(processor, messages: list, videos: list, video_kwargs: dict) -> tuple[dict, list]:
    """vLLM inputs for a video-only chat: frames sampled and sized once, release-time placeholders.

    Args:
        processor: Qwen3-VL HF processor (chat template + tokenizer).
        messages: HF-style chat messages whose video entries are ``videos``, in order.
        videos: video paths, as ``ChatMessages.extract_media`` returns them.
        video_kwargs: ``qwen_vl_utils.fetch_video`` sampling/budget arguments.

    Returns:
        ``(vllm_inputs, frames)``: the ``LLM.generate`` input dict and the sampled frame tensors.
    """
    frames, metadata, sample_fps = [], [], None
    for video in videos:
        (clip, meta), sample_fps = fetch_video(
            {"type": "video", "video": video, **video_kwargs},
            image_patch_size=_QWEN3_VL_PATCH,
            return_video_metadata=True,
            return_video_sample_fps=True,
        )
        frames.append(clip)
        metadata.append(meta)
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if prompt.count(_TEMPLATE_VIDEO) != len(videos):
        raise ValueError(
            f"{len(videos)} video(s) but {prompt.count(_TEMPLATE_VIDEO)} video placeholders in the prompt"
        )
    inputs = {"prompt": prompt.replace(_TEMPLATE_VIDEO, _BARE_VIDEO), "multi_modal_data": {}}
    if videos:
        inputs["multi_modal_data"]["video"] = list(zip(frames, metadata))
        inputs["mm_processor_kwargs"] = {"fps": sample_fps, "do_sample_frames": False, "do_resize": False}
    return inputs, frames


class Qwen3VLVideo(VLLMGenerate):
    """``vllm_generate`` with Qwen3-VL's release-time video prompt, patch grid and single resize."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._logged_prompt = False

    def make_one_request(self, request: Instance) -> Tuple[dict, dict]:
        """vLLM inputs and sampling params for one request (parent's, with the three fixes)."""
        ctx, doc_to_messages, gen_kwargs, doc_id, task, split = request.arguments
        chat_messages = ChatMessages(messages=doc_to_messages(self.task_dict[task][split][doc_id]))
        gen = dict(gen_kwargs or {})
        gen["max_new_tokens"] = self._select_max_new_tokens(gen.get("max_new_tokens"))
        gen.setdefault("temperature", 0)
        gen.setdefault("top_p", 0.95)
        params = self._build_sampling_params_dict(gen)

        video_kwargs = self._video_kwargs()
        messages = chat_messages.to_hf_messages(video_kwargs=video_kwargs)
        images, videos, _ = chat_messages.extract_media()
        if images:
            raise ValueError(f"qwen3vl_video is video-only; {task} doc {doc_id} has {len(images)} image(s)")

        inputs, frames = build_video_inputs(self.processor, messages, videos, video_kwargs)
        if not self._logged_prompt:
            self._logged_prompt = True
            shapes = [tuple(f.shape) for f in frames]
            logger.warning(
                "qwen3vl_video first prompt (%s): frames %s, kwargs %s: %r",
                task,
                shapes,
                video_kwargs,
                inputs["prompt"][:300],
            )
        return inputs, params
