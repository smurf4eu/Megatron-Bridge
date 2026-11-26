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

"""Prompt parity for the native video path: vLLM's expansion vs the repo processor, exact.

For each clip, frames and timestamps come from the training sampler
(``MoonViTVideoProcessor.decode_video_bytes``), built with ``training_video_policy`` exactly as
the eval wrapper builds them. The same chat prompt then goes through

* the repository's ``EuroVLProcessor.__call__`` (what training fed the model), and
* the plugin's vLLM multimodal processor (what serving feeds it),

and the prompt ids, ``pixel_values_videos`` (in the served dtype, which is also the dtype the
training loader stores) and ``video_grid_thw`` must be identical. CPU only;
no weights are loaded, so a model dir needs only its config, tokenizer and preprocessor files.

Usage::

    python -m vllm_euro_vl.video_prompt_parity --model-dir <assembled dir> --clips a.mp4 b.mp4 ...
"""

import argparse
import logging
import sys

import numpy as np
import torch


logger = logging.getLogger(__name__)


def _prompt(tokenizer, question: str) -> str:
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": question}]}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def main() -> int:
    """Run the parity check over every clip; exit non-zero on the first mismatch."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--question", default="What happens in this video? Answer with the option's letter.")
    parser.add_argument("--eval-max-frames", type=int, default=None, help="test-time frame override (hf_overrides)")
    parser.add_argument("--eval-fps", type=float, default=None, help="test-time fps override (hf_overrides)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from vllm_euro_vl import register

    register()
    from vllm.config import ModelConfig
    from vllm.multimodal import MULTIMODAL_REGISTRY

    from vllm_euro_vl.modeling import processor_class_for
    from vllm_euro_vl.video_policy import decode_clip, training_video_policy

    overrides = {}
    if args.eval_max_frames is not None:
        overrides["eval_video_max_frames"] = args.eval_max_frames
    if args.eval_fps is not None:
        overrides["eval_video_fps"] = args.eval_fps
    model_config = ModelConfig(
        model=args.model_dir, limit_mm_per_prompt={"image": 0, "video": 1}, hf_overrides=overrides
    )
    hf_config = model_config.hf_config
    for key, value in overrides.items():
        if getattr(hf_config, key, None) != value:
            raise RuntimeError(f"hf_overrides did not reach the served config: {key}")
    vllm_processor = MULTIMODAL_REGISTRY.create_processor(model_config)
    policy = training_video_policy(hf_config)
    repo_processor = processor_class_for(hf_config).from_pretrained(args.model_dir, **policy)
    vp = repo_processor.video_processor
    logger.info(
        "video_pool=%s policy=%s merge=%s total_pixels=%d min_pixels=%d max_frames=%d",
        hf_config.video_pool,
        policy,
        vp.merge_kernel_size,
        vp.total_pixels,
        vp.min_pixels,
        vp.max_frames,
    )

    prompt = _prompt(repo_processor.tokenizer, args.question)
    failures = 0
    for clip in args.clips:
        # The repo processor gets PIL frames, as the training loader passes them; vLLM gets the
        # [T, H, W, 3] array the eval backend sends.
        with open(clip, "rb") as handle:
            frames, timestamps = vp.decode_video_bytes(handle.read())
        array, array_ts = decode_clip(repo_processor, clip)
        if array_ts != timestamps or not np.array_equal(array, np.stack([np.asarray(f) for f in frames])):
            raise RuntimeError(f"{clip}: decode_clip is not the training sampler")

        ref = repo_processor(text=prompt, videos=[frames], video_metadata=[{"timestamps": timestamps}])
        ref_ids = ref["input_ids"][0].tolist()

        mm_items = vllm_processor.info.parse_mm_data({"video": (array, {"timestamps": timestamps})})
        out = vllm_processor(prompt, mm_items)
        item = out["mm_kwargs"]["video"][0]
        ids = list(out["prompt_token_ids"])

        # vLLM casts pixels to the model dtype (bf16), and so did training: the energon loader
        # stores pixels in params_dtype (EuroVLTaskEncoder pixel_dtype). Compare in that dtype.
        pixels = item["pixel_values_videos"].data
        checks = {
            "ids": ids == ref_ids,
            "video_grid_thw": torch.equal(item["video_grid_thw"].data.reshape(-1), ref["video_grid_thw"].reshape(-1)),
            "pixel_values_videos": torch.equal(pixels, ref["pixel_values_videos"].to(pixels.dtype)),
        }
        placeholder = out["mm_placeholders"]["video"][0]
        num_embeds = int(placeholder.is_embed.sum()) if placeholder.is_embed is not None else placeholder.length
        t, h, w = (int(x) for x in ref["video_grid_thw"][0])
        merge = int(vp.merge_kernel_size[0])
        checks["embed_count"] = num_embeds == t * (h // merge) * (w // merge)
        checks["video_tokens"] = ref_ids.count(hf_config.video_token_id) == num_embeds

        ok = all(checks.values())
        failures += not ok
        logger.info(
            "%s %s frames=%d grid=%s prompt_len=%d video_tokens=%d ts=[%.1f..%.1f] %s",
            "PASS" if ok else "FAIL",
            clip.rsplit("/", 1)[-1],
            len(frames),
            tuple(int(x) for x in ref["video_grid_thw"][0]),
            len(ref_ids),
            num_embeds,
            timestamps[0],
            timestamps[-1],
            "" if ok else {k: v for k, v in checks.items() if not v},
        )
        if not checks["ids"]:
            first = next((i for i, (a, b) in enumerate(zip(ids, ref_ids)) if a != b), min(len(ids), len(ref_ids)))
            logger.info(
                "  first id mismatch at %d: vllm=%s repo=%s", first, ids[first : first + 8], ref_ids[first : first + 8]
            )

    logger.info("%d/%d clips identical", len(args.clips) - failures, len(args.clips))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
