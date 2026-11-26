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

"""Load EuroVL in vLLM through the plugin and caption one image.

This is the first gate: it proves the engine can build the model, load the exported weights,
expand ``<image>`` into the right number of placeholders and decode. Numerical agreement with
the HF export is a separate, stricter check -- a fluent caption here does NOT prove the model
is right, because chunked-vs-interleaved M-RoPE still produces fluent text.

``--dump_topk`` writes the first decode step's top-k token ids and logprobs so the comparison
against the HF export can be made offline, without holding both models in memory at once.

``--video`` sends one prompt per clip through the plugin's native video path, with frames and
timestamps from the training sampler (``video_policy.decode_clip``); ``--dump_topk`` is then a
directory, one ``<clip stem>.json`` per clip, matching ``dump_hf_topk.py --video``.
"""

import argparse
import json
import os
import sys

from PIL import Image


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from vllm_euro_vl import register  # noqa: E402


def main() -> None:
    """Build the engine, generate one caption, optionally dump first-step top-k logprobs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    media = parser.add_mutually_exclusive_group(required=True)
    media.add_argument("--image", nargs="+", help="one or more images, all in one prompt")
    media.add_argument("--video", nargs="+", help="clips, one prompt each; --dump_topk is then a directory")
    parser.add_argument("--prompt", default=None, help="default: 'Describe this image/video in detail.'")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--dump_topk", default=None)
    parser.add_argument("--max_model_len", type=int, default=16384)
    parser.add_argument(
        "--max_num_seqs",
        type=int,
        default=None,
        help="Cap concurrent requests (1 = one video per encoder call, for the batched-vs-solo boundary test)",
    )
    parser.add_argument(
        "--engine_multiproc",
        action="store_true",
        help="Keep vLLM's separate EngineCore process (needs the plugin installed as an entry point)",
    )
    args = parser.parse_args()

    # Once this package is pip-installed its `vllm.general_plugins` entry point is loaded by
    # every vLLM process, including EngineCore, so multiprocessing works and forcing it off
    # would needlessly cost throughput. Detect rather than assume.
    from importlib.metadata import entry_points

    plugin_installed = any(ep.name == "euro_vl" for ep in entry_points(group="vllm.general_plugins"))
    print(f"plugin entry point installed: {plugin_installed}")

    if not (args.engine_multiproc or plugin_installed):
        # vLLM v1 runs EngineCore in its own process, and `ModelRegistry.register_model` only
        # affects the process that calls it -- EngineCore starts clean and reports the
        # architecture as unsupported. vLLM's answer is the `vllm.general_plugins` entry point
        # group, which every process loads, but that needs an installed distribution. Until this
        # package is installed, run EngineCore in-process so the registration above applies.
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    register()

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        **({"max_num_seqs": args.max_num_seqs} if args.max_num_seqs else {}),
        limit_mm_per_prompt={"image": max(4, len(args.image or [])), "video": 1},
        gpu_memory_utilization=0.85,
        enforce_eager=True,
        trust_remote_code=True,
    )

    # The image marker differs per family (EuroLLM "<image>" vs Qwen3 "<|image_pad|>"), so take
    # it from the backbone rather than hardcoding one and silently testing the wrong token.
    from transformers import AutoConfig

    from vllm_euro_vl.modeling import processor_class_for

    config = AutoConfig.from_pretrained(args.model)
    if args.video:
        _generate_videos(args, llm, config)
        return
    args.prompt = args.prompt or "Describe this image in detail."
    image_token = processor_class_for(config).image_token
    print(f"image marker: {image_token!r}")
    # One vision block per image, exactly as the chat template emits for multi-image documents.
    blocks = "".join(f"<|vision_start|>{image_token}<|vision_end|>" for _ in args.image)
    prompt = f"<|im_start|>user\n{blocks}{args.prompt}<|im_end|>\n<|im_start|>assistant\n"
    images = [Image.open(path).convert("RGB") for path in args.image]
    print(f"images: {[im.size for im in images]}")

    # Greedy, so the comparison against HF is deterministic.
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, logprobs=args.topk)
    out = llm.generate(
        {"prompt": prompt, "multi_modal_data": {"image": images if len(images) > 1 else images[0]}},
        sampling_params=sampling,
    )[0]

    completion = out.outputs[0]
    print("=== VLLM CAPTION ===")
    print(completion.text.strip())
    print("=== END CAPTION ===")
    print(f"prompt_tokens={len(out.prompt_token_ids)} generated_tokens={len(completion.token_ids)}")

    if args.dump_topk:
        with open(args.dump_topk, "w", encoding="utf-8") as handle:
            json.dump(_topk_payload(out), handle, indent=2)
        print(f"wrote {args.dump_topk}")


def _topk_payload(out) -> dict:
    """Prompt ids, first-step top-k logprobs and the greedy continuation of one request."""
    completion = out.outputs[0]
    ranked = sorted(completion.logprobs[0].items(), key=lambda kv: kv[1].rank)
    return {
        "prompt_token_ids": list(out.prompt_token_ids),
        "first_step_topk": [
            {"token_id": int(tid), "logprob": float(lp.logprob), "rank": int(lp.rank)} for tid, lp in ranked
        ],
        "generated_token_ids": list(completion.token_ids),
        "text": completion.text,
    }


def _generate_videos(args, llm, config) -> None:
    """One greedy request per clip through the native video path; optional per-clip top-k dumps."""
    from vllm import SamplingParams

    from vllm_euro_vl.modeling import processor_class_for
    from vllm_euro_vl.video_policy import decode_clip, training_video_policy

    processor_cls = processor_class_for(config)
    processor = processor_cls.from_pretrained(args.model, **training_video_policy(config))
    question = args.prompt or "Describe this video in detail."
    # Byte-identical to dump_hf_topk.py --video.
    block = f"<|vision_start|>{processor_cls.video_token}<|vision_end|>"
    prompt = f"<|im_start|>user\n{block}{question}<|im_end|>\n<|im_start|>assistant\n"
    requests = []
    for clip in args.video:
        frames, timestamps = decode_clip(processor, clip)
        requests.append({"prompt": prompt, "multi_modal_data": {"video": (frames, {"timestamps": timestamps})}})
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, logprobs=args.topk)
    outputs = llm.generate(requests, sampling_params=sampling)
    if args.dump_topk:
        os.makedirs(args.dump_topk, exist_ok=True)
    for clip, out in zip(args.video, outputs):
        name = os.path.splitext(os.path.basename(clip))[0]
        print(f"=== {name}: prompt_tokens={len(out.prompt_token_ids)} === {out.outputs[0].text.strip()[:300]!r}")
        if args.dump_topk:
            with open(os.path.join(args.dump_topk, name + ".json"), "w", encoding="utf-8") as handle:
                json.dump(_topk_payload(out), handle, indent=2)


if __name__ == "__main__":
    main()
