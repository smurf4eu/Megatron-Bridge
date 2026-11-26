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

"""Dump the HF export's first-step top-k logprobs, as the reference leg of the parity chain.

Must run inside the apptainer image: EuroVL's HF model imports the in-repo MoonViT, which
hard-requires Flash Attention 2, and only the container has it. vLLM does not -- it brings its
own tower -- so the two legs are dumped separately and compared offline.

Logprobs, not logits: vLLM only exposes ``log_softmax`` values, so the reference is put on the
same footing rather than comparing against raw logits it cannot produce.

``--video`` dumps one prompt per clip instead, with frames and timestamps from the training
sampler (``video_policy.decode_clip``), into ``--out`` as a directory (``<clip stem>.json``).
``smoke_generate.py --video`` writes the vLLM leg under the same names.
"""

import argparse
import json
import os
import sys

import torch
from PIL import Image


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from vllm_euro_vl import _repo  # noqa: E402
from vllm_euro_vl.video_policy import decode_clip, training_video_policy  # noqa: E402


def _first_step_topk(model, inputs: dict, topk: int) -> list[dict]:
    """Top-k logprobs of the next token after the prompt."""
    with torch.no_grad():
        out = model(**{k: v.cuda() for k, v in inputs.items()})
    logprobs = torch.log_softmax(out.logits[0, -1, :].float().cpu(), dim=-1)
    values, indices = torch.topk(logprobs, topk)
    return [
        {"token_id": int(i), "logprob": float(v), "rank": rank + 1}
        for rank, (i, v) in enumerate(zip(indices.tolist(), values.tolist()))
    ]


def main() -> None:
    """Run one forward pass over the prompt and dump first-step top-k logprobs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export_dir", required=True, help="HF export (weights + config)")
    parser.add_argument("--processor_dir", required=True, help="assembled dir (tokenizer + processor)")
    media = parser.add_mutually_exclusive_group(required=True)
    media.add_argument("--image", nargs="+", help="one or more images, all in one prompt")
    media.add_argument("--video", nargs="+", help="clips, one prompt each; --out is then a directory")
    parser.add_argument("--prompt", default=None, help="default: 'Describe this image/video in detail.'")
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--generate",
        type=int,
        default=0,
        help="Also greedily decode this many tokens (KV-cached) for the multi-step decode check",
    )
    args = parser.parse_args()

    hf_module = _repo.load_module("modeling_euro_vl_hf")

    # Same backbone dispatch as the plugin: the Qwen3 family uses different vision markers.
    config_module = _repo.load_module("configuration_euro_vl")
    config = config_module.EuroVLConfig.from_pretrained(args.processor_dir)
    processor_cls = _repo.Qwen3EuroVLProcessor if config.text_config.model_type == "qwen3" else _repo.EuroVLProcessor
    # The training video policy only changes the video processor; images are unaffected.
    processor = processor_cls.from_pretrained(args.processor_dir, **training_video_policy(config))
    print(f"backbone={config.text_config.model_type} image marker={processor_cls.image_token!r}")

    # FA2, not the transformers default (sdpa): MoonViT's sdpa path builds one dense mask over every
    # patch in the call, so a 64-frame clip asks for ~164 GiB (job 2487399). FA2 attends per frame
    # via cu_seqlens, which is also what training and vLLM do.
    model = (
        hf_module.EuroVLForConditionalGeneration.from_pretrained(
            args.export_dir, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2"
        )
        .cuda()
        .eval()
    )
    if args.video:
        _dump_videos(args, processor, processor_cls, model)
        return
    args.prompt = args.prompt or "Describe this image in detail."

    # Byte-identical to smoke_generate.py's prompt, so the two legs see the same token stream.
    blocks = "".join(f"<|vision_start|>{processor_cls.image_token}<|vision_end|>" for _ in args.image)
    prompt = f"<|im_start|>user\n{blocks}{args.prompt}<|im_end|>\n<|im_start|>assistant\n"
    images = [Image.open(path).convert("RGB") for path in args.image]
    print(f"images: {[im.size for im in images]}")
    batch = processor(text=[prompt], images=images, return_tensors="pt")

    payload = {
        "prompt_token_ids": batch["input_ids"][0].tolist(),
        "first_step_topk": _first_step_topk(
            model,
            {k: batch[k] for k in ("input_ids", "pixel_values", "image_grid_thw")},
            args.topk,
        ),
    }
    if args.generate:
        _add_greedy(payload, model, processor, batch, ("pixel_values", "image_grid_thw"), args.generate)

    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    decode = processor.tokenizer.decode
    print(f"prompt_tokens={len(payload['prompt_token_ids'])}")
    print("HF top5:", [(decode([e["token_id"]]), round(e["logprob"], 4)) for e in payload["first_step_topk"][:5]])
    print(f"wrote {args.out}")


def _add_greedy(payload: dict, model, processor, batch, vision_keys: tuple, max_new_tokens: int) -> None:
    """Add ``generated_token_ids`` / ``generated_text``: the HF greedy continuation of one prompt.

    Reuses the repository's proven KV-cached greedy loop rather than `.generate()`, which does not
    handle EuroVL's M-RoPE rope_deltas correctly. This is the only part of the chain that exercises
    `mrope_position_delta` during decode: the first-token checks cannot see it, and the chunked-M-RoPE
    control diverged only at step 6.
    """
    import sys as _sys

    _sys.path.insert(0, "/opt/Megatron-Bridge")
    from evals.caption_judge.generate_captions import hf_cached_decode

    generated = hf_cached_decode(
        model,
        batch["input_ids"].cuda(),
        max_new_tokens,
        processor.tokenizer.eos_token_id,
        {k: batch[k].cuda() for k in vision_keys},
    )
    ids = generated[0].tolist() if hasattr(generated, "shape") else list(generated)
    # hf_cached_decode returns prompt + continuation, so strip the prompt: vLLM reports only the
    # continuation, and comparing the two directly lines HF's prompt up against vLLM's output and
    # "diverges" at step 0 regardless of whether the engines actually agree.
    prompt_ids = payload["prompt_token_ids"]
    if ids[: len(prompt_ids)] == prompt_ids:
        ids = ids[len(prompt_ids) :]
    payload["generated_token_ids"] = ids
    payload["generated_text"] = processor.tokenizer.decode(ids, skip_special_tokens=True)
    print(f"generated {len(ids)} tokens: {payload['generated_text'][:120]!r}")


def _dump_videos(args, processor, processor_cls, model) -> None:
    """One first-step top-k dump per clip, through the HF model's video path (and pool, if set)."""
    os.makedirs(args.out, exist_ok=True)
    question = args.prompt or "Describe this video in detail."
    # Byte-identical to smoke_generate.py --video.
    block = f"<|vision_start|>{processor_cls.video_token}<|vision_end|>"
    prompt = f"<|im_start|>user\n{block}{question}<|im_end|>\n<|im_start|>assistant\n"
    decode = processor.tokenizer.decode
    for clip in args.video:
        frames, timestamps = decode_clip(processor, clip)
        batch = processor(
            text=[prompt], videos=[frames], video_metadata=[{"timestamps": timestamps}], return_tensors="pt"
        )
        payload = {
            "prompt_token_ids": batch["input_ids"][0].tolist(),
            "first_step_topk": _first_step_topk(
                model,
                {k: batch[k] for k in ("input_ids", "pixel_values_videos", "video_grid_thw")},
                args.topk,
            ),
        }
        if args.generate:
            _add_greedy(payload, model, processor, batch, ("pixel_values_videos", "video_grid_thw"), args.generate)
        path = os.path.join(args.out, os.path.splitext(os.path.basename(clip))[0] + ".json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        top5 = [(decode([e["token_id"]]), round(e["logprob"], 4)) for e in payload["first_step_topk"][:5]]
        print(
            f"{os.path.basename(clip)} grid={batch['video_grid_thw'][0].tolist()} prompt_tokens={len(payload['prompt_token_ids'])} top5={top5}"
        )


if __name__ == "__main__":
    main()
