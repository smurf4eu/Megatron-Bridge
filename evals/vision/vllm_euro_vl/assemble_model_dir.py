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

"""Assemble a self-contained, vLLM-loadable EuroVL directory from a Megatron->HF export.

``convert_checkpoints.py export`` writes only ``config.json`` + ``model.safetensors``; the
tokenizer, chat template and image-processor config live in a separate "scaffold" HF dir, and
the MoonViT modeling files live in a third. Serving needs all of it in one place.

Two correctness gates this script enforces, both of which fail silently otherwise:

* **Vocabulary provenance.** ``docs/models/euro_vl/architecture-trace.md`` layers the vocab as
  128000 base -> 128005 (+vision specials) -> 128015 (+grounding markers). A checkpoint trained
  before the grounding markers has 128005 embedding rows, so pairing it with today's 128015
  tokenizer puts ten reachable token ids past the end of the embedding table. The pre-marker
  tokenizers are kept as ``*_pre_grounding_hf`` precisely for this; we assert the scaffold's
  vocab matches the weights rather than trusting the caller to pick the right one.
* **Interleaved M-RoPE.** vLLM's ``get_rope`` only builds ``MRotaryEmbeddingInterleaved`` when
  ``rope_parameters`` carries BOTH ``mrope_section`` and ``mrope_interleaved: true``; the latter
  defaults to ``False``, which silently yields *chunked* M-RoPE -- a model that loads and emits
  fluent but subtly wrong text. The export does not write either key, so we add them here.
"""

import argparse
import json
import logging
import os
import shutil

from safetensors import safe_open


logger = logging.getLogger(__name__)

# Scaffold files that carry no weights; copied verbatim beside the exported checkpoint.
SCAFFOLD_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "generation_config.json",
)

# Vendored MoonViT modules, so the dir resolves its own ``auto_map`` without reaching upstream.
MOONVIT_FILES = (
    "configuration_moonvit.py",
    "modeling_moonvit.py",
    "image_processing_moonvit.py",
)

MROPE_SECTION = [24, 20, 20]


def _embedding_rows(weights_dir: str) -> int:
    """Return the vocabulary dimension of the exported embedding matrix."""
    path = os.path.join(weights_dir, "model.safetensors")
    with safe_open(path, framework="pt") as handle:
        key = next(k for k in handle.keys() if k.endswith("embed_tokens.weight"))
        return handle.get_slice(key).get_shape()[0]


def _tokenizer_span(scaffold_dir: str) -> int:
    """Return one past the highest token id the scaffold's tokenizer can emit."""
    with open(os.path.join(scaffold_dir, "tokenizer.json"), encoding="utf-8") as handle:
        added = json.load(handle).get("added_tokens", [])
    return max((entry["id"] for entry in added), default=-1) + 1


def main() -> None:
    """Assemble the serving directory and verify its vocabulary and RoPE invariants."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, help="Megatron->HF export (config + safetensors)")
    parser.add_argument("--scaffold", required=True, help="HF dir holding tokenizer/chat template/processor")
    parser.add_argument("--moonvit", required=True, help="Dir holding the vendored MoonViT modules")
    parser.add_argument("--out", required=True, help="Directory to assemble into")
    parser.add_argument(
        "--copy-weights",
        action="store_true",
        help="Copy the 4 GB checkpoint instead of symlinking it",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    rows = _embedding_rows(args.weights)
    with open(os.path.join(args.weights, "config.json"), encoding="utf-8") as handle:
        config = json.load(handle)
    declared = config["text_config"]["vocab_size"]
    span = _tokenizer_span(args.scaffold)

    if declared != rows:
        raise SystemExit(f"export is self-inconsistent: config vocab_size={declared} but {rows} embedding rows")
    if span > rows:
        raise SystemExit(
            f"tokenizer/weights mismatch: scaffold {args.scaffold!r} reaches token id {span - 1} but the "
            f"checkpoint has only {rows} embedding rows. Ids {rows}..{span - 1} would index out of bounds -- "
            f"pair this checkpoint with the matching '*_pre_grounding_hf' scaffold instead."
        )

    head_dim = config["text_config"]["head_dim"]
    if sum(MROPE_SECTION) != head_dim // 2:
        raise SystemExit(f"mrope_section {MROPE_SECTION} must sum to head_dim//2 = {head_dim // 2}")

    os.makedirs(args.out, exist_ok=True)

    rope = dict(config["text_config"].get("rope_parameters") or {})
    rope["mrope_section"] = MROPE_SECTION
    rope["mrope_interleaved"] = True
    config["text_config"]["rope_parameters"] = rope
    # vLLM reads the generation-time cache flag from the served config; the export writes False.
    config["text_config"]["use_cache"] = True
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    weights_src = os.path.abspath(os.path.join(args.weights, "model.safetensors"))
    weights_dst = os.path.join(args.out, "model.safetensors")
    if os.path.islink(weights_dst) or os.path.exists(weights_dst):
        os.remove(weights_dst)
    if args.copy_weights:
        shutil.copy2(weights_src, weights_dst)
    else:
        os.symlink(weights_src, weights_dst)

    for name in SCAFFOLD_FILES:
        src = os.path.join(args.scaffold, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(args.out, name))
        else:
            logger.warning("scaffold has no %s; skipping", name)

    for name in MOONVIT_FILES:
        shutil.copy2(os.path.join(args.moonvit, name), os.path.join(args.out, name))

    logger.info("assembled %s", args.out)
    logger.info("  vocab           %d rows, tokenizer reaches %d  (consistent)", rows, span - 1)
    logger.info("  rope_parameters %s", json.dumps(rope))
    logger.info("  weights         %s", "copied" if args.copy_weights else f"symlink -> {weights_src}")


if __name__ == "__main__":
    main()
