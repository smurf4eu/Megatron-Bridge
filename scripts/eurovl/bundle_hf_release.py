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

"""Turn a EuroVL HF export into a self-contained Hugging Face repo folder.

An export written by the Megatron -> HF conversion carries the weights, tokenizer, chat template and
MoonViT code, but ``config.json`` names ``EuroVLForConditionalGeneration``, whose code lives in
``megatron.bridge``. This script copies that code next to the weights with relative imports and adds
the ``auto_map`` entries, so the folder loads with plain ``transformers`` and ``trust_remote_code=True``:

    python scripts/eurovl/bundle_hf_release.py --src <export dir> --dst <staging dir>

Weights are symlinked, not copied. The source export is never modified.
"""

import argparse
import json
import logging
import os
import re
import shutil


logger = logging.getLogger(__name__)

_PKG = os.path.join(os.path.dirname(__file__), "..", "..", "src", "megatron", "bridge", "models", "euro_vl")

# Source file (relative to the euro_vl package) -> file name in the repo.
_CODE = {
    "configuration_euro_vl.py": "configuration_euro_vl.py",
    "modeling_euro_vl_hf.py": "modeling_euro_vl.py",
    "corner_attention_pool.py": "corner_attention_pool.py",
    "video_pool.py": "video_pool.py",
    "euro_vl_processor.py": "euro_vl_processor.py",
    "utils.py": "utils.py",
    "rope.py": "rope.py",
    "moonvit/configuration_moonvit.py": "configuration_moonvit.py",
    "moonvit/modeling_moonvit.py": "modeling_moonvit.py",
    "moonvit/image_processing_moonvit.py": "image_processing_moonvit.py",
    "moonvit/video_processing_moonvit.py": "video_processing_moonvit.py",
}
_RENAMED = {"modeling_euro_vl_hf": "modeling_euro_vl"}
_IMPORT = re.compile(r"from megatron\.bridge\.models\.euro_vl\.(?:moonvit\.)?(\w+) import")


def _relative_imports(src: str) -> str:
    """Rewrite ``from megatron.bridge.models.euro_vl[.moonvit].X import`` to ``from .X import``."""
    out = _IMPORT.sub(lambda m: f"from .{_RENAMED.get(m.group(1), m.group(1))} import", src)
    if re.search(r"^\s*(from|import) megatron", out, flags=re.MULTILINE):
        raise ValueError("a megatron import is left after rewriting; extend _CODE or the pattern")
    return out


# Training refuses to run MoonViT without Flash Attention 2 (a silent fallback once cost memory).
# A released model should still load without it, on the SDPA path the module already has.
_FLASH_GUARD = 'else:\n    raise RuntimeError("Flash Attention 2 is not available, please make sure to install it")\n'
_FLASH_OPTIONAL = (
    "else:  # released copy: without flash-attn, use attn_implementation='sdpa'\n    flash_attn_varlen_func = None\n"
)


def _release_patches(name: str, code: str) -> str:
    """Release-only edits to the bundled copy; the training code is left unchanged."""
    if name == "modeling_moonvit.py":
        if _FLASH_GUARD not in code:
            raise ValueError("MoonViT flash-attn guard changed; update _FLASH_GUARD")
        code = code.replace(_FLASH_GUARD, _FLASH_OPTIONAL)
    return code


def _update_json(path: str, update: dict) -> None:
    with open(path) as f:
        data = json.load(f)
    data.update(update)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def bundle(src: str, dst: str) -> None:
    """Build ``dst`` from the export ``src``: copied metadata, symlinked weights, bundled code."""
    if os.path.exists(dst):
        raise FileExistsError(f"{dst} exists; remove it or pick another --dst")
    os.makedirs(dst)
    for name in sorted(os.listdir(src)):
        path = os.path.join(src, name)
        if not os.path.isfile(path):
            continue
        if name.endswith(".safetensors"):
            os.symlink(os.path.realpath(path), os.path.join(dst, name))
        elif not name.endswith(".py"):  # the export's own copies of the MoonViT code are replaced below
            shutil.copy2(path, os.path.join(dst, name))

    for rel, name in _CODE.items():
        with open(os.path.join(_PKG, rel)) as f:
            code = _release_patches(name, _relative_imports(f.read()))
        with open(os.path.join(dst, name), "w") as f:
            f.write(code)

    with open(os.path.join(dst, "config.json")) as f:
        backbone = json.load(f)["text_config"]["model_type"]
    processor = "Qwen3EuroVLProcessor" if backbone == "qwen3" else "EuroVLProcessor"
    _update_json(
        os.path.join(dst, "config.json"),
        {
            "auto_map": {
                "AutoConfig": "configuration_euro_vl.EuroVLConfig",
                "AutoModel": "modeling_euro_vl.EuroVLForConditionalGeneration",
                "AutoModelForImageTextToText": "modeling_euro_vl.EuroVLForConditionalGeneration",
            }
        },
    )
    with open(os.path.join(dst, "processor_config.json"), "w") as f:
        json.dump(
            {"processor_class": processor, "auto_map": {"AutoProcessor": f"euro_vl_processor.{processor}"}},
            f,
            indent=2,
        )
        f.write("\n")
    logger.info("bundled %s -> %s (backbone %s, %s)", src, dst, backbone, processor)


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", required=True, help="EuroVL HF export directory")
    parser.add_argument("--dst", required=True, help="new staging directory for the Hugging Face repo")
    args = parser.parse_args()
    bundle(args.src, args.dst)


if __name__ == "__main__":
    main()
