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

"""Reach EuroVL's training-time modules from a serving environment.

Serving environments lack the training stack: the benchmarking venv that runs vLLM has torch
and transformers but no ``megatron.core`` and no Transformer Engine, so ``import
megatron.bridge`` fails there. The apptainer image has both.

The pieces vLLM needs -- M-RoPE positions, the visual-token count, the processor and the
opt-in video pool -- happen to sit in files whose only imports are ``math``, ``random``, numpy,
torch and transformers.
So instead of copying them (a copy silently drifts from what the model was trained with, and a
parity test passes right up until it doesn't), we load the repository's own files by path and
register them under their canonical module names, so their internal imports resolve normally.

When ``megatron.bridge`` *is* importable we use it directly and skip all of this.
"""

import importlib
import importlib.util
import pathlib
import sys
import types

import torch


_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_EURO_VL = _REPO_ROOT / "src" / "megatron" / "bridge" / "models" / "euro_vl"
_PKG = "megatron.bridge.models.euro_vl"

# Dependency order: utils imports only math/random; rope and the processor import utils; the
# processor lazily imports the moonvit image/video processors, which import each other, and
# (for a pooled checkpoint) ``video_pool``, which imports ``corner_attention_pool``.
#
# ``moonvit.modeling_moonvit`` is deliberately NOT loaded: the tower itself comes from vLLM, and
# skipping it avoids dragging the training-side attention kernels into a serving environment.
# That is also why the moonvit package module is synthesised here instead of executing its
# ``__init__.py``, which would import the modeling module eagerly.
_MODULES = ("utils", "rope", "corner_attention_pool", "video_pool", "euro_vl_processor")
_MOONVIT_MODULES = ("configuration_moonvit", "image_processing_moonvit", "video_processing_moonvit")


def _load_by_path() -> dict[str, types.ModuleType]:
    """Import the euro_vl modules from source, registering them under their real names."""
    for parent in ("megatron", "megatron.bridge", "megatron.bridge.models", _PKG):
        if parent not in sys.modules:
            module = types.ModuleType(parent)
            module.__path__ = []  # mark as a package so submodule imports resolve
            sys.modules[parent] = module

    moonvit_pkg = f"{_PKG}.moonvit"
    if moonvit_pkg not in sys.modules:
        module = types.ModuleType(moonvit_pkg)
        module.__path__ = []
        sys.modules[moonvit_pkg] = module
        setattr(sys.modules[_PKG], "moonvit", module)

    loaded: dict[str, types.ModuleType] = {}
    for name in _MOONVIT_MODULES:
        qualified = f"{moonvit_pkg}.{name}"
        if qualified in sys.modules:
            continue
        path = _EURO_VL / "moonvit" / f"{name}.py"
        if not path.is_file():
            raise RuntimeError(f"cannot locate EuroVL module {name} at {path}")
        spec = importlib.util.spec_from_file_location(qualified, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[qualified] = module
        spec.loader.exec_module(module)
        setattr(sys.modules[moonvit_pkg], name, module)

    for name in _MODULES:
        qualified = f"{_PKG}.{name}"
        if qualified in sys.modules:
            loaded[name] = sys.modules[qualified]
            continue
        path = _EURO_VL / f"{name}.py"
        if not path.is_file():
            raise RuntimeError(f"cannot locate EuroVL module {name} at {path}")
        spec = importlib.util.spec_from_file_location(qualified, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[qualified] = module
        spec.loader.exec_module(module)
        setattr(sys.modules[_PKG], name, module)
        loaded[name] = module
    return loaded


try:  # apptainer image / any env with the training stack installed
    from megatron.bridge.models.euro_vl import euro_vl_processor, rope, utils, video_pool

    _mods = {"utils": utils, "rope": rope, "video_pool": video_pool, "euro_vl_processor": euro_vl_processor}
    USING_INSTALLED_PACKAGE = True
except ImportError:
    _mods = _load_by_path()
    USING_INSTALLED_PACKAGE = False

get_rope_index = _mods["rope"].get_rope_index
compute_moonvit_visual_tokens = _mods["utils"].compute_moonvit_visual_tokens
EuroVLProcessor = _mods["euro_vl_processor"].EuroVLProcessor
Qwen3EuroVLProcessor = _mods["euro_vl_processor"].Qwen3EuroVLProcessor
ATTEND_ALL_SUBSEGMENT_ID = _mods["utils"].ATTEND_ALL_SUBSEGMENT_ID
format_timestamp = _mods["utils"].format_timestamp
VIDEO_POOLS = _mods["video_pool"].VIDEO_POOLS
build_video_pool = _mods["video_pool"].build_video_pool
encode_video_frames = _mods["video_pool"].encode_video_frames
video_spatial_merge_size = _mods["video_pool"].video_spatial_merge_size


def mrope_positions_and_delta(
    input_ids: torch.Tensor,
    *,
    image_grid_thw: torch.Tensor | None = None,
    video_grid_thw: torch.Tensor | None = None,
    image_token_id: int,
    video_token_id: int,
    vision_start_token_id: int,
    spatial_merge_size: int = 2,
    video_spatial_merge_size: int | None = None,
) -> tuple[torch.Tensor, int]:
    """Return ``(positions[3, seq_len], mrope_position_delta)`` for one unpacked sequence.

    vLLM drives one prompt at a time and never passes packed ``cu_seqlens``, so this is always
    ``get_rope_index``'s plain-batch path. The delta is computed here rather than in ``rope.py``
    because vLLM is its only consumer: it needs the scalar once at prefill so decode continues
    past the image "position jump". It is a pure function of the positions we already have
    (cf. ``vllm/model_executor/models/qwen3_vl.py``), so the training code stays untouched.
    """
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"expected a single sequence shaped [1, seq_len], got {tuple(input_ids.shape)}")

    positions = get_rope_index(
        input_ids,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        spatial_merge_size=spatial_merge_size,
        video_spatial_merge_size=video_spatial_merge_size,
        image_token_id=image_token_id,
        video_token_id=video_token_id,
        vision_start_token_id=vision_start_token_id,
    )[:, 0, :]

    return positions, int(positions.max().item() + 1 - input_ids.shape[1])


def load_module(relative: str) -> types.ModuleType:
    """Load a further ``euro_vl`` module by path, e.g. ``"moonvit.modeling_moonvit"``.

    Serving needs only the few modules loaded above, but the parity harness also needs the HF
    model definition. Exposing this keeps that an explicit opt-in rather than widening what the
    plugin imports at startup.
    """
    qualified = f"{_PKG}.{relative}"
    if qualified in sys.modules:
        return sys.modules[qualified]
    if USING_INSTALLED_PACKAGE:
        return importlib.import_module(qualified)

    path = _EURO_VL.joinpath(*relative.split(".")).with_suffix(".py")
    if not path.is_file():
        raise RuntimeError(f"cannot locate EuroVL module {relative} at {path}")
    spec = importlib.util.spec_from_file_location(qualified, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualified] = module
    spec.loader.exec_module(module)

    parent, _, leaf = qualified.rpartition(".")
    if parent in sys.modules:
        setattr(sys.modules[parent], leaf, module)
    return module
