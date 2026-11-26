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

"""Out-of-tree vLLM plugin that serves EuroVL. No vLLM fork, no patched checkout.

Usage -- call :func:`register` once before constructing ``LLM``/``AsyncLLMEngine``::

    import sys; sys.path.insert(0, "<repo>/evals/vision")
    from vllm_euro_vl import register
    register()

Then point vLLM at a directory built by ``assemble_model_dir.py``.
"""

__all__ = ["register"]

_REGISTERED = False


def _ensure_importable_in_subprocesses() -> None:
    """Put this package's parent directory on ``PYTHONPATH``.

    vLLM resolves a model class by importing it in a *subprocess*
    (``python -m vllm.model_executor.models.registry``). That child inherits the environment but
    not the parent's ``sys.path`` edits, so a plugin made importable only via ``sys.path.insert``
    fails there with ``ModuleNotFoundError`` -- after the engine has already started, and with a
    traceback that points at vLLM rather than at the path. Exporting the directory keeps the
    plugin working whether it was imported from a script, a notebook or ``-m``.
    """
    import os
    import pathlib

    parent = str(pathlib.Path(__file__).resolve().parent.parent)
    current = os.environ.get("PYTHONPATH", "")
    if parent not in current.split(os.pathsep):
        os.environ["PYTHONPATH"] = f"{parent}{os.pathsep}{current}" if current else parent

    import sys

    if parent not in sys.path:
        sys.path.insert(0, parent)


def register() -> None:
    """Register ``euro_vl`` with transformers and vLLM. Idempotent."""
    global _REGISTERED
    if _REGISTERED:
        return

    _ensure_importable_in_subprocesses()

    from vllm import ModelRegistry

    from .configuration import register as register_config

    register_config()

    # Not EuroVL: a stack-regression fix for Gemma2-backed LLaVA-NeXT checkpoints (TowerVision).
    # It lives here because this plugin is the only hook that runs inside every vLLM worker
    # process. It is a no-op for every model whose language tower does not scale at embed time.
    from .gemma2_embed_scale import register as register_gemma2_embed_scale

    register_gemma2_embed_scale()
    ModelRegistry.register_model(
        "EuroVLForConditionalGeneration",
        "vllm_euro_vl.modeling:EuroVLForConditionalGeneration",
    )
    _REGISTERED = True
