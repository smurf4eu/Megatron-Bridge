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

"""Restore the Gemma2 embedding scale on vision features for LLaVA-NeXT checkpoints.

Gemma2 multiplies its token embeddings by ``sqrt(hidden_size)``. Checkpoints exported against
transformers 4.5x were trained where that scale was applied in ``Gemma2Model.forward`` to the whole
``inputs_embeds`` tensor -- text AND the already-scattered image features.

transformers 5.x and vLLM >= 0.29 both moved the scale *into the embedding lookup*
(``vllm/model_executor/models/gemma2.py:283``: ``self.embed_tokens(input_ids) * self.normalizer``),
and multimodal embeddings are scattered on top of the result. Text is therefore scaled and vision
features are not, so vision arrives ``sqrt(hidden_size)`` times too small -- 48x for a 2304-wide
Gemma2. The model stays fluent and goes effectively blind, which scores at chance without ever
looking broken.

Measured on TowerVision-2B before this patch: MMStar 25.0 (chance), AI2D 15%, OCRBench 0.001, with
well-formed English answers. A caption-NLL probe (rows = image shown, cols = caption scored) had no
minimum on the diagonal and rated the real image *worse* than no image at all; with the scale
restored the diagonal is cleanly minimal.

This affects any Gemma2-backed LLaVA-style checkpoint on a current stack, so the guard keys on the
architecture rather than on a model name.
"""

import importlib
import importlib.abc
import importlib.util
import logging
import os
import sys


LOGGER = logging.getLogger(__name__)

_PATCHED = False


def _language_model_scales_at_embed(model: object) -> float | None:
    """Return the scale vision features are missing, or ``None`` when nothing is missing.

    Args:
        model: An instantiated vLLM multimodal model.

    Returns:
        The ``normalizer`` the language model applies during embedding lookup, or ``None`` if the
        language model does not scale at embed time (nothing to compensate for).
    """
    language_model = getattr(model, "language_model", None)
    inner = getattr(language_model, "model", None)
    normalizer = getattr(inner, "normalizer", None)
    if normalizer is None:
        return None
    try:
        return float(normalizer.item())
    except (AttributeError, ValueError, RuntimeError):
        return None


def _apply(module) -> None:
    """Wrap ``embed_multimodal`` on an already-imported ``llava_next`` module."""
    global _PATCHED
    if _PATCHED:
        return
    cls = getattr(module, "LlavaNextForConditionalGeneration", None)
    if cls is None:  # pragma: no cover - vLLM without llava_next support
        return
    original = cls.embed_multimodal

    def embed_multimodal(self, **kwargs):
        embeddings = original(self, **kwargs)
        scale = _language_model_scales_at_embed(self)
        if not embeddings or scale is None or scale == 1.0:
            # Every non-Gemma2 LLaVA-NeXT model lands here untouched: their language models do
            # not carry a `normalizer`, so there is no scale for the vision side to be missing.
            return embeddings
        if not getattr(self, "_gemma2_embed_scale_logged", False):
            LOGGER.info("applying Gemma2 embedding scale %.4f to vision embeddings", scale)
            self._gemma2_embed_scale_logged = True
        import torch

        # MultiModalEmbeddings is a Tensor OR a list/tuple of them, depending on the model path.
        # `image_newline` is concatenated inside _merge_image_patch_embeddings before this point,
        # so scaling here covers it too -- it lives in the same space as the projector output.
        if isinstance(embeddings, torch.Tensor):
            return embeddings * scale
        scaled = [embedding * scale for embedding in embeddings]
        return tuple(scaled) if isinstance(embeddings, tuple) else scaled

    embed_multimodal.__doc__ = original.__doc__
    cls.embed_multimodal = embed_multimodal
    _PATCHED = True


class _PatchAfterExec(importlib.abc.Loader):
    """Delegating loader that runs the real one, then patches the module it produced."""

    def __init__(self, inner):
        self._inner = inner

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        try:
            _apply(module)
        except Exception:  # pragma: no cover - never break a model import over this
            LOGGER.exception("Gemma2 embed-scale patch failed; continuing unpatched")


class _PatchOnImport(importlib.abc.MetaPathFinder):
    """Apply the patch when vLLM itself imports ``llava_next``, never before.

    Importing a vLLM model module from a ``vllm.general_plugins`` entry point runs BEFORE vLLM has
    finished building its lazy model registry, and doing so made architecture resolution fail
    outright ("Model architectures ['LlavaGemma2ForCausalLM'] are not supported"). So this never
    imports the module: it waits for the real import and decorates its loader.

    Returning ``None`` from ``find_spec`` after importing the module by hand does NOT work -- the
    outer import has already passed its ``sys.modules`` check, so it imports a second, unpatched
    copy and overwrites the first.
    """

    TARGET = "vllm.model_executor.models.llava_next"

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.TARGET:
            return None
        # Step aside so the normal finders resolve it, then wrap the loader they chose.
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        except Exception:  # pragma: no cover
            return None
        if spec is None or spec.loader is None:
            return None
        spec.loader = _PatchAfterExec(spec.loader)
        return spec


def register() -> None:
    """Arm the patch. Idempotent, and imports no vLLM model module by itself.

    ``EUROVL_GEMMA2_SCALE=0`` disables it, so a run can be A/B'd against an unpatched stack
    without editing code.
    """
    if os.environ.get("EUROVL_GEMMA2_SCALE", "1") == "0":
        LOGGER.info("EUROVL_GEMMA2_SCALE=0: Gemma2 embed-scale patch disabled")
        return
    if _PATCHED:
        return
    already = sys.modules.get(_PatchOnImport.TARGET)
    if already is not None:
        _apply(already)
        return
    if not any(isinstance(f, _PatchOnImport) for f in sys.meta_path):
        sys.meta_path.insert(0, _PatchOnImport())
