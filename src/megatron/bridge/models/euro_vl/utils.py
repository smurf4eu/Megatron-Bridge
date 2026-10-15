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

"""EuroVL utilities."""

import math
import random


# Message-tree packing (docs/models/euro_vl/message-tree-packing.md): tokens of the shared prefix
# (the media turn) carry this subsegment id and stay visible to every branch, while branch b
# carries id b. The attention rule is `causal AND ids[q] <= ids[k]`, so a large sentinel makes the
# prefix readable by all branches while branches stay invisible to each other. Same convention as
# Molmo2 (olmo/preprocessing/text_preprocessor.py). Lives here so both the data path (task
# encoder) and the model path (branch_attention, rope) can import it without depending on each
# other.
ATTEND_ALL_SUBSEGMENT_ID = 10000

# Side length of MoonViT's 2-D rope table; a patch grid must stay strictly under this on BOTH
# axes. Duplicated from moonvit/image_processing_moonvit.py rather than imported: keeping this
# module's imports to math/random is what lets serving environments without Transformer Engine
# or flash-attn load it (importing the processor would pull in moonvit/__init__.py, which
# imports modeling_moonvit and hard-requires flash-attn). The two values are pinned together by
# tests/unit_tests/models/euro_vl/test_visual_token_count.py, which also checks this function
# against the real processor, so they cannot drift silently.
MAX_GRID = 512

# EuroLLM's vocabulary is 128005 (128000 base + 5 vision specials), which is odd and therefore
# cannot be split across tensor-parallel ranks (`VocabParallelEmbedding` shards the vocab rows, so
# TP must divide it). Megatron's usual rule pads to a multiple of
# `make_vocab_size_divisible_by * TP`, which yields a DIFFERENT size per TP degree (128128 at TP=1,
# 128256 at TP=2, 128512 at TP=4) and therefore makes a saved checkpoint's embedding shape
# TP-specific. We instead pin one size that already satisfies the rule for TP in {1, 2, 4}, so the
# same checkpoint loads at any of those degrees: 128512 = 251 * 512, i.e. a whole number of 128-row
# tiles per rank (128512/1 = 1004*128, /2 = 502*128, /4 = 251*128). Cost: 507 unused rows ~= 4 MB
# and ~0.4% more output-layer FLOPs. The padded rows are never valid token ids (the tokenizer tops
# out at 128004), so they are only ever extra output-layer logits.
EUROLLM_PADDED_VOCAB_SIZE = 128512


def format_timestamp(seconds: float, fmt: str = "seconds") -> str:
    """Format a frame timestamp as the inner text of a ``<...>`` marker (Qwen3-VL style).

    EuroVL prefixes each video frame with a textual timestamp so the model can
    perceive temporal information (video grounding, dense captioning). Following
    Qwen3-VL, training mixes two formats so the model learns diverse timecodes.

    Args:
        seconds: Timestamp of the frame in seconds.
        fmt: One of ``"seconds"`` (e.g. ``"3.0 seconds"``), ``"hms"`` (e.g.
            ``"00:00:03"``), or ``"random"`` (pick one per call).

    Returns:
        The inner timestamp string; the caller wraps it as ``f"<{...}>"``.
    """
    if fmt == "random":
        fmt = random.choice(("seconds", "hms"))
    if fmt == "seconds":
        return f"{seconds:.1f} seconds"
    if fmt == "hms":
        total = int(round(seconds))
        h, rem = divmod(total, 3600)
        m, s = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"
    raise ValueError(f"Unknown timestamp format {fmt!r}; expected 'seconds', 'hms', or 'random'.")


def compute_moonvit_visual_tokens(image_size: tuple[int, int], processor) -> int:
    """Compute the number of projected visual tokens MoonViT will produce for an image.

    Exactly replicates the processor's rescale → patchify → spatial-merge pipeline
    so callers know N before running the vision tower, e.g. to build the right
    number of ``<image>`` placeholder tokens in a prompt.

    Args:
        image_size: ``(width, height)`` of the input image in pixels.
        processor:  ``MoonViTImageProcessor`` instance, providing ``patch_size``,
                    ``in_token_limit``, ``merge_kernel_size``, and ``pad_input``, and
                    optionally ``min_token_limit``.

    Returns:
        Number of tokens the vision tower will output:
        ``(grid_h // merge_h) * (grid_w // merge_w)``.
    """
    w, h = image_size
    patch_size: int = processor.patch_size
    merge_h, merge_w = processor.merge_kernel_size
    in_token_limit: int = processor.in_token_limit
    pad_input: bool = processor.pad_input
    # getattr: the vLLM plugin passes the processor class an exported model dir ships, and dirs
    # exported before min_token_limit existed carry a copy of the class without the attribute.
    min_token_limit: int | None = getattr(processor, "min_token_limit", None)

    # Mirror rescale() — TWO independent caps, scaled by whichever binds harder. Computing the
    # scale in one go (rather than applying the area cap and then the per-side cap) matches
    # rescale(), which resizes once; applying them in sequence would round twice and drift.
    scale = 1.0
    if (w // patch_size) * (h // patch_size) > in_token_limit:
        scale = math.sqrt(in_token_limit / ((w // patch_size) * (h // patch_size)))

    # Per-side cap: each side must stay under MoonViT's MAX_GRID-wide rope table. Expressed in
    # PRE-alignment pixels because the alignment below rounds differently per mode — under
    # pad_input the budget is additionally rounded down to a whole merge*patch block, since
    # (MAX_GRID - 1) * patch_size would otherwise pad back up to exactly MAX_GRID patches.
    max_side_px = (MAX_GRID - 1) * patch_size
    if pad_input:
        max_side_h = max_side_px - max_side_px % (merge_h * patch_size)
        max_side_w = max_side_px - max_side_px % (merge_w * patch_size)
    else:
        max_side_h = max_side_w = max_side_px
    if w * scale > max_side_w:
        scale = min(scale, max_side_w / w)
    if h * scale > max_side_h:
        scale = min(scale, max_side_h / h)

    if scale < 1.0:
        # max(1, ...) mirrors rescale(): a very thin side can round to 0 px under an aggressive
        # scale, which the processor clamps rather than letting TF.resize raise.
        w, h = max(1, int(w * scale)), max(1, int(h * scale))
    elif min_token_limit and (w // patch_size) * (h // patch_size) < min_token_limit:
        # Mirror _min_token_upscaled_size(): round each side UP to a whole patch, clamp to the
        # per-side budget, and keep the native size if rounding up would overshoot the area cap.
        up = max(1.0, math.sqrt(min_token_limit * patch_size * patch_size / (h * w)))
        up_h = min(math.ceil(h * up / patch_size) * patch_size, max_side_h)
        up_w = min(math.ceil(w * up / patch_size) * patch_size, max_side_w)
        if (up_h // patch_size) * (up_w // patch_size) <= in_token_limit:
            w, h = up_w, up_h

    # Mirror rescale() — pad or crop to ensure dimensions are patch-aligned.
    if pad_input:
        pad_size_h = merge_h * patch_size
        pad_size_w = merge_w * patch_size
        h = h + (pad_size_h - h % pad_size_h) % pad_size_h
        w = w + (pad_size_w - w % pad_size_w) % pad_size_w
    else:
        h = h - h % patch_size
        w = w - w % patch_size

    # Mirror patchify() — compute grid in patch units.
    grid_h = h // patch_size
    grid_w = w // patch_size

    return (grid_h // merge_h) * (grid_w // merge_w)
