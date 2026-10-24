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

"""Shared video-path helpers for the Megatron and HF EuroVL models.

Both models encode video the same way, so the choice "stock 2x2 merge or an opt-in pool" lives
here once. The config object may be a Megatron provider or an HF ``EuroVLConfig``; both carry
``video_pool`` / ``video_merge_kernel_size`` / ``video_pool_num_heads`` (absent on older configs,
which means off).
"""

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.utils.checkpoint

from megatron.bridge.models.euro_vl.corner_attention_pool import CornerAttentionPool


VIDEO_POOL_CORNER_ATTENTION = "corner_attention"
VIDEO_POOLS = (VIDEO_POOL_CORNER_ATTENTION,)


def build_video_pool(config: Any) -> nn.Module:
    """Build the video pooling module named by ``config.video_pool``.

    Args:
        config: Provider or HF config with ``video_pool`` set, ``vision_config.hidden_size``,
            ``video_merge_kernel_size`` and ``video_pool_num_heads``; ``video_pool_temporal``
            (absent = False) adds the frame-to-frame input (CAP-T).

    Raises:
        ValueError: If ``video_pool`` names an unknown pool, or the pooled width does not match
            ``projector_input_dim`` (the projector is reused unchanged, so it must).
    """
    kind = config.video_pool
    if kind not in VIDEO_POOLS:
        raise ValueError(f"unknown video_pool {kind!r}; expected one of {VIDEO_POOLS}")
    hidden = int(config.vision_config.hidden_size)
    temporal = getattr(config, "video_pool_temporal", False)
    if temporal is None:
        temporal = False
    pool = CornerAttentionPool(
        dim=hidden,
        num_heads=int(config.video_pool_num_heads),
        window=int(config.video_merge_kernel_size),
        temporal=temporal,
    )
    out_dim = pool.num_corners * hidden
    if out_dim != int(config.projector_input_dim):
        raise ValueError(
            f"video_pool output width {out_dim} != projector_input_dim {config.projector_input_dim}; "
            "the pool must feed the existing projector"
        )
    return pool


def check_video_pool_flags(config: Any) -> None:
    """Refuse pool options set without a pool: they would be silently ignored.

    Raises:
        ValueError: If ``video_pool_temporal`` is set while ``video_pool`` is ``None``.
    """
    if getattr(config, "video_pool_temporal", False) and getattr(config, "video_pool", None) is None:
        raise ValueError("video_pool_temporal is set but video_pool is None; the temporal input needs a pool")


def video_spatial_merge_size(config: Any, spatial_merge_size: int) -> int:
    """Patches per token side on the video path: the pool window when a pool is on, else the merge."""
    if getattr(config, "video_pool", None) is None:
        return spatial_merge_size
    return int(config.video_merge_kernel_size)


def encode_video_frames(
    vision_tower: nn.Module,
    pixel_values_videos: torch.Tensor,
    frame_hws: torch.Tensor,
    video_pool: Optional[nn.Module],
    recompute_blocks: Optional[int] = None,
    frames_per_video: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Encode packed video frames into projector-ready rows ``[tokens, projector_input_dim]``.

    Without a pool this is the stock path: MoonViT's forward, whose last step is the 2x2
    merge, flattened to ``4 * hidden``. With a pool, the merge is skipped — the tower's
    ``patch_embed`` and ``encoder`` are called directly (the merge is a free function applied
    last in ``forward``, so this is the same computation minus that step) — and the pool
    turns the raw patches into ``4 * hidden`` rows. While training (grad enabled and the tower
    in train mode) the pooled path recomputes each encoder block in backward; see ``_encode``.

    Args:
        vision_tower: The vendored ``MoonVitPretrainedModel``.
        pixel_values_videos: Packed frame patches, frame-major.
        frame_hws: Per-frame patch grid ``[F, 2]``.
        video_pool: The pooling module, or ``None`` for the stock merge.
        recompute_blocks: Encoder blocks (counted from the input) recomputed in backward on the
            pooled training path. ``None`` recomputes all of them, ``0`` none.
        frames_per_video: Frames of each video in order (``video_grid_thw[:, 0]``); the video
            boundaries a temporal pool (CAP-T) needs. Ignored by the stock path and plain pools.
    """
    if video_pool is None:
        features = vision_tower(pixel_values_videos, frame_hws)
        return torch.cat(features, dim=0).flatten(1)
    hidden_states = vision_tower.patch_embed(pixel_values_videos, frame_hws)
    n_blocks = len(vision_tower.encoder.blocks)
    if not (torch.is_grad_enabled() and vision_tower.training):
        n_recompute = 0
    elif recompute_blocks is None:
        n_recompute = n_blocks
    else:
        if (
            not isinstance(recompute_blocks, int)
            or isinstance(recompute_blocks, bool)
            or not 0 <= recompute_blocks <= n_blocks
        ):
            raise ValueError(f"recompute_blocks must be an int in [0, {n_blocks}], got {recompute_blocks!r}")
        n_recompute = recompute_blocks
    hidden_states = _encode(vision_tower.encoder, hidden_states, frame_hws, recompute_blocks=n_recompute)
    return video_pool(hidden_states, frame_hws, frames_per_video=frames_per_video)


def _encode(
    encoder: nn.Module, hidden_states: torch.Tensor, grid_hws: torch.Tensor, *, recompute_blocks: int
) -> torch.Tensor:
    """MoonViT's encoder, optionally recomputing each block in the backward pass.

    The pooled path feeds the encoder 9 patches per LLM token instead of 4, so a full video pack
    holds ~2.25x the patches. Keeping every block's activations for backward needs ~66 GB for an
    8K pack, which ran the 1-node smoke out of memory (job 2439073). With ``recompute_blocks`` only
    each block's input is kept (27 x patches x hidden, ~4 GB) and one block is recomputed at a time.
    Numerically identical; costs one extra encoder forward.

    Without recompute this is ``encoder(hidden_states, grid_hws)``. With it, the loop below is the
    same as ``MoonVitEncoder.forward`` (vendored, deliberately not edited) with the first
    ``recompute_blocks`` blocks wrapped in ``torch.utils.checkpoint``; ``test_video_pool.py`` asserts
    the two agree, so a change to the vendored loop fails a test instead of drifting silently.
    Recomputing fewer blocks trades GPU memory for speed (``video_pool_recompute_blocks``).
    """
    if recompute_blocks == 0:
        return encoder(hidden_states, grid_hws)
    rope_freqs_cis = encoder.rope_2d.get_freqs_cis(grid_hws=grid_hws)
    lengths = torch.cat(
        (torch.zeros(1, device=hidden_states.device, dtype=grid_hws.dtype), grid_hws[:, 0] * grid_hws[:, 1])
    )
    cu_seqlens = lengths.cumsum(dim=0, dtype=torch.int32)
    for i, block in enumerate(encoder.blocks):
        if i < recompute_blocks:
            hidden_states = torch.utils.checkpoint.checkpoint(
                block, hidden_states, cu_seqlens, rope_freqs_cis=rope_freqs_cis, use_reentrant=False
            )
        else:
            hidden_states = block(hidden_states, cu_seqlens, rope_freqs_cis=rope_freqs_cis)
    return encoder.final_layernorm(hidden_states)
