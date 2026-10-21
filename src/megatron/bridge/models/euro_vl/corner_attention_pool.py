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

"""CornerAttentionPool — 3x3 attention pooling of raw MoonViT patches for video frames.

An opt-in replacement for the 2x2 pixel-unshuffle merge on the **video** path only (images keep
the stock merge). Each 3x3 window of raw patch features becomes one LLM token, so a frame costs
9 patches per token instead of 4 (2.25x fewer tokens at the same resolution, or 2.25x the pixels
at the same token count).

The pooling is Molmo2-style attention (``image_pooling_2d``): a query attends over the window's
patches and the token is the attention-weighted mix of their values. Two things differ so that
the trained 2x2 projector can be reused unchanged:

* **Four corner queries per window.** The window holds four overlapping 2x2 corners
  (top-left, top-right, bottom-left, bottom-right); each corner's mean is a query. The four
  outputs are concatenated in the same ``[TL | TR | BL | BR]`` order the 2x2 merge produces, so
  the projector's first layer still sees "one vector per corner position" in its four input
  slots.
* **Every query attends over all 9 patches**, with a learned per-(corner, head, position) bias
  initialised to 0 on the query's own corner and ``outside_bias_init`` (-8) elsewhere. At that
  bias a patch outside the corner gets weight e^-8 / (4 + 5 e^-8) ~ 8e-5 after the softmax, so
  the pool starts as a plain corner average and can learn to look across the window.

Initialisation makes step 0 a (near) corner average: value and output projections are the
identity, the key projection is zero (so scores come only from the position bias) and the query
projection keeps its default init so the key projection receives a gradient from the first step.
The key projection has no bias: a key bias adds the same ``q . b`` to every patch's score and the
softmax cancels it, so it could never learn anything.

Memory: the window gather and the per-head einsums materialise about 9x the input features
(measured on CPU); for a full 8K video pack in bf16 that is ~1 GB, small next to the encoder.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CornerAttentionPool(nn.Module):
    """Pool each 3x3 window of patch features into four corner vectors (``[N/9, 4*dim]``).

    Args:
        dim: Patch feature size (MoonViT hidden size, 1152).
        num_heads: Attention heads; ``dim`` must divide evenly.
        window: Pooling window side. Only 3 is supported (four overlapping 2x2 corners).
        outside_bias_init: Initial position bias for patches outside a query's corner.
    """

    # Window positions are row-major: 0 1 2 / 3 4 5 / 6 7 8. Corner order matches the 2x2
    # pixel-unshuffle merge (row-major over the 2x2 kernel): TL, TR, BL, BR.
    _CORNERS: tuple[tuple[int, ...], ...] = ((0, 1, 3, 4), (1, 2, 4, 5), (3, 4, 6, 7), (4, 5, 7, 8))

    def __init__(self, *, dim: int, num_heads: int, window: int = 3, outside_bias_init: float = -8.0) -> None:
        super().__init__()
        if not isinstance(window, int) or isinstance(window, bool) or window != 3:
            raise ValueError(f"CornerAttentionPool supports window=3 only, got {window!r}")
        if not isinstance(num_heads, int) or isinstance(num_heads, bool) or num_heads <= 0:
            raise ValueError(f"num_heads must be a positive int, got {num_heads!r}")
        if dim % num_heads != 0:
            raise ValueError(f"dim {dim} must be divisible by num_heads {num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window = window
        self.num_corners = len(self._CORNERS)
        self.window_area = window * window
        self.outside_bias_init = outside_bias_init

        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.o_proj = nn.Linear(dim, dim, bias=True)
        # Learned position bias: the only way the pool knows where a patch sits in the window.
        self.pos_bias = nn.Parameter(torch.empty(self.num_corners, num_heads, self.window_area))

        self.reset_parameters()

    @property
    def corner_mean(self) -> torch.Tensor:
        """``[4, 9]`` rows that average a corner's 4 patches (a constant, rebuilt on demand).

        Not a buffer on purpose: a non-persistent buffer is never in a checkpoint and comes back
        as uninitialised memory when the model is built on the meta device (``from_pretrained``),
        while a persistent one would have to be loaded from checkpoints that predate the pool.
        """
        mask = torch.zeros(self.num_corners, self.window_area)
        for c, members in enumerate(self._CORNERS):
            mask[c, list(members)] = 1.0
        return mask / mask.sum(-1, keepdim=True)

    def reset_parameters(self) -> None:
        """Identity values/outputs, zero keys, corner-only position bias: step 0 ~ corner mean."""
        nn.init.eye_(self.v_proj.weight)
        nn.init.zeros_(self.v_proj.bias)
        nn.init.eye_(self.o_proj.weight)
        nn.init.zeros_(self.o_proj.bias)
        nn.init.zeros_(self.k_proj.weight)
        self.q_proj.reset_parameters()
        with torch.no_grad():
            inside = (self.corner_mean > 0).to(self.pos_bias.device)  # [corners, 9]
            self.pos_bias.copy_(
                torch.where(inside, 0.0, self.outside_bias_init)
                .to(self.pos_bias.dtype)
                .unsqueeze(1)
                .expand_as(self.pos_bias)
            )

    def windows(self, features: torch.Tensor, grid_hws: torch.Tensor) -> torch.Tensor:
        """Gather every frame's 3x3 windows: ``[N, dim]`` -> ``[num_windows, 9, dim]``.

        Args:
            features: Raw (pre-merge) patch features of all frames, frame-major, ``[N, dim]``.
            grid_hws: Per-frame patch grid ``[F, 2]`` (h, w); each side must be a multiple of 3.

        Raises:
            ValueError: If a grid side is not a multiple of the window, or the patch count does
                not match the grids.
        """
        w_side = self.window
        chunks = []
        start = 0
        for h, w in grid_hws.tolist():
            h, w = int(h), int(w)
            if h <= 0 or w <= 0:
                raise ValueError(f"frame grid ({h}, {w}) must be positive")
            if h % w_side or w % w_side:
                raise ValueError(f"frame grid ({h}, {w}) is not a multiple of the pooling window {w_side}")
            n = h * w
            frame = features[start : start + n]
            if frame.shape[0] != n:
                raise ValueError(f"expected {n} patches for grid ({h}, {w}), got {frame.shape[0]}")
            # [h, w, dim] -> [h/3, 3, w/3, 3, dim] -> [h/3, w/3, 3, 3, dim]: windows in row-major
            # order, patches inside a window in row-major order (the same layout as patch_merger).
            frame = frame.view(h // w_side, w_side, w // w_side, w_side, self.dim).permute(0, 2, 1, 3, 4)
            chunks.append(frame.reshape(-1, self.window_area, self.dim))
            start += n
        if start != features.shape[0]:
            raise ValueError(f"grids cover {start} patches but {features.shape[0]} were given")
        if not chunks:
            return features.new_zeros((0, self.window_area, self.dim))
        return torch.cat(chunks, dim=0)

    def forward(self, features: torch.Tensor, grid_hws: torch.Tensor) -> torch.Tensor:
        """Pool ``[N, dim]`` raw patch features into ``[N/9, 4*dim]`` corner-glued tokens.

        Args:
            features: Raw (pre-merge) patch features of all frames, frame-major, ``[N, dim]``.
            grid_hws: Per-frame patch grid ``[F, 2]`` (h, w) in patches.

        Returns:
            One row per 3x3 window, in frame-major row-major window order, holding the four
            corner outputs concatenated as ``[TL | TR | BL | BR]``.
        """
        win = self.windows(features, grid_hws)  # [W, 9, dim]
        num_windows = win.shape[0]
        if num_windows == 0:
            return features.new_zeros((0, self.num_corners * self.dim))
        heads, head_dim = self.num_heads, self.head_dim

        # Corner queries: mean of each corner's 4 patches, then projected.
        corner_mean = self.corner_mean.to(device=win.device, dtype=win.dtype)
        queries = torch.einsum("cp,wpd->wcd", corner_mean, win)  # [W, 4, dim]
        q = self.q_proj(queries).view(num_windows, self.num_corners, heads, head_dim)
        k = self.k_proj(win).view(num_windows, self.window_area, heads, head_dim)
        v = self.v_proj(win).view(num_windows, self.window_area, heads, head_dim)

        scores = torch.einsum("wchd,wphd->wchp", q, k) / math.sqrt(head_dim)  # [W, 4, heads, 9]
        scores = scores + self.pos_bias.to(scores.dtype).unsqueeze(0)
        weights = F.softmax(scores.float(), dim=-1).to(v.dtype)
        pooled = torch.einsum("wchp,wphd->wchd", weights, v).reshape(num_windows, self.num_corners, self.dim)
        out = self.o_proj(pooled)  # [W, 4, dim]
        return out.reshape(num_windows, self.num_corners * self.dim)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, num_heads={self.num_heads}, window={self.window}, corners={self.num_corners}"
