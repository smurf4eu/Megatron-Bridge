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
#
# Adapted from moonshotai/MoonViT-SO-400M
# (https://huggingface.co/moonshotai/MoonViT-SO-400M). Vendored in-repo to drop
# the auto_map / trust_remote_code dependency (see configuration_moonvit.py).

"""Image processor class for MoonViT (vendored from KimiVL).

Deviation from the upstream MoonViT reference: ``rescale``/``_preprocess`` use torchvision
(tensor, bicubic + antialias) instead of the reference's PIL bicubic. This was originally added
as a separate ``VectorizedMoonViTImageProcessor`` subclass to unblock video's high frame counts
(a per-frame PIL Python loop does not scale to ~100 frames/clip), then adopted as the only
backend after an isolated PA loss-curve A/B showed the two overlay within noise (final lm loss
2.3111 PIL vs 2.3129 vectorized after 4000 PA iters) and geometry parity matched on both pad
branches. The subclass was folded back into this class in 2026-09 once video landed its own
batched implementation (``MoonViTVideoProcessor.vectorized_preprocess``), which left the
subclass with no remaining purpose: image preprocessing is one image at a time, so it gained no
batching benefit, and keeping two backends meant the same frozen vision encoder saw two
different resize implementations depending on modality. torchvision is now the single path, so
images and video frames are resized identically.
"""

import math
from typing import Optional, Union

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF
from transformers.image_processing_utils import BaseImageProcessor, BatchFeature
from transformers.image_utils import ImageInput, make_list_of_images, valid_images
from transformers.utils import TensorType


OPENAI_DATASET_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_DATASET_STD = (0.26862954, 0.26130258, 0.27577711)


# Side length of MoonViT's 2-D rope table (Rope2DPosEmb(dim, 512, 512) in
# modeling_moonvit.py). A patch grid must stay strictly under this on BOTH axes.
MAX_GRID = 512

# Above this many source pixels, box-reduce in uint8 BEFORE converting to float32.
#
# _preprocess converts to a tensor first and downscales second (see its docstring), so a
# 159 Mpx image becomes a 1.91 GB float32 CHW tensor plus bicubic/antialias intermediates
# -- roughly 4 GB transient -- only to be resized down to <=in_token_limit patches
# (~0.8 Mpx). That is what killed 64-node jobs 2175069 and 2219442: a deterministic cluster
# of 92-159 Mpx images arrives together, and with 8 train + 8 validation workers per rank
# resident the kernel OOM killer took the largest process on 9 (resp. 64) nodes.
#
# The value is PIL's own DecompressionBombWarning limit -- the same line the crash logs
# warned on -- chosen because it sits clear above the largest images in the document-heavy
# datasets (mmtab tops out near 43 Mpx), so nothing that trains today changes.
MAX_DECODE_PIXELS = 89_478_485

# Keep this many times the final patch-grid AREA after the box reduction, so the bicubic
# +antialias resize that follows still supersamples rather than point-samples.
PRESCALE_HEADROOM = 4


class MoonViTImageProcessor(BaseImageProcessor):
    """Resizes images/video frames to MoonViT's patch grid and returns per-image grid dims."""

    model_type = "moonvit"

    def __init__(
        self,
        patch_size: int = 14,
        pad_input: bool = False,
        image_mean: tuple[float, float, float] = OPENAI_DATASET_MEAN,
        image_std: tuple[float, float, float] = OPENAI_DATASET_STD,
        in_token_limit: int = 4096,
        merge_kernel_size: list[int, int] = [2, 2],
        min_token_limit: int | None = None,
        **kwargs,
    ):
        """
        Args:
            min_token_limit: Optional floor on an image's patch count. An image with fewer
                patches is upscaled (bicubic) to at least this many, unless the per-side rope
                cap binds first. ``None`` (the default, and what training uses) disables
                upscaling and reproduces the previous behaviour exactly. Must not exceed
                ``in_token_limit``. Video frames are sized by ``MoonViTVideoProcessor``'s own
                ``min_pixels`` and are unaffected.
        """
        super().__init__(**kwargs)
        if min_token_limit is not None and not 0 < min_token_limit <= in_token_limit:
            raise ValueError(f"min_token_limit must be in (0, in_token_limit={in_token_limit}], got {min_token_limit}")
        self.in_token_limit = in_token_limit
        self.min_token_limit = min_token_limit
        self.patch_size = patch_size
        self.pad_input = pad_input
        self.image_mean = image_mean
        self.image_std = image_std
        self.merge_kernel_size = merge_kernel_size

    def scaled_size(self, h: int, w: int, merge_kernel_size: list[int, int] = [2, 2]) -> tuple[int, int]:
        """Pre-alignment ``(h, w)`` that ``rescale`` resizes to, as pure arithmetic.

        Split out of ``rescale`` so the target can be computed from an image's ORIGINAL
        dimensions and handed back in. ``prescale_oversized`` shrinks the source before the
        float32 conversion, and the integer floor divisions below do not commute with that
        shrink: an 11148x10372 image yields a 66x61 patch grid directly but 66x62 via a
        box-reduced intermediate, which would emit more vision features than the token count
        predicted for the prompt and misalign ``masked_scatter``. Pinning the target to the
        original dimensions makes the reduction provably invisible to the output.

        Args:
            h: Source height in pixels.
            w: Source width in pixels.
            merge_kernel_size: MoonViT's ``[merge_h, merge_w]`` patch-merge kernel.

        Returns:
            The ``(height, width)`` to resize to, or ``(h, w)`` when no resize applies.
        """
        patch_size = self.patch_size

        # Two INDEPENDENT caps apply, and scaling for area alone does not satisfy the second:
        #   * area       -- total patches <= in_token_limit (the per-image token budget)
        #   * per-side   -- each side < MAX_GRID patches (the Rope2DPosEmb(dim, 512, 512) table)
        # An extreme aspect ratio can satisfy the area cap and still blow the per-side cap: a
        # 9045x118 table image scales to 575x7 = 4025 patches, inside the 4096 budget but past
        # the 512-patch side limit, so the guard below raised "Exceed pos emb". That exception
        # left one rank unable to produce a batch and the other 255 ranks died on the NCCL
        # watchdog -- it killed 64-node job 2200744 at iteration ~510. Scale by whichever
        # constraint binds harder so both hold.
        scale = 1.0
        if (w // patch_size) * (h // patch_size) > self.in_token_limit:
            scale = math.sqrt(self.in_token_limit / ((w // patch_size) * (h // patch_size)))
        # The alignment step below changes each side again, so the per-side budget has to be
        # expressed in PRE-alignment pixels, and the two alignment modes round opposite ways:
        #   * pad_input=False crops each side DOWN to a multiple of patch_size, which can only
        #     shrink the grid, so (MAX_GRID - 1) * patch_size is already safe.
        #   * pad_input=True (what qwen3_euro_vl_2b_hf actually ships) pads each side UP to a
        #     multiple of merge_kernel * patch_size. A side of 511 * 14 = 7154 px then pads to
        #     7168 px = exactly 512 patches and trips the guard anyway, so under padding the
        #     budget must additionally be rounded DOWN to that multiple (7140 px = 510 patches).
        max_side_px = (MAX_GRID - 1) * patch_size
        if self.pad_input:
            max_side_h = max_side_px - max_side_px % (merge_kernel_size[0] * patch_size)
            max_side_w = max_side_px - max_side_px % (merge_kernel_size[1] * patch_size)
        else:
            max_side_h = max_side_w = max_side_px
        if w * scale > max_side_w:
            scale = min(scale, max_side_w / w)
        if h * scale > max_side_h:
            scale = min(scale, max_side_h / h)
        if scale >= 1.0:
            return self._min_token_upscaled_size(h, w, max_side_h, max_side_w)
        # max(1, ...): a very thin side can round to 0 px under an aggressive scale (a
        # 39583x5 image scales to 7140x0), and TF.resize raises RuntimeError on a zero
        # dimension. Clamping keeps the degenerate case a (tiny) image instead of an
        # exception in a dataloader worker.
        return max(1, int(h * scale)), max(1, int(w * scale))

    def _min_token_upscaled_size(self, h: int, w: int, max_side_h: int, max_side_w: int) -> tuple[int, int]:
        """Upscale target for an image below ``min_token_limit`` patches, else ``(h, w)``.

        Each side is rounded UP to a whole patch, so the pre-alignment grid is
        ``ceil(h * up / p) * ceil(w * up / p) >= h * w * up**2 / p**2 = min_token_limit``: the floor
        holds in both pad modes, and alignment afterwards is a no-op (crop) or pads only to the
        merge block (pad). The scale is also floored at 1.0 because an image can cover
        ``min_token_limit`` patches by AREA yet floor to fewer, e.g. 447x461 px is 1051 patches of
        area but only 31x32 = 992 whole patches; there the sides are just rounded up to the next
        patch.

        Two guards keep the existing caps authoritative: each side is clamped to the per-side rope
        budget (so a sliver like 4000x5 widens only to 510 patches and stays under the floor), and
        if rounding up would push the grid past ``in_token_limit`` the image keeps its native size.

        Args:
            h: Source height in pixels.
            w: Source width in pixels.
            max_side_h: Per-side pixel budget for the height, as computed in ``scaled_size``.
            max_side_w: Per-side pixel budget for the width, as computed in ``scaled_size``.

        Returns:
            The ``(height, width)`` to resize to, or ``(h, w)`` when no upscale applies.
        """
        patch_size = self.patch_size
        if not self.min_token_limit or (h // patch_size) * (w // patch_size) >= self.min_token_limit:
            return h, w
        up = max(1.0, math.sqrt(self.min_token_limit * patch_size * patch_size / (h * w)))
        new_h = min(math.ceil(h * up / patch_size) * patch_size, max_side_h)
        new_w = min(math.ceil(w * up / patch_size) * patch_size, max_side_w)
        if (new_h // patch_size) * (new_w // patch_size) > self.in_token_limit:
            return h, w
        return new_h, new_w

    def rescale(
        self,
        image: torch.Tensor,
        merge_kernel_size: list[int, int] = [2, 2],
        target_size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Resize to the ``[min_token_limit, in_token_limit]`` patch budget, then align to the grid.

        Operates on a ``[C, H, W]`` tensor (torchvision bicubic), not PIL — see the module
        docstring for why this replaced the reference's PIL path.

        Args:
            image: ``[C, H, W]`` image tensor.
            merge_kernel_size: MoonViT's ``[merge_h, merge_w]`` patch-merge kernel.
            target_size: Pre-alignment ``(height, width)`` to resize to, overriding the one
                derived from ``image``. Callers that shrank the source first pass the size
                computed from the original dimensions so the output grid is unaffected;
                leaving it ``None`` reproduces the previous behaviour exactly.

        Returns:
            The resized and grid-aligned image tensor.
        """
        _, h, w = image.shape
        patch_size = self.patch_size
        new_h, new_w = target_size if target_size is not None else self.scaled_size(h, w, merge_kernel_size)
        if (new_h, new_w) != (h, w):
            image = TF.resize(image, [new_h, new_w], interpolation=TF.InterpolationMode.BICUBIC, antialias=True)
        if self.pad_input:
            _, new_h, new_w = image.shape
            pad_size_h = merge_kernel_size[0] * patch_size
            pad_size_w = merge_kernel_size[1] * patch_size

            pad_h = (pad_size_h - new_h % pad_size_h) % pad_size_h
            pad_w = (pad_size_w - new_w % pad_size_w) % pad_size_w

            image = TF.pad(image, [0, 0, pad_w, pad_h])
        else:
            _, new_h, new_w = image.shape
            new_w = new_w - new_w % patch_size
            new_h = new_h - new_h % patch_size
            image = TF.center_crop(image, [new_h, new_w])

        _, h, w = image.shape
        if w // patch_size >= MAX_GRID or h // patch_size >= MAX_GRID:
            # Unreachable via the scaling above; kept as a hard invariant on the rope table.
            raise ValueError(
                f"Exceed pos emb: grid {h // patch_size}x{w // patch_size} has a side >= {MAX_GRID} "
                f"(rope table is {MAX_GRID}x{MAX_GRID}); source image was {h}x{w} px"
            )

        return image

    def prescale_oversized(self, image: ImageInput) -> ImageInput:
        """Box-reduce a pathologically large PIL image in uint8, before the float32 conversion.

        A no-op for anything at or below ``MAX_DECODE_PIXELS`` and for non-PIL inputs, so
        every image that trains today takes the identical code path and produces identical
        pixels. Oversized images are reduced by the largest integer factor that still leaves
        ``PRESCALE_HEADROOM`` times the final grid area, then flow through the unchanged
        resize below; two-stage downscaling of a ~200x reduction is if anything better
        conditioned than one bicubic step.

        Args:
            image: The image about to be preprocessed. Only ``PIL.Image.Image`` is acted on.

        Returns:
            The reduced image, or ``image`` unchanged when no reduction applies.
        """
        if not isinstance(image, Image.Image):
            return image
        w, h = image.size
        if w * h <= MAX_DECODE_PIXELS:
            return image
        # Area the resize is heading for anyway: in_token_limit patches of patch_size px.
        # The per-side rope cap can only shrink it further, so this is an upper bound.
        target_area = self.in_token_limit * self.patch_size * self.patch_size
        factor = int(math.sqrt((w * h) / (PRESCALE_HEADROOM * target_area)))
        # Never let a side collapse: a reduce that takes a thin image below one merged patch
        # would destroy it outright rather than merely shrink it.
        min_side_px = 2 * self.patch_size * max(self.merge_kernel_size)
        factor = min(factor, min(w, h) // min_side_px)
        if factor < 2:
            return image
        return image.reduce(factor)

    def to_tensor(self, image: Image.Image) -> torch.Tensor:
        return TF.to_tensor(image.convert("RGB"))

    def normalize(self, image: torch.Tensor) -> torch.Tensor:
        return TF.normalize(image, self.image_mean, self.image_std)

    def patchify(self, image: torch.Tensor) -> tuple[torch.Tensor, list[int, int]]:
        patch_size = self.patch_size
        C, H, W = image.shape
        patches = image.reshape(C, H // patch_size, patch_size, W // patch_size, patch_size)
        patches = patches.permute(1, 3, 0, 2, 4)
        patches = patches.contiguous().view(-1, C, patch_size, patch_size)
        grid_hw = (H // patch_size, W // patch_size)
        return patches, grid_hw

    def _preprocess(self, image: ImageInput) -> tuple[torch.Tensor, list[int, int]]:
        """
        Preprocess image and patchify it.

        Tensor-converts FIRST so ``rescale`` never touches PIL (see module docstring). The one
        thing that runs before the conversion is ``prescale_oversized``, which is a no-op below
        ``MAX_DECODE_PIXELS`` and exists only to keep a pathological image from materialising a
        multi-gigabyte float32 tensor on its way to a sub-megapixel grid.

        Args:
            image (`ImageInput`):
                Image to preprocess. Expects pixel values ranging from 0 to 255. If pixel values range from 0 to 1, set `do_rescale=False`.

        Returns:
            patches: torch.Tensor
            grid_hw: list[int, int]
        """
        target_size = None
        if isinstance(image, Image.Image):
            source_w, source_h = image.size
            reduced = self.prescale_oversized(image)
            if reduced is not image:
                # Pin the resize target to the ORIGINAL dimensions: the reduction must not be
                # able to move the patch grid by a row. See scaled_size.
                target_size = self.scaled_size(source_h, source_w, self.merge_kernel_size)
                image = reduced
        image = self.to_tensor(image)
        image = self.rescale(image, self.merge_kernel_size, target_size=target_size)
        image = self.normalize(image)
        patches, grid_hw = self.patchify(image)
        return patches, grid_hw

    def preprocess(
        self,
        images: ImageInput,
        return_tensors: Optional[Union[str, TensorType]] = None,
    ) -> BatchFeature:
        images = make_list_of_images(images)

        if not valid_images(images):
            raise ValueError(
                "Invalid image type. Must be of type PIL.Image.Image, numpy.ndarray, "
                "torch.Tensor, tf.Tensor or jax.ndarray."
            )

        pixel_values, image_grid_hws = [], []
        for image in images:
            patches, image_grid_hw = self._preprocess(image)
            pixel_values.append(patches)
            image_grid_hws.append(image_grid_hw)
        pixel_values = torch.concat(pixel_values, dim=0)
        image_grid_hws = np.array(image_grid_hws)
        data = {"pixel_values": pixel_values, "image_grid_hws": image_grid_hws}

        return BatchFeature(data=data, tensor_type=return_tensors)
