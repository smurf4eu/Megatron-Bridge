"""`MoonViTImageProcessor(min_token_limit=N)` upscales small images to at least N patches.

Small images starve the model of visual tokens: at iter_18615 OCRBench KIE scores 11.1% on images
of 64-256 patches vs 68.6% at >=1024, and Qwen3-VL upscales anything below ~334 of our patches.
The floor is opt-in (exported eval dirs set it in preprocessor_config.json); with it unset the
processor must behave exactly as before, since every trained checkpoint saw that behaviour.
Token-count agreement with `compute_moonvit_visual_tokens` is covered in test_visual_token_count.py.
"""

import pytest
import torch
from PIL import Image

from megatron.bridge.models.euro_vl.moonvit.image_processing_moonvit import MAX_GRID, MoonViTImageProcessor


pytestmark = pytest.mark.unit

SHIPPED = {"patch_size": 14, "in_token_limit": 4096, "merge_kernel_size": [2, 2], "pad_input": True}

SMALL_SHAPES = [(1, 1), (14, 14), (30, 20), (173, 128), (200, 60), (447, 461), (300, 2), (2, 300)]


def _grid(processor: MoonViTImageProcessor, width: int, height: int) -> tuple[int, int]:
    out = processor.preprocess(Image.new("RGB", (width, height)), return_tensors="pt")
    grid_h, grid_w = out["image_grid_hws"][0].tolist()
    return grid_h, grid_w


def _random_image(width: int, height: int, seed: int) -> Image.Image:
    generator = torch.Generator().manual_seed(seed)
    pixels = torch.randint(0, 256, (height, width, 3), generator=generator, dtype=torch.uint8)
    return Image.fromarray(pixels.numpy())


def test_default_is_off():
    """Unset means no floor: a 30x20 image is only padded to whole merge blocks (56x28 px)."""
    processor = MoonViTImageProcessor(**SHIPPED)
    assert processor.min_token_limit is None
    assert processor.scaled_size(20, 30) == (20, 30)
    assert _grid(processor, 30, 20) == (2, 4)


@pytest.mark.parametrize("min_token_limit", [336, 1024])
@pytest.mark.parametrize("pad_input", [True, False])
@pytest.mark.parametrize("width,height", SMALL_SHAPES)
def test_small_images_reach_the_floor(min_token_limit, pad_input, width, height):
    """Every image whose aspect ratio fits the rope table ends up with >= min_token_limit patches."""
    processor = MoonViTImageProcessor(**{**SHIPPED, "pad_input": pad_input, "min_token_limit": min_token_limit})
    grid_h, grid_w = _grid(processor, width, height)
    assert grid_h * grid_w >= min_token_limit
    assert grid_h < MAX_GRID and grid_w < MAX_GRID


@pytest.mark.parametrize("pad_input", [True, False])
def test_upscale_never_exceeds_the_caps(pad_input):
    """The floor must not override in_token_limit or the per-side rope cap, at any shape."""
    processor = MoonViTImageProcessor(**{**SHIPPED, "pad_input": pad_input, "min_token_limit": 1024})
    generator = torch.Generator().manual_seed(4321)
    sizes = torch.randint(1, 600, (200, 2), generator=generator).tolist() + [[4000, 5], [5, 4000], [39583, 5]]
    patch_size = processor.patch_size
    for width, height in sizes:
        new_h, new_w = processor.scaled_size(height, width, processor.merge_kernel_size)
        assert (new_h // patch_size) * (new_w // patch_size) <= processor.in_token_limit, (width, height)
        grid_h, grid_w = _grid(processor, width, height)
        assert grid_h < MAX_GRID and grid_w < MAX_GRID, (width, height)


def test_sliver_is_clamped_by_the_rope_cap():
    """A 4000x5 sliver can only widen to the per-side budget, so it stays under the floor."""
    processor = MoonViTImageProcessor(**{**SHIPPED, "min_token_limit": 1024})
    grid_h, grid_w = _grid(processor, 4000, 5)
    assert grid_w == MAX_GRID - 2  # 7140 px budget under pad_input = 510 patches
    assert grid_h == 2


def test_upscale_preserves_aspect_ratio():
    """Sides are scaled together; rounding up to a whole patch moves each by under one patch."""
    processor = MoonViTImageProcessor(**{**SHIPPED, "min_token_limit": 1024})
    new_h, new_w = processor.scaled_size(128, 173, processor.merge_kernel_size)
    up = new_w / 173
    assert abs(new_h - 128 * up) < processor.patch_size


@pytest.mark.parametrize("pad_input", [True, False])
@pytest.mark.parametrize("width,height", [(640, 480), (1024, 647), (448, 448), (8000, 8000), (4000, 300)])
def test_images_at_or_above_the_floor_are_untouched(pad_input, width, height):
    """Images that already have >= min_token_limit patches produce byte-identical pixels."""
    image = _random_image(width, height, seed=width * 7 + height)
    default = MoonViTImageProcessor(**{**SHIPPED, "pad_input": pad_input})
    floored = MoonViTImageProcessor(**{**SHIPPED, "pad_input": pad_input, "min_token_limit": 1024})
    a = default.preprocess(image, return_tensors="pt")
    b = floored.preprocess(image, return_tensors="pt")
    assert torch.equal(a["image_grid_hws"], b["image_grid_hws"])
    assert torch.equal(a["pixel_values"], b["pixel_values"])


def test_survives_a_config_round_trip():
    """Exported dirs set the floor in preprocessor_config.json, so it must round-trip."""
    processor = MoonViTImageProcessor(**{**SHIPPED, "min_token_limit": 336})
    restored = MoonViTImageProcessor.from_dict(processor.to_dict())
    assert restored.min_token_limit == 336


@pytest.mark.parametrize("bad", [0, -1, 4097])
def test_rejects_out_of_range_floor(bad):
    """A floor above in_token_limit would contradict the cap; a non-positive one is a typo."""
    with pytest.raises(ValueError, match="min_token_limit"):
        MoonViTImageProcessor(**{**SHIPPED, "min_token_limit": bad})
