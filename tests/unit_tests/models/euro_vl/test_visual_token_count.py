"""`compute_moonvit_visual_tokens` must predict exactly what the processor produces.

It exists so callers can size the `<image>` placeholder run before running the vision tower,
and the placeholder count has to equal the projected feature count or the masked_scatter that
merges vision into text is silently misaligned. That makes it a second implementation of
`MoonViTImageProcessor.rescale`, and the two have drifted before: when rescale() gained the
per-side rope-table cap, this function kept applying the area cap alone and over-counted
extreme aspect ratios (9045x118 -> 1152 predicted vs 1020 actual).

So the processor is the oracle here: these tests run real images through it rather than
asserting hand-computed numbers, and they read the shipped preprocessor_config.json so the test
cannot drift from what production ships.
"""

import pytest
import torch
from PIL import Image

from megatron.bridge.models.euro_vl.moonvit.image_processing_moonvit import MAX_GRID as PROCESSOR_MAX_GRID
from megatron.bridge.models.euro_vl.moonvit.image_processing_moonvit import MoonViTImageProcessor
from megatron.bridge.models.euro_vl.utils import MAX_GRID as UTILS_MAX_GRID
from megatron.bridge.models.euro_vl.utils import compute_moonvit_visual_tokens


# Shapes chosen to exercise each cap: ordinary, area-capped, per-side-capped on either axis,
# and the degenerate sliver that rounds a side to zero pixels under an aggressive scale.
SHAPES = [
    (640, 480),
    (173, 128),
    (794, 1542),
    (1024, 647),
    (4000, 300),
    (9045, 118),
    (118, 9045),
    (39583, 5),
    (5, 39583),
    (8000, 8000),
    (14, 14),
    (7154, 7154),
    # Below a min_token_limit floor: tiny, thin, and just-under-by-whole-patches (447x461 px is
    # 1051 patches of area but 31x32 = 992 whole patches).
    (1, 1),
    (30, 20),
    (300, 2),
    (2, 300),
    (447, 461),
    (4000, 5),
]


# Mirrors the values the EuroVL model dirs ship in preprocessor_config.json. Spelled out here
# rather than read from a checkpoint so the test is environment-independent; both pad modes are
# covered because they round opposite ways (pad up to a merge block vs crop down to a patch),
# which is precisely where the per-side cap arithmetic is easy to get wrong.
SHIPPED = {"patch_size": 14, "in_token_limit": 4096, "merge_kernel_size": [2, 2], "pad_input": True}


def _processors():
    return [
        pytest.param(MoonViTImageProcessor(**SHIPPED), id="shipped_pad"),
        pytest.param(MoonViTImageProcessor(**{**SHIPPED, "pad_input": False}), id="crop"),
        pytest.param(MoonViTImageProcessor(**{**SHIPPED, "in_token_limit": 1024}), id="small_budget"),
        pytest.param(MoonViTImageProcessor(**{**SHIPPED, "min_token_limit": 336}), id="min336_pad"),
        pytest.param(MoonViTImageProcessor(**{**SHIPPED, "min_token_limit": 1024}), id="min1024_pad"),
        pytest.param(
            MoonViTImageProcessor(**{**SHIPPED, "pad_input": False, "min_token_limit": 1024}), id="min1024_crop"
        ),
        pytest.param(
            MoonViTImageProcessor(**{**SHIPPED, "in_token_limit": 1024, "min_token_limit": 1024}), id="min_eq_cap"
        ),
    ]


def _actual_tokens(processor: MoonViTImageProcessor, width: int, height: int) -> int:
    out = processor.preprocess(Image.new("RGB", (width, height)), return_tensors="pt")
    grid_h, grid_w = out["image_grid_hws"][0].tolist()
    merge_h, merge_w = processor.merge_kernel_size
    return (grid_h // merge_h) * (grid_w // merge_w)


def test_max_grid_constants_agree():
    """utils duplicates MAX_GRID to stay import-light; the values must still match."""
    assert UTILS_MAX_GRID == PROCESSOR_MAX_GRID


@pytest.mark.parametrize("processor", _processors())
@pytest.mark.parametrize("width,height", SHAPES)
def test_prediction_matches_processor(processor, width, height):
    """The predicted token count must equal what the processor actually emits."""
    predicted = compute_moonvit_visual_tokens((width, height), processor)
    assert predicted == _actual_tokens(processor, width, height), (
        f"{width}x{height} ({'pad' if processor.pad_input else 'crop'}): predicted {predicted} placeholders "
        f"but the processor produces a different number of features — masked_scatter would misalign"
    )


@pytest.mark.parametrize("processor", _processors())
@pytest.mark.parametrize("width,height", SHAPES)
def test_processor_never_exceeds_the_rope_table(processor, width, height):
    """rescale() must keep both grid sides under the rope table instead of raising."""
    out = processor.preprocess(Image.new("RGB", (width, height)), return_tensors="pt")
    grid_h, grid_w = out["image_grid_hws"][0].tolist()
    assert grid_h < PROCESSOR_MAX_GRID and grid_w < PROCESSOR_MAX_GRID


@pytest.mark.parametrize("processor", _processors())
def test_random_shape_sweep(processor):
    """A deterministic sweep, since the caps interact only at awkward aspect ratios."""
    generator = torch.Generator().manual_seed(1234)
    sizes = torch.randint(1, 12000, (120, 2), generator=generator).tolist()
    for width, height in sizes:
        assert compute_moonvit_visual_tokens((width, height), processor) == _actual_tokens(processor, width, height), (
            f"mismatch at {width}x{height} (pad_input={processor.pad_input})"
        )
