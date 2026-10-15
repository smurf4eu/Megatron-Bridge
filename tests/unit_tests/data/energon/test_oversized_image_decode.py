"""Oversized-image handling on the decode -> preprocess path.

Regression cover for the host-RAM OOM that killed 64-node jobs 2175069 and 2219442: a
deterministic cluster of 92-159 Mpx images reached MoonViT's ``_preprocess``, which converts
to float32 at full resolution before downscaling, so one image cost multiple GB of transient
on its way to a sub-megapixel patch grid. The dataloader workers were SIGKILLed by the kernel.

The two guards under test must be *conditional*: anything at or below the limit has to take
the identical code path it took before, byte for byte, or the change silently alters training
data for every image in the mixture.
"""

import io

import pytest
import torch
from PIL import Image

from megatron.bridge.data.energon.euro_vl_task_encoder import _MAX_DECODE_PIXELS, _decode_image
from megatron.bridge.models.euro_vl.moonvit import image_processing_moonvit as ipm
from megatron.bridge.models.euro_vl.moonvit.image_processing_moonvit import (
    MAX_DECODE_PIXELS,
    MoonViTImageProcessor,
)


def _processor(pad_input=True):
    return MoonViTImageProcessor(patch_size=14, pad_input=pad_input, in_token_limit=4096, merge_kernel_size=[2, 2])


def _image(w, h):
    """A deterministic non-uniform image, so a resize that drops content is detectable."""
    g = torch.arange(h * w, dtype=torch.uint8).reshape(h, w) % 251
    return Image.fromarray(torch.stack([g, (g * 2) % 251, (g * 3) % 251], dim=-1).numpy(), mode="RGB")


def test_decode_limit_matches_processor_limit():
    """The task encoder duplicates the constant; it must not drift from the processor's."""
    assert _MAX_DECODE_PIXELS == MAX_DECODE_PIXELS


@pytest.mark.parametrize("size", [(64, 64), (1024, 768), (4000, 3000), (9045, 118)])
def test_prescale_is_identity_below_limit(size):
    """Every image the mixture actually contains must come through untouched."""
    img = _image(*size)
    out = _processor().prescale_oversized(img)
    assert out is img


@pytest.mark.parametrize("pad_input", [True, False])
def test_preprocess_unchanged_below_limit(pad_input, monkeypatch):
    """End-to-end: patches are bit-identical with the guard present vs. bypassed."""
    proc = _processor(pad_input)
    img = _image(600, 400)
    patches_with_guard, grid_with_guard = proc._preprocess(img)

    monkeypatch.setattr(ipm.MoonViTImageProcessor, "prescale_oversized", lambda self, image: image)
    patches_bypassed, grid_bypassed = _processor(pad_input)._preprocess(img)

    assert grid_with_guard == grid_bypassed
    assert torch.equal(patches_with_guard, patches_bypassed)


def test_prescale_reduces_above_limit(monkeypatch):
    """Above the limit the image shrinks, and by enough to matter.

    13.2 Mpx is the smallest size that can lose a factor of 2 while keeping
    ``PRESCALE_HEADROOM`` times the real 4096-patch target area, so the test exercises the
    shipped constants rather than a toy ``in_token_limit``.
    """
    monkeypatch.setattr(ipm, "MAX_DECODE_PIXELS", 500_000)
    proc = _processor()
    img = _image(4400, 3000)
    out = proc.prescale_oversized(img)

    assert out.size != img.size
    assert out.size[0] * out.size[1] < img.size[0] * img.size[1]
    # Still comfortably above the final grid, so the bicubic resize supersamples.
    assert out.size[0] * out.size[1] >= ipm.PRESCALE_HEADROOM * proc.in_token_limit * proc.patch_size**2


def test_prescale_preserves_final_grid(monkeypatch):
    """The reduction must not change what MoonViT ends up seeing: same patch grid."""
    img = _image(4400, 3000)
    grid_unreduced = _processor()._preprocess(img)[1]

    monkeypatch.setattr(ipm, "MAX_DECODE_PIXELS", 500_000)
    patches, grid_reduced = _processor()._preprocess(img)

    assert grid_reduced == grid_unreduced
    assert torch.isfinite(patches).all()


@pytest.mark.parametrize("pad_input", [True, False])
def test_prescale_preserves_final_grid_over_a_sweep(pad_input, monkeypatch):
    """The grid must survive the reduction at every aspect ratio, not just a lucky one.

    A reduction that moves the grid by a single row emits more vision features than the
    prompt reserved ``<image>`` placeholders for, which misaligns ``masked_scatter``. That
    is exactly what the first cut of this guard did at 11148x10372 (990 tokens -> 1023).
    ``in_token_limit`` is lowered so modest test images still trigger a real reduction.
    """
    proc = MoonViTImageProcessor(patch_size=14, pad_input=pad_input, in_token_limit=256, merge_kernel_size=[2, 2])
    generator = torch.Generator().manual_seed(20261009)
    sizes = torch.randint(120, 1500, (24, 2), generator=generator).tolist()

    for w, h in sizes:
        img = _image(w, h)
        monkeypatch.setattr(ipm, "MAX_DECODE_PIXELS", 10**12)  # guard off
        grid_unreduced = proc._preprocess(img)[1]
        monkeypatch.setattr(ipm, "MAX_DECODE_PIXELS", 20_000)  # guard on
        grid_reduced = proc._preprocess(img)[1]
        assert grid_reduced == grid_unreduced, f"grid moved at {w}x{h} (pad_input={pad_input})"


def test_rescale_target_size_overrides_the_derived_one():
    """rescale must honour an explicit target; that is the whole mechanism behind the fix."""
    proc = _processor(pad_input=False)
    img = torch.zeros(3, 400, 600)

    default = proc.rescale(img.clone(), proc.merge_kernel_size)
    pinned = proc.rescale(img.clone(), proc.merge_kernel_size, target_size=(140, 280))

    # Under the token budget, so no resize -- only the crop to a whole patch grid.
    assert default.shape[1:] == (400 - 400 % 14, 600 - 600 % 14)
    assert pinned.shape[1:] == (140, 280)  # already patch-aligned, so the target survives


def test_prescale_never_collapses_a_thin_image(monkeypatch):
    """A reduce big enough to take a thin side below one merged patch would destroy it.

    An extreme-aspect image has few pixels for its width, so the headroom rule alone already
    declines to reduce it; the min-side clamp is the second line of defence. Either way the
    image must come back intact.
    """
    monkeypatch.setattr(ipm, "MAX_DECODE_PIXELS", 10_000)
    img = _image(40_000, 20)
    out = _processor().prescale_oversized(img)
    assert out.size == (40_000, 20)


def _jpeg_bytes(w, h):
    buf = io.BytesIO()
    _image(w, h).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_decode_image_exact_below_limit():
    """Below the limit the decode is the plain full-resolution one."""
    raw = _jpeg_bytes(640, 480)
    assert _decode_image(raw).size == (640, 480)
    assert _decode_image(raw).mode == "RGB"


def test_decode_image_drafts_above_limit(monkeypatch):
    """Above the limit the JPEG decoder itself returns a smaller buffer."""
    import megatron.bridge.data.energon.euro_vl_task_encoder as te

    monkeypatch.setattr(te, "_MAX_DECODE_PIXELS", 20_000)
    raw = _jpeg_bytes(1600, 1200)  # 1.92 Mpx, ~96x the patched limit
    out = te._decode_image(raw)

    assert out.size[0] * out.size[1] < 1600 * 1200
    # draft() only offers 1/2, 1/4, 1/8 and rounds up, so it never undershoots the request.
    assert out.size[0] * out.size[1] >= 20_000 / 4
    assert out.mode == "RGB"


def test_decode_image_non_jpeg_is_unchanged(monkeypatch):
    """draft() is a no-op for PNG; the guard must not corrupt or drop such images."""
    import megatron.bridge.data.energon.euro_vl_task_encoder as te

    monkeypatch.setattr(te, "_MAX_DECODE_PIXELS", 20_000)
    buf = io.BytesIO()
    _image(400, 300).save(buf, format="PNG")
    out = te._decode_image(buf.getvalue())

    assert out.size == (400, 300)
    assert out.mode == "RGB"
