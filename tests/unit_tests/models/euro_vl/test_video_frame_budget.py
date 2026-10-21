"""The video frame planner must never plan more frames than the pixel budget can hold once the
resize has snapped each frame to the grid (a frame below ``min_pixels`` is upscaled with its
sides rounded UP, so it can exceed ``total_pixels / n``)."""

import pytest

from megatron.bridge.models.euro_vl.moonvit.video_processing_moonvit import MoonViTVideoProcessor, _smart_resize


def _processor(*, merge: int, min_pixels: int, max_frames: int, seq_length: int = 8192) -> MoonViTVideoProcessor:
    vp = MoonViTVideoProcessor(
        patch_size=14,
        in_token_limit=4096,
        merge_kernel_size=[merge, merge],
        pad_input=True,
        fps=1.0,
        min_frames=2,
        max_frames=max_frames,
        min_pixels=min_pixels,
        max_pixels=802_816,
    )
    vp.total_pixels = int(0.85 * seq_length * vp._merge_factor**2)
    return vp


def _planned_pixels(vp: MoonViTVideoProcessor, duration: float, h: int, w: int) -> tuple[int, int]:
    n = vp.plan_num_frames(duration, int(duration * 30), native_hw=(h, w))
    new_h, new_w = _smart_resize(
        h, w, factor=vp._merge_factor, min_pixels=vp.min_pixels, max_pixels=vp.per_frame_cap_pixels(n)
    )
    return n, n * new_h * new_w


CAP = dict(merge=3, min_pixels=142_884, max_frames=128)
BASE = dict(merge=2, min_pixels=40_000, max_frames=64)


@pytest.mark.unit
class TestFrameBudget:
    @pytest.mark.parametrize(
        "hw", [(240, 320), (288, 352), (144, 176), (480, 640), (720, 1280), (1080, 1920), (100, 3000)]
    )
    def test_cap_policy_never_overruns_the_budget(self, hw):
        vp = _processor(**CAP)
        n, pixels = _planned_pixels(vp, 180.0, *hw)
        assert pixels <= vp.total_pixels, (hw, n, pixels)
        assert n >= 2

    def test_low_res_clip_gets_fewer_frames_not_more_tokens(self):
        """320x240 at the 378x378 floor snaps up to 336x462 (155,232 px), so 85 frames would
        overrun; the planner lowers the count instead."""
        vp = _processor(**CAP)
        n_blind = vp.plan_num_frames(180.0, 5400)
        n, pixels = _planned_pixels(vp, 180.0, 240, 320)
        assert n_blind == 85
        assert n < n_blind
        assert pixels <= vp.total_pixels

    def test_hd_clip_keeps_the_full_plan(self):
        vp = _processor(**CAP)
        assert vp.plan_num_frames(180.0, 5400, native_hw=(720, 1280)) == vp.plan_num_frames(180.0, 5400)

    @pytest.mark.parametrize("hw", [(240, 320), (144, 176), (480, 640), (720, 1280), (1080, 1920)])
    def test_base_policy_is_unchanged_by_the_size_check(self, hw):
        """Today's 2x2 policy caps at 64 frames well below its pixel budget, so knowing the native
        size must not change its plan."""
        vp = _processor(**BASE)
        assert vp.plan_num_frames(180.0, 5400, native_hw=hw) == vp.plan_num_frames(180.0, 5400) == 64
        assert vp.plan_num_frames(20.0, 600, native_hw=hw) == 20

    def test_sample_frame_indices_passes_the_size_through(self):
        vp = _processor(**CAP)
        idx_blind = vp.sample_frame_indices(180.0, 5400)
        idx = vp.sample_frame_indices(180.0, 5400, native_hw=(240, 320))
        assert len(idx) < len(idx_blind) == 85
        assert idx == sorted(set(idx)) and idx[0] == 0 and idx[-1] == 5399

    def test_bad_native_size_raises(self):
        vp = _processor(**CAP)
        with pytest.raises(ValueError, match="positive"):
            vp.plan_num_frames(10.0, 300, native_hw=(0, 320))
