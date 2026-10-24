"""Unit tests for CornerAttentionPool: window gathering, the step-0 corner-mean guarantee, the
learned position bias, gradients, and input validation."""

import pytest
import torch

from megatron.bridge.models.euro_vl.corner_attention_pool import CornerAttentionPool


DIM = 16
HEADS = 4


def _pool(**kwargs) -> CornerAttentionPool:
    torch.manual_seed(0)
    return CornerAttentionPool(dim=DIM, num_heads=HEADS, **kwargs)


def _frame(h: int, w: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(h * w, DIM, generator=g)


def _corner_means(frame: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Reference: per 3x3 window, the plain mean of each overlapping 2x2 corner, glued TL|TR|BL|BR."""
    grid = frame.view(h, w, DIM)
    out = []
    for r in range(0, h, 3):
        for c in range(0, w, 3):
            win = grid[r : r + 3, c : c + 3]  # [3, 3, DIM]
            corners = [win[0:2, 0:2], win[0:2, 1:3], win[1:3, 0:2], win[1:3, 1:3]]
            out.append(torch.cat([x.reshape(4, DIM).mean(0) for x in corners]))
    return torch.stack(out)


@pytest.mark.unit
class TestShapes:
    def test_one_frame(self):
        pool = _pool()
        out = pool(_frame(6, 9), torch.tensor([[6, 9]]))
        assert out.shape == (2 * 3, 4 * DIM)

    def test_frames_with_different_grids_are_concatenated_in_order(self):
        pool = _pool()
        a, b = _frame(3, 3, seed=1), _frame(6, 3, seed=2)
        joint = pool(torch.cat([a, b]), torch.tensor([[3, 3], [6, 3]]))
        separate = torch.cat([pool(a, torch.tensor([[3, 3]])), pool(b, torch.tensor([[6, 3]]))])
        torch.testing.assert_close(joint, separate)

    def test_empty_input(self):
        pool = _pool()
        out = pool(torch.zeros(0, DIM), torch.zeros(0, 2, dtype=torch.long))
        assert out.shape == (0, 4 * DIM)

    def test_window_layout_matches_row_major_patch_order(self):
        """Window k of a 3x6 frame holds patches 0,1,2,6,7,8,12,13,14 (+3k on the column)."""
        pool = _pool()
        frame = torch.arange(18, dtype=torch.float32).view(18, 1).expand(18, DIM).clone()
        win = pool.windows(frame, torch.tensor([[3, 6]]))
        assert win[0, :, 0].tolist() == [0, 1, 2, 6, 7, 8, 12, 13, 14]
        assert win[1, :, 0].tolist() == [3, 4, 5, 9, 10, 11, 15, 16, 17]


@pytest.mark.unit
class TestInitialisation:
    def test_step0_is_the_corner_mean(self):
        """Identity values/outputs, zero keys and the -8 outside bias make the pooled token the
        corner average, up to the ~3e-4 weight each outside patch keeps (so the bias can learn)."""
        pool = _pool()
        h, w = 6, 9
        frame = _frame(h, w)
        out = pool(frame, torch.tensor([[h, w]]))
        ref = _corner_means(frame, h, w)
        torch.testing.assert_close(out, ref, rtol=0, atol=5e-3)
        # ...and clearly NOT the full-window mean.
        full = frame.view(2, 3, 3, 3, DIM).permute(0, 2, 1, 3, 4).reshape(6, 9, DIM).mean(1).repeat(1, 4)
        assert (out - full).abs().max() > 0.05

    def test_outside_patches_get_negligible_weight(self):
        pool = _pool()
        inside = pool.corner_mean > 0
        bias = pool.pos_bias.detach()
        assert torch.all(bias[inside.unsqueeze(1).expand_as(bias)] == 0)
        assert torch.all(bias[~inside.unsqueeze(1).expand_as(bias)] == -8.0)
        weights = torch.softmax(bias, dim=-1)
        assert weights[inside.unsqueeze(1).expand_as(bias)].min() > 0.249
        assert weights[~inside.unsqueeze(1).expand_as(bias)].max() < 1e-3

    def test_corner_definitions(self):
        pool = _pool()
        members = [sorted((pool.corner_mean[c] > 0).nonzero().flatten().tolist()) for c in range(4)]
        assert members == [[0, 1, 3, 4], [1, 2, 4, 5], [3, 4, 6, 7], [4, 5, 7, 8]]

    def test_reset_parameters_is_idempotent(self):
        pool = _pool()
        before = {k: v.clone() for k, v in pool.state_dict().items()}
        with torch.no_grad():
            for p in pool.parameters():
                p.add_(1.0)
        pool.reset_parameters()
        for k, v in pool.state_dict().items():
            if "q_proj" in k:
                continue  # default (random) init, re-drawn
            torch.testing.assert_close(v, before[k])


@pytest.mark.unit
class TestLearning:
    def test_gradients_reach_every_parameter(self):
        pool = _pool()
        frame = _frame(3, 6)
        out = pool(frame, torch.tensor([[3, 6]]))
        out.pow(2).sum().backward()
        for name, p in pool.named_parameters():
            assert p.grad is not None, name
        # Keys start at zero, so the scores depend on k only through q: q_proj gets no gradient
        # on the very first step (nothing to multiply it with), k_proj does.
        assert pool.k_proj.weight.grad.abs().sum() > 0
        assert pool.pos_bias.grad.abs().sum() > 0

    def test_opening_the_bias_lets_a_corner_use_the_whole_window(self):
        pool = _pool()
        frame = _frame(3, 3)
        grid = torch.tensor([[3, 3]])
        with torch.no_grad():
            pool.pos_bias.zero_()
        out = pool(frame, grid)
        full_mean = frame.mean(0)
        for c in range(4):
            torch.testing.assert_close(out[0, c * DIM : (c + 1) * DIM], full_mean, rtol=0, atol=1e-5)

    def test_content_dependent_weights(self):
        """With a non-zero key projection the weights follow content, not just position."""
        pool = _pool()
        with torch.no_grad():
            pool.k_proj.weight.copy_(torch.eye(DIM) * 4.0)
            pool.pos_bias.zero_()
        frame = torch.zeros(9, DIM)
        frame[2] = 3.0  # one patch stands out
        out = pool(frame, torch.tensor([[3, 3]]))
        # Every corner's query is a mean containing or near the hot patch; the output must lean
        # towards it, i.e. exceed the full-window mean (3/9 per feature).
        assert out[0, :DIM].mean() > 3.0 / 9


@pytest.mark.unit
class TestValidation:
    @pytest.mark.parametrize("grid", [(4, 6), (6, 5), (2, 2)])
    def test_grid_not_multiple_of_window_raises(self, grid):
        pool = _pool()
        h, w = grid
        with pytest.raises(ValueError, match="multiple of the pooling window"):
            pool(_frame(h, w), torch.tensor([[h, w]]))

    def test_patch_count_mismatch_raises(self):
        pool = _pool()
        with pytest.raises(ValueError, match="patches"):
            pool(_frame(3, 3), torch.tensor([[3, 6]]))
        with pytest.raises(ValueError, match="patches"):
            pool(_frame(6, 6), torch.tensor([[3, 3]]))

    def test_unsupported_window_raises(self):
        with pytest.raises(ValueError, match="window=3"):
            CornerAttentionPool(dim=DIM, num_heads=HEADS, window=2)

    def test_heads_must_divide_dim(self):
        with pytest.raises(ValueError, match="divisible"):
            CornerAttentionPool(dim=DIM, num_heads=3)

    def test_bf16_runs_and_matches_fp32(self):
        pool = _pool()
        frame = _frame(3, 6)
        grid = torch.tensor([[3, 6]])
        ref = pool(frame, grid)
        out = pool.to(torch.bfloat16)(frame.to(torch.bfloat16), grid)
        assert out.dtype == torch.bfloat16
        torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


def _video(t: int, h: int, w: int, seed: int) -> torch.Tensor:
    return torch.cat([_frame(h, w, seed=seed * 100 + i) for i in range(t)])


def _temporal_pair():
    """A plain pool and a temporal pool with identical shared weights."""
    base = _pool()
    temporal = _pool(temporal=True)
    temporal.load_state_dict(base.state_dict(), strict=False)
    return base, temporal


def _randomize_temporal(pool: CornerAttentionPool, seed: int = 1) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        pool.kt_proj.weight.copy_(torch.randn(DIM, DIM, generator=g))
        pool.vt_proj.weight.copy_(torch.randn(DIM, DIM, generator=g))


@pytest.mark.unit
class TestTemporal:
    """CAP-T: frame-to-frame change into keys and values, zero-init."""

    def _pack(self):
        # Two videos in one pack: 3 frames of 6x6, then 2 frames of 3x9.
        feats = torch.cat([_video(3, 6, 6, seed=1), _video(2, 3, 9, seed=2)])
        grids = torch.tensor([[6, 6]] * 3 + [[3, 9]] * 2)
        return feats, grids, torch.tensor([3, 2])

    def test_step0_equals_the_base_pool_exactly(self):
        base, temporal = _temporal_pair()
        feats, grids, fpv = self._pack()
        assert torch.equal(temporal(feats, grids, frames_per_video=fpv), base(feats, grids))

    def test_new_weights_start_at_zero_and_reset_keeps_them_zero(self):
        pool = _pool(temporal=True)
        _randomize_temporal(pool)
        pool.reset_parameters()
        assert pool.kt_proj.weight.abs().sum() == 0 and pool.vt_proj.weight.abs().sum() == 0
        assert pool.kt_proj.bias is None and pool.vt_proj.bias is None

    def test_first_frame_of_each_video_has_zero_delta(self):
        pool = _pool(temporal=True)
        feats, grids, fpv = self._pack()
        delta = pool.frame_deltas(feats, grids, fpv)
        assert torch.equal(delta[:36], torch.zeros(36, DIM))  # video 1, frame 1 (6x6)
        assert torch.equal(delta[108:135], torch.zeros(27, DIM))  # video 2, frame 1 (3x9)
        torch.testing.assert_close(delta[36:72], feats[36:72] - feats[0:36])  # frame 2 - frame 1
        torch.testing.assert_close(delta[135:162], feats[135:162] - feats[108:135])

    def test_videos_do_not_leak_into_each_other(self):
        pool = _pool(temporal=True)
        _randomize_temporal(pool)
        a, b = _video(3, 6, 6, seed=1), _video(2, 6, 6, seed=2)
        grids = torch.tensor([[6, 6]] * 5)
        ab = pool(torch.cat([a, b]), grids, frames_per_video=torch.tensor([3, 2]))
        ba = pool(torch.cat([b, a]), grids, frames_per_video=torch.tensor([2, 3]))
        wa, wb = 3 * 4, 2 * 4  # 4 windows per 6x6 frame
        torch.testing.assert_close(ab[:wa], ba[wb:])
        torch.testing.assert_close(ab[wa:], ba[:wb])
        alone = pool(a, grids[:3], frames_per_video=torch.tensor([3]))
        torch.testing.assert_close(ab[:wa], alone)

    def test_single_frame_video_equals_the_base_pool(self):
        base, temporal = _temporal_pair()
        _randomize_temporal(temporal)
        f = _frame(6, 9)
        torch.testing.assert_close(
            temporal(f, torch.tensor([[6, 9]]), frames_per_video=torch.tensor([1])), base(f, torch.tensor([[6, 9]]))
        )

    def test_reversed_clip_differs_only_with_temporal_weights(self):
        base, temporal = _temporal_pair()
        frames = [_frame(6, 6, seed=s) for s in range(3)]
        fwd, rev = torch.cat(frames), torch.cat(frames[::-1])
        grids, fpv = torch.tensor([[6, 6]] * 3), torch.tensor([3])
        # Base / zero-init: each frame's tokens depend only on that frame, so reversal just reorders them.
        out_f, out_r = temporal(fwd, grids, frames_per_video=fpv), temporal(rev, grids, frames_per_video=fpv)
        torch.testing.assert_close(out_f[4:8], out_r[4:8])  # middle frame identical
        _randomize_temporal(temporal)
        out_f, out_r = temporal(fwd, grids, frames_per_video=fpv), temporal(rev, grids, frames_per_video=fpv)
        assert not torch.allclose(out_f[4:8], out_r[4:8])  # the middle frame now sees which way it moved

    def test_gradients_reach_the_temporal_weights_from_step0(self):
        pool = _pool(temporal=True)
        feats, grids, fpv = self._pack()
        pool(feats, grids, frames_per_video=fpv).pow(2).sum().backward()
        assert pool.kt_proj.weight.grad.abs().sum() > 0
        assert pool.vt_proj.weight.grad.abs().sum() > 0

    def test_needs_frames_per_video(self):
        pool = _pool(temporal=True)
        feats, grids, _ = self._pack()
        with pytest.raises(ValueError, match="frames_per_video"):
            pool(feats, grids)

    @pytest.mark.parametrize("fpv", [[3, 3], [2, 2], [5, 0], [6, -1]])
    def test_bad_frames_per_video_raises(self, fpv):
        pool = _pool(temporal=True)
        feats, grids, _ = self._pack()
        with pytest.raises(ValueError, match="does not cover"):
            pool(feats, grids, frames_per_video=torch.tensor(fpv))

    def test_mixed_grids_inside_one_video_raise(self):
        pool = _pool(temporal=True)
        feats, grids, _ = self._pack()
        with pytest.raises(ValueError, match="share one grid"):
            pool(feats, grids, frames_per_video=torch.tensor([5]))

    def test_plain_pool_ignores_frames_per_video(self):
        pool = _pool()
        feats, grids, fpv = self._pack()
        assert torch.equal(pool(feats, grids, frames_per_video=fpv), pool(feats, grids))
        assert not hasattr(pool, "kt_proj")

    def test_temporal_flag_must_be_bool(self):
        with pytest.raises(ValueError, match="temporal must be a bool"):
            _pool(temporal=1)
