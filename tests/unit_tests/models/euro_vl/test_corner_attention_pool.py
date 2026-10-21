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
