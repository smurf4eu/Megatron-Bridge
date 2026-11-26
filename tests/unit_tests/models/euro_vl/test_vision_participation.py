"""EuroVL keeps its vision modules in every training forward, in a fixed order.

DP communication overlap issues each bucket's parameter all-gather when a module first runs in the
forward and each bucket's gradient reduce-scatter once all its parameters have gradients. A
text-only micro-batch that skipped the vision tower, or a micro-batch that ran it after the
embedding, made ranks issue different collectives and deadlocked a 16-node run (job 2993513,
2026-11-19). These tests pin the fix on CPU with stand-in modules.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from megatron.bridge.models.euro_vl.modeling_euro_vl import EuroVLModel, vision_participation_term


H_VIS, H_LLM, PATCH, IMG, VID = 6, 8, 14, 5, 7


class FakeTower(nn.Module):
    """MoonViT's call shape: (pixel_values [N, 3, P, P], grid_hws [n, 2]) -> list of [N_i/4, 4, H]."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3 * PATCH * PATCH, H_VIS)
        self.calls = []

    def forward(self, pixel_values, grid_hws):
        self.calls.append((tuple(pixel_values.shape), grid_hws.tolist()))
        x = self.proj(pixel_values.flatten(1))
        sizes = [int(h * w) for h, w in grid_hws.tolist()]
        return [chunk.reshape(-1, 4, H_VIS) for chunk in torch.split(x, sizes)]


class FakeLM(nn.Module):
    """Language model stand-in: an embedding, and a forward that returns its decoder input."""

    def __init__(self):
        super().__init__()
        self.embedding_table = nn.Embedding(16, H_LLM)

    def embedding(self, input_ids, position_ids):
        return self.embedding_table(input_ids).transpose(0, 1)  # [S, B, H]

    def forward(self, decoder_input, **_):
        return decoder_input


def make_model():
    """An EuroVLModel with stand-in parts (no Megatron language model, CPU only)."""
    model = EuroVLModel.__new__(EuroVLModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(
        image_token_id=IMG,
        video_token_id=VID,
        vision_config=SimpleNamespace(patch_size=PATCH, merge_kernel_size=[2, 2]),
        use_bidirectional_image_attention=False,
        sequence_parallel=False,
        _pg_collection=SimpleNamespace(cp=SimpleNamespace(size=lambda: 1)),
    )
    model.pre_process = True
    model._vision_dtype = torch.float32
    model.vision_tower = FakeTower()
    model.multi_modal_projector = nn.Linear(4 * H_VIS, H_LLM)
    model.language_model = FakeLM()
    return model


def record_order(model):
    """Record which of the three parts runs first, in order (forward pre-hooks, like MCore DDP's)."""
    order = []
    model.vision_tower.register_forward_pre_hook(lambda *_: order.append("vision_tower"))
    model.multi_modal_projector.register_forward_pre_hook(lambda *_: order.append("projector"))
    orig = model.language_model.embedding
    model.language_model.embedding = lambda **kw: (order.append("embedding"), orig(**kw))[1]
    return order


def batch(kind):
    """input_ids [1, 8] plus the vision inputs for one image (4 patches) and/or one 2-frame video."""
    ids = [1, 2, 3, 4, 2, 3, 4, 2]
    out = {}
    if kind in ("image", "both"):
        ids[1] = IMG
        out.update(pixel_values=torch.randn(4, 3, PATCH, PATCH), image_grid_thw=torch.tensor([[1, 2, 2]]))
    if kind in ("video", "both"):
        ids[5:7] = [VID, VID]
        out.update(pixel_values_videos=torch.randn(8, 3, PATCH, PATCH), video_grid_thw=torch.tensor([[2, 2, 2]]))
    return dict(input_ids=torch.tensor([ids]), **out)


@pytest.mark.unit
@pytest.mark.parametrize("merge", [[2, 2], (2, 2), 2])
def test_participation_term_is_zero_and_reaches_every_param(merge):
    tower, projector = FakeTower(), nn.Linear(4 * H_VIS, H_LLM)
    term = vision_participation_term(
        tower, projector, patch_size=PATCH, merge_kernel_size=merge, dtype=torch.float32, device=torch.device("cpu")
    )
    assert term.item() == 0.0
    assert tower.calls == [((4, 3, PATCH, PATCH), [[2, 2]])]  # one merged token's worth of patches
    term.backward()
    for p in [*tower.parameters(), *projector.parameters()]:
        assert p.grad is not None and torch.count_nonzero(p.grad) == 0


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["text", "image", "video", "both"])
def test_training_forward_touches_modules_in_the_same_order(kind):
    model = make_model().train()
    order = record_order(model)
    model(**batch(kind))
    first_use = list(dict.fromkeys(order))
    assert first_use == ["vision_tower", "projector", "embedding"], first_use


@pytest.mark.unit
def test_text_only_training_adds_exactly_zero_and_gives_zero_vision_grads():
    model = make_model().train()
    out, _ = model(**batch("text"))
    with torch.no_grad():
        ref = model.language_model.embedding(input_ids=batch("text")["input_ids"], position_ids=None)
    assert torch.equal(out, ref)  # + 0.0 is exact
    out.sum().backward()
    vision = [*model.vision_tower.parameters(), *model.multi_modal_projector.parameters()]
    assert all(p.grad is not None and torch.count_nonzero(p.grad) == 0 for p in vision)


@pytest.mark.unit
def test_text_only_eval_and_no_grad_skip_the_blank_image():
    model = make_model().eval()
    model(**batch("text"))
    model.train()
    with torch.no_grad():
        model(**batch("text"))
    assert model.vision_tower.calls == []


@pytest.mark.unit
def test_image_and_video_features_land_on_their_placeholders():
    model = make_model().train()
    b = batch("both")
    out, _ = model(**b)
    ids = b["input_ids"][0]
    proj = model.multi_modal_projector
    tower = model.vision_tower
    img = proj(torch.cat(tower(b["pixel_values"], b["image_grid_thw"][:, 1:])).flatten(1))
    frames = torch.repeat_interleave(b["video_grid_thw"][:, 1:], b["video_grid_thw"][:, 0], dim=0)
    vid = proj(torch.cat(tower(b["pixel_values_videos"], frames)).flatten(1))
    out = out.transpose(0, 1)[0]  # [S, H]
    assert torch.allclose(out[ids == IMG], img)
    assert torch.allclose(out[ids == VID], vid)
    emb = model.language_model.embedding_table(ids)
    keep = (ids != IMG) & (ids != VID)
    assert torch.equal(out[keep], emb[keep])


@pytest.mark.unit
def test_no_blank_image_when_real_vision_inputs_are_present():
    model = make_model().train()
    model(**batch("image"))
    assert len(model.vision_tower.calls) == 1  # the real image only, no blank image on top
