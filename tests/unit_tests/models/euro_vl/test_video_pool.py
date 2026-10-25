"""CornerAttentionPool wiring: the shared video helpers, the HF model's video path, the bridge,
the processor's video merge, and the guarantee that a model without the pool is unchanged."""

import json
from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.euro_vl.configuration_euro_vl import EuroVLConfig
from megatron.bridge.models.euro_vl.corner_attention_pool import CornerAttentionPool
from megatron.bridge.models.euro_vl.euro_vl_bridge import EuroVLBridge
from megatron.bridge.models.euro_vl.euro_vl_processor import _video_merge_from_config
from megatron.bridge.models.euro_vl.modeling_euro_vl_hf import EuroVLForConditionalGeneration
from megatron.bridge.models.euro_vl.moonvit.configuration_moonvit import MoonViTConfig
from megatron.bridge.models.euro_vl.moonvit.modeling_moonvit import MoonVitPretrainedModel
from megatron.bridge.models.euro_vl.rope import get_rope_index
from megatron.bridge.models.euro_vl.video_pool import build_video_pool, encode_video_frames, video_spatial_merge_size


VIT_HIDDEN = 32
PATCH = 14
TEXT_HIDDEN = 64


def _vision_config(num_layers: int = 1) -> MoonViTConfig:
    cfg = MoonViTConfig(
        patch_size=PATCH,
        init_pos_emb_height=16,
        init_pos_emb_width=16,
        num_attention_heads=2,
        num_hidden_layers=num_layers,
        hidden_size=VIT_HIDDEN,
        intermediate_size=64,
        merge_kernel_size=(2, 2),
    )
    cfg._attn_implementation = "eager"
    return cfg


def _text_config() -> dict:
    return dict(
        model_type="llama",
        vocab_size=256,
        hidden_size=TEXT_HIDDEN,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        max_position_embeddings=512,
        hidden_act="silu",
        tie_word_embeddings=False,
        image_token_id=200,
    )


def _euro_vl_config(video_pool=None) -> EuroVLConfig:
    cfg = EuroVLConfig(
        text_config=_text_config(),
        vision_config=_vision_config(),
        projector_input_dim=4 * VIT_HIDDEN,
        projector_output_dim=TEXT_HIDDEN,
        image_token_id=200,
        vision_start_token_id=201,
        vision_end_token_id=202,
        vision_pad_token_id=203,
        video_token_id=204,
        video_pool=video_pool,
        video_pool_num_heads=2,
    )
    cfg.text_config._attn_implementation = "eager"
    cfg.vision_config._attn_implementation = "eager"
    return cfg


def _frames(num_frames: int, h: int, w: int) -> torch.Tensor:
    """Packed patches for ``num_frames`` frames of an ``h x w`` patch grid."""
    g = torch.Generator().manual_seed(0)
    return torch.randn(num_frames * h * w, 3, PATCH, PATCH, generator=g)


@pytest.mark.unit
class TestBuildVideoPool:
    def test_builds_corner_attention(self):
        pool = build_video_pool(_euro_vl_config("corner_attention"))
        assert isinstance(pool, CornerAttentionPool)
        assert pool.dim == VIT_HIDDEN and pool.num_heads == 2 and pool.window == 3

    def test_unknown_pool_raises(self):
        cfg = _euro_vl_config("corner_attention")
        cfg.video_pool = "average"
        with pytest.raises(ValueError, match="unknown video_pool"):
            build_video_pool(cfg)

    def test_projector_width_mismatch_raises(self):
        cfg = _euro_vl_config("corner_attention")
        cfg.projector_input_dim = 9 * VIT_HIDDEN
        with pytest.raises(ValueError, match="projector_input_dim"):
            build_video_pool(cfg)

    def test_video_spatial_merge_size(self):
        assert video_spatial_merge_size(_euro_vl_config(None), 2) == 2
        assert video_spatial_merge_size(_euro_vl_config("corner_attention"), 2) == 3
        # Older configs/providers without the field mean "off".
        assert video_spatial_merge_size(SimpleNamespace(), 2) == 2


@pytest.mark.unit
class TestEncodeVideoFrames:
    def test_stock_path_equals_tower_forward(self):
        torch.manual_seed(0)
        tower = MoonVitPretrainedModel(_vision_config()).eval()
        pixels = _frames(2, 4, 6)
        grid = torch.tensor([[4, 6], [4, 6]])
        with torch.no_grad():
            got = encode_video_frames(tower, pixels, grid, None)
            ref = torch.cat(tower(pixels, grid), dim=0).flatten(1)
        torch.testing.assert_close(got, ref)
        assert got.shape == (2 * 2 * 3, 4 * VIT_HIDDEN)

    def test_pooled_path_skips_the_merge_and_uses_the_pool(self):
        torch.manual_seed(0)
        tower = MoonVitPretrainedModel(_vision_config()).eval()
        pool = build_video_pool(_euro_vl_config("corner_attention"))
        pixels = _frames(2, 6, 9)
        grid = torch.tensor([[6, 9], [6, 9]])
        with torch.no_grad():
            got = encode_video_frames(tower, pixels, grid, pool)
            raw = tower.encoder(tower.patch_embed(pixels, grid), grid)
            ref = pool(raw, grid)
        torch.testing.assert_close(got, ref)
        assert got.shape == (2 * 2 * 3, 4 * VIT_HIDDEN)

    def test_recomputed_encoder_matches_the_vendored_forward(self):
        """The per-block checkpointed loop must equal MoonVitEncoder.forward, values and grads."""
        from megatron.bridge.models.euro_vl.video_pool import _encode

        torch.manual_seed(0)
        tower = MoonVitPretrainedModel(_vision_config(num_layers=4)).train()
        pixels = _frames(2, 6, 9)
        grid = torch.tensor([[6, 9], [6, 9]])
        hidden = tower.patch_embed(pixels, grid)
        ref = tower.encoder(hidden, grid)
        ref.pow(2).sum().backward()
        ref_grads = {n: p.grad.clone() for n, p in tower.encoder.named_parameters()}
        tower.zero_grad()
        hidden = tower.patch_embed(pixels, grid)
        n = len(tower.encoder.blocks)
        for k in (n, n // 2, 1, 0):  # all, half, one, none: every split must match exactly
            tower.zero_grad()
            hidden = tower.patch_embed(pixels, grid)
            out = _encode(tower.encoder, hidden, grid, recompute_blocks=k)
            torch.testing.assert_close(out, ref, msg=f"recompute_blocks={k}")
            out.pow(2).sum().backward()
            for name, p in tower.encoder.named_parameters():
                torch.testing.assert_close(p.grad, ref_grads[name], msg=f"recompute_blocks={k}: {name}")

    def test_recompute_only_while_training(self):
        """encode_video_frames recomputes in train mode with grad on, never at eval."""
        torch.manual_seed(0)
        tower = MoonVitPretrainedModel(_vision_config())
        pool = build_video_pool(_euro_vl_config("corner_attention"))
        pixels, grid = _frames(1, 6, 9), torch.tensor([[6, 9]])
        calls = []
        orig = torch.utils.checkpoint.checkpoint

        def spy(*args, **kwargs):
            calls.append(1)
            return orig(*args, **kwargs)

        torch.utils.checkpoint.checkpoint = spy
        try:
            tower.train()
            encode_video_frames(tower, pixels, grid, pool)
            assert len(calls) == len(tower.encoder.blocks)
            calls.clear()
            tower.eval()
            encode_video_frames(tower, pixels, grid, pool)
            with torch.no_grad():
                tower.train()
                encode_video_frames(tower, pixels, grid, pool)
            assert calls == []
        finally:
            torch.utils.checkpoint.checkpoint = orig

    def test_recompute_blocks_counts_checkpointed_blocks(self):
        """video_pool_recompute_blocks=k checkpoints exactly k blocks while training; bad k raises."""
        torch.manual_seed(0)
        tower = MoonVitPretrainedModel(_vision_config(num_layers=4)).train()
        pool = build_video_pool(_euro_vl_config("corner_attention"))
        pixels, grid = _frames(1, 6, 9), torch.tensor([[6, 9]])
        n = len(tower.encoder.blocks)
        calls = []
        orig = torch.utils.checkpoint.checkpoint

        def spy(*args, **kwargs):
            calls.append(1)
            return orig(*args, **kwargs)

        torch.utils.checkpoint.checkpoint = spy
        try:
            for k, expected in ((None, n), (n, n), (2, 2), (1, 1), (0, 0)):
                calls.clear()
                encode_video_frames(tower, pixels, grid, pool, recompute_blocks=k)
                assert len(calls) == expected, (k, len(calls))
        finally:
            torch.utils.checkpoint.checkpoint = orig
        for bad in (-1, n + 1, True, 1.5):
            with pytest.raises(ValueError, match="recompute_blocks"):
                encode_video_frames(tower, pixels, grid, pool, recompute_blocks=bad)

    def test_pooled_path_rejects_a_2x2_sized_grid(self):
        tower = MoonVitPretrainedModel(_vision_config()).eval()
        pool = build_video_pool(_euro_vl_config("corner_attention"))
        with pytest.raises(ValueError, match="multiple of the pooling window"):
            encode_video_frames(tower, _frames(1, 4, 6), torch.tensor([[4, 6]]), pool)


def _video_prompt(num_frames: int, tokens_per_frame: int) -> torch.Tensor:
    ids = [5, 6]
    for _ in range(num_frames):
        ids += [7, 201] + [204] * tokens_per_frame + [202]
    ids += [8, 9]
    return torch.tensor([ids])


@pytest.mark.unit
class TestHFModel:
    def test_model_without_pool_has_no_pool_parameters(self):
        model = EuroVLForConditionalGeneration(_euro_vl_config(None))
        assert not hasattr(model, "video_pool")
        assert not any(k.startswith("video_pool.") for k in model.state_dict())

    def test_model_with_pool_adds_only_pool_parameters(self):
        base = set(EuroVLForConditionalGeneration(_euro_vl_config(None)).state_dict())
        with_pool = set(EuroVLForConditionalGeneration(_euro_vl_config("corner_attention")).state_dict())
        extra = with_pool - base
        assert extra and all(k.startswith("video_pool.") for k in extra)
        assert base <= with_pool

    def _assert_designed_init(self, pool: CornerAttentionPool) -> None:
        dim = pool.dim
        torch.testing.assert_close(pool.v_proj.weight, torch.eye(dim))
        torch.testing.assert_close(pool.o_proj.weight, torch.eye(dim))
        assert torch.all(pool.k_proj.weight == 0)
        assert set(pool.pos_bias.unique().tolist()) == {-8.0, 0.0}

    def test_hf_post_init_keeps_the_pool_init(self):
        """post_init's generic Linear init must not overwrite the identity/zero/corner start."""
        model = EuroVLForConditionalGeneration(_euro_vl_config("corner_attention"))
        self._assert_designed_init(model.video_pool)

    def test_loading_a_checkpoint_without_the_pool_initialises_it(self, tmp_path):
        """A no-pool checkpoint loaded into a pool config: the missing pool gets the designed
        init (not random, not uninitialised memory) and everything else is loaded."""
        torch.manual_seed(0)
        base = EuroVLForConditionalGeneration(_euro_vl_config(None))
        base.save_pretrained(tmp_path)
        model = EuroVLForConditionalGeneration.from_pretrained(tmp_path, config=_euro_vl_config("corner_attention"))
        self._assert_designed_init(model.video_pool)
        torch.testing.assert_close(model.multi_modal_projector.fc1.weight, base.multi_modal_projector.fc1.weight)

    def test_pool_round_trips_through_save_pretrained(self, tmp_path):
        torch.manual_seed(0)
        model = EuroVLForConditionalGeneration(_euro_vl_config("corner_attention"))
        with torch.no_grad():
            model.video_pool.k_proj.weight.add_(0.5)
        model.save_pretrained(tmp_path)
        loaded = EuroVLForConditionalGeneration.from_pretrained(tmp_path)
        assert loaded.config.video_pool == "corner_attention"
        for k, v in model.video_pool.state_dict().items():
            torch.testing.assert_close(loaded.video_pool.state_dict()[k], v)

    def test_video_forward_with_pool(self):
        """Frames of a 6x9 patch grid give 6 tokens each (3x3 windows); the placeholders, the
        pooled features and the M-RoPE positions must all agree on that count."""
        torch.manual_seed(0)
        model = EuroVLForConditionalGeneration(_euro_vl_config("corner_attention")).eval()
        num_frames, h, w = 2, 6, 9
        input_ids = _video_prompt(num_frames, (h // 3) * (w // 3))
        pixels = _frames(num_frames, h, w)
        grid = torch.tensor([[num_frames, h, w]])
        with torch.no_grad():
            out = model(input_ids=input_ids, pixel_values_videos=pixels, video_grid_thw=grid)
        assert out.logits.shape[:2] == input_ids.shape
        assert torch.isfinite(out.logits).all()

    def test_video_forward_without_pool_still_uses_2x2(self):
        torch.manual_seed(0)
        model = EuroVLForConditionalGeneration(_euro_vl_config(None)).eval()
        num_frames, h, w = 2, 4, 6
        input_ids = _video_prompt(num_frames, (h // 2) * (w // 2))
        with torch.no_grad():
            out = model(
                input_ids=input_ids,
                pixel_values_videos=_frames(num_frames, h, w),
                video_grid_thw=torch.tensor([[num_frames, h, w]]),
            )
        assert out.logits.shape[:2] == input_ids.shape

    def test_placeholder_count_mismatch_is_an_error(self):
        """A 2x2-sized prompt (24 tokens/frame) with the pool on (6 tokens/frame) must not
        silently scatter: masked_scatter raises on the size mismatch."""
        model = EuroVLForConditionalGeneration(_euro_vl_config("corner_attention")).eval()
        input_ids = _video_prompt(1, (6 // 2) * (9 // 2))
        with pytest.raises(RuntimeError):
            with torch.no_grad():
                model(
                    input_ids=input_ids, pixel_values_videos=_frames(1, 6, 9), video_grid_thw=torch.tensor([[1, 6, 9]])
                )


@pytest.mark.unit
class TestRopeVideoMerge:
    def test_video_rows_use_the_video_merge(self):
        h, w = 6, 9
        ids = _video_prompt(2, (h // 3) * (w // 3))
        pos = get_rope_index(
            ids,
            video_grid_thw=torch.tensor([[2, h, w]]),
            spatial_merge_size=2,
            video_spatial_merge_size=3,
            image_token_id=200,
            video_token_id=204,
            vision_start_token_id=201,
        )
        assert pos.shape == (3, 1, ids.shape[1])
        # First frame's 6 tokens: h in {0,1}, w in {0,1,2}, relative to the block base.
        first = (ids[0] == 204).nonzero().flatten()[:6]
        hh, ww = pos[1, 0, first], pos[2, 0, first]
        assert (hh - hh[0]).tolist() == [0, 0, 0, 1, 1, 1]
        assert (ww - ww[0]).tolist() == [0, 1, 2, 0, 1, 2]
        # Text after the video continues from max(prev)+1: positions stay monotone, no gap.
        assert pos[0, 0, -1] == pos[0, 0, -2] + 1

    def test_default_video_merge_is_the_image_merge(self):
        h, w = 4, 6
        ids = _video_prompt(1, (h // 2) * (w // 2))
        a = get_rope_index(
            ids,
            video_grid_thw=torch.tensor([[1, h, w]]),
            spatial_merge_size=2,
            image_token_id=200,
            video_token_id=204,
            vision_start_token_id=201,
        )
        b = get_rope_index(
            ids,
            video_grid_thw=torch.tensor([[1, h, w]]),
            spatial_merge_size=2,
            video_spatial_merge_size=2,
            image_token_id=200,
            video_token_id=204,
            vision_start_token_id=201,
        )
        assert torch.equal(a, b)

    def test_images_keep_the_image_merge_when_video_merge_differs(self):
        ids = torch.tensor([[5, 201] + [200] * 6 + [202, 8]])  # 4x6 image at merge 2 -> 6 tokens
        pos = get_rope_index(
            ids,
            image_grid_thw=torch.tensor([[1, 4, 6]]),
            spatial_merge_size=2,
            video_spatial_merge_size=3,
            image_token_id=200,
            video_token_id=204,
            vision_start_token_id=201,
        )
        img = (ids[0] == 200).nonzero().flatten()
        assert (pos[1, 0, img] - pos[1, 0, img][0]).tolist() == [0, 0, 0, 1, 1, 1]


@pytest.mark.unit
class TestBridge:
    def _pretrained(self, config):
        return SimpleNamespace(config=config)

    def test_provider_bridge_copies_pool_fields(self):
        provider = EuroVLBridge().provider_bridge(self._pretrained(_euro_vl_config("corner_attention")))
        assert provider.video_pool == "corner_attention"
        assert provider.video_merge_kernel_size == 3
        assert provider.video_pool_num_heads == 2

    def test_provider_bridge_defaults_off_for_old_configs(self):
        cfg = _euro_vl_config(None)
        for name in ("video_pool", "video_merge_kernel_size", "video_pool_num_heads"):
            delattr(cfg, name)
        provider = EuroVLBridge().provider_bridge(self._pretrained(cfg))
        assert provider.video_pool is None

    def test_export_config_carries_the_pool_fields(self):
        provider = EuroVLBridge().provider_bridge(self._pretrained(_euro_vl_config("corner_attention")))
        exported = EuroVLBridge.megatron_to_hf_config(provider)
        assert exported["video_pool"] == "corner_attention"
        assert exported["video_merge_kernel_size"] == 3
        assert exported["video_pool_num_heads"] == 2
        off = EuroVLBridge.megatron_to_hf_config(
            EuroVLBridge().provider_bridge(self._pretrained(_euro_vl_config(None)))
        )
        assert off["video_pool"] is None

    def test_mapping_registry_covers_the_pool(self):
        bridge = EuroVLBridge()
        bridge.hf_config = _euro_vl_config("corner_attention")
        registry = bridge.mapping_registry()
        for name in ("video_pool.q_proj.weight", "video_pool.pos_bias", "video_pool.o_proj.bias"):
            assert registry.megatron_to_hf_lookup(name) is not None, name


@pytest.mark.unit
class TestProcessorVideoMerge:
    def test_reads_window_from_config_json(self, tmp_path):
        (tmp_path / "config.json").write_text(
            json.dumps({"video_pool": "corner_attention", "video_merge_kernel_size": 3})
        )
        assert _video_merge_from_config(str(tmp_path)) == 3

    def test_off_without_pool_or_config(self, tmp_path):
        assert _video_merge_from_config(str(tmp_path)) is None
        (tmp_path / "config.json").write_text(json.dumps({"video_merge_kernel_size": 3}))
        assert _video_merge_from_config(str(tmp_path)) is None
        (tmp_path / "config.json").write_text(json.dumps({"video_pool": None, "video_merge_kernel_size": 3}))
        assert _video_merge_from_config(str(tmp_path)) is None

    def test_pool_without_window_raises(self, tmp_path):
        (tmp_path / "config.json").write_text(json.dumps({"video_pool": "corner_attention"}))
        with pytest.raises(ValueError, match="video_merge_kernel_size"):
            _video_merge_from_config(str(tmp_path))

    def test_unknown_pool_in_config_raises(self, tmp_path):
        (tmp_path / "config.json").write_text(json.dumps({"video_pool": "average", "video_merge_kernel_size": 3}))
        with pytest.raises(ValueError, match="unknown video_pool"):
            _video_merge_from_config(str(tmp_path))

    def test_corrupt_config_is_not_a_silent_default(self, tmp_path):
        (tmp_path / "config.json").write_text("{not json")
        with pytest.raises(ValueError, match="not valid JSON"):
            _video_merge_from_config(str(tmp_path))

    @pytest.mark.parametrize("bad", [0, -1, True, 2.5, "3"])
    def test_bad_window_values_raise(self, tmp_path, bad):
        (tmp_path / "config.json").write_text(
            json.dumps({"video_pool": "corner_attention", "video_merge_kernel_size": bad})
        )
        with pytest.raises(ValueError, match="positive int"):
            _video_merge_from_config(str(tmp_path))

    def test_config_round_trip(self, tmp_path):
        cfg = _euro_vl_config("corner_attention")
        cfg.save_pretrained(tmp_path)
        loaded = EuroVLConfig.from_pretrained(tmp_path)
        assert loaded.video_pool == "corner_attention"
        assert loaded.video_merge_kernel_size == 3
        assert loaded.video_pool_num_heads == 2
        assert _video_merge_from_config(str(tmp_path)) == 3


def _video_processor_from(tmp_path, config: dict | None, monkeypatch, **kwargs):
    """Run EuroVLProcessor.from_pretrained on a config.json only; return the video processor it built.

    The image processor, tokenizer and processor constructor are stubbed: only the video budget
    logic in from_pretrained is under test.
    """
    from megatron.bridge.models.euro_vl import euro_vl_processor
    from megatron.bridge.models.euro_vl.moonvit import image_processing_moonvit, video_processing_moonvit

    if config is not None:
        (tmp_path / "config.json").write_text(json.dumps(config))
    built = {}

    def fake_video_from_pretrained(path):
        vp = video_processing_moonvit.MoonViTVideoProcessor(
            patch_size=14, in_token_limit=4096, merge_kernel_size=[2, 2], pad_input=True
        )
        built["vp"] = vp
        return vp

    monkeypatch.setattr(
        video_processing_moonvit.MoonViTVideoProcessor, "from_pretrained", staticmethod(fake_video_from_pretrained)
    )
    monkeypatch.setattr(
        image_processing_moonvit.MoonViTImageProcessor, "from_pretrained", staticmethod(lambda path: object())
    )
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", staticmethod(lambda path: SimpleNamespace()))
    monkeypatch.setattr(euro_vl_processor.EuroVLProcessor, "__init__", lambda self, **kw: None)
    euro_vl_processor.EuroVLProcessor.from_pretrained(str(tmp_path), seq_length=8192, **kwargs)
    return built["vp"]


@pytest.mark.unit
class TestVideoPixelBudget:
    """The equal-pixel arm (CAP-eq) and its config.json round trip (video_budget_merge_kernel_size,
    video_min_pixels)."""

    POOL = {"video_pool": "corner_attention", "video_merge_kernel_size": 3}

    def test_stock_checkpoint_unchanged(self, tmp_path, monkeypatch):
        vp = _video_processor_from(tmp_path, None, monkeypatch)
        assert vp.merge_kernel_size == [2, 2]
        assert vp.total_pixels == int(0.85 * 8192 * 28**2)
        assert vp.min_pixels == 40_000

    def test_pooled_export_without_the_new_fields_keeps_the_token_budget(self, tmp_path, monkeypatch):
        vp = _video_processor_from(tmp_path, dict(self.POOL), monkeypatch)
        assert vp.merge_kernel_size == [3, 3]
        assert vp.total_pixels == int(0.85 * 8192 * 42**2)
        assert vp.min_pixels == 40_000

    def test_equal_pixel_config_spends_the_control_budget_in_3x3_tokens(self, tmp_path, monkeypatch):
        cfg = dict(self.POOL, video_budget_merge_kernel_size=2, video_min_pixels=40_000)
        vp = _video_processor_from(tmp_path, cfg, monkeypatch)
        assert vp.merge_kernel_size == [3, 3]  # tokens and snap stay at the pool window
        assert vp.total_pixels == int(0.85 * 8192 * 28**2)  # the control's pixels per clip
        assert vp.min_pixels == 40_000

    def test_token_policy_config_carries_its_frame_floor(self, tmp_path, monkeypatch):
        cfg = dict(self.POOL, video_budget_merge_kernel_size=3, video_min_pixels=142_884)
        vp = _video_processor_from(tmp_path, cfg, monkeypatch)
        assert vp.total_pixels == int(0.85 * 8192 * 42**2)
        assert vp.min_pixels == 142_884

    def test_explicit_kwargs_override_the_config(self, tmp_path, monkeypatch):
        cfg = dict(self.POOL, video_budget_merge_kernel_size=2, video_min_pixels=40_000)
        vp = _video_processor_from(tmp_path, cfg, monkeypatch, video_budget_merge_kernel_size=3, min_pixels=142_884)
        assert vp.total_pixels == int(0.85 * 8192 * 42**2)
        assert vp.min_pixels == 142_884

    def test_fields_ignored_without_a_pool(self, tmp_path, monkeypatch):
        vp = _video_processor_from(
            tmp_path, {"video_budget_merge_kernel_size": 3, "video_min_pixels": 142_884}, monkeypatch
        )
        assert vp.total_pixels == int(0.85 * 8192 * 28**2)
        assert vp.min_pixels == 40_000

    @pytest.mark.parametrize("field", ["video_budget_merge_kernel_size", "video_min_pixels"])
    @pytest.mark.parametrize("bad", [0, -1, True, 2.5, "2"])
    def test_bad_values_raise(self, tmp_path, monkeypatch, field, bad):
        with pytest.raises(ValueError, match="positive int"):
            _video_processor_from(tmp_path, dict(self.POOL, **{field: bad}), monkeypatch)

    def test_equal_pixel_frames_match_the_control(self):
        """Same clip, same frame count: CAP-eq frames are within one 42-px snap of the control's,
        while spending ~2.25x fewer tokens."""
        from megatron.bridge.models.euro_vl.moonvit.video_processing_moonvit import (
            MoonViTVideoProcessor,
            _smart_resize,
        )

        def plan(merge, budget_factor):
            vp = MoonViTVideoProcessor(
                patch_size=14, in_token_limit=4096, merge_kernel_size=[merge, merge], pad_input=True
            )
            vp.min_pixels, vp.max_frames, vp.fps = 40_000, 64, 1.0
            vp.total_pixels = int(0.85 * 8192 * budget_factor**2)
            n = vp.plan_num_frames(120.0, 3600, native_hw=(720, 1280))
            h, w = _smart_resize(
                720, 1280, factor=vp._merge_factor, min_pixels=vp.min_pixels, max_pixels=vp.per_frame_cap_pixels(n)
            )
            return n, h, w, n * (h // vp._merge_factor) * (w // vp._merge_factor)

        n_c, h_c, w_c, tok_c = plan(2, 28)
        n_e, h_e, w_e, tok_e = plan(3, 28)
        assert n_e == n_c == 64
        assert abs(h_e - h_c) <= 42 and abs(w_e - w_c) <= 42
        assert 0.35 < tok_e / tok_c < 0.55

    def test_bridge_round_trips_the_policy_fields(self):
        cfg = _euro_vl_config("corner_attention")
        cfg.video_budget_merge_kernel_size, cfg.video_min_pixels = 2, 40_000
        provider = EuroVLBridge().provider_bridge(SimpleNamespace(config=cfg))
        assert (provider.video_budget_merge_kernel_size, provider.video_min_pixels) == (2, 40_000)
        exported = EuroVLBridge.megatron_to_hf_config(provider)
        assert (exported["video_budget_merge_kernel_size"], exported["video_min_pixels"]) == (2, 40_000)
        old = _euro_vl_config("corner_attention")
        for name in ("video_budget_merge_kernel_size", "video_min_pixels"):
            delattr(old, name)
        provider = EuroVLBridge().provider_bridge(SimpleNamespace(config=old))
        assert provider.video_budget_merge_kernel_size is None and provider.video_min_pixels is None


@pytest.mark.unit
class TestRecipeVideoPolicy:
    """EUROVL_VIDEO_POOL_PIXELS on the SFT recipe (cluster only: builds the real processor)."""

    @pytest.fixture
    def recipes(self):
        import os

        from megatron.bridge.recipes.euro_vl import euro_vl as recipes

        needed = (recipes.QWEN3_EUROVL_HF, f"{recipes.EUROVL_RUNS}/qwen3_pa_pyav_vect/iter_0003720/")
        if not all(os.path.isdir(p) for p in needed):
            pytest.skip("needs the Qwen3EuroVL processor and PA checkpoint (cluster only)")
        return recipes

    def _video_processor(self, cfg):
        return cfg.dataset.task_encoder.processor.video_processor

    def test_default_pooled_arm_is_the_token_policy(self, recipes, monkeypatch):
        monkeypatch.setenv("EUROVL_VIDEO_POOL", "corner_attention")
        monkeypatch.delenv("EUROVL_VIDEO_POOL_PIXELS", raising=False)
        cfg = recipes.qwen3_euro_vl_2b_sft_config()
        vp = self._video_processor(cfg)
        assert (cfg.model.video_budget_merge_kernel_size, cfg.model.video_min_pixels) == (3, 142_884)
        assert vp.total_pixels == int(0.85 * cfg.model.seq_length * 42**2) and vp.min_pixels == 142_884

    def test_control_pixels_arm(self, recipes, monkeypatch):
        monkeypatch.setenv("EUROVL_VIDEO_POOL", "corner_attention")
        monkeypatch.setenv("EUROVL_VIDEO_POOL_PIXELS", "control")
        cfg = recipes.qwen3_euro_vl_2b_sft_config()
        vp = self._video_processor(cfg)
        assert (cfg.model.video_budget_merge_kernel_size, cfg.model.video_min_pixels) == (2, 40_000)
        assert vp.merge_kernel_size == [3, 3]
        assert vp.total_pixels == int(0.85 * cfg.model.seq_length * 28**2) and vp.min_pixels == 40_000
        assert vp.max_frames == 64

    def test_pixels_switch_needs_a_pool(self, recipes, monkeypatch):
        monkeypatch.delenv("EUROVL_VIDEO_POOL", raising=False)
        monkeypatch.setenv("EUROVL_VIDEO_POOL_PIXELS", "control")
        with pytest.raises(ValueError, match="only valid with EUROVL_VIDEO_POOL"):
            recipes.qwen3_euro_vl_2b_sft_config()

    def test_unknown_pixels_value_raises(self, recipes, monkeypatch):
        monkeypatch.setenv("EUROVL_VIDEO_POOL", "corner_attention")
        monkeypatch.setenv("EUROVL_VIDEO_POOL_PIXELS", "equal")
        with pytest.raises(ValueError, match="EUROVL_VIDEO_POOL_PIXELS"):
            recipes.qwen3_euro_vl_2b_sft_config()

    def test_control_arm_unchanged(self, recipes, monkeypatch):
        monkeypatch.delenv("EUROVL_VIDEO_POOL", raising=False)
        monkeypatch.delenv("EUROVL_VIDEO_POOL_PIXELS", raising=False)
        cfg = recipes.qwen3_euro_vl_2b_sft_config()
        vp = self._video_processor(cfg)
        assert cfg.model.video_pool is None and cfg.model.video_budget_merge_kernel_size is None
        assert vp.merge_kernel_size == [2, 2]
        assert vp.total_pixels == int(0.85 * cfg.model.seq_length * 28**2) and vp.min_pixels == 40_000


@pytest.mark.unit
def test_budget_window_refused_on_a_stock_checkpoint(tmp_path, monkeypatch):
    """Window 3 on the 2x2 path would plan 2.25x the tokens the budget assumes."""
    with pytest.raises(ValueError, match="only valid for a pooled checkpoint"):
        _video_processor_from(tmp_path, None, monkeypatch, video_budget_merge_kernel_size=3)


def _temporal_config() -> EuroVLConfig:
    cfg = _euro_vl_config("corner_attention")
    cfg.video_pool_temporal = True
    return cfg


@pytest.mark.unit
class TestTemporalPlumbing:
    """CAP-T through build_video_pool, encode_video_frames, the HF model, the bridge and the recipe."""

    def test_build_reads_the_flag(self):
        assert build_video_pool(_temporal_config()).temporal is True
        assert build_video_pool(_euro_vl_config("corner_attention")).temporal is False
        old = _euro_vl_config("corner_attention")
        old.video_pool_temporal = None  # an older config that serialised the absence as null
        assert build_video_pool(old).temporal is False

    def test_encode_passes_video_boundaries(self):
        torch.manual_seed(0)
        tower = MoonVitPretrainedModel(_vision_config()).eval()
        pool = build_video_pool(_temporal_config())
        with torch.no_grad():
            for p in (pool.kt_proj.weight, pool.vt_proj.weight):
                p.normal_()
        pixels = _frames(3, 6, 9)
        grid = torch.tensor([[6, 9]] * 3)
        with torch.no_grad():
            one = encode_video_frames(tower, pixels, grid, pool, frames_per_video=torch.tensor([3]))
            three = encode_video_frames(tower, pixels, grid, pool, frames_per_video=torch.tensor([1, 1, 1]))
        # Same frames, but as three one-frame videos there is no motion: only the first frame matches.
        torch.testing.assert_close(one[:6], three[:6])
        assert not torch.allclose(one[6:], three[6:])
        with pytest.raises(ValueError, match="frames_per_video"):
            encode_video_frames(tower, pixels, grid, pool)

    def test_hf_model_with_temporal_pool_runs_and_starts_as_cap(self):
        torch.manual_seed(0)
        cap = EuroVLForConditionalGeneration(_euro_vl_config("corner_attention")).eval()
        cap_t = EuroVLForConditionalGeneration(_temporal_config()).eval()
        cap_t.load_state_dict(cap.state_dict(), strict=False)
        num_frames, h, w = 3, 6, 9
        input_ids = _video_prompt(num_frames, (h // 3) * (w // 3))
        kwargs = dict(
            input_ids=input_ids,
            pixel_values_videos=_frames(num_frames, h, w),
            video_grid_thw=torch.tensor([[num_frames, h, w]]),
        )
        with torch.no_grad():
            torch.testing.assert_close(cap_t(**kwargs).logits, cap(**kwargs).logits)

    def test_cap_checkpoint_into_cap_t_keeps_weights_and_zeros_the_new_ones(self, tmp_path):
        torch.manual_seed(0)
        cap = EuroVLForConditionalGeneration(_euro_vl_config("corner_attention"))
        with torch.no_grad():
            cap.video_pool.k_proj.weight.add_(0.5)  # a trained, non-init value
        cap.save_pretrained(tmp_path)
        model = EuroVLForConditionalGeneration.from_pretrained(tmp_path, config=_temporal_config())
        torch.testing.assert_close(model.video_pool.k_proj.weight, cap.video_pool.k_proj.weight)
        assert torch.all(model.video_pool.kt_proj.weight == 0) and torch.all(model.video_pool.vt_proj.weight == 0)

    def test_cap_t_round_trips_through_save_pretrained(self, tmp_path):
        torch.manual_seed(0)
        model = EuroVLForConditionalGeneration(_temporal_config())
        with torch.no_grad():
            model.video_pool.kt_proj.weight.add_(0.25)
        model.save_pretrained(tmp_path)
        loaded = EuroVLForConditionalGeneration.from_pretrained(tmp_path)
        assert loaded.config.video_pool_temporal is True
        torch.testing.assert_close(loaded.video_pool.kt_proj.weight, model.video_pool.kt_proj.weight)

    def test_bridge_round_trips_the_flag(self):
        provider = EuroVLBridge().provider_bridge(SimpleNamespace(config=_temporal_config()))
        assert provider.video_pool_temporal is True
        assert EuroVLBridge.megatron_to_hf_config(provider)["video_pool_temporal"] is True
        old = _euro_vl_config("corner_attention")
        delattr(old, "video_pool_temporal")
        assert EuroVLBridge().provider_bridge(SimpleNamespace(config=old)).video_pool_temporal is False

    def test_mapping_registry_covers_the_temporal_weights(self):
        bridge = EuroVLBridge()
        bridge.hf_config = _temporal_config()
        registry = bridge.mapping_registry()
        for name in ("video_pool.kt_proj.weight", "video_pool.vt_proj.weight"):
            assert registry.megatron_to_hf_lookup(name) is not None, name


@pytest.mark.unit
class TestRecipeTemporal:
    """EUROVL_VIDEO_POOL_TEMPORAL on the SFT recipe (cluster only)."""

    @pytest.fixture
    def recipes(self):
        import os

        from megatron.bridge.recipes.euro_vl import euro_vl as recipes

        needed = (recipes.QWEN3_EUROVL_HF, f"{recipes.EUROVL_RUNS}/qwen3_pa_pyav_vect/iter_0003720/")
        if not all(os.path.isdir(p) for p in needed):
            pytest.skip("needs the Qwen3EuroVL processor and PA checkpoint (cluster only)")
        return recipes

    def test_flag_sets_the_model_field_with_either_pixel_policy(self, recipes, monkeypatch):
        monkeypatch.setenv("EUROVL_VIDEO_POOL", "corner_attention")
        monkeypatch.setenv("EUROVL_VIDEO_POOL_TEMPORAL", "1")
        for pixels in ("tokens", "control"):
            monkeypatch.setenv("EUROVL_VIDEO_POOL_PIXELS", pixels)
            assert recipes.qwen3_euro_vl_2b_sft_config().model.video_pool_temporal is True

    def test_default_is_off(self, recipes, monkeypatch):
        monkeypatch.setenv("EUROVL_VIDEO_POOL", "corner_attention")
        monkeypatch.delenv("EUROVL_VIDEO_POOL_TEMPORAL", raising=False)
        assert recipes.qwen3_euro_vl_2b_sft_config().model.video_pool_temporal is False

    def test_needs_a_pool(self, recipes, monkeypatch):
        monkeypatch.delenv("EUROVL_VIDEO_POOL", raising=False)
        monkeypatch.setenv("EUROVL_VIDEO_POOL_TEMPORAL", "1")
        with pytest.raises(ValueError, match="only valid with EUROVL_VIDEO_POOL"):
            recipes.qwen3_euro_vl_2b_sft_config()

    @pytest.mark.parametrize("bad", ["true", "2", "yes"])
    def test_bad_values_raise(self, recipes, monkeypatch, bad):
        monkeypatch.setenv("EUROVL_VIDEO_POOL", "corner_attention")
        monkeypatch.setenv("EUROVL_VIDEO_POOL_TEMPORAL", bad)
        with pytest.raises(ValueError, match="EUROVL_VIDEO_POOL_TEMPORAL"):
            recipes.qwen3_euro_vl_2b_sft_config()


@pytest.mark.unit
def test_temporal_flag_without_a_pool_is_refused():
    cfg = _euro_vl_config(None)
    cfg.video_pool_temporal = True
    with pytest.raises(ValueError, match="video_pool_temporal is set but video_pool is None"):
        EuroVLForConditionalGeneration(cfg)


@pytest.mark.unit
def test_fractional_frame_counts_are_refused():
    pool = build_video_pool(_temporal_config())
    feats = torch.randn(2 * 6 * 9, VIT_HIDDEN)
    with pytest.raises(ValueError, match="integer frame counts"):
        pool(feats, torch.tensor([[6, 9], [6, 9]]), frames_per_video=torch.tensor([1.5, 0.5]))


class _PooledToy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.video_pool = torch.nn.Linear(4, 4)
        self.multi_modal_projector = torch.nn.Linear(4, 4)


def _override_context(model, lr=5e-6, min_lr=1e-7):
    from megatron.bridge.training.config import OptimizerConfigOverrideProviderContext

    return OptimizerConfigOverrideProviderContext(
        scheduler_config=SimpleNamespace(no_weight_decay_cond_type=None),
        optimizer_config=SimpleNamespace(lr=lr, min_lr=min_lr, decoupled_lr=None, decoupled_min_lr=None),
        model=model,
    )


@pytest.fixture
def single_process_group():
    import torch.distributed as dist

    created = not dist.is_initialized()
    if created:
        dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29533", rank=0, world_size=1)
    yield
    if created:
        dist.destroy_process_group()


@pytest.mark.unit
class TestVideoPoolLR:
    """VideoPoolLROverrideProvider: the pool's learning rate alone is scaled."""

    def test_pool_group_gets_the_scaled_rates(self):
        from megatron.bridge.recipes.euro_vl.euro_vl import VideoPoolLROverrideProvider

        model = _PooledToy()
        overrides = VideoPoolLROverrideProvider(video_pool_lr_mult=20.0).build_config_overrides(
            _override_context(model)
        )
        pool_overrides = [v for k, v in overrides.items() if "max_lr" in v]
        assert pool_overrides == [{"max_lr": pytest.approx(1e-4), "min_lr": pytest.approx(2e-6), "lr_mult": 20.0}]
        (pool_key,) = [k for k, v in overrides.items() if "max_lr" in v]
        names = [n for n, p in model.named_parameters() if pool_key.matches(p, n)]
        assert names == ["video_pool.weight", "video_pool.bias"]
        # DDP / Float16Module prefixes still match.
        assert pool_key.matches(model.video_pool.weight, "module.module.video_pool.weight")
        assert not pool_key.matches(model.multi_modal_projector.weight, "module.multi_modal_projector.weight")

    def test_mult_one_is_the_standard_provider(self):
        from megatron.bridge.recipes.euro_vl.euro_vl import VideoPoolLROverrideProvider
        from megatron.bridge.training.config import OptimizerConfigOverrideProvider

        model = _PooledToy()
        ctx = _override_context(model)
        assert VideoPoolLROverrideProvider().build_config_overrides(
            ctx
        ) == OptimizerConfigOverrideProvider().build_config_overrides(ctx)

    def test_param_groups_and_schedule(self, single_process_group):
        """Through MCore's grouping and scheduler: the pool runs at 20x, everything else at 1x."""
        from megatron.core.optimizer import OptimizerConfig, _get_param_groups
        from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler

        from megatron.bridge.recipes.euro_vl.euro_vl import VideoPoolLROverrideProvider

        model = _PooledToy()
        opt_cfg = OptimizerConfig(lr=5e-6, min_lr=0.0, weight_decay=0.1)
        overrides = VideoPoolLROverrideProvider(video_pool_lr_mult=20.0).build_config_overrides(
            _override_context(model, lr=5e-6, min_lr=0.0)
        )
        groups = _get_param_groups([model], opt_cfg, overrides)
        group_of = {id(p): g for g in groups for p in g["params"]}
        # The pool's bias keeps wd_mult=0 alongside the scaled rate (overrides combine, no conflict).
        assert group_of[id(model.video_pool.bias)]["wd_mult"] == 0.0
        assert group_of[id(model.video_pool.bias)]["max_lr"] == pytest.approx(1e-4)
        assert group_of[id(model.multi_modal_projector.weight)]["max_lr"] == pytest.approx(5e-6)
        assert group_of[id(model.multi_modal_projector.weight)]["default_config"] is True
        assert group_of[id(model.video_pool.weight)]["default_config"] is False

        optimizer = torch.optim.AdamW(groups)
        sched = OptimizerParamScheduler(
            optimizer,
            init_lr=0.0,
            max_lr=5e-6,
            min_lr=0.0,
            lr_warmup_steps=10,
            lr_decay_steps=100,
            lr_decay_style="linear",
            start_wd=0.1,
            end_wd=0.1,
            wd_incr_steps=100,
            wd_incr_style="constant",
        )
        for step, expected_base in ((5, 2.5e-6), (10, 5e-6), (55, 2.5e-6), (100, 0.0)):
            sched.num_steps = 0
            sched.step(step)
            assert group_of[id(model.multi_modal_projector.weight)]["lr"] == pytest.approx(expected_base)
            assert group_of[id(model.video_pool.weight)]["lr"] == pytest.approx(20 * expected_base)


@pytest.mark.unit
def test_pool_lr_survives_a_resume(single_process_group):
    """Saved and current param groups are matched on resume by (wd_mult, lr_mult, is_expert_parallel,
    is_decoupled_lr). A max_lr-only override shares the default group's key, and the resume handed
    the pool's 20x rate to every other parameter while the logged rate stayed at the base."""
    import copy

    from megatron.core.optimizer import OptimizerConfig, _get_param_groups
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler

    from megatron.bridge.recipes.euro_vl.euro_vl import VideoPoolLROverrideProvider

    model = _PooledToy()
    opt_cfg = OptimizerConfig(lr=5e-6, min_lr=0.0, weight_decay=0.1)
    overrides = VideoPoolLROverrideProvider(video_pool_lr_mult=20.0).build_config_overrides(
        _override_context(model, lr=5e-6, min_lr=0.0)
    )
    inner = torch.optim.AdamW(_get_param_groups([model], opt_cfg, overrides))
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    inner.step()
    # DistributedOptimizer.state_dict/load_state_dict on a stand-in self: the same code path a
    # checkpoint resume runs for the param groups.
    fake = SimpleNamespace(
        ddp_config=SimpleNamespace(use_megatron_fsdp=False),
        optimizer=inner,
        grad_scaler=None,
        config=SimpleNamespace(fp16=False),
        param_groups=inner.param_groups,
    )
    DistributedOptimizer.load_state_dict(fake, copy.deepcopy(DistributedOptimizer.state_dict(fake)))

    sched = OptimizerParamScheduler(
        inner,
        init_lr=0.0,
        max_lr=5e-6,
        min_lr=0.0,
        lr_warmup_steps=10,
        lr_decay_steps=100,
        lr_decay_style="linear",
        start_wd=0.1,
        end_wd=0.1,
        wd_incr_steps=100,
        wd_incr_style="constant",
    )
    sched.step(10)
    lr_of = {id(p): g["lr"] for g in inner.param_groups for p in g["params"]}
    assert lr_of[id(model.video_pool.weight)] == pytest.approx(1e-4)
    assert lr_of[id(model.video_pool.bias)] == pytest.approx(1e-4)
    assert lr_of[id(model.multi_modal_projector.weight)] == pytest.approx(5e-6)
    assert lr_of[id(model.multi_modal_projector.bias)] == pytest.approx(5e-6)


class TestRecipeVideoPoolLR:
    """EUROVL_VIDEO_POOL_LR_MULT on the SFT recipe (cluster only)."""

    @pytest.fixture
    def recipes(self):
        import os

        from megatron.bridge.recipes.euro_vl import euro_vl as recipes

        needed = (recipes.QWEN3_EUROVL_HF, f"{recipes.EUROVL_RUNS}/qwen3_pa_pyav_vect/iter_0003720/")
        if not all(os.path.isdir(p) for p in needed):
            pytest.skip("needs the Qwen3EuroVL processor and PA checkpoint (cluster only)")
        return recipes

    def test_sets_the_provider(self, recipes, monkeypatch):
        monkeypatch.setenv("EUROVL_VIDEO_POOL", "corner_attention")
        monkeypatch.setenv("EUROVL_VIDEO_POOL_LR_MULT", "20")
        provider = recipes.qwen3_euro_vl_2b_sft_config().optimizer_config_override_provider
        assert isinstance(provider, recipes.VideoPoolLROverrideProvider)
        assert provider.video_pool_lr_mult == 20.0

    def test_default_keeps_the_standard_provider(self, recipes, monkeypatch):
        monkeypatch.setenv("EUROVL_VIDEO_POOL", "corner_attention")
        monkeypatch.delenv("EUROVL_VIDEO_POOL_LR_MULT", raising=False)
        provider = recipes.qwen3_euro_vl_2b_sft_config().optimizer_config_override_provider
        assert type(provider) is not recipes.VideoPoolLROverrideProvider

    def test_needs_a_pool(self, recipes, monkeypatch):
        monkeypatch.delenv("EUROVL_VIDEO_POOL", raising=False)
        monkeypatch.setenv("EUROVL_VIDEO_POOL_LR_MULT", "20")
        with pytest.raises(ValueError, match="only valid with EUROVL_VIDEO_POOL"):
            recipes.qwen3_euro_vl_2b_sft_config()

    @pytest.mark.parametrize("bad", ["0", "-3", "nan", "inf", "fast"])
    def test_bad_values_raise(self, recipes, monkeypatch, bad):
        monkeypatch.setenv("EUROVL_VIDEO_POOL", "corner_attention")
        monkeypatch.setenv("EUROVL_VIDEO_POOL_LR_MULT", bad)
        with pytest.raises(ValueError, match="EUROVL_VIDEO_POOL_LR_MULT"):
            recipes.qwen3_euro_vl_2b_sft_config()
