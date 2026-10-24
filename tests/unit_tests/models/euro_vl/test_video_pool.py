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
