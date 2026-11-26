"""Larger EuroVL recipes (EuroLLM-9B and Qwen3-8B backbones) and the 2B recipes they share code with."""

import json
import os

import pytest


recipes = pytest.importorskip("megatron.bridge.recipes.euro_vl.euro_vl")


def test_9b_provider_dims():
    p = recipes._make_euro_vl_2b_provider(**recipes._EUROLLM_9B_ARCH)
    assert (p.num_layers, p.hidden_size, p.ffn_hidden_size) == (42, 4096, 12288)
    assert (p.num_attention_heads, p.num_query_groups, p.kv_channels) == (32, 8, 128)
    assert p.projector_output_dim == p.hidden_size
    # Unchanged from the 1.7B: same tokenizer, RoPE base and untied embeddings.
    assert (p.vocab_size, p.padded_vocab_size) == (128015, 128512)
    assert p.rotary_base == 1000000
    assert p.share_embeddings_and_output_weights is False


def test_2b_provider_unchanged_by_overrides():
    p = recipes._make_euro_vl_2b_provider()
    assert (p.num_layers, p.hidden_size, p.ffn_hidden_size, p.projector_output_dim) == (24, 2048, 5632, 2048)


def test_9b_arch_matches_hf_config():
    """The recipe's 9B dims are the downloaded base model's, not typed in independently."""
    path = f"{recipes._SCRATCH}/hf_models/EuroLLM-9B-Instruct-2512v2/config.json"
    if not os.path.isfile(path):
        pytest.skip("EuroLLM-9B-Instruct-2512v2 not downloaded (cluster only)")
    hf = json.load(open(path))
    arch = recipes._EUROLLM_9B_ARCH
    assert arch["num_layers"] == hf["num_hidden_layers"]
    assert arch["hidden_size"] == hf["hidden_size"] == arch["projector_output_dim"]
    assert arch["ffn_hidden_size"] == hf["intermediate_size"]
    assert arch["num_attention_heads"] == hf["num_attention_heads"]
    assert arch["num_query_groups"] == hf["num_key_value_heads"]
    assert hf["head_dim"] == 128 and hf["rope_parameters"]["rope_theta"] == 1000000
    assert hf["vocab_size"] == 128000 and hf["tie_word_embeddings"] is False


def _pa(size):
    if not os.path.isdir(recipes._EUROLLM_SIZES[size]["hf"]):
        pytest.skip(f"{size} assembled HF dir missing (cluster only)")
    return getattr(recipes, f"euro_vl_{size}_pa_sft_config")()


def test_9b_pa_config():
    cfg = _pa("9b")
    assert cfg.model.tensor_model_parallel_size == 2 and cfg.model.sequence_parallel is True
    assert cfg.model.hidden_size == 4096
    # No activation recompute since 2026-11-19: it fits (86 GB peak at 16 nodes) and is 9% faster.
    assert cfg.model.recompute_granularity is None
    assert not cfg.model.recompute_modules
    assert cfg.model.freeze_language_model and cfg.model.freeze_vision_model
    assert not cfg.model.freeze_vision_projection
    assert cfg.checkpoint.pretrained_checkpoint == recipes.EUROVL_9B_MCORE
    assert cfg.tokenizer.tokenizer_model == recipes.EUROVL_9B_HF
    assert cfg.checkpoint.save == f"{recipes.EUROVL_RUNS}/eurollm_9b_pa"
    assert cfg.logger.wandb_exp_name == "eurollm-9b-pa"
    # Its last checkpoint is what the 9B full SFT starts from.
    assert recipes._EUROLLM_SIZES["9b"]["pa_checkpoint"].rstrip("/").endswith(f"iter_{cfg.train.train_iters:07d}")


def test_2b_pa_config_keeps_its_names_and_parallelism():
    cfg = _pa("2b")
    assert cfg.model.tensor_model_parallel_size == 1 and cfg.model.sequence_parallel is False
    assert cfg.checkpoint.pretrained_checkpoint == recipes.EUROVL_MCORE
    assert cfg.model.recompute_granularity is None
    assert cfg.checkpoint.save == f"{recipes.EUROVL_RUNS}/eurollm_pa"
    assert cfg.logger.wandb_exp_name == "eurollm-pa"


def test_9b_sft_requires_9b_pa_checkpoint():
    if os.path.exists(recipes._EUROLLM_SIZES["9b"]["pa_checkpoint"]):
        pytest.skip("9B PA checkpoint exists")
    if not os.path.isdir(recipes.EUROVL_9B_HF):
        pytest.skip("9B assembled HF dir missing (cluster only)")
    with pytest.raises(FileNotFoundError, match="euro_vl_9b_pa_sft_config"):
        recipes.euro_vl_9b_sft_config()


# --- Qwen3EuroVL-8B (Qwen/Qwen3-8B backbone) ---


def test_qwen3_8b_provider_dims():
    p = recipes._make_qwen3_euro_vl_provider(**recipes._QWEN3_8B_ARCH)
    assert (p.num_layers, p.hidden_size, p.ffn_hidden_size) == (36, 4096, 12288)
    assert (p.num_attention_heads, p.num_query_groups, p.kv_channels) == (32, 8, 128)
    assert p.projector_output_dim == p.hidden_size
    assert p.share_embeddings_and_output_weights is False  # the 1.7B is tied, the 8B is not
    assert p.vocab_size == 151936 and p.qk_layernorm is True


def test_qwen3_2b_provider_unchanged_by_overrides():
    p = recipes._make_qwen3_euro_vl_provider()
    assert (p.num_layers, p.hidden_size, p.projector_output_dim) == (28, 2048, 2048)
    assert p.share_embeddings_and_output_weights is True


def test_qwen3_8b_arch_matches_hf_config():
    path = f"{recipes._SCRATCH}/hf_models/Qwen3-8B/config.json"
    if not os.path.isfile(path):
        pytest.skip("Qwen3-8B not downloaded (cluster only)")
    hf = json.load(open(path))
    arch = recipes._QWEN3_8B_ARCH
    assert arch["num_layers"] == hf["num_hidden_layers"]
    assert arch["hidden_size"] == hf["hidden_size"] == arch["projector_output_dim"]
    assert arch["ffn_hidden_size"] == hf["intermediate_size"]
    assert arch["num_attention_heads"] == hf["num_attention_heads"]
    assert arch["num_query_groups"] == hf["num_key_value_heads"]
    assert arch["share_embeddings_and_output_weights"] == hf["tie_word_embeddings"]
    assert hf["head_dim"] == 128 and hf["rope_theta"] == 1000000 and hf["rms_norm_eps"] == 1e-6
    assert hf["vocab_size"] == 151936


def _qwen3_pa(size):
    if not os.path.isdir(recipes._QWEN3_SIZES[size]["hf"]):
        pytest.skip(f"Qwen3 {size} assembled HF dir missing (cluster only)")
    fn = "qwen3_euro_vl_pa_sft_config" if size == "2b" else f"qwen3_euro_vl_{size}_pa_sft_config"
    return getattr(recipes, fn)()


def test_qwen3_8b_pa_config():
    cfg = _qwen3_pa("8b")
    assert cfg.model.tensor_model_parallel_size == 2 and cfg.model.sequence_parallel is True
    assert cfg.model.hidden_size == 4096 and cfg.model.share_embeddings_and_output_weights is False
    assert cfg.model.recompute_granularity is None  # the 8B has the headroom; see _QWEN3_SIZES
    assert cfg.model.freeze_language_model and cfg.model.freeze_vision_model
    assert cfg.checkpoint.pretrained_checkpoint == recipes.QWEN3_8B_EUROVL_MCORE
    assert cfg.tokenizer.tokenizer_model == recipes.QWEN3_8B_EUROVL_HF
    assert cfg.checkpoint.save == f"{recipes.EUROVL_RUNS}/qwen3_8b_pa"
    assert cfg.logger.wandb_exp_name == "qwen3-8b-pa"
    assert recipes._QWEN3_SIZES["8b"]["pa_checkpoint"].rstrip("/").endswith(f"iter_{cfg.train.train_iters:07d}")


def test_qwen3_2b_pa_config_keeps_its_names_and_parallelism():
    cfg = _qwen3_pa("2b")
    assert cfg.model.tensor_model_parallel_size == 1 and cfg.model.sequence_parallel is False
    assert cfg.checkpoint.pretrained_checkpoint == recipes.QWEN3_EUROVL_MCORE
    assert cfg.checkpoint.save == f"{recipes.EUROVL_RUNS}/qwen3_pa_pyav_vect"
    assert cfg.logger.wandb_exp_name == "qwen3-pa"
    assert cfg.logger.wandb_save_dir == f"{recipes.EUROVL_RUNS}/qwen3_pa/wandb"


def test_qwen3_2b_sft_config_keeps_its_names():
    if not os.path.exists(recipes._QWEN3_SIZES["2b"]["pa_checkpoint"]):
        pytest.skip("Qwen3 2B PA checkpoint missing (cluster only)")
    cfg = recipes.qwen3_euro_vl_2b_sft_config()
    assert cfg.checkpoint.pretrained_checkpoint == recipes._QWEN3_SIZES["2b"]["pa_checkpoint"]
    assert cfg.checkpoint.save == f"{recipes.EUROVL_RUNS}/qwen3_sft_full"
    assert cfg.logger.wandb_exp_name == "qwen3-sft-full"
    assert cfg.model.tensor_model_parallel_size == 1


def test_qwen3_8b_sft_requires_8b_pa_checkpoint():
    if os.path.exists(recipes._QWEN3_SIZES["8b"]["pa_checkpoint"]):
        pytest.skip("8B PA checkpoint exists")
    if not os.path.isdir(recipes.QWEN3_8B_EUROVL_HF):
        pytest.skip("Qwen3 8B assembled HF dir missing (cluster only)")
    with pytest.raises(FileNotFoundError, match="qwen3_euro_vl_8b_pa_sft_config"):
        recipes.qwen3_euro_vl_8b_sft_config()


# --- Sequence parallelism: the embedding must not scatter before the vision features go in ---


@pytest.mark.parametrize("make", ["_make_euro_vl_2b_provider", "_make_qwen3_euro_vl_provider"])
def test_language_model_keeps_full_sequence_embeddings(make, monkeypatch):
    """EuroVL writes image/video features into the FULL-length embeddings, then scatters to the
    sequence-parallel region itself. Qwen3VLGPTModel defaults scatter_embedding_sequence_parallel to
    True, which at TP=2 + sequence_parallel crashed the first step (a [1, 8192, 1] image mask against
    [1, 4096, 4096] embeddings), so the provider's False must reach the model."""
    from megatron.core.models.gpt import experimental_attention_variant_module_specs as specs

    from megatron.bridge.models.euro_vl import euro_vl_provider
    from megatron.bridge.models.qwen_vl import qwen35_vl_provider
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl import text_model

    seen = {}

    def fake_model(**kwargs):
        seen.update(kwargs)
        return object()

    # Only the constructor arguments matter here; skip everything that needs process groups.
    monkeypatch.setattr(text_model, "Qwen3VLGPTModel", fake_model)
    monkeypatch.setattr(specs, "get_transformer_block_with_experimental_attention_variant_spec", lambda *a, **k: None)
    monkeypatch.setattr(qwen35_vl_provider, "_patch_standard_attention_specs", lambda *a, **k: None)
    monkeypatch.setattr(euro_vl_provider, "_resolve_padded_vocab_size", lambda provider: provider.vocab_size)
    provider = getattr(recipes, make)()
    provider.provide_language_model(pre_process=True, post_process=True)
    assert provider.scatter_embedding_sequence_parallel is False
    assert seen["scatter_embedding_sequence_parallel"] is False


def _pa_hyperparameters(cfg):
    te = cfg.dataset.task_encoder
    return dict(
        train_iters=cfg.train.train_iters,
        micro_batch_size=cfg.train.micro_batch_size,
        global_batch_size=cfg.train.global_batch_size,
        seq_length=cfg.model.seq_length,
        lr=cfg.optimizer.lr,
        min_lr=cfg.optimizer.min_lr,
        weight_decay=cfg.optimizer.weight_decay,
        adam_betas=(cfg.optimizer.adam_beta1, cfg.optimizer.adam_beta2),
        clip_grad=cfg.optimizer.clip_grad,
        lr_warmup_iters=cfg.scheduler.lr_warmup_iters,
        lr_decay_iters=cfg.scheduler.lr_decay_iters,
        lr_decay_style=cfg.scheduler.lr_decay_style,
        freeze=(cfg.model.freeze_language_model, cfg.model.freeze_vision_model, cfg.model.freeze_vision_projection),
        calculate_per_token_loss=cfg.model.calculate_per_token_loss,
        average_in_collective=cfg.ddp.average_in_collective,
        mixture_file=cfg.dataset.mixture_file,
        packing_buffer_size=cfg.dataset.packing_buffer_size,
        num_workers=cfg.dataset.num_workers,
        sqrt_loss_weighting=te.sqrt_loss_weighting,
        skip_on_truncation=te.skip_on_truncation,
        min_answer_tokens_after_trim=te.min_answer_tokens_after_trim,
        eval_interval=cfg.validation.eval_interval,
        eval_iters=cfg.validation.eval_iters,
        save_interval=cfg.checkpoint.save_interval,
        seed=cfg.rng.seed,
    )


def test_every_pa_run_shares_the_2b_hyperparameters():
    # eurollm_pa_v2 (job 1873151): 3720 steps at GBS 1024, 10% warmup + cosine over the run,
    # 2e-4 -> 2e-5, no answer trimming (it predates the rule), packing buffer 90, 64 eval iters.
    expected = dict(
        train_iters=3720,
        micro_batch_size=1,
        global_batch_size=1024,
        seq_length=8192,
        lr=2e-4,
        min_lr=2e-5,
        weight_decay=0.01,
        adam_betas=(0.9, 0.95),
        clip_grad=1.0,
        lr_warmup_iters=372,
        lr_decay_iters=3720,
        lr_decay_style="cosine",
        freeze=(True, True, False),
        calculate_per_token_loss=False,
        average_in_collective=True,
        mixture_file=f"{recipes.EUROVL_ENERGON_ROOT}/mixture_pa.yaml",
        packing_buffer_size=90,
        num_workers=8,
        sqrt_loss_weighting=False,
        skip_on_truncation=True,
        min_answer_tokens_after_trim=None,
        eval_interval=500,
        eval_iters=64,
        save_interval=500,
        seed=1234,
    )
    for cfg in (_pa("2b"), _pa("9b"), _qwen3_pa("2b"), _qwen3_pa("8b")):
        assert _pa_hyperparameters(cfg) == expected


# --- DP overlap (2026-11-20/21): full SFT of the TP=2 backbones overlaps the data-parallel syncs in
# 256M-parameter buckets; the 2B recipes do not (no faster at TP=1, job 3034869) ---

_OVERLAP_SFT_RECIPES = [
    ("euro_vl_9b_sft_config", "_EUROLLM_SIZES", "9b"),
    ("qwen3_euro_vl_8b_sft_config", "_QWEN3_SIZES", "8b"),
]
_NO_OVERLAP_SFT_RECIPES = [
    ("euro_vl_2b_sft_config", "_EUROLLM_SIZES", "2b"),
    ("qwen3_euro_vl_2b_sft_config", "_QWEN3_SIZES", "2b"),
]


def _sft(fn, table, size):
    spec = getattr(recipes, table)[size]
    if not (os.path.isdir(spec["hf"]) and os.path.exists(spec["pa_checkpoint"])):
        pytest.skip(f"{fn}: HF dir or PA checkpoint missing (cluster only)")
    return getattr(recipes, fn)()


@pytest.mark.parametrize("fn, table, size", _OVERLAP_SFT_RECIPES)
def test_sft_overlaps_dp_syncs_in_256m_parameter_buckets(fn, table, size):
    cfg = _sft(fn, table, size)
    assert cfg.ddp.overlap_grad_reduce and cfg.ddp.overlap_param_gather
    assert cfg.ddp.use_distributed_optimizer
    # Parameters, not bytes: 17 buckets for the 9B's 5.03B parameters per GPU at TP=2.
    assert cfg.ddp.bucket_size == 268_435_456


@pytest.mark.parametrize("fn, table, size", _NO_OVERLAP_SFT_RECIPES)
def test_2b_sft_keeps_dp_syncs_unoverlapped(fn, table, size):
    cfg = _sft(fn, table, size)
    assert not cfg.ddp.overlap_grad_reduce and not cfg.ddp.overlap_param_gather
    # MCore's default bucketing, as in the Quokka/WOMBAT checkpoints, so those resume without overrides.
    assert cfg.ddp.bucket_size is None


def test_pa_keeps_dp_syncs_unoverlapped():
    for cfg in (_pa("2b"), _pa("9b"), _qwen3_pa("2b"), _qwen3_pa("8b")):
        assert not cfg.ddp.overlap_grad_reduce and not cfg.ddp.overlap_param_gather
        assert cfg.ddp.bucket_size is None


def test_qwen3_sft_with_video_pool_keeps_dp_syncs_unoverlapped(monkeypatch):
    # A micro-batch without video skips the pool, so overlapped syncs would deadlock.
    from megatron.bridge.models.euro_vl.video_pool import VIDEO_POOL_CORNER_ATTENTION

    monkeypatch.setenv("EUROVL_VIDEO_POOL", VIDEO_POOL_CORNER_ATTENTION)
    # The 8B: the 2B never overlaps, so it would not exercise the video-pool guard.
    cfg = _sft("qwen3_euro_vl_8b_sft_config", "_QWEN3_SIZES", "8b")
    assert cfg.model.video_pool == VIDEO_POOL_CORNER_ATTENTION
    assert not cfg.ddp.overlap_grad_reduce and not cfg.ddp.overlap_param_gather
    assert cfg.ddp.bucket_size is None
