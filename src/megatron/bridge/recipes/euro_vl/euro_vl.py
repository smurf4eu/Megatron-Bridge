# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""EuroVL training recipe.

Two configs for EuroLLM-1.7B-Instruct-2512 + MoonViT-SO-400M (interleaved M-RoPE), over real
Megatron-Energon weighted blends: :func:`euro_vl_2b_pa_sft_config` (projector-alignment
stage-1: freeze LLM+vision, train only the projector, caption-only blend) and
:func:`euro_vl_2b_sft_config` (stage-2: all modules trainable over the complete multi-category
``mixture.yaml`` blend, REQUIRES a PA checkpoint to already exist -- it continues from the
projector PA trained, not a random-init one).

This module also provides the Qwen3EuroVL oracle and a standalone Gemma2 backbone
experiment (see their own sections below).
"""

import logging
import math
import os
from dataclasses import dataclass

import torch
from megatron.core.optimizer import ParamGroupOverride, ParamKey

from megatron.bridge.models.euro_vl.euro_vl_processor import EuroVLProcessor
from megatron.bridge.models.euro_vl.euro_vl_provider import EuroVLModelProvider, Qwen3EuroVLModelProvider
from megatron.bridge.models.euro_vl.moonvit import MoonViTConfig
from megatron.bridge.models.euro_vl.utils import EUROLLM_PADDED_VOCAB_SIZE
from megatron.bridge.recipes.common import _sft_common_vlm
from megatron.bridge.recipes.utils.optimizer_utils import distributed_fused_adam_with_cosine_annealing
from megatron.bridge.training.config import (
    ConfigContainer,
    OptimizerConfigOverrideProvider,
    OptimizerConfigOverrideProviderContext,
)


logger = logging.getLogger(__name__)


@dataclass
class VideoPoolLROverrideProvider(OptimizerConfigOverrideProvider):
    """Standard overrides plus a scaled learning rate for the video pool's parameters.

    The pool's peak and final learning rates are ``video_pool_lr_mult`` times the run's; the warmup
    and decay shape are shared. Needs every pipeline stage to hold the pool (PP=1). At the anneal rate (5e-6) the CornerAttentionPool barely moved in
    1000 steps (v/o within 0.3% of their init), and the zero-initialised CAP-T weights would stay
    near zero, so a pooled anneal can scale the pool's rate alone.
    """

    video_pool_lr_mult: float = 1.0

    def build_config_overrides(
        self, context: OptimizerConfigOverrideProviderContext
    ) -> dict[ParamKey, ParamGroupOverride] | None:
        """Add the pool's learning-rate group to the standard overrides."""
        overrides = super().build_config_overrides(context) or {}
        if self.video_pool_lr_mult != 1.0:
            opt = context.optimizer_config
            key = ParamKey(name="*video_pool.*")
            # The scheduler reads max_lr/min_lr. lr_mult is read by nothing that sets the rate, but
            # it is part of the key MCore matches saved to current param groups by on resume
            # (wd_mult, lr_mult, is_expert_parallel, is_decoupled_lr). Without it the pool group
            # shares the default group's key, and a resume hands the pool's rate to the whole model.
            overrides[key] = {
                "max_lr": opt.lr * self.video_pool_lr_mult,
                "min_lr": opt.min_lr * self.video_pool_lr_mult,
                "lr_mult": self.video_pool_lr_mult,
            }
            chunks = context.model if isinstance(context.model, list) else [context.model]
            matched = [
                (n, p.numel())
                for c in chunks
                for n, p in c.named_parameters()
                if p.requires_grad and key.matches(p, n)
            ]
            if not matched:
                raise ValueError("video_pool_lr_mult is set but the model has no trainable video_pool parameters")
            logger.warning(
                "video pool LR x%g: max_lr=%.3g min_lr=%.3g on %d tensors / %d params (%s ...)",
                self.video_pool_lr_mult,
                overrides[key]["max_lr"],
                overrides[key]["min_lr"],
                len(matched),
                sum(n for _, n in matched),
                matched[0][0],
            )
        return overrides or None


_SCRATCH = os.environ["SCRATCH"]
# Assembled EuroVL HF checkpoint (from eurollm_bridge.py), built on EuroLLM-1.7B-Instruct-2512
# (rope_theta=1000000, max_position_embeddings=32768 -- NOT the stale 10000/4096 an older
# EuroLLM-1.7B-Instruct revision carried, which would silently corrupt the frozen LLM if used).
# Holds the tokenizer (vision tokens + chat template) and the MoonViT image-processor config.
# Carries the 10 grounding markers as single ids 128005-128014 (object_ref/box/point/quad/
# temporal); they were 7-9 context-dependent text pieces each, so a labelled box cost 51 tokens
# and now costs 26. Ordinary text tokenizes identically and the original 128005 embedding rows
# are bit-identical. The pre-marker tokenizer is kept as `euro_vl_2b_2512_pre_grounding_hf`.
# See docs/models/euro_vl/architecture-trace.md.
EUROVL_HF = f"{_SCRATCH}/hf_models/euro_vl_2b_2512_hf"
# Megatron-format conversion of the above (via convert_checkpoints.py import). The training
# loader only recognizes Megatron checkpoints for pretrained_checkpoint — pointing it at the
# raw HF dir silently loads nothing (checkpoint_exists() is False -> random init).
# `_v128512`: vocab padded from 128005 to 128512 rows so the (odd) EuroLLM vocab can be split
# across TP ranks; all other weights are byte-identical to euro_vl_2b_2512 (see
# sanity_check/pad_vocab_checkpoint.py and euro_vl/utils.py).
EUROVL_MCORE = f"{_SCRATCH}/megatron_models/euro_vl_2b_2512_v128512"
# Root of the prepared Energon datasets (energon-data/). Static default; override per
# launch with dataset.root=... or the EUROVL_ENERGON_ROOT env var.
EUROVL_ENERGON_ROOT = os.environ.get("EUROVL_ENERGON_ROOT", "/e/scratch/e-ext-2025e01-100/EuroVL-Data/energon-data")
# Assembled Qwen3EuroVL oracle checkpoint (from qwen3_euro_vl_bridge.py): Qwen3-1.7B
# LLM + MoonViT + Qwen3 tokenizer (vision tokens built in). See current.md.
# Qwen3 already carries object_ref/box/quad natively (151646-151651); the 4 it lacked --
# point/temporal start+end -- were added at 151669-151672. No resize and no vocab_size change:
# the declared 151936 already had 267 spare embedding rows. The pre-marker tokenizer is kept
# as `qwen3_euro_vl_2b_pre_grounding_hf`.
QWEN3_EUROVL_HF = f"{_SCRATCH}/hf_models/qwen3_euro_vl_2b_hf"
# Megatron-format conversion of the above (via convert_checkpoints.py import). The training
# loader only recognizes Megatron checkpoints for pretrained_checkpoint — pointing it at the
# raw HF dir silently loads nothing (checkpoint_exists() is False -> random init).
QWEN3_EUROVL_MCORE = f"{_SCRATCH}/megatron_models/qwen3_euro_vl_2b"
# Qwen3EuroVL-8B: Qwen/Qwen3-8B + MoonViT, assembled the same way (qwen3_euro_vl_bridge.py, then
# sanity_check/build_grounding_tokenizer.py). Same 151936 vocab and vision/grounding token ids.
QWEN3_8B_EUROVL_HF = f"{_SCRATCH}/hf_models/qwen3_euro_vl_8b_hf"
QWEN3_8B_EUROVL_MCORE = f"{_SCRATCH}/megatron_models/qwen3_euro_vl_8b"
# Common scratch prefix for all EuroVL TRAINING outputs (checkpoints + tb logs), one per-recipe
# subdir. Kept OFF $HOME (the default nemo_experiments/ dir lands in the HOME-bind-mounted cwd
# and can blow HOME quota) and separate from megatron_models/ (which holds converted weights).
EUROVL_RUNS = f"{_SCRATCH}/euro_vl_runs"

# EuroVL-9B: EuroLLM-9B-Instruct-2512v2 + MoonViT-SO-400M, assembled like the 2B (eurollm_bridge.py,
# then sanity_check/build_grounding_tokenizer.py). Same 128000-token base vocabulary as the 1.7B, so
# the same 128015 ids and the same pinned 128512 padded vocab.
EUROVL_9B_HF = f"{_SCRATCH}/hf_models/euro_vl_9b_2512v2_hf"
EUROVL_9B_MCORE = f"{_SCRATCH}/megatron_models/euro_vl_9b_2512v2_v128512"
# EuroLLM-9B-Instruct-2512v2's decoder (its config.json). head_dim (128), rope_theta (1e6), SwiGLU,
# RMSNorm eps and untied embeddings are the 1.7B's, so mrope_section=[24,20,20] still fits.
_EUROLLM_9B_ARCH = dict(
    num_layers=42,
    hidden_size=4096,
    ffn_hidden_size=12288,
    num_attention_heads=32,
    num_query_groups=8,
    projector_output_dim=4096,
)

# Per-size settings of the EuroLLM-backbone recipes. The 9B runs at TP=2: a ~9B EuroVL at 8K does
# not fit with DDP at TP=1 on any node count (params + fp32 grads alone are ~58 GB per GPU).
_EUROLLM_SIZES = {
    "2b": dict(
        arch={},
        hf=EUROVL_HF,
        mcore=EUROVL_MCORE,
        tp=1,
        recompute_modules=None,
        # No DP overlap: at TP=1 the 2B's whole data-parallel sync is ~0.16 s of a ~3.6 s step, and
        # overlapping it was no faster (Qwen3 2B, job 3034869; see _enable_sft_dp_overlap).
        dp_overlap=False,
        run_prefix="eurollm",
        # `_v128512` holds the vocab-padded copy of the PA run (sanity_check/pad_vocab_checkpoint.py):
        # the model is now built with a padded vocabulary, so the original 128005-row checkpoint no
        # longer matches. Weights are otherwise byte-identical to eurollm_pa_v2/iter_0003720.
        pa_checkpoint=f"{EUROVL_RUNS}/eurollm_pa_v2_v128512/iter_0003720/",
    ),
    "9b": dict(
        arch=_EUROLLM_9B_ARCH,
        hf=EUROVL_9B_HF,
        mcore=EUROVL_9B_MCORE,
        tp=2,
        # No activation recompute (was ["core_attn", "mlp"] through WOMBAT). Measured 2026-11-19 on 16 nodes,
        # TP=2, GBS 64 (2 micro-batches per step, as at 256 nodes), same data (job 2994047): 3.30 vs 3.62 s/step
        # (-9%), peak allocated 86.1 vs 73.7 GB after step 5, nvidia-smi max 88.8 GiB of 95.6. Later steps go
        # higher: 91.0 GB allocated after steps 21-25, nvidia-smi 89.8 GiB (job 3034868), so ~6 GiB is left.
        # More nodes shard the optimizer further (64 nodes ~1.4 GB lower, 256 nodes ~1.7 GB). If a run OOMs,
        # restore ["mlp"] (saves ~11 GB of the 12).
        recompute_modules=None,
        dp_overlap=True,  # see _enable_sft_dp_overlap
        run_prefix="eurollm_9b",
        pa_checkpoint=f"{EUROVL_RUNS}/eurollm_9b_pa/iter_0003720/",  # final iter of euro_vl_9b_pa_sft_config
    ),
}

# Gradient bucket size of the full-SFT recipes, in PARAMETERS (not bytes). See _enable_sft_dp_overlap.
_SFT_DDP_BUCKET_SIZE = 256 * 1024 * 1024


def _enable_sft_dp_overlap(cfg: ConfigContainer) -> None:
    """Overlap the data-parallel gradient and weight syncs with compute, in 256M-parameter buckets.

    The gradient reduce-scatter of each bucket starts during the last micro-batch's backward as soon
    as the bucket's gradients are complete; the weight all-gather of each bucket runs during the next
    step's first forward. Measured 2026-11-20 on EuroVL-9B (EuroLLM-9B), 16 nodes, TP=2, GBS 64, no
    recompute, same data, steps 10-30 (jobs 2994047, 3015094, 3034164): 3.30 s/step without overlap,
    3.22 with MCore's default buckets (max(40M, 1M x DP) parameters = 40M at DP=32: 97 buckets), 3.00
    with 128M, 2.88 with 256M (17 buckets). Peak memory and losses unchanged. Saving, resuming and
    validation work with it (job 3034868, 2026-11-21). A fixed size also keeps the bucket layout
    independent of the node count, which MCore's DP-scaled default does not.

    Only the sizes with ``dp_overlap=True`` (the TP=2 backbones: EuroLLM-9B, Qwen3-8B) use it. On the
    Qwen3 2B (TP=1, 16 nodes, GBS 256 = 4 micro-batches per GPU, job 3034869, 2026-11-21) it was no
    faster: 3.72 s/step without overlap, 3.89 with MCore's default buckets, 3.76 with 256M. The Qwen3-8B
    is unmeasured.

    Needs EuroVLModel's fixed module order (``vision_participation_term``): with overlap, ranks that
    run different modules, or the same modules in a different order, deadlock (job 2993513).

    A checkpoint saved without overlap, or with another bucket size, cannot be resumed with these
    settings (the ``dp_reshardable`` optimizer state is stored per bucket). Resume such runs with
    ``ddp.overlap_grad_reduce=false ddp.overlap_param_gather=false ddp.bucket_size=null``.
    """
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.overlap_param_gather = True
    cfg.ddp.bucket_size = _SFT_DDP_BUCKET_SIZE


def _make_euro_vl_2b_provider(**arch_overrides) -> EuroVLModelProvider:
    """Build EuroVLModelProvider: EuroLLM-1.7B-Instruct-2512 + MoonViT-SO-400M, M-RoPE.

    M-RoPE (interleaved t/h/w position ids) is :class:`EuroVLModelProvider`'s default as of
    2026-09 -- ``position_embedding_type``/``apply_rope_fusion``/``mrope_section``/
    ``qk_layernorm`` all come from the provider's own defaults and are not overridden here.

    ``arch_overrides`` replace the 1.7B decoder dims for another EuroLLM size (``_EUROLLM_9B_ARCH``).
    """
    kwargs = dict(
        # EuroLLM-1.7B architecture
        num_layers=24,
        hidden_size=2048,
        ffn_hidden_size=5632,
        num_attention_heads=16,
        num_query_groups=8,
        kv_channels=128,  # EuroLLM head_dim; mrope_section=[24,20,20] sums to half of this
        # vocab_size: 128000 (EuroLLM) + 5 vision specials (128000-128004) + 10 grounding
        # markers (128005-128014). Must match the tokenizer: setup.py raises when the model's
        # vocab_size is below the tokenizer's. Still <= EUROLLM_PADDED_VOCAB_SIZE, so Megatron
        # checkpoint shapes are unchanged and existing PA/SFT checkpoints stay loadable.
        vocab_size=128015,
        make_vocab_size_divisible_by=128,
        # Pad the (odd) 128005 vocab up to a TP-divisible size; required for TP>1
        # (VocabParallelEmbedding splits vocab across TP ranks). Harmless at TP=1.
        should_pad_vocab=True,
        # One pinned size instead of Megatron's per-TP rule, so a checkpoint saved at one TP
        # degree loads at TP=1/2/4 (see euro_vl/utils.py). Checkpoints written before this was
        # introduced hold 128005 rows and must be migrated (sanity_check/pad_vocab_checkpoint.py).
        padded_vocab_size=EUROLLM_PADDED_VOCAB_SIZE,
        seq_length=32768,  # EuroLLM-1.7B-Instruct-2512 max_position_embeddings -> overrided to 8192 for the instruct training stage
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        rotary_base=1000000,  # EuroLLM-1.7B-Instruct-2512's rope_theta; must match the base model
        rotary_percent=1.0,
        gated_linear_unit=True,
        # EuroLLM is SwiGLU (SiLU-gated MLP). The TransformerConfig default is GELU
        activation_func=torch.nn.functional.silu,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        add_bias_linear=False,
        add_qkv_bias=False,
        share_embeddings_and_output_weights=False,
        bias_activation_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        bias_dropout_fusion=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        # Vision — vendored MoonViT-SO-400M config (in-repo, serializes cleanly).
        vision_config=MoonViTConfig(),
        projector_input_dim=4608,  # 4 * 1152 (MoonViT hidden * merge kernel size (2,2))
        projector_output_dim=2048,
        use_bidirectional_image_attention=False,
    )
    kwargs.update(arch_overrides)
    return EuroVLModelProvider(**kwargs)


# =============================================================================
# EuroVL 2B SFT Configuration
# =============================================================================
# Minimum MoonViT patches per image in full SFT (both backbones); see _sft_task_encoders.
SFT_IMAGE_MIN_TOKEN_LIMIT = 336


def _sft_task_encoders(processor, seq_length: int, pixel_dtype: torch.dtype) -> tuple:
    """Training and validation task encoders for a full-SFT recipe, shared by every backbone.

    Both encoders: sqrt loss weighting, the answer-trim rule (``min_answer_tokens_after_trim=128``)
    and loader pixels in ``pixel_dtype`` (the model's params dtype; float32 pixels doubled the
    loader's host memory and spilled into GH200 HBM, see architecture-trace.md).

    JPEG augmentation, training only. Every stored training image is JPEG q92, and iter 18615's
    grounding collapses on re-compressed images, worst around q75 (RefCOCO testA 31.3 at q75 vs
    89.4 clean). Half the images are re-encoded at a uniform quality in 60-100, covering
    real-world q70-85 and that dip; the other half keep their stored bytes, protecting clean
    accuracy. A grounding-only anneal with it lifts q75 to 88.5 (architecture-trace.md). Validation
    gets an identical encoder without it, so val loss stays comparable with earlier runs.
    ``EUROVL_JPEG_AUG_PROB=0`` turns it off (e.g. an anneal arm compared with a control that ran
    without it); the encoder objects are built here, so CLI overrides cannot reach it.

    Image token floor: images below ``SFT_IMAGE_MIN_TOKEN_LIMIT`` (336) patches are upscaled to it.
    Set here so both backbones train with it, rather than inherited from whichever assembled HF dir
    the processor was loaded from: the Qwen3 dir carried it in preprocessor_config.json (hand-added
    2026-10-15) and the EuroLLM dir did not, so the two Quokka runs would have differed. The 2026-10-15
    inference A/B found it +2.5 points on affected items (small OCR crops, MMStar, CountBench) with no
    harm elsewhere. Video frames are sized by the video processor and are unaffected.

    Args:
        processor: The recipe's EuroVL processor (carries the seq_length-derived video budget). Its
            image processor's ``min_token_limit`` is set in place.
        seq_length: Packed sequence length.
        pixel_dtype: dtype of ``pixel_values`` / ``pixel_values_videos`` handed to the model.

    Returns:
        ``(train_task_encoder, validation_task_encoder)``.
    """
    from megatron.bridge.data.energon.euro_vl_task_encoder import EuroVLTaskEncoder, JpegAugmentConfig

    image_processor = processor.image_processor
    if not 0 < SFT_IMAGE_MIN_TOKEN_LIMIT <= image_processor.in_token_limit:
        raise ValueError(
            f"SFT_IMAGE_MIN_TOKEN_LIMIT={SFT_IMAGE_MIN_TOKEN_LIMIT} must be in (0, in_token_limit="
            f"{image_processor.in_token_limit}]"
        )
    image_processor.min_token_limit = SFT_IMAGE_MIN_TOKEN_LIMIT

    jpeg_prob = float(os.environ.get("EUROVL_JPEG_AUG_PROB", "0.5"))
    common = dict(
        processor=processor,
        seq_length=seq_length,
        sqrt_loss_weighting=True,
        min_answer_tokens_after_trim=128,
        pixel_dtype=pixel_dtype,
    )
    train = EuroVLTaskEncoder(
        **common,
        jpeg_augment=JpegAugmentConfig(prob=jpeg_prob, quality_min=60, quality_max=100) if jpeg_prob > 0 else None,
    )
    return train, EuroVLTaskEncoder(**common)


def _build_base_sft_config(seq_length: int = 8192, size: str = "2b") -> ConfigContainer:
    """Shared builder for :func:`euro_vl_2b_sft_config` and :func:`euro_vl_2b_pa_sft_config`.

    ``seq_length`` must be chosen here, not by a CLI override afterwards: the processor (whose
    video token budget is a fraction of it), the task encoder (pack length) and the provider are
    all built from it below. ``run_recipe.py --seq_length N`` passes it through.

    Model, parallel settings, kernels, real energon ``mixture.yaml`` blend, packing, and DDP --
    everything except which checkpoint to initialize from, since the two public configs disagree
    on that (:func:`euro_vl_2b_sft_config` requires a PA checkpoint; :func:`euro_vl_2b_pa_sft_config`
    is the stage that produces one, so it must not depend on one existing yet -- it cannot call
    :func:`euro_vl_2b_sft_config` as its base the way the Qwen3 PA config calls its own SFT
    config, since that would make PA require a PA checkpoint to run).

    ``size`` picks the EuroLLM backbone from ``_EUROLLM_SIZES`` ("2b" or "9b").
    """
    from megatron.bridge.data.energon.euro_vl_energon_provider import EuroVLEnergonProvider
    from megatron.bridge.data.energon.euro_vl_task_encoder import EuroVLTaskEncoder

    spec = _EUROLLM_SIZES[size]
    cfg = _sft_common_vlm()

    # Model configuration
    cfg.model = _make_euro_vl_2b_provider(**spec["arch"])

    # Parallel settings
    cfg.model.tensor_model_parallel_size = spec["tp"]
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.context_parallel_size = 1
    cfg.model.sequence_parallel = spec["tp"] > 1
    if spec["recompute_modules"]:
        cfg.model.recompute_granularity = "selective"
        cfg.model.recompute_modules = list(spec["recompute_modules"])

    # VLM-specific settings
    cfg.model.freeze_language_model = False
    cfg.model.freeze_vision_model = False
    cfg.model.freeze_vision_projection = False

    # TE / Transformer implementation
    cfg.model.transformer_impl = "transformer_engine"

    # Kernel selections
    cfg.model.attention_backend = "auto"
    cfg.model.cross_entropy_loss_fusion = True
    # "te", not "native": benchmarked on one GH200 at EuroVL shapes (logits 8192x1x128005) the
    # TE fused kernel is 5.29 ms vs 17.35 ms fwd+bwd and allocates 0 MiB of extra peak vs ~9.8 GiB,
    # at identical numerics (both 1.91e-06 max abs err vs an fp32 reference). The native path
    # materializes an fp32 copy of the logits, which is what OOM'd 16k training (7.81 GiB alloc).
    cfg.model.cross_entropy_fusion_impl = "te"

    # Long context for the energon stage. Set before building the task encoder / provider
    # below so seq_length propagates to both (they read cfg.model.seq_length at build).
    cfg.model.seq_length = seq_length

    # Training config
    cfg.train.train_iters = 500
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 1

    # Validation config
    cfg.validation.eval_interval = 500
    cfg.validation.eval_iters = 32

    # square-root normalized per-token loss (Qwen3-VL)
    cfg.model.calculate_per_token_loss = True

    opt_cfg, scheduler_cfg = distributed_fused_adam_with_cosine_annealing(
        lr_warmup_iters=500,
        lr_decay_iters=50000,
        max_lr=5e-5,
        min_lr=5e-6,
    )
    cfg.optimizer = opt_cfg
    cfg.scheduler = scheduler_cfg

    # Optimizer precision settings
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32

    # Real Megatron-Energon data path. The processor loads the tokenizer (vision tokens +
    # chat template) and MoonViT image-processor config from the single assembled HF
    # checkpoint dir.
    processor = EuroVLProcessor.from_pretrained(spec["hf"], seq_length=cfg.model.seq_length)
    task_encoder = EuroVLTaskEncoder(
        processor=processor,
        seq_length=cfg.model.seq_length,
        sqrt_loss_weighting=True,
        # Overflow that falls inside the final answer is trimmed instead of skipped when >= 128
        # answer tokens survive. A 2026-09 census rescued the same count for any threshold in
        # 64..512 (trimmable answers are long captions / document conversions), so 128 is not
        # a sensitive choice.
        min_answer_tokens_after_trim=128,
    )
    cfg.dataset = EuroVLEnergonProvider(
        root=EUROVL_ENERGON_ROOT,
        mixture_file=os.path.join(EUROVL_ENERGON_ROOT, "mixture.yaml"),
        seq_length=cfg.model.seq_length,
        micro_batch_size=cfg.train.micro_batch_size,
        global_batch_size=cfg.train.global_batch_size,
        num_workers=8,
        task_encoder=task_encoder,
        # Energon fill-to-seq_length packing (requires train.micro_batch_size=1).
        # Mutually exclusive with pack_sequences_in_batch.
        packing_buffer_size=256,
        pack_sequences_in_batch=False,
        # Do NOT let energon eagerly decode media: with auto_decode=False every sample reaches
        # the task encoder as raw bytes, so _cook does bounded, native-resolution, on-demand
        # decode (images via PIL; video via video_processor.decode_video_bytes -> only the
        # policy-planned frame count) instead of energon decoding whole clips into RAM
        # (~2.6 GB/clip -> OOM/slow buffer fill). Without it EVERY video sample raises
        # "auto-decoded video has no fps for timestamps" in _frames_from_video and is dropped
        # (measured: 62,788 failures / 0 iterations on a video-only mixture, job 1911843).
        energon_dataset_kwargs={"auto_decode": False},
    )

    # Load the assembled EuroVL weights (EuroLLM + MoonViT; projector random). MUST be the
    # Megatron-converted dir, NOT the HF dir (the loader silently skips a raw HF checkpoint
    # -> random init -> loss ~ ln(vocab)). Callers may override this.
    cfg.checkpoint.pretrained_checkpoint = spec["mcore"]

    # Same override the Qwen3/Gemma arms use (missing here previously -- confirmed the eurollm_pa
    # checkpoints' bundled iter_*/tokenizer dirs were all empty as a result): without
    # tokenizer_type="HuggingFaceTokenizer" this defaults to NullTokenizer, whose
    # save_tokenizer_assets branch writes nothing (the dir still gets created, just left empty).
    # Inference/eval can then load the tokenizer from the checkpoint itself.
    cfg.checkpoint.save_tokenizer_assets = True
    cfg.tokenizer.tokenizer_type = "HuggingFaceTokenizer"
    cfg.tokenizer.tokenizer_model = spec["hf"]

    # DDP settings
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.overlap_param_gather = False
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.grad_reduce_in_fp32 = True
    # Per-token loss requires the DP grad collective to SUM, not average: MCore sets
    # gradient_scaling_factor=1.0 and the single global division by the total weight-sum
    # (Sum_i sqrt(T_i)) happens once in finalize_model_grads — the Σwℓ/Σw of the sqrt
    # loss. MCore hard-asserts on average_in_collective=True + per-token loss at DDP init.
    cfg.ddp.average_in_collective = False
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"

    # FP8 and MXFP8 settings (disabled by default)
    cfg.mixed_precision = "bf16_mixed"

    return cfg


def euro_vl_2b_sft_config(seq_length: int = 8192) -> ConfigContainer:
    """Full-SFT config for EuroVL-2B (EuroLLM-1.7B-Instruct-2512); see :func:`_euro_vl_sft_config`."""
    return _euro_vl_sft_config(seq_length, size="2b")


def euro_vl_9b_sft_config(seq_length: int = 8192) -> ConfigContainer:
    """Full-SFT config for EuroVL-9B (EuroLLM-9B-Instruct-2512v2, TP=2); see :func:`_euro_vl_sft_config`.

    Requires the 9B PA run (:func:`euro_vl_9b_pa_sft_config`) to have finished.
    """
    return _euro_vl_sft_config(seq_length, size="9b")


def _euro_vl_sft_config(seq_length: int, size: str) -> ConfigContainer:
    """SFT config for EuroVL (EuroLLM-Instruct + MoonViT-SO-400M, M-RoPE) —
    all modules trainable, over a real Megatron-Energon (Crude) weighted blend.

    **Requires a PA checkpoint to already exist** (see :func:`euro_vl_2b_pa_sft_config`):
    initializes from the highest-iteration ``iter_*`` checkpoint under ``euro_vl_runs/eurollm_pa``,
    not the random-projector base checkpoint. Raises ``FileNotFoundError`` if no PA checkpoint
    exists yet -- this stage should never silently start from a random-init projector, which
    would make PA-vs-no-PA comparisons meaningless.

    Default: 1 node, 1 GPU (2B model fits on a single GPU at TP=1).

    The data mix is built at runtime from a directory of prepared datasets (``root``) and
    ``mixture.yaml`` in that directory — InternVL-style **repeat factors** ``r`` per dataset
    (epochs per dataset; effective samples = ``r * size``; ``r=0`` excludes; ``r in [0,4]``).
    Edit ``energon-data/mixture.yaml`` to control the blend; a missing file = all ``r=1``::

        image/captioning:
          cc12m: 0.3
          sharegpt4o: 2.0
          ...
        multimage/..
        video/..

    The provider logs each dataset's r / size / step-share.

    Sequence packing: ``packing_buffer_size`` enables energon fill-to-``seq_length`` packing
    (InternVL / Nemotron-Nano-V2 style) — each training sequence packs ~``seq_length`` /
    avg-sample-length samples via THD/varlen attention, decoupled from ``micro_batch_size``.
    This requires ``train.micro_batch_size=1`` (THD/CP) and is mutually exclusive with
    ``pack_sequences_in_batch``; the provider asserts both. Launch example::

        train.micro_batch_size=1 train.global_batch_size=128 train.train_iters=10000

    ``train_iters`` is **not** auto-derived under packing — set it explicitly at launch
    (a sample-count → step estimate is ill-defined once packing collapses many samples
    per step). A packing-aware estimate is a tracked follow-up.

    Energon imports are local so the other EuroVL recipes do not require
    ``megatron-energon`` to be installed.
    """
    spec = _EUROLLM_SIZES[size]
    cfg = _build_base_sft_config(seq_length=seq_length, size=size)

    # Requires a PA checkpoint to already exist -- this stage continues from the projector PA
    # trained, not a random-init one. Raises rather than silently falling back to the
    # random-projector base checkpoint, which would make PA-vs-no-PA comparisons meaningless.
    pa_checkpoint = spec["pa_checkpoint"]
    if not os.path.exists(pa_checkpoint):
        raise FileNotFoundError(
            f"No PA checkpoint found at {pa_checkpoint!r}. Run euro_vl_{size}_pa_sft_config first."
        )
    cfg.checkpoint.pretrained_checkpoint = pa_checkpoint
    logger.info("Continuing from PA checkpoint: %s", cfg.checkpoint.pretrained_checkpoint)

    # Same training/validation encoders as the Qwen3 full SFT (bf16 pixels, train-only JPEG
    # augmentation, clean validation encoder); the base config's processor is reused.
    cfg.dataset.task_encoder, cfg.dataset.validation_task_encoder = _sft_task_encoders(
        cfg.dataset.task_encoder.processor, seq_length, cfg.model.params_dtype
    )

    # Full-SFT schedule: same shape as PA (10% linear warmup, cosine decay over the run), but a
    # lower peak LR since this stage fine-tunes the whole model (LLM+vision+projector) rather
    # than just aligning a random-init projector, and stronger weight decay (0.05 vs PA's 0.01
    # Nemotron Stage 0 value) since a full-parameter update needs more regularization than a
    # projector-only one to avoid overfitting the larger trainable surface.
    # The schedule is RELATIVE so it follows `train.train_iters` whatever the launch sets.
    # Baking absolute counts here (lr_warmup_iters=round(0.1*train_iters), lr_decay_iters=
    # train_iters) silently broke long runs: both were computed from the recipe's DEFAULT
    # train_iters=500, and a CLI override of train.train_iters does NOT recompute them -- so
    # `train.train_iters=10000` finished the whole cosine cycle by iteration 500 and trained the
    # remaining 95% pinned at min_lr. `lr_decay_iters=None` is resolved to train.train_iters at
    # runtime (training/config.py), and lr_warmup_fraction is applied to that resolved value.
    opt_cfg, scheduler_cfg = distributed_fused_adam_with_cosine_annealing(
        lr_decay_iters=None,  # -> train.train_iters, after CLI overrides
        max_lr=2e-5,
        min_lr=2e-6,
        weight_decay=0.05,
    )
    scheduler_cfg.lr_warmup_iters = 0  # mutually exclusive with lr_warmup_fraction
    scheduler_cfg.lr_warmup_fraction = 0.1  # 10% linear warmup, as before
    opt_cfg.use_precision_aware_optimizer = False
    opt_cfg.main_grads_dtype = torch.float32
    opt_cfg.main_params_dtype = torch.float32
    opt_cfg.exp_avg_dtype = torch.float32
    opt_cfg.exp_avg_sq_dtype = torch.float32
    cfg.optimizer = opt_cfg
    cfg.scheduler = scheduler_cfg

    run = f"{spec['run_prefix']}_sft"
    cfg.checkpoint.save = f"{EUROVL_RUNS}/{run}"
    cfg.checkpoint.load = cfg.checkpoint.save  # resume from same dir (empty 1st run -> uses pretrained)
    cfg.logger.tensorboard_dir = None  # W&B only (TB is enabled by a non-None dir; disable it)
    cfg.logger.wandb_project = "EuroVL"
    cfg.logger.wandb_exp_name = run.replace("_", "-")
    cfg.logger.wandb_save_dir = f"{EUROVL_RUNS}/{run}/wandb"

    # Full SFT of the 9B only; the 2B and the PA configs keep the syncs unoverlapped.
    if spec["dp_overlap"]:
        _enable_sft_dp_overlap(cfg)

    return cfg


def euro_vl_2b_pa_sft_config(seq_length: int = 8192) -> ConfigContainer:
    """PA config for EuroVL-2B (EuroLLM-1.7B-Instruct-2512); see :func:`_euro_vl_pa_config`."""
    return _euro_vl_pa_config(seq_length, size="2b")


def euro_vl_9b_pa_sft_config(seq_length: int = 8192) -> ConfigContainer:
    """PA config for EuroVL-9B (EuroLLM-9B-Instruct-2512v2, TP=2); see :func:`_euro_vl_pa_config`."""
    return _euro_vl_pa_config(seq_length, size="9b")


def _match_2b_pa_data_settings(cfg: ConfigContainer) -> None:
    """Data-side settings every PA run shares with the 2B PA run (``eurollm_pa_v2``, job 1873151).

    That run predates the answer-trim rule (2026-09-22), so overflowing samples were skipped,
    not trimmed; its launcher set packing_buffer_size=90 and eval_iters=64.
    """
    cfg.dataset.task_encoder.min_answer_tokens_after_trim = None
    cfg.dataset.packing_buffer_size = 90
    cfg.validation.eval_iters = 64


def _euro_vl_pa_config(seq_length: int, size: str) -> ConfigContainer:
    """EuroVL (EuroLLM-Instruct + MoonViT, M-RoPE) **projector-alignment (PA /
    stage-1)** config.

    Freezes the pretrained LLM + vision tower and trains ONLY the (random-init) multimodal
    projector so it learns to map MoonViT features into the EuroLLM embedding space — the
    standard VLM stage-1 alignment, mirroring :func:`qwen3_euro_vl_pa_sft_config`. Starts from
    the random-projector base checkpoint (NOT :func:`euro_vl_2b_sft_config`, which requires a
    PA checkpoint that this function is the one that produces).

    Hyperparameters match Nemotron's published Stage 0 (projector-alignment) config, same as
    the Qwen3 PA run: ``max_lr=2e-4``, ``global_batch_size=1024``, 10% linear warmup,
    ``weight_decay=0.01``, cosine decay over the run. ``train_iters=3720`` is the step count both
    2B PA runs used (``eurollm_pa_v2`` and ``qwen3_pa_pyav_vect``); every size keeps it so the
    projector sees the same number of samples whatever the backbone.

    Launch (freezing + LR/batch baked in)::

        uv run --no-sync python -m torch.distributed.run --nproc_per_node=4 \\
            scripts/training/run_recipe.py --recipe euro_vl_2b_pa_sft_config --step_func vlm_step \\
            dataset.num_workers=8
    """
    cfg = _build_base_sft_config(seq_length=seq_length, size=size)

    # PA: freeze the pretrained LLM + vision tower; train only the projector.
    cfg.model.freeze_language_model = True
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_vision_projection = False

    # Caption-only PA blend (image/multiimage/video captioning), not the full mixture.yaml.
    cfg.dataset.mixture_file = os.path.join(EUROVL_ENERGON_ROOT, "mixture_pa.yaml")

    # PA does NOT use the sqrt-weighted per-token loss: it needs calculate_per_token_loss=False
    # (local per-microbatch mean loss + averaged DP collective) for the freeze/small-LR projector
    # regime below, which is the OPPOSITE pairing from the sqrt scheme (that requires
    # calculate_per_token_loss=True + average_in_collective=False, see euro_vl_2b_sft_config
    # above). The base config's task_encoder was already constructed with
    # sqrt_loss_weighting=True; left unchanged here, the loss_mask would still carry per-sample
    # 1/sqrt(N) weights into a mean-loss computation that expects uniform weights, making the
    # per-microbatch normalization pack-composition-dependent instead of the intended global
    # Σwℓ/Σw. Turn sqrt weighting off for PA so the loss_mask matches the loss path actually used.
    cfg.dataset.task_encoder.sqrt_loss_weighting = False
    cfg.model.calculate_per_token_loss = False
    cfg.ddp.average_in_collective = True
    _match_2b_pa_data_settings(cfg)

    # global_batch_size=1024 already comes from the base config's default; no override needed.

    # Projector-only schedule: Nemotron-matched LR/warmup/weight_decay + cosine decay over the run.
    cfg.train.train_iters = 3720  # the 2B PA runs' step count; shared by every size
    opt_cfg, scheduler_cfg = distributed_fused_adam_with_cosine_annealing(
        lr_warmup_iters=round(0.1 * cfg.train.train_iters),  # Nemotron: 10% linear warmup
        lr_decay_iters=cfg.train.train_iters,  # cosine completes over the actual run
        max_lr=2e-4,
        min_lr=2e-5,
        weight_decay=0.01,  # Nemotron Stage 0
    )
    # Preserve the fp32 optimizer-state settings the base config relies on.
    opt_cfg.use_precision_aware_optimizer = False
    opt_cfg.main_grads_dtype = torch.float32
    opt_cfg.main_params_dtype = torch.float32
    opt_cfg.exp_avg_dtype = torch.float32
    opt_cfg.exp_avg_sq_dtype = torch.float32
    cfg.optimizer = opt_cfg
    cfg.scheduler = scheduler_cfg

    # Write checkpoints/logs to scratch (PA subdir), NOT the $HOME-bound cwd. PA converges fast,
    # so save more often than the SFT default.
    run = f"{_EUROLLM_SIZES[size]['run_prefix']}_pa"
    cfg.checkpoint.save = f"{EUROVL_RUNS}/{run}"
    cfg.checkpoint.load = cfg.checkpoint.save  # resume from same dir (empty 1st run -> uses pretrained)
    cfg.logger.tensorboard_dir = None  # W&B only (TB is enabled by a non-None dir; disable it)
    # W&B (project only — the API key comes from the WANDB_API_KEY env var, never committed).
    cfg.logger.wandb_project = "EuroVL"
    cfg.logger.wandb_exp_name = run.replace("_", "-")
    cfg.logger.wandb_save_dir = f"{EUROVL_RUNS}/{run}/wandb"

    return cfg


# =============================================================================
# Qwen3EuroVL oracle — Qwen3-1.7B backbone + MoonViT, interleaved M-RoPE
# =============================================================================
# Qwen3-8B's decoder (its config.json). head_dim (128), rope_theta (1e6), QK-norm, SwiGLU and RMSNorm
# eps (1e-6) are Qwen3-1.7B's; unlike the 1.7B, the 8B does NOT tie its embeddings.
_QWEN3_8B_ARCH = dict(
    num_layers=36,
    hidden_size=4096,
    ffn_hidden_size=12288,
    num_attention_heads=32,
    num_query_groups=8,
    share_embeddings_and_output_weights=False,
    projector_output_dim=4096,
)

# Per-size settings of the Qwen3-backbone recipes; names and paths of the 2B runs are kept as they
# were. The 8B runs at TP=2 for the same reason as EuroVL-9B (see _EUROLLM_SIZES). 151936 splits
# evenly at TP=2 and 4, so the Qwen3 vocab needs no padding at any TP. No activation recompute: at 4
# nodes the 8B peaked at 87.7 GB of 95 (~82 GB expected at 64 nodes), against the 9B's 93.5.
_QWEN3_SIZES = {
    "2b": dict(
        arch={},
        hf=QWEN3_EUROVL_HF,
        mcore=QWEN3_EUROVL_MCORE,
        tp=1,
        dp_overlap=False,  # no faster at TP=1 (job 3034869); see _enable_sft_dp_overlap
        # `qwen3_pa_pyav_vect` is the newest Qwen3 PA run and matches the EuroLLM PA's 3720 iterations.
        pa_save="qwen3_pa_pyav_vect",
        pa_wandb=("qwen3-pa", "qwen3_pa"),
        pa_checkpoint=f"{EUROVL_RUNS}/qwen3_pa_pyav_vect/iter_0003720/",
        sft_save="qwen3_sft_full",
        sft_wandb="qwen3-sft-full",
    ),
    "8b": dict(
        arch=_QWEN3_8B_ARCH,
        hf=QWEN3_8B_EUROVL_HF,
        mcore=QWEN3_8B_EUROVL_MCORE,
        tp=2,
        dp_overlap=True,  # see _enable_sft_dp_overlap
        pa_save="qwen3_8b_pa",
        pa_wandb=("qwen3-8b-pa", "qwen3_8b_pa"),
        pa_checkpoint=f"{EUROVL_RUNS}/qwen3_8b_pa/iter_0003720/",  # final iter of qwen3_euro_vl_8b_pa_sft_config
        sft_save="qwen3_8b_sft_full",
        sft_wandb="qwen3-8b-sft-full",
    ),
}


def _make_qwen3_euro_vl_provider(**arch_overrides) -> Qwen3EuroVLModelProvider:
    """Build Qwen3EuroVLModelProvider: Qwen3-1.7B backbone + MoonViT-SO-400M.

    The M-RoPE fields (``position_embedding_type="mrope"``, ``mrope_section=[24,20,20]``,
    ``apply_rope_fusion=False``) come from the :class:`Qwen3EuroVLModelProvider` defaults.

    ``arch_overrides`` replace the 1.7B decoder settings for another Qwen3 size (``_QWEN3_8B_ARCH``).
    """
    kwargs = dict(
        # Qwen3-1.7B architecture
        num_layers=28,
        hidden_size=2048,
        ffn_hidden_size=6144,
        num_attention_heads=16,
        num_query_groups=8,
        kv_channels=128,  # Qwen3 head_dim (explicit in its HF config)
        # Vision tokens are built into Qwen3's vocab (151652-151656) — no extension.
        # 151936 is already divisible by 128, so no padding is required either.
        vocab_size=151936,
        make_vocab_size_divisible_by=128,
        should_pad_vocab=False,
        seq_length=4096,
        # Qwen3 settings (Llama-style dense GQA + QK-norm)
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        qk_layernorm=True,  # Qwen3 q_norm/k_norm per attention
        rotary_base=1000000,
        rotary_percent=1.0,
        gated_linear_unit=True,
        # Qwen3 is SwiGLU (SiLU-gated MLP). The TransformerConfig default is GELU
        activation_func=torch.nn.functional.silu,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        add_bias_linear=False,
        add_qkv_bias=False,
        share_embeddings_and_output_weights=True,  # Qwen3-1.7B ties embeddings
        bias_activation_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        bias_dropout_fusion=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        # Vision — same vendored MoonViT-SO-400M as EuroVL.
        vision_config=MoonViTConfig(),
        projector_input_dim=4608,  # 4 * 1152 (MoonViT hidden * merge kernel area)
        projector_output_dim=2048,  # Qwen3-1.7B hidden size (same as EuroLLM's)
        use_bidirectional_image_attention=False,
        # Qwen3's built-in vision token ids (identical to Qwen3-VL's).
        image_token_id=151655,
        vision_start_token_id=151652,
        vision_end_token_id=151653,
        vision_pad_token_id=151654,
        video_token_id=151656,
    )
    kwargs.update(arch_overrides)
    return Qwen3EuroVLModelProvider(**kwargs)


def _build_qwen3_base_sft_config(size: str = "2b") -> ConfigContainer:
    """Shared Qwen3EuroVL scaffold — Qwen3-1.7B + MoonViT over the energon blend.

    Private, like :func:`_build_base_sft_config` on the EuroLLM side: the two public Qwen3
    recipes (:func:`qwen3_euro_vl_2b_sft_config`, :func:`qwen3_euro_vl_pa_sft_config`) add the
    stage-specific checkpoint, blend, freezing and schedule on top. Defaults here are the
    PA-shaped ones the oracle used (caption-only ``mixture_pa.yaml``, 500 iters); do not launch
    this directly.

    Validation scaffold (see ``current.md``): our vision path + recipe + data on Qwen3-VL's
    proven interleaved-M-RoPE stack, loading the assembled pretrained checkpoint
    (``qwen3_euro_vl_bridge.py`` -> Qwen3 LLM + MoonViT; projector random -> PA-trains).
    Mirrors :func:`euro_vl_2b_sft_config` (packing, sqrt loss, native CE); differences:
    Qwen3 backbone/tokenizer (``Qwen3EuroVLProcessor``), a caption-only PA blend
    (``mixture_pa.yaml`` — captioning across image/multiimage/video), and
    ``checkpoint.pretrained_checkpoint`` set to the assembled HF dir.

    Projector-alignment (PA) launch — freeze the pretrained parts, train the projector::

        train.micro_batch_size=1 train.global_batch_size=128 train.train_iters=2000 \\
        model.freeze_language_model=true model.freeze_vision_model=true
    """
    from megatron.bridge.data.energon.euro_vl_energon_provider import EuroVLEnergonProvider
    from megatron.bridge.data.energon.euro_vl_task_encoder import EuroVLTaskEncoder
    from megatron.bridge.models.euro_vl.euro_vl_processor import Qwen3EuroVLProcessor

    spec = _QWEN3_SIZES[size]
    cfg = _sft_common_vlm()

    # Model: Qwen3 backbone + MoonViT (mrope from provider defaults).
    cfg.model = _make_qwen3_euro_vl_provider(**spec["arch"])

    # Parallel settings (2B-scale: TP=1 is fastest; see throughput notes in current.md. 8B: TP=2).
    cfg.model.tensor_model_parallel_size = spec["tp"]
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.context_parallel_size = 1
    cfg.model.sequence_parallel = spec["tp"] > 1

    # All modules trainable by default; freeze via CLI for PA (docstring above).
    cfg.model.freeze_language_model = False
    cfg.model.freeze_vision_model = False
    cfg.model.freeze_vision_projection = False

    # TE / kernels (mirror euro_vl_2b_sft_config).
    cfg.model.transformer_impl = "transformer_engine"
    cfg.model.attention_backend = "auto"
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"  # see _build_base_sft_config for the benchmark

    # Training config.
    cfg.train.train_iters = 500
    cfg.train.global_batch_size = 128
    cfg.train.micro_batch_size = 1

    # Validation config.
    cfg.validation.eval_interval = 500
    cfg.validation.eval_iters = 32

    opt_cfg, scheduler_cfg = distributed_fused_adam_with_cosine_annealing(
        lr_warmup_iters=500,
        lr_decay_iters=50000,
        max_lr=5e-5,
        min_lr=5e-6,
    )
    cfg.optimizer = opt_cfg
    cfg.scheduler = scheduler_cfg
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32

    # DDP settings (mirror euro_vl_2b_sft_config).
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.overlap_param_gather = False
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"

    cfg.mixed_precision = "bf16_mixed"

    # Long-context energon stage; set before building the task encoder / provider.
    cfg.model.seq_length = 8192

    # Square-root per-token loss (Qwen3VL)
    cfg.model.calculate_per_token_loss = True
    # Per-token loss requires the DP grad collective to SUM, not average: MCore sets
    # gradient_scaling_factor=1.0 and the single global division by the total weight-sum
    # (Sum_i sqrt(T_i)) happens once in finalize_model_grads — the Σwℓ/Σw of the sqrt
    # loss. MCore hard-asserts on average_in_collective=True + per-token loss at DDP init.
    cfg.ddp.average_in_collective = False

    # seq_length sets the video token budget (fps + total_pixels smart-resize policy).
    processor = Qwen3EuroVLProcessor.from_pretrained(spec["hf"], seq_length=cfg.model.seq_length)
    task_encoder = EuroVLTaskEncoder(
        processor=processor,
        seq_length=cfg.model.seq_length,
        sqrt_loss_weighting=True,
    )
    cfg.dataset = EuroVLEnergonProvider(
        root=EUROVL_ENERGON_ROOT,
        mixture_file=os.path.join(EUROVL_ENERGON_ROOT, "mixture_pa.yaml"),
        seq_length=cfg.model.seq_length,
        micro_batch_size=cfg.train.micro_batch_size,
        global_batch_size=cfg.train.global_batch_size,
        num_workers=8,
        task_encoder=task_encoder,
        packing_buffer_size=256,
        pack_sequences_in_batch=False,
        # Do NOT let energon eagerly decode media: with auto_decode=False every sample reaches
        # the task encoder as raw bytes, so _cook does bounded, native-resolution, on-demand
        # decode (images via PIL; video via video_processor.decode_video_bytes -> only the
        # policy-planned frame count) instead of energon decoding whole clips into RAM
        # (~2.6 GB/clip -> OOM/slow buffer fill).
        energon_dataset_kwargs={"auto_decode": False},
    )

    # Load the pretrained weights (Qwen3 LLM + MoonViT; projector random) from the
    # Megatron-converted checkpoint at setup time. This is the whole point of the oracle —
    # training starts from real weights, not random init. MUST be the Megatron dir, NOT the
    # HF dir (the loader silently skips a raw HF checkpoint -> random init -> loss ~ln(vocab)).
    cfg.checkpoint.pretrained_checkpoint = spec["mcore"]

    # Self-contained checkpoints: train with the REAL assembled Qwen3EuroVL tokenizer (vision
    # special tokens + chat template) instead of the _sft_common_vlm NullTokenizer placeholder.
    # The energon task encoder still does the actual tokenization via its own processor; this
    # override only (a) sizes the vocab — harmless, since model.vocab_size=151936 is preset and
    # >= this tokenizer's vocab, so _validate_and_set_vocab_size keeps 151936 (resume-compatible)
    # — and (b) makes save_tokenizer_assets write real tokenizer files into every iter_*/tokenizer
    # (the NullTokenizer branch writes nothing, leaving an empty dir). Inference can then load the
    # tokenizer from the checkpoint itself instead of a separate hardcoded path.
    cfg.checkpoint.save_tokenizer_assets = True
    cfg.tokenizer.tokenizer_type = "HuggingFaceTokenizer"
    cfg.tokenizer.tokenizer_model = spec["hf"]

    # Write training checkpoints/logs to scratch (per-recipe subdir), NOT the $HOME-bound cwd.
    cfg.checkpoint.save = f"{EUROVL_RUNS}/qwen3_sft"
    cfg.checkpoint.load = cfg.checkpoint.save  # resume from same dir (empty 1st run -> uses pretrained)
    cfg.logger.tensorboard_dir = None  # W&B only (TB is enabled by a non-None dir; disable it)
    # W&B (project only — the API key comes from the WANDB_API_KEY env var, never committed).
    cfg.logger.wandb_project = "EuroVL"
    cfg.logger.wandb_exp_name = "qwen3-sft"
    cfg.logger.wandb_save_dir = f"{EUROVL_RUNS}/qwen3_sft/wandb"

    return cfg


def qwen3_euro_vl_2b_sft_config(seq_length: int = 8192) -> ConfigContainer:
    """Full-SFT config for Qwen3EuroVL-2B (Qwen3-1.7B); see :func:`_qwen3_euro_vl_sft_config`."""
    return _qwen3_euro_vl_sft_config(seq_length, size="2b")


def qwen3_euro_vl_8b_sft_config(seq_length: int = 8192) -> ConfigContainer:
    """Full-SFT config for Qwen3EuroVL-8B (Qwen3-8B, TP=2); see :func:`_qwen3_euro_vl_sft_config`.

    Requires the 8B PA run (:func:`qwen3_euro_vl_8b_pa_sft_config`) to have finished.
    """
    return _qwen3_euro_vl_sft_config(seq_length, size="8b")


def _qwen3_euro_vl_sft_config(seq_length: int, size: str) -> ConfigContainer:
    """Qwen3EuroVL **full SFT** over the complete mixture — the Qwen3 twin of
    :func:`euro_vl_2b_sft_config`.

    The shared Qwen3 scaffold is PA-shaped: caption-only
    ``mixture_pa.yaml``, 500 iters, a PA-shaped LR. This is the real stage-2 run instead —
    the same data and schedule as the EuroLLM full SFT, on the Qwen3 backbone:

      * full ``mixture.yaml`` (every prepared dataset, repeat-factor weighted) instead of the
        caption-only PA blend,
      * the EuroLLM full-SFT schedule (``max_lr=2e-5``, ``min_lr=2e-6``, ``weight_decay=0.05``,
        10% linear warmup, cosine decay over the run),
      * the answer-trim rule (``min_answer_tokens_after_trim=128``) the EuroLLM SFT uses, so an
        overflowing sample is trimmed rather than dropped,
      * train-only JPEG augmentation: half the images re-encoded at a random quality in 60-100
        (4:2:0); validation gets its own encoder without it,
      * continuation from the Qwen3 PA checkpoint, not the random-projector base.

    Everything else (packing, sqrt loss weighting, TE cross-entropy, DDP/precision, parallelism)
    is inherited unchanged from the Qwen3 energon config, so the only deliberate differences
    from the EuroLLM run are the backbone, tokenizer and processor.

    ``train_iters`` is NOT auto-derived under packing — set it explicitly at launch, along with a
    ``global_batch_size`` that the data-parallel size divides::

        train.micro_batch_size=1 train.global_batch_size=512 train.train_iters=10000

    Args:
        seq_length: Sequence length for the model, packing and the video token budget.

    Returns:
        A :class:`ConfigContainer` for Qwen3EuroVL full SFT.

    Raises:
        FileNotFoundError: If the Qwen3 PA checkpoint is missing.
    """
    from megatron.bridge.models.euro_vl.euro_vl_processor import Qwen3EuroVLProcessor

    spec = _QWEN3_SIZES[size]
    cfg = _build_qwen3_base_sft_config(size)

    # Stage 2 must continue from projector alignment, never from the random-init projector --
    # same rule (and same failure mode if ignored) as the EuroLLM SFT config.
    pa_checkpoint = spec["pa_checkpoint"]
    if not os.path.exists(pa_checkpoint):
        pa_recipe = "qwen3_euro_vl_pa_sft_config" if size == "2b" else f"qwen3_euro_vl_{size}_pa_sft_config"
        raise FileNotFoundError(
            f"No Qwen3 PA checkpoint found at {pa_checkpoint!r}. Run {pa_recipe} "
            "first, or point this at the PA run you want to continue from."
        )
    cfg.checkpoint.pretrained_checkpoint = pa_checkpoint
    logger.info("Continuing from Qwen3 PA checkpoint: %s", cfg.checkpoint.pretrained_checkpoint)

    cfg.model.seq_length = seq_length

    # Full-SFT schedule, identical to euro_vl_2b_sft_config: lower peak LR than PA because this
    # stage updates the whole model rather than aligning a projector, and stronger weight decay
    # for the larger trainable surface.
    opt_cfg, scheduler_cfg = distributed_fused_adam_with_cosine_annealing(
        lr_decay_iters=None,  # -> train.train_iters after CLI overrides; see euro_vl_2b_sft_config
        max_lr=2e-5,
        min_lr=2e-6,
        weight_decay=0.05,
    )
    scheduler_cfg.lr_warmup_iters = 0
    scheduler_cfg.lr_warmup_fraction = 0.1
    opt_cfg.use_precision_aware_optimizer = False
    opt_cfg.main_grads_dtype = torch.float32
    opt_cfg.main_params_dtype = torch.float32
    opt_cfg.exp_avg_dtype = torch.float32
    opt_cfg.exp_avg_sq_dtype = torch.float32
    cfg.optimizer = opt_cfg
    cfg.scheduler = scheduler_cfg

    # Full blend + the shared SFT encoders (_sft_task_encoders: answer trim, bf16 pixels, train-only
    # JPEG augmentation, clean validation encoder). The encoders are rebuilt (rather than mutated)
    # so their settings go through constructor validation; the processor is reused, since it
    # already carries the seq_length-derived video token budget.
    processor = cfg.dataset.task_encoder.processor
    # Opt-in video pooling (CornerAttentionPool, docs/models/euro_vl/architecture-trace.md). Off by
    # default: EUROVL_VIDEO_POOL unset keeps the model and processor exactly as they are. Set to
    # "corner_attention" to pool video frames 3x3 over raw patches; the model field and the
    # processor's video merge must change together (placeholder count == pooled token count), so
    # both are set here rather than through separate CLI overrides. Frame policy: a 378x378 minimum
    # per frame (142,884 px = 81 tokens, Molmo2's frame size) and the control's 64-frame cap, so
    # the pooled arm samples the same frames and spends the saved tokens on per-frame resolution.
    # Letting it reach the ~85 frames the 8K budget allows crowded out the text: in the 1-node
    # smoke's loader dry run it trimmed 3x the message-tree QA branches and lost 42% of the
    # supervised video tokens. Images keep their 2x2 path untouched.
    video_pool = os.environ.get("EUROVL_VIDEO_POOL") or None
    # EUROVL_VIDEO_POOL_PIXELS picks how a pooled run spends its video budget:
    #   "tokens" (default): the control's video TOKEN count, i.e. ~2.25x its pixels per clip, with a
    #       378x378 frame floor -- the first CornerAttentionPool arm.
    #   "control": the control's exact frames and pixels (budget computed with the 2x2 window, 200x200
    #       floor, 64 frames), so each clip costs ~2.25x fewer tokens -- the equal-pixel arm (CAP-eq).
    video_pool_pixels = os.environ.get("EUROVL_VIDEO_POOL_PIXELS") or None
    if video_pool_pixels is not None and video_pool is None:
        raise ValueError("EUROVL_VIDEO_POOL_PIXELS is only valid with EUROVL_VIDEO_POOL set")
    # EUROVL_VIDEO_POOL_TEMPORAL=1 adds the frame-to-frame input to the pool (CAP-T); 0/unset = off.
    video_pool_temporal = os.environ.get("EUROVL_VIDEO_POOL_TEMPORAL") or "0"
    if video_pool_temporal not in ("0", "1"):
        raise ValueError(f"EUROVL_VIDEO_POOL_TEMPORAL={video_pool_temporal!r}; expected 0 or 1")
    if video_pool_temporal == "1" and video_pool is None:
        raise ValueError("EUROVL_VIDEO_POOL_TEMPORAL is only valid with EUROVL_VIDEO_POOL set")
    # EUROVL_VIDEO_POOL_LR_MULT scales the pool's learning rate alone (VideoPoolLROverrideProvider);
    # unset = the run's rate for every parameter.
    video_pool_lr_mult = os.environ.get("EUROVL_VIDEO_POOL_LR_MULT") or None
    if video_pool_lr_mult is not None:
        if video_pool is None:
            raise ValueError("EUROVL_VIDEO_POOL_LR_MULT is only valid with EUROVL_VIDEO_POOL set")
        try:
            video_pool_lr_mult = float(video_pool_lr_mult)
        except ValueError:
            video_pool_lr_mult = math.nan
        if not (math.isfinite(video_pool_lr_mult) and video_pool_lr_mult > 0):
            raise ValueError(
                f"EUROVL_VIDEO_POOL_LR_MULT={os.environ['EUROVL_VIDEO_POOL_LR_MULT']!r}; expected a positive number"
            )
        cfg.optimizer_config_override_provider = VideoPoolLROverrideProvider(video_pool_lr_mult=video_pool_lr_mult)
    if video_pool is not None:
        from megatron.bridge.models.euro_vl.video_pool import VIDEO_POOLS

        # Fail at config time, not after the Slurm allocation when the model is built.
        if video_pool not in VIDEO_POOLS:
            raise ValueError(f"EUROVL_VIDEO_POOL={video_pool!r}; expected one of {VIDEO_POOLS} or unset")
        video_pool_pixels = video_pool_pixels or "tokens"
        video_policies = {
            "tokens": {"video_budget_merge_kernel_size": cfg.model.video_merge_kernel_size, "min_pixels": 142_884},
            "control": {"video_budget_merge_kernel_size": 2, "min_pixels": 40_000},
        }
        if video_pool_pixels not in video_policies:
            raise ValueError(
                f"EUROVL_VIDEO_POOL_PIXELS={video_pool_pixels!r}; expected one of {sorted(video_policies)} or unset"
            )
        policy = video_policies[video_pool_pixels]
        cfg.model.video_pool = video_pool
        cfg.model.video_pool_temporal = video_pool_temporal == "1"
        # Recorded on the model so the exported config.json reproduces the frame policy at eval time.
        cfg.model.video_budget_merge_kernel_size = policy["video_budget_merge_kernel_size"]
        cfg.model.video_min_pixels = policy["min_pixels"]
        # The pool's tensors exist in no earlier checkpoint. MCore's default strictness
        # (assume_ok_unexpected) raises on a tensor the model requests that the checkpoint lacks;
        # log_unexpected logs it and leaves the pool at its designed init instead.
        cfg.checkpoint.dist_ckpt_strictness = "log_unexpected"
        processor = Qwen3EuroVLProcessor.from_pretrained(
            spec["hf"],
            seq_length=seq_length,
            video_merge_kernel_size=cfg.model.video_merge_kernel_size,
            video_budget_merge_kernel_size=policy["video_budget_merge_kernel_size"],
            min_pixels=policy["min_pixels"],
            max_frames=64,
        )
    cfg.dataset.task_encoder, cfg.dataset.validation_task_encoder = _sft_task_encoders(
        processor, seq_length, cfg.model.params_dtype
    )
    cfg.dataset.mixture_file = os.path.join(EUROVL_ENERGON_ROOT, "mixture.yaml")
    cfg.dataset.seq_length = seq_length

    # Match the EuroLLM SFT's batch (the Qwen3 PA/oracle config uses 128). It must also be
    # divisible by the data-parallel size: 1024 works up to 256 ranks (64 nodes x 4 GPUs).
    cfg.train.global_batch_size = 1024

    cfg.checkpoint.save = f"{EUROVL_RUNS}/{spec['sft_save']}"
    cfg.checkpoint.load = cfg.checkpoint.save  # resume from same dir (empty 1st run -> uses PA)
    cfg.logger.wandb_exp_name = spec["sft_wandb"]
    cfg.logger.wandb_save_dir = f"{EUROVL_RUNS}/{spec['sft_save']}/wandb"

    # Overlap for the 8B only (spec["dp_overlap"]). A micro-batch without video skips the video pool,
    # so ranks would run different modules and the overlapped syncs deadlock: runs with a pool keep the
    # syncs unoverlapped.
    if spec["dp_overlap"] and video_pool is None:
        _enable_sft_dp_overlap(cfg)

    return cfg


def qwen3_euro_vl_pa_sft_config() -> ConfigContainer:
    """PA config for Qwen3EuroVL-2B (Qwen3-1.7B); see :func:`_qwen3_euro_vl_pa_config`."""
    return _qwen3_euro_vl_pa_config(size="2b")


def qwen3_euro_vl_8b_pa_sft_config() -> ConfigContainer:
    """PA config for Qwen3EuroVL-8B (Qwen3-8B, TP=2); see :func:`_qwen3_euro_vl_pa_config`."""
    return _qwen3_euro_vl_pa_config(size="8b")


def _qwen3_euro_vl_pa_config(size: str) -> ConfigContainer:
    """Qwen3EuroVL **projector-alignment (PA / stage-1)** config.

    Freezes the pretrained LLM + vision tower and trains ONLY the (random-init) multimodal
    projector so it learns to map MoonViT features into the Qwen3 embedding space — the standard
    VLM stage-1 alignment. This mirrors Qwen3-VL's own Stage 0 (train only the MLP merger, vision
    encoder + LLM frozen; arxiv 2511.21631) and the in-repo ``qwen_vl/qwen3_vl.py`` default
    (freeze LM+vision, train projection). Built on the shared Qwen3 scaffold (same
    model, energon ``mixture_pa.yaml`` blend, packing, sqrt loss, bounded video decode); the only
    differences are the freezing and the projector-appropriate LR/batch.

    Hyperparameters match **Nemotron**'s published Stage 0 (projector-alignment) config:
    ``max_lr=2e-4``, ``global_batch_size=1024``, 10% linear warmup, ``weight_decay=0.01``,
    cosine decay over the run. ``max_lr`` sits in the validated band (Nemotron 2e-4 → in-repo
    Qwen3-VL 3e-4 → LLaVA 1e-3). ``train_iters=3720`` is the step count of the 2B PA run
    (``qwen3_pa_pyav_vect``), kept for every size. The warmup and decay are computed from it here,
    so a CLI ``train.train_iters`` override does NOT rescale them.
    seq_length stays at 8192 (not matched to Nemotron's 16384) -- that's a real compute/memory
    change, deliberately deferred.

    Launch (freezing + LR/batch baked in)::

        uv run --no-sync python -m torch.distributed.run --nproc_per_node=4 \\
            scripts/training/run_recipe.py --recipe qwen3_euro_vl_pa_sft_config --step_func vlm_step \\
            dataset.num_workers=8
    """
    spec = _QWEN3_SIZES[size]
    cfg = _build_qwen3_base_sft_config(size)

    # PA: freeze the pretrained LLM + vision tower; train only the projector.
    cfg.model.freeze_language_model = True
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_vision_projection = False

    # PA does NOT use the sqrt-weighted per-token loss: it needs calculate_per_token_loss=False
    # (local per-microbatch mean loss + averaged DP collective) for the freeze/small-LR projector
    # regime below, which is the OPPOSITE pairing from the sqrt scheme (that requires
    # calculate_per_token_loss=True + average_in_collective=False, see the base SFT config
    # above). The base config's task_encoder was already constructed with
    # sqrt_loss_weighting=True; left unchanged here, the loss_mask would still carry per-sample
    # 1/sqrt(N) weights into a mean-loss computation that expects uniform weights, making the
    # per-microbatch normalization pack-composition-dependent instead of the intended global
    # Σwℓ/Σw. Turn sqrt weighting off for PA so the loss_mask matches the loss path actually used.
    cfg.dataset.task_encoder.sqrt_loss_weighting = False
    cfg.model.calculate_per_token_loss = False
    cfg.ddp.average_in_collective = True
    _match_2b_pa_data_settings(cfg)

    cfg.train.global_batch_size = 1024
    cfg.dataset.global_batch_size = 1024

    # Projector-only schedule: Nemotron-matched LR/warmup/weight_decay + cosine decay over the run.
    cfg.train.train_iters = 3720  # the 2B PA run's step count; shared by every size
    opt_cfg, scheduler_cfg = distributed_fused_adam_with_cosine_annealing(
        lr_warmup_iters=round(0.1 * cfg.train.train_iters),  # Nemotron: 10% linear warmup
        lr_decay_iters=cfg.train.train_iters,  # cosine completes over the actual run
        max_lr=2e-4,
        min_lr=2e-5,
        weight_decay=0.01,  # Nemotron Stage 0
    )
    # Preserve the fp32 optimizer-state settings the sqrt per-token loss path relies on.
    opt_cfg.use_precision_aware_optimizer = False
    opt_cfg.main_grads_dtype = torch.float32
    opt_cfg.main_params_dtype = torch.float32
    opt_cfg.exp_avg_dtype = torch.float32
    opt_cfg.exp_avg_sq_dtype = torch.float32
    cfg.optimizer = opt_cfg
    cfg.scheduler = scheduler_cfg

    # Write checkpoints/logs to scratch (PA subdir), NOT the $HOME-bound cwd. PA converges fast,
    # so save more often than the SFT default (every 100 iters).
    cfg.checkpoint.save = f"{EUROVL_RUNS}/{spec['pa_save']}"
    cfg.checkpoint.load = cfg.checkpoint.save  # resume from same dir (empty 1st run -> uses pretrained)
    cfg.logger.tensorboard_dir = None  # W&B only (TB is enabled by a non-None dir; disable it)
    # W&B (project only — the API key comes from the WANDB_API_KEY env var, never committed).
    cfg.logger.wandb_project = "EuroVL"
    cfg.logger.wandb_exp_name, wandb_dir = spec["pa_wandb"]
    cfg.logger.wandb_save_dir = f"{EUROVL_RUNS}/{wandb_dir}/wandb"

    return cfg


# ---------------------------------------------------------------------------
# Gemma2 (Tower-Plus-2B) backbone experiment — standalone, additive.
# Everything below is self-contained: no function above references it.
# ---------------------------------------------------------------------------

# Assembled by sanity_check/gemma_euro_vl_assembly.py, then imported to Megatron.
GEMMA_EUROVL_HF = f"{_SCRATCH}/hf_models/gemma_euro_vl_hf"
GEMMA_EUROVL_MCORE = f"{_SCRATCH}/megatron_models/gemma_euro_vl"


def _make_gemma_euro_vl_provider():
    """Build GemmaEuroVLModelProvider: Tower-Plus-2B (Gemma2-2B) backbone + MoonViT-SO-400M.

    Gemma2's distinctive settings (zero-centered RMSNorm, fast_gelu, the four-norm layer
    spec, sliding-window pattern, ``query_pre_attn_scalar`` -> ``softmax_scale``, final
    logit softcapping) come from the :class:`GemmaEuroVLModelProvider` defaults.
    """
    from megatron.bridge.models.euro_vl.gemma_euro_vl_provider import GemmaEuroVLModelProvider

    return GemmaEuroVLModelProvider(
        # Tower-Plus-2B architecture (Gemma2-2B).
        num_layers=26,
        hidden_size=2304,
        ffn_hidden_size=9216,
        num_attention_heads=8,
        num_query_groups=4,
        kv_channels=256,  # Gemma2 head_dim (256, wider than hidden/heads)
        # Vision tokens reuse Gemma2's <unused0..4> slots (ids 7-11) — no vocab extension.
        # 256000 is already divisible by 128, so no padding is required either.
        vocab_size=256000,
        make_vocab_size_divisible_by=128,
        should_pad_vocab=False,
        seq_length=8192,  # Gemma2's full max_position_embeddings
        bf16=True,
        params_dtype=torch.bfloat16,
        # Vision — same vendored MoonViT-SO-400M as every other EuroVL variant.
        vision_config=MoonViTConfig(),
        projector_input_dim=4608,  # 4 * 1152 (MoonViT hidden * merge kernel area)
        projector_output_dim=2304,  # Tower-Plus-2B hidden size
        use_bidirectional_image_attention=False,
        # Repurposed <unused*> ids; must match GemmaEuroVLConfig / GemmaEuroVLProcessor.
        image_token_id=7,
        vision_start_token_id=8,
        vision_end_token_id=9,
        vision_pad_token_id=10,
        video_token_id=11,
    )


def gemma_euro_vl_pa_sft_config() -> ConfigContainer:
    """GemmaEuroVL **projector-alignment (PA / stage-1)** config — Tower-Plus-2B + MoonViT.

    The LLM-backbone arm of the EuroVL-vs-TowerVision investigation. TowerVision's PA stage
    beats our Qwen3 PA (and even our full SFT) on matched pixmo-cap-only data, and its
    backbone is Tower-Plus-2B. This recipe puts *that* backbone in *our* framework so the
    remaining gap can be attributed to the backbone or to the pipeline, but not both.

    Deliberately matched to the ``qwen3_pa_pixmo_only`` baseline so the only intended
    difference is the LLM: same MoonViT tower, same pixmo-cap-only blend, same
    projector-only freezing, same GBS/iters/LR (TowerVision-stage1-matching: lr=1e-3,
    ~1 epoch = ceil(690000/384) = 1797 iters).

    Two unavoidable secondary differences from the Qwen3 arm, both inherent to Gemma2:
    it uses 1D RoPE rather than M-RoPE, and attention-logit softcapping is dropped (see
    ``gemma_euro_vl_provider``). The former actually brings this arm *closer* to
    TowerVision, which is also 1D.

    Launch::

        sbatch scripts/slurm_pa_pixmo_only_gemma.sh
    """
    from megatron.bridge.data.energon.euro_vl_energon_provider import EuroVLEnergonProvider
    from megatron.bridge.data.energon.euro_vl_task_encoder import EuroVLTaskEncoder
    from megatron.bridge.models.euro_vl.gemma_euro_vl_hf import GemmaEuroVLProcessor

    cfg = _sft_common_vlm()

    cfg.model = _make_gemma_euro_vl_provider()

    # 2B-scale: TP=1 is fastest (see throughput notes for the Qwen3 arm).
    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.context_parallel_size = 1
    cfg.model.sequence_parallel = False

    # PA: freeze the pretrained LLM + vision tower; train only the random-init projector.
    cfg.model.freeze_language_model = True
    cfg.model.freeze_vision_model = True
    cfg.model.freeze_vision_projection = False

    cfg.model.transformer_impl = "transformer_engine"
    cfg.model.attention_backend = "auto"
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"  # see _build_base_sft_config for the benchmark

    cfg.model.seq_length = 8192

    # PA uses the plain mean loss, NOT the sqrt-weighted per-token scheme: per-token loss
    # pairs with average_in_collective=False, which is the opposite pairing from this
    # freeze/projector regime. Keep loss_mask uniform to match the loss path actually used.
    cfg.model.calculate_per_token_loss = False
    cfg.ddp.average_in_collective = True

    # Matched to qwen3_pa_pixmo_only.
    cfg.train.train_iters = 1797  # ~1 epoch of pixmo-cap at GBS=384
    cfg.train.global_batch_size = 384
    cfg.train.micro_batch_size = 1

    cfg.validation.eval_interval = 500
    cfg.validation.eval_iters = 32

    opt_cfg, scheduler_cfg = distributed_fused_adam_with_cosine_annealing(
        lr_warmup_iters=90,
        lr_decay_iters=cfg.train.train_iters,
        max_lr=1e-3,  # TowerVision-2B stage-1 projector LR
        min_lr=1e-4,
    )
    opt_cfg.use_precision_aware_optimizer = False
    opt_cfg.main_grads_dtype = torch.float32
    opt_cfg.main_params_dtype = torch.float32
    opt_cfg.exp_avg_dtype = torch.float32
    opt_cfg.exp_avg_sq_dtype = torch.float32
    cfg.optimizer = opt_cfg
    cfg.scheduler = scheduler_cfg

    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.overlap_param_gather = False
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"

    cfg.mixed_precision = "bf16_mixed"

    processor = GemmaEuroVLProcessor.from_pretrained(GEMMA_EUROVL_HF, seq_length=cfg.model.seq_length)
    task_encoder = EuroVLTaskEncoder(
        processor=processor,
        seq_length=cfg.model.seq_length,
        sqrt_loss_weighting=False,  # see calculate_per_token_loss note above
    )
    cfg.dataset = EuroVLEnergonProvider(
        root=EUROVL_ENERGON_ROOT,
        mixture_file=os.path.join(EUROVL_ENERGON_ROOT, "mixture_pa_pixmo_only.yaml"),
        seq_length=cfg.model.seq_length,
        micro_batch_size=cfg.train.micro_batch_size,
        global_batch_size=cfg.train.global_batch_size,
        num_workers=8,
        task_encoder=task_encoder,
        packing_buffer_size=60,
        pack_sequences_in_batch=False,
        energon_dataset_kwargs={"auto_decode": False},
    )

    # MUST be the Megatron-converted dir, NOT the HF dir (the loader silently skips a raw
    # HF checkpoint -> random init -> loss ~ ln(vocab)).
    cfg.checkpoint.pretrained_checkpoint = GEMMA_EUROVL_MCORE

    cfg.checkpoint.save_tokenizer_assets = True
    cfg.tokenizer.tokenizer_type = "HuggingFaceTokenizer"
    cfg.tokenizer.tokenizer_model = GEMMA_EUROVL_HF

    cfg.checkpoint.save = f"{EUROVL_RUNS}/gemma_pa_pixmo_only"
    cfg.checkpoint.load = cfg.checkpoint.save  # resume from same dir (empty 1st run -> pretrained)
    cfg.logger.tensorboard_dir = None  # W&B only
    cfg.logger.wandb_project = "EuroVL"
    cfg.logger.wandb_exp_name = "gemma-pa-pixmo-only"
    cfg.logger.wandb_save_dir = f"{EUROVL_RUNS}/gemma_pa_pixmo_only/wandb"

    return cfg
