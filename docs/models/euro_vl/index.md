# EuroVL

EuroVL is a European vision-language model built in this repository: a **MoonViT-SO-400M**
vision encoder joined to a decoder-only language backbone through a patch-merging MLP
connector, trained with interleaved multimodal RoPE over images, multi-image documents and
video.

Unlike most families documented here, EuroVL is not an upstream Hugging Face release that the
Bridge imports — it is assembled here from a vision tower and a text backbone, so this page
describes both the architecture and the training pipeline that produces it.

**What EuroVL adds to the codebase** (details in the sections below):

* **Message-tree packing**: a clip with several independent annotations (QA pairs, captions per
  language) is encoded once and each annotation attends only to the clip and itself; attention is
  opt-in via `model.message_tree_attention` ([message-tree-packing.md](message-tree-packing.md)).
* **CornerAttentionPool (CAP)**: opt-in video token pooling, with equal-pixel (CAP-eq) and
  frame-difference (CAP-T) variants ([Vision encoder](#vision-encoder--moonvit-so-400m)).
* **Interleaved M-RoPE** for both EuroLLM and Qwen3 backbones ([Multimodal RoPE](#multimodal-rope)).
* **9B and 8B at TP=2** with sequence parallelism, and data-parallel overlap for them
  ([Recipes](#recipes)).
* **Training-data handling**: 1/sqrt(N) loss weighting, train-only JPEG augmentation, a 336-patch
  image minimum, and energon resume without replay ([Data pipeline](#data-pipeline)).

## Backbone variants

The vision tower and connector are identical across variants; only the language model changes.

| Variant | Language backbone | Recipe prefix | Notes |
|---|---|---|---|
| **EuroVL-2B** (primary) | EuroLLM-1.7B-Instruct-2512 | `euro_vl_2b_*` | Multilingual European backbone; untied embeddings |
| **EuroVL-9B** | EuroLLM-9B-Instruct-2512v2 | `euro_vl_9b_*` | Same tokenizer and vocab as the 2B; trains at TP=2. Full SFT in WOMBAT (28,546 steps) |
| **Qwen3EuroVL-2B** | Qwen3-1.7B | `qwen3_euro_vl_*` | Oracle arm — validates the stack against a proven M-RoPE implementation |
| **Qwen3EuroVL-8B** | Qwen3-8B | `qwen3_euro_vl_8b_*` | 8B twin of the EuroVL-9B; untied embeddings, trains at TP=2. Full SFT in WOMBAT (28,546 steps) |
| **GemmaEuroVL** | Tower-Plus-2B (Gemma2-2B) | `gemma_euro_vl_*` | Backbone-comparison arm |

## Architecture

### Vision encoder — MoonViT-SO-400M

| | |
|---|---|
| patch size | 14 |
| layers | 27 |
| hidden size | 1152 |
| intermediate size | 4304 |
| attention heads | 16 |
| patch merge kernel | 2 x 2 |

Images are encoded at native aspect ratio. **Video is 2D-only**: every frame is encoded
independently by the same 2D vision tower, matching how Kimi-VL works — there is no temporal
grouping in the encoder.

**Optional video pooling (`video_pool="corner_attention"`, off by default).** With it on, video
frames skip the 2x2 merge: each 3x3 window of raw patches is pooled by Molmo2-style attention
into four corner vectors glued to the same 4608 width, so the trained projector is reused and a
frame costs 9 patches per token instead of 4. Images are unaffected. The processor must be built
with `video_merge_kernel_size=3` to match (the recipe switch `EUROVL_VIDEO_POOL` sets both).
`EUROVL_VIDEO_POOL_PIXELS` picks how the pool spends the clip:
- `tokens` (default): the control's token count, ~2.25x its pixels.
- `control`: the control's exact frames and pixels in ~2.25x fewer tokens (the equal-pixel arm).

The chosen policy is written to the exported config.json so evaluation rebuilds it.
`EUROVL_VIDEO_POOL_TEMPORAL=1` (CAP-T) also feeds the pool each patch's change since the previous
frame, through zero-initialised weights, so it starts as the plain pool.
`EUROVL_VIDEO_POOL_LR_MULT` multiplies the pool's learning rate alone (at the anneal rate the pool
barely trains). See
[architecture-trace.md](architecture-trace.md#video-tokens-cornerattentionpool-added-2026-10-21-opt-in-untested-in-training).

### Language backbones

| | EuroLLM-1.7B | EuroLLM-9B | Qwen3-1.7B | Qwen3-8B | Tower-Plus-2B |
|---|---|---|---|---|---|
| layers | 24 | 42 | 28 | 36 | 26 |
| hidden size | 2048 | 4096 | 2048 | 4096 | 2304 |
| FFN hidden | 5632 | 12288 | 6144 | 12288 | 9216 |
| attention heads | 16 | 32 | 16 | 32 | 8 |
| query groups (GQA) | 8 | 8 | 8 | 8 | — |
| head dim (`kv_channels`) | 128 | 128 | 128 | 128 | — |
| normalization | RMSNorm | RMSNorm | RMSNorm + QK-LayerNorm | RMSNorm + QK-LayerNorm | zero-centered RMSNorm |
| activation | SwiGLU (SiLU) | SwiGLU (SiLU) | SwiGLU | SwiGLU | fast GELU |
| `rope_theta` | 1,000,000 | 1,000,000 | 1,000,000 | 1,000,000 | — |
| embeddings | **untied** | **untied** | tied | **untied** | tied |

The 9B and 8B projectors map 4608 → 4096 (the LLM hidden size); `eurollm_bridge.py` now sizes it from
the backbone instead of `EuroVLConfig`'s 2048 default (`qwen3_euro_vl_bridge.py` already did).
Qwen3-8B, unlike Qwen3-1.7B, does not tie its embeddings.

Two settings are load-bearing and easy to get wrong: EuroLLM's embeddings are **untied**
(`share_embeddings_and_output_weights=False`), and the activation is **SwiGLU/SiLU** — a
provider defaulting to GELU silently corrupts a frozen LLM without any error.

### Multimodal RoPE

Position encoding is **interleaved M-RoPE** with `mrope_section=[24, 20, 20]` (temporal,
height, width), which must sum to `head_dim // 2 = 64`. `position_embedding_type="mrope"` and
`apply_rope_fusion=False` are provider defaults and must survive checkpoint import — a
checkpoint whose `run_config.yaml` records plain `rope` cannot be exported.

Context parallelism (`context_parallel_size > 1`) is **not supported** with M-RoPE; use
activation recomputation for longer sequences instead.

## Vocabulary

The most error-prone part of the model. Three numbers are in play for the EuroLLM variant:

| Number | Value | Meaning |
|---|---|---|
| base vocab | 128,000 | EuroLLM text tokens |
| + vision specials | 128,005 | `<image>`, `<\|vision_start\|>`, `<\|vision_end\|>`, `<\|vision_pad\|>`, `<video>` |
| + grounding markers | **128,015** | 10 markers for boxes, points, quads and temporal spans |
| Megatron padded vocab | **128,512** | `EUROLLM_PADDED_VOCAB_SIZE` — pinned, not derived |

The padded size is **pinned** because Megatron's usual rule
(`make_vocab_size_divisible_by * TP`) produces a different size per tensor-parallel degree,
which makes a checkpoint saved at one TP unloadable at another. Rows above the real vocab are
zero-padded on import and trimmed on export, so the Hugging Face side always shows the true
vocab size.

Qwen3 needs no resize: it already carries object-ref/box/quad markers natively and has spare
rows inside its declared 151,936.

## Training stages

1. **PA (projector alignment)** — vision encoder and language model frozen, only the connector
   trains. Recipes: `*_pa_sft_config`. Every size runs 3720 steps at global batch 1024 (10% warmup,
   cosine over the run), the schedule both 2B PA checkpoints were trained with.
2. **Full SFT** — all parameters train over the full instruction mixture. Recipes:
   `euro_vl_{2b,9b}_sft_config`, `qwen3_euro_vl_{2b,8b}_sft_config`.

The LR schedule is expressed **relatively** (`lr_decay_iters=None`, `lr_warmup_fraction=0.1`)
so it follows whatever `train_iters` a launch sets. Baking absolute counts from a recipe
default silently ruins long runs — the cosine completes early and the rest of training sits
pinned at `min_lr`.

## Recipes

All exported from [`src/megatron/bridge/recipes/euro_vl/euro_vl.py`](../../../src/megatron/bridge/recipes/euro_vl/euro_vl.py):

| Recipe | Stage | Backbone |
|---|---|---|
| `euro_vl_2b_pa_sft_config` | projector alignment | EuroLLM-1.7B |
| `euro_vl_2b_sft_config` | full SFT | EuroLLM-1.7B |
| `euro_vl_9b_pa_sft_config` | projector alignment | EuroLLM-9B (TP=2) |
| `euro_vl_9b_sft_config` | full SFT | EuroLLM-9B (TP=2) |
| `qwen3_euro_vl_pa_sft_config` | projector alignment | Qwen3-1.7B |
| `qwen3_euro_vl_2b_sft_config` | full SFT | Qwen3-1.7B |
| `qwen3_euro_vl_8b_pa_sft_config` | projector alignment | Qwen3-8B (TP=2) |
| `qwen3_euro_vl_8b_sft_config` | full SFT | Qwen3-8B (TP=2) |
| `gemma_euro_vl_pa_sft_config` | projector alignment | Tower-Plus-2B |

Both full-SFT recipes build their task encoders with one shared helper (`_sft_task_encoders`):
sqrt loss weighting, the 128-token answer-trim rule, loader pixels in the model dtype (bf16),
train-only JPEG augmentation, a clean validation encoder, and a 336-patch minimum per image
(smaller images are upscaled; `SFT_IMAGE_MIN_TOKEN_LIMIT`). The minimum is set in the recipe, not
read from the assembled HF dir, because the Qwen3 dir carried it in `preprocessor_config.json` and
the EuroLLM dir did not. Only the backbone and tokenizer differ.

The EuroLLM 2B and 9B recipes share one implementation, and so do the Qwen3 2B and 8B ones;
`_EUROLLM_SIZES` and `_QWEN3_SIZES` hold what differs per size (decoder dims, assembled HF and Megatron dirs, tensor parallelism, run-directory prefix, and the
PA checkpoint full SFT starts from; the 2B entries keep their existing run names). The 9B and 8B run at TP=2 with sequence parallelism: a ~9B EuroVL at
8K does not fit at TP=1 on any node count (bf16 params + fp32 grads alone are ~58 GB per GPU).
They also need **at least 4 nodes**: the Adam state is split across model copies, so 1 node (2 copies at
TP=2) runs out of memory while 4 nodes peak at ~88-93 GB of 95. Through WOMBAT EuroVL-9B recomputed
attention + MLP (-12 GB, ~10% slower); since 2026-11-19 no size recomputes, which leaves the 9B
about 6 GiB of headroom. Results of the 2026-10-28 TP stress test are in
[architecture-trace.md](architecture-trace.md#tensor-parallelism-for-the-9b--8b-stress-tested-2026-10-28).

The 9B and 8B full-SFT recipes also overlap the data-parallel gradient and weight syncs with
compute, in 256M-parameter buckets (per-size `dp_overlap`): 3.30 to 2.88 s/step for the 9B on 16
nodes. The 2B recipes keep it off (no gain at TP=1). Overlap needs every rank to run the vision
modules in the same order, so text-only micro-batches pass a blank patch through the vision tower
(`vision_participation_term`); with the optional video pool overlap stays off. A checkpoint saved
without overlap resumes with `ddp.overlap_grad_reduce=false ddp.overlap_param_gather=false
ddp.bucket_size=null`. See
[architecture-trace.md](architecture-trace.md#where-the-9bs-step-time-goes-profiled-2026-11-19).

64-node launchers, one per backbone: `scripts/slurm_qwen3_sft_full_64n.sh` and
`scripts/slurm_eurollm_sft_full_64n.sh`. Each chains 11-hour links under the 12-hour QoS, binds
host memory to the Grace NUMA nodes, and defaults to one epoch of the Quokka mixture:
`TRAIN_ITERS=24546` (197.5B weighted train tokens in the 2026-10-26 token census = 23,546
iterations at 1024 x 8192 and full packing; FFD fills ~98.7% at buffer 256, so an epoch is ~23,900,
plus ~3% for skipped overflow) with a checkpoint every 1,000 iterations. `SAVE_DIR` is stamped with its recipe, and a launch refuses a directory from another
recipe or an unstamped older run.

## Data pipeline

Training data is served by **Megatron-Energon**. A repeat-factor blend is generated at runtime
from a `mixture.yaml` of per-dataset weights, discovered under a configurable data root
(`EuroVLEnergonProvider`). Each sample is a media file plus a `{key}.json` holding a ChatML
conversation. Repeat factors are capped at 4 (InternVL's range) to catch typos; a run that must give a
partial dataset its original's full weight raises the cap explicitly with `dataset.max_repeat_factor`.

Five behaviours worth knowing:

* **Fill-to-`seq_length` packing** — several samples are packed into one sequence with
  `cu_seqlens`, so `train_iters` is not auto-derived and must be set explicitly at launch.
* **Marker-derived loss mask** — assistant answers are located structurally, between
  `<\|im_start\|>assistant\n` and the next `<\|im_end\|>`, never by searching for the answer
  text. The closing `<\|im_end\|>` **is** supervised: it is the EOS the model must learn to
  emit.
* **Message trees** — branching conversations are packed once with per-token subsegment ids
  and branch-isolated attention. See [message-tree-packing.md](message-tree-packing.md).
* **Train-only JPEG augmentation** (both full-SFT recipes) — nearly every stored
  training image is JPEG q92, and the model trained on that one compression level lost
  grounding on re-compressed images, worst around q75 (RefCOCO testA 89.4 clean, 31.3 at q75,
  76.9 at q50). A 500-iteration grounding-only anneal with the augmentation flattens the curve:
  88.5 at q75, every quality from q50 to q90 within 3 points of clean.
  `JpegAugmentConfig(prob=0.5, quality_min=60, quality_max=100)` makes `EuroVLTaskEncoder`
  re-encode half the still images at a uniform quality in 60-100, always 4:2:0. The image size
  is unchanged, so token counts are too, and video frames are left alone. Draws are seeded from
  energon's worker seed and sample index, so a checkpoint resume reproduces them. Validation
  gets its own encoder without it (`dataset.validation_task_encoder`), and the provider refuses
  an augmented validation split. `EUROVL_JPEG_AUG_PROB` sets the probability (default 0.5; `0`
  turns it off, e.g. for an anneal arm compared with a control that ran without it); a CLI
  override cannot reach it, since the recipe builds the encoder object itself. Measurements are in
  [architecture-trace.md](architecture-trace.md#training-images-one-jpeg-quality-found-2026-10-15).

* **Resumable data stream** — each checkpoint stores every data-parallel rank's loader position
  under `{checkpoint.save}/energon/iter_N/`, and a resumed run continues the stream from there.
  Before 2026-10-23 it did not: every resume replayed the stream from its first batch, which cost
  the production SFT about 44% of its iterations in repeated batches (details in
  [architecture-trace.md](architecture-trace.md#resumed-runs-replayed-the-data-stream-found-2026-10-23)).
  Keep the node count and `num_workers` fixed within a run; changing either raises on resume
  unless `dataset.allow_dataloader_restart=true`.

Samples whose attached media and `<image>`/`<video>` markers disagree, whose video fails to
decode, or which contain no supervisable answer are skipped with a warning rather than
silently mistrained.

## Source layout

| Path | Role |
|---|---|
| `models/euro_vl/euro_vl_bridge.py` | HF <-> Megatron conversion |
| `models/euro_vl/euro_vl_provider.py` | Megatron model provider (M-RoPE defaults) |
| `models/euro_vl/euro_vl_processor.py` | Image/video + text processor |
| `models/euro_vl/modeling_euro_vl.py` | Combined vision + language model |
| `models/euro_vl/modeling_euro_vl_hf.py` | Hugging Face-side backbone (`EuroVLTextForCausalLM`) |
| `models/euro_vl/moonvit/` | Vision encoder, image and video processors |
| `models/euro_vl/rope.py`, `branch_attention.py` | M-RoPE and message-tree attention |
| `models/euro_vl/corner_attention_pool.py`, `video_pool.py` | Opt-in 3x3 video token pooling and the shared video-path helpers |
| `models/euro_vl/gemma_euro_vl_*.py` | Gemma2/Tower-Plus backbone arm |
| `data/energon/euro_vl_task_encoder.py` | Sample encoding, loss mask, packing |
| `data/energon/euro_vl_energon_provider.py` | Repeat-factor blend from `mixture.yaml` |
| `recipes/euro_vl/euro_vl.py` | All training recipes |

## Further reading

* [architecture-trace.md](architecture-trace.md) — a running record of measured facts and the
  traps that cost time: vocabulary layering, weight-vs-tokenizer provenance, supervision
  rules, scaling numbers and the invariants to assert against.
* [message-tree-packing.md](message-tree-packing.md) — branch-isolated attention for
  tree-structured conversations.
