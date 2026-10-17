# EuroVL architecture trace

A running record of the facts about EuroVL that are easy to get wrong and expensive to rediscover:
what the model is made of, where each piece's numbers come from, and which invariants must hold.
Every figure here was measured, not inferred; the command that produced it is given so anyone can
re-check after a change.

Newest entries at the bottom of each section.

## Composition

| Piece | What |
|---|---|
| LLM | EuroLLM-1.7B-Instruct-2512, untied embeddings (`share_embeddings_and_output_weights=False`) |
| Vision | MoonViT-SO-400M, per-frame 2D encoding (video is 2D-only; no temporal grouping) |
| Position | Interleaved M-RoPE, `mrope_section=[24,20,20]` summing to `head_dim/2 = 64` |
| Oracle arm | Qwen3EuroVL = Qwen3-1.7B + MoonViT, used to validate our stack against a proven M-RoPE |
| Chat template | `<\|im_start\|>{role}\n{content}<\|im_end\|>\n` |

`position_embedding_type="mrope"` and `apply_rope_fusion=False` are provider defaults. They must not
be overridden on import: a checkpoint whose `run_config.yaml` says `rope` cannot be exported
(`AssertionError: EuroVLModelProvider requires mrope_section`). Fixed in `1047276cc`.

## Vocabulary

The single most error-prone part of this model. Three different numbers are in play at once.

| Number | Value | Meaning |
|---|---|---|
| Base vocab | 128000 | EuroLLM text tokens |
| + vision specials | 128005 | `<image>` 128000, `<\|vision_start\|>` 128001, `<\|vision_end\|>` 128002, `<\|vision_pad\|>` 128003, `<video>` 128004 |
| + grounding markers | 128015 | 10 markers, ids 128005-128014 (below) |
| Megatron padded vocab | **128512** | `EUROLLM_PADDED_VOCAB_SIZE`; pinned so the checkpoint has ONE shape at TP=1/2/4 |

`128512 = 251 x 512`. It is pinned rather than derived because Megatron's usual rule
(`make_vocab_size_divisible_by * TP`) yields a *different* size per TP degree (128128 / 128256 /
128512), which makes a saved checkpoint unloadable at another TP. Rows above the real vocab are
zero-padded on import and trimmed back on export, so the HF side always shows the true vocab size.

Because 128015 <= 128512, adding the grounding markers **does not change any Megatron checkpoint
shape** — existing PA/SFT checkpoints stay loadable.

### Grounding markers (added 2026-10-02)

Before: each marker split into 7-9 text pieces whose split depended on context (`▁<` at a string
start, `<` after text). A labelled box cost 51 tokens. After: one id each.

| id | token | | id | token |
|---|---|---|---|---|
| 128005 | `<\|object_ref_start\|>` | | 128010 | `<\|point_end\|>` |
| 128006 | `<\|object_ref_end\|>` | | 128011 | `<\|quad_start\|>` |
| 128007 | `<\|box_start\|>` | | 128012 | `<\|quad_end\|>` |
| 128008 | `<\|box_end\|>` | | 128013 | `<\|temporal_start\|>` |
| 128009 | `<\|point_start\|>` | | 128014 | `<\|temporal_end\|>` |

The canonical dirs `hf_models/euro_vl_2b_2512_hf` and `hf_models/qwen3_euro_vl_2b_hf` now carry
the markers; the pre-marker tokenizers are kept as `*_pre_grounding_hf`. Qwen3 only needed 4 of
them (`point`/`temporal` start+end at 151669-151672) because it already had object_ref/box/quad
natively at 151646-151651, and its declared 151936 vocab had 267 spare rows, so it needed no resize
and no `vocab_size` change. Build + verify:

```bash
python sanity_check/build_grounding_tokenizer.py --force     # src/out default to the EuroLLM pair
python sanity_check/test_grounding_tokenizer.py --family eurollm   # 64 checks
python sanity_check/test_grounding_tokenizer.py --family qwen3     # 60 checks
```

Measured savings: labelled box 51 -> 26 tokens, point 24 -> 14, temporal 29 -> 19, quad 33 -> 22.
Ordinary text (EU languages, CJK, emoji, numbers, code, existing specials) tokenizes **identically**,
and the existing 128005 embedding rows are bit-identical.

Usage is widespread, so this is not a niche win — first 40 MB of one shard per dataset:
`bigdocs_pubtables_1m` ~20.6k object-refs / ~20.9k boxes, `textocr_grounded` 7.5k/5.4k/2.1k quads,
`nvidia_ocr_synth_enru` 6.1k, `bigdocs_cocotext` 3.7k, `seeclick_ground` 1.9k, `molmopoint_guisyn`
1.8k points, plus whole families (`*_count`, `*_ground`, `*_point`, GUI `*_actions`) and 27
video/multi-image datasets including every temporal-grounding set.

## Where weights and tokenizer come from (they are NOT the same place)

```python
cfg.tokenizer.tokenizer_model        = EUROVL_HF        # HF dir  -> tokenizer + processor
cfg.checkpoint.pretrained_checkpoint = pa_checkpoint    # Megatron -> ALL weights
```

Consequence, verified by reading both checkpoints: rows 128005-128014 of
`language_model.embedding.word_embeddings.weight` are **exactly zero** in
`eurollm_pa_v2_v128512/iter_0003720` and in `megatron_models/euro_vl_2b_2512_v128512/iter_0000000`
(they are the import pad rows). So an embedding initialisation written into the HF dir's
`model.safetensors` is **ignored** by any run that starts from a Megatron checkpoint. To give new
tokens a non-zero start in training, the Megatron checkpoint rows must be patched (same technique as
`sanity_check/pad_vocab_checkpoint.py`).

For reference, embedding row norms: real tokens median 1.61 (1% quantile 1.19), existing vision
specials 0.138, mean-of-sub-pieces init 0.78-0.82.

## Supervision (loss mask)

Derived from the chat-template markers, never by searching for the answer text:
`assistant_answer_spans` / `assistant_answer_mask` in `data/energon/euro_vl_task_encoder.py`.

* An answer is exactly the tokens between `<\|im_start\|>assistant\n` and the next `<\|im_end\|>`.
* `<\|im_end\|>` **is supervised** — it is EuroVL's EOS (`eos_token_id=4`). It is also in the shared
  `QWEN_TOKENS` pad list that `extract_skipped_token_ids` masks, so it has to be exempted explicitly;
  before 2026-10 no run ever trained the model to emit its own stop token. Only the *assistant*
  turn's `<\|im_end\|>` is supervised (46 of 92 in a sample pack), not the user turn's.
* Media must match markers 1:1. Attached media with no `<image>`/`<video>` marker is silently dropped
  by the processor, so the sample would train text-only on a question about an image; this now logs
  and raises `SkipSample`.

Commits: `1047276cc` (marker-based mask + EOS), `76eb96c8a` (media/marker check),
`6ae2663da` (video decode failure -> SkipSample).

## Scale and throughput

Measured on cc12m only (uniform samples; video decode is bimodal and would swamp the signal),
8K sequence, TP=1, 4 GPUs per node, fixed iteration count:

| GBS | 2 nodes | 4 nodes | 8 nodes |
|---|---|---|---|
| 64 | 1.00x (100%) | 1.71x (85%) | 2.67x (67%) |
| 256 | 1.00x (100%) | **2.03x (102%)** | **3.10x (77%)** |

Deeper gradient accumulation fixes the 4-node gap entirely and most of the 8-node one, so a small
global batch — not the code — caused the earlier apparent loss. TFLOP/s per GPU 351 / 287 / 319 at
GBS=256. Beyond 8 nodes is unmeasured.

An earlier revision of this file said the TFLOP/s counter is "LLM-only". **That was wrong.**
The vision path is wired end to end: `vlm_step.py:462` accumulates `_flops_vision_patches`
from `image_grid_thw`/`video_grid_thw`, `train_utils.py:1117` passes it as `num_vision_patches`,
and `flop_utils.vit_flops` reads `cfg.model.vision_config`, which the recipe sets
(`euro_vl.py:505`, `MoonViTConfig()`). MoonViT **is** counted.

The counter is nonetheless biased **optimistic**, for three separate reasons:
`flop_utils.py:676` divides patches by the number of *packs* rather than images, inflating the
quadratic ViT attention term on multi-image and video packs; the LLM attention term uses the
padded 8192 length while THD packing makes attention block-diagonal over `cu_seqlens`; and
`vlm_step.py:452` bills the pad tokens as real work. Treat reported TFLOP/s as an upper bound.

## Data loader: the energon worker-split bug (found 2026-10-03)

energon cuts a split into one slice per worker, where the worker count is
`world_size x dataset.num_workers` (4 GPUs/node x 8 workers = 32 slices/node). A split with
fewer samples than that is legal — the trailing workers simply get nothing — but **energon
6.0.1, the version in the container, crashes instead**:

```python
while True:                                        # flavors/webdataset/sharder.py:64
    if end_offset <= shard_cumsums[end_index + 1]: # reads one past the array
```

When a rank's whole slice starts at the end of the data, `np.searchsorted` returns the last
valid index and the next read is out of bounds:

```
IndexError: index 2 is out of bounds for axis 0 with size 2
```

Worked example — `mi_taco` val, 10 samples in 1 shard (`shard_cumsums = [0, 10]`, 2 entries):

| | rank 15's worker offsets | outcome |
|---|---|---|
| 1 node (32 slices) | no rank starts at 10 | fine |
| 4 nodes (128 slices) | `[10, 10, 10, 10, 10, 10, 10, 10, 10]` | asks for `shard_cumsums[2]` -> IndexError |

So it is **scale-dependent**: the same dataset loads on few ranks and fails once enough ranks
are added. One rank raises while the rest block in a collective until the NCCL timeout, which
buries the real error. Measured against the live mixture (`num_workers=8`):

| nodes | ranks | slices | val splits that break | train splits that break |
|---|---|---|---|---|
| 1 | 4 | 32 | 0 | 0 |
| 4 | 16 | 128 | 1 | 0 |
| 8 | 32 | 256 | 5 | 0 |
| 16 | 64 | 512 | 13 | 1 — `handwritten_math_expr` (40) |
| 32 | 128 | 1024 | 31 | 2 — + `mi_taco` (95) |
| 64 | 256 | 2048 | 65 | 2 |

Note the train column: **skipping validation does not fix this.** At >=16 nodes training itself
breaks. Having fewer samples than slices is necessary but not sufficient — the bit-reversal
permutation spares most such datasets, so the counts must be measured, not inferred (192 val
splits sit below 2048 slices at 64 nodes but only 65 actually break).

**Fix:** `data/energon/sharder_compat.py` installs upstream 7.x's bounded loop — the only
behavioural difference between 6.0.1 and 7.3.2 in the splitting path; everything else 7.x added
is the `subset` feature, a no-op when `subset is None`. It is gated on *feature detection* (run
the failing case), not a version string, so it becomes a no-op once the container ships
energon >= 7. Applied once at import of `base_energon_datamodule`, the single chokepoint every
energon provider goes through.

Verified, since a silent mis-split would be far worse than a crash — the per-worker ranges must
tile `[0, total)` with no gap, overlap or loss:

| configuration | cases | raised | partition violations |
|---|---|---|---|
| 6.0.1 unpatched | 2792 real + 504 synthetic | 82 / 201 | **0** |
| 6.0.1 + backport | same | 0 | **0** |
| 7.3.2 native | same | 0 | **0** |

Patched 6.0.1 is byte-identical to native 7.3.2 on all 3296 cases, and identical to unpatched
6.0.1 on every case the old code already handled (0 regressions; 283 crashes fixed). Unit tests:
`tests/unit_tests/data/energon/test_sharder_compat.py` (77 tests).

## Training images: one JPEG quality (found 2026-10-15)

The data pipeline re-saved nearly every training image as **JPEG q92, 4:2:0**, so the model has
seen essentially one compression level. Read from the quantisation tables (60 images per
dataset): all 45 grounding, pointing, GUI, counting and spatial sets are q92 (5 GUI sets q90),
including `refcoco_ground`, whose COCO originals are q90/q96; 26 of 31 sampled sets elsewhere are
q92 too.

Grounding is tied to that level. RefCOCO testA at SFT iter 18615, Acc@0.5, after re-encoding the
eval image at quality q (225-doc subset):

| | clean | q96 | q95 | q94 | q90 | q85 | q80 | q76 | q75 | q74 |
|---|---|---|---|---|---|---|---|---|---|---|
| non-square (n=150) | 92.7 | 79.3 | 76.7 | 77.3 | 90.0 | 83.3 | 78.0 | 36.0 | 28.7 | 30.0 |
| square (n=75) | 78.7 | 73.3 | 69.3 | 73.3 | 78.7 | 76.0 | 77.3 | 61.3 | 53.3 | 58.7 |

* **A dip centred on q75, not a cliff.** On the full testA (2026-10-16, all 5,657 docs) accuracy
  falls to 31.3 at q75 but recovers below it, so harsher compression is *not* worse:

  | | clean | q90 | q85 | q80 | q75 | q70 | q65 | q60 | q55 | q50 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | all docs | 89.4 | 90.0 | 86.7 | 77.7 | **31.3** | 55.3 | 80.5 | 82.1 | 78.8 | 76.9 |

  q75 is PIL's default quality and the quality of the one sampled non-grounding training set not at
  q92 (`ocr/gemini_textvqa_filtered`); a learned association between that compression signature and
  a different kind of data would explain a dip that harsher q50-65 escapes. Unverified. There is
  also a smaller dip *above* the training quality (q94-96, 225-doc subset).
* **Not memorisation:** the 274 testA images that never occur in training (2,216 docs) fall as far,
  88.1 clean to 28.7 at q75.
* **Not general fragility:** Gaussian noise of the same mean pixel difference as q75 (MAD 4.8)
  scores 90.1, a 1-px shift 89.2, against 89.4 clean (full testA).
* **Not chroma subsampling:** PIL re-encodes are 4:2:0 at q90, which works, and at q75, which fails.
* **SFT made it worse:** on never-trained non-square images, q75 went from 44.1 at iter 5500 to
  26.1 at 18615 while clean rose from 74.1 to 88.3.

Real-world images are commonly q70-85, right around the dip.

**Fix (training side):** `JpegAugmentConfig(prob=0.5, quality_min=60, quality_max=100)` in
`qwen3_euro_vl_2b_sft_config`. Of the open VLMs checked, only InternVL documents this (2.0-3.5:
every image, q75-100, 4:2:0, images only; PaliGemma reports q75-95 at an undisclosed rate); Qwen,
GLM and the Nemotron VL family show no JPEG augmentation, and no one has published an ablation. Ours
differs on purpose: half the images keep their stored bytes, to protect clean accuracy, and the floor
is q60, so real-world q70-85 and the q75 dip are both well inside the range. Text-heavy training images
(document, chart, GUI, scene text) stay legible down to q50 at the resolution the model sees
(PSNR 35-47 dB at q60). The re-encode happens at the stored resolution, before the processor
resizes, as a user's photo is compressed before it reaches us; InternVL re-encodes after resizing.

Per image, on one Grace core, 295 images from 60 random datasets:

| step | mean | median |
|---|---|---|
| decode the stored JPEG | 2.6 ms | 1.6 ms |
| MoonViT preprocess | 11.0 ms | 4.1 ms |
| re-encode round-trip (PIL, libjpeg-turbo) | 5.5 ms | 3.5 ms |
| same with OpenCV | 17.6 ms | 10.4 ms |

At `prob=0.5` that is +2.8 ms per image on average, against the ~0.75 s per sample each of the
4 loader workers per GPU had in run 1 (4.87 s/iteration, ~26 samples per GPU per iteration).
On the real training loader (4 workers, image and multi-image categories, same seed so both runs
read the same 1,050 samples into the same packs, warm file cache) it is not measurable: 6.85
packs/s off vs 6.83 on. A cold-cache first run read 4.61, so file I/O moves the number far more
than the re-encode does. Training consumes ~0.8 packs/s per GPU (4 packs per 4.87 s iteration).
Images larger than 16x the processor's target area (`in_token_limit x patch_size^2`, ~12.8 MP)
are not re-encoded; none of the 295 sampled images were.

The draw for image `i` of a sample seeds a private `random.Random` from
`(worker_seed, current_sample_index, __key__, i)`. energon restores the sample index when it
restores a sample on resume, so a resume replays the same qualities; a sample seen again (repeat
factor > 1) gets a new index and a fresh draw. Unit tests:
`tests/unit_tests/data/energon/test_euro_vl_jpeg_augment.py`.

**Result: a grounding-only anneal with the augmentation removes the dip (2026-10-16).** From
iter 18615 (weights only, fresh optimizer), 500 iterations at GBS 256 on 4 nodes, LR 5e-6 to 0
linear, on `image/grounding` only (5.09M samples, Objects365 88%, RefCOCO 5%), augmentation as in
the recipe; 8.1 node-hours (job 2356646). RefCOCO testA Acc@0.5 by eval re-encode quality, served
by vLLM on identical settings:

| | clean | q90 | q85 | q80 | q75 | q70 | q65 | q60 | q55 | q50 |
|---|---|---|---|---|---|---|---|---|---|---|
| iter 18615, all docs | 89.4 | 90.0 | 86.7 | 77.7 | 31.3 | 55.3 | 80.5 | 82.1 | 78.8 | 76.9 |
| **anneal, all docs** | **90.6** | 90.1 | 89.0 | 88.5 | **88.5** | 88.1 | 88.1 | 87.9 | 87.7 | 87.9 |
| iter 18615, never-trained images | 88.1 | 88.9 | 85.1 | 74.7 | 28.7 | 53.1 | 79.3 | 80.2 | 77.5 | 75.8 |
| **anneal, never-trained images** | **88.9** | 88.2 | 86.7 | 86.3 | **86.5** | 86.2 | 85.3 | 85.2 | 85.3 | 85.7 |

The never-trained rows are the 274 testA images (2,216 docs) that never occur in training. The
curve is now flat: the worst quality is within 3.7 points of clean on never-trained images (was
59.4), and clean did not drop. Answers stay well-formed: every answer parses as a box, and boxes
covering over 60% of the image (the hedging seen at q75) fell from 9.8% to 3.0%, the clean rate.

Caveats: there is no control arm (the same anneal without augmentation), so the +0.8 to +1.2 on
clean and part of the recovery could come from the extra grounding training; a 57-point recovery at
q75 is far beyond what 500 iterations of q92 data plausibly give, since SFT on q92 data made q75
worse. A grounding-only anneal is a mechanism test, not a model to ship: non-grounding benchmarks
were not measured. The anneal trained with the `min_token_limit: 336` floor now in the processor
scaffold; no testA image is below 560 patches, so it does not affect these numbers.

Every RefCOCO number needs the harness fix `3544afe87` (upstream lmms-eval re-saves each RefCOCO
image at PIL's default q75), otherwise "clean" is really q75. These numbers come from
`vllm_check.py`, which serves the dataset's own bytes.

## Invariants worth asserting against

1. `EUROLLM_PADDED_VOCAB_SIZE` must stay >= the real vocab and divisible by every TP degree used.
2. A probe must never share a recipe's run dir: `euro_vl_2b_sft_config` sets
   `checkpoint.load = checkpoint.save`, so a short run with fewer `train_iters` than the stored
   checkpoint resumes, trains nothing and still exits 0.
3. The LR schedule must be expressed relatively (`lr_decay_iters=None` + `lr_warmup_fraction`).
   Baking absolute counts from the recipe's default `train_iters` means a CLI override does not
   recompute them — a 10000-iteration launch would finish its cosine by iteration 500 and spend 95%
   of the run pinned at `min_lr`.
4. Cross-TP *resume* (weights + optimizer) needs `checkpoint.dist_ckpt_optim_fully_reshardable=true`
   set on the saving run; the error message naming `fully_parallel_save` is wrong. Weights-only
   loads (`pretrained_checkpoint`) reshard across TP freely.
5. A data split smaller than `world_size * dataset.num_workers` must still load. energon < 7
   raises `IndexError` in `Sharder._split_shards` instead; `data/energon/sharder_compat.py`
   backports the upstream guard. Verify a loader change by checking the per-worker ranges tile
   `[0, total)` exactly — a wrong split is silent, a crash is not.
6. Validation must score images as stored. A train-only encoder setting (JPEG augmentation)
   needs a separate `dataset.validation_task_encoder`; `EuroVLEnergonProvider` raises if the
   validation encoder has `jpeg_augment` set. `run_config.yaml` records task encoders by class
   only (`_target_`, no arguments), so the recipe source, not the run config, is the record of
   what a run's encoder did.
