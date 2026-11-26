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

### EuroVL-9B (set up 2026-10-28)

Built in the same order, but with the markers added **before** the Megatron import:
`eurollm_bridge.py` (EuroLLM-9B-Instruct-2512v2 + MoonViT) → `euro_vl_9b_2512v2_pre_grounding_hf`
→ `sanity_check/build_grounding_tokenizer.py` → `euro_vl_9b_2512v2_hf` → import →
`megatron_models/euro_vl_9b_2512v2_v128512`. So, unlike the 2B, the 9B's marker rows 128005-128014
carry the mean-of-sub-pieces init into training. Checked on the assembled dir: all 381 LLM tensors
equal the base model's bit for bit (embedding and output rows 0-127999 included), the projector is
4608 → 4096, and text tokenizes exactly as with the base 9B tokenizer.

**Role headers tokenize differently from the 2B.** The 9B's `tokenizer_config.json` has no `legacy`
key, so transformers builds the pre-tokenizer with `prepend_scheme="first"`: after `<|im_start|>`,
`assistant` is `ass`+`istant` and `<|im_end|>\n` has no `▁` piece, where the 1.7B gives
`▁assistant` and `▁` `\n`. This is what the 9B was trained on: scoring one chat both ways with the
base 9B gives total log-prob −266.6 for this split vs −323.5 for the 1.7B split, and each extra `▁`
costs 4-8 nats. The assembled tokenizer keeps the 9B's behaviour. The loss mask needs no change: it
tokenizes `<|im_start|>assistant\n` with the run's own tokenizer, so it finds the 9B's header.

### Qwen3EuroVL-8B (set up 2026-10-28)

`qwen3_euro_vl_bridge.py` (Qwen3-8B + MoonViT) → `build_grounding_tokenizer.py` →
`hf_models/qwen3_euro_vl_8b_hf` → import → `megatron_models/qwen3_euro_vl_8b`. The point/temporal
markers land on the same ids as the 2B (151669-151672, inside the declared 151936, no resize), and
text and the chat template tokenize exactly as with the 2B's tokenizer. All 399 LLM tensors equal
Qwen3-8B's outside those 4 rows. Qwen3-8B is **untied** (the 1.7B is tied), so it has its own
`lm_head`. The assembly script called `tie_weights()`, which `EuroVLTextForCausalLM` no longer has
(tying is structural: no `lm_head` when tied); the call is gone.

**PA uses the 2B step count.** Both the 9B and the 8B PA recipes run 3720 steps at global batch
1024, 372 warmup steps, cosine to 2e-5 over the run. That is what `eurollm_pa_v2_v128512/iter_0003720`
recorded in its `run_config.yaml`, and what `qwen3_pa_pyav_vect` ran to. The recipes previously
hard-coded 2158 for every size (2B included), and warmup and decay are computed from that default, so
a CLI `train.train_iters=3720` alone would have kept a 2158-step cosine. The full SFT recipes load
`eurollm_9b_pa/iter_0003720` and `qwen3_8b_pa/iter_0003720`.

**PA stays image-only** (decided 2026-10-29), on the same `mixture_pa.yaml` as the 2B: captioning
52.7%, knowledge 31.8%, OCR 15.5% of steps; the multi-image and video entries stay commented out.
With the default `video_pool=None`, a video frame goes through the same per-frame MoonViT + projector
path as an image, and the frozen LLM cannot learn cross-frame structure in PA, so video would add
decode cost without teaching the projector anything new. It also keeps the 2B vs 9B/8B comparison
clean. Qwen3-VL Stage 0 (merger only: captions, visual knowledge, OCR) and the LLaVA-OneVision recipe
(projector on image captions, multi-image and video only in later full-parameter stages) do the same.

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

### Tensor parallelism for the 9B / 8B (stress-tested 2026-10-28)

The first EuroVL training at TP>1 crashed on step 1: with sequence parallelism the image/video
scatter got a `[1, 8192, 1]` mask against `[1, 4096, 4096]` embeddings.
`EuroVLModelProvider.scatter_embedding_sequence_parallel = False` was declared but never passed to
`Qwen3VLGPTModel`, whose default is True, so the embedding layer split the sequence across TP ranks
before the vision features were written in. Every EuroVL backbone had it, the 2B included; earlier
TP checks ran without sequence parallelism. `_build_mrope_gpt_model` now passes the field through
(regression test in `tests/unit_tests/recipes/test_euro_vl_large_recipes.py`).

**Correctness.** One image + 8-frame video prompt (~7,400 tokens), Megatron at TP=1/2/4 against the
HF model on the same weights, every position compared:

| | TP=1 | TP=2 | TP=4 |
|---|---|---|---|
| EuroLLM-9B: mean cosine / argmax agree / NLL (HF 14.429) | 0.99998 / 95.7% / 14.418 | 0.99998 / 96.3% / 14.427 | 0.99998 / 95.9% / 14.436 |
| Qwen3-8B: mean cosine / argmax agree / NLL (HF 14.630) | 0.99988 / 99.0% / 14.628 | 0.99987 / 99.1% / 14.628 | 0.99986 / 99.1% / 14.628 |

TP adds no error beyond TP=1's bf16 kernel distance from HF. (The NLL is high because the projector
is still random; the EuroLLM path's ~4% argmax disagreement with HF is present at TP=1 too.)

**Memory.** Not one node: at TP=2 on 4 GPUs (2 model copies) each GPU holds half the weights and fp32
grads (~29 GB) plus a quarter of the Adam state (~29 GB), and step 2 ran out of memory. Weights and
grads split only by TP; the optimizer state also splits across copies, so memory falls with node
count. At 4 nodes (8 copies), 8K packs, no recompute, peak allocated after 2 steps: EuroLLM-9B
93.5 GB of 95 (video+multi-image blend 90.7), Qwen3-8B 87.7. At 64 nodes the optimizer share drops
another ~6.6 GB (9B ~87 GB). Selective recompute of attention + MLP took the 9B to 78.4 GB for ~10%
step time, so WOMBAT's `euro_vl_9b_*` runs recomputed. Since 2026-11-19 no size recomputes: at 16 nodes
the 9B without recompute runs 9% faster (see below) and logs 86.1 GB allocated after step 5, but later
steps go higher: 91.0 GB after steps 21-25 of a resumed run, and up to 89.8 of 95.6 GiB on the busiest
card in `nvidia-smi` (job 3034868; every no-recompute probe reached 88.8-89.8 GiB). About 6 GiB is left,
~1.4 GB more at 64 nodes. If a run does run out of memory, `model.recompute_modules=[mlp]` gets back
~11 GB of the 12.

**Throughput** at 4 nodes, TP=2, GBS 64 (8 micro-batches per copy, as at 64 nodes with GBS 1024):
EuroLLM-9B ~10.5 s/step, ~270 MODEL_TFLOP/s/GPU (no recompute; ~10% slower with it); Qwen3-8B
~9.3 s/step, ~285. If step time holds to 64 nodes, one Quokka epoch (24,546 steps) is ~3.0 days for
the 9B without recompute (~3.3 with) and ~2.6 days for the 8B.

**Training curves, EuroLLM-9B** (4-node TP=2 vs 8-node TP=4: same 8 copies, same data, 10 steps). Loss
step 1 3.3753 vs 3.3746, step 8 3.233 vs 3.249, step 10 2.399 vs 2.437. Two TP=2 reruns of the same
steps differ by about as much (step 8: 3.233 / 3.238; step-3 grad norm 151 / 167 / 138 across three
TP=2 runs, 179 at TP=4), so TP=4 sits within run-to-run noise. Recompute does not change the math:
steps 1-2 are bit-identical with and without it. TP=4 is faster per step (~8.1 s) but uses twice the
GPUs per copy; per GPU-hour TP=2 is ~1.6x cheaper.

### Where the 9B's step time goes (profiled 2026-11-19)

WOMBAT's 9B ran at 3.93 s/step on 256 nodes, and the site monitoring showed low GPU power.
`scripts/slurm_eurovl_perf_probe.sh` reproduces the step shape on 16 nodes (TP=2+SP, GBS 64, so two
micro-batches per data-parallel copy as at 256 nodes; WOMBAT 9B mixture; from the 9B PA checkpoint) with
per-phase timers, a PyTorch profiler trace and per-second `nvidia-smi` samples. Same data, both runs:

| | Production settings (recompute attn + MLP) | No recompute |
|---|---|---|
| Step time, steps 10-30 | 3.62 s | 3.30 s (-9%) |
| Peak allocated / on the card | 73.7 GB / 77.2 GiB | 86.1 GB / 88.8 GiB |
| Forward + backward compute | 2.83 s | 2.48 s |
| Gradient reduce-scatter (not overlapped) | 0.47 s | 0.47 s |
| Parameter all-gather + optimizer | 0.24 s | 0.24 s |

The trace of one no-recompute step (3.4 s, ranks 0 and 32): language model ~1.04 s (~470 TFLOP/s/GPU
while running), MoonViT ~0.86 s (45% of all compute, ~160 TFLOP/s/GPU, and run on BOTH GPUs of each TP
pair on the same images), tensor-parallel collectives on the compute stream ~0.25 s, waiting for the
slowest rank before the gradient sync ~0.21-0.24 s (vision work varies ~8x between packs: 4k-32k
patches), CPU-side gaps with no kernel ~0.28 s, data loading ~0. During steady steps GPUs drew 360 W on
average (53% of 680 W); `nvidia-smi` utilization read ~96% throughout, because it counts a GPU spinning
in an NCCL kernel as busy (~185 W). Power is the honest signal.

**DP overlap deadlocked; fixed and verified on 16 nodes.** With `ddp.overlap_grad_reduce` and
`ddp.overlap_param_gather` the same 16-node run hung after step 5 (job 2993513): every rank blocked at
the first device sync of the MoonViT forward while its GPUs spun in NCCL. MCore issues each bucket's
parameter all-gather when a module first runs in the forward, and each bucket's gradient reduce-scatter
once every parameter in it has a gradient. `EuroVLModel.forward` looked up the token embedding before
running MoonViT, and a micro-batch with no images or video skipped MoonViT entirely, so ranks issued
their collectives in different orders. The forward now encodes all vision inputs before the embedding
lookup, and a text-only training micro-batch runs the vision tower and projector on one blank merged
token and adds `0 * sum` of it to the embeddings (`vision_participation_term`): every rank touches the
same modules in the same order, and every vision parameter gets an exact zero gradient. Pinned by
`tests/unit_tests/models/euro_vl/test_vision_participation.py`, and three 16-node runs with overlap on
(60 steps each, jobs 3015094 and 3034164, 2026-11-20) finished without a hang. The optional video pool is
not covered (a micro-batch without video skips it), so DP overlap stays unsupported with a video pool.
Since 2026-11-21 the full-SFT recipes of the TP=2 backbones (`euro_vl_9b_sft_config`,
`qwen3_euro_vl_8b_sft_config`) turn overlap on with `ddp.bucket_size=268435456` (`_enable_sft_dp_overlap`,
per-size `dp_overlap` flag); the 2B recipes (no faster with it, below), the PA recipes and a Qwen3 run
with `EUROVL_VIDEO_POOL` keep it off. Speed was measured on the EuroLLM-9B and the Qwen3 2B (below).
Saving and validation work with overlap on: the 9B check (job 3034868, 2026-11-21, `MODE=resume`)
validated at steps 10 and 20, saved asynchronously at step 20, resumed from that checkpoint with its
optimizer and dataloader state, and validated and saved again at step 30. A checkpoint saved
without overlap, or with another bucket size, cannot be resumed with it (`dp_reshardable` optimizer state
is stored per bucket): resume such runs with `ddp.overlap_grad_reduce=false ddp.overlap_param_gather=false
ddp.bucket_size=null`.

**With overlap, set the bucket size.** The EuroVL recipes have no `comm_overlap` config, so MCore picks
the gradient bucket size itself: max(40M, 1M x DP) parameters, 40M at DP=32, which cut each GPU's 5.03B
parameters into 97 buckets. Same 16-node probe, no recompute, same data:

| | Step time, steps 10-30 | Buckets | Grad reduce-scatter, total / not overlapped | Param all-gather not overlapped |
|---|---|---|---|---|
| No overlap | 3.30 s | one, after backward | 0.47 s / 0.47 s (timer) | 0.24 s incl. optimizer (timer) |
| Overlap, MCore default (40M) | 3.22 s (-2%) | 97 | 1.20 / 0.63 s | 0.30 s |
| Overlap, `ddp.bucket_size=134217728` (128 x 2^20) | 3.00 s (-9%) | 33 | 1.03 / 0.48 s | 0.26 s |
| Overlap, `ddp.bucket_size=268435456` (256 x 2^20) | 2.88 s (-13%) | 17 | 0.89 / 0.35 s | 0.22 s |

Step times leave out the profiled interval; the collective columns for the overlap runs come from the
trace of step 22 on rank 0. Bucket size changes neither memory (86.1 GB allocated in every run) nor the
math beyond summation order (losses agree to ~0.002 over 60 steps). Against WOMBAT's settings (recompute,
no overlap, 3.62 s) the two changes together are 20% faster. The gradients are reduced in fp32
(`grad_reduce_in_fp32=True`): ~19.5 GB sent per GPU per step. On its own (no overlap) that reduce-scatter
runs at ~40 GB/s per GPU (0.47 s); alongside the backward pass it gets ~22 GB/s, so its last 0.35 s sticks
out after the backward ends. The network link is not the limit (NCCL spreads a DP group over several of a
node's four 200 Gb/s links); sending bf16 would halve the bytes. At 256 nodes (DP=512) the MCore default
is already 512M parameters per bucket, so the 97-bucket split is a small-run effect; which size is best
at DP=512 has not been measured.

**Overlap does not speed up the 2B.** Same probe with `MODE=overlap_ab` on `qwen3_euro_vl_2b_sft_config`
(job 3034869, 2026-11-21): TP=1, 16 nodes, GBS 256, so DP=64 and 4 micro-batches per GPU as in a
64-node run with GBS 1024; WOMBAT mixture; three 30-step runs on the same data (losses agree to ~0.001).
Steps 11-20 and 26-30: no overlap 3.72 s, MCore default buckets (64M at DP=64) 3.89 s (+4.5%),
256M buckets 3.76 s (+1%, noise). The 2B has 2.15B parameters per GPU, and at TP=1 one DP group spans
all four GPUs of a node, so without overlap the whole sync takes ~0.16 s of a 3.6 s step (one
reduce-scatter 0.10 s, one all-gather 0.05 s; trace of step 23, ranks 0 and 32). With overlap the
bucketed syncs run beside the backward pass, take 0.5-0.8 s in total and leave the step slightly longer.
So the 2B recipes keep overlap off (`dp_overlap=False`, 2026-11-21). The Qwen3-8B
(TP=2, like the 9B) is unmeasured, as is the 9B with 8 micro-batches per GPU (64 nodes).

**Checkpoints.** A TP=2 training checkpoint (131 GB at 4 nodes: weights + Adam state in 16 shards)
exports to HF, and the export's logits match the Megatron TP=2 forward as closely as the
untrained model's did (mean cosine 0.99995, NLL 15.2465 vs 15.2447).
Resuming that run from its step-8 checkpoint restored the dataloader state at iteration 8 (sample
576, no replay) and gave losses 2.743 / 2.403 at steps 9-10 against 2.735 / 2.399 uninterrupted.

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
both full-SFT recipes (`_sft_task_encoders`; the EuroLLM recipe gained it, with bf16 loader pixels
and a separate validation encoder, on 2026-10-26). Of the open VLMs checked, only InternVL documents this (2.0-3.5:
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

**Image token floor in full SFT (set 2026-10-27).** That floor reached Qwen3 training only through
the hand-edited `qwen3_euro_vl_2b_hf/preprocessor_config.json`; the EuroLLM dir had none. So the
Qwen3 Quokka run upscaled small images (224×224: 100 tokens, not 64) while the queued EuroLLM run
would not have. Both full-SFT recipes now set it explicitly (`SFT_IMAGE_MIN_TOKEN_LIMIT = 336` in
`_sft_task_encoders`), and the encoder-parity test compares the image processors too. The value
comes from the 2026-10-15 inference A/B: +2.5 points on affected items (OCRBench word crops,
MMStar, CountBench), no harm elsewhere; a 1024 floor did nothing. Exports of these checkpoints need
the same floor in `preprocessor_config.json` to evaluate as trained.

Every RefCOCO number needs the harness fix `3544afe87` (upstream lmms-eval re-saves each RefCOCO
image at PIL's default q75), otherwise "clean" is really q75. These numbers come from
`vllm_check.py`, which serves the dataset's own bytes.

## Video tokens: CornerAttentionPool (added 2026-10-21, opt-in, untested in training)

**The constraint.** MoonViT encodes every frame on its own and the 2x2 merge gives one token per
4 patches, so a frame costs `(h/28)*(w/28)` tokens and the ~7k-token video budget at 8K context
caps a long clip at 64 frames of about 267x267 px. The 2026-10-16 video gap analysis measured
that as too little resolution: running iter 18615 at its own training frame policy dropped
Video-MME from 64.1 to 54.4 and its OCR subset from 70 to 46.

**What the research said.** Only Molmo2 pools video tokens without touching the encoder: a
Molmo2 `image_pooling_2d` attention pool (query = window mean) over 3x3 windows of raw ViT patches
for video, 2x2 for images, shared weights; 4x4 windows were worse (QA 64.8 -> 64.3, caption F1
39.5 -> 37.0). Qwen3-VL and GLM merge two frames with a Conv3d in the patch embedding, which needs
the encoder retrained. NVILA moved *images* from 2x2 to 3x3 and lost DocVQA 91.1 -> 82.3 before a
recovery stage, so images stay at 2x2. Published gaps between pooling *operations* at equal token
counts are 1-2 points (Molmo1 attention vs stacking +0.8, VideoLLaMA2 STC vs 2D pool +0.7), the
size of this harness's noise floor; spending the budget on frames and resolution matters more
(LLaVA-Video: 110 frames x 169 tokens beat 32 x 729 at the same budget).

**The design** (`corner_attention_pool.py`, `video_pool.py`; the add-on is off unless
`video_pool="corner_attention"`):

* **Video only, raw patches.** The vision tower's `patch_embed` and `encoder` are called directly
  (the stock `forward` is those two steps plus the free-function `patch_merger`), and each 3x3
  window of the pre-merge patches becomes one token: 9 patches per token, 2.25x fewer tokens than
  the merge at the same resolution. Images never touch this path.
* **Four corner queries, glued `[TL | TR | BL | BR]`.** Molmo2's pool gives one 1152-vector per
  window; the trained projector takes 4608 = four 1152-vectors in the merge's row-major corner
  order. So each window gets four queries, the means of its four overlapping 2x2 corners, and the
  four outputs are concatenated in that order. Each projector input block still receives "the
  patch summary of the corner it was trained on", which is what lets the projector be reused
  without a warm-up (NVILA needed a recovery stage when the slot contents changed).
* **Attention over all 9 patches, gated by a learned position bias** `[4 corners, heads, 9]`,
  initialised 0 on the query's own corner and -8 outside (weight ~8e-5 per outside patch after the softmax). The
  bias is the only positional signal inside the pool; it can relax so a corner looks across the
  window. Scores are `q.k / sqrt(head_dim) + bias`, softmax in fp32, 16 heads of 72.
* **Step 0 is a corner average.** `v_proj = o_proj = I`, `k_proj = 0` (scores come only from the
  bias), `q_proj` default init so `k_proj` gets a gradient from the first step. Measured on random
  features: within 5e-3 of the exact corner mean. About 5.3M new parameters.
* **Processor.** `EuroVLProcessor.from_pretrained(video_merge_kernel_size=3)` (or a `config.json`
  with `video_pool` set) puts the video processor at `merge_kernel_size=[3,3]`: frames snap to
  42 px, the pixel budget per token becomes 1764 (so `total_pixels` = 12.3M at 8K), and
  placeholders are `t*(h//3)*(w//3)`. The image processor keeps `[2,2]`. `get_rope_index` takes
  `video_spatial_merge_size` so video blocks lay positions on the `h//3 x w//3` grid while images
  keep `//2`.
* **Frame policy for the arm** (recipe env `EUROVL_VIDEO_POOL=corner_attention`, which sets the
  model field and the processor together): minimum 378x378 px per frame (142,884 px = 81 tokens,
  Molmo2's frame size), the control's `max_frames=64`, fps 1. Same frames as the control, so the
  saved tokens all go to per-frame resolution: a 180 s 720p clip gets 64 frames at 2.25x the
  pixels of the 2x2 policy at about the same token count. The first design let the 8K pixel
  budget reach ~85 frames (`max_frames=128`); the stage-0 loader dry run showed that crowded
  out text (below), so the cap was set back to 64. A long-context stage raises `max_frames` with
  `seq_length`.
* **Frame planner budgets the real frame size.** A source below the floor is upscaled with each
  side rounded UP to the 42 px grid, so 320x240 becomes 336x462 = 155,232 px (88 tokens), not
  142,884 (81): 85 such frames plus their timestamps overran 8K and every low-resolution clip of
  ~85 s or longer was skipped. `plan_num_frames(native_hw=...)` (fed from the stream's codec
  size, or the decoded frames) now lowers the count until `n * frame_pixels <= total_pixels`
  (79 frames for 320x240). Today's 2x2 policy caps at 64 frames far below its budget, so this
  check does not change it. At 85 frames the headroom was too thin: timestamps and delimiters
  cost ~765 of the 1,229 tokens `budget_fraction` leaves, and on 300 packs of the stage-1
  mixture the pooled arm dropped 197 of 569 message-tree QA branches against the control's 59
  of 181 (supervised video tokens 109k vs 188k). Capping at 64 frames removes that pressure.

**Costs (estimates, to be measured in the stage-0 smoke test).** MoonViT costs ~0.82 GFLOP per
patch and the LLM ~3.7 GFLOP per token, so a video token goes from ~7.0 GFLOP (4 patches) to
~11.1 GFLOP (9 patches) when the saved tokens are spent on frames and pixels: about +60% on the
video part of a pack. MoonViT activations for a full video pack grow from ~29 GB to ~66 GB, so
the pooled arm may need activation checkpointing around the encoder call (from our side, not in
the vendored encoder).

**Experiment.** Control (model and processor exactly as today) vs CornerAttentionPool, both
continued from iter 18615 for 1,000 iterations at batch 256 on
`energon-data/mixture_cap_stage1.yaml` (62 video datasets at their main-mixture repeat factors,
~75% of tokens; image replay 20%; text 5%; no multi-image; the 16 image datasets added after
iter 18615 excluded). Primary metric: held-out video answer-token loss through the training path,
because benchmark noise (~1-1.5 points) is as large as published pooling gaps. Later stages, each
starting exactly where the previous one ended: CornerAttentionPool-T (previous-frame patch
difference as an extra, zero-initialised pool input), multi-layer ViT features (Molmo2 uses
layers -3 and -9), pixel-space static-token pruning.

**Launching the pooled arm.** The pool's tensors exist in no earlier checkpoint. Load it the way
the control anneal did: `checkpoint.pretrained_checkpoint=.../iter_0018615/` with
`checkpoint.load=checkpoint.save=<new empty dir>` (weights only, optimizer reset); never point
`load` at the iter_18615 run, whose distributed-optimizer buckets no longer match with 9 new
parameters. MCore's default strictness (`assume_ok_unexpected`) raises on a tensor the model
requests that the checkpoint lacks, so the recipe sets `dist_ckpt_strictness=log_unexpected`
when `EUROVL_VIDEO_POOL` is on: the "unexpected" warning for `video_pool.*` at step 0 is
expected and the pool keeps its designed init. On the HF side `_init_weights` does the same
job: `post_init` and a missing-key `from_pretrained` reset only the pool parameters that were
not loaded, so an HF pool is never randomly initialised (it was, before the adversarial round
caught it), and `megatron_to_hf_config` writes the three pool fields so an exported pooled
checkpoint is not silently read as a 2x2 model.

**Pixel budget: tokens vs control pixels (added 2026-10-24).** A pooled run has two video policies,
picked by `EUROVL_VIDEO_POOL_PIXELS`:

| Policy | Video pixel budget (8K) | Frame floor | Tokens per frame (64 frames) |
|---|---|---|---|
| `tokens` (default, the first CAP arm) | `0.85·seq·42²` = 12.28M px, ~2.25x the control's pixels | 142,884 px (378²) | ~109 |
| `control` (CAP-eq) | `0.85·seq·28²` = 5.46M px, the control's pixels | 40,000 px | ~49 |

- The pooled token count and the 42-px snap stay at the 3x3 window in both. Only the budget's
  window and the floor change.
- With `control`, CAP-eq sees the control's frames (within one 42-px snap) in ~2.25x fewer video
  tokens.
- The recipe records the policy on the model (`video_budget_merge_kernel_size`, `video_min_pixels`).
  The export writes both to config.json, and `EuroVLProcessor.from_pretrained(path,
  seq_length=8192)` reads them back, so an exported checkpoint rebuilds its own training policy.
  Eval code must not pass its own `min_pixels` for such a checkpoint: a hardcoded 378² floor turns
  CAP-eq's 64 frames of ~294² into ~38 larger ones.
- Explicit `from_pretrained` kwargs win over config.json.
- Pooled exports written before these fields keep the `tokens` budget and fall back to the 40,000
  floor. Pass `min_pixels=142_884` for the first CAP arm's checkpoints.

**Temporal input, CAP-T (added 2026-10-24, opt-in, untested in training).** EuroVL largely ignores
frame order. At it18615 it gives the same answer to a TempCompass clip and its reversal 83% of the
time, and both are right in 19 of 294 pairs (Qwen3-VL-2B: 64).

The pooled path only told the model about order through the `<t seconds>` text. `EUROVL_VIDEO_POOL_TEMPORAL=1`
(`video_pool_temporal`) gives the pool each patch's change since the same patch in its video's
previous frame:
- `Δ_t = x_t − x_{t−1}` on the raw MoonViT features;
- zero on a video's first frame;
- windowed like `x` and added to the keys and values through `kt_proj` / `vt_proj` (1152×1152, no
  bias, 2.65M parameters).

Properties:
- **Starts as the base pool.** Both projections start at zero, so CAP-T is exactly its base at
  step 0. A CAP or CAP-eq checkpoint loads into it with the new weights left at zero
  (`log_unexpected` on Megatron, `_init_weights` on HF).
- **Cost:** no extra tokens or MoonViT work, just two small matmuls per window.
- **Video boundaries:** the frames of one video share one grid, so patches line up. The pool gets
  the boundaries from `video_grid_thw[:, 0]` (`frames_per_video`, passed by the Megatron model, the
  HF model and the vLLM plugin), and refuses mismatched grids inside a video.
- **Pixel policy:** works with either `EUROVL_VIDEO_POOL_PIXELS` policy.

**Anneal results and the pool's learning rate (measured 2026-10-25).** 1000-step anneals from
it18615 on the video-heavy stage-1 mixture, benchmarks paired against the control (95% bootstrap):

| Arm | Video, 5 benchmarks pooled | MUIRBench | Training time vs control |
|---|---|---|---|
| CAP (`tokens`, 1000 steps) | +0.74 [+0.0, +1.5] | −1.77 [−2.6, −0.8] | 1.20x |
| CAP-eq (`control`, 706 steps, same samples) | −0.81 [−1.5, −0.1] | −2.62 [−3.6, −1.6] | 0.84x |

Single-image benchmarks moved by less than the noise floor in both arms. CAP's extra pixels are worth
about 1–2 points on video, so CAP is the base. In both checkpoints the pool barely trained: at the
anneal rate (5e-6, linear to 0) `v_proj`/`o_proj` ended 0.33% (relative Frobenius) from their
identity init, so these arms measure a near-fixed corner-mean pool. Zero-initialised CAP-T weights
would barely move either. `EUROVL_VIDEO_POOL_LR_MULT` (recipe, `VideoPoolLROverrideProvider`) scales
the pool's peak and final learning rates alone, sharing the run's warmup and decay; the training
log prints the matched tensors once per rank (`video pool LR x20: max_lr=0.0001 ...`).

**MoonViT recompute (measured 2026-10-24).** The pooled path feeds MoonViT 2.25x the patches per
video token. Training therefore recomputes MoonViT blocks in backward: `model.video_pool_recompute_blocks`,
default all 27; training only. 1-node profile at GBS 48, 40 iterations, same data per setting:

| Recompute | s/iter | Peak GPU memory |
|---|---|---|
| all 27 (default) | 16.9 | 71 GB |
| 13 | 15.9 (-6%) | 83 GB |
| 0 | — | out of memory (95 GB) |

Each block not recomputed saves ~0.07 s/iter and costs ~0.9 GB. Peak memory is set by the heaviest
pack and grows with run length, so the 12 GB margin at 13 blocks is thin for a 1000-iteration run;
the default stays at all blocks. Recompute is a small share of CAP's extra cost over the control:
most of it is the extra patches themselves.

**Host memory (found 2026-10-22).** The first 4-node pooled run died with a CUDA OOM at
~iteration 75 that was really a host-memory problem. Encoded samples wait in each loader worker's
packing buffer (256 samples, 4 workers per rank), and the processor returns pixels as float32: a
pooled-arm video is ~117 MiB, so one rank held 96-134 GB of host memory (control ~96 GB) and four
ranks filled the node's ~480 GB of Grace RAM. On GH200 each GPU's HBM is also a CPU-less NUMA node,
so the overflow went into GPU memory, invisible to the OOM message (~27 GB per GPU). Binding host
memory to the Grace nodes (`numactl --membind`) turned that into a host OOM (a killed loader
worker), confirming the cause. Fix: `EuroVLTaskEncoder(pixel_dtype=...)` stores `pixel_values` /
`pixel_values_videos` in the model's `params_dtype` as soon as the processor returns them. The
model casts to that dtype first thing anyway, so training sees identical values at half the
host memory; the SFT recipe sets it on both the train and validation encoders, for both arms.

**Known gap.** The vLLM eval plugin (`evals/vision/vllm_euro_vl`) is image-only; benchmark video
frames go through the image path, so benchmarks cannot see the pool until the plugin gets a
video modality path. Not needed for the primary metric.

## Resumed runs replayed the data stream (found 2026-10-23)

Until the fix, resuming any EuroVL run restarted the Energon training stream from its first batch:
the model, optimizer, LR schedule and iteration counter came back from the checkpoint, the loader's
position did not. The stream is deterministic (same blend, seed, node count and worker count give the
same batch sequence), so every resume re-trained on the batches the run started with. Evidence:
per-iteration training loss tracks batch difficulty, and resumed segments correlate 0.98-1.00 with
the original run's first iterations at matching stream positions, but ~0.4 with the iterations they
should have continued.

- Production SFT `qwen3_sft_full_mix` (iter 18615) resumed 6 times. Stream positions actually used:
  8-worker stream batches 0-2,500 for iterations 1-5,500 (batches 0-500 four times), then, after
  `num_workers` went 8 -> 4 at iteration 5,500, 4-worker stream batches 0-8,000 for iterations
  5,501-18,615 (13,501-18,615 repeat 5,501-10,615). About 8,100 of 18,615 iterations re-used batches
  already trained on, and the rest of the ~115.5M-sample blend was never read. The weights are a
  normal model trained on less unique data than intended.
- CornerAttentionPool stage 1: the control's 751-1000 (resume job) replayed its 1-250, so the arms
  are compared at iteration 750.

Cause: `maybe_save_dataloader_state` only ran when `dataset.dataloader_save` was set (never, for
EuroVL), nothing restored, and `EnergonProvider.build_datasets` handed the training loop
`iter(EnergonDataloader)` -- a bare generator without `save_state`. Fix: upstream's Energon
dataloader checkpointing (NVIDIA-NeMo/Megatron-Bridge 66402f890, which landed after this branch was
cut) plus `build_datasets` returning the loader object and two extra checks (data-parallel size by
file count, loader worker count); see [Dataloader State (Energon)](../../training/checkpointing.md).
State lives in `{checkpoint.save}/energon/iter_N/`. Checkpoints written before the fix have no
state, so resuming one still restarts the stream (with a warning).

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
7. The video pool and the video processor must agree. `model.video_pool="corner_attention"`
   makes the model emit `t*(h//3)*(w//3)` tokens per video; the processor must be built with
   `video_merge_kernel_size=3` (or from a `config.json` carrying `video_pool`) so it emits that
   many placeholders and snaps frames to 42 px. A mismatch is not silent in the model
   (`masked_scatter` raises on the size difference) but is silent in the data: a 2x2 processor
   with a pooled model packs sequences that can never train. The recipe sets both from one
   switch (`EUROVL_VIDEO_POOL`); never set `model.video_pool` by CLI override alone.
8. A resumed run must continue its data stream, not replay it. Look for `restoring dataloader state
   at iteration N` in the resumed job's log; a `no dataloader state` warning means the stream restarts
   from batch 1. Keep `num_workers` and the node count fixed within a run (a change raises unless
   `dataset.allow_dataloader_restart=true`). Verify a loader change by comparing per-iteration losses
   of a resumed segment against an uninterrupted run (`resume_test/slurm_resume_test.sh` pattern).
