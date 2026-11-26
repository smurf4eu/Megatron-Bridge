# Serving EuroVL with vLLM

An out-of-tree vLLM plugin: no vLLM fork, no patched checkout. EuroVL is MoonViT + a two-layer
MLP connector + a text backbone, which is structurally what vLLM already serves as Kimi-VL, and
the Megatron→HF export names its weights `vision_tower.*` / `multi_modal_projector.*` /
`language_model.*` — the same module tree — so `AutoWeightsLoader` resolves the export unmodified.

## Quick start

```bash
R=/e/scratch/e-ext-2025e01-100

# 1. Assemble a self-contained serving directory (weights are symlinked, not copied)
$R/eurovl/envs/bench/bin/python evals/vision/vllm_euro_vl/assemble_model_dir.py \
    --weights  $R/viveiros1/hf_models/eurollm_pa_iter3720_export \
    --scaffold $R/viveiros1/hf_models/euro_vl_2b_2512_pre_grounding_hf \
    --moonvit  src/megatron/bridge/models/euro_vl/moonvit \
    --out      $R/viveiros1/hf_models/eurovl_pa_iter3720_vllm

# 2. Serve
export PYTHONPATH="$PWD/evals/vision:$PYTHONPATH"
$R/eurovl/envs/bench/bin/python evals/vision/vllm_euro_vl/smoke_generate.py \
    --model $R/viveiros1/hf_models/eurovl_pa_iter3720_vllm \
    --image evals/caption_judge/data/media/image/sharegpt4o_0000.jpg
```

## Four things that bite

**Pair the checkpoint with the right tokenizer.** The vocab is layered: 128000 base → **128005**
(+vision specials) → **128015** (+grounding markers), see
`docs/models/euro_vl/architecture-trace.md`. A checkpoint trained before the grounding markers
has 128005 embedding rows, so today's 128015 tokenizer puts ten reachable ids past the end of the
table. The pre-marker tokenizers are kept as `*_pre_grounding_hf` for exactly this.
`assemble_model_dir.py` refuses the mismatch rather than trusting the caller.

**`mrope_interleaved` must be written explicitly.** EuroVL uses Qwen3-VL *interleaved* M-RoPE
with `mrope_section=[24,20,20]`. vLLM's `get_rope` builds `MRotaryEmbeddingInterleaved` only when
`rope_parameters` carries both that section **and** `mrope_interleaved: true`, which defaults to
`False`. Omit it and you get *chunked* M-RoPE: the model loads, generates fluent text, and is
quietly wrong. The export writes neither key, so the assemble step adds them.

**The plugin must be on `PYTHONPATH`, not just `sys.path`.** vLLM resolves a model class by
importing it in a subprocess, which inherits the environment but not the parent's `sys.path`
edits. `register()` exports the directory itself, so this works from a script, a notebook or
`-m`; the failure it prevents surfaces as `ModuleNotFoundError` from inside vLLM's registry,
long after the engine started.

**The HF reference needs the container; vLLM does not.** EuroVL's HF model imports the in-repo
MoonViT, which hard-requires Flash Attention 2 — only the apptainer image has it. vLLM brings its
own tower, so serving runs fine in `envs/bench` without FA2. This is why the parity legs are
dumped to JSON and compared offline instead of running in one process.

## Nothing is vendored

`utils.py` imports only `math`/`random`, and `rope.py` / `euro_vl_processor.py` add only numpy,
torch and transformers. So `_repo.py` loads the repository's own modules **by path** and registers
them under their canonical names, rather than copying them here. A copied `get_rope_index` or
visual-token count would pass parity on the day it was copied and drift silently afterwards —
the one bug class a parity test cannot catch. `moonvit.modeling_moonvit` is deliberately *not*
loaded (vLLM supplies the tower, and skipping it avoids the FA2 requirement above).

The placeholder count comes from `compute_moonvit_visual_tokens` for the same reason: it must
equal the projected feature count exactly or the scatter misaligns, so there is one
implementation, not two.

## Multi-image: grid order is load-bearing

`get_rope_index` consumes `image_grid_thw` **positionally**, so the grids must arrive in prompt
order. `get_mrope_input_positions` therefore sorts `mm_features` by `mm_position.offset` before
collecting them — vLLM does not promise that order, and Qwen3-VL's own implementation sorts for
the same reason.

Measured on two images with deliberately different grids (`(1,4,4)` and `(1,12,8)`):

```
correct order  delta = -20
swapped order  delta = -20        <- identical
positions identical under swap?  False  (29 of 36 token positions differ)
```

Two consequences:

* Swapping grids corrupts most of the sequence's positions while leaving the text fluent, so this
  is a silent-wrong bug, not a crash.
* **`mrope_position_delta` cannot detect it** — the maximum position is unchanged, so the delta is
  identical for both orderings. Any check that only compares the delta will pass a broken engine.

A multi-image parity case must therefore compare real outputs (prompt token stream, first-token
logprobs, decoded tokens), and must use images of **different** sizes: with two equally-sized
images a grid swap is a no-op and the test proves nothing.

## Video: native, as trained

The plugin serves a `video` modality (one clip per prompt) that reproduces the training input
exactly, rather than sending frames as images:

- **Request.** `multi_modal_data={"video": (frames, {"timestamps": [...]})}`, with `frames` a
  `[T, H, W, 3]` uint8 array and one timestamp in seconds per frame. Timestamps are required,
  because they are part of the prompt.
- **Sampling.** The frames must come from the training sampler, `video_policy.decode_clip`
  (`MoonViTVideoProcessor.decode_video_bytes`: fps 1, 2–64 frames, uniform target times). Use a
  processor built with `training_video_policy(config)`.
  - The policy restates the recipe constants that are not in `config.json`:
    - `seq_length=8192` for the pixel budget;
    - for a CornerAttentionPool arm, the 378 px frame floor and the 64-frame cap.
  - The plugin builds its own processor with the same policy.
- **Prompt.** The template's `<|vision_start|><video><|vision_end|>` block becomes, per frame,
  `<{t:.1f} seconds><|vision_start|><video>*N<|vision_end|>`. This is the same string
  `EuroVLProcessor` builds for training. Only the `<video>` tokens receive embeddings.
- **Encoding.**
  - The repository's `encode_video_frames` does the encoding: the stock 2x2 merge, or, when
    `config.json` sets `video_pool`, CornerAttentionPool over raw patches. The pool uses the
    export's `video_pool.*` weights; a pooled config whose export lacks them refuses to load.
  - M-RoPE uses `video_spatial_merge_size` (3 for the pool); video `t_index` stays 0.
- **lmms-eval.** Use `--model eurovl_video` (`evals/vision/eurovl_lmms/`), which this package
  registers as a `lmms_eval.models` entry point. It decodes every clip with `decode_clip` and
  refuses frame-policy arguments (`fps`, `nframes`, ...). `--model vllm` keeps the
  frames-as-images path the dashboard history uses.

Tests:
- `video_prompt_parity.py` (CPU) checks that ids, `video_grid_thw` and the bf16
  `pixel_values_videos` are identical to the repo processor's, clip by clip. Run it on BOTH
  backbones: until 2026-10-26 it had only been run on Qwen3. On EuroLLM it failed at the first
  timestamp's `<`, which `get_video_prompt_ids` tokenized on its own as `▁<` (4594) instead of the
  in-prompt `<` (120155). It now tokenizes the block after a `\n` and strips the newline's ids;
  4 clips pass on Qwen3, EuroLLM, CAP-T and CAP-eq exports.
- `dump_hf_topk.py --video` and `smoke_generate.py --video` extend the B→C link below to video.
  Each writes one `<clip>.json` per clip into a directory.

## Multi-step decode: judge by WHEN it diverges, not whether

Two engines decoding greedily in bf16 will not produce identical streams forever. Once two
logits are near-tied, the argmax flips and the sequences never re-converge — so "identical for
128 steps" is not an achievable bar, and a gate demanding it fails every correct engine.

Measured, same prompt and image, 128 greedy steps against the HF export:

| engine | first divergence | mean \|Δlogprob\| |
|---|---|---|
| EuroLLM, interleaved (right) | step 75 | 0.073 |
| Qwen3, interleaved (right) | step 67 | 0.072 |
| EuroLLM two-image (right) | step 60 | 0.066 |
| EuroLLM, **chunked (wrong)** | **step 6** | 0.491 |

At EuroLLM's step 75 the flip is `left` -> `right` inside a repetitive caption — two near-tied
tokens, with identical text either side. A position bug instead derails within a few steps. So
the gate is a *minimum* divergence step (default 30: 5x above the control, 2x below the worst
correct case), not exact agreement.

Note the prompt-vs-continuation trap: `hf_cached_decode` returns prompt + continuation while
vLLM reports only the continuation. Comparing them raw lines HF's prompt up against vLLM's
output and reports divergence at step 0 for a perfectly good engine. Both the dumper and the
comparator now normalise this.

## Parity chain

Each link isolates a different failure class. Run them in order; a later link is meaningless if
an earlier one is red.

| Link | Catches | How |
|---|---|---|
| A→B Megatron ↔ HF export | export weight mapping, config translation, vocab trim | `sanity_check/parity_check.py` |
| B→C HF ↔ vLLM, first-step top-k | plugin weights, projector, tower wiring, **interleaved vs chunked M-RoPE** | `dump_hf_topk.py` + `smoke_generate.py --dump_topk` → `compare_topk.py` |
| C1→C2 engine decode | paged attention, KV cache, `mrope_position_delta` | not yet built |

`compare_topk.py` checks the prompt token streams first and treats a mismatch as fatal: if the
legs expanded `<image>` differently they never answered the same question, and that is the
failure most easily mistaken for small numerical noise.

### The gate was chosen by experiment

Serving the same checkpoint with `mrope_interleaved: false` — the exact trap the assemble step
guards against — gives a **negative control**, and it is worth keeping around, because the first
version of this gate passed it:

| metric | EuroLLM right→wrong | Qwen3 right→wrong | discriminates? |
|---|---|---|---|
| top-1 token | 1918 → 1918 | 785 → 785 | no |
| top-5 ordering | identical → identical | identical → identical | no |
| shared in top-20 | 19/20 → 14/20 | 19/20 → **18/20** | weak — see below |
| mean \|Δlogprob\| | 0.073 → 0.491 | 0.072 → 0.478 | **yes, ~6.6×** |
| greedy divergence | — → decode step 6 | — | yes |

Only mean \|Δlogprob\| is load-bearing. The broken Qwen3 engine still scored 18/20 shared
tokens against 19/20 for a correct one, so a shared-top-k gate would have passed it, and
tightening the threshold to 19 would leave no margin against the correct case.

The intuition that wrong M-RoPE reorders the ranking is simply false for this prompt: the first
generated token is dominant enough that a position-encoding error cannot dislodge it, and both
settings emit fluent captions that differ only in content ("a red roof" vs "a neutral gray
background"). So the gate is the distributional metrics, with thresholds in the measured gap;
ordering is reported but never relied on.

Re-run the control after changing anything in the vision or position path:

```bash
compare_topk.py --hf <hf>.json --vllm <chunked-control>.json   # must exit 1
```

Calibrated on one prompt, these thresholds are a tripwire, not a proof. The unambiguous test is
greedy-sequence agreement over many decode steps, which needs the HF KV-cached loop (C1→C2).

Note that A→B logits must be compared *after* trimming Megatron's vocab padding: that checkpoint
pads to 128128 (the old derived rule) rather than the pinned 128512, so the raw shapes disagree.
