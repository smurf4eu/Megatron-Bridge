# EuroVL eval dashboard — decisions and traps

Companion to `skills/eval-dashboard/SKILL.md`. This file is the *why*; the skill is the *how*.

## Shape

Published Artifact (React 18 + Recharts from cdnjs, one HTML page) + JSON data files served beside it.
Overview (category heatmap + per-checkpoint trend) → category → benchmark → paired trace viewer.
Model and checkpoint are top-level selectors. "Best model" is computed per benchmark across whatever
is in `index.json`, the Qwen3-VL-2B reference included.

## Why a manifest instead of parsing run names

Run tags have changed shape three times (`eurovl_sft500_*`, `sft1500_vision_vision_*`, `tower2b_*`).
A dashboard that quietly attributes a run to the wrong checkpoint is worse than one that refuses to
build, so `runs.yaml` maps globs → (model, checkpoint) explicitly and the exporter fails on a glob
that matches nothing.

## Traces are PAIRED, not sampled

2.8 GB of `*_samples_*.jsonl` across 1,994 files cannot ship. The export joins the selected model and
the category's best model on `doc_id` and keeps ~60 docs per benchmark in four buckets, weighted
toward *best right / current wrong*. A uniform random sample would mostly show agreement and answer
nothing; the whole point of the view is "where is this model losing, and what does the winner say".

**2026-10-15: the paired side is Qwen3-VL-2B, not the best model.** "Best" swung between Molmo2-4B
(a 4B model the page hides anyway), TowerVision and older EuroVL checkpoints, so 177 of 402 EuroVL
traces answered a different question per benchmark. `select_comparison(..., preferred=<reference id>)`
now pins the VL reference wherever it scored the benchmark, text included; "best" remains only for the
reference's own traces. The bucket ids keep their `best_*` names; the page labels them with the model.

## doc_ids must come from a FULL run, never a `_sub<N>` one

A subsampled run renumbers its documents from 0 over its own subsample, so `doc_id` 0 there is
document 19 of the real split. Verified: for `mmstar`, doc_id -> dataset row agrees on **1500/1500**
docs of a full run and **0/100** of a `sub100` run, and the disagreement reproduces exactly from
`lmms_eval_subsample._indices("mmstar", 1500, 100, 1234)[:3] == [19, 30, 43]`. Traces and thumbnails
are therefore built only from full runs (which is also the only kind `fill_results_sheet.py` accepts).

## Group benchmarks are not leaf tasks

Three `runs.yaml` keys are groups and must be expanded before anything that indexes by `doc_id`,
because each leaf restarts `doc_id` at 0 and a group-level id is ambiguous:

| manifest key | leaf tasks |
|---|---|
| `blink` | `blink_counting`, `blink_jigsaw`, … (14 subtasks) |
| `ALM-Bench EU-24` | `alm_bench_<lang>` (24) |
| `ViMUL EU-5` | `vimulmcq_<lang>_test` (5) |

`site_thumbs.build_thumbs` refuses a group name outright rather than guessing.

## Thumbnails need the dataset, not the sample file

Only some tasks store any image reference: `mmstar` and `alm_bench_*` carry `input_media`
(a path and a URL respectively); `ocrbench`, `docvqa_val` and most others carry **nothing**.
So the exporter has to re-open each task's dataset and call its `doc_to_visual(doc)` to recover the
image by `doc_id`, then downscale to WebP. Budget ~50 MB (measured: ~15 KB/thumb, 60 docs x 53 leaf tasks) and a slow first build (~9 s for
the first task in a process, then under 2 s each). Login node only — the HF caches are there and
compute nodes have no internet. **All 13 tracked benchmarks are recoverable**, video included:
ViMUL clips are on disk and a middle frame is extracted with PyAV (`decord` is not installed).
Multi-image docs become one horizontal strip at `<doc_id>.webp`, capped at 4 panels.

## Two ways a benchmark can be absent, and they are not the same

`not run` means the exporter has no score for that checkpoint: it is left out of every count,
document total and mean, and is never drawn as 0. `no reference` means the checkpoint scored it but
the reference model never did (embspatial was the case until 2026-10-13, when the reference run turned out to exist under `qwen3vl_2b_embodied_short_*`), so there is no % of reference — it still counts as a
scored benchmark and its documents still count; only the mean skips it, with the row saying how many
of the scored benchmarks the mean actually covers. Collapsing the two hides a real result behind a
"not run" chip, which an earlier version of the page did.

## `n_docs` and `modality`

`index.json` carries a document count per benchmark, counted by the exporter from the stored
`*_samples_<task>.jsonl` line counts of the run dirs it already resolves (summed over the leaf tasks
of a group like `ALM-Bench EU-24`, newest dir per task, largest count across checkpoints). It is what
"samples per category" on the page adds up. `modality` (image / multi_image / video) is a coarser cut
than `category` and lives beside it in `runs.yaml`; the trend view sections by modality, the
checkpoint panel groups by category. An export written before either field existed still renders —
documents read "—" and unlabelled benchmarks fall into one "unlabelled" group.

## Reference values that must stay pinned

Two baseline numbers exist twice on disk under different settings. `runs.yaml` pins both:

- **MathVista 62.7**, not 65.4 — the 65.4 run used a sampling config; our SFT runs are greedy.
- **ViMUL 52.8**, not 54.4 — 52.8 is the `max_frame_num=16` matched control. The SFT runs are
  frame-capped because EuroVL's context cannot hold an uncapped clip, so only the control compares.
  The cap itself costs the reference only 1.6 points, measured, not assumed.

## Metric keys are not uniform, and guessing has already cost us

Every benchmark writes a different key, several write more than one, and two traps have already bitten:

- `startswith("alm_bench_acc")` also matches `alm_bench_acc_stderr` and silently reports 100x the
  standard error (a 54.7 once came out as 6.8). Match the exact key.
- `ocrbench_accuracy` is a **dict** per doc, so a truthiness test counts every document as correct.

`runs.yaml` therefore names the metric per benchmark rather than scanning for a plausible float.

## Three benchmarks are re-scored from stored samples, under a new task name

The generations are the stored ones; only the extractor changed. Each re-scorer first re-applies the stock
scorer and refuses a file whose stored per-doc scores it does not reproduce.

- **`gsm8k_digit`** (`evals/common/rescore_gsm8k_digit.py`): stock `flexible-extract` takes the last match of
  `(-?[$0-9.,]{2,})|(-?[0-9]+)`, which matches the LaTeX delimiter `$$`. Qwen3 replies ending
  `\boxed{109}\n$$` scored 0: it0 72.6 → 74.7, Qwen3-VL-2B LM 74.5 → 78.9, EuroVL unchanged. Files sit beside
  each `samples_gsm8k_*` as `samples_gsm8k_digit_*` / `results_gsm8k_digit_*`.
- **`pope_local`** (`evals/common/rescore_pope_local.py`, task `evals/vision/tasks/pope_local/`): upstream
  needs the exact string "yes"/"no", so EuroVL's "No." scored wrong (50.5 instead of 88.4 at it15000). First
  word instead. Written to separate `catfill_<ckpt>_poperescore_vision_*` dirs.
- **`mmvu_mcq_strict`** (`evals/common/rescore_mmvu_strict.py`, task `evals/vision/tasks/mmvu_mcq_strict/`,
  2026-10-16): upstream's MMVU rule scorer credits the gold letter appearing *anywhere* in the response — an
  upper-cased substring test plus one shared key word — so "E: …urban public transportation…" scores correct
  for gold B. Qwen3-VL-2B answers "X: option text" and read 60.5 instead of 56.3 (26 wrong answers credited).
  Strict = the A–E letter the response opens with ("Answer: X", "(X)", "The answer is X" allowed in front).
  EuroVL from it5500 on answers a bare letter and is unchanged (it18615 49.6, soup@8192 51.0); the early
  checkpoints were inflated too (it500 48.2 → 36.6, it1500 53.4 → 45.3), so the old curve's it1500 peak was the
  scorer; strict MMVU rises monotonically to a plateau from it5500. Strict never credits a response stock rejected. Written to separate
  `eurovl-qwen3__<run>__it<N>__mmvustrict_vision_*` (auto-discovered) and `catfill_qwen3vl_2b_mmvustrict_vision_*`
  dirs.

## Re-scores the exporter applies itself: `rescore:` and `clean:` (2026-11-08, recovery list R1)

Unlike the three above, these need no separate result dir. `build_site_data.py` re-reads each checkpoint's stored
samples through `evals/common/robust_mcq.py`, so every model, every checkpoint and every future run gets them. The
results are cached in `data/.cache/rescores.json` on the sample files' fingerprints plus the re-scorer's source.

- **`rescore: robust_mcq`**: AI2D, MMStar, MMMU val, MMMU-Pro, BLINK (`leaf_expect: 14`), VisualPuzzles,
  MUIRBench. One final-answer extractor for every model (the last explicit marker, a bare final letter, option
  text). The stock scorers reproduce their stored per-doc scores, but they miss "Final Answer: **J**" or a bare
  "B" after reasoning, and the MMMU/VisualPuzzles parsers credit truncated loops through `random.choice`.
  EuroVL answers with one token and does not move. Qwen3.5-2B MMMU-Pro goes 31.7 → 36.2 and its MUIR 34.1 → 52.0.
  Qwen3-VL-2B VisualPuzzles goes 30.1 → 23.8 (random credits removed).
- **`rescore: task_mean`**: VLMs Are Blind as the mean of its 9 task accuracies, which is the paper's metric. The
  item mean is 45% Line Plot Intersections, where EuroVL scores ~99. WOMBAT 28546: 76.7 → 53.7.
- **`clean: {matched_docs, benchmark}`**: AI2D, MMStar, ChartQA, MTVQA. This is the score on items NOT found in the
  SFT data, from `contamination_matched_docs.json` (gap_analysis round3/revision2/contamination: question-text,
  question+answer or pixel-confirmed image matches; doc_ids are strings). It uses the counted score's per-doc
  scorer and aggregation.
- The stock number and the clean number are display-only **companions** (`companion_scores[key][id]`; ids
  `official` for CC-OCR's 13-subset score, `stock`, `clean`) and are never averaged.
- **Aggregation must match the stock scorer.** MMStar's stock score is the mean of its l2-category means, not
  the item mean (WOMBAT 28546: 54.52 vs 52.93). MMMU judges open questions with upstream's normalising
  `eval_open`. The exporter warns whenever the per-doc stored mean differs from the stock aggregate by > 0.1,
  and a clean build has zero such warnings. A pinned reference value is ignored for a re-scored benchmark.

## Caveated benchmarks stay on the page, flagged

Contaminated or in-domain benchmarks are kept and flagged (`caveat:` in `runs.yaml`) rather than removed, so
their trends stay visible: RefCOCO (contaminated: 4,475/8,964 testA/B targets are training targets, plus the
non-square grounding bug) and InfoVQA/ChartQA/MTVQA (in-domain). Video carries a
`harness` caveat: every video run so far, EuroVL's and Qwen's, went through lmms-eval without `is_qwen3_vl=True`,
so no frame had its `<t seconds>` marker. Drop that caveat once video is re-run with timestamps on.

**2026-10-14:** MVBench now scores the mean of its 15 clean subtasks for every model (the 5 CLEVRER subtasks are
excluded because `zechen_clevrer_en/_multilingual` train on CLEVRER's validation split), and RefCOCO's label carries
"contaminated" beside its existing caveat. The training data was kept; only the reporting changed.

## Benchmarks deliberately excluded

- **OCRBench must never be subsampled OR `--limit`ed** — its aggregator ends `return Final_score / 1000`, a constant
  denominator, so an n-doc run reports n/1000 of the true score with nothing marking it wrong.
- **RefSpatial** — the metric averages hit-rate over *every* predicted point and this model emits
  dozens per question, so it is not comparable across checkpoints.
- **MathVision, VisuLogic, VisualPuzzles, ZeroBench-sub** — 16k-token generations, at chance, and the
  reference model itself fails to converge on them. Worst signal per GPU-hour in the suite.

## Known gaps in coverage (as of 2026-10-12; categories were split into a domain → category taxonomy on 2026-10-13 and two agents are filling the thin ones — see `runs.yaml` `taxonomy:`)

Covered: document, general VQA, STEM, embodied, multi-image, video, grounding (counting only), and
four of the five text categories (knowledge, instruction following, math, coding -- see the text
section below). Missing: **alignment** (HallusionBench needs a VLMEvalKit wrapper — lmms-eval's version
is GPT-judged with no fallback), **multi-modal agent**, **multi-modal coding**, and **text: multilingual**
(MMLU-ProX / MMMLU have reference runs but no EuroVL run yet).
Grounding is nominally covered but only by CountBench; RefCOCO and ODinW-13 have never completed on
any EuroVL checkpoint.

## Sharding a GROUP task gives one GPU the whole benchmark

`--limit`/`--offset` are applied **per leaf task** (`api/task.py:build_all_requests`), not across a
group. `SHARD_TASK=mvbench SHARD_DOCS=4000` therefore handed GPU 0 all 200 docs of all 20 subtasks (the
full 4000) and left GPUs 1-3 with `task.build_requests() did not find any docs!` after 30 s. The job
still reports RUNNING on 4 GPUs with a healthy progress bar on GPU 0, so it looks fine until it times
out. Split a group by **subtask** with `GROUPS_SPEC="t1,t2;t3,t4;..."`; `run_lmms_eval.sh` now refuses a
`SHARD_TASK` whose yaml carries a top-level `group:` key, and refuses a `MODEL` dir that does not exist.

## TowerVision-2B cannot be video-evaluated, and it will not tell you

Its `config.json` is `llava_next` with an `image_token_index` and a `LlavaNextImageProcessor`; there is
no video token (`<video>` tokenizes as `<`, `video`, `>`). `LlavaNextProcessor(videos=..., text=...)`
does **not** raise -- it returns `input_ids` + `attention_mask` and **no `pixel_values`**. A video run
would complete text-only and report a plausible number. MMVU / MVBench / ViMUL are therefore recorded as
*not supported by the checkpoint*, which is not the same as *not run*.

## Recharts' UMD build needs prop-types on the page

`Recharts.min.js` from cdnjs is built with **three** externals, not two: its factory is invoked as
`e(window.React, window.PropTypes, window.ReactDOM)`. With only React and ReactDOM loaded it throws
`Cannot read properties of undefined (reading 'oneOfType')` while building its `propTypes` tables,
`window.Recharts` is never assigned, and every Recharts chart on the page quietly disappears —
there is no console error the viewer sees and the rest of the page renders normally. This is what
made the mean-trend chart look like a data bug for a whole revision; the hand-rolled SVG sparklines
kept working, which hid it further. `prop-types/15.8.1` is therefore loaded **before** Recharts, and
the jsdom harness asserts both the script order and that the real bundles, evaluated in that order,
define the global.

## Text benchmarks come from lm-eval, which spells everything differently

The text track (`evals/text`, lm-eval + vLLM on the language model extracted from each checkpoint)
lands in the same results root but in lm-eval's own layout, and three things in the exporter assumed
lmms-eval's:

- **File names are reversed.** lmms-eval writes `<ts>_results.json` and `<ts>_samples_<task>.jsonl`;
  lm-eval writes `results_<ISO ts>.json` and `samples_<task>_<ISO ts>.jsonl`. The first glob matched
  nothing, so a text run dir in the manifest silently scored as "not run". `build_site_data.sample_files`
  / `sample_task_name` know both spellings and nothing else may spell them.
- **One row per (document, filter).** GSM8K's sample file holds every document twice, `strict-match`
  and `flexible-extract`, and the trace loader keeps the last `doc_id` read — so without a pin it
  paired on whichever filter sorts last. A manifest metric written as `exact_match,flexible-extract`
  pins the results key AND filters the rows; the loader raises if the pinned filter is not in the file.
- **MMLU is 57 leaf tasks, MMLU-Pro 14**, each restarting `doc_id` at 0 (the group trap again). The
  score is lm-eval's own size-weighted group entry; `leaf_pattern: '^mmlu_(?!pro(_|$))'` tells the
  doc-count and trace stages which sample files are its documents, because the `mmlu_` prefix would
  also swallow all of `mmlu_pro_*`.
- **Loglikelihood tasks have no text response.** MMLU/GPQA store `[[logprob, is_greedy], ...]` (as
  strings) and a choice index as `target`. Traces render the argmax as a letter so the pairing reads as
  "C vs A", not a logprob table.
- **No thumbnails.** The thumb stage feeds every leaf task to the lmms-eval TaskManager, which has
  never heard of `ifeval`; benchmarks with `modality: text` skip it and get an explicit `null`, and the
  page drops the image column for a trace whose `modality` is `text`.

The text reference is Qwen3-VL-2B's **extracted** language model (text-only input makes M-RoPE
identical to 1D RoPE, so it computes exactly what the VLM does), not a different model — `% of
reference` therefore means the same thing on a text row as on a vision row. The Qwen3-1.7B backbone
is a second, non-reference line, because it is the only one that can answer "did multimodal SFT
damage the LLM".

## Publishing: thumbnails are INLINED, because of a hard file cap

> **Superseded 2026-10-28/30.** Traces are now bundled per checkpoint (`bundle_traces.py`: `tb/` + `th/`,
> each thumbnail stored once) and `evals/site/refresh.sh` runs the whole refresh; see DATA-LAYOUT.md
> section 4. The section below is kept for why inlining exists at all.

An Artifact version holds at most 511 files; the full export is 2901 thumbs + 61 traces + the page
= 2964. So the publish step base64-inlines each doc's WebP into its trace JSON as a `data:` URI.
A drill-down then fetches ~0.5 MB instead of 42 KB plus lazy images, and every file stays well under
the 16 MB per-file limit. `index.html`'s `thumbUrl()` passes a `data:` URI through unprefixed.

Run it with **`evals/common/inline_thumbs.py`** (it was done by hand once; it is a script now):

```bash
# the exporter writes UN-inlined traces to data/traces/ -- rotate them, then inline
mv evals/site/data/traces evals/site/data/traces_raw
$R/eurovl/envs/bench/bin/python evals/common/inline_thumbs.py
```

`data/traces_raw/` is the un-inlined input, `data/traces/` is what gets published. Re-running is
safe: an already-inlined `data:` URI is left alone, and a thumb the exporter never recovered becomes
an explicit `null` rather than a path that is certain to 404.

**A publish caps at 64 MB and 255 files**, and the inlined set passed that: 97 traces = 68.4 MB, so
it now goes up in several publishes to the same URL. Files left out of a publish are KEPT, so the
batches are additive — split by cumulative size (~30 MB each) and publish them back to back. The
per-*version* ceilings are higher (511 files, 256 MB), so only the per-publish limit forces this.

Published at the URL in `ARTIFACT_URL`. **Republish to that URL** — a publish without it creates a
second dashboard that nobody has bookmarked.
