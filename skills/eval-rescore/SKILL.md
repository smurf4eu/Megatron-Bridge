---
name: eval-rescore
description: Re-score stored EuroVL eval outputs without a GPU when a stock scorer misreads valid answers, and merge or convert runs into the form the dashboard reads (GSM8K digit, POPE first word, MMVU strict, CC-OCR without Chinese, Kaleidoscope and MMLU-ProX lenient, VLMEvalKit and MEGA-Bench conversion, OCRBench v2 shard merge). Use whenever a score looks wrong because of answer format, a suite just finished and needs its post-processing, a doc-sharded run must be merged, or someone asks "re-score", "why is POPE 50", "the extractor missed it", "derived dir", even if they do not name the script.
---

# Re-scoring and merging EuroVL eval results

Every script reads the stored `samples_*.jsonl` of a finished run and writes a **new derived dir**. Never edit or
delete the source run dir, which may be someone else's. Run on a login node with the `bench` env:

```bash
R=/e/scratch/e-ext-2025e01-100/eurovl; PY=$R/envs/bench/bin/python
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HOME=$R/hf_cache NLTK_DATA=$R/nltk_data
```

**The rule that keeps re-scores honest.** First re-apply the stock scorer to the stored responses and require it to
reproduce every stored per-doc score. Only then apply the fixed extractor and report how many docs changed. The
scripts below do this and refuse (or skip the file) when the stock score does not reproduce.

## Catalog (scripts in `evals/common/`)

| Problem | Script | Output |
|---|---|---|
| GSM8K: stock `flexible-extract` reads `$$` or `\boxed{}` debris as the answer | `rescore_gsm8k_digit.py <samples_gsm8k_*.jsonl>` | `results_gsm8k_digit_*.json` next to the samples |
| POPE: stock needs the exact word "yes"/"no", so "No." is wrong | `rescore_pope_local.py` | `<tag>_poperescore_vision` |
| MMVU: score the first letter | `rescore_mmvu_strict.py` | `<tag>_mmvustrict_rescore_vision` |
| CC-OCR: keep the 8 English subsets only | `rescore_cc_ocr_nozh.py` | `<tag>_ccocrnozh_vision` |
| Kaleidoscope: lenient letter extraction + the shuffled German set | `rescore_kaleidoscope_lenient.py PARQUET "SAMPLES[,DE_SAMPLES]" OUT` | `<tag>_kaleidolenientde_vision` |
| MMLU-ProX: lenient letter extraction (v2: also `\boxed{X}`, a closing "X." line after an answer word, a closing line equal to option X) | `rescore_mmlu_prox_lenient.py RUN_DIR[,DE_RERUN_DIR] OUT_DIR` (per language the last dir wins) | `<tag>_mmluproxlenv2_text` (v1: `_mmluproxrescore_text`) |
| VLMEvalKit output → results JSON | `vlmevalkit_to_results_json.py --work-dir gpuN --out gpuN/vlmevalkit_results.json` | inside the run |
| MEGA-Bench Coding two-stage scores → results JSON | `megabench_to_results_json.py` | `megabench_coding_<tag>_vision_*` |
| OCRBench v2 doc shards (+ text spotting re-score) | `merge_ocrbench_v2_shards.py RUN_DIR [RUN_DIR …] OUT_DIR` | `<tag>_ocrv2en_merged_vision` |

The Kaleidoscope parquet is under `$R/hf_cache/hub/datasets--CohereLabs--kaleidoscope/snapshots/*/data/`.

`/e/scratch/e-ext-2025e01-100/viveiros1/quokka_eval/rescore_all.sh <tag> …` runs the standard batch for a finished
checkpoint suite (POPE, MMVU, GSM8K, CC-OCR, MEGA-Bench, VLMEvalKit). It is idempotent: an output that exists is skipped.

## Re-scores done inside the dashboard exporter

MCQ benchmarks where references reason (AI2D, MMStar, MMMU, MMMU-Pro, BLINK, VisualPuzzles, MUIRBench) are re-scored by
`evals/common/build_site_data.py` itself with one robust final-answer extractor (`rescore: robust_mcq` in
`evals/site/runs.yaml`, code in `evals/common/robust_mcq.py`). It also matches stock aggregation: MMStar is a mean of
category means, and MMMU open questions use `eval_open`. VLMs Are Blind uses the per-task mean (`rescore: task_mean`).
The EU-multilingual fixes (A3, 2026-11-12) are exporter modes too, code in `evals/common/multiling_rescore.py`:
`mgsm_numfmt` (final stated answer with number formats normalised: "57 500 $", "16,00 $", "$16.00"),
`mtvqa_quotes` (curly = straight quotes and apostrophes; accents NOT folded) and `item_drop`. The latter two that drop
items read `evals/site/benchmark_item_defects.json` (leaf task -> doc ids, each with its reason). Each mode re-applies
the stock scorer first; a stock score that does not reproduce is a `--check` problem, not a silent fallback.
Nothing to run by hand.

## Merging doc-sharded runs

A run split with `SHARD_TASK` has four `results.json` files, each aggregating only its own docs, and the exporter does
not merge them. A score is never the mean of shard scores. Use a merge script that recomputes the aggregate over all
per-doc scores with the benchmark's own formula, as `merge_ocrbench_v2_shards.py` does. It also re-scores the 200
text-spotting docs (they scored 0 before `Polygon` was installed) and verifies 200 random others reproduce.

## After a re-score

- Report the before/after score and the number of changed docs.
- Name the derived dir after the source tag, so the dashboard's globs can pick it up (`priority_globs` makes it win
  over the raw run). Only the dashboard owner edits `evals/site/runs.yaml`; send them the dir name.
- A re-score cannot fix a generation problem. MGSM replies cut to `**` by a stop string, or answers truncated at the
  token cap, need a rerun with different settings.
