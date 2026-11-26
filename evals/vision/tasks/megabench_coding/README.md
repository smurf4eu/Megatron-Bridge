# MEGA-Bench Coding (core, rule-based)

The 29 MEGA-Bench **core** tasks under the `Coding` taxonomy root: 420 docs, images only, every metric rule-based
(exact / set / LaTeX-expression match, phrase match, program execution). `table2latex_complex` and
`visualization_with_code` are open-set only (judge-scored) and are not included.

| task | docs |
|---|---|
| `megabench_coding_core` | 420 (29 tasks) |
| `megabench_coding_core_dryrun` | 58 (first 2 docs per task) |

Differences from upstream `megabench_core`:
- offline: reads a local copy of the `core` parquet; media under `$HF_HOME/megabench_data/data/Coding/` (extracted
  from the dataset's `data.zip`, Coding folder only);
- images are placed at their `<image>` markers (task description, few-shot example, query). Upstream lmms-eval puts
  every image first and leaves literal `<image>` strings in the text.

## Contamination (checked 2026-10-17)

`latex_complex_formula_convertion`: **12 of 17 test items are in the SFT mixture** (`image/ocr/latexformulas`): 10 with
the gold LaTeX verbatim, 2 more by image hash with notation-only differences. Exclude it from reported scores.
Other tasks: no query-image matches (dHash ≤ 7) in 2.36M images from the code / formula / table shards
(`mmcode`, `plot2code`, `webmmu`, `datik`, `datikz_union`, `chartmimic`, `latexformulas`, `latex_handwritten`,
`SynthCodeNet`, `SynthFormulaNet`, `bigdocs_pubtables_1m`, `nemo_fintabnet_nothink`, `fv_cosyn_table`), and the
`ocr_math_*` gold LaTeX is absent from the formula shards' text. Not scanned (size): `chartnet_code`,
`chartmoe_chart2code`, `web2code_new`, `webcode2m_new`, `websight_new` — relevant only to
`webpage_code_understanding` (9) and `code_visualization_output_understanding` (10).
Work files: `/e/scratch/e-ext-2025e01-100/viveiros1/megabench_coding/` (`hits.json`, `latex_text_hits.json`).

## Scoring (two-stage, login node, no GPU)

Generation writes `gpu*/submissions/megabench_all_query_responses_*.json`. Score it with MEGA-Bench's evaluator:

```bash
W=/e/scratch/e-ext-2025e01-100/viveiros1/megabench_coding
PYTHONPATH=$W/scorer_extra HF_HOME=/e/scratch/e-ext-2025e01-100/eurovl/hf_cache \
  /e/scratch/e-ext-2025e01-100/eurovl/envs/bench/bin/python -W ignore $W/score_submission.py SUBMISSION.json OUT_DIR \
  --exclude latex_complex_formula_convertion [--allow-exec]
cd /e/scratch/e-ext-2025e01-100/eurovl/third_party/lmms-eval/lmms_eval/tasks/megabench/breakdown && \
  PYTHONPATH=$W/scorer_extra /e/scratch/e-ext-2025e01-100/eurovl/envs/bench/bin/python derive_breakdown_results.py --input_dir OUT_DIR
```

`scorer_extra` holds the scorer's packages missing from the bench env (geopy, pronouncing, unidecode,
requests_cache, matplotlib); the bench env itself is unchanged.

**`--allow-exec`**: 8 tasks (130 docs: `code_programming_*`, `code_translation_*`) use `program_judge`, which
`exec()`s the model's Python in a forked process with a 2 s timeout, unsandboxed. Without the flag they are held out.

## Response format

The prompt asks for reasoning followed by `Answer: …`; the parser reads what follows `Answer:`. In the dry run 13/58
EuroVL it18615 responses had no `Answer:` line (task restated, or a sentence repeated until the token cap) and score 0.

## Results (2026-10-18, jobs 2382545 / 2382546, scored with `--allow-exec`)

Macro mean over tasks, %. Headline excludes the contaminated `latex_complex_formula_convertion` (both models 0.0 on it).

| | EuroVL it18615 | Qwen3-VL-2B |
|---|---|---|
| **28 clean tasks** | **9.2** | **19.4** |
| 20 non-execution tasks | 12.9 | 25.2 |
| 8 code-execution tasks | 0.0 | 4.9 |

Largest gaps: table OCR to csv/html/latex/markdown (EuroVL 0–7 vs Qwen 43–50), `stackoverflow_debug_QA` 31 vs 60,
`code_match_problem` 0 vs 36, `code_programming_test_easy` 0 vs 21. EuroVL ahead: `symbolic_graphics_programs_cad`
21 vs 0, `code_solution_compare` 29 vs 21. Response shape: 345/420 EuroVL and 303/420 Qwen responses contain
`Answer:`; 39 EuroVL / 58 Qwen responses exceed 2,500 words (repetition or long reasoning). n = 9–24 per task, so
per-task differences under ~25 pts are noise. Run dirs: `results/megabench_coding_{sft18615,q3vl2b}_vision_20261017_2331`;
scores: `/e/scratch/e-ext-2025e01-100/viveiros1/megabench_coding/scores/`.
