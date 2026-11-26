# EuroVL evals: where results, traces and scores live, and how they reach the dashboard

This file covers the *what* and *where*. `NOTES.md` covers the *why*, and `skills/eval-dashboard/SKILL.md`
covers the *how*. `skills/eval-review/SKILL.md` lists what to check before trusting a number.

```
 Slurm eval job ──► results root (raw, never edited) ──► runs.yaml (which dir = which model@iter, which metric)
                                                              │
                         build_site_data.py (login node) ◄────┘
                              │  index.json      scores, %-of-reference, taxonomy
                              │  traces/*.json   ~60 paired docs per (model, checkpoint, benchmark)
                              │  reasoning.json  reasoning-vs-answer stats over EVERY response
                              │  thumbs/         WebP per doc, recovered from the HF datasets
                              ▼
                         bundle_traces.py ──► tb/ (traces per checkpoint) + th/ (thumbnails per benchmark)
                              ▼
                         stage_publish.py ──► only the changed files, in batches ──► Artifact publish (same URL)
                         (all of it: evals/site/refresh.sh, section 4)
```

## 1. Raw results (source of truth)

Root: `/e/scratch/e-ext-2025e01-100/eurovl/results/` (exporter override: `EVALS_RESULTS_ROOT`).

One directory per eval job. The runner names it:

```
<TAG>_<mode>_<YYYYmmdd>_<HHMM>[_limit<N>|_sub<N>][_nochat]
   mode = vision (run_lmms_eval.sh) | text (run_lm_eval.sh) | vlmevalkit (run_vlmevalkit.sh)
```

New runs use `TAG=<family>__<run>__it<iteration>__<suite>`, with double underscores between fields, for example
`eurovl-qwen3__sft-full-mix-soup-res8192__it18615__doc`. A run with `discover: auto` in `runs.yaml` then
needs no manifest edit. Older runs (`sft500_doc_*`, `qwen3vl_2b_*`, …) are mapped by explicit globs.

Inside a run directory, each GPU process writes its own subdirectory:

| harness | results | per-document samples |
|---|---|---|
| lmms-eval (vision) | `gpu<g>/<model_dir>/<ts>_results.json` | `gpu<g>/<model_dir>/<ts>_samples_<leaf_task>.jsonl` |
| lm-eval (text) | `gpu<g>/<model_dir>/results_<ISO>.json` | `gpu<g>/<model_dir>/samples_<leaf_task>_<ISO>.jsonl` |
| VLMEvalKit | its own work dir. `evals/common/vlmevalkit_to_results_json.py` converts it to lmms-eval-shaped `*_results.json` | — |

`gpu<g>.log` sits next to them. Check its freshness to see whether a job is still alive.

Facts about the sample files that matter downstream:
- **lmms-eval drops `resps` whenever it equals `filtered_resps`** (`loggers/evaluation_tracker.py`). A missing
  `resps` therefore means the filtered text IS the model's full generation.
- **lm-eval keeps both.** `resps` is the full generation and `filtered_resps` is the extracted answer. GSM8K writes one
  row per (doc, filter).
- **Log-likelihood tasks** (MMLU, GPQA) store `[[logprob, is_greedy], ...]` and generate no text.
- **`doc_id` restarts at 0 in every leaf task.** Group benchmarks (blink, MMLU, MVBench, ALM-Bench, ViMUL) must be
  handled per leaf.
- **`_sub<N>` runs renumber `doc_id`.** Traces and thumbnails are built from full runs only.

Never edit or delete a results directory. A rerun gets a new timestamped directory, and the newest directory wins per
leaf task.

## 2. The manifest: `evals/site/runs.yaml`

| key | meaning |
|---|---|
| `families → runs → legacy_checkpoints` | `iteration` + `globs` of result dirs (relative to the root). Iteration 0 is the backbone before SFT (text only) |
| `discover: auto` | the exporter finds `<family>__<run>__it<N>__*` dirs itself |
| `is_reference: true` | the VL baseline (Qwen3-VL-2B) that vision `% of reference` divides by |
| `is_text_reference: true` | the text baseline (Qwen3-1.7B backbone) that text `% of reference` divides by |
| `pinned_reference` | reference values that exist twice on disk under different settings; the comparable one is pinned |
| `taxonomy` | domain → category, with labels. Every benchmark's `category` must be listed (`--check` fails otherwise) |
| `benchmarks.<key>` | `category`, `modality` (image / multi_image / video / text), the EXACT `metric` key, `label`; `max_gen_tokens` (the generation cap it ran with — reuse it next time; `loglik` = nothing generated); optionally `aggregate` (members/prefix + `expect`), `leaf_pattern`, `free_form`, `no_subsample` |
| `comparisons` | run-vs-run sets for the compare panel |

Each glob comment must say why that directory is the comparable one. Matched prompts and token caps are the usual
reasons; see the ERQA/EmbSpatial and ALM-Bench-shuffled comments.

## 3. The exporter: `evals/common/build_site_data.py` (login node only)

```bash
P=/e/scratch/e-ext-2025e01-100/eurovl/envs/bench/bin/python
$P evals/common/build_site_data.py --check                    # manifest sanity: dead globs, missing metric keys, partial aggregates
$P evals/common/build_site_data.py --skip-traces-and-thumbs   # index.json only (fast)
$P evals/common/build_site_data.py                            # index + traces + reasoning + thumbs
```

Stages, all written to `evals/site/data/` (**a symlink** to `/e/scratch/e-ext-2025e01-100/eurovl/site_data`):

| output | written by | content |
|---|---|---|
| `index.json` | `build_index` | per model/checkpoint `scores`, `pct_ref`, means; `benchmarks` (label, category, modality, n_docs, pct_ref_against); `categories` (taxonomy order), `domains`, `category_info`; `reference`, `text_reference` |
| `traces/<model with / → __>__it<iter or latest>__<bench>.json` | `site_traces.build_all_traces` | ~60 docs paired on `doc_id` against Qwen3-VL-2B (the `reference`; the best other model only for its own traces or a benchmark it never ran), in 4 buckets. Bucket ids still say `best_*`; the page labels them with the paired model's name. Each side carries `resp` (extracted answer), `raw` (full generation, when different), `rationale_words`, `reasoning`, `score` |
| `traces/_build_report.json` | same | which traces were written, skipped or failed; the page uses it to grey out missing traces |
| `reasoning.json` | `site_traces.build_reasoning_stats` | per (model, iteration, benchmark): `pct_reasoning`, `median_words`, score with and without reasoning; per benchmark `scoring` (generate / loglikelihood / free_form) and `prompt_style` |
| `thumbs/<bench>/<doc_id>.webp` | `site_thumbs` | recovered via each task's `doc_to_visual`; text benchmarks get `null` |

"Reasoning" means the response minus its final answer has **≥ 15 words** (`REASONING_MIN_WORDS`, agreed
2026-10-13). The final answer is the extracted answer if it occurs in the response, else the last line, else the last
sentence. `free_form` benchmarks (OCRBench, IFEval, IFBench, HumanEval) are excluded, because the whole response is the
answer there.

## 4. Publishing (the Artifact)

URL: `evals/site/ARTIFACT_URL`. Title: **"EuroEval Dashboard"**. Always republish to that URL.

One command does everything up to the publish (login node):

```bash
evals/site/refresh.sh <stage dir> [needle ...]   # check -> build -> rotate -> bundle -> render check -> stage
```

- **Build caches** (`data/.cache/`, `evals/common/site_cache.py`): document counts, traces, reasoning stats and
  encoded thumbnails are keyed on the fingerprints `(path, size, mtime_ns)` of the sample files they read, plus a
  digest of the exporter's source. A refresh re-reads only new or changed results; a trace is also rebuilt when its
  comparison model or either score changes. Unrecoverable thumbnails are remembered per benchmark in
  `thumbs/<bench>/_failed.json`, so the dataset is not reopened for them. `NO_CACHE=1` (or `--no-cache` on
  `build_site_data.py` / `bundle_traces.py`) forces a cold rebuild; deleting `data/.cache/` is always safe.
- **Rotation:** `traces` → `traces_raw`, the previous build → `traces_raw.prev`. A trace the new build no longer
  writes (a renamed benchmark key, say) is copied forward from `traces_raw.prev`, so it stays in its bundle.
- **Staging** (`evals/common/stage_publish.py`): compares every publishable file's SHA-256 with
  `data/.published.json` and copies only the changed ones into `<stage dir>/<n>/`, one directory per publish call:
  ≤ 62 MB and 250 files each, the page in every batch, thumbnails first and `index.json` + `reasoning.json` in the
  last batch. `<stage dir>/batches.json` lists `root`, `file_path` and `files` per batch. The stage dir must be one
  the publish tool accepts (the session scratchpad); `data/` itself is a symlink outside the working dir.
- **After publishing every batch, in order:** `stage_publish.py --stage <stage dir> --mark-published`. If the live
  files were published some other way, `stage_publish.py --seed` records the local files as published.
- **Limits:** 64 MB and 255 files per publish; 511 files and 256 MB per version. Files left out of a publish are
  kept. `stage_publish.py` refuses a delta whose projected version exceeds the version cap.
- **Another session also publishes this page.** A refused publish hands back the live version. Merge your edits onto
  it (strip the first skeleton line and the trailing `</body></html>`) and republish; never resend the stale copy.
- **Overwriting a published file you haven't read** needs a `scope: "files"` listing of the artifact in the same
  session first.
- **Render check** (`evals/site/render_check/render.js`, run by `refresh.sh`): jsdom with local copies of the
  page's pinned React/ReactDOM/prop-types/Recharts, clicks every tab and toggle, exits non-zero on any console
  error or missing needle. Install its `package.json` once with `npm ci` outside `$HOME` and point
  `RENDER_NODE_MODULES` at that `node_modules`.

## 5. Page structure (`evals/site/index.html`)

- **Tabs:**
  - **One run:** a trend per modality → domain → category frame, plus "Where this checkpoint stands", which has its
    own inline checkpoint picker.
  - **Traces:** model, checkpoint and benchmark pickers, the "Reasoning before the answer" table, and paired doc
    cards with full output, a reasoning chip and filters.
  - **All results:** every model × benchmark, with a TSV export that includes domain.
- **Means never cross modalities.** Text `%` is against the backbone; vision `%` is against Qwen3-VL-2B.
- **Two kinds of absence:** "not run" means no score and is excluded everywhere. "No reference" means scored but with
  no baseline; it is counted, but left out of the mean.
