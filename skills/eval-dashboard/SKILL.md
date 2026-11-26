---
name: eval-dashboard
description: Build, refresh and publish the EuroVL eval dashboard — the Artifact that plots benchmark results per category and checkpoint and shows paired traces against Qwen3-VL-2B. Use when adding a model or checkpoint to the dashboard, rebuilding its data, changing its views, or publishing an update.
---

# EuroVL eval dashboard

A published Artifact (React 18 + Recharts via cdnjs) that plots every tracked benchmark by capability
category and training checkpoint, and lets you drill into a benchmark to read the current model's
traces beside the best model's on the same documents.

Design rationale and the traps that shaped it: **read `evals/site/NOTES.md` first.** It is short and
every item in it comes from a bug that already cost a wrong number. **`evals/site/DATA-LAYOUT.md`** is
the map of where every file lives (results root → manifest → exporter outputs → published artifact).
Before trusting any new number, run the checklist in `skills/eval-review/SKILL.md`.

**Another session also rebuilds and publishes this page.** Check `data/index.json`'s timestamp before a
rebuild, and on a refused publish merge your edits onto the live version it hands back.

## Layout

| Path | Role |
|---|---|
| `evals/site/runs.yaml` | model + checkpoint → result-dir globs; metric key, category and modality per benchmark; pinned reference values |
| `evals/common/build_site_data.py` | exporter: results dirs → `evals/site/data/` |
| `evals/site/data/` | **symlink** to `/e/scratch/e-ext-2025e01-100/eurovl/site_data` |
| `evals/site/data/index.json` | scores, %-of-reference, `categories` (taxonomy order), `domains`, `category_info`, modalities, per-benchmark `n_docs`. Small, always loaded |
| `evals/site/data/traces/<model>__<ckpt>__<bench>.json` | exporter output: ~60 paired docs per benchmark; each side has the extracted answer, the full generation (`raw`) and `rationale_words`/`reasoning` |
| `evals/site/data/tb/`, `data/th/` | what is published: per-checkpoint trace bundles and per-benchmark thumbnail maps (`evals/common/bundle_traces.py`) |
| `evals/site/data/reasoning.json` | % of responses that reason before answering, per model/checkpoint/benchmark, over every response |
| `evals/site/data/traces_raw/`, `traces_raw.prev/` | un-inlined exporter output (current / previous build) — diff them to find what to publish |
| `evals/site/data/thumbs/<bench>/<doc_id>.webp` | downscaled images for the trace view |
| `evals/site/index.html` | the page itself |
| `evals/site/ARTIFACT_URL` | the published artifact URL — republish to THIS, never create a new one |

## Refresh after a new checkpoint

1. Add the checkpoint to `runs.yaml` under its model, with the globs of its run dirs.
2. Run the refresh on the **login node** (compute nodes have no internet and no HF cache), staging into
   the session scratchpad; needles are strings the rendered page must show (e.g. the new iteration):
   ```bash
   RENDER_NODE_MODULES=<node_modules with render_check's deps> evals/site/refresh.sh <scratchpad>/stage 16000
   ```
   It runs `build_site_data.py --check` (stops on a glob that matches nothing, a missing metric key, or a
   partial aggregate such as ALM-Bench with fewer than 24 languages -- never average a partial set), the
   cached build, the trace rotation, `bundle_traces.py`, the jsdom render check (zero console errors, every
   needle found) and `stage_publish.py`. Build caches live in `data/.cache/` and are keyed on the sample
   files' size + mtime and the exporter's source, so only new or changed results are re-read;
   `NO_CACHE=1` forces a cold rebuild. Details: `evals/site/DATA-LAYOUT.md` section 4.
3. Publish each batch in `<stage>/batches.json` in order: Artifact publish with `url` = `evals/site/ARTIFACT_URL`,
   the batch's `file_path`, `root` and `files`. Thumbnails go first and `index.json` last, so the page never
   points at a bundle that is not up yet. Overwriting files you have not read this session needs a
   `scope: "files"` listing first.
4. Record it: `$PY evals/common/stage_publish.py --stage <stage> --mark-published`. The next refresh then
   stages only what changed after this publish.

## Adding a benchmark

Add an entry under `benchmarks:` in `runs.yaml` with its `category`, its `modality` (image /
multi_image / video / text), its exact `metric` key, and a `label`. The `category` must exist in the
manifest's `taxonomy:` (domain → category; `--check` fails otherwise). Mark `free_form: true` when the
whole response is the answer (OCR transcription, essay, code) so the reasoning stats skip it; add
`aggregate:` with `expect:` for a multi-leaf benchmark so a partial set fails `--check`.
Add `caveat: {kind, text}` when a score needs a warning beside it: `contaminated` (test items in the
SFT shards), `partly_contaminated`, `in_domain` (train split in the mixture) or `harness` (an eval-setup
limitation). A whole modality takes one under top-level `modality_caveats:`. The page shows a badge on
the benchmark name and the full text as a banner; `--check` rejects an unknown kind.
Before adding it, grep the SFT mixture (`EuroVL-Data/energon-data/mixture.yaml`) for the benchmark's
name: a benchmark whose data we trained on is in-domain and must not sit beside the references. Do not let the exporter guess the metric: several tasks write multiple float keys and at
least two have produced silently wrong numbers that way (see NOTES).

## Adding a model

Append to `models:` with its globs. `is_reference: true` marks a model as the comparison baseline;
everything else is scored as a percentage of it. The dashboard picks "best model" per benchmark from
whatever is present, so adding a stronger model changes which traces are shown on the right-hand side.

## Who publishes

Only the dashboard owner rebuilds and publishes. Collaborators read `evals/site/data/index.json` and the trace files
freely, and send the owner new result-dir names; they do not edit `runs.yaml` or publish.

## Publishing past the 256 MB version cap (2026-11)

The published version is capped at 256 MB / 511 files. The thumbnail maps (`data/th/*.json`, ~180 MB) no longer fit,
so the live artifact carries 2-byte `{}` stubs for them, and the refresh's stage step stops with "projected artifact
version exceeds the 256 MB / 511-file cap". Procedure after `refresh.sh` (run with `SKIP_STAGE_LIMIT=1`):

1. Back up the real maps: `cp -a <site_data>/th <scratch>/th.real-<date>` (literal paths; the safety check blocks
   `rm -rf` on variables or relative globs).
2. Write `{}` into every `data/th/*.json`.
3. Remove the old stage dirs by literal path, then run `stage_publish.py --stage evals/site/.stage_pub`.
4. Restore the real maps from the backup.
5. Publish the batches in order, then `stage_publish.py --mark-published`. Check that the record keeps every
   `data/th/*` at size 2.
6. Read back the live `data/index.json` and compare its sha256 with the local file.

The render check shows only the 2B class, so a needle that appears only in the 8B class reports MISSING. That is
expected; check the 8B rows in `index.json` instead.

## Variant rows and size classes

- A decoding or resolution variant (`*-rep105`, `*-cap1024tok`, `*-cardsamp`) is its own run id with
  `publish_traces: false`, covering only the benchmarks it was run on.
- `size_classes:` sets each class's vision reference and text reference (2B: Qwen3-VL-2B / Qwen3-1.7B; 8B: Qwen3-VL-8B
  / Qwen3-8B). Backbone LLM rows (EuroLLM-1.7B, EuroLLM-9B) are ordinary rows in their class; their percentages still
  divide by the class's text reference.
- Category means are computed only when every member benchmark of the category has a score, so a partial checkpoint
  shows blank means. That is intended, never average a partial set.

## Gotchas

- **Rebuild on the login node.** Thumbnails come from the HF dataset caches via each task's
  `doc_to_visual`, because most sample files carry no image reference at all.
- **The first build is slow** (dataset loads + image downscaling). Later builds reuse `data/thumbs/`.
- **Traces are paired on `doc_id`.** If two runs disagree on doc count, the exporter intersects and
  reports how many it dropped rather than aligning by position.
- **Never publish a new artifact for an update.** The URL in `ARTIFACT_URL` is the one people bookmark.
