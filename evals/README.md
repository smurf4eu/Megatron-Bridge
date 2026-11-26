# EuroVL evaluation

Evaluation for EuroVL (and any backbone we extend to multimodal), in three tracks:

| Track | What it measures | Harness | Model format |
|---|---|---|---|
| [`caption_judge/`](caption_judge/README.md) | PA checkpoint captioning quality during training (pairwise LLM judge) | own | raw Megatron checkpoint or HF export |
| [`vision/`](vision/README.md) | image / video / multilingual benchmarks, Qwen3-VL-report coverage | lmms-eval (+ VLMEvalKit gaps) | HF export (vLLM plugin later) |
| [`text/`](text/README.md) | text-only capability retention: instruction following, knowledge, math, coding, multilingual | lm-evaluation-harness | extracted `*ForCausalLM` |

Benchmark lists in each track are the initial selection and will change. The full list with purposes and verification
status is in [`BENCHMARKS.md`](BENCHMARKS.md) (mirrored in the **Benchmarks** tab of the results sheet). The roadmap is
in [`TODO.md`](TODO.md).

## Layout

```
evals/
  caption_judge/                 PA caption pairwise-judge pipeline
  vision/{tasks,slurm}/          pinned lmms-eval tasks + run_lmms_eval.sh
  text/{tasks,slurm}/            custom lm-eval tasks (IFBench) + run_lm_eval.sh
  common/fill_results_sheet.py   run results -> shared sheet
  common/env/                    environment / compute-node probe scripts
  eurovl_benchmark_results.xlsx  shared results sheet (gitignored; share the file directly)
  third_party -> /e/scratch/e-ext-2025e01-100/eurovl/third_party   (gitignored)
```

## Storage (`/e/scratch/e-ext-2025e01-100/eurovl/`)

| Path | Contents |
|---|---|
| `third_party/` | lmms-eval, VLMEvalKit, lm-evaluation-harness, IFBench (git checkouts) |
| `models/` | reference models (Qwen3-VL-2B-Instruct, Kimi-VL-A3B-Instruct) and our exports |
| `hf_cache/` | `HF_HOME`: all benchmark datasets, unzipped videos, prepared `datasets` caches |
| `nltk_data/` | NLTK data for IFEval / IFBench checkers |
| `envs/bench` | vision env: vLLM 0.29.0, torch 2.13+cu130, lmms-eval (editable) |
| `envs/text` | text env: vLLM 0.29.0, lm-eval (editable, `[vllm,ifeval]`), IFBench (editable) |
| `results/`, `logs/` | run outputs, slurm logs |

## Running

1. **Prepare on the login node (online, once per dataset).** Compute nodes are offline. HF snapshots alone are not
   enough: `datasets` needs one online load to build its cache, and lmms-eval video tasks unzip videos on first load.
   Afterwards jobs run with `HF_HUB_OFFLINE=1`. Do prep, parsing and sheet updates on the login node; use Slurm
   (whole 4-GPU nodes) only for actual evaluation or compute-node-only checks.
2. **Run** one node, 4 independent single-GPU processes:
   ```bash
   MODEL=/e/scratch/e-ext-2025e01-100/eurovl/models/Qwen3-VL-2B-Instruct sbatch evals/vision/slurm/run_lmms_eval.sh
   MODEL=<extracted LLM dir> sbatch evals/text/slurm/run_lm_eval.sh
   ```
   Add `LIMIT=20` for a smoke run and `TASKS=a,b,c` to choose tasks.
3. **Share results:** `python evals/common/fill_results_sheet.py --results_dir <run> --model <column header> --kind ours`.
   The sheet has benchmarks as rows grouped by category (with category averages) and one column per model, both
   published and ours.

Each track README lists the pitfalls we hit.

## Shared sheet (Google Sheets)

The shared results live in one Google Sheet with tabs **Benchmarks** / **Results** / **Text**. It is the source of
truth: colleagues edit it in the browser (add benchmarks, update statuses, add model columns), and eval runs write
their scores into it. The local xlsx is only the seed and an offline fallback.

- Sheet id: `1zLug4cU1VVXKHGAkJnUEzLg4OxNyZNDzZxxiT62yp98` (ask the owner for access)
- Writes use a Google Cloud **service account** with the Sheets API enabled. Keep its key outside the repo at
  `~/.config/gspread/service_account.json` (`chmod 600`) and share the sheet with the service account's email as
  Editor. Never commit the key.
- Environment: `envs/bench` (has `gspread`).

```bash
# write a finished run into the shared sheet (same rules as the xlsx: refuses partial runs)
python evals/common/fill_results_sheet.py --results_dir <run> --model <column header> --kind ours \
    --gsheet 1zLug4cU1VVXKHGAkJnUEzLg4OxNyZNDzZxxiT62yp98
# refresh evals/BENCHMARKS.md from the Sheet (read-only on the Sheet; the Sheet is the source of the benchmark list)
python evals/common/pull_benchmarks.py --gsheet 1zLug4cU1VVXKHGAkJnUEzLg4OxNyZNDzZxxiT62yp98
# push a tab from the local xlsx: pulls the live tab first and refuses if it changed since our last push
python evals/common/push_sheet.py --gsheet 1zLug4cU1VVXKHGAkJnUEzLg4OxNyZNDzZxxiT62yp98 --tabs <Tab>
```

Always pull first before overwriting. Change statuses, reasons and rows in the Sheet (directly, or with in-place cell
edits), then run `pull_benchmarks.py`. `push_sheet.py` replaces a whole tab, so it only proceeds when the live tab
matches the snapshot of our last push (kept in `/e/scratch/e-ext-2025e01-100/eurovl/sheet_snapshots/`); otherwise it
prints the differing cells and pushes nothing. `--force` exists for after you have checked.

To add a model, add a column in the Google Sheet with the model name in row 2 and `ours` / `published` in row 3; to
add a benchmark, add its row under the right category (name in column B) and map it in `fill_results_sheet.py`.
