# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Report and track how many tokens a model actually generates per benchmark.

Motivated by a real bug: several lmms-eval tasks cap `generation_kwargs.max_new_tokens` far below what an
instruct model needs when it reasons before answering (MMMU val: 128, MMMU-Pro: 256 upstream), silently
truncating answers mid-thought and undercounting accuracy (see `evals/vision/tasks/mmmu_val_local`,
`mmmu_pro_local`, `mathvision_local`, `visulogic_local`). This script measures actual generated-token usage from
a finished run's `samples_*.jsonl` files, so a too-small budget shows up as a token distribution pressed against
the cap instead of being discovered by degraded accuracy.

`filtered_resps` is a plain string for some custom tasks (e.g. mathvision_local) and a list of per-repeat strings
for upstream tasks (e.g. mmmu_pro) -- handled for both.

Usage (login node or inside the bench env, needs `transformers` for exact tokenization):
  python evals/common/token_usage.py --results_dir <run_dir> --model "Qwen3-VL-2B-Instruct" \
      --tokenizer_path /e/scratch/e-ext-2025e01-100/eurovl/models/Qwen3-VL-2B-Instruct
  Add --xlsx (default: evals/eurovl_benchmark_results.xlsx) to record into the "Token Usage" tab.
"""

import argparse
import glob
import json
import os
import statistics


DEFAULT_XLSX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eurovl_benchmark_results.xlsx")


def response_text(filtered_resps) -> str:
    """A doc's generated text, whichever shape the task stored it in (plain string or list of repeats)."""
    if isinstance(filtered_resps, list):
        return filtered_resps[0] if filtered_resps else ""
    return filtered_resps or ""


def count_tokens(texts: list[str], tokenizer_path: str | None) -> list[int]:
    """Exact token counts via the model's own tokenizer, or a `len(text) / 4` estimate without one."""
    if tokenizer_path is None:
        return [max(1, len(t) // 4) for t in texts]
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    return [len(ids) for ids in tok(texts, add_special_tokens=False)["input_ids"]]


def task_stats(results_dir: str, tokenizer_path: str | None) -> dict[str, dict]:
    """Per-task token-count stats, one entry per `samples_*.jsonl` task found under `results_dir`."""
    by_task: dict[str, list[str]] = {}
    for path in glob.glob(os.path.join(results_dir, "**", "*samples_*.jsonl"), recursive=True):
        task = os.path.basename(path).split("samples_", 1)[1].rsplit(".jsonl", 1)[0]
        for line in open(path):
            by_task.setdefault(task, []).append(response_text(json.loads(line).get("filtered_resps")))

    stats = {}
    for task, texts in by_task.items():
        counts = count_tokens(texts, tokenizer_path)
        stats[task] = {
            "n": len(counts),
            "avg": round(statistics.mean(counts), 1),
            "p95": round(sorted(counts)[int(len(counts) * 0.95) - 1], 1),
            "max": max(counts),
        }
    return stats


def write_xlsx(xlsx: str, model: str, stats: dict[str, dict]) -> None:
    """Create or update the "Token Usage" tab: rows = task, one avg/p95/max column triple per model."""
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    if os.path.exists(xlsx):
        wb = load_workbook(xlsx)
    else:
        wb = Workbook()
        wb.remove(wb.active)
    if "Token Usage" not in wb.sheetnames:
        ws = wb.create_sheet("Token Usage")
        ws.cell(1, 1, "Task").font = Font(bold=True)
        ws.column_dimensions["A"].width = 30
    else:
        ws = wb["Token Usage"]

    # Find or append this model's 3-column block (avg / p95 / max). The block's own header cells are
    # "<model> (avg)" etc, so look for that first sub-header, not the bare model name.
    header_row = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
    col = next((c + 1 for c, h in enumerate(header_row) if h == f"{model} (avg)"), None)
    if col is None:
        col = ws.max_column + 1
        for i, sub in enumerate(("avg", "p95", "max")):
            c = ws.cell(1, col + i, f"{model} ({sub})")
            c.font = Font(bold=True)
            ws.column_dimensions[get_column_letter(col + i)].width = 14

    rows = {ws.cell(r, 1).value: r for r in range(2, ws.max_row + 1) if ws.cell(r, 1).value}
    for task, s in sorted(stats.items()):
        row = rows.get(task)
        if row is None:
            row = ws.max_row + 1
            ws.cell(row, 1, task)
            rows[task] = row
        ws.cell(row, col, s["avg"])
        ws.cell(row, col + 1, s["p95"])
        ws.cell(row, col + 2, s["max"])

    wb.save(xlsx)


def main() -> None:
    """Print per-task token-usage stats for a run, and optionally record them in the shared xlsx."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--model", required=True, help="Column header, e.g. 'Qwen3-VL-2B-Instruct'")
    parser.add_argument("--tokenizer_path", default=None, help="Exact counts via this tokenizer; else len(text)/4")
    parser.add_argument("--xlsx", default=None, help="Record into this xlsx's 'Token Usage' tab (default: skip)")
    args = parser.parse_args()

    stats = task_stats(args.results_dir, args.tokenizer_path)
    if not stats:
        raise SystemExit(f"No samples_*.jsonl files found under {args.results_dir}")

    width = max(len(t) for t in stats)
    print(f"{'task':{width}s}  {'n':>6s}  {'avg':>8s}  {'p95':>8s}  {'max':>8s}")
    for task, s in sorted(stats.items()):
        print(f"{task:{width}s}  {s['n']:>6d}  {s['avg']:>8.1f}  {s['p95']:>8.1f}  {s['max']:>8d}")

    if args.xlsx:
        write_xlsx(args.xlsx, args.model, stats)
        print(f"\nrecorded into {args.xlsx} ('Token Usage' tab, column '{args.model}')")


if __name__ == "__main__":
    main()
