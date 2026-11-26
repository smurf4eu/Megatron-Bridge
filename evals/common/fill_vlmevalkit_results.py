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

"""Fill one model column of the results sheet from a finished VLMEvalKit run (evals/vision/slurm/run_vlmevalkit.sh).

VLMEvalKit's output doesn't fit ``fill_results_sheet.py``'s lmms-eval ``*_results.json`` parsing, hence a separate
script with the same conventions (``sheet_backend``, ``--out`` dry run, refuses to guess).

Each GPU's work dir holds ``<work_dir>/<model>/[<eval_id>/]status.json`` with a ``datasets`` dict. Per dataset:
``primary_metric`` names a key inside ``metrics``, so the score is ``metrics[primary_metric]``.

Two traps this script handles, both seen in real output (job 2108833):
  * **Scales differ per benchmark.** MMBench reports ``split=dev|Overall`` as a 0-1 fraction (0.7546) while
    HallusionBench reports ``Avg`` already on 0-100 (44.18). There is no flag distinguishing them, so the scale
    is pinned per dataset in ``VLMEVALKIT_METRICS`` below and an unknown dataset is refused rather than guessed
    (a silently mis-scaled cell is worse than a missing one).
  * **``status`` is "done" even when the dataset failed** -- a failed dataset has ``status: done`` *and* an
    ``error_message``, with no ``primary_metric``. Presence of ``primary_metric``/``metrics`` is the real signal.

Usage (login node):
  python evals/common/fill_vlmevalkit_results.py --results_dir <run dir> --model "Qwen3-VL-2B-Instruct" --kind ours
  Add --out <copy.xlsx> for a dry run, or --gsheet <id> to write the shared Google Sheet.
"""

import argparse
import csv
import glob
import json
import os
import sys


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sheet_backend import DEFAULT_SERVICE_ACCOUNT, GoogleSheet, Sheet, XlsxSheet  # noqa: E402


# VLMEvalKit dataset name -> (sheet benchmark row, scale to 0-100). Scale is pinned per dataset because
# VLMEvalKit reports some metrics as 0-1 fractions and others already on 0-100, with nothing in the output
# saying which. Verified against job 2108833: MMBench 0.7546 (fraction), HallusionBench 44.18 (0-100).
VLMEVALKIT_METRICS = {
    "MMBench_DEV_EN_V11": ("MMBench-EN (dev v1.1)", 100),
    "MMBench_DEV_CN_V11": ("MMBench-CN", 100),
    "HallusionBench": ("HallusionBench", 1),
    "WeMath": ("We-Math", 1),
}

# Datasets whose status.json carries NO primary_metric even on a fully successful run, so the score has to be
# read from the per-dataset CSV instead. We-Math (job 2146074) is the known case: 0/1740 infer failures, the
# full score table printed to the log and a *_score.csv written, yet status.json shows primary_metric: None and
# error_message: None -- indistinguishable from a failure if you only read status.json.
# Value is the CSV column holding the headline number. We-Math reports both a Strict and a Loose score; Strict
# is the headline the benchmark is normally quoted by, and the Loose value is recorded in the cell note.
CSV_FALLBACK_METRICS = {"WeMath": "Score (Strict)"}

DEFAULT_XLSX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eurovl_benchmark_results.xlsx")


def resolve_metric(primary: str, metrics: dict) -> tuple[str, float] | None:
    """Resolve ``primary_metric`` to an actual ``metrics`` key, or None if it can't be resolved unambiguously.

    ``primary_metric`` is sometimes a literal key (MMBench: ``split=dev|Overall``) and sometimes a bare metric
    name that only appears suffixed per split (HallusionBench: ``Avg``, with keys ``split=Overall|Avg``,
    ``split=VD|Avg``, ...). The Overall split is the headline number VLMEvalKit itself prints, so prefer it;
    refuse when several splits match and none is Overall, rather than picking an arbitrary subsplit.
    """
    if primary in metrics:
        return primary, float(metrics[primary])
    overall = f"split=Overall|{primary}"
    if overall in metrics:
        return overall, float(metrics[overall])
    suffixed = [k for k in metrics if k.endswith(f"|{primary}")]
    if len(suffixed) == 1:
        return suffixed[0], float(metrics[suffixed[0]])
    return None


def load_csv_score(results_dir: str, dataset: str, column: str) -> tuple[float, str] | None:
    """Read ``column`` out of a dataset's ``*_<dataset>_*.csv``, for datasets that report no primary_metric.

    VLMEvalKit writes these percentages as strings with a trailing ``%`` ("15.62%"), sometimes followed by a
    count ("52.95% (278)"), so the value is parsed off the leading number rather than cast directly.
    """
    matches = sorted(glob.glob(os.path.join(results_dir, "**", f"*_{dataset}_*.csv"), recursive=True))
    for path in matches:
        with open(path, newline="") as fh:
            rows = list(csv.reader(fh))
        if len(rows) < 2 or column not in rows[0]:
            continue
        raw = rows[1][rows[0].index(column)].strip()
        number = raw.split("%")[0].strip()
        try:
            return float(number), f"{column} (from {os.path.basename(path)})"
        except ValueError:
            continue
    return None


def load_scores(results_dir: str) -> dict[str, tuple[float, str]]:
    """Dataset -> (primary metric value, metric key) for every dataset that actually produced a score.

    The same dataset appears in both ``<model>/status.json`` and ``<model>/<eval_id>/status.json``; they agree,
    so later reads just overwrite. A dataset whose entry carries ``error_message`` / lacks ``primary_metric``
    failed and is skipped (its reason is returned by ``load_failures``).
    """
    scores: dict[str, tuple[float, str]] = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "**", "status.json"), recursive=True)):
        for name, entry in json.load(open(path)).get("datasets", {}).items():
            key = entry.get("primary_metric")
            metrics = entry.get("metrics") or {}
            resolved = resolve_metric(key, metrics) if key and metrics else None
            if resolved:
                scores[name] = (resolved[1], resolved[0])
            elif name in CSV_FALLBACK_METRICS:
                from_csv = load_csv_score(results_dir, name, CSV_FALLBACK_METRICS[name])
                if from_csv:
                    scores[name] = (from_csv[0], from_csv[1])
    return scores


def load_failures(results_dir: str, scores: dict) -> dict[str, str]:
    """Dataset -> error message, for datasets that produced no score (so a partial run is reported, not silent)."""
    failures: dict[str, str] = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "**", "status.json"), recursive=True)):
        for name, entry in json.load(open(path)).get("datasets", {}).items():
            if name not in scores:
                failures[name] = entry.get("error_message", "no primary_metric and no error_message")
    return failures


def main() -> None:
    """Write one VLMEvalKit run's scores into the local xlsx or, with --gsheet, the shared Google Sheet."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--model", required=True, help="Header text in row 2, e.g. 'Qwen3-VL-2B-Instruct'")
    parser.add_argument("--kind", default="ours", help="Header text in row 3: 'ours' or 'published'")
    parser.add_argument("--xlsx", default=DEFAULT_XLSX)
    parser.add_argument("--out", default=None, help="Write to this path instead of overwriting --xlsx (dry run)")
    parser.add_argument("--gsheet", default=None, help="Google Sheet id: write the shared sheet instead")
    parser.add_argument("--service_account", default=DEFAULT_SERVICE_ACCOUNT)
    args = parser.parse_args()
    if args.gsheet and args.out:
        parser.error("--out is for local xlsx copies; it cannot be combined with --gsheet")

    scores = load_scores(args.results_dir)
    if not scores:
        raise SystemExit(f"No scored datasets found under {args.results_dir}")
    for name, reason in load_failures(args.results_dir, scores).items():
        print(f"SKIP {name}: {reason}")

    unknown = sorted(n for n in scores if n not in VLMEVALKIT_METRICS)
    if unknown:
        raise SystemExit(
            f"No sheet row / scale pinned for {unknown}. Add them to VLMEVALKIT_METRICS -- check the raw value "
            "first, VLMEvalKit mixes 0-1 and 0-100 metrics and guessing would write a wrong number."
        )

    if args.gsheet:
        ws: Sheet = GoogleSheet(args.gsheet, "Results", args.service_account)
    else:
        ws = XlsxSheet(args.xlsx, "Results", args.out)
    col = find_column(ws, args.model, args.kind)
    rows = {ws.value(r, 2): r for r in range(4, ws.max_row + 1) if ws.value(r, 2)}
    run = os.path.basename(os.path.normpath(args.results_dir))

    for name, (raw, key) in sorted(scores.items()):
        bench, scale = VLMEVALKIT_METRICS[name]
        if bench not in rows:
            print(f"SKIP {name}: no '{bench}' row in the Results sheet")
            continue
        value = round(raw * scale, 1)
        ws.write(rows[bench], col, value, f"run: {run}\nVLMEvalKit dataset: {name}\nmetric: {key} (raw {raw})")
        print(f"{bench:24s} <- {name}:{key} = {value}")

    print("saved", ws.save())


def find_column(ws: Sheet, model: str, kind: str) -> int:
    """Return the column whose row-2 header is ``model`` and row-3 header is ``kind``."""
    for col in range(1, ws.max_column + 1):
        if ws.value(2, col) == model and ws.value(3, col) == kind:
            return col
    raise ValueError(f"No column with header {model!r} / {kind!r} in rows 2-3 of sheet {ws.title!r}")


if __name__ == "__main__":
    main()
