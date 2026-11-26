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

"""How close does a ``SUBSAMPLE_N`` run land to the full-set score, per benchmark?

Answers it without running anything: every completed lmms-eval run already stores a per-document score in
``*_samples_<task>.jsonl``, so the real score vector of each benchmark is on disk. Bootstrapping random n-doc
subsets of that vector gives the exact spread a subsampled eval would show, benchmark by benchmark, for free.

This is what set ``SUBSAMPLE_N=200`` as the recommended interval-eval size (see the note in
``evals/vision/slurm/run_lmms_eval.sh``): the 90th percentile of |subsample - full| is ~5 points at n=200
against ~8 at n=100, on any benchmark scoring near 50%.

Only valid for metrics that are a MEAN OF PER-DOCUMENT SCORES (accuracy, exact match, ANLS, relaxed accuracy).
Corpus-level metrics that do not decompose per document -- mAP (odinw13), micro-F1 and TEDS (cc_ocr),
edit distance (omnidocbench) -- are skipped: a subsample of their per-doc entries does not estimate the
aggregate, and averaging it would be meaningless rather than merely noisy.

Usage:
    python evals/common/subsample_reliability.py '<run-dir glob>' [--sizes 50,100,200,500] [--draws 4000]
    python evals/common/subsample_reliability.py 'eurovl_sft500*'
"""

import argparse
import glob
import json
import os
import re

import numpy as np


RESULTS_ROOT = os.environ.get("EVALS_RESULTS_ROOT", "/e/scratch/e-ext-2025e01-100/eurovl/results")

# Keys that are inputs/bookkeeping rather than a score.
_NON_SCORE_KEYS = frozenset(
    {"doc_id", "doc_hash", "token_counts", "input", "input_media", "target", "filtered_resps", "resps", "arguments"}
)
# Metrics that are corpus-level, so a per-doc mean does not estimate them.
_NON_DECOMPOSABLE = re.compile(r"odinw|cc_ocr|omnidocbench|sunrgbd|refspatial", re.IGNORECASE)


def doc_score(record: dict) -> float | None:
    """Return the per-document score of one stored sample, or None if it has no scalar score.

    Covers the metric shapes these tasks actually write: a bare float/bool, or a dict carrying
    ``is_correct``, a ``pred_answer``/``answer_option`` pair, or a ``score``/``acc``/``accuracy`` field.
    """
    for key, value in record.items():
        if key in _NON_SCORE_KEYS:
            continue
        if isinstance(value, bool):
            return float(value)
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, dict):
            if "is_correct" in value:
                return float(bool(value["is_correct"]))
            if "pred_answer" in value and "answer_option" in value:
                return float(value["pred_answer"] == value["answer_option"])
            for metric in ("score", "acc", "accuracy"):
                if isinstance(value.get(metric), (int, float, bool)):
                    return float(value[metric])
    return None


def spread(scores: np.ndarray, size: int, draws: int, rng: np.random.Generator) -> tuple[float, float]:
    """Return (std dev, 90th percentile of absolute error) of a `size`-document estimate of the full score."""
    index = rng.random((draws, len(scores))).argsort(1)[:, :size]
    estimates = 100 * scores[index].mean(1)
    return float(estimates.std()), float(np.percentile(np.abs(estimates - 100 * scores.mean()), 90))


def main() -> None:
    """Print, for every task in the matched runs, how far an n-document subsample lands from the full score."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_glob", help="glob over run directory names under the results root")
    parser.add_argument("--sizes", default="50,100,200,500", help="comma-separated subsample sizes")
    parser.add_argument("--draws", type=int, default=4000, help="bootstrap draws per size")
    parser.add_argument("--min_docs", type=int, default=150, help="skip tasks smaller than this")
    args = parser.parse_args()

    sizes = [int(s) for s in args.sizes.split(",")]
    rng = np.random.default_rng(0)
    pattern = os.path.join(RESULTS_ROOT, args.run_glob, "*", "*", "*_samples_*.jsonl")

    rows = []
    for path in sorted(glob.glob(pattern)):
        task = os.path.basename(path).split("_samples_")[-1][: -len(".jsonl")]
        if _NON_DECOMPOSABLE.search(task):
            continue
        with open(path) as handle:
            scores = [s for s in (doc_score(json.loads(line)) for line in handle) if s is not None]
        if len(scores) < args.min_docs:
            continue
        values = np.asarray(scores, dtype=float)
        run = path.split("/results/")[1].split("/")[0]
        rows.append((run, task, values, {n: spread(values, n, args.draws, rng) for n in sizes if n < len(values)}))

    header = f"{'task':34s} {'docs':>6s} {'full':>6s}" + "".join(f"  {f'n={n} sd/p90':>14s}" for n in sizes)
    current = None
    for run, task, values, per_size in sorted(rows, key=lambda r: (r[0], r[1])):
        if run != current:
            current = run
            print(f"\n### {run}\n{header}")
        line = f"{task[:34]:34s} {len(values):6d} {100 * values.mean():6.1f}"
        for n in sizes:
            line += f"  {'--':>14s}" if n not in per_size else f"  {per_size[n][0]:6.1f}/{per_size[n][1]:7.1f}"
        print(line)

    if not rows:
        print(f"no decomposable per-doc samples matched {pattern}")
        return
    print("\nsd = std dev of the n-doc estimate; p90 = 90th pct of |estimate - full score|: 9 runs in 10 land")
    print("within that many points. A real gain must clear roughly 2x p90 before a subsampled eval can see it.")


if __name__ == "__main__":
    main()
