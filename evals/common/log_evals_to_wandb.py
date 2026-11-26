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

"""Push the EuroVL SFT benchmark trend to Weights & Biases.

Reads the scores straight out of the stored lmms-eval ``*_results.json`` of each checkpoint's runs,
so the plots cannot drift from what was actually measured.

Logged under a dedicated run (NOT the training run, whose step axis is live), keyed on the training
iteration so the x-axis lines up with the loss curve. Every series is prefixed ``sft_`` and grouped by
capability category, so the W&B UI filter ``sft_`` shows exactly these and nothing else:

    sft_document/DocVQA_val_anls            raw score
    sft_pct_ref/DocVQA_val_anls             same score as % of the Qwen3-VL-2B reference
    sft_summary/mean_pct_ref                mean over whatever benchmarks that checkpoint has

Usage:
    python evals/common/log_evals_to_wandb.py [--project eurovl] [--run-name eurovl-sft-evals] [--dry-run]
"""

import argparse
import glob
import json
import os


RESULTS = os.environ.get("EVALS_RESULTS_ROOT", "/e/scratch/e-ext-2025e01-100/eurovl/results")

# Score keys lmms-eval writes for the tracked tasks; everything else in a results file is ignored.
_SCORE_KEYS = frozenset(
    {
        "exact_match",
        "average",
        "erqa_acc",
        "ocrbench_accuracy",
        "anls",
        "relaxed_overall",
        "mint_perception_score",
        "alm_bench_acc",
        "mmmu_acc",
        "mathvista_rule_accuracy",
        "blink_acc",
        "acc",
        "embspatial_acc",
        "accuracy",
    }
)

# task id -> (category, descriptive series name). Category becomes the W&B panel group.
TASKS = {
    "docvqa_val": ("document", "DocVQA_val_anls"),
    "ai2d": ("document", "AI2D_diagram_mcq"),
    "ocrbench": ("document", "OCRBench_ocr"),
    "mmstar": ("general_vqa", "MMStar_vision_indispensable"),
    "realworldqa": ("general_vqa", "RealWorldQA_spatial"),
    "ALM-Bench EU-24": ("multilingual", "ALMBench_EU24_mean"),
    "ViMUL EU-5": ("video", "ViMUL_EU5_mean_16frames"),
    "mmmu_val_local": ("stem", "MMMU_val"),
    "mathvista_testmini_rule": ("stem", "MathVista_mini"),
    "blink": ("multi_image", "BLINK_overall"),
    "countbench": ("grounding", "CountBench_counting"),
    "erqa": ("embodied", "ERQA_embodied_reasoning"),
    "embspatial": ("embodied", "EmbSpatialBench_egocentric"),
}

# Qwen3-VL-2B-Instruct, measured on THIS harness (not published numbers). MathVista is the greedy
# run (62.7), not the sampling-config run (65.4); ViMUL is the max_frame_num=16 matched control
# (52.8), not the uncapped 54.4 -- the SFT runs are frame-capped, so only the control is comparable.
REFERENCE = {
    "docvqa_val": 92.7,
    "ai2d": 73.6,
    "ocrbench": 86.1,
    "mmstar": 55.4,
    "realworldqa": 65.4,
    "ALM-Bench EU-24": 70.7,
    "ViMUL EU-5": 52.8,
    "mmmu_val_local": 44.0,
    "mathvista_testmini_rule": 62.7,
    "blink": 51.6,
    "countbench": 84.5,
    "erqa": 37.5,
    "embspatial": 68.5,
}

# training iteration -> run-directory globs holding that checkpoint's results
CHECKPOINTS = {
    500: [
        "eurovl_sft500_vision_*",
        "eurovl_sft500_almbench_*",
        "eurovl_sft500_vimul16_*",
        "sft500_doc_*",
        "sft500_stem_*",
        "sft500_embodied_*",
    ],
    1500: [
        "sft1500_vision_vision_*",
        "sft1500_almbench_*",
        "sft1500_vimul16_*",
        "sft1500_doc_*",
        "sft1500_embodied_*",
    ],
    5500: [
        "sft5500_vision_vision_*",
        "sft5500_almbench_*",
        "sft5500_vimul16_*",
        "sft5500_doc_*",
        "sft5500_embodied_*",
    ],
    12500: [
        "sft12500_vision_vision_*",
        "sft12500_almbench_*",
        "sft12500_vimul16_*",
        "sft12500_doc_*",
        "sft12500_embodied_*",
    ],
}

_EU5 = frozenset(f"vimulmcq_{lang}_test" for lang in ("english", "german", "french", "spanish", "swedish"))


def read_scores(patterns: list[str]) -> dict[str, float]:
    """Collect every task score from the newest run directory matching each glob."""
    scores: dict[str, float] = {}
    for pattern in patterns:
        dirs = sorted(glob.glob(os.path.join(RESULTS, pattern)))
        if not dirs:
            continue
        for path in glob.glob(os.path.join(dirs[-1], "*", "*", "*results.json")):
            with open(path) as handle:
                results = json.load(handle).get("results", {})
            for task, metrics in results.items():
                for key, value in metrics.items():
                    if "stderr" in key or not isinstance(value, float):
                        continue
                    if key.split(",")[0] in _SCORE_KEYS:
                        scores.setdefault(task, 100 * value if value <= 1.0 else value)
    # Per-language benchmarks are only meaningful as a complete mean.
    languages = [v for k, v in scores.items() if k.startswith("alm_bench_")]
    if len(languages) == 24:
        scores["ALM-Bench EU-24"] = sum(languages) / 24
    video = [v for k, v in scores.items() if k in _EU5]
    if len(video) == 5:
        scores["ViMUL EU-5"] = sum(video) / 5
    return scores


def main() -> None:
    """Log one W&B point per checkpoint, with raw scores, %-of-reference, and the mean."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", default="eurovl")
    parser.add_argument("--entity", default=None)
    parser.add_argument("--run-name", default="eurovl-sft-evals")
    parser.add_argument("--dry-run", action="store_true", help="print the points instead of logging them")
    args = parser.parse_args()

    points = []
    for iteration, patterns in sorted(CHECKPOINTS.items()):
        scores = read_scores(patterns)
        row: dict[str, float] = {"train_iteration": iteration}
        ratios = []
        for task, (category, name) in TASKS.items():
            value = scores.get(task)
            if value is None:
                continue
            row[f"sft_{category}/{name}"] = value
            ratio = 100 * value / REFERENCE[task]
            row[f"sft_pct_ref/{name}"] = ratio
            ratios.append(ratio)
        if ratios:
            row["sft_summary/mean_pct_ref"] = sum(ratios) / len(ratios)
            row["sft_summary/benchmarks_complete"] = len(ratios)
        points.append(row)

    if args.dry_run:
        for row in points:
            done = int(row.get("sft_summary/benchmarks_complete", 0))
            mean = row.get("sft_summary/mean_pct_ref", float("nan"))
            print(f"iter {int(row['train_iteration']):6d}  {done:2d}/13 benchmarks  mean %ref {mean:5.1f}")
            for key in sorted(k for k in row if k.startswith("sft_") and "/" in k and "summary" not in k):
                print(f"     {key:48s} {row[key]:6.1f}")
        return

    import wandb

    run = wandb.init(
        project=args.project,
        entity=args.entity,
        name=args.run_name,
        job_type="eval",
        tags=["sft", "eurovl", "qwen3-backbone"],
        config={
            "reference_model": "Qwen3-VL-2B-Instruct (measured on this harness)",
            "reference_scores": REFERENCE,
            "train_iters_total": 18615,
        },
    )
    run.define_metric("train_iteration")
    run.define_metric("sft_*", step_metric="train_iteration")
    for row in points:
        run.log(row)
    # A flat table makes the final numbers readable without hovering over curves.
    table = wandb.Table(columns=["benchmark", "category", *[f"iter_{i}" for i in sorted(CHECKPOINTS)], "reference"])
    by_iter = {int(r["train_iteration"]): r for r in points}
    for task, (category, name) in TASKS.items():
        cells = [by_iter[i].get(f"sft_{category}/{name}") for i in sorted(CHECKPOINTS)]
        table.add_data(name, category, *cells, REFERENCE[task])
    run.log({"sft_summary/results_table": table})
    print(f"logged {len(points)} checkpoints -> {run.url}")
    run.finish()


if __name__ == "__main__":
    main()
