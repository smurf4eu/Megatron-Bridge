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

"""Re-score stored lmms-eval ``pope`` samples as ``pope_local`` (first-word yes/no), with no GPU.

Upstream POPE compares the whole response with "yes"/"no", so EuroVL's "No." scores as wrong (see
``evals/vision/tasks/pope_local/SOURCE.txt``). The responses themselves are fine, so this re-applies
``pope_local``'s ``process_results`` and aggregations to an existing ``*_samples_pope.jsonl`` and
writes a new run directory shaped like an lmms-eval one::

    <out_dir>/gpu0/<model dir>/<timestamp>_results.json            {"results": {"pope_local": ...}}
    <out_dir>/gpu0/<model dir>/<timestamp>_samples_pope_local.jsonl

so ``build_site_data.py`` reads it like any other run. Usage::

    python evals/common/rescore_pope_local.py SAMPLES_JSONL OUT_DIR [SAMPLES_JSONL OUT_DIR ...]
"""

import argparse
import importlib.util
import json
import logging
from pathlib import Path


LOGGER = logging.getLogger(__name__)
TASK_DIR = Path(__file__).resolve().parents[1] / "vision" / "tasks" / "pope_local"
METRICS = ("pope_accuracy", "pope_precision", "pope_recall", "pope_f1_score", "pope_yes_ratio")


def _load_utils():
    spec = importlib.util.spec_from_file_location("pope_local_utils", TASK_DIR / "utils.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rescore(samples_path: Path, out_dir: Path) -> dict[str, float]:
    """Re-score one ``*_samples_pope.jsonl`` file into a new ``pope_local`` run directory.

    Args:
        samples_path: An lmms-eval ``<timestamp>_samples_pope.jsonl`` file.
        out_dir: The new run directory to create (must not exist yet).

    Returns:
        The aggregated ``pope_local`` metrics.
    """
    utils = _load_utils()
    model_dir = out_dir / "gpu0" / samples_path.parent.name
    model_dir.mkdir(parents=True, exist_ok=False)
    stamp = samples_path.name.split("_samples_")[0]
    per_metric: dict[str, list[dict]] = {name: [] for name in METRICS}
    with samples_path.open() as src, (model_dir / f"{stamp}_samples_pope_local.jsonl").open("w") as dst:
        for line in src:
            record = json.loads(line)
            response = record["filtered_resps"]
            response = response[0] if isinstance(response, list) else response
            doc = {"answer": record["target"], "question_id": record["pope_accuracy"]["question_id"]}
            scored = utils.pope_process_results(doc, [response])
            for name in METRICS:
                per_metric[name].append(scored[name])
                record[name] = scored[name]
            dst.write(json.dumps(record) + "\n")
    aggregates = {
        "pope_accuracy": utils.pope_aggregate_accuracy,
        "pope_precision": utils.pope_aggregate_precision,
        "pope_recall": utils.pope_aggregate_recall,
        "pope_f1_score": utils.pope_aggregate_f1_score,
        "pope_yes_ratio": utils.pope_aggregate_yes_ratio,
    }
    metrics = {f"{name},none": aggregates[name](per_metric[name]) for name in METRICS}
    payload = {
        "results": {"pope_local": {"alias": "pope_local", **metrics}},
        "n-samples": {
            "pope_local": {"original": len(per_metric["pope_accuracy"]), "effective": len(per_metric["pope_accuracy"])}
        },
        "rescored_from": str(samples_path),
    }
    (model_dir / f"{stamp}_results.json").write_text(json.dumps(payload, indent=2))
    return metrics


def main() -> None:
    """Re-score each (samples file, output dir) pair given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pairs", nargs="+", help="SAMPLES_JSONL OUT_DIR pairs")
    args = parser.parse_args()
    if len(args.pairs) % 2:
        parser.error("arguments must be SAMPLES_JSONL OUT_DIR pairs")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for samples, out in zip(args.pairs[::2], args.pairs[1::2]):
        metrics = rescore(Path(samples), Path(out))
        LOGGER.info(
            "%s: acc %.4f  f1 %.4f  -> %s", samples, metrics["pope_accuracy,none"], metrics["pope_f1_score,none"], out
        )


if __name__ == "__main__":
    main()
