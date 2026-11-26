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

"""Re-score stored lmms-eval ``mmvu_mcq_local`` samples as ``mmvu_mcq_strict`` (first letter), with no GPU.

Upstream MMVU's rule scorer credits the gold letter appearing anywhere in the response (see
``evals/vision/tasks/mmvu_mcq_strict/SOURCE.txt``), which inflates models that answer ``"X: option text"``.
This first re-applies the STOCK scorer to every stored response and refuses the file unless it reproduces
each stored per-doc ``accuracy`` dict (``correct``, ``pred_answer``, ``category``), then applies
``mmvu_mcq_strict``'s ``process_results`` and aggregation and writes a new run directory shaped like an
lmms-eval one::

    <out_dir>/gpu0/<model dir>/<timestamp>_results.json                {"results": {"mmvu_mcq_strict": ...}}
    <out_dir>/gpu0/<model dir>/<timestamp>_samples_mmvu_mcq_strict.jsonl

so ``build_site_data.py`` reads it like any other run. The source run directory is never touched. Each
record keeps its stock score as ``accuracy_stock``. Needs the MMVU dataset in the lmms-eval cache
(``LMMS_EVAL_DATASETS_CACHE``) to rebuild the docs the stock scorer reads. Usage::

    python evals/common/rescore_mmvu_strict.py SAMPLES_JSONL OUT_DIR [SAMPLES_JSONL OUT_DIR ...]
"""

import argparse
import importlib.util
import json
import logging
import os
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger(__name__)
TASK_DIR = Path(__file__).resolve().parents[1] / "vision" / "tasks" / "mmvu_mcq_strict"
SOURCE_TASK = "mmvu_mcq_local"
TASK = "mmvu_mcq_strict"


def _load_strict_utils():
    spec = importlib.util.spec_from_file_location("mmvu_mcq_strict_utils", TASK_DIR / "utils.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_docs(strict_utils) -> list[dict[str, Any]]:
    """Return the 625 MCQ docs in ``mmvu_mcq_local``'s order, so a stored ``doc_id`` indexes into them."""
    import datasets

    cache_dir = os.environ.get("LMMS_EVAL_DATASETS_CACHE")
    dataset = datasets.load_dataset("lmms-eval/MMVU", split="validation", cache_dir=cache_dir)
    return list(strict_utils.filter_multiple_choice(dataset))


def _response(record: dict[str, Any]) -> str:
    """The string lmms-eval scored: ``filtered_resps``, unwrapped from its list."""
    response = record["filtered_resps"]
    while isinstance(response, list):
        response = response[0] if response else ""
    return str(response)


def rescore(samples_path: Path, out_dir: Path, docs: list[dict[str, Any]], strict_utils) -> float:
    """Re-score one ``*_samples_mmvu_mcq_local.jsonl`` file into a new ``mmvu_mcq_strict`` run directory.

    Args:
        samples_path: An lmms-eval ``<timestamp>_samples_mmvu_mcq_local.jsonl`` file.
        out_dir: The new run directory to create (must not exist yet).
        docs: The MCQ docs from :func:`_load_docs`.
        strict_utils: The loaded ``mmvu_mcq_strict/utils.py`` module.

    Returns:
        The aggregated strict accuracy, in percent.

    Raises:
        ValueError: If a record does not match its doc, or the stock scorer does not reproduce a stored score.
    """
    from lmms_eval.tasks.mmvu.utils import mmvu_process_results as stock_process_results

    records = [json.loads(line) for line in samples_path.open()]
    if len(records) != len(docs):
        raise ValueError(f"{samples_path}: {len(records)} records, expected {len(docs)} MCQ docs")
    strict_scores = []
    for record in records:
        doc = docs[record["doc_id"]]
        stored = record["accuracy"]
        if stored["question_id"] != doc["id"] or doc["question"][:40] not in record["input"]:
            raise ValueError(f"{samples_path}: doc_id {record['doc_id']} does not match MMVU doc {doc['id']}")
        stock = stock_process_results(doc, [_response(record)])["accuracy"]
        for key in ("correct", "pred_answer", "category", "answer"):
            if stock[key] != stored[key]:
                raise ValueError(
                    f"{samples_path}: stock scorer gives {key}={stock[key]!r} for doc_id {record['doc_id']}, "
                    f"stored {stored[key]!r}; refusing to re-score a file it does not reproduce"
                )
        strict = strict_utils.mmvu_process_results_strict(doc, [_response(record)])["accuracy"]
        record["accuracy_stock"] = stored
        record["accuracy"] = strict
        strict_scores.append(strict)

    model_dir = out_dir / "gpu0" / samples_path.parent.name
    model_dir.mkdir(parents=True, exist_ok=False)
    stamp = samples_path.name.split("_samples_")[0]
    with (model_dir / f"{stamp}_samples_{TASK}.jsonl").open("w") as dst:
        for record in records:
            dst.write(json.dumps(record) + "\n")
    accuracy = strict_utils.mmvu_aggregate_results_val(strict_scores)
    stock_accuracy = 100 * sum(r["accuracy_stock"]["correct"] for r in records) / len(records)
    payload = {
        "results": {TASK: {"alias": TASK, "accuracy,none": accuracy}},
        "n-samples": {TASK: {"original": len(records), "effective": len(records)}},
        "rescored_from": str(samples_path),
        "stock_accuracy": stock_accuracy,
    }
    (model_dir / f"{stamp}_results.json").write_text(json.dumps(payload, indent=2))
    return accuracy


def main() -> None:
    """Re-score each (samples file, output dir) pair given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pairs", nargs="+", help="SAMPLES_JSONL OUT_DIR pairs")
    args = parser.parse_args()
    if len(args.pairs) % 2:
        parser.error("arguments must be SAMPLES_JSONL OUT_DIR pairs")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    strict_utils = _load_strict_utils()
    docs = _load_docs(strict_utils)
    for samples, out in zip(args.pairs[::2], args.pairs[1::2]):
        samples_path = Path(samples)
        if not samples_path.name.endswith(f"_samples_{SOURCE_TASK}.jsonl"):
            raise ValueError(f"{samples}: not a {SOURCE_TASK} samples file")
        accuracy = rescore(samples_path, Path(out), docs, strict_utils)
        LOGGER.info("%s: strict acc %.2f -> %s", samples, accuracy, out)


if __name__ == "__main__":
    main()
