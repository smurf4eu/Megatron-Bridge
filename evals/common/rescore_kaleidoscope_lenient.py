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

"""Re-score stored lmms-eval ``kaleidoscope_eu`` samples with the task's lenient extractor, with no GPU.

The paper's strict parser only reads ``{"choice": "B"}``; EuroVL-EuroLLM answers "B. 64" and loses 30% of its answers
as format errors. The task already carries a lenient fallback (``extract_choice(..., lenient=True)``, the shared MCQ
extractor) behind ``KALEIDOSCOPE_LENIENT_EXTRACTION``. This re-applies the task's own scorer twice: strict first, which
must reproduce every stored per-doc prediction, then lenient, written as task ``kaleidoscope_eu_lenient``::

    <out_dir>/gpu0/<model dir>/<timestamp>_results.json      {"results": {"kaleidoscope_eu_lenient": ...}}
    <out_dir>/gpu0/<model dir>/<timestamp>_samples_kaleidoscope_eu_lenient.jsonl

German lists the correct answer first in all 722 questions, so its answers come from a separate run of
``kaleidoscope_eu_de_shuffled`` (options shuffled per question) when one is given after a comma.

Usage (login node, HF_HUB_OFFLINE=1, the Kaleidoscope parquet + data.zip cached)::

    python evals/common/rescore_kaleidoscope_lenient.py PARQUET SAMPLES_JSONL[,DE_SHUFFLED_SAMPLES_JSONL] OUT_DIR [...]
"""

import argparse
import importlib.util
import json
import logging
import os
from pathlib import Path

import datasets


LOGGER = logging.getLogger(__name__)
TASK_DIR = Path(__file__).resolve().parents[1] / "vision" / "tasks" / "kaleidoscope_eu"
TASK = "kaleidoscope_eu_lenient"
METRICS = ("kaleidoscope_acc", "kaleidoscope_valid_acc", "kaleidoscope_format_error")


def _load_utils():
    spec = importlib.util.spec_from_file_location("kaleidoscope_eu_utils", TASK_DIR / "utils.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _score(utils, doc: dict, response: str, lenient: bool) -> dict:
    os.environ["KALEIDOSCOPE_LENIENT_EXTRACTION"] = "1" if lenient else "0"
    return utils.kaleidoscope_process_results(doc, [response])["kaleidoscope_acc"]


def _rescored(utils, docs: list[dict], samples_path: Path) -> list[dict]:
    """Lenient-rescore every sample of one file against ``docs``, flagging the answers only the lenient pass read."""
    out, mismatches = [], 0
    with samples_path.open() as src:
        for line in src:
            sample = json.loads(line)
            doc = docs[sample["doc_id"]]
            stored = sample["kaleidoscope_acc"]
            if str(doc["answer"]) != str(stored["answer"]):
                raise ValueError(
                    f"doc_id {sample['doc_id']}: dataset answer {doc['answer']} != stored {stored['answer']}"
                )
            response = sample["filtered_resps"]
            response = response[0] if isinstance(response, list) else response
            strict = _score(utils, doc, response, lenient=False)
            mismatches += str(strict["prediction"]) != str(stored["prediction"])
            lenient = _score(utils, doc, response, lenient=True)
            sample["lenient_recovered"] = bool((not strict["valid"]) and lenient["valid"])
            for name in METRICS:
                sample[name] = lenient
            out.append(sample)
    if mismatches:
        raise ValueError(f"{samples_path}: strict re-score disagrees with {mismatches} stored predictions")
    return out


def rescore(
    utils,
    docs: list[dict],
    samples_path: Path,
    out_dir: Path,
    de_docs: list[dict] | None = None,
    de_path: Path | None = None,
) -> dict[str, float]:
    """Re-score one ``*_samples_kaleidoscope_eu.jsonl`` file into a new run directory.

    Args:
        utils: The kaleidoscope_eu task module.
        docs: The task's documents in lmms-eval order (EU filter applied), indexed by ``doc_id``.
        samples_path: An lmms-eval ``<timestamp>_samples_kaleidoscope_eu.jsonl`` file.
        out_dir: The new run directory to create (must not exist yet).
        de_docs: ``kaleidoscope_eu_de_shuffled`` documents, in the same order as the German docs of ``docs``.
        de_path: That task's samples file. When given, its answers replace every German answer of ``samples_path``,
            each keeping the ``doc_id`` of the unshuffled question so traces stay paired across models.

    Returns:
        The aggregated lenient metrics.
    """
    model_dir = out_dir / "gpu0" / samples_path.parent.name
    model_dir.mkdir(parents=True, exist_ok=False)
    stamp = samples_path.name.split("_samples_")[0]
    samples = _rescored(utils, docs, samples_path)
    if de_path is not None:
        german_ids = [i for i, doc in enumerate(docs) if doc.get("language") == "de"]
        de_samples = _rescored(utils, de_docs, de_path)
        if len(de_samples) != len(german_ids):
            raise ValueError(f"{de_path}: {len(de_samples)} German samples, expected {len(german_ids)}")
        for sample in de_samples:
            sample["doc_id"] = german_ids[sample["doc_id"]]
        samples = [s for s in samples if s["kaleidoscope_acc"]["language_code"] != "de"] + de_samples
        samples.sort(key=lambda s: s["doc_id"])
    recovered = sum(sample["lenient_recovered"] for sample in samples)
    records = [sample["kaleidoscope_acc"] for sample in samples]
    with (model_dir / f"{stamp}_samples_{TASK}.jsonl").open("w") as dst:
        for sample in samples:
            dst.write(json.dumps(sample, default=str) + "\n")
    metrics = {
        "kaleidoscope_acc,none": utils.kaleidoscope_aggregate_accuracy(records),
        "kaleidoscope_valid_acc,none": utils.kaleidoscope_aggregate_valid_accuracy(records),
        "kaleidoscope_format_error,none": utils.kaleidoscope_aggregate_format_error(records),
    }
    payload = {
        "results": {TASK: {"alias": TASK, **metrics}},
        "n-samples": {TASK: {"original": len(records), "effective": len(records)}},
        "rescored_from": str(samples_path),
        "lenient_recovered": recovered,
    }
    (model_dir / f"{stamp}_results.json").write_text(json.dumps(payload, indent=2))
    LOGGER.info("%s: %d of %d answers recovered by the lenient extractor", samples_path.name, recovered, len(records))
    return metrics


def main() -> None:
    """Re-score each (samples file, output dir) pair given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("parquet", help="CohereLabs/kaleidoscope train parquet")
    parser.add_argument("pairs", nargs="+", help="SAMPLES_JSONL[,DE_SHUFFLED_SAMPLES_JSONL] OUT_DIR pairs")
    args = parser.parse_args()
    if len(args.pairs) % 2:
        parser.error("arguments must be SAMPLES_JSONL[,DE_SHUFFLED_SAMPLES_JSONL] OUT_DIR pairs")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    utils = _load_utils()
    dataset = datasets.load_dataset("parquet", data_files=args.parquet, split="train")
    docs = list(utils.kaleidoscope_eu_process_docs(dataset))
    de_docs = list(utils.kaleidoscope_eu_de_shuffled_process_docs(dataset))
    for samples, out in zip(args.pairs[::2], args.pairs[1::2]):
        main_path, _, de_path = samples.partition(",")
        metrics = rescore(utils, docs, Path(main_path), Path(out), de_docs, Path(de_path) if de_path else None)
        LOGGER.info(
            "%s: acc %.2f  format errors %.2f%% -> %s",
            samples,
            metrics["kaleidoscope_acc,none"],
            metrics["kaleidoscope_format_error,none"],
            out,
        )


if __name__ == "__main__":
    main()
