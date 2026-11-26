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

"""Re-score stored CC-OCR multi-scene samples without the Chinese subsets, as ``cc_ocr_multi_scene_ocr_nozh``.

CC-OCR's multi-scene track has 13 subsets; five are Chinese (``zh_scene``, ``zh_doc``, ``zh_vertical``,
``zh_handwriting``, ``zh_dense``: 750 of 2,750 docs). EuroVL evaluates English + EU languages only, so the
dashboard reports this number beside the official one. The metric is upstream's own: the mean over subsets of each
subset's per-doc F1 (``ocr_metric.compute_track_with_breakdown``), here over the 8 remaining subsets.

This first recomputes the official macro F1 from every stored record and refuses the file unless it matches the
run's ``results.json``, then writes a new run directory shaped like an lmms-eval one::

    <out_dir>/gpu0/<model dir>/<timestamp>_results.json      {"results": {"cc_ocr_multi_scene_ocr_nozh": ...}}
    <out_dir>/gpu0/<model dir>/<timestamp>_samples_cc_ocr_multi_scene_ocr_nozh.jsonl

The samples file keeps only the non-Chinese records; the source run directory is never touched. Usage::

    python evals/common/rescore_cc_ocr_nozh.py SAMPLES_JSONL OUT_DIR [SAMPLES_JSONL OUT_DIR ...]
"""

import argparse
import ast
import json
import logging
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger(__name__)
METRIC_FIELD = "macro_f1"
CHINESE_SUBSETS = {"zh_scene", "zh_doc", "zh_vertical", "zh_handwriting", "zh_dense"}
TOLERANCE = 1e-6


def _payload(record: dict[str, Any]) -> dict[str, Any]:
    """The per-doc scorer payload (pred, gt, subset, track); stored as a dict or its repr."""
    value = record[METRIC_FIELD]
    return value if isinstance(value, dict) else ast.literal_eval(value)


def rescore(samples_path: Path, out_dir: Path) -> tuple[float, float]:
    """Re-score one CC-OCR multi-scene samples file into a new ``..._nozh`` run directory.

    Args:
        samples_path: An lmms-eval ``<timestamp>_samples_cc_ocr_multi_scene_ocr[_local].jsonl`` file.
        out_dir: The new run directory to create (must not exist yet).

    Returns:
        ``(official macro F1, non-Chinese macro F1)``, both in percent.

    Raises:
        ValueError: If the recomputed official score does not match the stored one, or subsets are missing.
    """
    from lmms_eval.tasks.cc_ocr.evaluators.ocr_metric import compute_track_with_breakdown

    task = samples_path.name.split("_samples_")[1][: -len(".jsonl")]
    stamp = samples_path.name.split("_samples_")[0]
    results_json = json.loads((samples_path.parent / f"{stamp}_results.json").read_text())
    stored = results_json["results"][task]["macro_f1,none"]

    records = [json.loads(line) for line in samples_path.open()]
    payloads = [_payload(r) for r in records]
    official = compute_track_with_breakdown(payloads)["macro_f1"]
    if abs(official - stored) > TOLERANCE:
        raise ValueError(f"{samples_path}: recomputed macro F1 {official:.6f} != stored {stored:.6f}; refusing")
    subsets = {p["subset"] for p in payloads}
    if not CHINESE_SUBSETS <= subsets:
        raise ValueError(f"{samples_path}: missing Chinese subsets {sorted(CHINESE_SUBSETS - subsets)}; partial run?")

    kept = [r for r, p in zip(records, payloads) if p["subset"] not in CHINESE_SUBSETS]
    breakdown = compute_track_with_breakdown([p for p in payloads if p["subset"] not in CHINESE_SUBSETS])

    new_task = "cc_ocr_multi_scene_ocr_nozh"
    model_dir = out_dir / "gpu0" / samples_path.parent.name
    model_dir.mkdir(parents=True, exist_ok=False)
    with (model_dir / f"{stamp}_samples_{new_task}.jsonl").open("w") as dst:
        for record in kept:
            dst.write(json.dumps(record, ensure_ascii=False) + "\n")
    payload = {
        "results": {new_task: {"alias": new_task, "macro_f1,none": breakdown["macro_f1"]}},
        "n-samples": {new_task: {"original": len(kept), "effective": len(kept)}},
        "rescored_from": str(samples_path),
        "official_macro_f1": official,
        "subsets": breakdown["subsets"],
    }
    (model_dir / f"{stamp}_results.json").write_text(json.dumps(payload, indent=2))
    return 100 * official, 100 * breakdown["macro_f1"]


def main() -> None:
    """Re-score each (samples file, output dir) pair given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pairs", nargs="+", help="SAMPLES_JSONL OUT_DIR pairs")
    args = parser.parse_args()
    if len(args.pairs) % 2:
        parser.error("arguments must be SAMPLES_JSONL OUT_DIR pairs")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for samples, out in zip(args.pairs[::2], args.pairs[1::2]):
        official, nozh = rescore(Path(samples), Path(out))
        LOGGER.info("%s: official %.2f, without Chinese %.2f -> %s", samples, official, nozh, out)


if __name__ == "__main__":
    main()
