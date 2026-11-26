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
"""Merge a doc-sharded OCRBench v2 run into one English-only scored run, re-scoring text spotting.

Two reasons a run needs this before the dashboard can read it:

1. ``SHARD_TASK=ocrbench_v2_en_local`` splits the 7,400 English docs over 4 GPUs with ``--offset/--limit``. Each
   shard's results.json aggregates only its own 1,850 docs, and the exporter does not merge doc shards. The English
   score is upstream's ``calculate_average_score(ENGLISH_TASKS, ...)``, an item-weighted mean over the English buckets,
   so it must be recomputed over all 7,400 per-doc scores, not averaged from shard scores.
2. Until 2026-11-09 the ``bench`` env lacked ``Polygon`` (Polygon3), which upstream's text-spotting scorer imports.
   Every "text spotting en" doc (200) printed ``No module named 'Polygon'`` and scored 0 for every model, including the
   2026-10-03 Qwen3-VL-2B run. Spotting docs are re-scored here with upstream's own ``ocrbench_v2_process_results``.

Every other stored score is trusted only after a check: ``--verify`` re-scores a random sample of non-spotting docs
with the same upstream function and aborts on any mismatch.

A full 10,000-doc run (task ``ocrbench_v2_local``) is reduced to its English docs and its doc ids are remapped to the
English-only order, so it pairs on ``doc_id`` with ``ocrbench_v2_en_local`` runs.

Usage (login node; the dataset is cached; Polygon3 installed in the env)::

    python evals/common/merge_ocrbench_v2_shards.py RUN_DIR [RUN_DIR ...] OUT_DIR [--verify 200]
"""

import argparse
import glob
import importlib.util
import json
import logging
import os
import random
import sys
import time


logger = logging.getLogger(__name__)

EN_TASK = "ocrbench_v2_en_local"
FULL_TASK = "ocrbench_v2_local"
N_EN = 7400
SPOTTING = "text spotting en"
LOCAL_UTILS = os.path.join(os.path.dirname(__file__), "..", "vision", "tasks", "ocrbench_v2_local", "utils.py")


def _load_local_utils():
    """Import the task's utils.py: upstream scoring plus our NLTK edit-distance fix (same code the jobs ran)."""
    spec = importlib.util.spec_from_file_location("ocrbench_v2_local_utils", LOCAL_UTILS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _english_docs():
    """Return the English docs in ocrbench_v2_en_local order, and a map from full-dataset index to that order."""
    import datasets

    # The default datasets cache ($HF_HOME/datasets), which holds the complete build. Do not point cache_dir at
    # $LMMS_EVAL_DATASETS_CACHE: its OCRBench v2 build is incomplete (1 of 3 Arrow shards), so load_dataset tries to
    # finish it and blocks on that build's lock.
    ds = datasets.load_dataset("ling99/OCRBench_v2", split="test")
    ds = ds.remove_columns([c for c in ds.column_names if c == "image"])
    kinds = ds["type"]
    full_idx = [i for i, k in enumerate(kinds) if k.endswith(" en")]
    if len(full_idx) != N_EN:
        raise ValueError(f"expected {N_EN} English docs, dataset has {len(full_idx)}")
    return ds.select(full_idx), {f: e for e, f in enumerate(full_idx)}


def _read_shards(run_dirs):
    """All sample records of the run(s), keyed by the task's own doc_id, plus the task name and shard results.json files.

    Several run dirs are one model split over several jobs (e.g. TowerVision: SHARD_BASE=0 and 3700, 8 shards in all).
    """
    files = sorted(f for d in run_dirs for f in glob.glob(os.path.join(d, "gpu*", "*", "*samples_ocrbench_v2*.jsonl")))
    if not files:
        raise FileNotFoundError(f"no OCRBench v2 samples under {run_dirs}")
    tasks = {os.path.basename(f).split("_samples_", 1)[1].rsplit(".jsonl", 1)[0] for f in files}
    if len(tasks) != 1 or next(iter(tasks)) not in (EN_TASK, FULL_TASK):
        raise ValueError(f"unexpected task(s) {tasks}")
    records = {}
    for f in files:
        for line in open(f):
            r = json.loads(line)
            prev = records.get(r["doc_id"])
            if (
                prev is not None
                and prev["ocrbench_v2_accuracy"]["prediction"] != r["ocrbench_v2_accuracy"]["prediction"]
            ):
                raise ValueError(f"doc_id {r['doc_id']} appears twice with different predictions")
            records[r["doc_id"]] = r
    results = sorted(f for d in run_dirs for f in glob.glob(os.path.join(d, "gpu*", "*", "*results.json")))
    return records, next(iter(tasks)), files, results


def merge(run_dirs, out_dir, verify, seed):
    """Merge one model's run dir(s); return the English score (0-1)."""
    utils = _load_local_utils()
    import Polygon  # noqa: F401  (fail early: without it upstream's spotting scorer prints an error and returns 0)

    en_docs, full_to_en = _english_docs()
    records, task, sample_files, result_files = _read_shards(run_dirs)

    merged = {}
    for doc_id, r in records.items():
        e = doc_id if task == EN_TASK else full_to_en.get(doc_id)
        if e is None:
            continue  # a Chinese doc of a full run
        merged[e] = r
    missing = sorted(set(range(N_EN)) - set(merged))
    if missing:
        raise ValueError(f"{len(missing)} English docs missing (first: {missing[:5]}); not merging a partial run")

    def rescore(e):
        doc = en_docs[e]
        if doc["type"] != merged[e]["ocrbench_v2_accuracy_en"]["question_type"]:
            raise ValueError(
                f"doc {e}: stored type {merged[e]['ocrbench_v2_accuracy_en']['question_type']!r} != dataset {doc['type']!r}"
            )
        pred = merged[e]["ocrbench_v2_accuracy_en"]["prediction"]
        return utils.ocrbench_v2_process_results(doc, [pred])["ocrbench_v2_accuracy_en"]["score"]

    others = [e for e in merged if merged[e]["ocrbench_v2_accuracy_en"]["question_type"] != SPOTTING]
    checked = random.Random(seed).sample(others, min(verify, len(others)))
    t0 = time.time()
    for e in checked:
        stored = merged[e]["ocrbench_v2_accuracy_en"]["score"]
        if abs(rescore(e) - stored) > 1e-9:
            raise ValueError(
                f"doc {e} ({merged[e]['ocrbench_v2_accuracy_en']['question_type']}): stored score {stored} does not reproduce"
            )
    logger.info("verified %d non-spotting docs reproduce their stored score (%.0fs)", len(checked), time.time() - t0)

    spot = [e for e in merged if merged[e]["ocrbench_v2_accuracy_en"]["question_type"] == SPOTTING]
    before = sum(merged[e]["ocrbench_v2_accuracy_en"]["score"] for e in spot)
    for e in spot:
        s = rescore(e)
        for key in ("ocrbench_v2_accuracy", "ocrbench_v2_accuracy_en", "ocrbench_v2_accuracy_cn"):
            if key in merged[e]:
                merged[e][key]["score"] = s
    after = sum(merged[e]["ocrbench_v2_accuracy_en"]["score"] for e in spot)
    logger.info("text spotting: %d docs, mean %.4f -> %.4f", len(spot), before / len(spot), after / len(spot))

    payloads = [merged[e]["ocrbench_v2_accuracy_en"] for e in range(N_EN)]
    score = utils.ocrbench_v2_aggregate_accuracy_en(payloads, None)

    model_sub = os.path.basename(os.path.dirname(sample_files[0]))
    # gpu0/<model>/: the layout the dashboard exporter's sample glob (gpu*/*/*_samples_<task>.jsonl) reads, so the
    # merged run gets traces and n_docs. A "merged/" subdir left both empty (2026-11-10 dashboard build).
    dest = os.path.join(out_dir, "gpu0", model_sub)
    os.makedirs(dest, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(dest, f"{stamp}_samples_{EN_TASK}.jsonl"), "w") as f:
        for e in range(N_EN):
            r = dict(merged[e])
            r["doc_id"] = e
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    base = json.load(open(result_files[0]))
    cfg = (base.get("configs") or {}).get(task, {})
    cfg = dict(cfg, task=EN_TASK)
    out = {
        "results": {
            EN_TASK: {
                "alias": EN_TASK,
                "ocrbench_v2_accuracy_en,none": score,
                "ocrbench_v2_accuracy_en_stderr,none": "N/A",
            }
        },
        "configs": {EN_TASK: cfg},
        "n-samples": {EN_TASK: {"original": N_EN, "effective": N_EN}},
        "config": base.get("config", {}),
        "merged_from": sorted(sample_files),
        "merge_note": (
            f"{os.path.basename(__file__)}: {len(sample_files)} shard file(s) of task {task} -> {N_EN} English docs; "
            f"{len(spot)} text-spotting docs re-scored with Polygon (mean {before / len(spot):.4f} -> {after / len(spot):.4f}); "
            f"{len(checked)} other docs verified to reproduce."
        ),
    }
    with open(os.path.join(dest, f"{stamp}_results.json"), "w") as f:
        json.dump(out, f, indent=1)
    logger.info("%s: English %.2f -> %s", run_dirs, 100 * score, dest)
    return score


def main():
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "paths", nargs="+", help="RUN_DIR [RUN_DIR ...] OUT_DIR (several run dirs = one model split over jobs)"
    )
    parser.add_argument(
        "--verify", type=int, default=200, help="non-spotting docs to re-score as a reproduction check"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if len(args.paths) < 2:
        parser.error("need at least one RUN_DIR and an OUT_DIR")
    run_dirs, out_dir = args.paths[:-1], args.paths[-1]
    if os.path.exists(out_dir):
        sys.exit(f"{out_dir} exists; refusing to overwrite")
    merge(run_dirs, out_dir, args.verify, args.seed)


if __name__ == "__main__":
    main()
