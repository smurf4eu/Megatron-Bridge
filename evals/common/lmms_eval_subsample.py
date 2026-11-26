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

"""Run lmms-eval on a fixed random subsample of each task, for cheap progress tracking between checkpoints.

Why this exists: lmms-eval's ``--limit`` takes a CONTIGUOUS slice (``api/task.py:536``,
``sliced_instances = instances[:og_limit]``), not a random one. Most of these datasets are grouped by source,
subtask or document, so the first N rows are one narrow slice of the benchmark -- a VlmsAreBlind ``--limit 20``
run came back entirely "Subway Connections". A contiguous slice is fine as a smoke test and useless as a
progress signal, because it moves for reasons that have nothing to do with the model.

The sample is deterministic in ``(seed, task name, subsample size, split size)`` and nothing else. It does NOT
depend on run order, model, GPU assignment or how many tasks share a job, so every checkpoint is scored on
exactly the same documents and two runs are comparable. Changing the split size (a dataset revision) or the
size/seed deliberately changes the sample.

Usage (normally via ``SUBSAMPLE_N`` in ``evals/vision/slurm/run_lmms_eval.sh``, not by hand):
    SUBSAMPLE_N=200 [SUBSAMPLE_SEED=1234] python evals/common/lmms_eval_subsample.py <lmms_eval args...>

These numbers are an intermediate signal, never a reported benchmark result: the run directory is tagged
``_sub<N>`` and ``fill_results_sheet.py`` refuses such runs, the same way it refuses ``--limit`` runs.
"""

import hashlib
import os
import sys


def _indices(task_name: str, n_docs: int, size: int, seed: int) -> list[int]:
    """Pick ``size`` distinct document indices out of ``n_docs``, reproducibly.

    Seeded from a hash of the inputs rather than the global RNG so the draw cannot be perturbed by anything
    else the process does (dataset loading, model init and vLLM all consume randomness before this runs).
    """
    import random

    key = f"{seed}|{task_name}|{size}|{n_docs}"
    digest = hashlib.sha256(key.encode()).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    return sorted(rng.sample(range(n_docs), size))


def install(size: int, seed: int) -> None:
    """Patch ConfigurableTask.download so each eval split is cut to a fixed random subsample."""
    from lmms_eval.api.task import ConfigurableTask

    original_download = ConfigurableTask.download

    def download(self, *args, **kwargs):
        original_download(self, *args, **kwargs)
        config = self.config
        # Only the splits actually evaluated. fewshot/training splits are left whole: shrinking them would
        # change the prompt rather than the sample, which is a different (and unwanted) intervention.
        eval_splits = {s for s in (config.test_split, config.validation_split) if s}
        task_name = getattr(config, "task", None) or self.__class__.__name__

        for split in list(getattr(self, "dataset", {}) or {}):
            if split not in eval_splits:
                continue
            n_docs = len(self.dataset[split])
            if n_docs <= size:
                print(f"[subsample] {task_name}:{split} has {n_docs} <= {size} docs, keeping all", flush=True)
                continue
            idx = _indices(task_name, n_docs, size, seed)
            self.dataset[split] = self.dataset[split].select(idx)
            # dataset_no_image is a parallel copy that process_results indexes by the SAME doc id, so it has to
            # be cut with the SAME indices or every result is attributed to the wrong document.
            no_image = getattr(self, "dataset_no_image", None)
            if no_image is not None and split in no_image and len(no_image[split]) == n_docs:
                no_image[split] = no_image[split].select(idx)
            print(f"[subsample] {task_name}:{split} {n_docs} -> {size} docs (seed={seed})", flush=True)

    ConfigurableTask.download = download


def main() -> None:
    """Install the subsampling patch, then hand off to lmms-eval's own CLI unchanged."""
    size = int(os.environ["SUBSAMPLE_N"])
    seed = int(os.environ.get("SUBSAMPLE_SEED", "1234"))
    if size <= 0:
        raise SystemExit("SUBSAMPLE_N must be a positive integer")
    install(size, seed)
    print(f"[subsample] active: {size} docs/task, seed {seed}", flush=True)

    from lmms_eval.__main__ import cli_evaluate

    sys.argv = ["lmms_eval"] + sys.argv[1:]
    cli_evaluate()


if __name__ == "__main__":
    main()
