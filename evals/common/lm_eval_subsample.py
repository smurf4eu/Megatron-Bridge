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

"""Run lm-evaluation-harness on a fixed random subsample of each task (text twin of ``lmms_eval_subsample.py``).

Why: lm-eval's ``--limit`` is a CONTIGUOUS slice (``api/task.py``: ``sliced_instances = instances[:og_limit]``),
exactly like lmms-eval's, so it cannot serve as a progress signal on grouped benchmarks. It matters most here:
MMLU-ProX and MMMLU are split into dozens of subject subtasks, so the first N rows of any one of them is a
single subject, not a sample of the benchmark.

lm-eval already supports this natively -- ``evaluate()`` takes ``samples: dict[task, list[int]]`` -- it just
has no CLI flag. This wrapper supplies that argument and otherwise leaves lm-eval untouched.

The injection point must be ``evaluate()``, not ``Task.build_all_requests``. ``evaluate`` consumes ``samples``
in TWO places that have to agree: once to build each task's requests, and again for the ``doc_iterator`` that
walks documents while scoring (where it also maps positions back through ``doc_id_true = indices[doc_id]``).
Supplying it only to ``build_all_requests`` builds requests for the sampled documents while the scoring loop
still iterates over all of them, so ``instances_by_doc_id[doc_id]`` comes back empty for every unsampled
document and ``process_results`` dies on ``result = results[0]`` with ``IndexError: list index out of range``
(job 2148953, all 4 GPUs).

The draw is keyed on ``(seed, task name, size, doc count)`` and nothing else -- not run order, not model, not
GPU -- so every checkpoint is scored on identical documents and two runs are comparable. It is the same keying
as the vision subsampler, so a task evaluated in both harnesses would pick the same indices.

``limit`` and ``samples`` are mutually exclusive in lm-eval (it raises if both are set), so ``--limit`` must not
be combined with this.

Usage (normally via ``SUBSAMPLE_N`` in ``evals/text/slurm/run_lm_eval.sh``):
    SUBSAMPLE_N=200 [SUBSAMPLE_SEED=1234] python evals/common/lm_eval_subsample.py <lm_eval args...>

These are an intermediate signal, never a reported benchmark result: the run directory is tagged ``_sub<N>`` and
``fill_results_sheet.py`` refuses such runs without ``--allow_subsample`` + ``--out``.
"""

import os
import sys


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lmms_eval_subsample import _indices  # noqa: E402  (shared keying, so both harnesses draw alike)


def install(size: int, seed: int) -> None:
    """Patch evaluator.evaluate to pass a fixed random ``samples`` map, so requests and scoring agree."""
    import lm_eval.evaluator as evaluator

    original = evaluator.evaluate

    def evaluate(*args, **kwargs):
        task_dict = kwargs.get("task_dict") or (args[1] if len(args) > 1 else None)
        if kwargs.get("samples") is None and kwargs.get("limit") is None and task_dict is not None:
            if "tasks" in task_dict:
                eval_tasks = task_dict.get("tasks", {})
            else:
                _groups, eval_tasks = evaluator._handle_back_comp(task_dict)
            samples = {}
            for name, task in eval_tasks.items():
                n_docs = len(task.eval_docs)
                if n_docs <= size:
                    print(f"[subsample] {name} has {n_docs} <= {size} docs, keeping all", flush=True)
                    continue
                samples[str(name)] = _indices(str(name), n_docs, size, seed)
                print(f"[subsample] {name} {n_docs} -> {size} docs (seed={seed})", flush=True)
            if samples:
                kwargs["samples"] = samples
        return original(*args, **kwargs)

    evaluator.evaluate = evaluate


def main() -> None:
    """Install the subsampling patch, then hand off to lm-eval's own CLI unchanged."""
    size = int(os.environ["SUBSAMPLE_N"])
    seed = int(os.environ.get("SUBSAMPLE_SEED", "1234"))
    if size <= 0:
        raise SystemExit("SUBSAMPLE_N must be a positive integer")
    install(size, seed)
    print(f"[subsample] active: {size} docs/task, seed {seed}", flush=True)

    from lm_eval.__main__ import cli_evaluate

    sys.argv = ["lm_eval"] + sys.argv[1:]
    cli_evaluate()


if __name__ == "__main__":
    main()
