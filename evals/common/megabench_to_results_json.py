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
"""Write a scored MEGA-Bench Coding run into the ``results.json`` shape the eval dashboard exporter reads.

MEGA-Bench is scored in two stages: lmms-eval's ``megabench_coding_core`` task only writes a submission JSON (its
own ``*_results.json`` carries no score), and MEGA-Bench's evaluator scores that submission offline
(``evals/vision/tasks/megabench_coding/README.md``). This adapter reads the evaluator output
(``megabench_core_data_with_scores.json``) and writes ``megabench_coding_results.json`` into the run directory with
one task, ``megabench_coding``, so ``evals/common/build_site_data.py`` picks it up like any lmms-eval run.

The task name differs from the generation task on purpose: the run directory already holds lmms-eval's
``*_results.json`` for ``megabench_coding_core`` (submission only), and the exporter merges every results file in a
directory by task name, so reusing that name would let whichever file sorts last win.

Metrics (0-100, macro mean over tasks, as MEGA-Bench reports):
- ``macro_mean,none``: the headline, over every scored task except ``--exclude`` (the contaminated
  ``latex_complex_formula_convertion`` by default);
- ``macro_mean_no_exec,none`` / ``macro_mean_exec,none``: the same split by whether the task executes model code;
- ``excluded_<task>,none``: each excluded task's score, kept for reference.

Refuses to write when a task in the headline set is missing from the scores, or when the scores were produced
without the code-execution tasks (a no-exec scoring silently drops 8 tasks and would inflate nothing but change
the denominator).

Usage (login node, no GPU)::

    python evals/common/megabench_to_results_json.py --scores <out_dir>/megabench_core_data_with_scores.json \
        --run-dir <results root>/megabench_coding_<tag>_vision_<ts>
"""

import argparse
import json
import logging
from pathlib import Path


LOGGER = logging.getLogger(__name__)

TASK = "megabench_coding"
# The 29 MEGA-Bench core tasks under the Coding taxonomy root (breakdown/all_task_meta.json).
CODING_TASKS = frozenset(
    {
        "code_add_tag",
        "code_error_line_identification",
        "code_execution",
        "code_match_problem",
        "code_output_result",
        "code_programming_extremely_hard",
        "code_programming_test_advanced",
        "code_programming_test_easy",
        "code_programming_test_hard",
        "code_retrieval",
        "code_solution_compare",
        "code_translation_Python",
        "code_translation_advanced",
        "code_translation_easy",
        "code_translation_hard",
        "code_visualization_output_understanding",
        "flowchart_code_generation",
        "latex_complex_formula_convertion",
        "media_recommend_solutions_stackoverflow",
        "ocr_math_equation",
        "ocr_math_text_latex",
        "ocr_table_to_csv",
        "ocr_table_to_html",
        "ocr_table_to_latex",
        "ocr_table_to_markdown",
        "stackoverflow_debug_QA",
        "symbolic_graphics_programs_computer_aided_design",
        "symbolic_graphics_programs_scalable_vector_graphics",
        "webpage_code_understanding",
    }
)
# Tasks scored by program_judge, which executes the model's Python.
EXEC_TASKS = frozenset(
    {
        "code_programming_extremely_hard",
        "code_programming_test_advanced",
        "code_programming_test_easy",
        "code_programming_test_hard",
        "code_translation_Python",
        "code_translation_advanced",
        "code_translation_easy",
        "code_translation_hard",
    }
)
# 12/17 test items are in the SFT mixture (image/ocr/latexformulas); checked 2026-10-17.
DEFAULT_EXCLUDE = ("latex_complex_formula_convertion",)


def task_scores(scores_path: Path) -> dict[str, tuple[float, int]]:
    """Per-task mean query score (0-100) and query count from MEGA-Bench's evaluator output.

    Args:
        scores_path: ``megabench_core_data_with_scores.json`` written by the evaluator.

    Returns:
        Mapping of task name to ``(score, n_queries)``. Negative query scores (the evaluator's "not scored"
        marker) count as 0, matching the evaluator's own task sum.
    """
    payload = json.loads(scores_path.read_text())
    out: dict[str, tuple[float, int]] = {}
    for task in payload["data"]:
        queries = task["query_response"]
        values = [max(q["scores"]["query"], 0.0) for q in queries]
        out[task["task_name"]] = (100.0 * sum(values) / len(values), len(values))
    return out


def build_results(per_task: dict[str, tuple[float, int]], exclude: set[str]) -> dict[str, float]:
    """Headline and split macro means, refusing an incomplete task set.

    Args:
        per_task: Output of :func:`task_scores`.
        exclude: Tasks left out of the headline (reported separately).

    Returns:
        The ``megabench_coding`` metric dictionary.

    Raises:
        ValueError: If a Coding task outside ``exclude`` has no score, or an unknown task is present.
    """
    unknown = set(per_task) - CODING_TASKS
    if unknown:
        raise ValueError(f"scores contain non-Coding tasks: {sorted(unknown)}")
    missing = CODING_TASKS - exclude - set(per_task)
    if missing:
        raise ValueError(
            f"scores lack {len(missing)} Coding task(s): {sorted(missing)}. Score with --allow-exec "
            "(code-execution tasks) and without excluding headline tasks."
        )

    def macro(names: set[str]) -> float:
        return sum(per_task[n][0] for n in names) / len(names)

    headline = CODING_TASKS - exclude
    metrics = {
        "macro_mean,none": macro(headline),
        "macro_mean_no_exec,none": macro(headline - EXEC_TASKS),
        "macro_mean_exec,none": macro(headline & EXEC_TASKS),
        "num_tasks,none": float(len(headline)),
        "num_queries,none": float(sum(per_task[n][1] for n in headline)),
    }
    for name in sorted(exclude & set(per_task)):
        metrics[f"excluded_{name},none"] = per_task[name][0]
    return metrics


def main() -> None:
    """Parse arguments, compute the metrics and write the results file into the run directory."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scores", type=Path, required=True, help="megabench_core_data_with_scores.json")
    parser.add_argument("--run-dir", type=Path, required=True, help="the lmms-eval run directory to write into")
    parser.add_argument(
        "--exclude", default=",".join(DEFAULT_EXCLUDE), help="comma-separated tasks left out of the headline"
    )
    parser.add_argument("--check", action="store_true", help="print the metrics, write nothing")
    args = parser.parse_args()

    if not args.run_dir.is_dir():
        raise SystemExit(f"no such run directory: {args.run_dir}")
    metrics = build_results(task_scores(args.scores), set(filter(None, args.exclude.split(","))))
    for key, value in metrics.items():
        LOGGER.info("%-50s %8.2f", key, value)
    if args.check:
        return
    out = args.run_dir / "megabench_coding_results.json"
    payload = {
        "results": {TASK: metrics},
        "config": {"source_scores": str(args.scores), "excluded": sorted(set(args.exclude.split(",")) - {""})},
    }
    out.write_text(json.dumps(payload, indent=2) + "\n")
    LOGGER.info("wrote %s", out)


if __name__ == "__main__":
    main()
