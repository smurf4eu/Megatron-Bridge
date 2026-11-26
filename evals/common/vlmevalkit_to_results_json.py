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

"""Convert a finished VLMEvalKit run into the ``results.json`` shape the eval dashboard exporter reads.

``evals/common/build_site_data.py`` only understands lmms-eval / lm-eval output: it globs ``*results.json``
and ``results_*.json`` under each run directory and expects ``{"results": {task: {"<metric>,<filter>": value}}}``
(see ``read_results_dir`` and ``_metric_value``). VLMEvalKit writes nothing of the sort -- it writes
``<work_dir>/<model>/[<eval_id>/]status.json`` with a ``datasets`` dict plus a per-dataset score CSV -- so no
VLMEvalKit benchmark has ever reached the dashboard. This script is the adapter: it reads a VLMEvalKit work
dir and writes one ``vlmevalkit_results.json`` into it, after which the run dir is indistinguishable from an
lmms-eval one as far as the exporter is concerned and can be named in ``evals/site/runs.yaml`` like any other.

Score extraction REUSES ``fill_vlmevalkit_results`` (``resolve_metric``, ``load_csv_score``, ``load_scores``,
``load_failures``, ``VLMEVALKIT_METRICS``, ``CSV_FALLBACK_METRICS``) rather than reimplementing it: those
functions encode traps that were paid for in real runs. Three things are layered on top of them:

1.  **``primary_metric`` is sometimes absent on a fully successful run.** ``CSV_FALLBACK_METRICS`` documents
    We-Math (job 2146074: 0/1740 infer failures, a full score table in the log, a ``*_score.csv`` on disk, and
    ``primary_metric: None`` / ``error_message: None`` in status.json -- indistinguishable from a failure if
    you only read status.json). The score then has to come out of the score CSV. :data:`VLMEVALKIT_TASKS`
    carries a ``csv_column`` for every dataset where that can happen.

2.  **``primary_metric`` is sometimes present and WRONG.** VLMEvalKit picks it heuristically
    (``vlmeval/dataset/image_base.py:_choose_primary_metric_key``) and scores any key ending in ``overall``
    highest. ChartMimic's score table has an ``overall`` column defined as ``(average + gpt_score) / 2``; with
    the LLM judge disabled (``CHARTMIMIC_RULE_ONLY=1``, which pins every ``high_level.score`` to ``0.0``) that
    is **exactly half the rule-based score**, and it is reported with no error of any kind. So a dataset may
    pin ``metric_key`` here, which overrides whatever ``primary_metric`` claims. ChartMimic pins
    ``split=all|average``.

3.  **"Looks successful, reports nothing" is a hard failure.** A dataset whose status entry carries a real
    ``error_message`` is skipped with a warning (the run was partial, and that is visible). A dataset that
    reports no usable metric key, no readable CSV column AND no error is the silent mode this script exists to
    prevent: it aborts with a message naming the dataset, the keys that were present and the CSV files that
    were searched. Nothing is written.

Scale: VLMEvalKit mixes 0-1 fractions (MMBench ``split=dev|Overall`` = 0.7546) and 0-100 values
(HallusionBench ``Avg`` = 44.18) with nothing in the output saying which, so the scale is pinned per dataset
in :data:`VLMEVALKIT_TASKS` and checked against ``VLMEVALKIT_METRICS`` by :func:`check_registry`. Values are
emitted already on 0-100, because the exporter's ``_to_percent`` multiplies anything ``<= 1.0`` by 100; a
scaled value that still lands at or below 1.0 is therefore warned about loudly, since the exporter would
silently inflate it 100x.

Usage (login node, no GPU)::

    python evals/common/vlmevalkit_to_results_json.py --work-dir <vlmevalkit run dir>
    python evals/common/vlmevalkit_to_results_json.py --work-dir <vlmevalkit run dir> --check   # write nothing
    python evals/common/vlmevalkit_to_results_json.py --self-check                              # synthetic fixture

The written file lands at ``<work_dir>/vlmevalkit_results.json`` and is picked up by the exporter's
``*results.json`` glob. Note that VLMEvalKit stores no ``*_samples_<task>.jsonl``, so the dashboard's
``n_docs`` stays null and the paired-trace view has nothing to pair -- the score reaches the dashboard, the
trace viewer does not.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parent))
from fill_vlmevalkit_results import (  # noqa: E402
    CSV_FALLBACK_METRICS,
    VLMEVALKIT_METRICS,
    load_csv_score,
    load_failures,
    load_scores,
    resolve_metric,
)


LOGGER = logging.getLogger("vlmevalkit_to_results_json")

#: Name of the file written into the work dir. It must end in ``results.json`` so that
#: ``build_site_data.read_results_dir``'s ``rglob("*results.json")`` finds it.
RESULTS_FILENAME = "vlmevalkit_results.json"

#: Filter suffix written after every metric name. ``build_site_data._metric_value`` splits a key on the first
#: comma and compares the metric part EXACTLY (a prefix test once reported 100x a standard error as a score),
#: then prefers the ``,none`` filter when a metric exists under several. Emitting ``,none`` is therefore the
#: one spelling that is unambiguous from both ends.
METRIC_FILTER = "none"


@dataclasses.dataclass(frozen=True)
class DatasetSpec:
    """How one VLMEvalKit dataset becomes one dashboard task.

    Attributes:
        task: Task key written into ``results.json`` and named under ``benchmarks:`` in ``runs.yaml``.
        metric: Metric name written into ``results.json`` as ``"<metric>,none"`` and named as ``metric:``
            in the ``runs.yaml`` stanza.
        scale: Factor turning the raw VLMEvalKit value into a 0-100 percentage (1 or 100).
        metric_key: Exact ``metrics`` key to read, overriding ``primary_metric``. ``None`` trusts
            ``primary_metric``. Pin this whenever VLMEvalKit's heuristic picks a key that is not the number
            the benchmark is quoted by.
        csv_column: Column of the per-dataset ``*_<dataset>_*.csv`` holding the headline number, used when
            no usable metric key exists in status.json. ``None`` means no CSV fallback is known.
        note: Why this entry looks the way it does; copied into the written file's provenance block.
    """

    task: str
    metric: str
    scale: float
    metric_key: str | None = None
    csv_column: str | None = None
    note: str = ""


# ChartMimic's evaluate() returns one row per ``split`` ("all" first, then one per chart task) with the
# columns example_count / exec_rate / text_score / layout_score / chart_type_score / color_score / average /
# gpt_score / overall, which VLMEvalKit flattens into ``split=<row>|<column>`` metric keys. ``average`` is the
# mean of the four rule-based F1 scores and is already on 0-100 (compute_metrics multiplies each by 100);
# ``overall`` is ``(average + gpt_score) / 2`` and is half of it whenever the judge is off. Every ChartMimic
# subset shares one evaluate(), so they share one spec; the names are VLMEvalKit's own DATASET_URL keys.
_CHARTMIMIC_SUBSETS = (
    "ChartMimic_v1_customized",
    "ChartMimic_v1_direct",
    "ChartMimic_v2_customized",
    "ChartMimic_v2_customized_600",
    "ChartMimic_v2_customized_1800",
    "ChartMimic_v2_direct",
    "ChartMimic_v2_direct_600",
    "ChartMimic_v2_direct_1800",
)

_CHARTMIMIC_NOTE = (
    "rule-only run (CHARTMIMIC_RULE_ONLY=1): gpt_score is pinned to 0.0, so 'overall' = average/2. "
    "VLMEvalKit's primary_metric heuristic picks 'overall' anyway, which is why 'split=all|average' is "
    "pinned here and the CSV column 'average' is the fallback."
)

#: VLMEvalKit dataset name -> how to score it. A dataset absent from this table is refused rather than
#: guessed, exactly as ``fill_vlmevalkit_results.VLMEVALKIT_METRICS`` refuses one: the scale alone cannot be
#: inferred from the output, and a silently mis-scaled number is worse than a missing one.
VLMEVALKIT_TASKS: dict[str, DatasetSpec] = {
    name: DatasetSpec(
        task=name.lower(),
        metric="chartmimic_average",
        scale=1,
        metric_key="split=all|average",
        csv_column="average",
        note=_CHARTMIMIC_NOTE,
    )
    for name in _CHARTMIMIC_SUBSETS
}

VLMEVALKIT_TASKS.update(
    {
        # The four datasets evals/vision/slurm/run_vlmevalkit.sh already runs, so an existing run dir can be
        # converted too. Scales mirror VLMEVALKIT_METRICS and check_registry() asserts they still agree.
        "MMBench_DEV_EN_V11": DatasetSpec(
            task="mmbench_dev_en_v11",
            metric="mmbench_acc",
            scale=100,
            note="primary_metric 'split=dev|Overall' is a 0-1 fraction (verified 0.7631 in job 2108833).",
        ),
        "MMBench_DEV_CN_V11": DatasetSpec(
            task="mmbench_dev_cn_v11",
            metric="mmbench_acc",
            scale=100,
            note="same shape as MMBench_DEV_EN_V11.",
        ),
        "HallusionBench": DatasetSpec(
            task="hallusionbench",
            metric="hallusionbench_avg",
            scale=1,
            note="primary_metric 'Avg' resolves to 'split=Overall|Avg' and is already on 0-100 (44.18).",
        ),
        "WeMath": DatasetSpec(
            task="wemath",
            metric="wemath_score_strict",
            scale=1,
            csv_column=CSV_FALLBACK_METRICS["WeMath"],
            note=(
                "no primary_metric even on a clean run (job 2146074), so the score comes from the CSV column "
                f"{CSV_FALLBACK_METRICS['WeMath']!r}, already a 0-100 percentage."
            ),
        ),
    }
)


def check_registry() -> list[str]:
    """Cross-check :data:`VLMEVALKIT_TASKS` against ``fill_vlmevalkit_results``' own tables.

    The two modules pin the same facts for the datasets they share -- the 0-1 vs 0-100 scale, and which
    datasets need a CSV fallback -- and a divergence would make the sheet and the dashboard disagree about the
    same run. This is a cheap guard against editing one table and forgetting the other.

    Returns:
        A list of human-readable divergences, empty when the two tables agree.
    """
    problems: list[str] = []
    for name, spec in VLMEVALKIT_TASKS.items():
        pinned = VLMEVALKIT_METRICS.get(name)
        if pinned is not None and float(pinned[1]) != float(spec.scale):
            problems.append(
                f"{name}: scale {spec.scale} here but {pinned[1]} in fill_vlmevalkit_results.VLMEVALKIT_METRICS"
            )
        fallback = CSV_FALLBACK_METRICS.get(name)
        if fallback is not None and spec.csv_column != fallback:
            problems.append(f"{name}: csv_column {spec.csv_column!r} here but {fallback!r} in CSV_FALLBACK_METRICS")
    tasks = [spec.task for spec in VLMEVALKIT_TASKS.values()]
    for task in sorted({task for task in tasks if tasks.count(task) > 1}):
        problems.append(f"task key {task!r} is used by more than one dataset; task keys must be unique")
    return problems


def load_status_entries(results_dir: str) -> dict[str, dict[str, Any]]:
    """Return dataset name -> raw status.json entry for every dataset in a VLMEvalKit work dir.

    This walks the same files as ``fill_vlmevalkit_results.load_scores`` / ``load_failures`` (the same dataset
    appears in both ``<model>/status.json`` and ``<model>/<eval_id>/status.json`` and they agree, so a later
    read simply overwrites). Those two functions return only resolved scores and error strings; the pinned-key
    and provenance logic below needs the raw ``metrics`` dict, which is why the walk is repeated here instead
    of being reimplemented differently.

    Args:
        results_dir: A VLMEvalKit ``--work-dir``, i.e. the run directory holding ``<model>/status.json``.

    Returns:
        Mapping of VLMEvalKit dataset name to its status entry.
    """
    entries: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(results_dir).rglob("status.json")):
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            LOGGER.warning("unreadable status file %s: %s", path, exc)
            continue
        for name, entry in (payload.get("datasets") or {}).items():
            if isinstance(entry, dict):
                entries[name] = entry
    return entries


def score_dataset(
    results_dir: str,
    name: str,
    spec: DatasetSpec,
    entry: dict[str, Any],
    auto: dict[str, tuple[float, str]],
) -> tuple[float, str] | None:
    """Resolve one dataset's headline score, preferring a pinned metric key over ``primary_metric``.

    Order: the pinned ``metric_key`` (exact, then via :func:`resolve_metric`'s split handling), then whatever
    ``load_scores`` already resolved from ``primary_metric`` when nothing is pinned, then the score CSV.

    Args:
        results_dir: The VLMEvalKit work dir, searched for the per-dataset score CSV.
        name: VLMEvalKit dataset name.
        spec: Its :class:`DatasetSpec`.
        entry: Its raw status.json entry.
        auto: ``fill_vlmevalkit_results.load_scores`` output for this work dir.

    Returns:
        A ``(raw value, provenance string)`` pair, or ``None`` when no source yields a number.
    """
    metrics = entry.get("metrics") or {}

    if spec.metric_key:
        resolved = resolve_metric(spec.metric_key, metrics) if metrics else None
        if resolved:
            claimed = entry.get("primary_metric")
            if claimed and claimed != resolved[0]:
                LOGGER.info(
                    "%s: reading pinned metric %r, NOT VLMEvalKit's primary_metric %r", name, resolved[0], claimed
                )
            return resolved[1], f"status.json metrics[{resolved[0]!r}] (pinned)"
        LOGGER.warning("%s: pinned metric key %r absent from status.json metrics", name, spec.metric_key)
    elif name in auto:
        value, key = auto[name]
        # ``load_scores`` returns either a metrics key or, for a CSV_FALLBACK_METRICS dataset, a
        # "<column> (from <file>)" string. Only the former is actually a key of this entry's metrics, so
        # that membership test is what keeps the recorded provenance honest about where the number came from.
        if key in metrics:
            return value, f"status.json metrics[{key!r}] (via primary_metric)"
        return value, f"score CSV {key}"

    if spec.csv_column:
        from_csv = load_csv_score(results_dir, name, spec.csv_column)
        if from_csv:
            return from_csv[0], f"score CSV {from_csv[1]}"
    return None


def build_payload(results_dir: str) -> dict[str, Any]:
    """Read a VLMEvalKit work dir and build the ``results.json`` payload the dashboard exporter accepts.

    Args:
        results_dir: A VLMEvalKit ``--work-dir``.

    Returns:
        The payload, with a ``results`` object of purely numeric metrics plus a ``vlmevalkit`` provenance
        block that the exporter ignores.

    Raises:
        SystemExit: When the directory holds no status.json, when it names a dataset that is not in
            :data:`VLMEVALKIT_TASKS`, or when a dataset reports no score, no readable CSV column and no
            error -- the "looks successful, reports nothing" mode.
    """
    registry_problems = check_registry()
    if registry_problems:
        raise SystemExit("VLMEVALKIT_TASKS is inconsistent:\n  " + "\n  ".join(registry_problems))

    entries = load_status_entries(results_dir)
    if not entries:
        raise SystemExit(
            f"No status.json with a 'datasets' object under {results_dir}. VLMEvalKit writes "
            "<work_dir>/<model>/status.json -- is this a VLMEvalKit work dir?"
        )

    unknown = sorted(name for name in entries if name not in VLMEVALKIT_TASKS)
    if unknown:
        raise SystemExit(
            f"No task key / metric / scale pinned for {unknown}. Add them to VLMEVALKIT_TASKS in "
            f"{Path(__file__).name} -- check the raw value first, VLMEvalKit mixes 0-1 and 0-100 metrics and "
            "guessing would publish a wrong number to the dashboard."
        )

    auto = load_scores(results_dir)
    failed = load_failures(results_dir, auto)

    results: dict[str, dict[str, float]] = {}
    provenance: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    silent: list[str] = []

    for name in sorted(entries):
        spec = VLMEVALKIT_TASKS[name]
        entry = entries[name]
        scored = score_dataset(results_dir, name, spec, entry, auto)
        if scored is None:
            error = (entry.get("error_message") or "").strip()
            if error:
                LOGGER.warning("SKIP %s: %s", name, error)
                skipped[name] = error
                continue
            present = sorted(entry.get("metrics") or {})
            silent.append(
                f"{name}: status '{entry.get('status')}' with NO error_message, but no usable metric key "
                f"(pinned {spec.metric_key!r}, primary_metric {entry.get('primary_metric')!r}, metrics keys "
                f"present: {', '.join(present) or 'none'}) and no readable "
                f"{spec.csv_column!r} column in any *_{name}_*.csv under {results_dir}. "
                f"{failed.get(name, '')}".strip()
            )
            continue

        raw, source = scored
        value = round(float(raw) * spec.scale, 4)
        if value <= 1.0:
            LOGGER.warning(
                "%s: scaled score %.4f is <= 1.0; build_site_data._to_percent treats that as a fraction and "
                "will multiply it by 100. Check the scale pinned for this dataset before publishing.",
                name,
                value,
            )
        results[spec.task] = {f"{spec.metric},{METRIC_FILTER}": value}
        provenance[spec.task] = {
            "dataset": name,
            "metric": f"{spec.metric},{METRIC_FILTER}",
            "raw": float(raw),
            "scale": spec.scale,
            "value": value,
            "source": source,
            "note": spec.note,
        }
        LOGGER.info("%-24s -> %-28s %7.2f  [%s]", name, f"{spec.task}:{spec.metric}", value, source)

    if silent:
        raise SystemExit(
            "Refusing to write: a dataset reported neither a score nor an error, which is the failure mode "
            "this converter exists to catch (a successful-looking run that publishes nothing, or worse, "
            "publishes a default).\n  " + "\n  ".join(silent)
        )

    if not results:
        raise SystemExit(f"No scored datasets under {results_dir}; nothing to write.")

    return {
        "results": results,
        "vlmevalkit": {
            "converter": Path(__file__).name,
            "work_dir": os.path.abspath(results_dir),
            "datasets": provenance,
            "skipped": dict(sorted(skipped.items())),
        },
    }


def write_payload(payload: dict[str, Any], out_path: Path) -> None:
    """Write the payload to ``out_path``, creating parent directories as needed.

    Args:
        payload: Output of :func:`build_payload`.
        out_path: Destination file; its name must end in ``results.json``.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    LOGGER.info("wrote %s (%d task(s))", out_path, len(payload["results"]))


def _fixture_status(datasets: dict[str, Any]) -> dict[str, Any]:
    """Return a minimal status.json payload wrapping ``datasets``, for :func:`self_check`."""
    return {"schema_version": "1.0", "eval_id": "T20260101-000000", "model_name": "fixture", "datasets": datasets}


def _write_fixture(root: Path, datasets: dict[str, Any], csv_rows: list[list[str]] | None, dataset: str) -> Path:
    """Lay out one synthetic VLMEvalKit work dir under ``root`` and return it."""
    work_dir = root / "work"
    model_dir = work_dir / "fixture"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "status.json").write_text(json.dumps(_fixture_status(datasets)))
    if csv_rows is not None:
        lines = [",".join(f'"{cell}"' for cell in row) for row in csv_rows]
        (model_dir / f"fixture_{dataset}_exact_matching_score.csv").write_text("\n".join(lines) + "\n")
    return work_dir


def self_check() -> int:
    """Prove the happy paths and the loud-failure path against synthetic fixtures, writing nothing permanent.

    There is no real ChartMimic output on disk yet, so the fixtures are built from the documented shape --
    ``vlmeval/dataset/chartmimic.py``'s ``compute_metrics`` columns and ``vlmeval/smp/status_report.py``'s
    ``split=<row>|<column>`` flattening -- and are clearly synthetic, never presented as a captured run.
    The final case round-trips the written file through the real exporter functions.

    Returns:
        0 when every case behaves as expected, 1 otherwise.
    """
    failures: list[str] = []

    def expect(label: str, condition: bool, detail: str = "") -> None:
        if condition:
            LOGGER.info("self-check OK   %s", label)
        else:
            LOGGER.error("self-check FAIL %s %s", label, detail)
            failures.append(label)

    expect("registry is self-consistent", not check_registry(), str(check_registry()))

    # Case 1 -- the dangerous one. A successful ChartMimic entry whose primary_metric points at 'overall',
    # which is average/2 when the judge is disabled. The pinned key must win.
    with tempfile.TemporaryDirectory() as tmp:
        metrics = {
            "split=all|example_count": 600,
            "split=all|exec_rate": 72.0,
            "split=all|text_score": 40.0,
            "split=all|layout_score": 44.0,
            "split=all|chart_type_score": 38.0,
            "split=all|color_score": 38.0,
            "split=all|average": 40.0,
            "split=all|gpt_score": 0.0,
            "split=all|overall": 20.0,
        }
        work = _write_fixture(
            Path(tmp),
            {
                "ChartMimic_v2_direct": {
                    "status": "done",
                    "primary_metric": "split=all|overall",
                    "metrics": metrics,
                }
            },
            None,
            "ChartMimic_v2_direct",
        )
        payload = build_payload(str(work))
        value = payload["results"]["chartmimic_v2_direct"]["chartmimic_average,none"]
        expect("pinned 'average' beats primary_metric 'overall'", value == 40.0, f"got {value}, wanted 40.0")

    # Case 2 -- the documented CSV case: a fully successful run with no primary_metric and no metrics at all.
    with tempfile.TemporaryDirectory() as tmp:
        work = _write_fixture(
            Path(tmp),
            {
                "ChartMimic_v2_direct": {
                    "status": "done",
                    "primary_metric": None,
                    "error_message": None,
                    "prediction_file": "fixture_ChartMimic_v2_direct.xlsx",
                }
            },
            [
                [
                    "split",
                    "example_count",
                    "exec_rate",
                    "text_score",
                    "layout_score",
                    "chart_type_score",
                    "color_score",
                    "average",
                    "gpt_score",
                    "overall",
                ],
                ["all", "600", "72.0", "40.0", "44.0", "38.0", "38.0", "40.0", "0.0", "20.0"],
                ["line_chart", "100", "70.0", "39.0", "43.0", "37.0", "37.0", "39.0", "0.0", "19.5"],
            ],
            "ChartMimic_v2_direct",
        )
        payload = build_payload(str(work))
        value = payload["results"]["chartmimic_v2_direct"]["chartmimic_average,none"]
        expect("score read from the score CSV when status.json has none", value == 40.0, f"got {value}")
        source = payload["vlmevalkit"]["datasets"]["chartmimic_v2_direct"]["source"]
        expect("CSV provenance is recorded", source.startswith("score CSV"), source)

        # Case 4 -- the written file must survive the exporter's own reader unchanged.
        out = Path(tmp) / RESULTS_FILENAME
        write_payload(payload, out)
        import build_site_data  # noqa: PLC0415 - imported here so a missing pyyaml only skips this case

        merged = build_site_data.read_results_dir(Path(tmp))
        read_back = build_site_data._metric_value(merged.get("chartmimic_v2_direct", {}), "chartmimic_average")
        expect("exporter's read_results_dir + _metric_value recover the score", read_back == 40.0, f"got {read_back}")
        as_shown = build_site_data._to_percent(read_back) if read_back is not None else None
        expect("exporter publishes it unchanged on 0-100", as_shown == 40.0, f"got {as_shown}")

    # Case 3 -- the failure path: successful-looking, no metric, no CSV, no error. Must abort.
    with tempfile.TemporaryDirectory() as tmp:
        work = _write_fixture(
            Path(tmp),
            {"ChartMimic_v2_direct": {"status": "done", "primary_metric": None, "error_message": None}},
            None,
            "ChartMimic_v2_direct",
        )
        try:
            build_payload(str(work))
        except SystemExit as exc:
            message = str(exc)
            expect("no metric + no CSV + no error aborts", "Refusing to write" in message, message)
            expect("the abort message names the dataset", "ChartMimic_v2_direct" in message, message)
        else:
            expect("no metric + no CSV + no error aborts", False, "build_payload returned instead of aborting")

    # Case 5 -- a dataset that genuinely failed is a warning, not an abort, so a partial run still converts.
    with tempfile.TemporaryDirectory() as tmp:
        work = _write_fixture(
            Path(tmp),
            {
                "ChartMimic_v2_direct": {
                    "status": "done",
                    "primary_metric": "split=all|average",
                    "metrics": {"split=all|average": 40.0},
                },
                "HallusionBench": {"status": "done", "error_message": "CUDA out of memory during inference"},
            },
            None,
            "ChartMimic_v2_direct",
        )
        payload = build_payload(str(work))
        expect(
            "a dataset with an error_message is skipped, not fatal",
            set(payload["results"]) == {"chartmimic_v2_direct"},
            str(sorted(payload["results"])),
        )

    # Case 6 -- an unregistered dataset is refused rather than guessed.
    with tempfile.TemporaryDirectory() as tmp:
        work = _write_fixture(Path(tmp), {"SomeNewBench": {"status": "done", "metrics": {"Overall": 0.5}}}, None, "x")
        try:
            build_payload(str(work))
        except SystemExit as exc:
            expect("an unregistered dataset is refused", "SomeNewBench" in str(exc), str(exc))
        else:
            expect("an unregistered dataset is refused", False, "build_payload returned instead of aborting")

    if failures:
        LOGGER.error("self-check: %d case(s) failed: %s", len(failures), ", ".join(failures))
        return 1
    LOGGER.info("self-check: all cases passed")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work-dir", type=Path, default=None, help="VLMEvalKit --work-dir of a finished run")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=f"where to write (default: <work-dir>/{RESULTS_FILENAME}); must end in 'results.json'",
    )
    parser.add_argument("--check", action="store_true", help="resolve every score, write nothing")
    parser.add_argument("--self-check", action="store_true", help="run the synthetic fixtures and exit")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr
    )

    if args.self_check:
        return self_check()
    if args.work_dir is None:
        parser.error("--work-dir is required (or pass --self-check)")
    if not args.work_dir.is_dir():
        LOGGER.error("work dir %s does not exist", args.work_dir)
        return 2

    out_path = args.out or args.work_dir / RESULTS_FILENAME
    if not out_path.name.endswith("results.json"):
        parser.error(
            f"--out must end in 'results.json' ({out_path.name!r} does not); build_site_data finds the file "
            "with an rglob('*results.json')"
        )

    payload = build_payload(str(args.work_dir))
    if args.check:
        LOGGER.info("check passed: %d task(s), nothing written", len(payload["results"]))
        return 0
    write_payload(payload, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
