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

"""Export the EuroVL eval dashboard's ``index.json`` from stored lmms-eval result directories.

``evals/site/runs.yaml`` (schema 2) is the only source of truth: it maps model checkpoints to result
directory globs, names the EXACT metric key to read per benchmark, and pins the reference values that
exist more than once on disk under different settings. Nothing here guesses. A glob that matches no
directory, a named metric key missing from a task that was actually evaluated, and an aggregate short
of its full member set are all reported as problems instead of being silently papered over --
``evals/site/NOTES.md`` records the wrong numbers that guessing has already produced.

Usage::

    python evals/common/build_site_data.py --check   # validate against disk, write nothing
    python evals/common/build_site_data.py           # write evals/site/data/index.json

Two optional sibling stages are imported lazily and skipped (with a warning) when they are absent or
expose no whole-index entry point. Either module opts in by defining::

    build_all_traces(index=..., out_dir=..., results_root=..., resolved=...)   # site_traces
    build_all_thumbs(index=..., out_dir=..., results_root=..., resolved=...)   # site_thumbs

``resolved`` maps ``"<family>/<run>@<iteration>"`` to the result directories the checkpoint was built
from, as strings, oldest first (so the last entry is the one whose tasks won any collision).
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import logging
import os
import re
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import hallusionbench_marker
import multiling_rescore
import robust_mcq
import yaml
from site_cache import CACHE_DIRNAME, JsonCache, fingerprint, key_of, source_digest


LOGGER = logging.getLogger("build_site_data")

# Distinct-doc counts per (result dir, leaf task), keyed on the sample files' fingerprints. Counting
# re-parsed ~8M sample lines and was 99% of the index stage (210 s of 212 s, profiled 2026-10-30).
# Set by main(); None (no caching) when this module is imported by another stage.
_DOC_COUNTS: JsonCache | None = None
# Per-document re-scores (``rescore:`` / ``clean:`` in runs.yaml), keyed on the sample files' fingerprints and the
# re-scorer's source. Set by main(); None (no caching) when imported by another stage.
_RESCORES: JsonCache | None = None
_RESCORE_SRC = source_digest(
    Path(robust_mcq.__file__), Path(multiling_rescore.__file__), Path(hallusionbench_marker.__file__)
)
RESCORE_MODES = ("robust_mcq", "task_mean", "mgsm_numfmt", "mtvqa_quotes", "item_drop")
# Display-only re-scores (``display_rescore:`` in runs.yaml): a companion number beside the counted score, which
# stays the stored one. hb_answer_marker: HallusionBench also reading a final "Answer: yes/no" (D8, 2026-11-22).
DISPLAY_RESCORE_MODES = ("hb_answer_marker",)
# Benchmark items left out of the counted score (translation defects, impossible golds): leaf task -> doc ids.
# Read by the ``mgsm_numfmt`` and ``item_drop`` re-scores; the owner decided each list (A3, 2026-11-12).
ITEM_DEFECTS_FILE = "benchmark_item_defects.json"
_ITEM_DEFECTS: dict[str, set[str]] | None = None
# Display-only numbers shown beside a counted score: id -> short label used in the table cell.
COMPANION_SHORT = {"official": "official", "stock": "stock scorer", "clean": "clean", "marker": "answer marker"}

# A benchmark (``caveat:``) or a whole modality (``modality_caveats:``) can carry a caveat the dashboard
# shows as a badge and banner: {kind: <one of these>, text: <one or two sentences>}.
CAVEAT_KINDS = ("contaminated", "partly_contaminated", "in_domain", "harness")

DEFAULT_SIZE_CLASS = "2b"  # runs without `size_class` in runs.yaml
DEFAULT_RESULTS_ROOT = "/e/scratch/e-ext-2025e01-100/eurovl/results"
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = _REPO_ROOT / "evals" / "site" / "runs.yaml"
DEFAULT_OUT_DIR = _REPO_ROOT / "evals" / "site" / "data"

# Result dirs are named "<tag>_<mode>_<YYYYmmdd>_<HHMM>[_limitN|_subN]".
_TIMESTAMP_RE = re.compile(r"(\d{8}_\d{4})")
_SUBSAMPLED_RE = re.compile(r"_(?:limit|sub)\d+$")

# Both harnesses shard a task across gpu* subdirectories, but they spell the sample file the other
# way round: lmms-eval writes <timestamp>_samples_<task>.jsonl, lm-eval (the text track) writes
# samples_<task>_<ISO timestamp>.jsonl. sample_files() and sample_task_name() are the only two places
# that know either spelling; site_traces imports them rather than repeating it.
SAMPLE_GLOB = "gpu*/*/*_samples_{task}.jsonl"
LM_EVAL_SAMPLE_GLOB = "gpu*/*/samples_{task}_*.jsonl"
ANY_SAMPLE_GLOB = "gpu*/*/*samples_*.jsonl"
_LMMS_SAMPLE_RE = re.compile(r"^.+_samples_(?P<task>.+)\.jsonl$")
_LM_EVAL_SAMPLE_RE = re.compile(r"^samples_(?P<task>.+)_\d{4}-\d{2}-\d{2}T[0-9.\-]+\.jsonl$")


def sample_task_name(path: Path) -> str | None:
    """Return the leaf task a sample file belongs to, under either harness's naming, or ``None``.

    lm-eval's spelling is tried first: ``samples_mmlu_pro_biology_2026-10-12T04-19-31.826039.jsonl``
    is task ``mmlu_pro_biology``, and nothing before the task name can be mistaken for a timestamp.
    """
    match = _LM_EVAL_SAMPLE_RE.match(path.name) or _LMMS_SAMPLE_RE.match(path.name)
    return match.group("task") if match else None


def sample_files(directory: Path, task: str) -> list[Path]:
    """Return every sample file of one leaf task under one run directory, sorted, either spelling.

    The lm-eval glob for ``mmlu_pro`` also matches ``samples_mmlu_pro_biology_*``, so every hit is
    parsed back with :func:`sample_task_name` and kept only when it names exactly ``task``.
    """
    found = set(directory.glob(SAMPLE_GLOB.format(task=task)))
    found |= set(directory.glob(LM_EVAL_SAMPLE_GLOB.format(task=task)))
    return sorted(path for path in found if sample_task_name(path) == task)


def _dir_sort_key(path: Path) -> tuple[int, str, str]:
    """Order result dirs oldest-first by the timestamp embedded in their name, then by name."""
    match = _TIMESTAMP_RE.search(path.name)
    return (1, match.group(1), path.name) if match else (0, "", path.name)


def _to_percent(value: float) -> float:
    """Normalize a metric to a percentage: values <= 1.0 are fractions, larger ones already pct."""
    return value * 100.0 if value <= 1.0 else value


def resolve_glob(results_root: Path, pattern: str) -> Path | None:
    """Return the newest result directory matching ``pattern``, or ``None`` if nothing matches.

    Args:
        results_root: Directory holding one subdirectory per evaluation run.
        pattern: A shell-style glob, matched against the immediate children of ``results_root``.

    Returns:
        The newest matching directory, or ``None`` when the glob matches nothing.
    """
    matches = sorted((p for p in results_root.glob(pattern) if p.is_dir()), key=_dir_sort_key)
    if len(matches) > 1:
        LOGGER.debug("glob %r matched %d dirs; taking newest: %s", pattern, len(matches), matches[-1].name)
    return matches[-1] if matches else None


def read_results_dir(run_dir: Path) -> dict[str, dict[str, Any]]:
    """Merge every ``*results.json`` under one run directory into a single task -> metrics mapping.

    lmms-eval shards a suite across ``gpu{0..3}`` subdirectories, so one run directory holds several
    results files, each covering a disjoint set of tasks. Files are read oldest-first by name, so a
    rerun written later in the same directory wins.

    Args:
        run_dir: A single ``<tag>_<mode>_<timestamp>`` result directory.

    Returns:
        Mapping of task name to the raw lmms-eval metric dictionary for that task.
    """
    merged: dict[str, dict[str, Any]] = {}
    # lmms-eval writes <timestamp>_results.json; lm-eval writes results_<ISO timestamp>.json.
    for path in sorted(set(run_dir.rglob("*results.json")) | set(run_dir.rglob("results_*.json"))):
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            LOGGER.warning("unreadable results file %s: %s", path, exc)
            continue
        results = payload.get("results")
        if not isinstance(results, dict):
            LOGGER.warning("results file %s has no 'results' object", path)
            continue
        for task, metrics in results.items():
            if isinstance(metrics, dict):
                merged[task] = metrics
    return merged


def _metric_value(metrics: dict[str, Any], metric: str) -> float | None:
    """Read one EXACT metric from an lmms-eval task entry, ignoring the filter suffix.

    Keys look like ``"<metric>,<filter>"`` where the filter is ``none``, ``flexible-extract``, ...
    The metric part is compared exactly: a prefix test would also accept ``<metric>_stderr`` and has
    already reported 100x a standard error as a score (see ``evals/site/NOTES.md``).

    A manifest metric that itself carries a filter (``exact_match,flexible-extract``) is matched as
    the whole key. GSM8K writes ``exact_match`` under two filters that differ by half a point, and
    "the first one in the file" is not a choice anyone made.
    """
    if "," in metric:
        value = metrics.get(metric)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value)
    candidates = {key: value for key, value in metrics.items() if key.split(",", 1)[0] == metric}
    if not candidates:
        return None
    key = f"{metric},none" if f"{metric},none" in candidates else next(iter(candidates))
    if len(candidates) > 1:
        LOGGER.debug("metric %r has %d filters %s; using %r", metric, len(candidates), sorted(candidates), key)
    value = candidates[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _present_metric_names(metrics: dict[str, Any]) -> list[str]:
    return sorted({key.split(",", 1)[0] for key in metrics})


def _aggregate_members(aggregate: dict[str, Any], results: dict[str, dict[str, Any]]) -> list[str]:
    """Return the member tasks of an aggregate that were actually evaluated."""
    if "members" in aggregate:
        return [member for member in aggregate["members"] if member in results]
    prefix = aggregate["prefix"]
    return sorted(task for task in results if task.startswith(prefix))


def benchmark_score(
    task: str,
    spec: dict[str, Any],
    results: dict[str, dict[str, Any]],
    context: str,
    problems: list[str],
    *,
    pinned: bool = False,
) -> float | None:
    """Score one manifest benchmark against one checkpoint's merged results.

    Args:
        task: Benchmark key as written in the manifest.
        spec: The manifest entry (``metric``, ``category``, ``label``, optional ``aggregate``).
        results: Merged task -> metrics mapping for the checkpoint.
        context: Human-readable "model @ iteration" prefix used in problem messages.
        problems: List that problem lines are appended to.
        pinned: True when a pinned reference value will replace this score, which demotes an
            incomplete-aggregate problem to a warning since the files no longer decide the number.

    Returns:
        The score as a percentage, or ``None`` when the benchmark is missing for this checkpoint.
        A benchmark that was never evaluated is missing without being a problem; one that was
        evaluated but cannot be read correctly is both.
    """
    metric = spec["metric"]
    aggregate = spec.get("aggregate")

    if not aggregate:
        metrics = results.get(task)
        if metrics is None:
            return None
        value = _metric_value(metrics, metric)
        if value is None:
            problems.append(
                f"{context}: task '{task}' was evaluated but has no usable metric key "
                f"'{metric}' (present: {', '.join(_present_metric_names(metrics)) or 'none'})"
            )
            return None
        return round(_to_percent(value), 2)

    expect = int(aggregate["expect"])
    members = _aggregate_members(aggregate, results)
    if not members:
        return None

    values: list[float] = []
    for member in members:
        value = _metric_value(results[member], metric)
        if value is None:
            problems.append(
                f"{context}: aggregate '{task}' member '{member}' has no usable metric key "
                f"'{metric}' (present: {', '.join(_present_metric_names(results[member])) or 'none'})"
            )
            continue
        values.append(_to_percent(value))

    if len(values) != expect:
        detail = f"{len(values)}/{expect} members"
        if "members" in aggregate:
            absent = [member for member in aggregate["members"] if member not in results]
            if absent:
                detail += f", absent: {', '.join(absent)}"
        message = (
            f"{context}: aggregate '{task}' is incomplete ({detail}); recorded as missing because a "
            f"partial mean is not comparable to a full one"
        )
        if pinned:
            LOGGER.warning("%s -- superseded by a pinned reference value", message)
        else:
            problems.append(message)
        return None

    return round(sum(values) / len(values), 2)


def sample_file_sources(run_dirs: Sequence[Path]) -> dict[str, Path]:
    """Map each lmms-eval leaf task to the newest run directory holding its sample file.

    One checkpoint is assembled from several result directories and a task may appear in more than
    one of them -- the reference model has ``vimulmcq_*`` in both an uncapped run and the
    ``max_frame_num=16`` matched control. ``run_dirs`` is ordered oldest first, so the newest
    directory wins here, exactly as it does when the score itself is read.

    Args:
        run_dirs: One checkpoint's result directories, oldest first.

    Returns:
        Mapping of leaf task name to the directory its sample files should be counted from.
    """
    sources: dict[str, Path] = {}
    for directory in run_dirs:
        for path in directory.glob(ANY_SAMPLE_GLOB):
            task = sample_task_name(path)
            if task is not None:
                sources[task] = directory
    return sources


def benchmark_leaf_tasks(task: str, spec: dict[str, Any], available: set[str]) -> list[str]:
    """Expand a manifest benchmark key into the leaf tasks whose sample files carry its documents.

    Three manifest keys are lmms-eval *groups* rather than leaf tasks. ``ALM-Bench EU-24`` and
    ``ViMUL EU-5`` name their members in the manifest; ``blink`` does not and is expanded by the
    ``<group>_`` prefix its subtasks share. A ``leaf_pattern`` regex wins over all of that: ``mmlu``
    needs one because the ``mmlu_`` prefix would also swallow the 14 ``mmlu_pro_*`` subjects.

    Args:
        task: Benchmark key as written in the manifest.
        spec: The manifest entry for that benchmark.
        available: Leaf task names that have a sample file for this checkpoint.

    Returns:
        The leaf tasks making up this benchmark, possibly empty.
    """
    pattern = spec.get("leaf_pattern")
    if pattern:
        regex = re.compile(pattern)
        return sorted(name for name in available if regex.search(name))
    aggregate = spec.get("aggregate") or {}
    if "members" in aggregate:
        return [member for member in aggregate["members"] if member in available]
    if "prefix" in aggregate:
        return sorted(name for name in available if name.startswith(aggregate["prefix"]))
    if task in available:
        return [task]
    return sorted(name for name in available if name.startswith(f"{task}_"))


def _count_sample_lines(directory: Path, leaf_task: str) -> int:
    """Count the DISTINCT documents of one leaf task's sample files inside one result directory.

    Counts unique ``doc_id`` rather than lines: some backends log every document once per
    data-parallel worker, so Molmo2-4B's ALM-Bench files hold each doc twice (byte-identical
    pairs -- the aggregate score is unaffected, but a line count reads 2616 for a 1308-doc
    benchmark and makes it look like a different split from every other model's).
    """
    files = sample_files(directory, leaf_task)
    key = key_of("doc_count/1", fingerprint(files)) if _DOC_COUNTS is not None else None
    if key is not None and (cached := _DOC_COUNTS.get(key)) is not None:
        return int(cached)
    seen: set[str] = set()
    fallback = 0
    for path in files:
        try:
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    try:
                        doc_id = json.loads(line).get("doc_id")
                    except (ValueError, AttributeError):
                        doc_id = None
                    if doc_id is None:
                        fallback += 1  # unparseable row: fall back to counting it
                    else:
                        seen.add(str(doc_id))
        except OSError as exc:
            LOGGER.warning("unreadable sample file %s: %s", path, exc)
            key = None  # never cache a count that skipped a file
    if key is not None:
        _DOC_COUNTS.put(key, len(seen) + fallback)
    return len(seen) + fallback


def benchmark_doc_count(task: str, spec: dict[str, Any], sources: dict[str, Path]) -> int | None:
    """Count the documents one checkpoint evaluated for one benchmark, summed over its leaf tasks.

    Args:
        task: Benchmark key as written in the manifest.
        spec: The manifest entry for that benchmark.
        sources: Output of :func:`sample_file_sources` for this checkpoint.

    Returns:
        The document count, or ``None`` when this checkpoint stored no sample file for the benchmark.
    """
    leaves = benchmark_leaf_tasks(task, spec, set(sources))
    if not leaves:
        return None
    total = sum(_count_sample_lines(sources[leaf], leaf) for leaf in leaves)
    return total or None


def _cached(kind: str, leaf: str, files: list[Path], compute: Any, *extra: Any) -> Any:
    """Return ``compute()``, cached on (kind, leaf, sample-file fingerprints, re-scorer source, extra)."""
    key = key_of("rescore/1", kind, leaf, fingerprint(files), _RESCORE_SRC, *extra) if _RESCORES is not None else None
    if key is not None and (hit := _RESCORES.get(key)) is not None:
        return hit
    value = compute()
    if key is not None and value is not None:
        _RESCORES.put(key, value)
    return value


_MATCHED: dict[str, dict[str, Any]] = {}


def _matched_path(path: str) -> Path:
    """A ``clean.matched_docs`` path; relative paths are relative to evals/site/ (where runs.yaml lives)."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else DEFAULT_MANIFEST.parent / candidate


def _matched_docs(path: str) -> dict[str, Any]:
    if path not in _MATCHED:
        _MATCHED[path] = json.loads(_matched_path(path).read_text())
    return _MATCHED[path]


def _companion_specs(spec: dict[str, Any]) -> list[dict[str, str]]:
    """The display-only companions a benchmark shows, in order: official, stock scorer, clean subset."""
    out = []
    if spec.get("companion"):
        out.append({"id": "official", "label": spec["companion"]["label"], "short": COMPANION_SHORT["official"]})
    if spec.get("rescore"):
        label = {
            "robust_mcq": "stock lmms-eval scorer (counted score uses the robust final-answer extractor)",
            "task_mean": "item mean (counted score is the mean over tasks, the paper's metric)",
            "mgsm_numfmt": "stock flexible-extract on all items (counted score reads the final answer's number format and leaves out translation-defect items)",
            "mtvqa_quotes": "stock containment check (counted score unifies curly and straight quotes and apostrophes)",
            "item_drop": "stock score on all items (counted score leaves out items with a wrong gold)",
        }[spec["rescore"]]
        out.append({"id": "stock", "label": label, "short": COMPANION_SHORT["stock"]})
    if spec.get("display_rescore"):
        label = {
            "hb_answer_marker": (
                'also reads an explicit final "Answer: yes/no" where VLMEvalKit\'s yes/no extractor finds both words or '
                "neither (counted score: VLMEvalKit's extractor, which scores those replies wrong)"
            ),
        }[spec["display_rescore"]]
        out.append({"id": "marker", "label": label, "short": COMPANION_SHORT["marker"]})
    if spec.get("clean"):
        out.append(
            {
                "id": "clean",
                "label": spec["clean"].get("label", "clean subset: items not found in the SFT data"),
                "short": COMPANION_SHORT["clean"],
            }
        )
    return out


def _item_defects(leaf: str) -> set[str]:
    """Doc ids of ``leaf`` listed in evals/site/benchmark_item_defects.json (empty when none)."""
    global _ITEM_DEFECTS
    if _ITEM_DEFECTS is None:
        raw = json.loads((DEFAULT_MANIFEST.parent / ITEM_DEFECTS_FILE).read_text())
        _ITEM_DEFECTS = {k: {str(d) for d in v["doc_ids"]} for k, v in raw.items() if not k.startswith("_")}
    return _ITEM_DEFECTS.get(leaf, set())


def _clean(leaf: str, files: list[Path], matched: set[str], robust: bool) -> dict[str, float | int] | None:
    scores, groups = robust_mcq.doc_scores(leaf, files, robust=robust)
    return robust_mcq.clean_subset(scores, matched, groups)


def rescore_benchmark(
    task: str, spec: dict[str, Any], sources: dict[str, Path], context: str, problems: list[str]
) -> dict[str, float | None] | None:
    """Re-score one benchmark from its stored per-document samples (``rescore:`` and ``clean:`` in runs.yaml).

    ``rescore: robust_mcq`` reads every multiple-choice reply with one final-answer extractor (see robust_mcq.py);
    ``rescore: task_mean`` averages per-task accuracies (VLMs Are Blind). A multi-leaf benchmark is the mean over its
    leaves, as the stock aggregate is (BLINK, MMMU-Pro). ``clean: {matched_docs, benchmark}`` adds the score on the
    items NOT found in the SFT data (single-leaf benchmarks only).

    Args:
        task: Benchmark key as written in the manifest.
        spec: The manifest entry.
        sources: Output of :func:`sample_file_sources` for this checkpoint.
        context: ``model@iteration`` for messages.
        problems: List that problem lines are appended to.

    Returns:
        ``{"score", "stored", "clean"}`` (percent; ``score``/``stored`` None when not re-scored), or ``None`` when
        this checkpoint has no sample files for the benchmark.
    """
    mode = spec.get("rescore")
    clean_spec = spec.get("clean")
    leaves = benchmark_leaf_tasks(task, spec, set(sources))
    if not leaves:
        return None
    expect = int(spec.get("leaf_expect") or (spec.get("aggregate") or {}).get("expect") or 1)
    out: dict[str, float | None] = {"score": None, "stored": None, "clean": None}
    if mode:
        if len(leaves) < expect:
            LOGGER.warning(
                "%s: '%s' has %d of %d leaves with samples; not re-scored", context, task, len(leaves), expect
            )
        else:
            parts = []
            for leaf in leaves:
                files = sample_files(sources[leaf], leaf)
                if mode == "robust_mcq":
                    if leaf not in robust_mcq.ADAPTERS:
                        problems.append(f"{context}: '{task}' leaf '{leaf}' has no robust_mcq adapter")
                        return out
                    part = _cached(mode, leaf, files, lambda: robust_mcq.robust_mcq_task(leaf, files))
                elif mode == "mgsm_numfmt":
                    drop = _item_defects(leaf)
                    part = _cached(mode, leaf, files, lambda: multiling_rescore.mgsm_numfmt(files, drop), sorted(drop))
                elif mode == "mtvqa_quotes":
                    part = _cached(mode, leaf, files, lambda: multiling_rescore.mtvqa_quotes(files))
                elif mode == "item_drop":
                    drop = _item_defects(leaf)
                    metric = spec["metric"]
                    part = _cached(
                        mode,
                        leaf,
                        files,
                        lambda: multiling_rescore.item_drop(files, metric, drop),
                        sorted(drop),
                        metric,
                    )
                else:
                    part = _cached(mode, leaf, files, lambda: robust_mcq.task_mean(files))
                if part is None and mode in ("mgsm_numfmt", "mtvqa_quotes", "item_drop"):
                    # These re-scores return None when the stock scorer does not reproduce the stored per-doc scores.
                    problems.append(f"{context}: '{task}' leaf '{leaf}': stock score not reproduced; not re-scored")
                if part is None:
                    LOGGER.warning("%s: '%s' leaf '%s' has no records; not re-scored", context, task, leaf)
                    parts = []
                    break
                parts.append(part)
            if parts:
                out["score"] = sum(p["robust"] for p in parts) / len(parts)
                out["stored"] = sum(p["stored"] for p in parts) / len(parts)
    if clean_spec and len(leaves) == 1:
        leaf = leaves[0]
        files = sample_files(sources[leaf], leaf)
        matched_entry = _matched_docs(clean_spec["matched_docs"])[clean_spec["benchmark"]]
        matched = {str(doc) for doc in matched_entry["task_doc_ids"].get(leaf, [])}
        result = _cached(
            "clean",
            leaf,
            files,
            lambda: _clean(leaf, files, matched, mode == "robust_mcq"),
            clean_spec["benchmark"],
            sorted(matched),
            mode,
        )
        if result is not None:
            out["clean"] = result["clean"]
    return out


def discover_checkpoints(results_root: Path, family_id: str, run_id: str, convention: str) -> dict[int, list[Path]]:
    """Find result dirs tagged ``{family}__{run}__it{iteration}__{suite}`` for one run.

    Args:
        results_root: Directory holding one subdirectory per evaluation run.
        family_id: Family id from the manifest.
        run_id: Run id from the manifest.
        convention: The manifest's ``tag_convention`` string, logged when nothing is found.

    Returns:
        Mapping of iteration to the result directories tagged for it, oldest first.
    """
    found: dict[int, list[Path]] = {}
    for path in sorted(results_root.iterdir(), key=_dir_sort_key):
        if not path.is_dir():
            continue
        if _SUBSAMPLED_RE.search(path.name):
            LOGGER.debug("auto-discovery skips subsampled dir %s", path.name)
            continue
        parts = path.name.split("__")
        if len(parts) < 4 or parts[0] != family_id or parts[1] != run_id:
            continue
        marker = parts[2]
        if not marker.startswith("it") or not marker[2:].isdigit():
            continue
        found.setdefault(int(marker[2:]), []).append(path)
    if not found:
        LOGGER.info("discover: auto found no dirs for %s/%s (convention %r)", family_id, run_id, convention)
    return found


def _context(model_id: str, iteration: int | None) -> str:
    """Return the "model @ iteration" prefix used in log lines and problem messages."""
    return f"{model_id} @ {'latest' if iteration is None else f'it{iteration}'}"


def _checkpoint_dirs(
    results_root: Path,
    run: dict[str, Any],
    family_id: str,
    convention: str,
    problems: list[str],
) -> list[tuple[int | None, list[Path]]]:
    """Resolve every checkpoint of one run to its result directories, newest last."""
    model_id = f"{family_id}/{run['id']}"
    by_iteration: dict[int | None, list[Path]] = {}

    if run.get("discover") == "auto":
        for iteration, dirs in discover_checkpoints(results_root, family_id, run["id"], convention).items():
            by_iteration.setdefault(iteration, []).extend(dirs)

    declared = list(run.get("checkpoints") or []) + list(run.get("legacy_checkpoints") or [])
    # `priority_globs` (optional, per entry): dirs that win a task present in several of the checkpoint's
    # dirs, whatever their timestamps -- e.g. the 2048-token textfix run over a default-length text run
    # that happens to be newer. Everything else keeps newest-wins.
    priority: set[Path] = set()
    for entry in declared:
        iteration = entry.get("iteration")
        bucket = by_iteration.setdefault(iteration, [])
        for pattern in entry.get("priority_globs") or []:
            match = resolve_glob(results_root, pattern)
            if match is None:
                problems.append(
                    f"{_context(model_id, iteration)}: priority glob '{pattern}' matched no directory under {results_root}"
                )
                continue
            priority.add(match)
            if match not in bucket:
                bucket.append(match)
        for pattern in entry.get("globs") or []:
            match = resolve_glob(results_root, pattern)
            if match is None:
                problems.append(
                    f"{_context(model_id, iteration)}: glob '{pattern}' matched no directory under {results_root}"
                )
                continue
            if match not in bucket:
                bucket.append(match)

    ordered = sorted(by_iteration.items(), key=lambda item: (item[0] is not None, item[0] or 0))
    return [(iteration, sorted(dirs, key=lambda p: (p in priority, _dir_sort_key(p)))) for iteration, dirs in ordered]


def _taxonomy(manifest: dict[str, Any], problems: list[str]) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    """Read the manifest's two-level ``taxonomy`` (domain -> category) in declaration order.

    Returns:
        ``(domains, category_info)``: each domain as ``{"id", "label", "categories"}``, and each category
        slug mapped to ``{"label", "domain"}``. A slug declared under two domains is a problem, not a
        silent last-one-wins.
    """
    domains: list[dict[str, Any]] = []
    category_info: dict[str, dict[str, str]] = {}
    for entry in manifest.get("taxonomy") or []:
        cats = entry.get("categories") or {}
        for cat, label in cats.items():
            if cat in category_info:
                problems.append(f"taxonomy: category '{cat}' is listed under two domains")
                continue
            category_info[cat] = {"label": str(label), "domain": entry["domain"]}
        domains.append({"id": entry["domain"], "label": entry.get("label", entry["domain"]), "categories": list(cats)})
    return domains, category_info


def build_index(manifest: dict[str, Any], results_root: Path, problems: list[str]) -> tuple[dict[str, Any], dict]:
    """Walk the manifest, score every checkpoint, and assemble the dashboard index.

    Args:
        manifest: Parsed ``runs.yaml``.
        results_root: Directory holding one subdirectory per evaluation run.
        problems: List that problem lines are appended to.

    Returns:
        A ``(index, resolved)`` pair, where ``resolved`` maps ``"<model id>@<iteration>"`` to the
        result directories each checkpoint was built from, for the trace and thumbnail stages.
    """
    benchmarks: dict[str, Any] = manifest["benchmarks"]
    pins: dict[str, float] = manifest.get("pinned_reference") or {}
    convention: str = manifest.get("tag_convention", "")

    models: list[dict[str, Any]] = []
    resolved: dict[str, list[str]] = {}
    reference_id: str | None = None
    text_reference_id: str | None = None
    # Per-benchmark document counts. A benchmark has one split, so every checkpoint that ran it in
    # full agrees; the largest count wins so a partial run can only under-report itself, never the
    # benchmark. Checkpoints that disagree are logged rather than averaged away.
    doc_counts: dict[str, int] = {}
    doc_count_seen: dict[str, set[int]] = {}

    for family in manifest.get("families") or []:
        for run in family.get("runs") or []:
            model_id = f"{family['id']}/{run['id']}"
            is_reference = bool(run.get("is_reference"))
            if is_reference:
                reference_id = model_id
            if run.get("is_text_reference"):
                text_reference_id = model_id

            checkpoints: list[dict[str, Any]] = []
            for iteration, dirs in _checkpoint_dirs(results_root, run, family["id"], convention, problems):
                context = _context(model_id, iteration)
                resolved[f"{model_id}@{iteration}"] = [str(path) for path in dirs]

                results: dict[str, dict[str, Any]] = {}
                result_dir: dict[str, Path] = {}  # task -> the run dir whose results won (for display re-scores)
                for path in dirs:
                    for task, metrics in read_results_dir(path).items():
                        if task in results:
                            LOGGER.debug("%s: task '%s' overridden by newer dir %s", context, task, path.name)
                        results[task] = metrics
                        result_dir[task] = path

                sources = sample_file_sources(dirs)
                for task, spec in benchmarks.items():
                    count = benchmark_doc_count(task, spec, sources)
                    if count is None:
                        continue
                    doc_count_seen.setdefault(task, set()).add(count)
                    doc_counts[task] = max(doc_counts.get(task, 0), count)

                scores: dict[str, float] = {}
                missing: list[str] = []
                # Companions are display-only numbers beside a counted score, never in a mean:
                # "official" (CC-OCR's 13-subset score), "stock" (the stock scorer's number when the counted score
                # is a re-score) and "clean" (the score on items not found in the SFT data).
                companion_scores: dict[str, dict[str, float]] = {}
                for task, spec in benchmarks.items():
                    rescored = spec.get("rescore") or spec.get("clean")
                    pinned = is_reference and task in pins and not spec.get("rescore")
                    score = benchmark_score(task, spec, results, context, problems, pinned=pinned)
                    if pinned:
                        if score is not None and abs(score - float(pins[task])) > 0.05:
                            LOGGER.info("%s: '%s' %.2f on disk, pinned to %.2f", context, task, score, pins[task])
                        score = float(pins[task])
                    if rescored and score is not None:
                        extra = rescore_benchmark(task, spec, sources, context, problems)
                        if extra and extra["score"] is not None:
                            if extra["stored"] is not None and abs(extra["stored"] - score) > 0.1:
                                LOGGER.warning(
                                    "%s: '%s' stock score %.2f but its per-document samples average %.2f "
                                    "(results and samples from different runs?)",
                                    context, task, score, extra["stored"],
                                )  # fmt: skip
                            companion_scores.setdefault(task, {})["stock"] = score
                            score = extra["score"]
                        if extra and extra["clean"] is not None:
                            companion_scores.setdefault(task, {})["clean"] = extra["clean"]
                    if score is None:
                        missing.append(task)
                    else:
                        scores[task] = score

                for task, spec in benchmarks.items():
                    companion = spec.get("companion")
                    if not companion:
                        continue
                    value = benchmark_score(
                        companion["task"],
                        {"metric": companion["metric"], "category": spec["category"], "label": companion["label"]},
                        results,
                        context,
                        [],
                    )
                    if value is not None:
                        companion_scores.setdefault(task, {})["official"] = value

                for task, spec in benchmarks.items():
                    if spec.get("display_rescore") != "hb_answer_marker" or task not in scores:
                        continue
                    run_dir = result_dir.get(task)
                    # VLMEvalKit links <model>/<file> to the latest <model>/T<timestamp>/<file>: count the target once,
                    # and when a dir holds several runs, take the one the top-level link points at (VLMEvalKit's latest).
                    found = sorted(run_dir.rglob("*_HallusionBench_auxmatch.xlsx")) if run_dir else []
                    files = sorted({f.resolve() for f in found})
                    if len(files) > 1:
                        files = sorted({f.resolve() for f in found if not f.parent.name.startswith("T")})
                    if len(files) != 1:
                        LOGGER.info("%s: '%s' %d per-item files in %s; no answer-marker companion",
                                    context, task, len(files), run_dir.name if run_dir else "-")  # fmt: skip
                        continue
                    part = _cached(
                        "hb_answer_marker", task, files, lambda: hallusionbench_marker.answer_marker(files[0])
                    )
                    if part is None:
                        problems.append(f"{context}: '{task}' {files[0].name} lacks the per-item columns")
                    elif abs(part["stored"] - scores[task]) > 0.05:
                        problems.append(
                            f"{context}: '{task}' stock rule on {files[0].name} gives {part['stored']:.2f}, "
                            f"stored score {scores[task]:.2f}; answer-marker companion not shown"
                        )
                    else:
                        companion_scores.setdefault(task, {})["marker"] = part["robust"]

                checkpoints.append(
                    {
                        "iteration": iteration,
                        "scores": scores,
                        "companion_scores": companion_scores,
                        "pct_ref": {},
                        "missing": missing,
                        "mean_pct_ref": None,
                    }
                )
                LOGGER.info("%s: %d dirs, %d/%d benchmarks", context, len(dirs), len(scores), len(benchmarks))

            if not checkpoints:
                LOGGER.info("%s: no checkpoints resolved, omitted from the index", model_id)
                continue

            models.append(
                {
                    "id": model_id,
                    "family": family["id"],
                    "label": run.get("label", run["id"]),
                    "hypothesis": run.get("hypothesis"),
                    "status": run.get("status") or ("reference" if is_reference else None),
                    "train_iters": run.get("train_iters"),
                    # {run, override}: the earlier run the page draws faintly behind this one, at the same
                    # fraction of training; benchmarks the override run scored come only from it.
                    "compare_to": run.get("compare_to"),
                    # Size class (runs.yaml `size_class`, default "2b"): which reference this model is scored against.
                    "size_class": run.get("size_class") or DEFAULT_SIZE_CLASS,
                    "checkpoints": checkpoints,
                }
            )

    reference_scores: dict[str, float] = {}
    if reference_id is None:
        problems.append("manifest declares no run with 'is_reference: true'; pct_ref cannot be computed")
    else:
        for model in models:
            if model["id"] == reference_id and model["checkpoints"]:
                reference_scores = model["checkpoints"][0]["scores"]

    # Text benchmarks are scored against the BACKBONE the SFT run started from, not the VL reference.
    # The question a text row answers is "what did multimodal training cost this LLM", and only the
    # backbone can answer it -- the VL reference went through its own multimodal training, so dividing
    # by it measures something else entirely. Mixing the two denominators inside one section mean would
    # make that mean meaningless, so the denominator is chosen per benchmark by modality.
    text_reference_scores: dict[str, float] = {}
    if text_reference_id is not None:
        for model in models:
            if model["id"] == text_reference_id and model["checkpoints"]:
                text_reference_scores = model["checkpoints"][0]["scores"]
    text_tasks = {task for task, spec in benchmarks.items() if spec.get("modality") == "text"}
    if text_tasks and not text_reference_scores:
        problems.append(
            "text benchmarks are present but no run carries 'is_text_reference: true'; "
            "their pct_ref would use the vision reference, which answers a different question"
        )

    # Size classes (2026-11-04): a 2B model is scored against the 2B reference, an 8B/9B model against the 8B one.
    # The default class keeps the is_reference / is_text_reference runs above, so a manifest without
    # `size_classes:` behaves exactly as before. A class without a text reference leaves text pct_ref null
    # rather than dividing by a reference that answers a different question.
    def _scores_of(model_id: str | None) -> dict[str, float]:
        for model in models:
            if model["id"] == model_id and model["checkpoints"]:
                return model["checkpoints"][0]["scores"]
        return {}

    size_classes: list[dict[str, Any]] = []
    for spec in manifest.get("size_classes") or [{"id": DEFAULT_SIZE_CLASS, "label": DEFAULT_SIZE_CLASS}]:
        cls_ref = spec.get("reference") or (reference_id if spec["id"] == DEFAULT_SIZE_CLASS else None)
        cls_text = spec.get("text_reference") or (text_reference_id if spec["id"] == DEFAULT_SIZE_CLASS else None)
        if cls_ref and not _scores_of(cls_ref):
            problems.append(f"size class '{spec['id']}': reference '{cls_ref}' has no exported checkpoint")
        size_classes.append(
            {
                "id": spec["id"],
                "label": spec.get("label", spec["id"]),
                "reference": {"id": cls_ref, "scores": _scores_of(cls_ref)},
                "text_reference": {"id": cls_text, "scores": _scores_of(cls_text)},
            }
        )
    class_refs = {c["id"]: c for c in size_classes}
    for model in models:
        if model["size_class"] not in class_refs:
            problems.append(f"model '{model['id']}': unknown size_class '{model['size_class']}'")

    for model in models:
        cls = class_refs.get(model["size_class"]) or class_refs.get(DEFAULT_SIZE_CLASS) or {}
        cls_vision = (cls.get("reference") or {}).get("scores") or {}
        cls_text = (cls.get("text_reference") or {}).get("scores") or {}
        for checkpoint in model["checkpoints"]:
            # Keyed on 'scores', not filtered by it: the page pairs the two dicts, so a benchmark the
            # reference never ran (embspatial) is an explicit null here rather than an absent key.
            def _denominator(task: str, cls_vision=cls_vision, cls_text=cls_text) -> dict[str, float]:
                return cls_text if task in text_tasks else cls_vision

            pct_ref = {
                task: (round(score / _denominator(task)[task] * 100.0, 2) if _denominator(task).get(task) else None)
                for task, score in checkpoint["scores"].items()
            }
            checkpoint["pct_ref"] = pct_ref
            # Two means, never one: a text pct is against the backbone and a vision pct against the VL
            # reference, so averaging them together would be a number with no denominator. The headline
            # mean_pct_ref keeps its meaning (vs the VL reference); text gets mean_pct_text_ref.
            comparable = [v for task, v in pct_ref.items() if v is not None and task not in text_tasks]
            if comparable:
                checkpoint["mean_pct_ref"] = round(sum(comparable) / len(comparable), 2)
            comparable_text = [v for task, v in pct_ref.items() if v is not None and task in text_tasks]
            checkpoint["mean_pct_text_ref"] = (
                round(sum(comparable_text) / len(comparable_text), 2) if comparable_text else None
            )

    # Category order follows the manifest's taxonomy (domain by domain), so every view groups a
    # domain's categories together. Only categories that hold a benchmark are emitted.
    domains, category_info = _taxonomy(manifest, problems)
    used = {spec["category"] for spec in benchmarks.values()}
    categories: list[str] = [cat for cat in category_info if cat in used]
    for task, spec in benchmarks.items():
        if spec["category"] not in category_info:
            problems.append(f"benchmark '{task}': category '{spec['category']}' is not in the manifest taxonomy")
            if spec["category"] not in categories:
                categories.append(spec["category"])
    modality_caveats: dict[str, Any] = manifest.get("modality_caveats") or {}
    caveats = [(f"benchmark '{task}'", spec.get("caveat")) for task, spec in benchmarks.items()]
    caveats += [(f"modality_caveats '{mod}'", caveat) for mod, caveat in modality_caveats.items()]
    for where, caveat in caveats:
        if caveat is None:
            continue
        if not isinstance(caveat, dict) or caveat.get("kind") not in CAVEAT_KINDS or not caveat.get("text"):
            problems.append(f"{where}: caveat needs kind (one of {', '.join(CAVEAT_KINDS)}) and text, got {caveat!r}")
    for task, spec in benchmarks.items():
        if spec.get("rescore") and spec["rescore"] not in RESCORE_MODES:
            problems.append(f"benchmark '{task}': rescore must be one of {', '.join(RESCORE_MODES)}")
        if spec.get("display_rescore") and spec["display_rescore"] not in DISPLAY_RESCORE_MODES:
            problems.append(f"benchmark '{task}': display_rescore must be one of {', '.join(DISPLAY_RESCORE_MODES)}")
        clean = spec.get("clean")
        if clean:
            path = clean.get("matched_docs") if isinstance(clean, dict) else None
            if not path or not _matched_path(path).is_file():
                problems.append(f"benchmark '{task}': clean.matched_docs {path!r} is not a file")
            elif clean.get("benchmark") not in _matched_docs(path):
                problems.append(f"benchmark '{task}': clean.benchmark {clean.get('benchmark')!r} not in {path}")

    modalities: list[str] = []
    for spec in benchmarks.values():
        modality = spec.get("modality")
        if modality and modality not in modalities:
            modalities.append(modality)

    for task, seen in sorted(doc_count_seen.items()):
        if len(seen) > 1:
            LOGGER.warning(
                "benchmark '%s': checkpoints stored %s documents; reporting the largest",
                task,
                "/".join(str(value) for value in sorted(seen)),
            )
    for task in benchmarks:
        if task not in doc_counts:
            LOGGER.info("benchmark '%s': no sample file under any resolved run dir, n_docs is null", task)

    index = {
        "generated": datetime.now().astimezone().replace(microsecond=0).isoformat(),
        "categories": categories,
        "domains": [domain for domain in domains if any(c in used for c in domain["categories"])],
        "category_info": {cat: category_info[cat] for cat in categories if cat in category_info},
        "modalities": modalities,
        "modality_caveats": modality_caveats,
        "benchmarks": {
            task: {
                "label": spec["label"],
                "category": spec["category"],
                "modality": spec.get("modality"),
                "n_docs": doc_counts.get(task),
                "pct_ref_against": (text_reference_id if task in text_tasks else reference_id),
                "max_gen_tokens": spec.get("max_gen_tokens"),
                "caveat": spec.get("caveat"),
                "languages": spec.get("languages"),
                "rescore": spec.get("rescore"),
                "companions": _companion_specs(spec),
            }
            for task, spec in benchmarks.items()
        },
        "reference": {"id": reference_id, "scores": reference_scores},
        "text_reference": {"id": text_reference_id, "scores": text_reference_scores},
        "size_classes": size_classes,
        "models": models,
        "comparisons": manifest.get("comparisons") or [],
    }
    return index, resolved


# Whole-index entry points the optional sibling stages may expose, in the order they are tried.
# Each is called as fn(index=..., out_dir=..., results_root=..., resolved=...). ``site_traces`` also
# exposes a per-benchmark build_traces(); driving that one is the trace stage's own business, not
# this exporter's, so it is deliberately not called here.
OPTIONAL_STAGES = (
    ("site_traces", ("build_all_traces", "build_site_traces", "build_traces_for_index")),
    ("site_traces", ("build_reasoning_stats",)),
    ("site_thumbs", ("build_all_thumbs", "build_site_thumbs", "build_thumbs_for_index")),
)


def run_optional_stages(
    index: dict[str, Any], out_dir: Path, results_root: Path, resolved: dict, *, use_cache: bool = True
) -> None:
    """Run the paired-trace and thumbnail exporters if those sibling modules expose a whole-index API.

    Both stages are optional. This exporter is useful on its own, so a module that is absent, that
    exposes no whole-index entry point, or that raises is logged and stepped over rather than being
    allowed to fail the build.

    Args:
        index: The index that was just written.
        out_dir: ``evals/site/data``; each stage writes its own subdirectory under it.
        results_root: Directory holding one subdirectory per evaluation run.
        resolved: Mapping of ``"<model id>@<iteration>"`` to the result directories it was built
            from, as strings, oldest first.
        use_cache: Passed as ``use_cache=`` to a stage whose entry point accepts it (``--no-cache``).
    """
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)

    for module_name, entry_points in OPTIONAL_STAGES:
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            LOGGER.warning("skipping %s: not importable (%s)", module_name, exc)
            continue
        function = next((fn for fn in (getattr(module, name, None) for name in entry_points) if callable(fn)), None)
        if function is None:
            LOGGER.warning(
                "skipping %s: it exposes none of %s(index, out_dir, results_root, resolved)",
                module_name,
                "/".join(entry_points),
            )
            continue
        LOGGER.info("running %s.%s()", module_name, function.__name__)
        extra = {"use_cache": use_cache} if "use_cache" in inspect.signature(function).parameters else {}
        started = time.monotonic()
        try:
            function(index=index, out_dir=out_dir, results_root=results_root, resolved=resolved, **extra)
            LOGGER.info("%s.%s() took %.0f s", module_name, function.__name__, time.monotonic() - started)
        except Exception as exc:  # noqa: BLE001 - an optional stage must never fail the core export
            LOGGER.warning("%s.%s() failed, continuing without it: %s", module_name, function.__name__, exc)


def load_manifest(path: Path) -> dict[str, Any]:
    """Parse ``runs.yaml`` and reject any schema this exporter was not written against."""
    manifest = yaml.safe_load(path.read_text())
    if manifest.get("schema") != 2:
        raise SystemExit(f"{path}: expected 'schema: 2', found {manifest.get('schema')!r}")
    return manifest


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="path to runs.yaml")
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path(os.environ.get("EVALS_RESULTS_ROOT", DEFAULT_RESULTS_ROOT)),
        help="directory holding one subdirectory per evaluation run",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="where index.json is written")
    parser.add_argument("--check", action="store_true", help="validate against disk, write nothing, exit non-zero")
    parser.add_argument("--skip-traces-and-thumbs", action="store_true", help="index.json only")
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help=f"ignore and do not update the build caches under <out-dir>/{CACHE_DIRNAME}/ (a cold, full rebuild)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr
    )

    if not args.results_root.is_dir():
        LOGGER.error("results root %s does not exist", args.results_root)
        return 2

    global _DOC_COUNTS, _RESCORES
    cache_dir = args.out_dir / CACHE_DIRNAME
    _DOC_COUNTS = JsonCache(cache_dir / "doc_counts.json", enabled=not args.no_cache)
    _RESCORES = JsonCache(cache_dir / "rescores.json", enabled=not args.no_cache)

    manifest = load_manifest(args.manifest)
    problems: list[str] = []
    index, resolved = build_index(manifest, args.results_root, problems)
    _DOC_COUNTS.save()  # also under --check: the cache is not an output, and the next build reuses it
    _RESCORES.save()

    for problem in problems:
        LOGGER.error("PROBLEM %s", problem)

    if args.check:
        if problems:
            LOGGER.error("%d problem(s) found; nothing written", len(problems))
            return 1
        LOGGER.info("check passed: %d model(s), no problems", len(index["models"]))
        return 0

    if problems:
        LOGGER.warning("building anyway with %d unresolved problem(s); run --check before publishing", len(problems))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "index.json"
    out_path.write_text(json.dumps(index, indent=2, ensure_ascii=False, sort_keys=False) + "\n")
    LOGGER.info("wrote %s (%.1f KiB)", out_path, out_path.stat().st_size / 1024)

    if not args.skip_traces_and_thumbs:
        run_optional_stages(index, args.out_dir, args.results_root, resolved, use_cache=not args.no_cache)
    return 0


if __name__ == "__main__":
    sys.exit(main())
