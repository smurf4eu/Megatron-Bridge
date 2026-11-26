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

"""Paired trace extractor for the EuroVL eval dashboard.

The dashboard's trace view answers one question: *where is this checkpoint losing, and what does the
best model say on the very same document?* That only works if the two runs are joined on ``doc_id``
rather than sampled independently -- see ``evals/site/NOTES.md``, section "Traces are PAIRED, not
sampled". This module performs that join and writes one JSON file per (model, checkpoint, benchmark)
holding ~60 documents, weighted toward the diagnostic bucket (best right / current wrong).

Two traps from NOTES.md are handled explicitly here:

* The per-document score lives under a **task-specific** key and is sometimes a **dict**
  (``ocrbench_accuracy``, ``erqa_acc``, ``mint_perception_score``, mmstar's ``average``). A
  truthiness test on a dict marks every document correct, which has already happened. All known
  shapes go through :func:`resolve_doc_score`, which raises rather than guesses.
* The metric key is matched **exactly**; nothing here scans for a plausible float.

Usage (standalone smoke test, login node)::

    python evals/common/site_traces.py --benchmark ocrbench --metric ocrbench_accuracy \\
        --current 'sft12500_vision_vision_*' --best qwen3vl_2b_instruct_20260914_2217 \\
        --model-id eurovl-qwen3/sft-full-mix --iteration 12500 \\
        --best-id reference/qwen3-vl-2b --out /tmp/ocrbench.json --examples 2
"""

import argparse
import ast
import glob
import hashlib
import json
import logging
import os
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from build_site_data import ANY_SAMPLE_GLOB, sample_files, sample_task_name
from site_cache import CACHE_DIRNAME, JsonCache, fingerprint, key_of, source_digest


logger = logging.getLogger(__name__)

RESULTS_ROOT = os.environ.get("EVALS_RESULTS_ROOT", "/e/scratch/e-ext-2025e01-100/eurovl/results")

#: Option letters for lm-eval's loglikelihood tasks (MMLU, GPQA), whose stored response is a list
#: of ``[logprob, is_greedy]`` pairs rather than text and whose ``target`` is a choice index.
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

#: Bucket name -> how many documents we would like, in priority order. 60 in total.
DEFAULT_BUCKET_TARGETS: dict[str, int] = {
    "best_right_current_wrong": 25,
    "both_wrong": 15,
    "both_right": 10,
    "current_right_best_wrong": 10,
}

#: Scalar fields a per-document metric dict may use for its score, tried in this order.
_DICT_SCORE_KEYS = ("score", "is_correct", "true_false", "correct", "accuracy")

#: Default cut-off above which a per-document score counts as "right". Binary metrics are 0/1 and
#: unaffected; graded ones (``anls``) need a threshold and 0.5 is the usual reading of a partial match.
DEFAULT_CORRECT_THRESHOLD = 0.5

PROMPT_CHARS = 1200
#: Response cut-off. 800 was too short to read a chain of reasoning: it truncated 335 of the 7200
#: stored responses (4.7%), including every long answer on MMMU, MathVista and MMStar. 8000 keeps
#: 142 of those 335 whole and costs ~1.5 MB over the 61 trace files (~4% of the published bundle).
#: The 193 still cut (2.7%) are runaway generations of 20k-87k characters — carrying those in full
#: would add ~6 MB to show a repeating loop — so the page labels them as truncated instead, using
#: ``resp_len`` to say how long the original was.
RESPONSE_CHARS = 8000
ELLIPSIS = " […]"

_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


#: Cache entries built by a different version of this module or of the sample-file helpers are stale.
_SOURCE_DIGEST = source_digest(__file__, Path(__file__).with_name("build_site_data.py"))


def _task_files(directories: Sequence[str | Path], tasks: Sequence[str]) -> list[Path]:
    """Every sample file :func:`load_task_records` reads for ``tasks`` from ``directories``, sorted."""
    return sorted(
        {path for directory in directories for task in tasks for path in sample_files(Path(directory), task)}
    )


class TraceError(RuntimeError):
    """Raised when sample files or metric values are not in a shape this exporter can trust."""


# --------------------------------------------------------------------------------------------------
# score resolution
# --------------------------------------------------------------------------------------------------


def _coerce_scalar(value: Any) -> float | None:
    """Return ``value`` as a float if it is a scalar score, else ``None``.

    Args:
        value: Candidate score read out of a sample record.

    Returns:
        The score as a float, or ``None`` if ``value`` is not a bool/int/float.
    """
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _answer_match(predicted: Any, gold: Any) -> float:
    """Return 1.0 if a parsed prediction matches the gold option, else 0.0.

    Args:
        predicted: Parsed prediction; a list (as MMMU writes it) is reduced to its first element.
        gold: Gold answer string.

    Returns:
        1.0 on a case-insensitive, whitespace-stripped match, else 0.0.
    """
    if isinstance(predicted, (list, tuple)):
        predicted = predicted[0] if predicted else ""
    return float(str(predicted).strip().casefold() == str(gold).strip().casefold())


def resolve_doc_score(record: Mapping[str, Any], metric: str) -> float:
    """Return the per-document score stored under ``metric``, covering every shape these tasks write.

    The shapes seen on disk are a bare float (``anls``, ``exact_match``, ``acc``, ``alm_bench_acc``),
    a bool (``lvbench_score``), or a dict carrying the score under ``score`` (``ocrbench_accuracy``,
    mmstar's ``average``), ``is_correct`` (``erqa_acc``, ``blink_acc``, ``embspatial_acc``),
    ``true_false`` (``mathvista_rule_accuracy``), or as a prediction/gold pair
    (``mint_perception_score``'s ``pred_answer``/``answer_option``, ``mmmu_acc``'s
    ``parsed_pred``/``answer``, ``muirbench_score_overall``'s ``pred``/``answer``).

    Args:
        record: One decoded line of a ``*_samples_<task>.jsonl`` file.
        metric: Exact metric key to read. Never a prefix -- ``alm_bench_acc`` also prefixes
            ``alm_bench_acc_stderr``, which once reported 100x a standard error as a score.

    Returns:
        The document's score as a float.

    Raises:
        TraceError: If ``metric`` is absent, or its value is in no recognised shape.
    """
    if metric not in record:
        raise TraceError(f"metric {metric!r} not present in record (keys: {sorted(record)})")
    value = record[metric]

    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]

    scalar = _coerce_scalar(value)
    if scalar is not None:
        return scalar

    if isinstance(value, str):
        try:
            return float(value)
        except ValueError as exc:
            raise TraceError(f"metric {metric!r} is a non-numeric string {value!r}") from exc

    if isinstance(value, Mapping):
        for key in _DICT_SCORE_KEYS:
            if key in value:
                scalar = _coerce_scalar(value[key])
                if scalar is None:
                    raise TraceError(f"metric {metric!r} has a non-scalar {key!r}: {value[key]!r}")
                return scalar
        if "pred_answer" in value and "answer_option" in value:
            return _answer_match(value["pred_answer"], value["answer_option"])
        if "parsed_pred" in value and "answer" in value:
            return _answer_match(value["parsed_pred"], value["answer"])
        if "pred" in value and "answer" in value:
            # muirbench_score_overall. Verified against three stored runs (EuroVL it12500/it18615 and
            # Qwen3-VL-2B): a casefolded pred == answer reproduces the aggregate to four decimals
            # (0.2988 / 0.3258 / 0.3704), so this is upstream's rule, not an approximation of it.
            return _answer_match(value["pred"], value["answer"])
        raise TraceError(f"metric {metric!r} is a dict with no recognised score field (keys: {sorted(value)})")

    raise TraceError(f"metric {metric!r} has unsupported type {type(value).__name__}")


def aggregate_tasks(
    records_by_task: Mapping[str, Mapping[int, Mapping[str, Any]]],
    metric: str,
    mode: str = "auto",
) -> float:
    """Return a benchmark's score, in percent, averaging the member tasks unweighted.

    A benchmark made of several lmms-eval tasks (ALM-Bench's 24 languages, ViMUL's 5) scores each
    task and then averages the task scores. The tasks differ wildly in size -- ViMUL's English split
    is 1190 documents against 214 for Spanish -- so a flat document mean is a different number:
    57.1 for the reference where its pinned value is 52.8.

    Args:
        records_by_task: Task name -> ``doc_id`` -> sample record.
        metric: Exact metric key.
        mode: Aggregation mode used within each task; see :func:`aggregate_score`.

    Returns:
        The mean of the per-task scores, each already multiplied by 100.

    Raises:
        TraceError: If ``records_by_task`` is empty.
    """
    if not records_by_task:
        raise TraceError(f"no tasks to aggregate for metric {metric!r}")
    per_task = [aggregate_score(records.values(), metric, mode) for records in records_by_task.values()]
    return sum(per_task) / len(per_task)


def aggregate_score(records: Iterable[Mapping[str, Any]], metric: str, mode: str = "auto") -> float:
    """Return the benchmark-level score, in percent, for a set of sample records.

    Args:
        records: Decoded sample records for one benchmark.
        metric: Exact metric key.
        mode: ``"mean"`` averages over documents. ``"group_mean"`` averages per ``l2_category``
            first and then over categories, which is how lmms-eval aggregates MMStar (a flat mean
            gives 46.5 where the reported number is 47.4). ``"auto"`` uses ``"group_mean"`` when
            every record carries an ``l2_category``, else ``"mean"``.

    Returns:
        The aggregate score multiplied by 100.

    Raises:
        TraceError: If ``records`` is empty or ``mode`` is unknown.
    """
    rows = list(records)
    if not rows:
        raise TraceError(f"no records to aggregate for metric {metric!r}")
    if mode not in ("auto", "mean", "group_mean"):
        raise TraceError(f"unknown aggregate mode {mode!r}")

    groups: dict[str, list[float]] = {}
    scores: list[float] = []
    grouped = True
    for record in rows:
        score = resolve_doc_score(record, metric)
        scores.append(score)
        value = record[metric]
        category = value.get("l2_category") if isinstance(value, Mapping) else None
        if category is None:
            grouped = False
        else:
            groups.setdefault(str(category), []).append(score)

    use_groups = mode == "group_mean" or (mode == "auto" and grouped)
    if use_groups:
        if not groups:
            raise TraceError(f"group_mean requested for metric {metric!r} but no record carries l2_category")
        means = [sum(values) / len(values) for values in groups.values()]
        return 100.0 * sum(means) / len(means)
    return 100.0 * sum(scores) / len(scores)


# --------------------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------------------


def _expand_run_dirs(run_dirs: Sequence[str | Path], results_root: str | Path) -> list[Path]:
    """Expand run-dir names or globs into existing directories under ``results_root``.

    Args:
        run_dirs: Directory names, absolute paths, or shell globs of either.
        results_root: Root the relative entries are resolved against.

    Returns:
        Sorted, de-duplicated list of existing directories.

    Raises:
        TraceError: If an entry matches nothing. A silently empty glob would attribute a run to the
            wrong checkpoint, which is exactly what ``runs.yaml`` exists to prevent.
    """
    resolved: list[Path] = []
    for entry in run_dirs:
        pattern = str(entry)
        if not os.path.isabs(pattern):
            pattern = os.path.join(str(results_root), pattern)
        matches = [Path(p) for p in sorted(glob.glob(pattern)) if os.path.isdir(p)]
        if not matches:
            raise TraceError(f"run-dir pattern {entry!r} matched no directory under {results_root}")
        resolved.extend(matches)
    return sorted(dict.fromkeys(resolved))


def load_task_records(
    run_dirs: Sequence[str | Path],
    task: str,
    *,
    results_root: str | Path = RESULTS_ROOT,
    filter_name: str | None = None,
) -> dict[int, dict[str, Any]]:
    """Load one task's per-document records from a set of run directories, keyed by ``doc_id``.

    Both harnesses shard a task across ``gpu*/`` subdirectories and stamp each file with the run's
    timestamp, so a task's documents may be spread over several files. Files are read in sorted
    order; a repeated ``doc_id`` keeps the last one read and is counted in the log.

    lm-eval writes one row per (document, filter): GSM8K's file holds every document twice, once
    under ``strict-match`` and once under ``flexible-extract``. Without ``filter_name`` the later row
    would silently win, so a task with several filters must say which one the dashboard scores.

    Args:
        run_dirs: Run-dir names, paths, or globs holding the run's results.
        task: Leaf task name, as it appears in the sample file name.
        results_root: Root for relative entries in ``run_dirs``.
        filter_name: Keep only rows whose ``filter`` field equals this; rows with no such field
            (lmms-eval) are always kept.

    Returns:
        Mapping of ``doc_id`` to the decoded sample record.

    Raises:
        TraceError: If no sample file for ``task`` exists under any of the run dirs.
    """
    directories = _expand_run_dirs(run_dirs, results_root)
    files: list[Path] = []
    for directory in directories:
        files.extend(sample_files(directory, task))
    if not files:
        raise TraceError(f"no sample file for task {task!r} under {[str(d) for d in directories]}")

    records: dict[int, dict[str, Any]] = {}
    duplicates = 0
    filters_seen: set[str] = set()
    for path in sorted(files):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                row_filter = record.get("filter")
                if row_filter is not None:
                    filters_seen.add(str(row_filter))
                    if filter_name is not None and str(row_filter) != filter_name:
                        continue
                doc_id = int(record["doc_id"])
                if doc_id in records:
                    duplicates += 1
                records[doc_id] = record
    if filter_name is None and len(filters_seen) > 1:
        logger.warning(
            "task %s stores %d filters %s and the manifest pins none; the last row per doc_id won",
            task,
            len(filters_seen),
            sorted(filters_seen),
        )
    if filter_name is not None and filters_seen and filter_name not in filters_seen:
        raise TraceError(f"task {task!r}: pinned filter {filter_name!r} not among {sorted(filters_seen)}")
    logger.debug(
        "task %s: %d docs from %d file(s)%s",
        task,
        len(records),
        len(files),
        f", {duplicates} duplicate doc_id(s) overwritten" if duplicates else "",
    )
    return records


# --------------------------------------------------------------------------------------------------
# text handling
# --------------------------------------------------------------------------------------------------


def _as_text(value: Any) -> str:
    """Render a record field as display text.

    Args:
        value: A field such as ``input``, ``target`` or ``filtered_resps``. lmms-eval stores a
            response either as a string or as a one-element list.

    Returns:
        The field as a string; a list is joined on " | ".
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return " | ".join(_as_text(item) for item in value)
    return str(value)


#: One user turn of a ChatML-templated request (Qwen3 and EuroLLM both use this format).
_USER_TURN_RE = re.compile(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", re.S)


def _prompt_text(record: Mapping[str, Any]) -> str:
    """Return the prompt a record was scored on, from either harness's layout.

    lmms-eval stores it under ``input``. lm-eval stores the rendered request under
    ``arguments.gen_args_0.arg_0`` -- chat template included, and for a few-shot task (GSM8K,
    MATH-500, MMLU-Pro) every exemplar as its own user/assistant turn ahead of the real question.
    Only the LAST user turn is the document; keeping the whole request would show a truncated
    exemplar in place of the question, which is what the first export did.
    """
    if record.get("input") is not None:
        return _as_text(record["input"])
    arguments = record.get("arguments")
    if isinstance(arguments, Mapping):
        first = next(iter(arguments.values()), None)
        if isinstance(first, Mapping) and "arg_0" in first:
            rendered = _as_text(first["arg_0"])
            turns = _USER_TURN_RE.findall(rendered)
            return turns[-1].strip() if turns else rendered
    return ""


def _loglikelihood_choice(value: Any) -> int | None:
    """Return the argmax index if ``value`` is lm-eval's loglikelihood response ``[[logprob, is_greedy], ...]``.

    MMLU and GPQA are scored this way: the "response" is one logprob per answer option (stored as
    strings), and ``acc`` is whether the argmax equals the ``target`` index. Anything else -> ``None``.
    """
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    scores: list[float] = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return None
        try:
            scores.append(float(item[0]))
        except (TypeError, ValueError):
            return None
    return max(range(len(scores)), key=scores.__getitem__)


def _response_text(record: Mapping[str, Any]) -> str:
    """Render ``filtered_resps`` for display; a loglikelihood response becomes its chosen letter."""
    value = record.get("filtered_resps")
    choice = _loglikelihood_choice(value)
    if choice is not None:
        return f"{_LETTERS[choice]}  (loglikelihood argmax over {len(value)} options)"
    return _as_text(value)


#: Minimum words of rationale (response minus its final answer) for a response to count as reasoning
#: rather than a bare answer. Agreed with the user on 2026-10-13; the dashboard states it verbatim.
REASONING_MIN_WORDS = 15

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")
#: Prompt cues. Searched over the whole rendered request, so few-shot exemplars count: lm-eval's
#: GSM8K and MMLU-Pro ask for reasoning only through their CoT demonstrations.
_ASKS_REASONING_RE = re.compile(
    r"step[- ]by[- ]step|think|chain of thought|explain|show your work|reasoning process", re.I
)
_ASKS_DIRECT_RE = re.compile(
    r"answer with the option'?s? letter|single word or phrase|answer directly|only the (?:letter|option|number)"
    r"|without (?:any )?explanation|do not explain|directly answer",
    re.I,
)


def _raw_response_text(record: Mapping[str, Any]) -> str | None:
    """Return the model's full generation, before any answer-extraction filter, or ``None``.

    lm-eval keeps the generation under ``resps`` and the extracted answer under ``filtered_resps``.
    lmms-eval drops ``resps`` whenever it equals ``filtered_resps``
    (``loggers/evaluation_tracker.py``), so a missing ``resps`` means the filtered text IS the
    generation. Loglikelihood tasks generate nothing and return ``None``.
    """
    if _loglikelihood_choice(record.get("filtered_resps")) is not None:
        return None
    value = record.get("resps", record.get("filtered_resps"))
    while isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    return _as_text(value)


def rationale_words(raw: str, final: str) -> int:
    """Count the words of a response that are not its final answer.

    The final-answer span is the extracted answer when a filter produced one that occurs in the
    response (its last occurrence), else the last non-empty line of a multi-line response, else the
    last sentence. What remains is the rationale. Deliberately simple: the rule is shown on the page
    and spot-checked by hand, and no model judges whether reasoning is "real".
    """
    text = raw.strip()
    final = final.strip()
    if final and final != text and final in text:
        cut = text.rfind(final)
        remainder = text[:cut] + text[cut + len(final) :]
    else:
        lines = [line for line in text.splitlines() if line.strip()]
        if len(lines) > 1:
            remainder = "\n".join(lines[:-1])
        else:
            sentences = _SENTENCE_END_RE.split(text)
            remainder = " ".join(sentences[:-1])
    return len(_WORD_RE.findall(remainder))


def _request_text(record: Mapping[str, Any]) -> str:
    """Return the whole rendered request (all turns), for prompt-style cues."""
    if record.get("input") is not None:
        return _as_text(record["input"])
    arguments = record.get("arguments")
    if isinstance(arguments, Mapping):
        first = next(iter(arguments.values()), None)
        if isinstance(first, Mapping) and "arg_0" in first:
            return _as_text(first["arg_0"])
    return ""


def prompt_style(record: Mapping[str, Any]) -> str:
    """Classify what the prompt asks for: ``reasoning``, ``direct``, ``both`` or ``unspecified``."""
    request = _request_text(record)
    wants_reasoning = bool(_ASKS_REASONING_RE.search(request))
    wants_direct = bool(_ASKS_DIRECT_RE.search(request))
    if wants_reasoning and wants_direct:
        return "both"
    if wants_reasoning:
        return "reasoning"
    if wants_direct:
        return "direct"
    return "unspecified"


def _reasoning_fields(record: Mapping[str, Any], response_chars: int) -> dict[str, Any]:
    """Per-document reasoning fields for a trace side: the full generation and its rationale length."""
    raw = _raw_response_text(record)
    if raw is None:
        return {}
    words = rationale_words(raw, _as_text(record.get("filtered_resps")))
    fields: dict[str, Any] = {"rationale_words": words, "reasoning": words >= REASONING_MIN_WORDS}
    if raw.strip() != _response_text(record).strip():
        fields["raw"], fields["raw_len"] = _truncate(raw, response_chars)
    return fields


def _gold_display(record: Mapping[str, Any]) -> str:
    """Render ``target`` for display; a loglikelihood task's choice index becomes its letter."""
    value = record.get("target")
    if _loglikelihood_choice(record.get("filtered_resps")) is not None:
        try:
            return _LETTERS[int(str(value).strip())]
        except (ValueError, IndexError):
            pass
    return _gold_text(value)


def _gold_text(value: Any) -> str:
    """Render the gold answer, unwrapping the list repr several tasks store it as.

    DocVQA and OCRBench write ``target`` as ``str(list_of_accepted_answers)``, so the raw field
    reads ``"['Chatswood Epping', 'Chatswood, Epping']"``. The alternatives are joined on " | "
    instead. Anything that does not parse as a list of scalars is passed through untouched.

    Args:
        value: The record's ``target`` field.

    Returns:
        Display text for the gold answer.
    """
    text = _as_text(value)
    stripped = text.strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        try:
            parsed = ast.literal_eval(stripped)
        except (ValueError, SyntaxError):
            return text
        if isinstance(parsed, (list, tuple)) and all(isinstance(item, (str, int, float, bool)) for item in parsed):
            return " | ".join(str(item) for item in parsed)
    return text


def _truncate(text: str, limit: int) -> tuple[str, int]:
    """Truncate ``text`` to ``limit`` characters with an explicit marker.

    Args:
        text: Text to truncate.
        limit: Maximum number of characters kept from ``text``.

    Returns:
        Tuple of (possibly truncated text with a trailing marker, original character count).
    """
    original = len(text)
    if original <= limit:
        return text, original
    return text[:limit].rstrip() + ELLIPSIS, original


def sanitize(name: str) -> str:
    """Return ``name`` reduced to characters that are safe in a file name.

    Args:
        name: A model id such as ``eurovl-qwen3/sft-full-mix`` or a benchmark label.

    Returns:
        The name with every run of unsafe characters replaced by a single ``-``.
    """
    return _UNSAFE_NAME.sub("-", name).strip("-")


def trace_filename(model_id: str, iteration: int | None, benchmark: str) -> str:
    """Return the dashboard's file name for one model/checkpoint/benchmark trace.

    Args:
        model_id: Stable ``family/run`` id from ``runs.yaml``.
        iteration: Checkpoint iteration, or ``None`` for a reference model with no iteration.
        benchmark: Benchmark key from ``runs.yaml``.

    Returns:
        File name of the form ``<model>__it<iteration>__<benchmark>.json``.
    """
    tag = "latest" if iteration is None else str(iteration)
    return f"{sanitize(model_id)}__it{tag}__{sanitize(benchmark)}.json"


# --------------------------------------------------------------------------------------------------
# bucketing and sampling
# --------------------------------------------------------------------------------------------------


def _bucket_of(current_right: bool, best_right: bool) -> str:
    """Return the bucket name for one document's pair of outcomes.

    Args:
        current_right: Whether the current checkpoint scored at or above the threshold.
        best_right: Whether the comparison model did.

    Returns:
        One of the four bucket names.
    """
    if best_right and not current_right:
        return "best_right_current_wrong"
    if current_right and not best_right:
        return "current_right_best_wrong"
    return "both_right" if current_right else "both_wrong"


def _allocate(available: Mapping[str, int], targets: Mapping[str, int], total: int) -> dict[str, int]:
    """Spread ``total`` picks over the buckets, redistributing whatever a short bucket cannot supply.

    Args:
        available: Bucket name -> number of paired documents in it.
        targets: Bucket name -> preferred number of picks, in priority order.
        total: Total number of documents wanted.

    Returns:
        Bucket name -> number of documents to sample.
    """
    take = {name: min(targets.get(name, 0), available.get(name, 0)) for name in targets}
    deficit = total - sum(take.values())
    while deficit > 0:
        spare = [name for name in targets if available.get(name, 0) > take[name]]
        if not spare:
            break
        for name in spare:
            if deficit == 0:
                break
            take[name] += 1
            deficit -= 1
    return take


def _seeded_rng(*parts: str) -> random.Random:
    """Return a Random seeded only on the given strings, so rebuilds pick the same documents.

    Args:
        *parts: Strings identifying the trace, typically the benchmark and metric.

    Returns:
        A deterministically seeded ``random.Random``.
    """
    digest = hashlib.sha256("\u0000".join(parts).encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


# --------------------------------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------------------------------


def build_traces(
    current_run_dirs: Sequence[str | Path],
    best_run_dirs: Sequence[str | Path],
    benchmark: str,
    metric: str,
    out_path: str | Path | None,
    *,
    model_id: str,
    iteration: int | None,
    best_id: str,
    best_iteration: int | None = None,
    tasks: Sequence[str] | None = None,
    results_root: str | Path = RESULTS_ROOT,
    aggregate: str = "auto",
    correct_threshold: float = DEFAULT_CORRECT_THRESHOLD,
    n_docs: int = 60,
    bucket_targets: Mapping[str, int] | None = None,
    prompt_chars: int = PROMPT_CHARS,
    response_chars: int = RESPONSE_CHARS,
    current_score: float | None = None,
    best_score: float | None = None,
    filter_name: str | None = None,
) -> dict[str, Any]:
    """Join two runs on ``doc_id`` and write the dashboard's paired trace file for one benchmark.

    Documents present in only one of the two runs are dropped and counted in ``n_dropped``; the two
    runs are never aligned by position. The surviving pairs are split into four buckets and sampled
    with a seed derived from the benchmark and metric, so a rebuild selects the same documents.

    Args:
        current_run_dirs: Run dirs (names, paths or globs) of the checkpoint being inspected.
        best_run_dirs: Run dirs of the model it is compared against.
        benchmark: Benchmark key from ``runs.yaml``; also the task name unless ``tasks`` is given.
        metric: Exact per-document metric key. Never a prefix.
        out_path: Where to write the JSON, or ``None`` to build the payload without writing.
        model_id: Stable ``family/run`` id of the current model.
        iteration: Checkpoint iteration of the current model.
        best_id: Stable ``family/run`` id of the comparison model.
        best_iteration: Checkpoint iteration of the comparison model, ``None`` for a reference.
        tasks: lmms-eval task names making up this benchmark. Defaults to ``[benchmark]``.
        results_root: Root that relative run dirs resolve against.
        aggregate: Aggregation mode used within each task; see :func:`aggregate_score`. Across
            tasks the scores are averaged unweighted, as :func:`aggregate_tasks` explains.
        correct_threshold: Per-document score at or above which a document counts as right.
        n_docs: Total number of documents to keep.
        bucket_targets: Preferred per-bucket counts; defaults to :data:`DEFAULT_BUCKET_TARGETS`.
        prompt_chars: Prompt truncation limit.
        response_chars: Response (and gold) truncation limit.
        current_score: Override for the current model's aggregate score, in percent.
        best_score: Override for the comparison model's aggregate score, in percent.
        filter_name: lm-eval filter whose rows are scored, for tasks that store more than one.

    Returns:
        The payload that was written, as a dict.

    Raises:
        TraceError: If a run dir or sample file is missing, the metric key is absent, or the two
            runs share no ``doc_id`` at all.
    """
    task_names = list(tasks) if tasks else [benchmark]
    targets = dict(bucket_targets or DEFAULT_BUCKET_TARGETS)

    current_by_task: dict[str, dict[int, dict[str, Any]]] = {}
    best_by_task: dict[str, dict[int, dict[str, Any]]] = {}
    for task in task_names:
        current_by_task[task] = load_task_records(
            current_run_dirs, task, results_root=results_root, filter_name=filter_name
        )
        best_by_task[task] = load_task_records(best_run_dirs, task, results_root=results_root, filter_name=filter_name)
    current_records = {(task, doc_id): rec for task, rows in current_by_task.items() for doc_id, rec in rows.items()}
    best_records = {(task, doc_id): rec for task, rows in best_by_task.items() for doc_id, rec in rows.items()}

    shared = sorted(set(current_records) & set(best_records))
    if not shared:
        raise TraceError(f"{benchmark}: the two runs share no doc_id ({len(current_records)} vs {len(best_records)})")
    n_dropped = len(set(current_records) ^ set(best_records))
    if n_dropped:
        logger.warning(
            "%s: %d doc(s) dropped (current %d, best %d, paired %d)",
            benchmark,
            n_dropped,
            len(current_records),
            len(best_records),
            len(shared),
        )

    if current_score is None:
        current_score = aggregate_tasks(current_by_task, metric, aggregate)
    if best_score is None:
        best_score = aggregate_tasks(best_by_task, metric, aggregate)

    buckets: dict[str, list[tuple[str, int]]] = {name: [] for name in targets}
    scores: dict[tuple[str, int], tuple[float, float]] = {}
    for key in shared:
        current = resolve_doc_score(current_records[key], metric)
        best = resolve_doc_score(best_records[key], metric)
        scores[key] = (current, best)
        buckets[_bucket_of(current >= correct_threshold, best >= correct_threshold)].append(key)

    take = _allocate({name: len(keys) for name, keys in buckets.items()}, targets, n_docs)
    rng = _seeded_rng(benchmark, metric)
    selected: list[tuple[str, int, str]] = []
    for name in targets:
        keys = buckets[name]
        chosen = sorted(rng.sample(keys, take[name])) if take[name] < len(keys) else sorted(keys)
        selected.extend((task, doc_id, name) for task, doc_id in chosen)
    selected.sort(key=lambda item: (item[0], item[1]))

    bench_dir = sanitize(benchmark)
    docs: list[dict[str, Any]] = []
    for task, doc_id, bucket in selected:
        key = (task, doc_id)
        current_record, best_record = current_records[key], best_records[key]
        prompt, prompt_len = _truncate(_prompt_text(current_record), prompt_chars)
        gold, gold_len = _truncate(_gold_display(current_record), response_chars)
        current_resp, current_len = _truncate(_response_text(current_record), response_chars)
        best_resp, best_len = _truncate(_response_text(best_record), response_chars)
        docs.append(
            {
                "doc_id": doc_id,
                "task": task,
                "bucket": bucket,
                "prompt": prompt,
                "prompt_len": prompt_len,
                "gold": gold,
                "gold_len": gold_len,
                "current": {
                    "resp": current_resp,
                    "resp_len": current_len,
                    "score": scores[key][0],
                    **_reasoning_fields(current_record, response_chars),
                },
                "best": {
                    "resp": best_resp,
                    "resp_len": best_len,
                    "score": scores[key][1],
                    **_reasoning_fields(best_record, response_chars),
                },
                "thumb": f"thumbs/{bench_dir}/{doc_id}.webp",
            }
        )

    payload: dict[str, Any] = {
        "model": model_id,
        "iteration": iteration,
        "benchmark": benchmark,
        "metric": metric,
        "filter": filter_name,
        "tasks": task_names,
        "best": {"id": best_id, "iteration": best_iteration, "score": best_score},
        "current_score": current_score,
        "n_paired": len(shared),
        "n_dropped": n_dropped,
        "bucket_counts": {name: len(keys) for name, keys in buckets.items()},
        "bucket_sampled": {name: take[name] for name in targets},
        "docs": docs,
    }

    if out_path is not None:
        destination = Path(out_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        logger.info("%s: wrote %d docs to %s", benchmark, len(docs), destination)
    return payload


# --------------------------------------------------------------------------------------------------
# whole-index orchestration
# --------------------------------------------------------------------------------------------------


#: ``runs.yaml`` is re-read here because ``index.json`` carries a benchmark's label and category but
#: not its metric key, and guessing the metric is exactly what the manifest exists to prevent.
DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "site" / "runs.yaml"

#: How many distinct *models* must have scored a benchmark before a comparison on it means anything.
#: Two checkpoints of one model beating each other is not a comparison -- see the module docstring of
#: ``build_site_data`` and ``evals/site/NOTES.md``.
MIN_DISTINCT_MODELS = 2


def _load_manifest(path: str | Path | None) -> dict[str, Any]:
    """Parse ``runs.yaml`` for the per-benchmark metric keys and aggregate member lists.

    Args:
        path: Manifest path, or ``None`` for :data:`DEFAULT_MANIFEST`.

    Returns:
        The parsed manifest.
    """
    return yaml.safe_load(Path(path or DEFAULT_MANIFEST).read_text(encoding="utf-8"))


def _checkpoint_score(checkpoint: Mapping[str, Any], benchmark: str) -> float | None:
    """Return one checkpoint's score for one benchmark, or ``None`` when it was not run.

    Mirrors the dashboard's own rule: a benchmark listed in ``missing``, or absent from ``scores``,
    or stored as anything but a finite number, counts as not run rather than as zero.

    Args:
        checkpoint: One ``index.json`` checkpoint entry.
        benchmark: Benchmark key from the manifest.

    Returns:
        The score in percent, or ``None``.
    """
    if benchmark in (checkpoint.get("missing") or []):
        return None
    value = (checkpoint.get("scores") or {}).get(benchmark)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _iteration_key(iteration: int | None) -> tuple[int, int]:
    """Sort iterations ascending with ``None`` (a reference with no iteration) last.

    Args:
        iteration: Checkpoint iteration or ``None``.

    Returns:
        A tuple usable as a sort key.
    """
    return (1, 0) if iteration is None else (0, iteration)


def benchmark_entries(index: Mapping[str, Any], benchmark: str) -> list[tuple[float, str, int | None]]:
    """List every scored ``(score, model id, iteration)`` for one benchmark, highest score first.

    Args:
        index: The dashboard index.
        benchmark: Benchmark key from the manifest.

    Returns:
        Entries sorted by descending score, then by model id and iteration so ties are stable.
    """
    entries: list[tuple[float, str, int | None]] = []
    for model in index.get("models") or []:
        for checkpoint in model.get("checkpoints") or []:
            score = _checkpoint_score(checkpoint, benchmark)
            if score is not None:
                entries.append((score, model["id"], checkpoint.get("iteration")))
    entries.sort(key=lambda entry: (-entry[0], entry[1], _iteration_key(entry[2])))
    return entries


def select_comparison(
    entries: Sequence[tuple[float, str, int | None]],
    model_id: str,
    iteration: int | None,
    *,
    preferred: str | None = None,
) -> tuple[tuple[float, str, int | None] | None, str | None]:
    """Choose the entry one checkpoint is compared against, or say why no comparison is possible.

    When ``preferred`` (the VL reference, Qwen3-VL-2B) scored the benchmark, every other model is
    compared against it, so every trace answers the same question: what does the reference say on
    this document? "Best" is only the fallback, for the reference's own traces and for a benchmark
    the reference never ran.

    "Best" is the highest-scoring entry over every model and checkpoint in the index. Two rules keep
    the result meaningful:

    * A benchmark scored by fewer than :data:`MIN_DISTINCT_MODELS` distinct models yields no
      comparison at all. ``embspatial`` is the live example: only EuroVL checkpoints have ever been
      run on it, so the "winner" would be an older copy of the model being inspected.
    * When the checkpoint being inspected *is* the best entry, it is compared against the runner-up,
      meaning the highest entry belonging to a different model -- never against itself.

    Args:
        entries: Output of :func:`benchmark_entries` for this benchmark.
        model_id: Stable ``family/run`` id of the checkpoint being inspected.
        iteration: Iteration of the checkpoint being inspected.
        preferred: Model id to compare against whenever it scored the benchmark; ``None`` keeps "best".

    Returns:
        ``(entry, None)`` with the entry to compare against, or ``(None, reason)``.
    """
    if preferred is not None and model_id != preferred:
        pinned = next((entry for entry in entries if entry[1] == preferred), None)
        if pinned is not None:
            return pinned, None

    distinct = {entry[1] for entry in entries}
    if len(distinct) < MIN_DISTINCT_MODELS:
        named = ", ".join(sorted(distinct)) or "no model"
        return None, (
            f"only {named} scored it; a comparison needs {MIN_DISTINCT_MODELS} distinct models, "
            f"not {MIN_DISTINCT_MODELS} checkpoints of one"
        )

    top = entries[0]
    if top[1] == model_id and top[2] == iteration:
        runner_up = next((entry for entry in entries if entry[1] != model_id), None)
        if runner_up is None:
            return None, f"{model_id} is the best entry and no other model scored it"
        return runner_up, None
    return top, None


def task_sources(run_dirs: Sequence[str | Path]) -> dict[str, Path]:
    """Map each lmms-eval leaf task to the newest run directory holding its sample file.

    One checkpoint is assembled from several result directories and a task may appear in more than
    one of them -- the reference model has ``vimulmcq_*`` in both an uncapped run and the
    ``max_frame_num=16`` matched control. ``resolved`` lists the directories oldest first and the
    index scores the newest, so the newest wins here too and the trace matches the plotted number.

    Args:
        run_dirs: One checkpoint's result directories, oldest first, as ``resolved`` orders them.

    Returns:
        Mapping of leaf task name to the directory its records should be read from.
    """
    sources: dict[str, Path] = {}
    for entry in run_dirs:
        directory = Path(entry)
        for path in directory.glob(ANY_SAMPLE_GLOB):
            task = sample_task_name(path)
            if task is not None:
                sources[task] = directory
    return sources


def leaf_tasks(benchmark: str, spec: Mapping[str, Any], available: set[str]) -> list[str]:
    """Expand a manifest benchmark key into the leaf tasks whose sample files carry its documents.

    Three manifest keys are lmms-eval *groups*, not leaf tasks, and each leaf restarts ``doc_id`` at
    0, so a group-level id is ambiguous and everything that joins on ``doc_id`` must work per leaf.
    ``ALM-Bench EU-24`` and ``ViMUL EU-5`` declare their members in the manifest; ``blink`` does not,
    and is expanded by the ``<group>_`` prefix its subtasks share.

    Args:
        benchmark: Benchmark key from the manifest.
        spec: The manifest entry for that benchmark.
        available: Leaf task names present in both runs being compared.

    Returns:
        The leaf tasks making up this benchmark, possibly empty.
    """
    pattern = spec.get("leaf_pattern")
    if pattern:
        regex = re.compile(pattern)
        return sorted(task for task in available if regex.search(task))
    aggregate = spec.get("aggregate") or {}
    if "members" in aggregate:
        return [task for task in aggregate["members"] if task in available]
    if "prefix" in aggregate:
        return sorted(task for task in available if task.startswith(aggregate["prefix"]))
    if benchmark in available:
        return [benchmark]
    return sorted(task for task in available if task.startswith(f"{benchmark}_"))


def index_trace_filename(model_id: str, iteration: int | None, benchmark: str) -> str:
    """Return the trace file name the dashboard actually fetches.

    The page spells a model id with ``/`` replaced by ``__`` *before* sanitizing it, so the separator
    survives as a double underscore. Feeding the already-substituted id to :func:`trace_filename`
    keeps both sides byte-identical without either having to know about the other's rule.

    Args:
        model_id: Stable ``family/run`` id from ``runs.yaml``.
        iteration: Checkpoint iteration, or ``None`` for a reference model.
        benchmark: Benchmark key from ``runs.yaml``.

    Returns:
        The file name, relative to ``data/traces/``.
    """
    return trace_filename(model_id.replace("/", "__"), iteration, benchmark)


def _ordered_dirs(tasks: Sequence[str], sources: Mapping[str, Path], benchmark: str) -> list[Path]:
    """Collect the directories a benchmark's leaf tasks are read from, de-duplicated, order kept.

    Args:
        tasks: Leaf task names.
        sources: Output of :func:`task_sources` for one checkpoint.
        benchmark: Benchmark key, used only in the warning below.

    Returns:
        The distinct source directories.
    """
    directories = list(dict.fromkeys(sources[task] for task in tasks))
    for task in tasks:
        holders = [d for d in directories if sample_files(d, task)]
        if len(holders) > 1:
            logger.warning(
                "%s: task %s appears in %d of the selected dirs (%s); the newest should have won",
                benchmark,
                task,
                len(holders),
                ", ".join(d.name for d in holders),
            )
    return directories


def build_all_traces(
    *,
    index: Mapping[str, Any],
    out_dir: str | Path,
    results_root: str | Path,
    resolved: Mapping[str, Sequence[str]],
    manifest: str | Path | None = None,
    models: Sequence[str] | None = None,
    n_docs: int = 60,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Write one paired trace file per (model, checkpoint, benchmark) under ``out_dir/traces``.

    This is the whole-index entry point ``build_site_data`` looks for after it writes ``index.json``.
    Every model in the index is walked, so a model added to ``runs.yaml`` later -- a third external
    baseline, say -- is picked up with no edit here.

    Every ``thumb`` is written as ``None``. Nothing has been rendered at this point, and a path that
    is certain to 404 is worse than an honest null: the page takes a null at its word and shows "no
    thumbnail exported" instead of firing a request. ``site_thumbs.build_all_thumbs`` runs next and
    fills in the paths it really produced.

    Args:
        index: The dashboard index that was just written.
        out_dir: ``evals/site/data``; traces go in the ``traces`` subdirectory.
        results_root: Directory holding one subdirectory per evaluation run.
        resolved: Maps ``"<family>/<run>@<iteration>"`` to that checkpoint's result directories,
            oldest first.
        manifest: ``runs.yaml`` path, or ``None`` for the repo's own.
        models: Restrict the build to these model ids; ``None`` builds every model in the index.
        n_docs: Documents kept per trace file.
        use_cache: Reuse a trace (or a failure) from ``out_dir/.cache/traces/`` when every input it
            was built from is unchanged: both sides' sample-file fingerprints, the comparison model,
            the scores, the metric and this module's source. ``False`` rebuilds every trace.

    Returns:
        ``{"written": [...], "skipped": [...], "failed": [...]}``, also written to
        ``traces/_build_report.json``.
    """
    specs: dict[str, Any] = _load_manifest(manifest)["benchmarks"]
    traces_dir = Path(out_dir) / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(out_dir) / CACHE_DIRNAME / "traces"
    cache_dir.mkdir(parents=True, exist_ok=True)
    hits = 0
    report: dict[str, Any] = {"written": [], "skipped": [], "failed": []}

    for model in index.get("models") or []:
        model_id = model["id"]
        if models is not None and model_id not in models:
            continue
        for checkpoint in model.get("checkpoints") or []:
            iteration = checkpoint.get("iteration")
            current_dirs = resolved.get(f"{model_id}@{iteration}") or []
            current_sources = task_sources(current_dirs)

            for benchmark, spec in specs.items():
                label = f"{model_id}@{iteration} {benchmark}"
                current_score = _checkpoint_score(checkpoint, benchmark)
                if current_score is None:
                    report["skipped"].append({"trace": label, "reason": "not scored for this checkpoint"})
                    continue

                best, reason = select_comparison(
                    benchmark_entries(index, benchmark),
                    model_id,
                    iteration,
                    preferred=(index.get("reference") or {}).get("id"),
                )
                if best is None:
                    logger.info("%s: no trace -- %s", label, reason)
                    report["skipped"].append({"trace": label, "reason": reason})
                    continue

                best_score, best_id, best_iteration = best
                best_sources = task_sources(resolved.get(f"{best_id}@{best_iteration}") or [])
                tasks = leaf_tasks(benchmark, spec, set(current_sources) & set(best_sources))
                if not tasks:
                    reason = f"no leaf task present in both {model_id} and {best_id}"
                    logger.warning("%s: no trace -- %s", label, reason)
                    report["skipped"].append({"trace": label, "reason": reason})
                    continue

                expect = (spec.get("aggregate") or {}).get("expect")
                if expect is not None and len(tasks) != int(expect):
                    logger.warning("%s: %d/%s leaf tasks shared by both runs", label, len(tasks), expect)

                # "exact_match,flexible-extract" pins the lm-eval filter; per-document rows carry the
                # bare metric name and a `filter` field, so the key is split here.
                metric, _, filter_name = str(spec["metric"]).partition(",")
                current_dirs_used = _ordered_dirs(tasks, current_sources, benchmark)
                best_dirs_used = _ordered_dirs(tasks, best_sources, benchmark)
                modality = ((index.get("benchmarks") or {}).get(benchmark) or {}).get("modality")
                filename = index_trace_filename(model_id, iteration, benchmark)
                key = key_of(
                    "trace",
                    _SOURCE_DIGEST,
                    benchmark,
                    spec["metric"],
                    model_id,
                    iteration,
                    best_id,
                    best_iteration,
                    tasks,
                    current_score,
                    best_score,
                    n_docs,
                    modality,
                    fingerprint(_task_files(current_dirs_used, tasks)),
                    fingerprint(_task_files(best_dirs_used, tasks)),
                )
                cached = _read_cached_trace(cache_dir / filename, key) if use_cache else None
                if cached is not None and "error" in cached:
                    hits += 1
                    logger.warning("%s: trace failed -- %s (cached)", label, cached["error"])
                    report["failed"].append({"trace": label, "error": cached["error"]})
                    continue
                if cached is not None:
                    hits += 1
                    payload = cached["payload"]
                else:
                    payload = None
                try:
                    payload = payload or build_traces(
                        current_dirs_used,
                        best_dirs_used,
                        benchmark,
                        metric,
                        None,
                        model_id=model_id,
                        iteration=iteration,
                        best_id=best_id,
                        best_iteration=best_iteration,
                        tasks=tasks,
                        results_root=results_root,
                        n_docs=n_docs,
                        current_score=current_score,
                        best_score=best_score,
                        filter_name=filter_name or None,
                    )
                except (TraceError, OSError, ValueError) as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    logger.warning("%s: trace failed -- %s", label, exc)
                    report["failed"].append({"trace": label, "error": error})
                    if use_cache and not isinstance(exc, OSError):  # an I/O error may be transient
                        _write_cached_trace(cache_dir / filename, {"key": key, "error": error})
                    continue

                if cached is None:
                    # The page hides the image column for text benchmarks on this field alone.
                    payload["modality"] = modality
                    for doc in payload["docs"]:
                        doc["thumb"] = None
                    if use_cache:
                        _write_cached_trace(cache_dir / filename, {"key": key, "payload": payload})

                destination = traces_dir / filename
                destination.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
                report["written"].append(
                    {
                        "trace": label,
                        "file": destination.name,
                        "best": f"{best_id}@{best_iteration}",
                        "best_score": best_score,
                        "current_score": current_score,
                        "tasks": tasks,
                        "docs": len(payload["docs"]),
                    }
                )
                logger.info(
                    "%s: %d docs vs %s (%.2f vs %.2f) -> %s",
                    label,
                    len(payload["docs"]),
                    best_id,
                    current_score,
                    best_score,
                    destination.name,
                )

    (traces_dir / "_build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    logger.info(
        "traces: %d written, %d skipped, %d failed (%d from cache) -> %s",
        len(report["written"]),
        len(report["skipped"]),
        len(report["failed"]),
        hits,
        traces_dir,
    )
    return report


def _read_cached_trace(path: Path, key: str) -> dict[str, Any] | None:
    """Return a cached trace entry (``{"key", "payload"}`` or ``{"key", "error"}``) if its key matches."""
    try:
        entry = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return entry if isinstance(entry, dict) and entry.get("key") == key else None


def _write_cached_trace(path: Path, entry: dict[str, Any]) -> None:
    """Store one trace cache entry, atomically (a killed build must not leave a half-written entry)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(entry, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def _reasoning_stats(
    label: str,
    tasks: Sequence[str],
    dirs: Mapping[str, Sequence[Path]],
    metric_spec: str,
    results_root: str | Path,
) -> dict[str, Any]:
    """Reasoning stats of one (checkpoint, benchmark) over every response of its leaf ``tasks``.

    Returns:
        ``{"styles": {prompt style: n}, "loglikelihood": bool, "row": stats or None, "cacheable": bool}``.
        ``row`` holds the ``reasoning.json`` row fields after model/iteration/benchmark, and is
        ``None`` when nothing was generated. ``cacheable`` is ``False`` when a task's records could
        not be read, so a transient failure is retried by the next build rather than remembered.
    """
    metric, _, filter_name = metric_spec.partition(",")
    words: list[int] = []
    lengths: list[int] = []
    scored: dict[bool, list[float]] = {True: [], False: []}
    styles: dict[str, int] = {}
    loglikelihood = False
    cacheable = True
    for task in tasks:
        try:
            records = load_task_records(dirs[task], task, results_root=results_root, filter_name=filter_name or None)
        except (TraceError, OSError, ValueError) as exc:
            logger.warning("%s/%s: reasoning stats skipped -- %s", label, task, exc)
            cacheable = False
            continue
        for record in records.values():
            raw = _raw_response_text(record)
            if raw is None:
                loglikelihood = True
                continue
            style = prompt_style(record)
            styles[style] = styles.get(style, 0) + 1
            count = rationale_words(raw, _as_text(record.get("filtered_resps")))
            words.append(count)
            lengths.append(len(_WORD_RE.findall(raw)))
            try:
                scored[count >= REASONING_MIN_WORDS].append(resolve_doc_score(record, metric))
            except TraceError:
                pass
    result: dict[str, Any] = {"styles": styles, "loglikelihood": loglikelihood, "row": None, "cacheable": cacheable}
    if not words:
        return result
    every = scored[True] + scored[False]
    scale = 100.0 if every and max(every) <= 1.0 else 1.0

    def _mean(values: list[float]) -> float | None:
        return round(scale * sum(values) / len(values), 2) if values else None

    ordered = sorted(lengths)
    # The all-response median is a bare letter whenever fewer than half reason, which
    # reads as a contradiction next to a non-zero "% reasons"; report both.
    reasoning_lengths = sorted(n for n, w in zip(lengths, words) if w >= REASONING_MIN_WORDS)
    result["row"] = {
        "n": len(words),
        "pct_reasoning": round(100.0 * sum(w >= REASONING_MIN_WORDS for w in words) / len(words), 1),
        "median_words": ordered[len(ordered) // 2],
        "median_words_reasoning": reasoning_lengths[len(reasoning_lengths) // 2] if reasoning_lengths else None,
        "score_reasoning": _mean(scored[True]),
        "n_reasoning": len(scored[True]),
        "score_direct": _mean(scored[False]),
        "n_direct": len(scored[False]),
    }
    return result


def build_reasoning_stats(
    *,
    index: Mapping[str, Any],
    out_dir: str | Path,
    results_root: str | Path,
    resolved: Mapping[str, Sequence[str]],
    manifest: str | Path | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Write ``reasoning.json``: per (model, checkpoint, benchmark), how often the model reasons first.

    Every generated response is counted (not just the traced sample): the share whose rationale --
    the response minus its final answer, see :func:`rationale_words` -- reaches
    :data:`REASONING_MIN_WORDS`, the median response length, and the mean score of the reasoning
    and answer-only responses separately. Loglikelihood benchmarks generate nothing and are listed
    with ``scoring: "loglikelihood"`` and no rows.

    Args:
        index: The dashboard index that was just written.
        out_dir: ``evals/site/data``.
        results_root: Directory holding one subdirectory per evaluation run.
        resolved: Maps ``"<family>/<run>@<iteration>"`` to that checkpoint's result directories.
        manifest: ``runs.yaml`` path, or ``None`` for the repo's own.
        use_cache: Reuse a (checkpoint, benchmark)'s stats from ``out_dir/.cache/reasoning.json``
            when its sample files, metric and this module's source are unchanged.

    Returns:
        The payload written to ``out_dir/reasoning.json``.
    """
    specs: dict[str, Any] = _load_manifest(manifest)["benchmarks"]
    benchmarks: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    cache = JsonCache(Path(out_dir) / CACHE_DIRNAME / "reasoning.json", enabled=use_cache)

    for model in index.get("models") or []:
        model_id = model["id"]
        for checkpoint in model.get("checkpoints") or []:
            iteration = checkpoint.get("iteration")
            sources = task_sources(resolved.get(f"{model_id}@{iteration}") or [])
            for benchmark, spec in specs.items():
                if _checkpoint_score(checkpoint, benchmark) is None:
                    continue
                if spec.get("free_form"):
                    benchmarks.setdefault(benchmark, {"scoring": "free_form", "prompt_style": {}})
                    continue
                tasks = leaf_tasks(benchmark, spec, set(sources))
                if not tasks:
                    continue
                label = f"{model_id}@{iteration} {benchmark}"
                dirs = {task: _ordered_dirs([task], sources, benchmark) for task in tasks}
                key = key_of(
                    "reasoning",
                    _SOURCE_DIGEST,
                    benchmark,
                    spec["metric"],
                    {task: fingerprint(_task_files(dirs[task], [task])) for task in tasks},
                )
                stats = cache.get(key)
                if stats is None:
                    stats = _reasoning_stats(label, tasks, dirs, str(spec["metric"]), results_root)
                    if stats.pop("cacheable"):
                        cache.put(key, stats)
                entry = benchmarks.setdefault(benchmark, {"scoring": "generate", "prompt_style": {}})
                if stats["loglikelihood"] and stats["row"] is None:
                    entry["scoring"] = "loglikelihood"
                    continue
                if stats["row"] is None:
                    continue
                for style, n in stats["styles"].items():
                    entry["prompt_style"][style] = entry["prompt_style"].get(style, 0) + n
                rows.append({"model": model_id, "iteration": iteration, "benchmark": benchmark, **stats["row"]})
    cache.save()

    # A benchmark's prompt style is its majority label over every response read.
    for entry in benchmarks.values():
        counts = entry.pop("prompt_style")
        entry["prompt_style"] = max(counts, key=counts.get) if counts else None

    payload = {
        "definition": {
            "min_words": REASONING_MIN_WORDS,
            "rule": "rationale = the response minus its final answer (the extracted answer if a filter "
            "found one in the response, else the last line, else the last sentence); a response "
            f"counts as reasoning when its rationale has at least {REASONING_MIN_WORDS} words",
        },
        "benchmarks": benchmarks,
        "rows": rows,
    }
    destination = Path(out_dir) / "reasoning.json"
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    logger.info("reasoning: %d rows over %d benchmarks -> %s", len(rows), len(benchmarks), destination)
    return payload


def main() -> None:
    """Build one trace file from the command line, for standalone testing of this module."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", required=True, help="benchmark key from runs.yaml")
    parser.add_argument("--metric", required=True, help="exact per-document metric key")
    parser.add_argument("--current", required=True, nargs="+", help="current run dirs or globs")
    parser.add_argument("--best", required=True, nargs="+", help="comparison run dirs or globs")
    parser.add_argument("--model-id", required=True, help="family/run id of the current model")
    parser.add_argument("--iteration", type=int, default=None, help="checkpoint iteration")
    parser.add_argument("--best-id", required=True, help="family/run id of the comparison model")
    parser.add_argument("--best-iteration", type=int, default=None, help="comparison checkpoint iteration")
    parser.add_argument("--tasks", nargs="*", default=None, help="task names if the benchmark aggregates several")
    parser.add_argument("--results-root", default=RESULTS_ROOT, help="root holding the result dirs")
    parser.add_argument("--aggregate", default="auto", choices=("auto", "mean", "group_mean"))
    parser.add_argument("--n-docs", type=int, default=60, help="total documents to keep")
    parser.add_argument("--out", default=None, help="output path; omit to only print the summary")
    parser.add_argument("--examples", type=int, default=0, help="print this many example docs per bucket")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    payload = build_traces(
        args.current,
        args.best,
        args.benchmark,
        args.metric,
        args.out,
        model_id=args.model_id,
        iteration=args.iteration,
        best_id=args.best_id,
        best_iteration=args.best_iteration,
        tasks=args.tasks,
        results_root=args.results_root,
        aggregate=args.aggregate,
        n_docs=args.n_docs,
    )
    logger.info(
        "%s: current %.2f vs best %.2f | paired %d, dropped %d | counts %s | sampled %s",
        payload["benchmark"],
        payload["current_score"],
        payload["best"]["score"],
        payload["n_paired"],
        payload["n_dropped"],
        payload["bucket_counts"],
        payload["bucket_sampled"],
    )
    for bucket in DEFAULT_BUCKET_TARGETS:
        shown = [doc for doc in payload["docs"] if doc["bucket"] == bucket][: args.examples]
        for doc in shown:
            logger.info(
                "[%s] doc %d\n  prompt: %s\n  gold:   %s\n  cur(%.2f): %s\n  best(%.2f): %s",
                bucket,
                doc["doc_id"],
                doc["prompt"],
                doc["gold"],
                doc["current"]["score"],
                doc["current"]["resp"],
                doc["best"]["score"],
                doc["best"]["resp"],
            )


if __name__ == "__main__":
    main()
