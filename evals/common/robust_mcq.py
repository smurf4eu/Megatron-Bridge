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

"""Per-document re-scoring of stored lmms-eval samples, used by the dashboard exporter (``rescore:`` in runs.yaml).

Two re-scores, both rule-based and identical for every model:

* ``robust_mcq`` -- one final-answer extractor for multiple-choice replies. The stock lmms-eval scorers reproduce
  their stored per-document results exactly, but several cannot read a final answer that follows reasoning
  (``"... Final Answer: **J**"`` scored 0 on MMMU-Pro; a bare final ``B`` after reasoning scored 0 on BLINK), and the
  MMMU / VisualPuzzles parsers fall back to ``random.choice`` when nothing parses, which credits truncated loops.
  Rules, in order: strip ``<think>``; a reply that is only an option -> that letter; else the LAST explicit
  final-answer marker (``\\boxed{X}``, ``answer/final answer/correct option ... X``, ``Answer: X``, ``-> (X)``,
  Chinese answer markers); else the last line if it is a bare option; else an exact option-text match; else a short
  reply (<= 6 words) that starts with a standalone letter; else unparsed (wrong). Non-multiple-choice items (MMMU's
  open questions) keep their stored score.
* ``task_mean`` -- VLMs Are Blind as the mean over its tasks (the paper's metric). The item mean is dominated by
  Line Plot Intersections (3,600 of 8,016 items).

Ported from the round-3 harness-parity audit (gap_analysis/round3/revision2/harness_parity/rescore.py, aggcheck.py),
which checked that the stock scorers reproduce every stored per-document score on these tasks.
"""

from __future__ import annotations

import ast
import json
import re
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any


OPT_LINE = re.compile(r"^\s*\(?([A-J])[\.\):]\s+(.+?)\s*$")

MARKERS = [
    r"\\boxed\{\s*\\?(?:text\{)?\s*\(?([A-J])\)?",
    r"(?:final answer|correct answer|the answer|answer|correct option|best option|correct choice|best answer|my answer)"
    r"\s*(?:is|would be|should be|:|：)?\s*[:\-–]?\s*(?:\*\*)?\s*(?:option\s*)?\(?\s*([A-J])\s*\)?(?![A-Za-z0-9])",
    r"(?:→|=>)\s*(?:option\s*)?\(?([A-J])\)?(?![A-Za-z])",
    r"\boption\s*\(?([A-J])\)?\s*(?:is (?:the )?correct|is right)",
    r"(?:答案|正确答案|正确选项|故选|应选|选)\s*(?:是|为|：|:)?\s*\**\s*\(?([A-J])\)?",
    r"^\s*\**\s*\(?([A-J])\)?\s*\**\s*[\.\)]?\s*$",
]

TEN_LETTER_TASKS = {"mmmu_pro_standard_local", "mmmu_pro_vision_local"}


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _words(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def _norm(text: Any) -> str:
    out = re.sub(r"[\*\$`_]", "", str(text)).strip().lower()
    return re.sub(r"\s+", " ", out).strip(" .,:;!?\"'()[]")


def _first(value: Any) -> str:
    while isinstance(value, list):
        value = value[0] if value else ""
    return "" if value is None else str(value)


def reply_text(record: dict[str, Any]) -> str:
    """Return the longer of the raw generation (``resps``) and the filtered one: the full reply, reasoning included."""
    filtered = _first(record.get("filtered_resps"))
    raw = _first(record.get("resps")) if record.get("resps") is not None else filtered
    return raw if _words(raw) >= _words(filtered) else filtered


def parse_options(prompt: str) -> dict[str, str]:
    """Read ``{letter: option text}`` from a stored prompt (``Options: A: x, B: y`` or one ``A. x`` per line)."""
    options: dict[str, str] = {}
    if not prompt:
        return options
    inline = re.search(r"Options:\s*(A:.*?)(?:\nAnswer with|\Z)", prompt, flags=re.S)
    if inline:
        for match in re.finditer(r"(?:^|,\s)([A-J]):\s*(.*?)(?=,\s[A-J]:\s|\Z)", inline.group(1), flags=re.S):
            options[match.group(1)] = match.group(2).strip().rstrip(",")
        if options:
            return options
    for line in prompt.split("\n"):
        match = OPT_LINE.match(line)
        if match:
            options[match.group(1)] = match.group(2)
    return options


def extract_letter(text: str, letters: set[str], options: dict[str, str]) -> str | None:
    """Return the option letter a reply commits to, or ``None`` when no rule applies (scored wrong)."""
    reply = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    if not reply:
        return None
    bare = reply.strip().strip("*` ").strip()
    match = re.fullmatch(r"\(?([A-J])\)?[\.\):]?", bare)
    if match and match.group(1) in letters:
        return match.group(1)
    match = re.match(r"^\(?([A-J])[\.\):]\s+(.+)$", bare, flags=re.S)
    if match and match.group(1) in letters and _words(bare) <= 40 and "\n" not in bare.strip():
        return match.group(1)
    best: tuple[str, int] | None = None
    for pattern in MARKERS:
        for found in re.finditer(pattern, reply, flags=re.I | re.M):
            letter = found.group(1)
            if letter not in letters:
                continue
            if best is None or found.start(1) > best[1]:
                best = (letter, found.start(1))
    if best:
        return best[0]
    lines = [line for line in reply.split("\n") if line.strip()]
    last = lines[-1] if lines else ""
    match = re.fullmatch(r"\s*\**\(?([A-J])\)?\**[\.\)]?\s*(.*)", last)
    if match and match.group(1) in letters and (not match.group(2) or _words(match.group(2)) <= 12):
        return match.group(1)
    if options:
        for candidate in (reply, last):
            target = _norm(candidate)
            hits = [letter for letter, option in options.items() if _norm(option) and _norm(option) == target]
            if len(hits) == 1:
                return hits[0]
    match = re.match(r"^\(?([A-J])\b", bare)
    if match and match.group(1) in letters and _words(bare) <= 6:
        return match.group(1)
    return None


def _letter_of(value: Any) -> str | None:
    match = re.search(r"\(?([A-J])\)?", str(value))
    return match.group(1) if match else None


def _mmmu_gold(record: dict[str, Any]) -> str | None:
    entry = _as_dict(record["mmmu_acc"])
    return entry.get("answer") if entry.get("question_type", "multiple-choice") == "multiple-choice" else None


def _mmmu_stored(record: dict[str, Any]) -> float:
    """Stored MMMU correctness exactly as upstream's ``evaluate_mmmu`` judges it (normalising ``eval_open`` for open
    questions, ``eval_multi_choice`` per parsed prediction)."""
    from lmms_eval.tasks.mmmu.utils import eval_multi_choice, eval_open

    entry = _as_dict(record["mmmu_acc"])
    gold, preds = entry.get("answer"), entry.get("parsed_pred")
    preds = preds if isinstance(preds, list) else [preds]
    judge = eval_multi_choice if entry.get("question_type", "multiple-choice") == "multiple-choice" else eval_open
    return float(any(judge(gold, pred) for pred in preds if pred is not None))


def _blink_gold(record: dict[str, Any]) -> str:
    return _as_dict(record["blink_acc"])["gt_content"]


def _blink_stored(record: dict[str, Any]) -> float:
    return float(bool(_as_dict(record["blink_acc"])["is_correct"]))


# task -> (gold letter or None for a non-MCQ item, stored per-document score)
ADAPTERS: dict[str, tuple[Callable[[dict], str | None], Callable[[dict], float]]] = {
    "ai2d": (lambda r: r["target"].strip(), lambda r: float(r["exact_match"])),
    "mmstar": (lambda r: r["target"].strip(), lambda r: float(_as_dict(r["average"])["score"])),
    "mmmu_val_local": (_mmmu_gold, _mmmu_stored),
    "mmmu_pro_standard_local": (_mmmu_gold, _mmmu_stored),
    "mmmu_pro_vision_local": (_mmmu_gold, _mmmu_stored),
    "visualpuzzles_direct_local": (lambda r: _letter_of(r["target"]), lambda r: float(r["exact_match"])),
    "muirbench_interleaved": (
        lambda r: _as_dict(r["muirbench_score_overall"])["answer"],
        lambda r: float(
            _as_dict(r["muirbench_score_overall"])["pred"] == _as_dict(r["muirbench_score_overall"])["answer"]
        ),
    ),
}
BLINK_LEAVES = (
    "art_style counting forensic_detection functional_correspondence iq_test jigsaw multi_view_reasoning "
    "object_localization relative_depth relative_reflectance semantic_correspondence spatial_relation "
    "visual_correspondence visual_similarity"
).split()
for _leaf in BLINK_LEAVES:
    ADAPTERS[f"blink_{_leaf}"] = (_blink_gold, _blink_stored)


# Tasks whose stock aggregate is a mean of per-group means, not an item mean.
GROUP_OF: dict[str, Callable[[dict], str]] = {
    "mmstar": lambda r: str(_as_dict(r["average"])["l2_category"]),
}


def _mean(values: dict[str, float], groups: dict[str, str] | None) -> float:
    """Item mean, or the mean of per-group means when ``groups`` maps doc_id -> group (in percent)."""
    if not groups:
        return 100 * sum(values.values()) / len(values)
    by: dict[str, list[float]] = defaultdict(list)
    for doc_id, value in values.items():
        by[groups[doc_id]].append(value)
    return 100 * sum(sum(v) / len(v) for v in by.values()) / len(by)


def _records(paths: Iterable[Path]) -> dict[str, dict[str, Any]]:
    """Read sample records keyed by doc_id; a later file overrides an earlier one (the newest run wins)."""
    records: dict[str, dict[str, Any]] = {}
    for path in paths:
        with open(path) as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    records[str(record["doc_id"])] = record
    return records


def _robust_rows(task: str, records: dict[str, dict[str, Any]]) -> dict[str, tuple[float, float, str | None, bool]]:
    """Per document: ``(stored, robust, extracted letter, is_mcq)``. Non-MCQ items keep the stored score."""
    gold_of, stored_of = ADAPTERS[task]
    rows: dict[str, tuple[float, float, str | None, bool]] = {}
    for doc_id, record in records.items():
        try:
            stored = stored_of(record)
        except (KeyError, TypeError, ValueError):
            stored = 0.0
        try:
            gold = gold_of(record)
        except (KeyError, TypeError, ValueError):
            gold = None
        if gold is None or not re.fullmatch(r"[A-J]", str(gold).strip()):
            rows[doc_id] = (stored, stored, None, False)
            continue
        options = parse_options(record.get("input", ""))
        letters = set(options) | (set("ABCDEFGHIJ") if task in TEN_LETTER_TASKS else set("ABCD"))
        letter = extract_letter(reply_text(record), letters, options)
        rows[doc_id] = (stored, float(letter == str(gold).strip()), letter, True)
    return rows


def robust_mcq_task(task: str, paths: Iterable[Path]) -> dict[str, float | int] | None:
    """Re-score one leaf task's stored replies with the robust extractor.

    Args:
        task: lmms-eval leaf task name; must be in ``ADAPTERS``.
        paths: That task's sample files for one checkpoint.

    Returns:
        ``{"robust", "stored", "n", "n_mcq", "flips_up", "flips_down", "unparsed"}`` with scores in percent, or
        ``None`` when there are no records.
    """
    records = _records(paths)
    if not records:
        return None
    table = _robust_rows(task, records)
    groups = {d: GROUP_OF[task](r) for d, r in records.items()} if task in GROUP_OF else None
    rows = table.values()
    n = len(rows)
    return {
        "robust": _mean({d: r[1] for d, r in table.items()}, groups),
        "stored": _mean({d: r[0] for d, r in table.items()}, groups),
        "n": n,
        "n_mcq": sum(r[3] for r in rows),
        "flips_up": sum(r[3] and r[0] == 0 and r[1] == 1 for r in rows),
        "flips_down": sum(r[3] and r[0] == 1 and r[1] == 0 for r in rows),
        "unparsed": sum(r[3] and r[2] is None for r in rows),
    }


MTVQA_EU = {"DE", "FR", "IT"}


def _mtvqa_eu(record: dict[str, Any]) -> float | None:
    entry = _as_dict(record["mtvqa_score_eu"])
    return float(entry["score"]) if str(entry.get("category", "")).upper() in MTVQA_EU else None


# Stored per-document score for benchmarks that are not re-scored; ``None`` = not part of the counted metric.
STORED_DOC: dict[str, Callable[[dict], float | None]] = {
    "chartqa": lambda r: float(r["relaxed_overall"]),
    "mtvqa_local": _mtvqa_eu,
}


def doc_scores(task: str, paths: Iterable[Path], *, robust: bool) -> tuple[dict[str, float], dict[str, str] | None]:
    """Per-document score (0..1) for one leaf task -- the robust-extractor score when ``robust``, else the stored one
    -- and, for tasks aggregated per group (MMStar), each document's group."""
    records = _records(paths)
    groups = {d: GROUP_OF[task](r) for d, r in records.items()} if task in GROUP_OF else None
    if robust:
        return {doc_id: row[1] for doc_id, row in _robust_rows(task, records).items()}, groups
    scorer = STORED_DOC[task]
    out: dict[str, float] = {}
    for doc_id, record in records.items():
        value = scorer(record)
        if value is not None:
            out[doc_id] = value
    return out, groups


def clean_subset(
    scores: dict[str, float], matched: set[str], groups: dict[str, str] | None = None
) -> dict[str, float | int] | None:
    """Score the items NOT found in the training data (clean) and the matched ones separately, in percent, with the
    benchmark's own aggregation (item mean, or mean of per-group means when ``groups`` is given)."""
    clean = {d: v for d, v in scores.items() if d not in matched}
    hit = {d: v for d, v in scores.items() if d in matched}
    if not clean:
        return None
    return {
        "clean": _mean(clean, groups),
        "matched": _mean(hit, groups) if hit else None,
        "all": _mean(scores, groups),
        "n_clean": len(clean),
        "n_matched": len(hit),
    }


def task_mean(paths: Iterable[Path]) -> dict[str, float | int] | None:
    """VLMs Are Blind: mean of per-task accuracies (``accuracy_by_task.task``) and the item mean, in percent."""
    by_task: dict[str, list[float]] = defaultdict(list)
    for record in _records(paths).values():
        by_task[_as_dict(record["accuracy_by_task"])["task"]].append(float(record["accuracy"]))
    if not by_task:
        return None
    n = sum(len(values) for values in by_task.values())
    return {
        "robust": 100 * sum(sum(v) / len(v) for v in by_task.values()) / len(by_task),
        "stored": 100 * sum(sum(v) for v in by_task.values()) / n,
        "n": n,
        "n_tasks": len(by_task),
    }
