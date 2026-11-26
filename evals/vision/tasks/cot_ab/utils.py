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

"""Shared scoring for the chain-of-thought A/B tasks (``cotab_*``).

Every ``cotab_*`` task pairs a **direct** arm (the benchmark's own prompt) with a **cot** arm (a prompt asking
for reasoning and then a committed ``Answer: X``). The two arms differ **only** in the prompt string; dataset,
images, decoding budget and scoring are identical, and both arms are scored by the *same* extractor here, so the
delta measures reasoning rather than formatting.

Why a new extractor at all: the stock scorers cannot reliably recover an answer from a reasoning chain.

* ``visulogic``: upstream ``_extract_option_letter`` handles ``<answer>``, ``\\boxed{}``, ``answer is X`` and
  ``(X)``, but **not** ``**C**``, nor a chain whose last line is a bare ``C``; it then returns ``""`` -> scored
  wrong.
* ``mmmu``: upstream ``parse_mmmu_multi_choice_response`` tier-2 matches the bare substring ``"X "`` anywhere in
  the response, so any capital letter followed by a space inside prose is a candidate, and when nothing matches
  it falls back to ``random.choice`` -- which hides non-commitment behind chance-level noise instead of
  reporting it.
* ``mathvista`` (our ``mathvista_rule``): takes the *last* standalone option letter, so a chain that commits and
  then keeps talking ("... the answer is C. A circle would be wrong") extracts ``A``.

Each task therefore reports three numbers from one run: ``acc`` (this extractor), ``acc_upstream`` (the stock
extractor, byte-for-byte, so the direct arm stays comparable to the tracked benchmark number) and
``commit_rate`` (the fraction of responses that explicitly commit to an answer), plus a median response length.
"""

from __future__ import annotations

import ast
import os
import re
import statistics
import zlib


# Upstream ``mathvista_evals`` builds an OpenAI client at import time. No request is ever sent: the rule-based
# evaluator below never calls ``get_chat_response``.
os.environ.setdefault("OPENAI_API_KEY", "unused-rule-based-extraction")


# --------------------------------------------------------------------------------------------------------------
# CoT-aware answer extraction
# --------------------------------------------------------------------------------------------------------------

# Ordered strongest-first. Within a tier the LAST allowed match wins (a chain restates options before committing).
_TAG_RE = re.compile(r"<answer>\s*\(?\[?\s*([A-Za-z])\s*\]?\)?\s*</answer>", re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\s*\{\s*(?:\\(?:text|mathrm)\s*\{)?\s*\(?\s*([A-Za-z])\s*\)?\s*\}", re.IGNORECASE)
_PHRASE_RE = re.compile(
    r"(?:final\s+answer|answer|correct\s+option|correct\s+choice|correct\s+answer|option|choice)"
    r"\s*(?:is|:|=|->|-|\u2013|\u2014)?\s*[*\[({]{0,3}\s*([A-Za-z])\s*[*\])}.,:;!]?(?![A-Za-z])",
    re.IGNORECASE,
)
_BOLD_RE = re.compile(r"\*\*\s*\(?\s*([A-Za-z])\s*\)?\s*[.):]?\s*\*\*")
_PAREN_RE = re.compile(r"\(\s*([A-Za-z])\s*\)")
# A whole line that is nothing but the letter, e.g. "C", "**C**", "- C.", "(C)".
_LINE_ONLY_RE = re.compile(r"^[\s*#\-\u2022]*\(?\s*([A-Za-z])\s*\)?[*.):,]*\s*$")
# The response opens with the letter and then punctuation / end of line ("C.", "C) mitochondria", "(C)").
# Punctuation is REQUIRED so the English article in "A right triangle has ..." is not read as option A.
_LEAD_RE = re.compile(r"^[\s*]*\(?\s*([A-Za-z])\s*\)?[*]*\s*(?:[.):,;]|$)")
# The response's last line ENDS on a standalone letter ("Hence, D", "... so the answer must be D.").
_TRAIL_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z])[\s*.)\]:,;!]*$")
_STANDALONE_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z])(?![A-Za-z0-9])")

# Tiers that mean "the model explicitly named an answer", as opposed to one being inferred from loose prose.
COMMITTED_TIERS = frozenset(
    {"answer_tag", "boxed", "answer_phrase", "bold", "final_line", "leading", "trailing", "short"}
)

# The span of text a reasoning chain commits to, for open-ended / numeric answers.
_SPAN_TAG_RE = re.compile(r"<answer>([\s\S]*?)</answer>", re.IGNORECASE)
_SPAN_BOXED_RE = re.compile(r"\\boxed\s*\{([^{}]*)\}")
_SPAN_PHRASE_RE = re.compile(r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*(.+)", re.IGNORECASE)

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_LIST_RE = re.compile(r"\[[^\[\]]*\]")

# A short reply is itself a commitment: the direct arm's "a single word or phrase" answers have no marker.
SHORT_ANSWER_CHARS = 60


def _last_allowed(matches, allowed: set[str]) -> str:
    """Return the last match that is one of the allowed option letters, uppercased, else ``""``."""
    for raw in reversed(matches):
        letter = str(raw).strip().upper()
        if letter in allowed:
            return letter
    return ""


def extract_option_letter(text: str, choices) -> tuple[str, str]:
    """Recover an option letter from a response, reasoning chain or not.

    Args:
        text: the raw model response.
        choices: the allowed option letters, e.g. ``["A", "B", "C", "D"]``.

    Returns:
        ``(letter, tier)``. ``letter`` is ``""`` when nothing could be recovered; ``tier`` names the rule that
        fired and is ``"none"`` / ``"empty"`` when none did. Tiers in :data:`COMMITTED_TIERS` are explicit
        commitments; ``"paren"`` and ``"standalone"`` are inferred from prose and are deliberately reported
        apart from them.
    """
    allowed = {str(c).strip().upper() for c in choices}
    if not text or not text.strip() or not allowed:
        return "", "empty"
    body = text.strip()

    for tier, pattern in (
        ("answer_tag", _TAG_RE),
        ("boxed", _BOXED_RE),
        ("answer_phrase", _PHRASE_RE),
        ("bold", _BOLD_RE),
    ):
        hit = _last_allowed(pattern.findall(body), allowed)
        if hit:
            return hit, tier

    # A chain that ends by putting the letter on its own line.
    lines = [line for line in body.splitlines() if line.strip()]
    for line in reversed(lines[-3:]):
        match = _LINE_ONLY_RE.match(line)
        if match and match.group(1).upper() in allowed:
            return match.group(1).upper(), "final_line"

    match = _LEAD_RE.match(lines[0]) if lines else None
    if match and match.group(1).upper() in allowed:
        return match.group(1).upper(), "leading"

    match = _TRAIL_RE.search(lines[-1]) if lines else None
    if match and match.group(1).upper() in allowed:
        return match.group(1).upper(), "trailing"

    hit = _last_allowed(_PAREN_RE.findall(body), allowed)
    if hit:
        return hit, "paren"
    hit = _last_allowed(_STANDALONE_RE.findall(body), allowed)
    if hit:
        return hit, "standalone"
    return "", "none"


def committed_span(text: str) -> tuple[str, str]:
    """Return ``(span, tier)`` for the text a response commits to, for non-multiple-choice answers.

    The span is the last ``<answer>...</answer>`` / ``\\boxed{...}`` / ``answer is ...`` payload, truncated at the
    end of its line. A short reply counts as its own commitment. ``("", "none")`` when the response never
    commits.
    """
    if not text or not text.strip():
        return "", "empty"
    body = text.strip()
    for tier, pattern in (("answer_tag", _SPAN_TAG_RE), ("boxed", _SPAN_BOXED_RE), ("answer_phrase", _SPAN_PHRASE_RE)):
        matches = pattern.findall(body)
        if matches:
            span = str(matches[-1]).strip().splitlines()[0] if str(matches[-1]).strip() else ""
            span = span.strip().strip("*").strip()
            if span:
                return span, tier
    if len(body) <= SHORT_ANSWER_CHARS and "\n" not in body:
        return body, "short"
    return "", "none"


def response_stats(text: str) -> dict:
    """Length and repetition statistics used to tell "reasoned then committed" from "looped"."""
    body = text or ""
    raw = body.encode("utf-8", "ignore")
    # zlib ratio near 0 means the response is highly repetitive, i.e. a degenerate loop rather than a chain.
    ratio = round(len(zlib.compress(raw, 6)) / max(1, len(raw)), 4) if raw else 0.0
    return {"nchars": len(body), "nwords": len(body.split()), "zlib_ratio": ratio}


def _record(*, gold, pred, pred_upstream, tier, correct, correct_upstream, text) -> dict:
    """Build the per-document record that every ``cotab_*`` metric shares."""
    rec = {
        "gold": str(gold),
        "pred": str(pred),
        "pred_upstream": str(pred_upstream),
        "tier": tier,
        "committed": tier in COMMITTED_TIERS,
        "correct": bool(correct),
        "correct_upstream": bool(correct_upstream),
    }
    rec.update(response_stats(text))
    return rec


# --------------------------------------------------------------------------------------------------------------
# Aggregations (shared by every cotab_* task; all percentages)
# --------------------------------------------------------------------------------------------------------------


def agg_acc(results) -> float:
    """Accuracy under the CoT-aware extractor, in percent."""
    return round(100.0 * sum(r["correct"] for r in results) / max(1, len(results)), 2)


def agg_acc_upstream(results) -> float:
    """Accuracy under the benchmark's stock extractor, in percent."""
    return round(100.0 * sum(r["correct_upstream"] for r in results) / max(1, len(results)), 2)


def agg_commit_rate(results) -> float:
    """Fraction of responses that explicitly commit to an answer, in percent."""
    return round(100.0 * sum(r["committed"] for r in results) / max(1, len(results)), 2)


def agg_median_chars(results) -> float:
    """Median response length in characters."""
    return round(float(statistics.median([r["nchars"] for r in results])) if results else 0.0, 1)


# --------------------------------------------------------------------------------------------------------------
# MMMU (validation)
# --------------------------------------------------------------------------------------------------------------
# Upstream helpers are imported lazily inside each function: one task's dataset-side import (VisuLogic's
# snapshot_download, MathVista's evaluator) must not be able to kill an unrelated task in this same directory.


def mmmu_doc_to_visual(doc):
    """Upstream MMMU image loader."""
    from lmms_eval.tasks.mmmu.utils import mmmu_doc_to_visual as fn

    return fn(doc)


def mmmu_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    """Upstream MMMU prompt builder; the arm's instruction comes from ``lmms_eval_specific_kwargs``."""
    from lmms_eval.tasks.mmmu.utils import mmmu_doc_to_text as fn

    return fn(doc, lmms_eval_specific_kwargs)


def mmmu_doc_to_messages(doc, lmms_eval_specific_kwargs=None):
    """Upstream MMMU interleaved message builder (images placed at their ``<image n>`` markers)."""
    from lmms_eval.tasks.mmmu.utils import mmmu_doc_to_messages as fn

    return fn(doc, lmms_eval_specific_kwargs)


def mmmu_cotab_process_results(doc, results) -> dict:
    """Score one MMMU response with both the CoT-aware and the stock upstream extractor."""
    from lmms_eval.tasks._task_utils.mmmu_mcq_utils import get_multi_choice_info
    from lmms_eval.tasks.mmmu.utils import (
        eval_multi_choice,
        eval_open,
        parse_multi_choice_response,
        parse_open_response,
    )

    text = str(results[0]) if results else ""
    gold = doc["answer"]

    if doc["question_type"] == "multiple-choice":
        index2ans, all_choices = get_multi_choice_info(ast.literal_eval(doc["options"]))
        letter, tier = extract_option_letter(text, all_choices)
        correct = bool(letter) and eval_multi_choice(gold, letter)
        upstream = parse_multi_choice_response(text, all_choices, index2ans)
        return _build_mmmu_record(gold, letter, upstream, tier, correct, eval_multi_choice(gold, upstream), text)

    span, tier = committed_span(text)
    parsed = parse_open_response(span) if span else []
    correct = bool(parsed) and eval_open(gold, parsed)
    upstream = parse_open_response(text)
    pred = parsed[0] if parsed else ""
    up_pred = upstream[0] if upstream else ""
    return _build_mmmu_record(gold, pred, up_pred, tier, correct, eval_open(gold, upstream), text)


def _build_mmmu_record(gold, pred, upstream, tier, correct, correct_upstream, text) -> dict:
    """Wrap one MMMU record for the four metrics this task reports."""
    rec = _record(
        gold=gold,
        pred=pred,
        pred_upstream=upstream,
        tier=tier,
        correct=correct,
        correct_upstream=correct_upstream,
        text=text,
    )
    return {"cot_acc": rec, "cot_acc_upstream": rec, "cot_commit_rate": rec, "cot_median_chars": rec}


# --------------------------------------------------------------------------------------------------------------
# MathVista (testmini)
# --------------------------------------------------------------------------------------------------------------


def mathvista_doc_to_visual(doc):
    """Upstream MathVista image loader."""
    from lmms_eval.tasks.mathvista.utils import mathvista_doc_to_visual as fn

    return fn(doc)


def mathvista_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    """Upstream MathVista prompt builder; the arm is selected by the ``shot_type`` kwarg."""
    from lmms_eval.tasks.mathvista.utils import mathvista_doc_to_text as fn

    return fn(doc, lmms_eval_specific_kwargs)


def mathvista_cot_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    """The ``format-prompt`` query with only its final hint line swapped for upstream's chain-of-thought hint.

    ``create_one_query`` does not just change the hint between ``shot_type``s: ``format-prompt`` renders the
    question bare and the choices as ``A. x``, while every other shot type prefixes ``Question:`` and renders
    choices as ``(A) x``, and it puts the ``reason-first`` hint at the TOP instead of the bottom. Taking
    ``reason-first`` as the CoT arm wholesale would therefore change the question format and the hint position
    as well as the instruction, and the A/B would no longer be single-variable.

    So: keep the direct arm's query byte-for-byte and replace its last line (the answer-only hint) with the
    first line of the ``reason-first`` query (upstream's own CoT hint, which carries the answer_type-specific
    variants and the ``Answer: xxx`` commit marker).
    """
    from lmms_eval.tasks.mathvista.utils import mathvista_doc_to_text as fn

    kwargs = dict(lmms_eval_specific_kwargs or {})
    direct = fn(doc, {**kwargs, "shot_type": "format-prompt"})
    cot_hint = fn(doc, {**kwargs, "shot_type": "reason-first"}).split("\n", 1)[0].strip()
    if not cot_hint.startswith("First perform reasoning"):
        return direct
    lines = direct.rstrip().split("\n")
    if len(lines) > 1 and lines[-1].strip():
        lines[-1] = cot_hint
        return "\n".join(lines)
    return f"{direct}\n{cot_hint}"


_RULE_EVALUATOR = None


def _rule_evaluator():
    """The ``mathvista_rule`` extractor (upstream shortcuts, then last letter / last list / last number)."""
    global _RULE_EVALUATOR
    if _RULE_EVALUATOR is None:
        from lmms_eval.tasks.mathvista.mathvista_evals import MathVistaEvaluator

        class RuleMathVistaEvaluator(MathVistaEvaluator):
            """MathVistaEvaluator whose answer extraction never calls an LLM (copy of tasks/mathvista_rule)."""

            def get_chat_response(self, *args, **kwargs):
                """Fail loudly rather than silently sending a judge request."""
                raise RuntimeError("cotab_mathvista_* must not call an LLM")

            def extract_answer(self, response, problem, quick_extract=False):
                """Upstream shortcuts first, then deterministic rules."""
                if not response:
                    return ""
                question_type, answer_type = problem["question_type"], problem["answer_type"]
                choices = problem.get("choices") or []
                text = response.strip()

                if question_type == "multi_choice" and text in choices:
                    return text
                if answer_type == "integer" and re.fullmatch(r"-?\d+", text):
                    return text
                if answer_type == "float" and re.fullmatch(r"-?\d+(?:\.\d+)?", text):
                    return str(float(text))
                quoted = re.search(r'The answer is "(.*)"\.', text)
                if quoted:
                    return quoted.group(1)

                if question_type == "multi_choice":
                    options = "".join(chr(ord("A") + i) for i in range(len(choices)))
                    letters = re.findall(rf"(?<![A-Za-z])\(?([{options}])\)?(?![A-Za-z])", text) if options else []
                    if letters:
                        return letters[-1]
                    return text

                if answer_type == "list":
                    lists = _LIST_RE.findall(text)
                    return lists[-1] if lists else ""

                numbers = _NUMBER_RE.findall(text.replace(",", ""))
                return numbers[-1] if numbers else ""

        _RULE_EVALUATOR = RuleMathVistaEvaluator()
    return _RULE_EVALUATOR


def _mathvista_problem(doc) -> dict:
    """Build the problem dict the MathVista evaluator expects, with ``precision`` coerced to int."""
    return {
        "question_type": doc["question_type"],
        "answer_type": doc["answer_type"],
        "query": doc["query"],
        "choices": doc["choices"],
        "answer": doc["answer"] if "answer" in doc else None,
        # Stored as a float (1.0); upstream normalization calls round(x, precision) and needs an int.
        "precision": int(doc["precision"]) if doc.get("precision") is not None else 0,
    }


def _mathvista_cot_extract(text: str, problem: dict) -> tuple[str, str]:
    """Extract an answer from a MathVista response, preferring an explicit commitment over trailing prose."""
    span, tier = committed_span(text)
    if span:
        if problem["question_type"] == "multi_choice":
            choices = problem.get("choices") or []
            letters = [chr(ord("A") + i) for i in range(len(choices))]
            letter, _ = extract_option_letter(span, letters)
            if letter:
                return letter, tier
            if span in choices:
                return span, tier
        elif problem["answer_type"] == "list":
            lists = _LIST_RE.findall(span)
            if lists:
                return lists[-1], tier
        else:
            numbers = _NUMBER_RE.findall(span.replace(",", ""))
            if numbers:
                return numbers[-1], tier
    return _rule_evaluator().extract_answer(text, problem), "fallback_rule"


def mathvista_cotab_process_results(doc, results) -> dict:
    """Score one MathVista response with both the CoT-aware and the ``mathvista_rule`` extractor."""
    evaluator = _rule_evaluator()
    text = str(results[0]).strip() if results else ""
    problem = _mathvista_problem(doc)
    gold = problem["answer"]

    extraction, tier = _mathvista_cot_extract(text, problem)
    pred = evaluator.normalize_extracted_answer(
        extraction, problem["choices"], problem["question_type"], problem["answer_type"], problem["precision"]
    )
    correct = evaluator.safe_equal(pred, gold) if gold is not None else False

    up_extraction = evaluator.extract_answer(text, problem)
    up_pred = evaluator.normalize_extracted_answer(
        up_extraction, problem["choices"], problem["question_type"], problem["answer_type"], problem["precision"]
    )
    correct_upstream = evaluator.safe_equal(up_pred, gold) if gold is not None else False

    rec = _record(
        gold=gold,
        pred=pred,
        pred_upstream=up_pred,
        tier=tier,
        correct=correct,
        correct_upstream=correct_upstream,
        text=text,
    )
    return {"cot_acc": rec, "cot_acc_upstream": rec, "cot_commit_rate": rec, "cot_median_chars": rec}


# --------------------------------------------------------------------------------------------------------------
# VisuLogic
# --------------------------------------------------------------------------------------------------------------


def visulogic_doc_to_visual(doc):
    """Upstream VisuLogic image loader (reads the cached images.zip snapshot)."""
    from lmms_eval.tasks.visulogic.utils import visulogic_doc_to_visual as fn

    return fn(doc)


def visulogic_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    """Upstream VisuLogic prompt builder; the arm's instruction is the ``post_prompt`` kwarg."""
    from lmms_eval.tasks.visulogic.utils import visulogic_doc_to_text as fn

    return fn(doc, lmms_eval_specific_kwargs)


def visulogic_doc_to_target(doc):
    """Upstream VisuLogic gold letter."""
    from lmms_eval.tasks.visulogic.utils import visulogic_doc_to_target as fn

    return fn(doc)


def visulogic_cotab_process_results(doc, results) -> dict:
    """Score one VisuLogic response with both the CoT-aware and the stock upstream extractor."""
    from lmms_eval.tasks.visulogic.utils import _extract_option_letter

    text = str(results[0]) if results else ""
    gold = visulogic_doc_to_target(doc)
    letter, tier = extract_option_letter(text, ["A", "B", "C", "D"])
    upstream = _extract_option_letter(text)
    rec = _record(
        gold=gold,
        pred=letter,
        pred_upstream=upstream,
        tier=tier,
        correct=bool(letter) and letter == gold,
        correct_upstream=bool(upstream) and upstream == gold,
        text=text,
    )
    return {"cot_acc": rec, "cot_acc_upstream": rec, "cot_commit_rate": rec, "cot_median_chars": rec}
