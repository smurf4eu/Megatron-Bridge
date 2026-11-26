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
"""SimpleVQA, English items only, with rule-based scoring (no LLM judge).

Two tasks share this file:
- ``simplevqa_en_local``: the factual question, gold = ``answer``.
- ``simplevqa_en_atomic_local``: the same image with the item's ``atomic_question`` (the recognition step on its own,
  e.g. "Which football team is in the picture?"), gold = ``atomic_fact``.

Three per-doc metrics, all rule-based, reported side by side so the scorer choice stays visible:
- ``exact``: upstream lmms-eval's scorer (EvalAI normalisation, then string equality).
- ``contains``: the normalised gold appears as a whole-word phrase inside the normalised reply, and the reply is short
  (at most ``max(12, 3 * gold words)`` words), so a long answer that lists several candidates does not earn credit.
- ``f1``: token-level F1 between normalised reply and gold (SQuAD-style), a graded companion.

Gold strings use two operators (34 of the 1,013 English answers, 3 atomic facts): ``a<OR>b`` accepts either
alternative and ``a<AND>b`` needs every part. Each alternative is scored and the best one counts. For an ``<AND>``
gold, ``exact`` means the reply lists exactly those parts (split on commas, semicolons, "and", "&", newlines) and
``contains`` means every part appears. Number words zero to ten normalise to digits, as EvalAI's processor already
does for ``exact``, so "2" matches "Two" under all three metrics.
"""

import base64
import io
import re
import string

from PIL import Image


_ARTICLES = {"a", "an", "the"}
_PUNCT = set(string.punctuation) | {"’", "‘", "“", "”", "–", "—"}
_NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}
_LIST_SPLIT = re.compile(r"\s*(?:,|;|\n|&|\band\b)\s*", re.IGNORECASE)
_NEGATIVE = re.compile(r"(?:^|(?<=[\s(\[=:,]))[-−](?=\d)")


def process_docs_en(dataset):
    """Keep the English items (``language == "EN"``, 1,013 of 2,025)."""
    return dataset.filter(lambda d: d["language"] == "EN")


def simplevqa_doc_to_visual(doc):
    """Decode the base64 image (the dataset stores images as base64 strings)."""
    image = doc["image"]
    if isinstance(image, Image.Image):
        return [image.convert("RGB")]
    return [Image.open(io.BytesIO(base64.b64decode(image))).convert("RGB")]


def simplevqa_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    """The factual question with the upstream default prompt."""
    kw = lmms_eval_specific_kwargs or {}
    return f"{kw.get('pre_prompt', '')}{doc['question'].strip()}{kw.get('post_prompt', '')}"


def simplevqa_atomic_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    """The item's recognition-only question, same prompt wrapper."""
    kw = lmms_eval_specific_kwargs or {}
    return f"{kw.get('pre_prompt', '')}{doc['atomic_question'].strip()}{kw.get('post_prompt', '')}"


def normalize(text: str) -> list[str]:
    """Lower-case, drop punctuation and English articles, map number words to digits, split on whitespace.

    A minus sign that starts a number survives as ``neg`` ("-5" -> "neg5"), so "x = -5" never matches a gold "5".
    """
    text = _NEGATIVE.sub("neg", str(text).lower())
    text = "".join(" " if ch in _PUNCT else ch for ch in text)
    return [_NUMBER_WORDS.get(w, w) for w in text.split() if w not in _ARTICLES]


def _alternatives(gold: str) -> list[list[str]]:
    """Split a gold string into ``<OR>`` alternatives, each a list of ``<AND>`` parts."""
    alts = [[p.strip() for p in alt.split("<AND>") if p.strip()] for alt in str(gold).split("<OR>")]
    return [parts for parts in alts if parts]


def _has_phrase(pred: list[str], phrase: list[str]) -> bool:
    n = len(phrase)
    return n > 0 and any(pred[i : i + n] == phrase for i in range(len(pred) - n + 1))


def _contains(pred: list[str], parts: list[list[str]]) -> bool:
    """Every part appears as a whole-word phrase, and the reply is short relative to the gold."""
    if not pred or not parts or not all(parts):
        return False
    if len(pred) > max(12, 3 * sum(len(p) for p in parts)):
        return False
    return all(_has_phrase(pred, p) for p in parts)


def _f1(pred: list[str], gold: list[str]) -> float:
    if not pred or not gold:
        return float(pred == gold)
    common = {}
    for w in gold:
        common[w] = common.get(w, 0) + 1
    overlap = 0
    for w in pred:
        if common.get(w, 0) > 0:
            overlap += 1
            common[w] -= 1
    if overlap == 0:
        return 0.0
    p, r = overlap / len(pred), overlap / len(gold)
    return 2 * p * r / (p + r)


def _score(reply: str, gold: str) -> dict:
    from lmms_eval.tasks._task_utils.vqa_eval_metric import EvalAIAnswerProcessor

    proc = EvalAIAnswerProcessor()
    pred_n = normalize(reply)
    best = {"exact": 0.0, "contains": 0.0, "f1": 0.0}
    for parts in _alternatives(gold):
        if len(parts) == 1:
            exact = proc(reply) == proc(parts[0])
        else:
            listed = {proc(x) for x in _LIST_SPLIT.split(str(reply)) if x.strip()}
            exact = listed == {proc(p) for p in parts}
        parts_n = [normalize(p) for p in parts]
        scores = {
            "exact": float(exact),
            "contains": float(_contains(pred_n, parts_n)),
            "f1": _f1(pred_n, [w for p in parts_n for w in p]),
        }
        best = {k: max(best[k], scores[k]) for k in best}
    return best


def simplevqa_process_results(doc, results):
    """Score the factual question against ``answer``."""
    return _score(results[0] if results else "", doc["answer"])


def simplevqa_atomic_process_results(doc, results):
    """Score the recognition question against ``atomic_fact``."""
    return _score(results[0] if results else "", doc["atomic_fact"])
