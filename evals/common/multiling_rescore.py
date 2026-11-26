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
"""Per-document re-scores for the EU-multilingual benchmarks (owner's A3 decisions, 2026-11-12).

Each function reads one leaf task's stored samples, first re-applies the stock scorer and requires it to reproduce
every stored per-document score (``None`` otherwise, so the exporter reports a problem instead of a number), then
returns ``{"robust": counted %, "stored": stock %, "n": docs counted, "changed": docs whose score changed}``.

- ``mgsm_numfmt``: MGSM's stock flexible-extract takes the last number and drops punctuation, so "**57 500 $**"
  reads 500, "16,00 $" reads 1600 and "$16.00" reads 1600. The fixed reader takes the FINAL stated answer
  (``\\boxed{}``, else the last bold number of the closing lines, else an "answer" line, else the last number) after
  normalising thousands spaces and decimal commas; a doc counts when the stock scorer or that answer is right. A
  looping or cap-length reply earns no new credit. Docs listed as translation defects are left out.
- ``mtvqa_quotes``: MTVQA's containment check with curly/straight quotes and apostrophes unified (L’équipe =
  L'équipe). Accents are NOT folded: that would hide real reading errors.
- ``item_drop``: the stock per-document metric, with listed docs left out (ALM-Bench bg 21: wrong gold; bg 23: gold
  "M" over options A-J).
"""

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


# --------------------------------------------------------------------------------------------------- shared helpers


def _records(files: list[Path]) -> list[dict[str, Any]]:
    """All sample records of one leaf; a later file overrides an earlier one with the same (doc_id, filter)."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for path in files:
        with open(path) as fh:
            for line in fh:
                rec = json.loads(line)
                out[(str(rec["doc_id"]), str(rec.get("filter", "")))] = rec
    return list(out.values())


def _reply(rec: dict[str, Any]) -> str:
    """The full generation: lm-eval keeps it in ``resps``; lmms-eval drops ``resps`` when equal to ``filtered_resps``."""
    value = rec.get("resps") or rec.get("filtered_resps")
    while isinstance(value, list):
        value = value[0] if value else ""
    return str(value)


def _filtered(rec: dict[str, Any]) -> str:
    value = rec.get("filtered_resps")
    while isinstance(value, list):
        value = value[0] if value else ""
    return str(value)


def _summary(stock: dict[str, float], new: dict[str, float], drop: set[str]) -> dict[str, Any] | None:
    if not stock:
        return None
    kept = [doc for doc in new if doc not in drop]
    return {
        "robust": 100.0 * sum(new[d] for d in kept) / len(kept),
        "stored": 100.0 * sum(stock.values()) / len(stock),
        "n": len(kept),
        "changed": sum(1 for d in kept if new[d] != stock[d]),
    }


# --------------------------------------------------------------------------------------------------- MGSM

_STOCK_FLEX = re.compile(r"(-?[$0-9.,]*[0-9][$0-9.,]*)")
_NUM = re.compile(r"-?\d[\d.,]*")
_ANSWER_WORD = re.compile(r"(?i)(answer|réponse|antwort|respuesta|ergebnis|resultado)")
_PUNCT = re.compile(r"[^\w\s]")


def _lm_eval_exact(pred: str, target: str) -> float:
    """lm-eval exact_match with ignore_case and ignore_punctuation (string.punctuation removed)."""
    import string

    table = str.maketrans("", "", string.punctuation)
    return float(pred.lower().translate(table).strip() == target.lower().translate(table).strip())


def _stock_flexible(reply: str) -> str:
    """flexible-extract: last match of the digit-requiring pattern (group_select -1), else "[invalid]"."""
    matches = _STOCK_FLEX.findall(reply)
    return matches[-1] if matches else "[invalid]"


def _norm_numbers(text: str) -> str:
    text = (
        text.replace("\u202f", " ").replace("\u00a0", " ").replace("\\,", " ").replace("\\ ", " ").replace("{,}", ",")
    )
    prev = None
    while prev != text:  # join digit groups split by a space: 57 500 -> 57500, 1 000 000 -> 1000000
        prev = text
        text = re.sub(r"(?<![\d.,])(\d{1,3}) (\d{3})(?!\d)", r"\1\2", text)
        text = re.sub(r"(\d) (\d{3})(?!\d)", r"\1\2", text)
    return text


def _values(token: str) -> set[float]:
    """Both readings of a number token: decimal point + thousands comma, and decimal comma + thousands point."""
    token = token.strip(".,")
    out = set()
    for dec, thousands in ((".", ","), (",", ".")):
        t = token.replace(thousands, "")
        if t.count(dec) <= 1:
            try:
                out.add(float(t.replace(dec, ".")))
            except ValueError:
                pass
    return out


def _boxed(text: str) -> list[str]:
    out, i = [], 0
    while (j := text.find("\\boxed{", i)) >= 0:
        k, depth = j + 7, 1
        while k < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[k], 0)
            k += 1
        out.append(text[j + 7 : k - 1])
        i = k
    return out


def _strip_tex(text: str) -> str:
    text = re.sub(r"\\text\{[^{}]*\}", " ", text)
    return re.sub(r"\^\{?\d\}?", "", text)


def mgsm_final_answer(reply: str) -> str | None:
    """Number token of the final stated answer, by priority: boxed, last bold number (last 3 lines), answer line, last."""
    text = _norm_numbers(reply)
    boxed = _boxed(text)
    if boxed and (nums := _NUM.findall(_strip_tex(boxed[-1]))):
        return nums[0]
    lines = [line for line in text.strip().split("\n") if line.strip()]
    for line in reversed(lines[-3:]):
        segs = line.split("**")
        bold = [segs[i] for i in range(1, len(segs) - 1, 2) if re.search(r"\d", segs[i])]
        if bold:
            return _NUM.findall(_strip_tex(bold[-1]))[0]
    for line in reversed(lines):
        if _ANSWER_WORD.search(line):
            nums = _NUM.findall(_strip_tex(line))
            if nums:
                return nums[-1]
            break
    nums = _NUM.findall(text)
    return nums[-1] if nums else None


def _looped_or_capped(reply: str) -> bool:
    """A reply at the 2048-token cap (~1500 words) or repeating a 20-word span 4+ times earns no new credit."""
    words = reply.split()
    if len(words) >= 1500:
        return True
    if len(words) < 150:
        return False
    counts = Counter(tuple(words[i : i + 20]) for i in range(len(words) - 20))
    return counts.most_common(1)[0][1] >= 4


def mgsm_numfmt(files: list[Path], drop: set[str]) -> dict[str, Any] | None:
    """MGSM with the number-format-aware final-answer reader, defect docs dropped (see module docstring)."""
    stock, new = {}, {}
    for rec in _records(files):
        if rec.get("filter") != "flexible-extract":
            continue
        doc, reply, target = str(rec["doc_id"]), _reply(rec), str(rec["target"])
        mine = _lm_eval_exact(_stock_flexible(reply), target)
        if abs(mine - float(rec["exact_match"])) > 1e-9:
            return None  # the stock scorer does not reproduce: refuse to re-score this file
        stock[doc] = mine
        final = mgsm_final_answer(reply)
        try:
            gold = float(target.replace(",", ""))
        except ValueError:
            gold = None
        fixed = final is not None and gold is not None and gold in _values(final) and not _looped_or_capped(reply)
        new[doc] = 1.0 if (mine or fixed) else 0.0
    return _summary(stock, new, drop)


# --------------------------------------------------------------------------------------------------- MTVQA

_QUOTES = str.maketrans(
    {"’": "'", "‘": "'", "‚": "'", "‛": "'", "ʼ": "'", "´": "'", "`": "'", "“": '"', "”": '"', "„": '"', "‟": '"'}
)
_EU = {"DE", "FR", "IT"}


def _mtvqa_score(pred: str, answer: str, quotes: bool) -> float:
    pred, answer = pred.strip().lower().replace(".", ""), answer.strip().lower().replace(".", "")
    if quotes:
        pred, answer = pred.translate(_QUOTES), answer.translate(_QUOTES)
    return 1.0 if answer in pred else 0.0


def mtvqa_quotes(files: list[Path]) -> dict[str, Any] | None:
    """MTVQA EU (DE/FR/IT item mean) with quotes and apostrophes unified on both sides."""
    stock, new = {}, {}
    for rec in _records(files):
        stored = rec["mtvqa_score_eu"]
        if isinstance(stored, str):
            stored = json.loads(stored.replace("'", '"'))
        if str(stored.get("category", "")).upper() not in _EU:
            continue
        doc, pred, answer = str(rec["doc_id"]), _filtered(rec), str(rec["target"])
        mine = _mtvqa_score(pred, answer, quotes=False)
        if abs(mine - float(stored["score"])) > 1e-9:
            return None
        stock[doc], new[doc] = mine, _mtvqa_score(pred, answer, quotes=True)
    return _summary(stock, new, set())


# --------------------------------------------------------------------------------------------------- item drop


def item_drop(files: list[Path], metric: str, drop: set[str]) -> dict[str, Any] | None:
    """The stored per-document metric (0/1 or a float), with the listed docs left out."""
    stock = {}
    for rec in _records(files):
        value = rec.get(metric)
        if isinstance(value, dict):
            value = value.get("score")
        if value is None:
            return None
        stock[str(rec["doc_id"])] = float(value)
    return _summary(stock, dict(stock), drop)
