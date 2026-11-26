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

"""MMVU-MCQ (``mmvu_mcq_local``'s 625 multiple-choice docs) scored on the response's FIRST letter.

Upstream's rule scorer (``evaluate_with_rule_based``) credits a response when the gold letter occurs anywhere in
it: its "Method 3" tests ``answer.upper() in pred.upper()`` as a plain substring and then only needs one key word
of the gold option to appear. A wrong answer like ``"E: The frequency of urban public transportation is
increasing."`` therefore scores correct for gold B (the B of "public" plus the shared word "transportation"), and
an answer that lists several ``"X: option"`` lines gets credited for whichever is gold. Qwen3-VL-2B answers in that
``"X: option text"`` shape, so it read 60.5 instead of 56.3; EuroVL from iteration 5500 on answers a bare letter
and is unaffected.

The prompt asks for the option letter directly, so the answer is the standalone A-E letter the response OPENS
with. An explicit answer statement in front of it is allowed (``"Answer: C"``, ``"(C)"``, ``"**C**"``, ``"The
answer is C."``, ``"The correct option is C."``); anything else -- a response that does not start with its answer
-- scores wrong. Prompt, video loading and aggregation are upstream's, unchanged.
"""

import re

from lmms_eval.tasks.mmvu.utils import (  # noqa: F401  (referenced from the yaml)
    extract_category,
    mmvu_aggregate_results_val,
    mmvu_doc_to_text,
    mmvu_doc_to_visual_val,
)


_FIRST_LETTER = re.compile(
    r"^\s*(?:\*\*)?"
    r"(?i:(?:the\s+)?(?:correct\s+|final\s+)?(?:answer|option)(?:\s+is)?\s*[:：]?\s*)?"
    r"(?:\*\*)?\(?([A-E])(?![A-Za-z0-9])"
)


def filter_multiple_choice(dataset):
    """Keep only multiple-choice documents, exactly as ``mmvu_mcq_local`` does (625 of 1000)."""
    kept = dataset.filter(lambda doc: doc.get("question_type") == "multiple-choice")
    print(f"[mmvu_mcq_strict] kept {len(kept)}/{len(dataset)} multiple-choice docs", flush=True)
    return kept


def mmvu_strict_letter(response: str) -> str | None:
    """Return the A-E letter the response opens with, or ``None`` when it does not open with one.

    ``"C"``, ``"C: text"``, ``"(C)"``, ``"Answer: C"`` and ``"The correct answer is C."`` all give ``"C"``;
    ``"Based on the video, C"`` and ``"Adiabatic"`` give ``None``. Letters are upper-case only, so the article
    "a" never reads as option A.
    """
    match = _FIRST_LETTER.match(response)
    return match.group(1) if match else None


def mmvu_process_results_strict(doc, results):
    """Score one MCQ doc on its first letter; same output shape as upstream's ``mmvu_process_results``."""
    pred = results[0]
    if isinstance(pred, list):
        pred = pred[0] if pred else ""
    letter = mmvu_strict_letter(str(pred))
    data_dict = {
        "question_id": doc["id"],
        "category": extract_category(doc),
        "pred_answer": letter or "N/A",
        "answer": doc["answer"],
        "correct": int(letter == str(doc["answer"]).strip().upper()),
        "eval_method": "rule-based-first-letter",
    }
    return {"accuracy": data_dict}
