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

"""SMPQA (Synthetic Multilingual Plot QA, WueNLP/SMPQA) restricted to English + EU languages, rule-scored.

Synthetic bar and pie charts whose labels are common words of one language; the questions are in English.
Two sub-tasks per plot: 8 *grounding* yes/no questions ("Is the bar with label 'X' the biggest?") and 5
*reading* questions ("What is the label of the orange bar?") whose answer is a label as printed. The release has
11 languages; en, de and it are the English + EU ones (3,900 questions). The released generator can render the
same plots for other languages (see SOURCE.txt).

Scoring: grounding = the first word of the reply is the gold yes/no; reading = the reply, normalised (Unicode NFC,
case-folded, surrounding quotes/punctuation and a leading "the label is" removed), equals the gold label.
"""

import re
import unicodedata

from PIL import Image


PROMPTS = {
    "grounding": "{question}\nAnswer with yes or no.",
    "reading": "{question}\nAnswer with the label exactly as it is written in the chart.",
}
_PREFIX = re.compile(r"^(?:the\s+)?(?:label|answer)(?:\s+is)?\s*[:\-]?\s*", re.IGNORECASE)


def smpqa_doc_to_visual(doc):
    """The rendered chart."""
    return [Image.open(doc["image_path"]).convert("RGB")]


def smpqa_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    """The English question plus the answer-format instruction for its sub-task."""
    return PROMPTS[doc["subtask"]].format(question=doc["question"])


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text).strip().casefold()
    text = _PREFIX.sub("", text)
    return text.strip(" \t\n\"'`“”„‘’«».,;:!?*()[]")


def smpqa_score(doc, response: str) -> int:
    """1 when the reply answers the doc correctly under its sub-task's rule."""
    if doc["subtask"] == "grounding":
        words = re.findall(r"\w+", response.casefold())
        return int(bool(words) and words[0] == doc["answer"])
    first_line = response.strip().split("\n")[0]
    return int(_norm(first_line) == _norm(doc["answer"]))


def smpqa_process_results(doc, results):
    """Score one doc, keeping language/sub-task/plot for the breakdowns."""
    record = {
        "qid": doc["qid"],
        "language": doc["language"],
        "subtask": doc["subtask"],
        "plot": doc["plot"],
        "correct": smpqa_score(doc, results[0]),
    }
    return {"smpqa_acc": record, "smpqa_grounding": record, "smpqa_reading": record}


def _acc(results, subtask=None):
    rows = [r for r in results if subtask is None or r["subtask"] == subtask]
    return 100.0 * sum(r["correct"] for r in rows) / len(rows) if rows else 0.0


def smpqa_aggregate_acc(results):
    """Accuracy over all docs, in percent."""
    return _acc(results)


def smpqa_aggregate_grounding(results):
    """Accuracy on the yes/no grounding questions, in percent."""
    return _acc(results, "grounding")


def smpqa_aggregate_reading(results):
    """Accuracy on the label-reading questions, in percent."""
    return _acc(results, "reading")
