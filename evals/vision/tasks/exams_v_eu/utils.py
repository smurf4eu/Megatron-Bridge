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

"""EXAMS-V test split restricted to English + EU official languages, scored on the response's first option letter.

Every EXAMS-V question is an image of an exam item: the stem, the options (A-D, rarely E) and any table, figure,
graph or chemical structure are all rendered in the picture, so the text prompt only asks for the letter. The test
split carries answer keys. Of its 13 languages, 8 are English or EU official (en, bg, de, es, hr, hu, it, pl); the
rest (ar, kk, sr, ur, zh) are dropped, as for every EuroVL multilingual task. French, Romanian and Slovak exist in
the train/validation splits only.

Scoring is the A-E letter the response OPENS with; an answer statement in front is allowed ("Answer: C", "(C)",
"**C**", "The answer is C"). Two aggregates are reported: ``exams_v_acc`` over all docs, and ``exams_v_macro``, the
mean of the per-language accuracies, so English (512 docs) does not outweigh Bulgarian (200).
"""

import re
from collections import defaultdict

from PIL import Image


EU_LANGUAGES = {"English", "Bulgarian", "Croatian", "German", "Hungarian", "Italian", "Polish", "Spanish"}

PROMPT = (
    "The image shows a multiple-choice exam question with its answer options. "
    "Answer with the letter of the correct option directly."
)

_LETTER = re.compile(
    r"^\W*(?:(?:the\s+)?(?:correct\s+)?(?:answer|option|choice)(?:\s+is)?\s*[:\-]?\s*)?\W*([A-E])(?![A-Za-z])",
    re.IGNORECASE,
)


def eu_only(dataset):
    """Keep English and EU-official-language docs."""
    # input_columns keeps the filter from decoding every (multi-megapixel) exam image.
    return dataset.filter(lambda language: language in EU_LANGUAGES, input_columns=["language"])


def exams_v_doc_to_visual(doc):
    """The exam item image."""
    image = doc["image"]
    return [image.convert("RGB") if isinstance(image, Image.Image) else image]


def exams_v_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    """Fixed English instruction; the question itself is in the image."""
    return PROMPT


# Bulgarian exams label their options with Cyrillic А Б В Г Д (gold keys are Latin A-E); a reply "Г) ..." is D.
_CYRILLIC_OPTIONS = str.maketrans("АБВГДабвгд", "ABCDEABCDE")


def first_letter(response: str) -> str | None:
    """The A-E letter a response opens with (Cyrillic option letters mapped to Latin), or None."""
    match = _LETTER.match(response.strip().translate(_CYRILLIC_OPTIONS))
    return match.group(1).upper() if match else None


def exams_v_process_results(doc, results):
    """Score one doc and keep its language and visual-content flags for the breakdowns."""
    pred = first_letter(results[0])
    record = {
        "sample_id": doc["sample_id"],
        "language": doc["language"],
        "subject": doc["subject"],
        "visual": any(int(doc[k]) for k in ("table", "figure", "graph", "chemical_structure")),
        "pred": pred,
        "gold": doc["answer_key"],
        "correct": int(pred == doc["answer_key"]),
    }
    return {"exams_v_acc": record, "exams_v_macro": record}


def exams_v_aggregate_acc(results):
    """Accuracy over all docs, in percent."""
    return 100.0 * sum(r["correct"] for r in results) / len(results)


def exams_v_aggregate_macro(results):
    """Mean of the per-language accuracies, in percent."""
    by_lang = defaultdict(list)
    for r in results:
        by_lang[r["language"]].append(r["correct"])
    return 100.0 * sum(sum(v) / len(v) for v in by_lang.values()) / len(by_lang)
