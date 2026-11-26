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

"""CVQA (afaji/cvqa), EU official languages: culturally specific VQA asked in the local language, 4 options.

Subsets kept by LANGUAGE (dashboard convention): Bulgarian, Irish, Romanian, Spanish (Spain + 6 Latin-American
countries) and Portuguese (Brazil); 3,341 questions. Prompt: the in-language question and options with an English
letter instruction (as MMStar); score: the option letter, read from the start of the reply or the first standalone
letter. The dashboard score is the macro mean over the 5 languages; per-subset accuracies are logged.
Partly contaminated: 24-41 of these questions use an image that is also in CulturalGround (SFT mixture) -- see
SOURCE.txt; kept in full (owner's decision 2026-10-30) and flagged.
"""

import io
import re
from collections import defaultdict

from PIL import Image


EU_LANGUAGES = ("Bulgarian", "Irish", "Romanian", "Spanish", "Portuguese")
LETTERS = "ABCD"
_STANDALONE = re.compile(r"\b([A-D])\b")


def _language(doc) -> str:
    return next((lang for lang in EU_LANGUAGES if lang in str(doc["Subset"])), "")


def cvqa_eu_process_docs(dataset):
    """Keep the EU-language subsets."""
    return dataset.filter(lambda doc: bool(_language(doc)))


def cvqa_doc_to_visual(doc):
    image = doc["image"]
    if isinstance(image, Image.Image):  # the parquet builder decodes the column when the file carries HF features
        return [image.convert("RGB")]
    data = image["bytes"] if isinstance(image, dict) else image
    return [Image.open(io.BytesIO(data)).convert("RGB")]


def cvqa_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    options = "\n".join(f"{LETTERS[i]}. {option}" for i, option in enumerate(doc["Options"]))
    return f"{doc['Question']}\n{options}\nAnswer with the option's letter from the given choices directly."


def extract_letter(response: str):
    """The option letter: a reply starting with A-D (e.g. 'B', 'B.', 'B) ...'), else the first standalone A-D."""
    text = str(response).strip()
    if text[:1].upper() in LETTERS and (len(text) == 1 or not text[1].isalpha()):
        return text[0].upper()
    match = _STANDALONE.search(text)
    return match.group(1) if match else None


def cvqa_process_results(doc, results):
    pred = extract_letter(results[0] if results else "")
    gold = LETTERS[int(doc["Label"])]
    return {
        "cvqa_eu_acc": {
            "lang": _language(doc),
            "subset": str(doc["Subset"]),
            "score": float(pred == gold),
            "pred": pred,
            "gold": gold,
        }
    }


def cvqa_eu_aggregate(results):
    """Macro mean over the EU languages present, in percent (micro would let Spanish's 7 countries dominate)."""
    by_lang = defaultdict(list)
    for r in results:
        by_lang[r["lang"]].append(r["score"])
    return 100.0 * sum(sum(v) / len(v) for v in by_lang.values()) / max(len(by_lang), 1)
