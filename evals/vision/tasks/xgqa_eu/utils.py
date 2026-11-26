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

"""xGQA (floschne/xgqa): GQA test-dev-balanced questions translated into other languages, gold answers kept in English.

Prompt = lmms-eval's GQA prompt with the answer language made explicit ("... single word or phrase in English."),
so a German/Portuguese question is scored on understanding it, not on whether the model happens to reply in English
(owner's decision, 2026-10-30). Scorer = GQA's exact match after normalising case, punctuation, articles and
surrounding whitespace.
"""

import io
import re
import string

from PIL import Image


POST_PROMPT = "\nAnswer the question using a single word or phrase in English."
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)


def xgqa_doc_to_visual(doc):
    """The embedded image (parquet struct {bytes, path})."""
    image = doc["image"]
    if isinstance(image, Image.Image):  # the parquet builder decodes the column when the file carries HF features
        return [image.convert("RGB")]
    data = image["bytes"] if isinstance(image, dict) else image
    return [Image.open(io.BytesIO(data)).convert("RGB")]


def xgqa_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    """Question followed by the English-answer instruction."""
    return f"{doc['question']}{POST_PROMPT}"


def normalize(text: str) -> str:
    """Lower-case, drop punctuation and English articles, collapse whitespace."""
    text = str(text).lower().translate(_PUNCT)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def xgqa_process_results(doc, results):
    """1.0 when the normalised response equals the normalised gold answer."""
    pred = results[0] if results else ""
    return {
        "xgqa_acc": {
            "score": float(normalize(pred) == normalize(doc["answer"])),
            "answer": doc["answer"],
            "pred": pred,
        }
    }


def xgqa_aggregate(results):
    """Accuracy in percent."""
    return 100.0 * sum(r["score"] for r in results) / max(len(results), 1)
