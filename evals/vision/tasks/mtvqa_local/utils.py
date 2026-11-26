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

r"""MTVQA, made loadable, with an EU-only score alongside the full one.

**Upstream cannot load this task at all.** `mtvqa_process_docs` flattens 2116 images into 6778 rows by
repeating each image once per QA pair, then calls `datasets.Dataset.from_list(...)`. That materialises every
duplicated image in one Arrow chunk and blows the 2GB per-chunk offset limit:
`ArrowInvalid: offset overflow while concatenating arrays`. It is not a schema problem -- passing an explicit
`features=` map fails identically (verified). `Dataset.from_generator(..., writer_batch_size=50)` writes
incrementally instead of concatenating one oversized chunk, which builds all 6778 rows fine.

**EU reporting.** MTVQA covers AR/DE/FR/IT/JA/KR/RU/TH/VI; upstream's aggregate averages all nine. The project
reports multilingual results over EU official languages only, so `mtvqa_score_eu` averages just DE/FR/IT
(1048/886/884 = 2818 QA pairs). `mtvqa_score` keeps upstream's all-language average so the run also yields a
figure comparable to published numbers. Both come from one run; scoring per item is upstream's, unchanged.
"""

from collections import defaultdict
from typing import Any

import datasets
from lmms_eval.tasks.mtvqa.utils import (  # noqa: F401  (referenced from the yaml)
    _parse_qa_pairs,
    mtvqa_aggregate_results,
    mtvqa_doc_to_text,
    mtvqa_doc_to_visual,
)


EU_LANGS = {"DE", "FR", "IT"}

FEATURES = datasets.Features(
    {
        "question_id": datasets.Value("string"),
        "id": datasets.Value("string"),
        "category": datasets.Value("string"),
        "question": datasets.Value("string"),
        "answer": datasets.Value("string"),
        "image": datasets.Image(),
    }
)


def mtvqa_process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    """Flatten qa_pairs into one row per question, writing incrementally to dodge Arrow's 2GB chunk limit."""

    def rows():
        for idx, doc in enumerate(dataset):
            doc_dict = dict(doc)
            sample_id = str(doc_dict.get("id", "")).strip() or f"mtvqa_{idx}"
            category = str(doc_dict.get("lang", "")).strip() or "unknown"
            image = doc_dict.get("image")
            for qa_idx, qa in enumerate(_parse_qa_pairs(doc_dict.get("qa_pairs"))):
                yield {
                    "question_id": f"{sample_id}_{qa_idx}",
                    "id": sample_id,
                    "category": category,
                    "question": qa["question"],
                    "answer": qa["answer"],
                    "image": image,
                }

    return datasets.Dataset.from_generator(rows, features=FEATURES, writer_batch_size=50)


def mtvqa_process_results(doc: dict[str, Any], results: list[str]) -> dict[str, Any]:
    """Upstream's substring scoring, emitted under both the all-language and EU-only metric keys."""
    prediction = str(results[0]) if results else ""
    pred = prediction.strip().lower().replace(".", "")
    answer = str(doc["answer"]).strip().lower().replace(".", "")
    record = {"category": doc["category"], "score": 1.0 if answer in pred else 0.0}
    return {"mtvqa_score": record, "mtvqa_score_eu": record}


def mtvqa_aggregate_results_eu(results: list[dict[str, Any]]) -> float:
    """Mean over EU official languages only (DE/FR/IT); returns 0.0 if none are present."""
    per_lang = defaultdict(list)
    for r in results:
        if str(r.get("category", "")).upper() in EU_LANGS:
            per_lang[str(r["category"]).upper()].append(float(r.get("score", 0.0)))
    scores = [s for v in per_lang.values() for s in v]
    return (sum(scores) / len(scores)) * 100 if scores else 0.0
