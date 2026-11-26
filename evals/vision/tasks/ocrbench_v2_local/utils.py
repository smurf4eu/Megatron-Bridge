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

"""OCRBench v2 with a real generation budget.

Upstream caps ``generation_kwargs.max_new_tokens`` at 128, which is far too low for most of this benchmark:
of the 10,000 docs, roughly 2,600 are long-output types -- full-page OCR (400), document parsing (700),
table parsing (700, HTML markup), chart parsing (400) and text spotting/grounding (400). At 128 tokens those
score near zero regardless of model quality, the same budget bug already found and fixed this session for
MMMU, MathVision, VisuLogic and VisualPuzzles.

8192 (not upstream's 128, nor the 4096 the other long-output document tasks use) because table parsing emits
HTML markup for a whole table, which is the single longest output class here and the one most likely to be
silently cut mid-structure -- a truncated table scores 0 on TEDS even when the content was right.

Scoring stays greedy (``temperature: 0``, upstream's setting, also what ``cc_ocr`` and ``omnidocbench`` pin).
Unlike the reasoning benchmarks, where the Qwen3-VL card's sampling recipe helped, OCR is verbatim
transcription: ``presence_penalty``/``top_k`` sampling actively hurts copying text exactly, which is what
every metric here (edit distance, TEDS, BLEU/METEOR, F1) measures.

Prompt, image loading, answer parsing and all aggregation are upstream's, unchanged. The task reports
``ocrbench_v2_accuracy_en`` and ``_cn`` separately, so one run fills both BENCHMARKS.md rows.
"""

# ---------------------------------------------------------------------------
# Scoring fix: NLTK's edit_distance refuses long inputs, which the raised token
# budget above now produces.
#
# `page_ocr_metric.py:33` calls `nltk.edit_distance(pred, gt)` with no length guard. NLTK caps inputs at
# MAX_DISTANCE_INPUT_LEN = 2000 and raises `ValueError: edit_distance: input length 10945 exceeds
# MAX_DISTANCE_INPUT_LEN (2000)`. With max_new_tokens at 8192 the model emits ~11k-character full-page
# transcriptions, so this kills the whole run at scoring time, after all 10,000 generations are done
# (job 2148875, at doc 5122/10000). It is an upstream robustness gap: any model verbose enough trips it.
#
# NLTK's own message says the cap guards against "two untrusted strings" and should be raised for longer
# trusted ones. Ours are trusted (our model's output vs the benchmark's ground truth), so lifting it changes
# no score. Rather than raise the cap and keep NLTK's pure-Python O(n*m) loop -- minutes per document at this
# length -- the default case is delegated to the `Levenshtein` C extension, which lmms-eval already depends on
# (`ocrbench_v2/TEDS_metric.py` imports it).
#
# Verified equivalent, not assumed: identical results on 160 random string pairs up to 1500 chars, and the
# 10945x9000 case that broke the run computes in 0.003s. Non-default arguments (substitution_cost != 1 or
# transpositions=True) are handed back to NLTK, since Levenshtein.distance implements only the default metric.
# ---------------------------------------------------------------------------
import Levenshtein  # noqa: E402
import nltk  # noqa: E402
from lmms_eval.tasks.ocrbench_v2.utils import (  # noqa: F401  (referenced from the yaml)
    ocrbench_v2_aggregate_accuracy,
    ocrbench_v2_aggregate_accuracy_cn,
    ocrbench_v2_aggregate_accuracy_en,
    ocrbench_v2_doc_to_target,
    ocrbench_v2_doc_to_text,
    ocrbench_v2_doc_to_visual,
    ocrbench_v2_process_results,
)


_nltk_edit_distance = nltk.edit_distance


def _fast_edit_distance(s1, s2, substitution_cost=1, transpositions=False):
    """nltk.edit_distance with the C backend for the default metric; identical values, no length cap."""
    if substitution_cost == 1 and not transpositions:
        return Levenshtein.distance(s1, s2)
    return _nltk_edit_distance(s1, s2, substitution_cost=substitution_cost, transpositions=transpositions)


nltk.edit_distance = _fast_edit_distance


# ---------------------------------------------------------------------------
# English-only variant (`ocrbench_v2_en_local`, 2026-11-08). The dashboard scores English and the EU languages
# only, so the 2,600 Chinese docs (26%, many of them long full-page OCR / parsing outputs) are pure cost. Upstream's
# `ocrbench_v2_accuracy_en` is the item-weighted mean over the English buckets alone, so dropping the Chinese docs
# leaves it bit-identical: same prompts, generations and per-doc scores for the 7,400 English docs.
# ---------------------------------------------------------------------------
def ocrbench_v2_process_docs_en(dataset):
    """Keep the 7,400 English docs (``type`` ends in " en"); filters on the type column without decoding images."""
    return dataset.filter(lambda kind: kind.endswith(" en"), input_columns=["type"])
