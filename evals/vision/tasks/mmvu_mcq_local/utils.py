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

"""MMVU restricted to its multiple-choice half, which is the only part with a genuine rule-based score.

MMVU mixes two question types. The multiple-choice half is scored by letter extraction, entirely locally. The
open-ended half routes through ``VerificationPipeline`` with an ``OpenAIVerifier``; with no API key that
verifier cannot run, and the failure is **silent** -- it falls back to a cruder string comparison instead of
erroring. The result is a number that looks like a complete MMVU score but is systematically pessimistic on
roughly a third of the set, with nothing in the output saying so. That is worse than a missing score, and it
is also a judge-based metric, which this suite avoids.

``process_docs`` therefore keeps only ``question_type == "multiple-choice"`` (625 of 1000 docs), so every
scored document takes the local letter-extraction path and no verifier is ever constructed. The reported
number is MMVU-MCQ and is NOT comparable to a published full-MMVU figure -- the sheet records it as such.

Prompt, video loading, answer parsing and aggregation are upstream's, unchanged.
"""

from lmms_eval.tasks.mmvu.utils import (  # noqa: F401  (referenced from the yaml)
    mmvu_aggregate_results_val,
    mmvu_doc_to_text,
    mmvu_doc_to_visual_val,
    mmvu_process_results,
)


def filter_multiple_choice(dataset):
    """Keep only multiple-choice documents, the subset with a judge-free scoring path."""
    kept = dataset.filter(lambda doc: doc.get("question_type") == "multiple-choice")
    print(f"[mmvu_mcq_local] kept {len(kept)}/{len(dataset)} multiple-choice docs", flush=True)
    return kept
