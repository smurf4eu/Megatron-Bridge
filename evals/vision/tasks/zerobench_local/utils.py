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

"""ZeroBench with a real generation budget.

Upstream pins ``max_new_tokens: 128``, which the vLLM backend raises to its 4096 floor (see
``run_lmms_eval.sh``) -- still short for this benchmark. ZeroBench is built to be near-unsolvable: the main
split is ~0% for frontier models and the published 13.2 we track is the *subquestions* split. Every item is a
long multi-step visual deduction, so a budget that truncates the reasoning measures truncation, not the model.
16384 matches the ceiling used for the other reasoning tasks (MMMU, MathVision, VisuLogic, VisualPuzzles).

Scoring is upstream's and genuinely rule-based (normalized exact match with a decimal comparison, zero
judge/openai references in the task). Prompt, image loading and aggregation are unchanged.
"""

from lmms_eval.tasks.zerobench.utils import (  # noqa: F401  (referenced from the yaml)
    zerobench_aggregate_results,
    zerobench_doc_to_text,
    zerobench_doc_to_visual,
    zerobench_process_results,
)
