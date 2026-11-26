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

"""MathVerse (testmini) with rule-based (exact-match) scoring instead of a GPT judge.

Upstream ``mathverse_process_results`` hardcodes ``quick_match=False``, so every sample always goes through
``MathVerseEvaluator.score_answer``'s GPT judge path -- there is no way to select the evaluator's own
``quick_match=True`` branch from the yaml. That branch is plain ``model_response == answer`` string equality
(``lmms_eval/tasks/mathverse/mathverse_evals.py``); replicated directly here rather than importing
``MathVerseEvaluator``, whose ``__init__`` unconditionally builds an OpenAI client (crashes without
``OPENAI_API_KEY`` set, even though quick_match never calls it -- hit live on a real cluster job).

Expect this to sit below GPT-extracted numbers -- MathVerse's free-form answers (not just MCQ) make exact string
equality stricter than a judge that accepts equivalent phrasings/forms.
"""

from lmms_eval.tasks.mathverse.utils import (  # noqa: F401  (referenced from the yaml)
    mathverse_aggregate_results_eval,
    mathverse_doc_to_text,
    mathverse_doc_to_visual,
)


def mathverse_local_process_results(doc, results):
    """Same shape as upstream's mathverse_process_results, scored with quick_match (no judge, no API client)."""
    prediction = results[0].strip()
    answer = doc.get("answer")
    judge_result = 1 if answer is not None and prediction == answer else 0
    return {"gpt_eval_score": judge_result}
