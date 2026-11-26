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

"""MathVista testmini with rule-based answer extraction (no LLM judge).

Upstream ``mathvista_testmini_*`` sends every response that is not a bare choice/number to GPT for answer extraction,
and ``quick_extract`` only adds one regex before still falling back to GPT. Here the GPT step is replaced by
deterministic rules; prompt, answer normalization and scoring are upstream's. Scores can sit slightly below
GPT-extracted numbers on verbose answers.
"""

import os
import re


# Upstream mathvista_evals builds its judge client at import time and needs a key to exist. No request is ever sent:
# RuleMathVistaEvaluator never calls get_chat_response.
os.environ.setdefault("OPENAI_API_KEY", "unused-rule-based-extraction")

from lmms_eval.tasks.mathvista.mathvista_evals import MathVistaEvaluator  # noqa: E402
from lmms_eval.tasks.mathvista.utils import (  # noqa: E402, F401  (re-exported for the yaml)
    mathvista_aggregate_results,
    mathvista_doc_to_text,
    mathvista_doc_to_visual,
)


NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


class RuleMathVistaEvaluator(MathVistaEvaluator):
    """MathVistaEvaluator whose answer extraction never calls an LLM."""

    def get_chat_response(self, *args, **kwargs):
        raise RuntimeError("mathvista_testmini_rule must not call an LLM")

    def extract_answer(self, response, problem, quick_extract=False):
        """Upstream shortcuts first (exact choice, bare int/float, 'The answer is "X".'), then rules."""
        if not response:
            return ""
        question_type, answer_type = problem["question_type"], problem["answer_type"]
        choices = problem.get("choices") or []
        text = response.strip()

        if question_type == "multi_choice" and text in choices:
            return text
        if answer_type == "integer" and re.fullmatch(r"-?\d+", text):
            return text
        if answer_type == "float" and re.fullmatch(r"-?\d+(?:\.\d+)?", text):
            return str(float(text))
        quoted = re.search(r'The answer is "(.*)"\.', text)
        if quoted:
            return quoted.group(1)

        if question_type == "multi_choice":
            options = "".join(chr(ord("A") + i) for i in range(len(choices)))
            # the format prompt asks for the option letter "at the end": take the last standalone option letter
            letters = re.findall(rf"(?<![A-Za-z])\(?([{options}])\)?(?![A-Za-z])", text) if options else []
            if letters:
                return letters[-1]
            # otherwise hand the text to upstream normalization, which picks the closest choice
            return text

        if answer_type == "list":
            lists = re.findall(r"\[[^\[\]]*\]", text)
            return lists[-1] if lists else ""

        # integer / float: last number in the response (thousands separators removed)
        numbers = NUMBER.findall(text.replace(",", ""))
        return numbers[-1] if numbers else ""


mathvista_rule_evaluator = RuleMathVistaEvaluator()


def mathvista_rule_process_results(doc, results):
    """Score one response with rule-based extraction; same record format as upstream for the aggregation."""
    prediction = results[0].strip()
    problem = {
        "question_type": doc["question_type"],
        "answer_type": doc["answer_type"],
        "query": doc["query"],
        "choices": doc["choices"],
        "answer": doc["answer"] if "answer" in doc else None,
        # MathVista stores precision as a float (e.g. 1.0); round() needs an int, otherwise upstream normalization
        # swallows the TypeError and every float answer scores as wrong.
        "precision": int(doc["precision"]) if doc.get("precision") is not None else 0,
    }
    extraction = mathvista_rule_evaluator.extract_answer(prediction, problem)
    normalized = mathvista_rule_evaluator.normalize_extracted_answer(
        extraction, problem["choices"], problem["question_type"], problem["answer_type"], problem["precision"]
    )
    true_false = (
        mathvista_rule_evaluator.safe_equal(normalized, problem["answer"]) if problem["answer"] is not None else False
    )
    result = {
        "question_id": doc["pid"],
        "query": doc["query"],
        "choices": doc["choices"],
        "answer": problem["answer"],
        "extraction": extraction,
        "prediction": normalized,
        "true_false": true_false,
        "question_type": doc["question_type"],
        "answer_type": doc["answer_type"],
        "precision": problem["precision"],
        "metadata": doc["metadata"],
    }
    return {"mathvista_rule_accuracy": result}
