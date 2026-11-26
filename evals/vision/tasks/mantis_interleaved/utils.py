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

import logging
import re
from typing import List


eval_logger = logging.getLogger("lmms-eval")


def mantis_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    question_type, question, option = (
        doc["question_type"],
        doc["question"],
        doc["options"],
    )
    post_prompt = lmms_eval_specific_kwargs["post_prompt"]
    pre_prompt = lmms_eval_specific_kwargs["pre_prompt"]
    if question_type == "short-answer":
        option = ""
        final_question = f'Given the images, answer the following short answer vqa question:\nQ: {question}\nYou can first give your analysis, and then give your final answer as "Final Answer:"'
    if question_type == "multi-choice":
        final_question = f"{question}\nAnswer with the option's letter from the given choices directly."

    return f"{pre_prompt}{final_question}{option}{post_prompt}"


def mantis_doc_to_visual(doc):
    image_list = [image.convert("RGB") for image in doc["images"]]
    return image_list


def mantis_doc_to_target(doc):
    return doc["answer"]


def parse_multi_choice_response(response):
    option_letter_regex = re.compile(r"^\s*([A-Z])\.")
    match = option_letter_regex.match(response)
    if match:
        filtered_resps = match.group(1)
    else:
        filtered_resps = response
    return filtered_resps


def parse_answer(raw_answer):
    if "final answer:" in raw_answer.lower():
        answer = raw_answer[raw_answer.lower().index("final answer:") + len("final answer:") :].strip()
    elif "the answer is" in raw_answer.lower():
        answer = raw_answer[raw_answer.lower().index("the answer is") + len("the answer is") :].strip()
    elif "answer:" in raw_answer.lower():
        answer = raw_answer[raw_answer.lower().index("answer:") + len("answer:") :].strip()
    else:
        answer = raw_answer
    return answer


def get_option(final_answer):
    if re.match(r"Answer: [A-Z]", final_answer):
        return final_answer[8]
    for s in final_answer:
        if s.isalpha():
            return s.upper()
    return None


def get_prediction(question_type: str, raw_answer: str, ref_answer: str, options: List[str]):
    answer = parse_answer(raw_answer)
    ref_answer = ref_answer.strip("()\n ")  # important for some datasets
    if question_type == "multi-choice":
        if not len(ref_answer) == 1:
            for c in ref_answer:
                if c.isalpha():
                    ref_answer = c
                    break
        assert len(ref_answer) == 1, f"Ref answer is not a single character: {ref_answer}"

        selected_option = get_option(answer)
        if selected_option and (ord(selected_option) - ord("A") < len(options)):
            correct = selected_option == ref_answer.upper()
            parsed_answer = selected_option
        else:
            ref_option_idx = ord(ref_answer.upper()) - ord("A")
            if ref_option_idx >= len(options):
                correct = False
                parsed_answer = raw_answer
            else:
                ref_raw_answer = options[ref_option_idx]
                if ref_raw_answer.startswith(ref_answer + "."):
                    correct = raw_answer.strip() == ref_raw_answer[len(ref_answer + ".") :].strip()
                elif ref_raw_answer.startswith(ref_answer + ":"):
                    correct = raw_answer.strip() == ref_raw_answer[len(ref_answer + ":") :].strip()
                elif ref_raw_answer.startswith("(" + ref_answer + ")"):
                    correct = raw_answer.strip() == ref_raw_answer[len(ref_answer) + 2 :].strip()
                else:
                    correct = raw_answer.strip() == ref_raw_answer.strip()
            parsed_answer = raw_answer
    elif question_type == "short-answer":
        correct = ref_answer.lower() == answer.lower()
        parsed_answer = answer

    return {
        "raw_answer": raw_answer,
        "parsed_answer": parsed_answer,
        "correct": correct,
    }


def mantis_process_results(doc, results):
    pred = results[0]
    question_type, answer, options = doc["question_type"], doc["answer"], doc["options"]

    parsed_pred = get_prediction(question_type, pred, answer, options)
    data_dict = {
        "question_id": doc["id"],
        "pred_answer": parsed_pred["parsed_answer"],
        "answer": doc["answer"],
        "correct": parsed_pred["correct"],
    }

    letter = _letter_robust_prediction(question_type, pred, answer, options)
    letter_dict = dict(data_dict, pred_answer=letter["parsed_answer"], correct=letter["correct"])
    return {"mantis_score": data_dict, "mantis_score_letter": letter_dict}


# Upstream get_option() takes the FIRST alphabetic character of the response, so a response such as
# "The correct answer is (C) Three." parses as "T" and scores wrong whatever the letter. On Qwen3-VL-2B that hit
# 61/202 multiple-choice responses (30%), most of them correct. mantis_score_letter keeps upstream's scoring for
# short-answer questions and for anything it can parse, and only adds explicit letter patterns for MC.
_ANSWER_IS = re.compile(r"answer(?:\s+is)?\s*[:：]?\s*\(?([A-Z])\)?(?![A-Za-z])", re.IGNORECASE)
_LEADING = re.compile(r"^\s*\(?([A-Z])\)?(?:[\.\):,\s]|$)")
_PAREN = re.compile(r"\(([A-Z])\)")


def _letter_robust_prediction(question_type, raw_answer, ref_answer, options):
    base = get_prediction(question_type, raw_answer, ref_answer, options)
    if question_type != "multi-choice":
        return base
    ref = ref_answer.strip("()\n ")
    ref = next((c for c in ref if c.isalpha()), ref).upper()
    n = len(options)
    for pattern, pick in ((_ANSWER_IS, -1), (_LEADING, 0), (_PAREN, -1)):
        found = (
            [m.group(1).upper() for m in pattern.finditer(raw_answer)]
            if pattern is not _LEADING
            else ([pattern.match(raw_answer).group(1).upper()] if pattern.match(raw_answer) else [])
        )
        found = [f for f in found if ord(f) - ord("A") < n]
        if found:
            letter = found[pick]
            return {"raw_answer": raw_answer, "parsed_answer": letter, "correct": letter == ref}
    return base


def eval_multi_choice(gold_i, pred_i):
    correct = False
    if isinstance(gold_i, list):
        for answer in gold_i:
            if answer == pred_i:
                correct = True
                break
    else:
        if gold_i == pred_i:
            correct = True
    return correct


def mantis_aggregation(results):
    score = 0
    for result in results:
        if result["correct"]:
            score += 1
    avg_score = score / len(results)

    return avg_score


IMAGE_MARKER = "<image>"


def mantis_doc_to_messages(doc, lmms_eval_specific_kwargs=None):
    """Mantis with each image at its ``<image>`` marker, as in ``muirbench_interleaved``.

    ``mantis_local`` puts every image first and leaves the literal ``<image>`` markers in the text. For EuroLLM
    that text is its image-placeholder token (id 128000), so the prompt carries surplus, never-trained placeholder
    tokens that derailed EuroLLM-Quokka iter 7000. 212/217 test rows have one marker per image and are interleaved;
    the other 5 (3 without markers, 2 with a marker/image count mismatch) keep the mantis_local layout, images
    first, with the stray markers removed so no placeholder token reaches the model.
    """
    text = mantis_doc_to_text(doc, lmms_eval_specific_kwargs)
    images = mantis_doc_to_visual(doc)
    pieces = text.split(IMAGE_MARKER)
    content = []
    if len(pieces) - 1 == len(images):
        for i, piece in enumerate(pieces):
            if piece:
                content.append({"type": "text", "text": piece})
            if i < len(images):
                content.append({"type": "image", "url": images[i]})
    else:
        content = [{"type": "image", "url": image} for image in images]
        content.append({"type": "text", "text": " ".join(p.strip() for p in pieces if p.strip())})
    return [{"role": "user", "content": content}]
