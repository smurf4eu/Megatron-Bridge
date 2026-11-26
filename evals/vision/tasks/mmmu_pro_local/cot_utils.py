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

"""Scoring for the MMMU-Pro chain-of-thought tasks (``mmmu_pro_{standard,vision}_cot_local``).

Upstream ``mmmu_pro_process_results`` parses a letter only when the doc has both ``question`` and ``options``.
Vision docs have no ``question`` (it is rendered in the image), so upstream compares the whole reasoning chain to
the gold letter and ``mmmu_pro_vision_cot`` scores 0.0 for every model. Here the letter is read from the reply's
committed ``Answer: X`` line with the chain-of-thought extractor shared with the ``cotab_*`` tasks
(``cot_ab/utils.py: extract_option_letter``), for both configs. A reply that commits to nothing scores wrong; there
is no ``random.choice`` fallback.

Each doc also reports the stock MMMU parser's letter (``mmmu_acc_upstream``, which does fall back to
``random.choice``), whether the reply explicitly committed to an answer, and its length.
"""

from __future__ import annotations

import ast
import importlib.util
import os


def _load_cotab():
    """Import ``cot_ab/utils.py`` by path, under a name that cannot collide with this directory's ``utils``."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "cot_ab", "utils.py")
    spec = importlib.util.spec_from_file_location("cotab_shared_utils", os.path.normpath(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_COTAB = _load_cotab()
extract_option_letter = _COTAB.extract_option_letter
agg_commit_rate = _COTAB.agg_commit_rate
agg_median_chars = _COTAB.agg_median_chars

TEN_LETTERS = [chr(ord("A") + i) for i in range(10)]


def mmmu_pro_cot_local_process_results(doc, results) -> dict:
    """Score one MMMU-Pro CoT reply (standard or vision) from its committed ``Answer: X`` line.

    Args:
        doc: the MMMU-Pro doc (``options`` is a stringified list; vision docs have no ``question``).
        results: one-element list with the model's reply.

    Returns:
        ``mmmu_acc`` / ``mmmu_acc_upstream`` records for upstream's aggregation (CoT extractor vs stock MMMU
        parser) and one record for the commit-rate and median-length metrics.
    """
    from lmms_eval.tasks.mmmu_pro.utils import get_multi_choice_info, parse_multi_choice_response

    text = str(results[0]) if results else ""
    options = ast.literal_eval(doc["options"]) if doc.get("options") else []
    if options:
        index2ans, all_choices = get_multi_choice_info(options)
    else:
        index2ans, all_choices = {}, TEN_LETTERS
    letter, tier = extract_option_letter(text, all_choices)
    upstream = parse_multi_choice_response(text, all_choices, index2ans) if index2ans else ""

    base = {"id": doc["id"], "subject": doc["subject"], "answer": doc["answer"]}
    rec = _COTAB._record(
        gold=doc["answer"],
        pred=letter,
        pred_upstream=upstream,
        tier=tier,
        correct=bool(letter) and letter == doc["answer"],
        correct_upstream=bool(upstream) and upstream == doc["answer"],
        text=text,
    )
    return {
        "mmmu_acc": {**base, "parsed_pred": letter},
        "mmmu_acc_upstream": {**base, "parsed_pred": upstream},
        "cot_commit_rate": rec,
        "cot_median_chars": rec,
    }
