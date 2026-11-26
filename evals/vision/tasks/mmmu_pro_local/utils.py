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

"""MMMU-Pro (vision) with the option letter actually parsed.

Upstream ``mmmu_pro_process_results`` parses a letter only when the doc has both ``question`` and ``options``. Vision
docs render the question inside the image and have no ``question`` field, so the whole response is compared to the
gold letter and every sample scores 0 for any model. Here the official MMMU parser runs whenever ``options`` exist.
Prompt, image loading and aggregation are upstream's.
"""

import ast

from lmms_eval.tasks.mmmu_pro.utils import (  # noqa: F401  (referenced from the yaml)
    get_multi_choice_info,
    mmmu_pro_aggregate_results,
    mmmu_pro_doc_to_text,
    mmmu_pro_doc_to_visual,
    parse_multi_choice_response,
)


def mmmu_pro_local_process_results(doc, results):
    """Parse the option letter from the response whenever the doc lists options (standard and vision)."""
    pred = results[0]
    if "options" in doc:
        index2ans, all_choices = get_multi_choice_info(ast.literal_eval(doc["options"]))
        parsed_pred = parse_multi_choice_response(pred, all_choices, index2ans)
    else:
        parsed_pred = pred
    return {
        "mmmu_acc": {"id": doc["id"], "subject": doc["subject"], "answer": doc["answer"], "parsed_pred": parsed_pred}
    }
