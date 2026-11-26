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

"""MMMU (val) with a real generation budget.

Upstream's ``_default_template_yaml`` caps ``max_new_tokens`` at 128 -- far too short for an instruct model that
reasons before answering. Same bug class as ``mmmu_pro_local`` and ``mathvision_local``/``visulogic_local``: a full
run (job 2094381) showed roughly half of Qwen3-VL-2B-Instruct's responses were long, verbose chains of thought (up
to full-length repetition loops) that never reached a clean answer letter, dragging the score down without saying
anything about the model's actual multiple-choice/open-ended accuracy. Prompt, image loading, parsing and
aggregation are upstream's, unchanged.
"""

from lmms_eval.tasks.mmmu.utils import (  # noqa: F401  (referenced from the yaml)
    mmmu_aggregate_results,
    mmmu_doc_to_messages,
    mmmu_doc_to_text,
    mmmu_doc_to_visual,
    mmmu_process_results,
)
