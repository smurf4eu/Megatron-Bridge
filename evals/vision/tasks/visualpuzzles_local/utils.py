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

"""VisualPuzzles (direct) with a real generation budget.

Upstream caps ``generation_kwargs.max_new_tokens`` at 4096. Full run (job 2094381) on Qwen3-VL-2B-Instruct showed
387/1168 (33%) of responses truncated exactly at that ceiling (verified with the real tokenizer), with truncated
docs scoring 26.4% vs 32.8% for non-truncated ones -- same signature as the MMMU/MathVision/VisuLogic budget bug
already fixed this session, just never applied here since this task has no ``_local`` override.

Prompt, image loading, answer parsing and aggregation are upstream's, unchanged. (Upstream's ``parse_response``
always returns a letter -- its last fallback is ``random.choice(all_choices)`` when no pattern matches, the same
random-guess-on-parse-failure shape as the shared MMMU parser found earlier this session. Known, shared with
every user of this task, not something to diverge from here.)
"""

from lmms_eval.tasks.VisualPuzzles.utils import (  # noqa: F401  (referenced from the yaml)
    VisualPuzzles_doc_to_text,
    VisualPuzzles_doc_to_visual,
    VisualPuzzles_process_result,
)
