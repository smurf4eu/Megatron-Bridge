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

r"""MBPP instruct tasks with a code extractor that survives un-fenced output.

Upstream's ``extract_code_blocks`` (``lm_eval/tasks/mbpp/utils.py``) prepends a bare ``` to the response and
matches ```` ```(?:\w+)?\n?(.*?)\n?``` ````. The ``(?:\w+)?`` is meant to swallow a language tag, because the
task normally supplies a ``` ```python ``` generation prefix. Under ``--apply_chat_template`` that prefix is
not in the model's reply, so the regex eats the first WORD OF THE CODE instead: a response beginning
``def remove_Occ(s, c):`` is extracted as `` remove_Occ(s, c):``, which is not valid Python. Every test then
fails and the task reports pass_at_1 = 0 while the model's code was actually correct (job 2150584).

This extractor keeps upstream's behaviour whenever a real fenced block is present, and otherwise returns the
response unchanged rather than mangling it. Nothing else is modified -- same tests, same pass@1 computation.
"""

import re


FENCE = re.compile(r"```(?:[A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)


def extract_code_blocks(text: str) -> str:
    """Return the code the model wrote, whether or not it reopened the fence the prompt already opened.

    Both yamls put an OPEN ```` ```python ```` fence in the assistant turn (``gen_prefix``), so a well-formed reply
    is ``<code>\\n```<explanation...>``: it starts INSIDE a fence. Searching it for a fenced block pairs the
    reply's CLOSING fence with the next opening one and returns the explanation prose; with no explanation it
    finds no block and keeps the trailing ```` ``` ```` -- a syntax error. Either way pass@1 read 0.0-0.2 on
    every model (Qwen3-VL-2B, Qwen3-1.7B) while the code itself was correct. So: if the reply does not open its
    own fence, the code is everything before the first fence.
    """
    text = text or ""
    if not text.lstrip().startswith("```"):
        return text.split("```", 1)[0]
    match = FENCE.search(text)
    return match.group(1) if match else text


def build_predictions(resps: list[list[str]], docs: list[dict]) -> list[list[str]]:
    """Same shape as upstream's filter_fn, with the corrected extractor."""
    return [[extract_code_blocks(r) for r in resp] for resp in resps]


# Re-exported unchanged from upstream so the yamls' other !function references resolve against this module.
from lm_eval.tasks.mbpp.utils import (  # noqa: E402,F401
    list_fewshot_samples,
    pass_at_1,
)
