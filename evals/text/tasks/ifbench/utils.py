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

"""IFBench (allenai/IFBench_test) as an lm-evaluation-harness task.

Same row schema as IFEval (key, prompt, instruction_id_list, kwargs), so this mirrors lm-eval's ifeval task, but
scores with IFBench's own checkers (`ifbench` package from github.com/allenai/IFBench, installed editable in the
text env). Strict/loose logic follows IFBench's evaluation_lib.py: kwargs with value None are dropped (not merely
falsy ones, which is what lm-eval's IFEval does), and loose scoring reuses the filtered kwargs.

`ifbench.instructions_util` calls nltk.download() at import time; compute nodes are offline, so NLTK data must be
pre-fetched into $NLTK_DATA on the login node (see evals/common/env/).
"""

import dataclasses
from typing import Dict, Optional, Union

from ifbench import instructions_registry


@dataclasses.dataclass
class InputExample:
    key: int
    instruction_id_list: list[str]
    prompt: str
    kwargs: list[Dict[str, Optional[Union[str, int]]]]


def _build_instructions(inp: InputExample):
    instructions = []
    for index, instruction_id in enumerate(inp.instruction_id_list):
        instruction = instructions_registry.INSTRUCTION_DICT[instruction_id](instruction_id)
        kwargs = {k: v for k, v in inp.kwargs[index].items() if v is not None}
        instruction.build_description(**kwargs)
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt=inp.prompt)
        instructions.append(instruction)
    return instructions


def _follows_strict(instructions, response: str) -> list[bool]:
    return [bool(response and response.strip() and ins.check_following(response)) for ins in instructions]


def _follows_loose(instructions, response: str) -> list[bool]:
    lines = response.split("\n")
    remove_first = "\n".join(lines[1:]).strip()
    remove_last = "\n".join(lines[:-1]).strip()
    remove_both = "\n".join(lines[1:-1]).strip()
    candidates = [
        response,
        response.replace("*", ""),
        remove_first,
        remove_last,
        remove_both,
        remove_first.replace("*", ""),
        remove_last.replace("*", ""),
        remove_both.replace("*", ""),
    ]
    return [any(r.strip() and ins.check_following(r) for r in candidates) for ins in instructions]


def process_results(doc, results):
    inp = InputExample(
        key=doc["key"], instruction_id_list=doc["instruction_id_list"], prompt=doc["prompt"], kwargs=doc["kwargs"]
    )
    response = results[0]
    strict = _follows_strict(_build_instructions(inp), response)
    loose = _follows_loose(_build_instructions(inp), response)
    return {
        "prompt_level_strict_acc": all(strict),
        "inst_level_strict_acc": strict,
        "prompt_level_loose_acc": all(loose),
        "inst_level_loose_acc": loose,
    }


def agg_inst_level_acc(items):
    flat = [item for sublist in items for item in sublist]
    return sum(flat) / len(flat)
