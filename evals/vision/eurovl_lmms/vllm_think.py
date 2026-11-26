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

"""``vllm_think``: lmms-eval's ``vllm`` chat backend for thinking-mode models, scored on the final answer only.

vLLM's offline ``LLM.chat`` returns the reasoning and the answer as one string (reasoning parsers only run in the
OpenAI server), and every task scorer would then read letters and numbers out of the reasoning. This backend keeps
the text after the last ``</think>`` as the response; a generation that never closes its reasoning (it hit the token
cap) yields an empty answer, which scores as wrong -- the honest outcome. The full generations are appended to
``$VLLM_THINK_RAW`` (one JSON line per request) when that variable is set, so length and truncation can be audited.
Thinking itself is switched on by the served model's chat template (a serving dir whose template opens ``<think>``).
"""

import dataclasses
import json
import os
import threading
from typing import List

from lmms_eval.models.chat.vllm import VLLM


THINK_END = "</think>"
_LOCK = threading.Lock()


def final_answer(text: str) -> str:
    """The response after the last ``</think>``; empty when the reasoning was never closed."""
    head, sep, tail = text.rpartition(THINK_END)
    return tail.strip() if sep else ""


class VLLMThink(VLLM):
    """``vllm`` with thinking output reduced to its final answer."""

    def generate_until(self, requests) -> List:
        results = super().generate_until(requests)
        raw_path = os.environ.get("VLLM_THINK_RAW")
        out = []
        for request, result in zip(requests, results):  # the parent keeps request order
            raw = result.text if hasattr(result, "text") else str(result)
            answer = final_answer(raw)
            if raw_path:
                _, _, _, doc_id, task, _ = request.arguments
                with _LOCK, open(raw_path, "a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "task": task,
                                "doc_id": doc_id,
                                "closed": THINK_END in raw,
                                "chars": len(raw),
                                "raw": raw,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            out.append(dataclasses.replace(result, text=answer) if hasattr(result, "text") else answer)
        return out
