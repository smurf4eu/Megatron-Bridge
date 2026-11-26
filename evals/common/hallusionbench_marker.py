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

"""Display-only HallusionBench companion that also reads an explicit final "Answer: yes/no" (user decision D8, 2026-11-22).

VLMEvalKit's rule extractor (``YOrN_Extraction``) returns Unknown when a reply contains both "yes" and "no", or
neither, and an Unknown scores wrong. Long Qwen3-VL replies often contain both words and still end with a clear
"Answer: **no**". For those Unknown items only, this reads the LAST ``answer ... yes|no`` marker in the reply;
every other item keeps its stored score. A marker followed by "or yes/no" ("Please answer yes or no") is an echo of
the instruction and is skipped. The counted dashboard score stays VLMEvalKit's.

Input is the run's ``*_HallusionBench_auxmatch.xlsx`` (one row per item: index, l2-category, answer, prediction,
extracted, score). The aggregate is VLMEvalKit's ``Hallusion_rating`` Overall Avg: the mean of aAcc (item accuracy),
fAcc (all items of one l2-category/set/figure right) and qAcc (all items of one l2-category/set/question right).
The stock score is recomputed from the stored per-item scores first, so the caller can require it to reproduce the
number VLMEvalKit wrote.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd


# A match followed by "or yes/no" is the model repeating the instruction ("we are to answer yes or no"), not an answer:
# excluded on the owner's decision (2026-11-22; 3 of 20 recovered replies were such echoes, one credited by luck).
MARKER = re.compile(r"answer\W{0,6}\*{0,2}\s*(yes|no)\b(?!\W{0,3}(?:or|/)\W{0,3}(?:yes|no)\b)", re.IGNORECASE)
_COLUMNS = ("index", "l2-category", "answer", "prediction", "extracted", "score")


def hallusion_avg(rows: Sequence[dict[str, Any]], scores: Sequence[bool]) -> float:
    """VLMEvalKit's HallusionBench Overall Avg, (aAcc + fAcc + qAcc) / 3, on a 0-100 scale."""
    fig: dict[str, list[bool]] = defaultdict(list)
    que: dict[str, list[bool]] = defaultdict(list)
    for row, ok in zip(rows, scores):
        parts = str(row["index"]).split("_")
        fig[f"{row['l2-category']}_{parts[3]}_{parts[4]}"].append(ok)
        que[f"{row['l2-category']}_{parts[3]}_{parts[5]}"].append(ok)
    a_acc = 100.0 * sum(scores) / len(scores)
    f_acc = 100.0 * sum(all(v) for v in fig.values()) / len(fig)
    q_acc = 100.0 * sum(all(v) for v in que.values()) / len(que)
    return (a_acc + f_acc + q_acc) / 3


def answer_marker(xlsx: Path) -> dict[str, Any] | None:
    """Stock and answer-marker HallusionBench Avg from one auxmatch file.

    Args:
        xlsx: A ``*_HallusionBench_auxmatch.xlsx`` written by VLMEvalKit.

    Returns:
        ``{"stored", "robust", "n", "unknown", "recovered", "changed"}``, where ``stored`` is the stock Avg
        recomputed from the per-item scores and ``robust`` the Avg with Unknown items read from their final
        answer marker; None when the file lacks a needed column or is empty.
    """
    frame = pd.read_excel(xlsx)
    if frame.empty or any(col not in frame.columns for col in _COLUMNS):
        return None
    rows = frame[list(_COLUMNS)].to_dict("records")
    stored = [bool(r["score"]) for r in rows]
    marked = list(stored)
    unknown = recovered = 0
    for i, row in enumerate(rows):
        if str(row["extracted"]).strip() != "Unknown":
            continue
        unknown += 1
        found = MARKER.findall(str(row["prediction"]))
        if found:
            recovered += 1
            marked[i] = found[-1].capitalize() == str(row["answer"]).strip()
    return {
        "stored": hallusion_avg(rows, stored),
        "robust": hallusion_avg(rows, marked),
        "n": len(rows),
        "unknown": unknown,
        "recovered": recovered,
        "changed": sum(a != b for a, b in zip(stored, marked)),
    }
