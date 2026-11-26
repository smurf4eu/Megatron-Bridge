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

"""RefCOCO / RefCOCO+ / RefCOCOg referring-expression grounding in EuroVL's box format.

Upstream lmms-eval asks for normalized 0-1 floats in square brackets and parses only that. EuroVL (like Qwen-VL) is
trained to answer ``<|object_ref_start|>X<|object_ref_end|><|box_start|>(x1,y1),(x2,y2)<|box_end|>`` with 0-1000
coordinates, so the upstream prompt and parser would score near zero for reasons unrelated to grounding.

Here:
  * the prompt follows the training data ("Where is {expression}? Give its bounding box."),
  * the parser accepts box tokens / "(x1,y1),(x2,y2)", JSON ``bbox_2d`` and ``[x1, y1, x2, y2]``,
  * coordinates are read as 0-1000, unless all four values are <= 1 (then already normalized). One rule, applied
    before scoring; never "try several scales and keep the best".
Dataset preprocessing (bbox -> normalized xyxy, one row per expression) and the IoU / ACC@t aggregations are
upstream's, imported unchanged.
"""

import json
import re

from lmms_eval.tasks.refcoco.utils_rec import (  # noqa: F401  (referenced from the yaml)
    COCO_REC_METRICS,
    refcoco_bbox_rec_acc01,
    refcoco_bbox_rec_acc03,
    refcoco_bbox_rec_acc05,
    refcoco_bbox_rec_acc07,
    refcoco_bbox_rec_acc09,
    refcoco_bbox_rec_center_acc,
    refcoco_bbox_rec_doc_to_visual,
    refcoco_bbox_rec_iou,
    refcoco_bbox_rec_preprocess_dataset,
)


NUM = r"-?\d+(?:\.\d+)?"
BOX_TOKENS = re.compile(rf"<\|box_start\|>\s*\(\s*({NUM})\s*,\s*({NUM})\s*\)\s*,\s*\(\s*({NUM})\s*,\s*({NUM})\s*\)")
POINT_PAIRS = re.compile(rf"\(\s*({NUM})\s*,\s*({NUM})\s*\)\s*,\s*\(\s*({NUM})\s*,\s*({NUM})\s*\)")
BRACKETS = re.compile(rf"\[\s*({NUM})\s*,\s*({NUM})\s*,\s*({NUM})\s*,\s*({NUM})\s*\]")


def refcoco_rec1000_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    """Training-style grounding question for one referring expression."""
    return f"Where is {doc['answer'].strip()}? Give its bounding box."


def _json_bbox(text: str) -> list[float] | None:
    for block in re.findall(r"\{[^{}]*\"bbox_2d\"[^{}]*\}", text):
        try:
            box = json.loads(block).get("bbox_2d")
        except json.JSONDecodeError:
            continue
        if isinstance(box, list) and len(box) == 4:
            return [float(v) for v in box]
    return None


def parse_box(text: str) -> list[float]:
    """First box in the response as normalized [x1, y1, x2, y2]; [0, 0, 0, 0] if none is found."""
    box = None
    for pattern in (BOX_TOKENS, POINT_PAIRS):
        match = pattern.search(text)
        if match:
            box = [float(v) for v in match.groups()]
            break
    if box is None:
        box = _json_bbox(text)
    if box is None:
        match = BRACKETS.search(text)
        box = [float(v) for v in match.groups()] if match else None
    if box is None:
        return [0.0, 0.0, 0.0, 0.0]
    if not all(0.0 <= v <= 1.0 for v in box):
        box = [v / 1000.0 for v in box]
    x1, y1, x2, y2 = box
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


def refcoco_rec1000_process_result(doc, result):
    """Parse the predicted box and emit upstream's per-sample record for every REC metric."""
    pred = parse_box(result[0] if result else "")
    data_dict = {"answer": doc["answer"], "pred": pred, "ann_id": doc["question_id"], "bbox": doc["bbox"]}
    return {f"refcoco_{metric}": data_dict for metric in COCO_REC_METRICS}
