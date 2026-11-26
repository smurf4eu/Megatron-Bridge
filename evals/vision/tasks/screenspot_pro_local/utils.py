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

"""ScreenSpot-Pro scored in the model's native coordinate space.

Two changes vs upstream, both needed to get a number that measures grounding rather than format compliance.

**1. The prompt no longer demands `[0, 1]`.** Upstream asks for "normalized coordinates within [0, 1]".
Qwen3-VL ignores that and emits its native 0-1000 grid on all 1581/1581 docs (confirmed in job 2148235's
samples, and consistent with the earlier RefCOCO audit where 99.2% of responses were 0-1000 `bbox_2d`).

**2. The scorer understands 0-1000.** Upstream treats anything above 1 as absolute pixels and divides by the
true image size -- 3840x2160 here -- so a native answer like `[494, 757]` is read as a point ~13% across a 4K
screen and lands in the top-left corner on essentially every doc. That scored **0.76**, against a published
48.5. Re-scoring the exact same generations as 0-1000 gives **29.0** without regenerating anything, which is
what identified the bug.

The order of the checks matters and is deliberately narrow:
  <= 1      -> already a fraction (upstream's documented contract; still honored)
  <= 1000   -> native 0-1000 grid
  otherwise -> genuine absolute pixels, divided by the real image size as upstream does
A fractional answer like `[0.5, 0.7]` therefore still scores correctly, and a true pixel answer on an image
wider than 1000px is unaffected. The ambiguous band is a point under 1000 on an image smaller than 1000px,
where the two readings genuinely cannot be told apart; ScreenSpot-Pro is all high-resolution desktop captures,
so that case does not arise in this dataset.

Image loading, bbox parsing, ui_type bucketing and all three aggregations are upstream's, untouched.
"""

from typing import Any, Dict

from lmms_eval.tasks.screenspot_pro.utils import (  # noqa: F401  (aggregations referenced from the yaml)
    _get_image,
    _normalize_xyxy,
    _parse_bbox,
    _parse_img_size,
    _parse_point,
    _point_in_box,
    screenspot_pro_action_acc,
    screenspot_pro_doc_to_visual,
    screenspot_pro_icon_acc,
    screenspot_pro_text_acc,
)


NATIVE_GRID = 1000.0


def screenspot_pro_doc_to_text(doc: Dict[str, Any], lmms_eval_specific_kwargs=None) -> str:
    """Upstream's prompt minus the `[0, 1]` requirement the model does not follow."""
    instruction = doc.get("instruction", "")
    return (
        "Identify the UI element for the instruction and output exactly one click point as [x, y]. "
        f"Do not output a bounding box.\nInstruction: {instruction}"
    )


def screenspot_pro_doc_to_messages(doc: Dict[str, Any], lmms_eval_specific_kwargs=None):
    """Same single image + text message as upstream, carrying the prompt above."""
    text = screenspot_pro_doc_to_text(doc, lmms_eval_specific_kwargs=lmms_eval_specific_kwargs)
    return [{"role": "user", "content": [{"type": "image", "url": _get_image(doc)}, {"type": "text", "text": text}]}]


def to_fraction(point, width: int, height: int):
    """Map a predicted point to a 0-1 fraction of the image, accepting fraction / 0-1000 / absolute pixels."""
    if point is None:
        return None
    x, y = point
    if x <= 1 and y <= 1:
        return x, y
    if x <= NATIVE_GRID and y <= NATIVE_GRID:
        return x / NATIVE_GRID, y / NATIVE_GRID
    return x / width, y / height


def screenspot_pro_process_results(doc, result):
    """Upstream's scoring with the coordinate-space fix; record shape and metric keys are unchanged."""
    prediction = result[0] if result else ""
    point = _parse_point(prediction)

    width, height = int(doc.get("image_width", 1)), int(doc.get("image_height", 1))
    img_size = _parse_img_size(doc.get("img_size"))
    if img_size is not None:
        width, height = img_size

    gt_bbox = _normalize_xyxy(_parse_bbox(doc["bbox"]), width, height)
    point = to_fraction(point, width, height)
    is_correct = bool(point and _point_in_box(point, gt_bbox))
    record = {"correct": is_correct, "ui_type": str(doc.get("ui_type", doc.get("data_type", ""))).lower()}
    return {
        "screenspot_pro_action_acc": record,
        "screenspot_pro_text_acc": record,
        "screenspot_pro_icon_acc": record,
    }
