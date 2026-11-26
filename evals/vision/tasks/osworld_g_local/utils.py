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

"""OSWorld-G scored in the model's native coordinate space.

Upstream's prompt already allows two spaces -- "normalized coordinates in [0, 1] or absolute pixel
coordinates" -- but not the 0-1000 grid Qwen3-VL actually emits, and `_to_absolute_point` mirrors that: 0-1
values are scaled by the image size and everything else is taken as raw pixels. A native answer like
`[494, 757]` on a 1920x1080 screenshot is therefore read as pixel (494, 757) instead of (948, 817), and
lands outside the target box on almost every doc. That scored **0.85** against a published 46.1; re-scoring
the same generations as 0-1000 gives **39.8**. An offline recompute reproduced upstream's 0.85 exactly,
which is what confirmed the diagnosis rather than a second guess at it.

Changes vs upstream: the prompt drops the coordinate-space sentence (letting the model answer natively,
keeping the `[-1, -1]` refusal convention), and `to_absolute_point` adds the 0-1000 case.

**Refusals must keep working.** `[-1, -1]` signals "target does not exist" and is scored by
`point_abs[0] < 0 and point_abs[1] < 0`, so negative coordinates are passed through untouched here, exactly
as upstream's `0 <= x <= 1` guard did. Scaling them would silently destroy the refusal metric.

Resolution order (<= 1 fraction, <= 1000 native, else pixels) is the same as the ScreenSpot-Pro variant; see
that file for why the ambiguous band does not arise on these desktop-resolution captures.
"""

from typing import Any, Dict, Tuple

from lmms_eval.tasks.osworld_g.utils import (  # noqa: F401  (aggregations referenced from the yaml)
    _get_image,
    _parse_point,
    _point_in_bbox,
    _point_in_polygon,
    osworld_g_acc,
    osworld_g_bbox_acc,
    osworld_g_doc_to_visual,
    osworld_g_polygon_acc,
    osworld_g_refusal_acc,
)


NATIVE_GRID = 1000.0


def osworld_g_doc_to_text(doc: Dict[str, Any], lmms_eval_specific_kwargs=None) -> str:
    """Upstream's prompt without the coordinate-space constraint; the refusal convention is kept."""
    instruction = doc.get("instruction", "")
    return (
        "Identify the UI target for the instruction and output exactly one click point as [x, y]. "
        "If the target does not exist, output [-1, -1].\n"
        f"Instruction: {instruction}"
    )


def osworld_g_doc_to_messages(doc: Dict[str, Any], lmms_eval_specific_kwargs=None):
    """Same single image + text message as upstream, carrying the prompt above."""
    text = osworld_g_doc_to_text(doc, lmms_eval_specific_kwargs=lmms_eval_specific_kwargs)
    return [{"role": "user", "content": [{"type": "image", "url": _get_image(doc)}, {"type": "text", "text": text}]}]


def to_absolute_point(point_xy: Tuple[float, float], width: int, height: int) -> Tuple[float, float]:
    """Map a predicted point to absolute pixels, accepting fraction / 0-1000 / pixels; refusals pass through."""
    x, y = point_xy
    if x < 0 or y < 0:  # [-1, -1] refusal sentinel -- must not be scaled
        return x, y
    if x <= 1 and y <= 1:
        return x * width, y * height
    if x <= NATIVE_GRID and y <= NATIVE_GRID:
        return x / NATIVE_GRID * width, y / NATIVE_GRID * height
    return x, y


def osworld_g_process_results(doc, result):
    """Upstream's scoring with the coordinate-space fix; record shape and metric keys are unchanged."""
    prediction = result[0] if result else ""
    parsed = _parse_point(prediction)

    image_size = doc.get("image_size")
    if isinstance(image_size, list) and len(image_size) == 2 and image_size[0] > 0 and image_size[1] > 0:
        width, height = image_size[0], image_size[1]
    else:
        width, height = _get_image(doc).size

    box_type = str(doc.get("box_type", "")).lower()
    is_correct = False
    if parsed is not None:
        point_abs = to_absolute_point(parsed, width, height)
        if box_type == "bbox":
            is_correct = _point_in_bbox(point_abs, doc.get("box_coordinates", [0, 0, 0, 0]))
        elif box_type == "polygon":
            is_correct = _point_in_polygon(point_abs, doc.get("box_coordinates", []))
        elif box_type == "refusal":
            is_correct = point_abs[0] < 0 and point_abs[1] < 0

    record = {"correct": is_correct, "box_type": box_type}
    return {
        "osworld_g_acc": record,
        "osworld_g_bbox_acc": record,
        "osworld_g_polygon_acc": record,
        "osworld_g_refusal_acc": record,
    }
