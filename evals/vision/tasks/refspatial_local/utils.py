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

r"""RefSpatial-Bench with the mask preserved for scoring and the 0-999 coordinate protocol selected.

Two independent bugs, each of which alone scores the benchmark at zero.

**1. `KeyError: 'mask'` -- the scorer never receives the ground truth.** lmms-eval strips image-typed columns
from the document handed to `process_results` (`eval_docs_no_media`), keeping them only for `doc_to_visual`.
RefSpatial's ground truth *is* an image column (`mask`, a PNG), so it is stripped along with `image` and
upstream's `np.array(doc["mask"])` raises. Fixed in the yaml with `process_results_use_image: true`, which
makes `dataset_no_image` keep the images (`api/task.py:1169`). Upstream does not set it, so the task cannot
score at all as shipped (job 2150257, all three splits).

**2. Coordinate space.** Upstream defaults to `prompt_suffix_type: original`, which asks for coordinates in
[0, 1] and scores with `normalization_constant=1` (`_text2pts` computes `x / constant * width`). Qwen3-VL
emits its native 0-1000 grid, so `500` becomes `500 * width` -- far outside the image, and every point misses.
Rather than rescale after the fact, this uses upstream's OWN supported alternative: the `0_999` protocol, which
asks the model for 0-999 coordinates (`PROMPT_SUFFIX_0_999`) and scores with `normalization_constant=1000`.
Selecting it here explicitly, because upstream reads that setting from the `_default_template_yaml` sitting
next to its own `utils.py`, so a config override in our yaml would not reach the imported functions.

Same class of bug as ScreenSpot-Pro (0.76 -> 33.1) and OSWorld-G (0.85 -> 41.4). Mask handling, point parsing
and aggregation are upstream's, untouched.
"""

from typing import Any

import numpy as np
from lmms_eval.tasks.refspatial.utils import (  # noqa: F401  (aggregation referenced from the yaml)
    FORMAT,
    PROMPT_SUFFIX_0_999,
    _refspatial_acc,
    _text2pts,
    refspatial_aggregate_results,
    refspatial_doc_to_visual,
)


NORMALIZATION_CONSTANT = 1000


def refspatial_doc_to_text(doc: dict[str, Any]) -> str:
    """Upstream's 0_999 prompt, which asks for the 0-999 grid the scoring below assumes."""
    return f"{doc['prompt']} {PROMPT_SUFFIX_0_999} {FORMAT}"


def refspatial_process_results(doc: dict[str, Any], result: list[str]) -> dict[str, Any]:
    """Upstream's scoring, with the 0-999 normalization constant; record shape and metric key unchanged."""
    mask = np.array(doc["mask"]) / 255.0
    mask = np.round(mask, 0).astype(int)  # some values are not exactly 0/255
    if mask.ndim == 3:
        mask = mask[:, :, 0]

    response = result[0] if result else ""
    points = _text2pts(response, mask.shape[1], mask.shape[0], NORMALIZATION_CONSTANT)
    acc = _refspatial_acc(mask, points)
    return {
        "refspatial_acc": {
            "id": doc["id"],
            "query": refspatial_doc_to_text(doc),
            "pred": response,
            "parsed_points": list(map(tuple, points)),
            "accuracy": acc,
        }
    }
