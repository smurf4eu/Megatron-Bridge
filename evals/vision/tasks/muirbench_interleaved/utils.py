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

"""MUIRBench with images interleaved at their <image> markers.

Upstream lmms-eval MUIRBench has no doc_to_messages, so the generic builder puts every image before the text and
leaves literal "<image>" markers in the question/options; models can't tell which image each option refers to.
Here the full prompt (question + lettered options + post_prompt) is split on "<image>" and the images are inserted
in order. Every MUIRBench test row has exactly as many markers as images (verified on all 2600 rows).
Scoring, filtering and aggregation are the upstream functions, unchanged.
"""

from lmms_eval.tasks.muirbench.utils import (  # noqa: F401
    MultiChoiceRegexFilter,
    muir_aggregation,
    muir_doc_to_target,
    muir_doc_to_text,
    muir_doc_to_visual,
    muir_process_results,
)


IMAGE_MARKER = "<image>"


def muir_doc_to_messages(doc, lmms_eval_specific_kwargs=None):
    text = muir_doc_to_text(doc, lmms_eval_specific_kwargs)
    images = muir_doc_to_visual(doc)
    pieces = text.split(IMAGE_MARKER)
    if len(pieces) - 1 != len(images):
        raise ValueError(f"MUIRBench idx={doc.get('idx')}: {len(pieces) - 1} <image> markers but {len(images)} images")
    content = []
    for i, piece in enumerate(pieces):
        if piece:
            content.append({"type": "text", "text": piece})
        if i < len(images):
            content.append({"type": "image", "url": images[i]})
    return [{"role": "user", "content": content}]
