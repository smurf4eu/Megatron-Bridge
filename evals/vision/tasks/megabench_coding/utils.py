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

"""MEGA-Bench core, Coding taxonomy only (29 tasks, 420 docs): upstream prompts/scoring, interleaved images."""

import json
from pathlib import Path

from lmms_eval.tasks.megabench import utils as mb


IMAGE_MARKER = "<image>"
_META = json.loads((Path(mb.__file__).parent / "breakdown" / "all_task_meta.json").read_text())
CODING_TASKS = {name for name, meta in _META.items() if "Coding" in meta["taxonomy_tree_path"].split(";")}

megabench_doc_to_text = mb.megabench_doc_to_text
megabench_doc_to_visual = mb.megabench_doc_to_visual
megabench_doc_to_target = mb.megabench_doc_to_target
megabench_process_results = mb.megabench_process_results
megabench_aggregate_results_for_submission = mb.megabench_aggregate_results_for_submission


def coding_only(dataset):
    """Keep the core docs whose task sits under the Coding taxonomy root."""
    return dataset.filter(lambda doc: doc["task_name"] in CODING_TASKS)


def megabench_doc_to_messages(doc, lmms_eval_specific_kwargs=None):
    """Place each image at its ``<image>`` marker (task description, few-shot example, query) instead of
    lmms-eval's default of all images first followed by text that still contains literal ``<image>``."""
    text = mb.megabench_doc_to_text(doc, lmms_eval_specific_kwargs)
    images = mb.megabench_doc_to_visual(doc, lmms_eval_specific_kwargs)
    pieces = text.split(IMAGE_MARKER)
    if len(pieces) - 1 != len(images):
        raise ValueError(f"MEGA-Bench {doc['task_name']}/{doc['id']}: {len(pieces) - 1} markers, {len(images)} images")
    content = []
    for i, piece in enumerate(pieces):
        if piece:
            content.append({"type": "text", "text": piece})
        if i < len(images):
            content.append({"type": "image", "url": images[i]})
    return [{"role": "user", "content": content}]


def coding_dryrun(dataset):
    """Scorer dry run: the first 2 docs of every Coding task (58 docs)."""
    seen = {}

    def keep(doc):
        if doc["task_name"] not in CODING_TASKS:
            return False
        seen[doc["task_name"]] = seen.get(doc["task_name"], 0) + 1
        return seen[doc["task_name"]] <= 2

    return dataset.filter(keep)
