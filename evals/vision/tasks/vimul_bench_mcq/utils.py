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

import os
import re
import sys
from pathlib import Path

import yaml
from loguru import logger as eval_logger


VIDEO_TYPE = ["short", "medium", "long"]
CATEGORIES = [
    "Artistic Performance",
    "Culture",
    "Digital Content",
    "Knowledge",
    "Life Record",
    "Others",
    "Sports Competition",
]
OPTION_MAP = ["A", "B", "C", "D", "E", "F", "G", "H"]

with open(Path(__file__).parent / "_default_template_yaml", "r") as f:
    raw_data = f.readlines()
    safe_data = []
    for i, line in enumerate(raw_data):
        if "!function" not in line:
            safe_data.append(line)

    config = yaml.safe_load("".join(safe_data))

hf_home = os.getenv("HF_HOME", "~/.cache/huggingface/")
base_cache_dir = os.path.expanduser(hf_home)
cache_name = config["dataset_kwargs"]["cache_dir"]


def convert_time_to_frame(time_in_seconds, fps):
    return int(time_in_seconds * fps)


def mint_doc_to_visual(doc):
    cache_dir = os.path.join(base_cache_dir, cache_name)
    video_path = doc["mint_video_id"]
    video_path = os.path.join(cache_dir, video_path)
    if os.path.exists(video_path):
        video_path = video_path
    elif os.path.exists(video_path.replace("mp4", "MP4")):
        video_path = video_path.replace("mp4", "MP4")
    elif os.path.exists(video_path.replace("mp4", "mkv")):
        video_path = video_path.replace("mp4", "mkv")
    else:
        sys.exit(f"video path:{video_path} does not exist, please check")
    # Explicit type: lmms-eval classifies bare string paths by extension and lists ".webm" as audio,
    # which sends the 16 ViMUL .webm clips to vLLM as audio_url and crashes the run.
    return [{"type": "video", "url": video_path}]


def mint_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    option_prompt = "Select the best answer to the following multiple-choice question based on the video and the subtitles. Respond with only the letter (A, B, C, or D) of the correct option."
    question = doc["question"]
    option = "\n".join([f"{OPTION_MAP[i]}. {opt}" for i, opt in enumerate(doc["options"])])
    question = question + "\n" + option
    post_prompt = (
        lmms_eval_specific_kwargs["post_prompt"]
        if "post_prompt" in lmms_eval_specific_kwargs
        else "The best answer is:"
    )
    full_prompt = option_prompt + "\n" + question + "\n" + post_prompt
    return full_prompt


def extract_characters_regex(s):
    s = s.strip()
    answer_prefixes = [
        "The best answer is",
        "The correct answer is",
        "The answer is",
        "The answer",
        "The best option is",
        "The correct option is",
        "Best answer:Best option:",
    ]
    for answer_prefix in answer_prefixes:
        s = s.replace(answer_prefix, "")

    if len(s.split()) > 10 and not re.search("[ABCD]", s):
        return ""

    matches = re.search(r"[ABCD]", s)
    if matches is None:
        return ""
    return matches[0]


matrices = []

for i in VIDEO_TYPE:
    for j in CATEGORIES:
        matrices.append(f"{i}_{j}")


def mint_process_results(doc, results):
    """
    Args:
        doc: a instance of the eval dataset
        results: [pred]
    Returns:
        a dictionary with key: metric name (in this case mint score), value: metric value
    """
    pred = results[0]
    pred_ans = extract_characters_regex(pred)

    category = doc["video_category"]
    doc["answer_option"] = OPTION_MAP[doc["options"].index(doc["answer"])]
    data_dict = {
        "question_id": doc["id"],
        "duration": doc["duration"],
        "category": category,
        "pred_answer": pred_ans,
        "answer": doc["answer"],
        "answer_option": doc["answer_option"],
    }
    return {"mint_perception_score": data_dict}


def mint_aggregate_results(results):
    """
    Args:
        results: a list of values returned by process_results
    Returns:
        A score
    """
    category2score = {}

    for video_type in VIDEO_TYPE:
        for category in CATEGORIES:
            key = f"{video_type}_{category}"
            category2score[key] = {"correct": 0, "answered": 0}

    for result in results:
        video_type = result["duration"]
        category = result["category"]
        key = f"{video_type}_{category}"
        category2score[key]["answered"] += 1
        # category2score[key]["correct"] += result["pred_answer"] == result["answer"]
        category2score[key]["correct"] += result["pred_answer"] == result["answer_option"]

    for video_type in VIDEO_TYPE:
        total_correct = 0
        total_answered = 0
        for k, v in category2score.items():
            if video_type in k:
                total_correct += v["correct"]
                total_answered += v["answered"]
        eval_logger.info(
            f"Evaluation on video Type: {video_type}: {100 * total_correct / total_answered if total_answered > 0 else 0: .1f}%"
        )

    for category in CATEGORIES:
        total_correct = 0
        total_answered = 0
        for k, v in category2score.items():
            if category in k:
                total_correct += v["correct"]
                total_answered += v["answered"]
        eval_logger.info(
            f"Evaluation on Categories: {category}: {100 * total_correct / total_answered if total_answered > 0 else 0: .1f}%"
        )

    total_correct = 0
    total_answered = 0
    for k, v in category2score.items():
        total_correct += v["correct"]
        total_answered += v["answered"]
    eval_logger.info(f"Overall Performance: {100 * total_correct / total_answered if total_answered > 0 else 0: .1f}%")
    return 100 * total_correct / total_answered if total_answered > 0 else 0
