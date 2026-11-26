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

"""lmms-eval backends for EuroVL, registered through the ``lmms_eval.models`` entry point.

``eurovl_video`` (``eurovl_video.py``) serves videos through the vLLM plugin's native, training-matched
video path; ``qwen3vl_video`` (``qwen3vl_video.py``) gives Qwen3-VL its release-time video prompt;
``vllm_think`` (``vllm_think.py``) scores thinking-mode models on the text after ``</think>``. lmms-eval's older ``LMMS_EVAL_PLUGINS`` hook can only register "simple" (string-prompt)
models, and this one is a chat model, hence the entry point (see ``evals/vision/pyproject.toml``).
"""

__all__ = ["manifests"]


def manifests() -> list:
    """Model manifests for lmms-eval's registry (entry-point payload)."""
    from lmms_eval.models.registry_v2 import ModelManifest

    return [
        ModelManifest(model_id="eurovl_video", chat_class_path="eurovl_lmms.eurovl_video.EuroVLVideo"),
        ModelManifest(model_id="qwen3vl_video", chat_class_path="eurovl_lmms.qwen3vl_video.Qwen3VLVideo"),
        ModelManifest(model_id="vllm_think", chat_class_path="eurovl_lmms.vllm_think.VLLMThink"),
    ]
