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

"""VisuLogic helpers, re-exported unchanged from upstream lmms-eval.

Only the dataset loading differs (see visulogic_local.yaml). Upstream's module resolves the images archive with
``snapshot_download``, which returns the cached snapshot when ``HF_HUB_OFFLINE=1``.
"""

from lmms_eval.tasks.visulogic.utils import (  # noqa: F401  (referenced from the yaml)
    visulogic_aggregate_acc,
    visulogic_doc_to_target,
    visulogic_doc_to_text,
    visulogic_doc_to_visual,
    visulogic_process_results,
)
