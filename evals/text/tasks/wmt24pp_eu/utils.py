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

"""WMT24++ (google/wmt24pp) English -> EU-language translation, scored with corpus chrF (sacrebleu).

21 EU target languages ship in the release (no Irish or Maltese; Spanish is es_MX, Portuguese pt_PT). Segments
flagged ``is_bad_source`` (38 per pair, incl. the canary) are dropped, as the dataset card recommends, leaving 960;
the reference is the post-edited ``target``.
"""


def drop_bad_sources(dataset):
    """Keep the segments with a usable source."""
    return dataset.filter(lambda doc: not doc["is_bad_source"])
