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

"""MathVision testmini with upstream prompt and scoring, made importable on Python 3.13.

Upstream ``mathvision/eval_utils.py`` does ``from latex2sympy2 import latex2sympy``. On our env the ``latex2sympy2``
package is broken (antlr4 4.7.2 imports ``typing.io``, removed in Python 3.13; with a newer antlr the package's own
relative import fails). Upstream ``utils.py`` swallows that ImportError, so every sample later dies with
``NameError: name 'is_number' is not defined``. ``latex2sympy2_extended`` is the maintained fork with the same
``latex2sympy`` function; registering it under the old module name lets upstream code run unchanged.
"""

import sys

import latex2sympy2_extended


sys.modules["latex2sympy2"] = latex2sympy2_extended

from lmms_eval.tasks.mathvision.utils import (  # noqa: E402, F401  (referenced from the yaml)
    mathvision_aggregate_results_eval,
    mathvision_doc_to_text,
    mathvision_doc_to_visual,
    mathvision_process_results,
)
