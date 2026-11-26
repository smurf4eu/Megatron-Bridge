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

"""Make video decoding survive a transient read on the shared filesystem.

Python imports ``sitecustomize`` automatically at interpreter startup, so putting this
directory on ``PYTHONPATH`` patches every ``python -m lmms_eval`` shard with no call-site change.

The problem it fixes, seen three times (jobs 2271187, and 2283099 shards gpu0/gpu3):

``qwen_vl_utils.vision_process.fetch_video`` reads a clip with the configured backend
(``torchcodec`` here) inside a bare ``except Exception``, and on ANY failure falls back to
``VIDEO_READER_BACKENDS["torchvision"]``. That fallback calls ``torchvision.io.read_video``,
which was REMOVED in torchvision 0.28 -- so it raises ``AttributeError`` outside the try block
and takes the whole shard down. Two things then go wrong at once:

1. A read that would have succeeded on a retry is fatal. GPFS under four concurrent shards
   intermittently reports ``Could not open input file`` for a file that is present and
   readable -- verified: all 4000 MVBench videos existed and both files named in the crash
   were readable seconds later.
2. The error names ``torchvision.io.read_video``, not the read that actually failed, which
   sends you looking for a missing dataset instead of a flaky read.

So: retry the real backend with backoff, and if it still fails, raise the ORIGINAL error
instead of the torchvision red herring.
"""

import importlib.abc
import importlib.util
import logging
import os
import sys
import time


LOGGER = logging.getLogger(__name__)

TARGET = "qwen_vl_utils.vision_process"
ATTEMPTS = int(os.environ.get("EUROVL_VIDEO_READ_ATTEMPTS", "4"))
BACKOFF = float(os.environ.get("EUROVL_VIDEO_READ_BACKOFF", "1.5"))

# Errors worth retrying: a transient open/read on a shared mount. A malformed file raises the
# same RuntimeError from torchcodec, so retrying costs ATTEMPTS-1 extra opens on a real failure
# -- cheap next to losing a 12 h shard.
RETRYABLE = (OSError, RuntimeError)


def _retrying(fn, name):
    """Wrap a video-reader backend so a transient filesystem error is retried, not fatal."""

    def wrapper(ele, *args, **kwargs):
        last = None
        for attempt in range(1, ATTEMPTS + 1):
            try:
                return fn(ele, *args, **kwargs)
            except RETRYABLE as exc:
                last = exc
                if attempt == ATTEMPTS:
                    break
                delay = BACKOFF * attempt
                LOGGER.warning(
                    "video backend %s failed on %s (attempt %d/%d), retrying in %.1fs: %s",
                    name,
                    (ele or {}).get("video"),
                    attempt,
                    ATTEMPTS,
                    delay,
                    exc,
                )
                time.sleep(delay)
        raise last

    wrapper.__name__ = getattr(fn, "__name__", name)
    wrapper.__doc__ = getattr(fn, "__doc__", None)
    return wrapper


def _dead_fallback(ele, *args, **kwargs):
    """Stand in for the removed torchvision reader and name the read that actually failed."""
    raise RuntimeError(
        "video read failed after retries for "
        f"{(ele or {}).get('video')!r}; qwen_vl_utils would fall back to "
        "torchvision.io.read_video, which was removed in torchvision 0.28. The error above "
        "this one is the real cause."
    )


def _apply(module):
    backends = getattr(module, "VIDEO_READER_BACKENDS", None)
    if not isinstance(backends, dict):
        LOGGER.warning("%s has no VIDEO_READER_BACKENDS dict; video retry NOT installed", TARGET)
        return
    for name, fn in list(backends.items()):
        if name == "torchvision":
            backends[name] = _dead_fallback
        elif callable(fn) and not getattr(fn, "_eurovl_wrapped", False):
            wrapped = _retrying(fn, name)
            wrapped._eurovl_wrapped = True
            backends[name] = wrapped
    LOGGER.info("video read retry installed on %s (attempts=%d)", sorted(backends), ATTEMPTS)


class _PatchAfterExec(importlib.abc.Loader):
    """Delegating loader that runs the real one, then patches the module it produced.

    Importing the module by hand inside find_spec instead would leave a SECOND, unpatched copy
    in sys.modules -- the trap that made an earlier lazy patch in this repo silently do nothing.
    """

    def __init__(self, inner):
        self._inner = inner

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        try:
            _apply(module)
        except Exception:
            LOGGER.exception("video retry patch failed; continuing unpatched")


class _PatchOnImport(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        except Exception:
            return None
        if spec is None or spec.loader is None:
            return None
        spec.loader = _PatchAfterExec(spec.loader)
        return spec


def register():
    """Install the retry patch, lazily if qwen_vl_utils is not imported yet."""
    if os.environ.get("EUROVL_VIDEO_RETRY", "1") == "0":
        return
    already = sys.modules.get(TARGET)
    if already is not None:
        _apply(already)
        return
    if not any(isinstance(f, _PatchOnImport) for f in sys.meta_path):
        sys.meta_path.insert(0, _PatchOnImport())


register()
