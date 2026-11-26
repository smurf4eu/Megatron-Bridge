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

"""Build caches for the eval dashboard exporter: skip re-reading sample files that have not changed.

A full dashboard build re-parsed every sample file of every checkpoint three times (document counts,
traces, reasoning stats) although a refresh usually adds two or three checkpoints. Each stage now keys
its per-item result on the *fingerprint* of the files it read -- ``(path, size, mtime_ns)`` of each --
plus a digest of the exporter's own source, so a changed file, a re-run, a re-score written beside the
samples, or an edit to the scoring code all invalidate exactly the entries they touch.

Caches live under ``<out_dir>/.cache/`` (``evals/site/data`` is a symlink to scratch, so nothing lands
in ``$HOME``). Deleting that directory is always safe: the next build is a cold one and refills it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger("site_cache")

CACHE_DIRNAME = ".cache"


def fingerprint(paths: Iterable[str | Path]) -> list[list[Any]]:
    """Return ``[[path, size, mtime_ns], ...]`` for the given files, in the order given.

    A file that vanished between listing and stat-ing gets size and mtime ``-1``, which never matches
    a stored fingerprint, so the entry is recomputed (and the stage reports the missing file itself).
    """
    out: list[list[Any]] = []
    for path in paths:
        try:
            stat = os.stat(path)
            out.append([str(path), stat.st_size, stat.st_mtime_ns])
        except OSError:
            out.append([str(path), -1, -1])
    return out


def source_digest(*files: str | Path) -> str:
    """Short SHA-256 of the given source files' bytes: a cache entry built by other code is stale."""
    digest = hashlib.sha256()
    for path in files:
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()[:16]


def key_of(*parts: Any) -> str:
    """Stable SHA-256 of JSON-serialisable parts (dict keys sorted), for use as a cache key."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode("utf-8")).hexdigest()


class JsonCache:
    """A ``{key: value}`` cache in one JSON file, with entries the current build never used pruned on save.

    Args:
        path: The cache file; its parent directory is created on save.
        enabled: ``False`` turns every lookup into a miss and :meth:`save` into a no-op (``--no-cache``).
    """

    def __init__(self, path: str | Path, *, enabled: bool = True) -> None:
        self.path = Path(path)
        self.enabled = enabled
        self.entries: dict[str, Any] = {}
        self.used: set[str] = set()
        self.hits = 0
        self.misses = 0
        if enabled and self.path.is_file():
            try:
                self.entries = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                LOGGER.warning("cache %s unreadable, starting cold: %s", self.path, exc)

    def get(self, key: str) -> Any | None:
        """Return the cached value for ``key``, or ``None`` on a miss."""
        if not self.enabled or key not in self.entries:
            self.misses += 1
            return None
        self.used.add(key)
        self.hits += 1
        return self.entries[key]

    def put(self, key: str, value: Any) -> None:
        """Store ``value`` under ``key`` for this and later builds."""
        self.entries[key] = value
        self.used.add(key)

    def save(self, *, prune: bool = True) -> None:
        """Write the cache atomically; with ``prune``, drop entries this build never touched."""
        if not self.enabled:
            return
        if prune:
            self.entries = {key: value for key, value in self.entries.items() if key in self.used}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.entries, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, self.path)
        LOGGER.info(
            "cache %s: %d hit(s), %d miss(es), %d entr(ies) kept",
            self.path.name,
            self.hits,
            self.misses,
            len(self.entries),
        )
