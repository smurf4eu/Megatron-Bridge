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

"""Inline each trace's thumbnails as ``data:`` URIs, for publishing.

An Artifact version holds at most 511 files and the full export is ~2900 thumbs plus one trace
per (model, checkpoint, benchmark). Publishing them as files is therefore impossible, so each
doc's WebP is base64-inlined into the trace JSON that references it. ``index.html``'s
``thumbUrl()`` passes a ``data:`` URI straight through.

``data/traces_raw/`` keeps the exporter's un-inlined output and is the input here;
``data/traces/`` is what gets published. Running this twice is safe: an already-inlined
``data:`` URI is left alone.
"""

import argparse
import base64
import json
import logging
import sys
from pathlib import Path


LOGGER = logging.getLogger("inline_thumbs")

MIME = {".webp": "image/webp", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


def _walk_docs(node):
    """Yield every dict that looks like a trace document (carries a ``thumb`` key)."""
    if isinstance(node, dict):
        if "thumb" in node:
            yield node
        for value in node.values():
            yield from _walk_docs(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk_docs(item)


def inline_file(path: Path, data_dir: Path, out_path: Path) -> tuple[int, int, int]:
    """Inline one trace file's thumbnails.

    Args:
        path: The un-inlined trace JSON.
        data_dir: Directory the ``thumb`` paths are relative to.
        out_path: Where the inlined trace is written.

    Returns:
        ``(inlined, already, missing)`` counts.
    """
    trace = json.loads(path.read_text(encoding="utf-8"))
    inlined = already = missing = 0
    for doc in _walk_docs(trace):
        thumb = doc.get("thumb")
        if not thumb or not isinstance(thumb, str):
            continue
        if thumb.startswith("data:"):
            already += 1
            continue
        src = data_dir / thumb
        if not src.is_file():
            # The exporter could not recover an image for this doc. Say so explicitly rather
            # than leaving a path that is certain to 404 once the thumbs are not published.
            doc["thumb"] = None
            missing += 1
            continue
        mime = MIME.get(src.suffix.lower())
        if mime is None:
            doc["thumb"] = None
            missing += 1
            continue
        payload = base64.b64encode(src.read_bytes()).decode("ascii")
        doc["thumb"] = f"data:{mime};base64,{payload}"
        inlined += 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(trace, separators=(",", ":")), encoding="utf-8")
    return inlined, already, missing


def main() -> int:
    """Inline every trace under ``--raw-dir`` into ``--out-dir``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="evals/site/data", help="dashboard data directory")
    parser.add_argument("--raw-dir", default=None, help="un-inlined traces (default: <data-dir>/traces_raw)")
    parser.add_argument("--out-dir", default=None, help="inlined traces (default: <data-dir>/traces)")
    parser.add_argument("--max-bytes", type=int, default=16 * 1024 * 1024, help="per-file ceiling")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    data_dir = Path(args.data_dir)
    raw_dir = Path(args.raw_dir) if args.raw_dir else data_dir / "traces_raw"
    out_dir = Path(args.out_dir) if args.out_dir else data_dir / "traces"

    sources = sorted(raw_dir.glob("*.json"))
    if not sources:
        LOGGER.error("no traces under %s", raw_dir)
        return 1

    total = inlined = already = missing = 0
    oversize = []
    for src in sources:
        i, a, m = inline_file(src, data_dir, out_dir / src.name)
        inlined += i
        already += a
        missing += m
        size = (out_dir / src.name).stat().st_size
        total += size
        if size > args.max_bytes:
            oversize.append((src.name, size))

    LOGGER.info(
        "%d trace(s): %d thumbs inlined, %d already inlined, %d missing -> %.1f MB total",
        len(sources),
        inlined,
        already,
        missing,
        total / 1e6,
    )
    for name, size in oversize:
        LOGGER.error("%s is %.1f MB, over the %.0f MB per-file limit", name, size / 1e6, args.max_bytes / 1e6)
    return 1 if oversize else 0


if __name__ == "__main__":
    sys.exit(main())
