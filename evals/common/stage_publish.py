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

"""Stage the dashboard files that changed since the last publish, packed into Artifact-sized batches.

The published Artifact holds ``index.html``, ``data/index.json``, ``data/reasoning.json`` and the
``data/tb/`` + ``data/th/`` bundles. A refresh usually changes a handful of bundles, so this compares
every candidate's SHA-256 with ``data/.published.json`` (what the last publish sent) and copies only
the changed ones into ``<stage>/<n>/``, one directory per publish call:

* at most ``--max-mb`` (default 62) and 250 files per batch -- a publish takes 64 MB / 255 files;
* the page in every batch (a publish must name it), unchanged pages are byte-identical re-sends;
* thumbnails first, then trace bundles, ``index.json`` + ``reasoning.json`` in the LAST batch, so a
  viewer never loads an index that points at bundles not yet uploaded;
* a file published before but no longer built (a run set to ``publish_traces: false``) is removed
  from the artifact by a ``null`` entry in the last batch.

``<stage>/batches.json`` lists each batch's ``root``, ``file_path`` and ``files`` map, ready to pass
to the Artifact publish call in order. After every batch is published, record it::

    python evals/common/stage_publish.py --stage <dir>                # stage + print the batches
    python evals/common/stage_publish.py --stage <dir> --mark-published   # after publishing them all
    python evals/common/stage_publish.py --seed                       # local files == live (one-off)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
from pathlib import Path


LOGGER = logging.getLogger("stage_publish")
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SITE = _REPO_ROOT / "evals" / "site"
STATE_NAME = ".published.json"
MAX_FILES_PER_BATCH = 250
VERSION_BYTES_LIMIT = 256 * 1000 * 1000
VERSION_FILES_LIMIT = 511


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def candidates(site: Path) -> dict[str, Path]:
    """Map each published path to its local source file."""
    data = site / "data"
    out = {"index.html": site / "index.html"}
    for name in ("index.json", "reasoning.json"):
        out[f"data/{name}"] = data / name
    for sub in ("tb", "th"):
        for path in sorted((data / sub).glob("*.json")):
            out[f"data/{sub}/{path.name}"] = path
    return out


def _load_state(path: Path) -> dict[str, dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _order(published: str) -> int:
    """Upload order: thumbnails, then bundles, then the index/reasoning that point at them."""
    if published.startswith("data/th/"):
        return 0
    if published.startswith("data/tb/"):
        return 1
    return 2


def stage(site: Path, stage_dir: Path, max_bytes: int) -> list[dict]:
    """Copy the changed files into ``stage_dir/<n>/`` batches and write ``stage_dir/batches.json``."""
    state = _load_state(site / "data" / STATE_NAME)
    files = candidates(site)
    current = {pub: {"sha": _sha256(src), "size": src.stat().st_size} for pub, src in files.items()}
    changed = [pub for pub in files if pub != "index.html" and state.get(pub, {}).get("sha") != current[pub]["sha"]]
    page_changed = state.get("index.html", {}).get("sha") != current["index.html"]["sha"]
    gone = sorted(set(state) - set(files))
    for pub in gone:
        LOGGER.info("published file no longer built locally, staged for removal: %s", pub)

    # Projected version size: everything published so far, with the changed files at their new size.
    projected = {pub: entry["size"] for pub, entry in state.items() if pub not in gone}
    projected.update({pub: current[pub]["size"] for pub in changed + ["index.html"]})
    total = sum(projected.values())
    LOGGER.info("version after publish: %d files, %.1f MB (limits %d / %.0f MB)", len(projected), total / 1e6,
                VERSION_FILES_LIMIT, VERSION_BYTES_LIMIT / 1e6)  # fmt: skip
    if total > VERSION_BYTES_LIMIT or len(projected) > VERSION_FILES_LIMIT:
        raise SystemExit("projected artifact version exceeds the 256 MB / 511-file cap; prune before publishing")

    if not changed and not page_changed and not gone:
        LOGGER.info("nothing changed since the last publish")
        return []

    page_size = current["index.html"]["size"]
    tail = [pub for pub in changed if _order(pub) == 2]
    head = sorted((pub for pub in changed if _order(pub) < 2), key=lambda pub: (_order(pub), pub))
    batches: list[list[str]] = [[]]
    for pub in head:
        size = current[pub]["size"]
        batch = batches[-1]
        used = page_size + sum(current[p]["size"] for p in batch)
        if batch and (used + size > max_bytes or len(batch) + 1 >= MAX_FILES_PER_BATCH):
            batches.append([])
        batches[-1].append(pub)
    last = batches[-1]
    if tail and page_size + sum(current[p]["size"] for p in last + tail) > max_bytes:
        batches.append([])
    batches[-1].extend(tail)
    removals = {pub: None for pub in gone}

    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    plan = []
    for number, batch in enumerate(batches, 1):
        root = stage_dir / str(number)
        for pub in ["index.html", *batch]:
            destination = root / pub
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(files[pub], destination)
        plan.append(
            {
                "root": str(root),
                "file_path": str(root / "index.html"),
                "files": {**{pub: pub for pub in batch}, **(removals if number == len(batches) else {})},
                "mb": round(sum(current[p]["size"] for p in ["index.html", *batch]) / 1e6, 1),
            }
        )
    record = {pub: current[pub] for pub in ["index.html", *changed]}
    record.update(removals)  # None = removed; mark_published drops these keys
    (stage_dir / "batches.json").write_text(json.dumps({"batches": plan, "record": record}, indent=1) + "\n")
    for number, batch in enumerate(plan, 1):
        LOGGER.info("batch %d: %d file(s) + page, %.1f MB", number, len(batch["files"]), batch["mb"])
    LOGGER.info("staged %d changed file(s)%s, %d removal(s) -> %s", len(changed),
                " and a changed page" if page_changed else "", len(gone), stage_dir / "batches.json")  # fmt: skip
    return plan


def mark_published(site: Path, stage_dir: Path) -> None:
    """Record the staged files as published (run once every batch in ``batches.json`` went up)."""
    state_path = site / "data" / STATE_NAME
    state = _load_state(state_path)
    for pub, entry in json.loads((stage_dir / "batches.json").read_text())["record"].items():
        if entry is None:
            state.pop(pub, None)
        else:
            state[pub] = entry
    state_path.write_text(json.dumps(state, indent=1, sort_keys=True) + "\n")
    LOGGER.info("recorded %d published file(s) in %s", len(state), state_path)


def seed(site: Path) -> None:
    """Record every local candidate as published, for when the local files are known to equal the live ones."""
    state = {pub: {"sha": _sha256(src), "size": src.stat().st_size} for pub, src in candidates(site).items()}
    (site / "data" / STATE_NAME).write_text(json.dumps(state, indent=1, sort_keys=True) + "\n")
    LOGGER.info("seeded %d file(s) as published", len(state))


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--site", type=Path, default=DEFAULT_SITE, help="evals/site (holds index.html and data/)")
    parser.add_argument("--stage", type=Path, help="directory to stage the batches in (recreated)")
    parser.add_argument("--max-mb", type=float, default=62.0, help="largest batch, in MB (a publish takes 64)")
    parser.add_argument("--mark-published", action="store_true", help="record the staged batches as published")
    parser.add_argument("--seed", action="store_true", help="record every local file as published")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr)

    if args.seed:
        seed(args.site)
        return 0
    if args.stage is None:
        parser.error("--stage is required unless --seed")
    if args.mark_published:
        mark_published(args.site, args.stage)
        return 0
    stage(args.site, args.stage, int(args.max_mb * 1e6))
    return 0


if __name__ == "__main__":
    sys.exit(main())
