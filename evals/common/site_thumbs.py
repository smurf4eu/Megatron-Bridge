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

"""Recover the image behind each evaluated document and write a WebP thumbnail for the eval dashboard.

Why this re-opens the dataset instead of reading the sample files: lmms-eval's stored
``*_samples_*.jsonl`` records carry no usable image for most tasks. ``mmstar`` and ``alm_bench_*``
write an ``input_media`` field (a path inside the dataset archive and an http URL respectively);
``ocrbench``, ``docvqa_val``, ``realworldqa``, ``blink_*``, ``countbench`` and the rest write nothing
at all. So the only way to show the picture a model actually answered about is to re-open the task's
own dataset and call its ``doc_to_visual``.

The doc_id -> document mapping is lmms-eval's own (``api/task.py:build_all_requests``): the evaluated
split is ``test_split`` if the task defines one, else ``validation_split``, and ``doc_id`` is the
positional index into that split. ``dataset_no_image`` -- which the sample files are written from --
is a parallel copy of the same rows, so the index is shared. This was cross-checked against
``mmstar``, whose ``input_media`` names the row's own image path: a full run writes
``doc_id=N -> images/N.jpg``, and a ``SUBSAMPLE_N=100`` run writes ``doc_id=0,1,2 -> images/19.jpg,
images/30.jpg, images/43.jpg``, exactly the first three indices that
``lmms_eval_subsample._indices("mmstar", 1500, 100, 1234)`` draws.

That cross-check also names this module's one assumption: **doc_ids must come from a full run.** A
``_sub<N>`` run renumbers documents from 0 over its own subsample, so its doc_ids point at different
rows. Those runs are not reportable benchmark results anyway (``fill_results_sheet.py`` refuses them),
and the dashboard is built from full runs.

Multi-image documents (``blink_jigsaw``, ``muirbench_interleaved``, ...) are composed into a single
horizontal strip written to one ``<doc_id>.webp``, rather than ``<doc_id>_0.webp``/``_1.webp``: the
dashboard addresses a thumbnail by doc_id alone, and a strip keeps "what the model was shown" as one
picture. Each panel is fitted to a 256 px box, so a strip is 256 px tall and wider than 256.

Video tasks (``vimulmcq_*_test``) get a single representative frame -- the middle frame of the clip --
because a thumbnail cannot show a clip and the alternative is no thumbnail at all.

Must run on the LOGIN NODE: the HF dataset caches live there and compute nodes have no internet.

    export HF_HOME=/e/scratch/<project>/eurovl/hf_cache
    export LMMS_EVAL_DATASETS_CACHE=$HF_HOME/lmms_eval_datasets
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
    python evals/common/site_thumbs.py --benchmark ocrbench --doc-ids 0 1 2
"""

import argparse
import io
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from PIL import Image


LOGGER = logging.getLogger(__name__)

#: Longest side of a single-image thumbnail, and the box each panel of a strip is fitted to.
THUMB_LONG_SIDE = 256
#: WebP quality. 80 keeps text in document crops readable at a few KB per file.
WEBP_QUALITY = 80
#: Panels kept from a multi-image document. Beyond this a strip is unreadable at thumbnail size.
MAX_PANELS = 4
#: Gap between panels of a strip, in pixels.
PANEL_GAP = 4
#: Background behind panels of differing height, and behind transparency.
BACKGROUND = (255, 255, 255)

VIDEO_SUFFIXES = frozenset({".mp4", ".mkv", ".webm", ".avi", ".mov", ".m4v", ".mpg", ".mpeg"})

#: lmms-eval task definitions local to this repo (alm_bench_*, vimulmcq_*, mmmu_val_local, ...).
DEFAULT_TASKS_PATH = Path(__file__).resolve().parents[1] / "vision" / "tasks"
#: Default destination, matching the dashboard's `data/thumbs/<benchmark>/<doc_id>.webp` layout.
DEFAULT_OUT_ROOT = Path(__file__).resolve().parents[1] / "site" / "data" / "thumbs"

_TASK_MANAGERS: dict[str, Any] = {}
_TASKS: dict[tuple[str, str], tuple[Any, str]] = {}


def _task_manager(include_path: Path) -> Any:
    """Build (once per path) the lmms-eval ``TaskManager`` that indexes both default and local tasks.

    Indexing walks every task directory and takes ~15 s warm, so the manager is cached for the
    lifetime of the process. The lmms-eval import itself is deferred to here because it costs close to
    a minute cold and most importers of this module never need it.

    Args:
        include_path: Directory of extra task YAMLs to index alongside lmms-eval's own.

    Returns:
        The cached ``lmms_eval.tasks.TaskManager``.
    """
    key = str(include_path)
    if key not in _TASK_MANAGERS:
        from lmms_eval.tasks import TaskManager

        LOGGER.info("indexing lmms-eval tasks (include_path=%s)", key)
        _TASK_MANAGERS[key] = TaskManager(include_path=key)
    return _TASK_MANAGERS[key]


def _load_task(benchmark: str, include_path: Path) -> tuple[Any, str]:
    """Load one lmms-eval task and resolve the split its doc_ids index into.

    Args:
        benchmark: An lmms-eval *leaf* task name, as it appears in a ``*_samples_<task>.jsonl``
            filename (``blink_counting``, not the ``blink`` group).
        include_path: Directory of extra task YAMLs to index.

    Returns:
        ``(task, split)`` where ``task.dataset[split][doc_id]`` is the document lmms-eval evaluated.

    Raises:
        ValueError: If the name is a group (doc_ids of its subtasks collide), is unknown, or the task
            declares neither a test nor a validation split.
    """
    cache_key = (benchmark, str(include_path))
    if cache_key in _TASKS:
        return _TASKS[cache_key]

    manager = _task_manager(include_path)
    entry = manager.task_index.get(benchmark)
    if entry is None:
        raise ValueError(f"unknown lmms-eval task {benchmark!r} (include_path={include_path})")
    if entry.get("type") != "task":
        members = entry.get("task")
        listed = ", ".join(sorted(m for m in members if isinstance(m, str))) if isinstance(members, list) else "?"
        raise ValueError(
            f"{benchmark!r} is a {entry.get('type')}, not a leaf task; its subtasks each restart "
            f"doc_id at 0, so pass the subtask names instead: {listed}"
        )

    loaded = manager.load_task_or_group([benchmark])
    task = loaded[benchmark]
    config = task.config
    split = config.test_split or config.validation_split
    if split is None:
        raise ValueError(f"task {benchmark!r} declares neither test_split nor validation_split")

    _TASKS[cache_key] = (task, split)
    return task, split


def _video_frame(path: str) -> Image.Image | None:
    """Decode a representative (middle) frame of a video file.

    Seeking lands on the preceding keyframe, which is close enough for a thumbnail and far cheaper
    than decoding to the midpoint. A clip whose duration is unknown falls back to its first frame.

    Args:
        path: Path to a local video file.

    Returns:
        The decoded frame, or ``None`` if nothing could be decoded.
    """
    import av

    for seek_to_middle in (True, False):
        try:
            with av.open(path) as container:
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                if seek_to_middle:
                    if not container.duration:
                        continue
                    container.seek(int(container.duration / 2), backward=True, stream=None)
                for frame in container.decode(stream):
                    return frame.to_image()
        except Exception as exc:  # noqa: BLE001 - a bad clip must not sink the benchmark
            LOGGER.debug("video decode failed (seek=%s) for %s: %s", seek_to_middle, path, exc)
    return None


def _open_visual(item: Any) -> Image.Image | None:
    """Turn one element of a ``doc_to_visual`` result into a PIL image.

    Handles the four shapes the tracked tasks return: a decoded ``PIL.Image``, a local path, a
    ``{"type": "video"|"image", "url": ...}`` dict (``vimulmcq_*``), and a raw ``{"bytes": ...}``
    datasets image record.

    Args:
        item: One visual as returned by the task.

    Returns:
        The image, or ``None`` if this element carries no recoverable picture.
    """
    if isinstance(item, Image.Image):
        return item

    if isinstance(item, dict):
        if item.get("bytes"):
            return Image.open(io.BytesIO(item["bytes"]))
        source = item.get("url") or item.get("path") or item.get("image")
        if source is None:
            return None
        if isinstance(source, (str, Path)) and item.get("type") == "video":
            return _video_frame(str(source))
        return _open_visual(source)

    if isinstance(item, (str, Path)):
        path = Path(item)
        if not path.exists():
            raise FileNotFoundError(f"visual path does not exist: {path}")
        if path.suffix.lower() in VIDEO_SUFFIXES:
            return _video_frame(str(path))
        return Image.open(path)

    return None


def _downscale(image: Image.Image, long_side: int = THUMB_LONG_SIDE) -> Image.Image:
    """Flatten to RGB and shrink so the longest side is at most ``long_side``.

    Args:
        image: Source image, in any mode.
        long_side: Maximum length of the longer side, in pixels.

    Returns:
        An RGB copy, never upscaled.
    """
    if image.mode in ("RGBA", "LA", "P"):
        rgba = image.convert("RGBA")
        flat = Image.new("RGB", rgba.size, BACKGROUND)
        flat.paste(rgba, mask=rgba.split()[-1])
        image = flat
    elif image.mode != "RGB":
        image = image.convert("RGB")
    else:
        image = image.copy()

    if max(image.size) > long_side:
        image.thumbnail((long_side, long_side), Image.LANCZOS)
    return image


def _compose_strip(panels: list[Image.Image]) -> Image.Image:
    """Join already-downscaled panels left to right into one image.

    Args:
        panels: One or more panels, each fitted to a ``THUMB_LONG_SIDE`` box.

    Returns:
        The single panel unchanged, or a strip whose height is the tallest panel and whose width is
        the sum of the panels plus the gaps between them.
    """
    if len(panels) == 1:
        return panels[0]

    height = max(panel.height for panel in panels)
    width = sum(panel.width for panel in panels) + PANEL_GAP * (len(panels) - 1)
    strip = Image.new("RGB", (width, height), BACKGROUND)
    offset = 0
    for panel in panels:
        strip.paste(panel, (offset, (height - panel.height) // 2))
        offset += panel.width + PANEL_GAP
    return strip


def _save_webp(image: Image.Image, destination: Path) -> None:
    """Write a WebP atomically, so an interrupted build never leaves a half-file to be skipped.

    Args:
        image: The composed thumbnail.
        destination: Final ``.webp`` path.
    """
    tmp = destination.with_name(destination.name + ".tmp")
    image.save(tmp, format="WEBP", quality=WEBP_QUALITY, method=6)
    os.replace(tmp, destination)


def _thumb_for_doc(task: Any, split: str, doc_id: int) -> Image.Image:
    """Recover and compose the thumbnail for a single document.

    Args:
        task: A loaded lmms-eval task.
        split: The evaluated split name.
        doc_id: Positional index of the document within that split.

    Returns:
        The composed thumbnail.

    Raises:
        IndexError: If ``doc_id`` is outside the split.
        ValueError: If the document yields no recoverable image.
    """
    dataset = task.dataset[split]
    if doc_id < 0 or doc_id >= len(dataset):
        raise IndexError(f"doc_id {doc_id} outside split {split!r} of {len(dataset)} docs")

    visuals = task.doc_to_visual(dataset[doc_id])
    if not isinstance(visuals, (list, tuple)):
        visuals = [visuals]

    panels: list[Image.Image] = []
    for item in visuals[:MAX_PANELS]:
        image = _open_visual(item)
        if image is not None:
            panels.append(_downscale(image))
    if not panels:
        raise ValueError(f"no recoverable image among {len(visuals)} visual(s)")
    if len(visuals) > MAX_PANELS:
        LOGGER.debug("doc %s has %d visuals, keeping the first %d", doc_id, len(visuals), MAX_PANELS)
    return _compose_strip(panels)


def build_thumbs(
    benchmark: str,
    doc_ids: list[int],
    out_root: Path,
    *,
    include_path: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write ``out_root/<benchmark>/<doc_id>.webp`` for each requested document.

    Existing files are left alone unless ``overwrite`` is set, and the dataset is not opened at all
    when every requested thumbnail is already on disk, so a rebuild costs nothing. One unrecoverable
    document never fails the rest: failures are collected and reported.

    Args:
        benchmark: An lmms-eval *leaf* task name, as in ``*_samples_<task>.jsonl``.
        doc_ids: Positional indices into the evaluated split, as logged by a full (non-subsampled) run.
        out_root: Thumbnail root; the benchmark's own directory is created beneath it.
        include_path: Directory of extra task YAMLs. Defaults to ``evals/vision/tasks``.
        overwrite: Rewrite thumbnails that already exist.

    Returns:
        ``{"benchmark", "out_dir", "written", "skipped", "failed": {doc_id: reason}}``, plus
        ``"error"`` when the task or its dataset could not be loaded at all -- in which case every
        requested doc_id is reported as failed rather than silently producing nothing.
    """
    include_path = DEFAULT_TASKS_PATH if include_path is None else Path(include_path)
    out_dir = Path(out_root) / benchmark
    wanted = [int(doc_id) for doc_id in doc_ids]
    summary: dict[str, Any] = {
        "benchmark": benchmark,
        "out_dir": str(out_dir),
        "written": 0,
        "skipped": 0,
        "failed": {},
    }

    # Documents whose image was unrecoverable with the dataset loaded (a bad record, not a missing
    # cache) are remembered in _failed.json, so a rebuild does not reload the dataset for them every
    # time. ``overwrite`` retries them; a dataset that failed to load is never remembered.
    failed_path = out_dir / "_failed.json"
    known_failed: dict[str, str] = {}
    if not overwrite and failed_path.is_file():
        try:
            known_failed = json.loads(failed_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            known_failed = {}
    pending: list[int] = []
    for doc_id in wanted:
        if not overwrite and (out_dir / f"{doc_id}.webp").exists():
            summary["skipped"] += 1
        elif str(doc_id) in known_failed:
            summary["failed"][doc_id] = known_failed[str(doc_id)]
        else:
            pending.append(doc_id)
    if not pending:
        LOGGER.info(
            "%s: %d thumbnails already present, %d known unrecoverable",
            benchmark,
            summary["skipped"],
            len(summary["failed"]),
        )
        return summary

    try:
        task, split = _load_task(benchmark, include_path)
    except Exception as exc:  # noqa: BLE001 - report, never abort the whole export
        reason = f"{type(exc).__name__}: {exc}"
        LOGGER.error("%s: dataset unavailable, no thumbnails recovered (%s)", benchmark, reason)
        summary["error"] = reason
        summary["failed"] = {doc_id: reason for doc_id in pending}
        return summary

    out_dir.mkdir(parents=True, exist_ok=True)
    for doc_id in pending:
        try:
            _save_webp(_thumb_for_doc(task, split, doc_id), out_dir / f"{doc_id}.webp")
            summary["written"] += 1
        except Exception as exc:  # noqa: BLE001 - one bad doc must not sink the benchmark
            summary["failed"][doc_id] = f"{type(exc).__name__}: {exc}"
            known_failed[str(doc_id)] = summary["failed"][doc_id]
            LOGGER.warning("%s doc %s: %s", benchmark, doc_id, exc)
    if known_failed:
        failed_path.write_text(json.dumps(known_failed, indent=1) + "\n", encoding="utf-8")

    LOGGER.info(
        "%s: %d written, %d skipped, %d failed -> %s",
        benchmark,
        summary["written"],
        summary["skipped"],
        len(summary["failed"]),
        out_dir,
    )
    return summary


def _wanted_docs(
    traces_dir: Path, skip_benchmarks: frozenset[str] = frozenset()
) -> tuple[dict[str, set[int]], list[Path]]:
    """Read the exported trace files and collect the documents that need a thumbnail.

    Args:
        traces_dir: ``evals/site/data/traces``.
        skip_benchmarks: Benchmarks whose documents have no image (the text track). Their trace
            files are still returned so :func:`_link_thumbs` writes an explicit ``null`` per doc,
            but their leaf tasks are never offered to the lmms-eval task loader, which has never
            heard of ``ifeval``.

    Returns:
        ``(by_task, files)`` where ``by_task`` maps a *leaf* task name to the doc_ids wanted for it
        and ``files`` lists the trace files that were read, so they can be rewritten afterwards.
    """
    by_task: dict[str, set[int]] = {}
    files: list[Path] = []
    for path in sorted(traces_dir.glob("*.json")):
        if path.name.startswith("_"):
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            LOGGER.warning("unreadable trace %s: %s", path, exc)
            continue
        files.append(path)
        if payload.get("benchmark") in skip_benchmarks:
            continue
        for doc in payload.get("docs") or []:
            task = doc.get("task") or payload.get("benchmark")
            if task is not None and doc.get("doc_id") is not None:
                by_task.setdefault(str(task), set()).add(int(doc["doc_id"]))
    return by_task, files


def _link_thumbs(files: list[Path], out_dir: Path) -> dict[str, int]:
    """Point every trace document at the thumbnail that exists for it, or at ``None``.

    The trace stage writes ``thumb: null`` throughout because nothing is rendered yet. A document
    whose image could not be recovered keeps that null: the page takes it at its word and shows
    "no thumbnail exported" rather than firing a request that is certain to 404.

    Args:
        files: Trace files to rewrite in place.
        out_dir: ``evals/site/data``; thumbnail paths are stored relative to it.

    Returns:
        ``{"linked": n, "null": n}`` counted over every document of every trace file.
    """
    counts = {"linked": 0, "null": 0}
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for doc in payload.get("docs") or []:
            task = doc.get("task") or payload.get("benchmark")
            relative = f"thumbs/{task}/{doc['doc_id']}.webp"
            if task is not None and (out_dir / relative).exists():
                doc["thumb"] = relative
                counts["linked"] += 1
            else:
                doc["thumb"] = None
                counts["null"] += 1
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return counts


def build_all_thumbs(
    *,
    index: dict[str, Any],
    out_dir: str | Path,
    results_root: str | Path,
    resolved: dict[str, Any],
    include_path: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Render every thumbnail the exported traces ask for, then link them back into those traces.

    This is the whole-index entry point ``build_site_data`` looks for. It reads the trace files the
    previous stage wrote rather than the index, because only the traces know which documents were
    sampled -- and they record the *leaf* task each document came from, which is what
    :func:`build_thumbs` needs: it refuses a group name outright, since ``blink``'s subtasks each
    restart ``doc_id`` at 0 and a group-level id names no single row.

    ``index``, ``results_root`` and ``resolved`` are part of the stage contract and are accepted for
    it; the trace files already carry everything this stage needs.

    Args:
        index: The dashboard index that was just written.
        out_dir: ``evals/site/data``; thumbnails go in the ``thumbs`` subdirectory.
        results_root: Directory holding one subdirectory per evaluation run.
        resolved: Maps ``"<family>/<run>@<iteration>"`` to that checkpoint's result directories.
        include_path: Directory of extra lmms-eval task YAMLs. Defaults to ``evals/vision/tasks``.
        overwrite: Re-render thumbnails that already exist.

    Returns:
        ``{"tasks": {task: summary}, "written", "skipped", "failed", "linked", "null"}``, also
        written to ``thumbs/_build_report.json``.
    """
    data_dir = Path(out_dir)
    traces_dir = data_dir / "traces"
    if not traces_dir.is_dir():
        LOGGER.warning("no traces directory at %s; nothing to build thumbnails for", traces_dir)
        return {"tasks": {}, "written": 0, "skipped": 0, "failed": 0, "linked": 0, "null": 0}

    text_benchmarks = frozenset(
        key for key, spec in (index.get("benchmarks") or {}).items() if (spec or {}).get("modality") == "text"
    )
    by_task, files = _wanted_docs(traces_dir, text_benchmarks)
    LOGGER.info(
        "thumbnails: %d leaf task(s), %d document(s) across %d trace file(s)",
        len(by_task),
        sum(len(ids) for ids in by_task.values()),
        len(files),
    )

    thumbs_root = data_dir / "thumbs"
    summary: dict[str, Any] = {"tasks": {}, "written": 0, "skipped": 0, "failed": 0}
    for task in sorted(by_task):
        result = build_thumbs(
            task,
            sorted(by_task[task]),
            thumbs_root,
            include_path=include_path,
            overwrite=overwrite,
        )
        summary["tasks"][task] = result
        summary["written"] += result["written"]
        summary["skipped"] += result["skipped"]
        summary["failed"] += len(result["failed"])

    summary.update(_link_thumbs(files, data_dir))
    thumbs_root.mkdir(parents=True, exist_ok=True)
    (thumbs_root / "_build_report.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    LOGGER.info(
        "thumbnails: %d written, %d already present, %d unrecoverable; %d doc(s) linked, %d left null",
        summary["written"],
        summary["skipped"],
        summary["failed"],
        summary["linked"],
        summary["null"],
    )
    return summary


def main() -> None:
    """Build thumbnails for one benchmark from the command line and print the summary as JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--benchmark", required=True, help="lmms-eval leaf task name, e.g. ocrbench")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--doc-ids", type=int, nargs="+", help="document indices into the evaluated split")
    group.add_argument("--first", type=int, help="shorthand for doc ids 0..N-1")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT, help="thumbnail root directory")
    parser.add_argument("--tasks-path", type=Path, default=DEFAULT_TASKS_PATH, help="extra lmms-eval task YAMLs")
    parser.add_argument("--overwrite", action="store_true", help="rewrite thumbnails that already exist")
    parser.add_argument("--log-level", default="INFO", help="logging level, e.g. DEBUG")
    args = parser.parse_args()

    logging.basicConfig(level=args.log_level.upper(), format="%(levelname)s %(name)s: %(message)s")
    doc_ids = args.doc_ids if args.doc_ids is not None else list(range(args.first))
    summary = build_thumbs(
        args.benchmark,
        doc_ids,
        args.out_root,
        include_path=args.tasks_path,
        overwrite=args.overwrite,
    )
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
