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

"""Bundle the dashboard's traces for publishing: one file per (model, checkpoint), thumbnails stored once.

An Artifact version holds at most 511 files and 256 MB. One inlined trace per (model, checkpoint,
benchmark) hit both limits at ~500 files: every trace carried base64 copies of its docs' thumbnails,
and the same doc's thumbnail was repeated in the trace of every model paired on it. This writes

* ``tb/<model>__it<iteration>.json``: ``{benchmark slug: trace}`` for every trace of that checkpoint,
  thumbnails left as their ``thumbs/<bench>/<doc>.webp`` paths;
* ``th/<benchmark slug>.json``: ``{thumb path: data: URI}`` for the thumbnails some trace references;
* ``tb/_build_report.json``: the exporter's report, with the traces of runs marked
  ``publish_traces: false`` in ``runs.yaml`` moved from ``written`` to ``skipped`` (the page greys
  those benchmarks out instead of fetching a bundle that is not there). Their bundles are not
  written, and a stale one is deleted, so their scores stay on the page but their traces do not.

``index.html`` loads a checkpoint's bundle once, then the benchmark's thumbnail file, and resolves the
paths. Input is ``data/traces_raw/`` (the exporter's un-inlined output).

Usage: python evals/common/bundle_traces.py [--data evals/site/data]
"""

import argparse
import base64
import io
import json
import logging
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml
from PIL import Image
from site_cache import CACHE_DIRNAME, JsonCache, fingerprint, key_of


LOGGER = logging.getLogger("bundle_traces")
NAME = re.compile(r"^(?P<model>.+)__it(?P<it>[^_]+)__(?P<bench>.+)\.json$")
MIME = {".webp": "image/webp", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


def _thumb_paths(node, out: set) -> None:
    """Collect every relative ``thumb`` path in a trace (docs may nest, e.g. multi-image panels)."""
    if isinstance(node, dict):
        t = node.get("thumb")
        if isinstance(t, str) and t and not t.startswith(("data:", "http:", "https:")):
            out.add(t.lstrip("./"))
        for v in node.values():
            _thumb_paths(v, out)
    elif isinstance(node, list):
        for v in node:
            _thumb_paths(v, out)


def _data_uri(img: Path, max_side: int, quality: int) -> str:
    """The thumbnail as a ``data:`` URI, re-encoded as WebP at ``quality`` with its longest side capped
    at ``max_side`` (0 = the stored bytes as they are). The stored thumbs/ files are never modified."""
    if not max_side:
        return (
            f"data:{MIME.get(img.suffix.lower(), 'image/webp')};base64," + base64.b64encode(img.read_bytes()).decode()
        )
    im = Image.open(img)
    im = im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "WEBP", quality=quality, method=6)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def unpublished_models(manifest: Path) -> set[str]:
    """``family/run`` ids of the runs whose traces are not published (``publish_traces: false``)."""
    out = set()
    for family in (yaml.safe_load(manifest.read_text()) or {}).get("families") or []:
        for run in family.get("runs") or []:
            if run.get("publish_traces") is False:
                out.add(f"{family['id']}/{run['id']}")
    return out


def main(argv: list[str] | None = None) -> int:
    """Write ``tb/`` and ``th/`` from ``traces_raw/``. Returns the process exit code."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "site" / "data")
    ap.add_argument("--max-side", type=int, default=512, help="longest thumbnail side in the bundle (0 = as stored)")
    ap.add_argument("--quality", type=int, default=60, help="WebP quality of re-encoded thumbnails")
    ap.add_argument("--no-cache", action="store_true", help="re-encode every thumbnail (ignore data/.cache/th_uri/)")
    ap.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "site" / "runs.yaml",
        help="runs.yaml, read for publish_traces: false",
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr)

    raw, tb, th = args.data / "traces_raw", args.data / "tb", args.data / "th"
    tb.mkdir(exist_ok=True)
    th.mkdir(exist_ok=True)
    hidden = unpublished_models(args.manifest)
    hidden_prefixes = tuple(model.replace("/", "__") + "__it" for model in hidden)
    dropped = 0
    bundles: dict[str, dict] = defaultdict(dict)
    thumbs: dict[str, set] = defaultdict(set)
    for f in sorted(raw.glob("*.json")):
        if f.name.startswith("_"):
            continue
        m = NAME.match(f.name)
        if not m:
            LOGGER.warning("unrecognised trace name, skipped: %s", f.name)
            continue
        if f.name.startswith(hidden_prefixes):
            dropped += 1
            continue
        trace = json.loads(f.read_text())
        bundles[f"{m['model']}__it{m['it']}"][m["bench"]] = trace
        _thumb_paths(trace, thumbs[m["bench"]])

    for name, content in bundles.items():
        (tb / f"{name}.json").write_text(json.dumps(content, separators=(",", ":")))
    for stale in tb.glob("*.json"):
        if stale.name.startswith(hidden_prefixes):
            stale.unlink()
            LOGGER.info("removed the bundle of an unpublished run: %s", stale.name)
    missing = encoded = 0
    for bench, paths in thumbs.items():
        # Re-encoding ~20k thumbnails at WebP method 6 dominated this script; an encoded URI is reused
        # while the stored thumbnail's size and mtime and the encoding settings are unchanged.
        cache = JsonCache(args.data / CACHE_DIRNAME / "th_uri" / f"{bench}.json", enabled=not args.no_cache)
        out = {}
        for p in sorted(paths):
            img = args.data / p
            if not img.is_file():
                missing += 1
                continue
            key = key_of(p, fingerprint([img])[0][1:], args.max_side, args.quality)  # relative path: any data dir
            uri = cache.get(key)
            if uri is None:
                uri = _data_uri(img, args.max_side, args.quality)
                cache.put(key, uri)
                encoded += 1
            out[p] = uri
        cache.save()
        (th / f"{bench}.json").write_text(json.dumps(out, separators=(",", ":")))
    for stale in th.glob("*.json"):
        if stale.stem not in thumbs:  # only an unpublished run's traces referenced this benchmark's images
            stale.unlink()
            LOGGER.info("removed a thumbnail file no published trace references: %s", stale.name)
    report = raw / "_build_report.json"
    if report.is_file():
        payload = json.loads(report.read_text())
        if hidden:
            kept = []
            for entry in payload.get("written") or []:
                if str(entry.get("trace", "")).split("@", 1)[0] in hidden:
                    payload.setdefault("skipped", []).append(
                        {"trace": entry["trace"], "reason": "traces not published for this run (artifact size cap)"}
                    )
                else:
                    kept.append(entry)
            payload["written"] = kept
        (tb / "_build_report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
    n_traces = sum(len(b) for b in bundles.values())
    n_thumbs = sum(len(p) for p in thumbs.values())
    LOGGER.info(
        "%d traces -> %d bundles; %d thumbnails (once each, %d newly encoded) -> %d files; %d missing images; "
        "%d trace(s) of %d unpublished run(s) left out",
        n_traces,
        len(bundles),
        n_thumbs,
        encoded,
        len(thumbs),
        missing,
        dropped,
        len(hidden),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
