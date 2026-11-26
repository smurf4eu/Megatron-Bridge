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

"""Split stored Global-MMLU EU-13 results into culturally-sensitive (CS) and culturally-agnostic (CA) scores, no GPU.

Global-MMLU (CohereLabs) annotates a subset of MMLU questions per language: ``CS`` needs cultural, regional or
dialect knowledge, ``CA`` does not; the rest (``-``) is unannotated. Every stored ``global_mmlu_prefixed_<lang>``
sample carries its doc's ``cultural_sensitivity_label`` and its ``acc``, so this re-reads them and writes a run
directory shaped like an lm-eval one::

    <out_dir>/gpu0/rescore/results_<stamp>.json      {"results": {"global_mmlu_cs_eu13": {"acc,none": ...}, ...}}
    <out_dir>/gpu0/rescore/samples_global_mmlu_{cs,ca}_<lang>_<stamp>.jsonl

``global_mmlu_{cs,ca}_eu13`` is the macro mean over the languages found (13 expected); per-language tasks are
written too. Usage::

    python evals/common/rescore_global_mmlu_cs.py RUN_DIR OUT_DIR [RUN_DIR OUT_DIR ...]
"""

import argparse
import json
import logging
import re
from datetime import datetime
from pathlib import Path


LOGGER = logging.getLogger(__name__)
SAMPLES_RE = re.compile(r"^samples_global_mmlu_prefixed_(?P<lang>[a-z]{2})_\d{4}-\d{2}-\d{2}T[0-9.\-]+\.jsonl$")
LABELS = {"CS": "cs", "CA": "ca"}


def rescore(run_dir: Path, out_dir: Path) -> dict:
    """Write the CS/CA split of one run's Global-MMLU samples; returns the results payload."""
    by_lang: dict[str, list[dict]] = {}
    for path in sorted(run_dir.glob("gpu*/*/samples_global_mmlu_prefixed_*.jsonl")):
        match = SAMPLES_RE.match(path.name)
        if match:
            by_lang[match["lang"]] = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    if not by_lang:
        raise SystemExit(f"no global_mmlu_prefixed samples under {run_dir}")
    stamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S.%f")
    dest = out_dir / "gpu0" / "rescore"
    dest.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    for label, short in LABELS.items():
        per_lang = {}
        for lang, records in sorted(by_lang.items()):
            kept = [r for r in records if r["doc"].get("cultural_sensitivity_label") == label]
            if not kept:
                continue
            task = f"global_mmlu_{short}_{lang}"
            per_lang[lang] = sum(float(r["acc"]) for r in kept) / len(kept)
            results[task] = {"acc,none": per_lang[lang], "n": len(kept)}
            with (dest / f"samples_{task}_{stamp}.jsonl").open("w", encoding="utf-8") as fh:
                for r in kept:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        results[f"global_mmlu_{short}_eu13"] = {
            "acc,none": sum(per_lang.values()) / len(per_lang),
            "languages": len(per_lang),
        }
    payload = {"results": results, "config": {"source_run": str(run_dir), "script": Path(__file__).name}}
    (dest / f"results_{stamp}.json").write_text(json.dumps(payload, indent=2))
    LOGGER.info("%s: CS %.2f, CA %.2f over %d languages -> %s", run_dir.name,
                100 * results["global_mmlu_cs_eu13"]["acc,none"], 100 * results["global_mmlu_ca_eu13"]["acc,none"],
                len(by_lang), out_dir)  # fmt: skip
    return payload


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pairs", nargs="+", help="RUN_DIR OUT_DIR pairs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if len(args.pairs) % 2:
        parser.error("expected RUN_DIR OUT_DIR pairs")
    for run_dir, out_dir in zip(args.pairs[::2], args.pairs[1::2]):
        rescore(Path(run_dir), Path(out_dir))


if __name__ == "__main__":
    main()
