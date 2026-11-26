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

"""Re-score stored lm-eval ``gsm8k`` samples as ``gsm8k_digit``, with no GPU.

lm-eval's stock ``flexible-extract`` regex ``(-?[$0-9.,]{2,})|(-?[0-9]+)`` takes the LAST match, and the
LaTeX display delimiter ``$$`` matches it. A reply ending ``\\boxed{109}\\n$$`` therefore extracts
``$$`` and scores 0 (54/1319 of Qwen3-1.7B's answers). ``gsm8k_digit`` uses the digit-requiring
pattern already used for MGSM EU-4, ``(-?[$0-9.,]*[0-9][$0-9.,]*)``, and lm-eval's own ``exact_match``
settings for gsm8k. Everything else (generations, few-shot, prompt) is the stored run.

For each ``samples_gsm8k_<ISO>.jsonl`` it writes, in the SAME directory::

    samples_gsm8k_digit_<ISO>.jsonl
    results_gsm8k_digit_<ISO>.json        {"results": {"gsm8k_digit": {"exact_match,flexible-extract": ...}}}

Before writing, the stock pattern is re-applied and must reproduce the stored per-doc
``exact_match`` exactly; a file that does not reproduce is skipped. Usage::

    python evals/common/rescore_gsm8k_digit.py [--dry-run] SAMPLES_JSONL [SAMPLES_JSONL ...]
"""

import argparse
import json
import logging
import re
from pathlib import Path


LOGGER = logging.getLogger(__name__)
STOCK = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")
DIGIT = re.compile(r"(-?[$0-9.,]*[0-9][$0-9.,]*)")
# lm-eval gsm8k metric_list: ignore_case, regexes_to_ignore [",", "\$", "(?s).*#### ", "\.$"].
IGNORE = [re.compile(p) for p in (r",", r"\$", r"(?s).*#### ", r"\.$")]


def extract(pattern: re.Pattern, response: str) -> str:
    """lm-eval ``RegexFilter`` with ``group_select=-1`` followed by ``take_first``."""
    matches = pattern.findall(response)
    if not matches:
        return "[invalid]"
    match = matches[-1]
    if isinstance(match, tuple):
        match = [m for m in match if m]
        match = match[0] if match else "[invalid]"
    return match.strip()


def _normalise(text: str) -> str:
    for pattern in IGNORE:
        text = pattern.sub("", text)
    return text.lower()


def exact_match(prediction: str, target: str) -> float:
    """lm-eval ``exact_match`` with gsm8k's ignore settings."""
    return float(_normalise(prediction) == _normalise(target))


def rescore(samples_path: Path, *, dry_run: bool) -> tuple[float, float, int] | None:
    """Re-score one file; returns (stock score, digit score, docs changed) or None if stock did not reproduce."""
    iso = samples_path.stem.removeprefix("samples_gsm8k_")
    records = [json.loads(line) for line in samples_path.open()]
    flexible = [r for r in records if r.get("filter") == "flexible-extract"]
    if not flexible:
        LOGGER.warning("%s: no flexible-extract records, skipped", samples_path)
        return None
    out, stock_total, digit_total, changed = [], 0.0, 0.0, 0
    for record in flexible:
        response = record["resps"][0][0]
        target = record["target"]
        stock = exact_match(extract(STOCK, response), target)
        if stock != record["exact_match"]:
            LOGGER.error(
                "%s doc %s: stock re-score %s != stored %s, skipped",
                samples_path,
                record["doc_id"],
                stock,
                record["exact_match"],
            )
            return None
        prediction = extract(DIGIT, response)
        score = exact_match(prediction, target)
        changed += score != stock
        stock_total += stock
        digit_total += score
        out.append({**record, "filtered_resps": [prediction], "exact_match": score})
    n = len(flexible)
    if not dry_run:
        with (samples_path.parent / f"samples_gsm8k_digit_{iso}.jsonl").open("w") as dst:
            for record in out:
                dst.write(json.dumps(record) + "\n")
        payload = {
            "results": {
                "gsm8k_digit": {
                    "alias": "gsm8k_digit",
                    "sample_len": n,
                    "exact_match,flexible-extract": digit_total / n,
                }
            },
            "n-samples": {"gsm8k_digit": {"original": n, "effective": n}},
            "rescored_from": str(samples_path),
        }
        (samples_path.parent / f"results_gsm8k_digit_{iso}.json").write_text(json.dumps(payload, indent=2))
    return stock_total / n, digit_total / n, changed


def main() -> None:
    """Re-score every samples file given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="validate and report, write nothing")
    parser.add_argument("samples", nargs="+", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for path in args.samples:
        result = rescore(path, dry_run=args.dry_run)
        if result:
            LOGGER.info("%.4f -> %.4f  (%3d docs changed)  %s", *result, path)


if __name__ == "__main__":
    main()
