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

"""Re-score stored lm-eval ``mmlu_prox_lite_<lang>_*`` samples with a lenient answer pattern, with no GPU.

lm-eval's ``custom-extract`` filter only accepts each language's exact template ("Die Antwort ist (C)"). Replies that
end "Die richtige Antwort ist **G**" or "**Válasz: C**" are scored ``[invalid]``. This keeps every stock extraction
and, where the stock filter found nothing, takes the LAST "<answer word> ... (X)" in the reply (answer word in any of
the eight languages, letter A-J upper case only so Hungarian's article "a" never matches). Replies with no answer at
all (reasoning cut at the 2,048-token cap, repetition loops) stay wrong.

v2 (A3, 2026-11-12) adds three answer shapes, tried only when both of the above found nothing; the last one in the
reply wins:

- a LaTeX boxed letter, boxed{X} (e.g. "a helyes válasz: boxed{A}");
- the letter on a later line after an answer word that ends its line with a colon, among the last three non-empty
  lines, written "X." or "X)" so a sentence-initial Hungarian article
  "A" never counts ("a helyes válasz:" then a blank line and "E. 2,26 mm északra", or "**B. Igaz, Igaz**");
- a closing line that is exactly one option, "X. <text>", accepted only when <text> equals option X's own text and
  the line before it is not another option (a reply that ends by listing the options chose nothing).

Several run dirs may be given for one model, joined with commas: for each language the LAST dir that has it wins
(the A3 German re-run with the stop at a line-start "Frage:" overrides the original German samples). Output is a run
directory shaped like an lm-eval one, one task per language::

    <out_dir>/gpu0/<model dir>/results_<stamp>.json                  {"results": {"mmlu_prox_lite_local_de": ...}}
    <out_dir>/gpu0/<model dir>/samples_mmlu_prox_lite_local_de_<stamp>.jsonl

so ``build_site_data.py`` reads it like any other run. Usage::

    python evals/common/rescore_mmlu_prox_lenient.py RUN_DIR[,RUN_DIR...] OUT_DIR [RUN_DIR[,...] OUT_DIR ...]
"""

import argparse
import json
import logging
import re
from collections import defaultdict
from pathlib import Path


LOGGER = logging.getLogger(__name__)
ANSWER_WORD = r"(?:answer|respuesta|resposta|r[ée]ponse|antwort|risposta|odpov[ěe]ď|v[áa]lasz)"
LENIENT = re.compile("(?i:" + ANSWER_WORD + r")[^\n]{0,40}?[\s:*(\[]\**\(?([A-J])\)?(?![A-Za-z])")
SAMPLES = re.compile(r"samples_mmlu_prox_lite_([a-z]{2})_[a-z_]+?_(\d{4}-\d{2}-\d{2}T[\d\-.]+)\.jsonl$")
BOXED = re.compile(r"\\boxed\{\s*\(?([A-J])\)?\s*\}")
NEXT_LINE = re.compile("(?i:" + ANSWER_WORD + r")[^\n]{0,40}?:\**[ \t]*\n(?:[ \t]*\n)*[ \t]*\**\(?([A-J])[.)]")
BARE_OPTION = re.compile(r"^\**\(?([A-J])[.)]\s+(.+?)\**$")
LETTERS = "ABCDEFGHIJ"


def _tail_lines(text: str) -> int:
    """Non-empty lines after a match, not counting the rest of the matched line."""
    return sum(1 for line in text.split("\n")[1:] if line.strip())


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().strip(".").lower()


def lenient_pred(stock: str, raw: str, doc: dict | None = None) -> str:
    """The stock extraction when it found a letter, else the last lenient match, else the v2 shapes, else invalid."""
    if stock != "[invalid]":
        return stock
    matches = LENIENT.findall(raw)
    if matches:
        return matches[-1]
    found = [(m.start(), m.group(1)) for m in BOXED.finditer(raw)]
    # The next-line shape only as the closing answer: an option-by-option analysis cut at the cap names letters
    # after answer words mid-reply without ever concluding.
    found += [(m.start(), m.group(1)) for m in NEXT_LINE.finditer(raw) if _tail_lines(raw[m.end() :]) <= 2]
    lines = [line.strip() for line in raw.strip().split("\n") if line.strip()]
    listing = len(lines) > 1 and BARE_OPTION.match(lines[-2]) is not None
    if doc is not None and lines and not listing and (m := BARE_OPTION.match(lines[-1])):
        letter, text = m.group(1), m.group(2)
        option = doc.get(f"option_{LETTERS.index(letter)}")
        if option is not None and _norm(text) == _norm(option):
            found.append((len(raw), letter))
    return max(found)[1] if found else "[invalid]"


def rescore(run_dirs: list[Path], out_dir: Path) -> dict[str, float]:
    """Re-score every ``mmlu_prox_lite`` sample file under ``run_dirs`` into ``out_dir``.

    Args:
        run_dirs: lm-eval run directories holding ``samples_mmlu_prox_lite_<lang>_<subject>_<stamp>.jsonl`` files;
            for each language the last directory that has it wins.
        out_dir: The new run directory to create (must not exist yet).

    Returns:
        Accuracy in [0, 1] per language task.
    """
    by_lang: dict[str, list[Path]] = {}
    for run_dir in run_dirs:
        found: dict[str, list[Path]] = defaultdict(list)
        for p in sorted(run_dir.rglob("samples_mmlu_prox_lite_*.jsonl")):
            if m := SAMPLES.search(p.name):
                found[m.group(1)].append(p)
        by_lang.update(found)
    files = [p for lang in sorted(by_lang) for p in by_lang[lang]]
    if not files:
        raise FileNotFoundError(f"no mmlu_prox_lite sample files under {run_dirs}")
    model_dir = out_dir / "gpu0" / files[0].parent.name
    model_dir.mkdir(parents=True, exist_ok=False)
    stamp = SAMPLES.search(files[0].name).group(2)
    scores: dict[str, list[float]] = defaultdict(list)
    rows: dict[str, list[dict]] = defaultdict(list)
    for path in files:
        lang = SAMPLES.search(path.name).group(1)
        with path.open() as src:
            for line in src:
                record = json.loads(line)
                stock = record["filtered_resps"]
                stock = stock[0] if isinstance(stock, list) else stock
                raw = record["resps"][0]
                raw = raw[0] if isinstance(raw, list) else raw
                pred = lenient_pred(stock, raw, record.get("doc"))
                score = float(pred == record["target"])
                record["filtered_resps"] = [pred]
                record["exact_match"] = score
                scores[lang].append(score)
                rows[lang].append(record)
    results, n_samples = {}, {}
    for lang in sorted(scores):
        task = f"mmlu_prox_lite_local_{lang}"
        with (model_dir / f"samples_{task}_{stamp}.jsonl").open("w") as dst:
            for doc_id, record in enumerate(rows[lang]):
                record["doc_id"] = doc_id
                dst.write(json.dumps(record) + "\n")
        acc = sum(scores[lang]) / len(scores[lang])
        results[task] = {"alias": task, "exact_match,lenient": acc}
        n_samples[task] = {"original": len(scores[lang]), "effective": len(scores[lang])}
    payload = {
        "results": results,
        "n-samples": n_samples,
        "rescored_from": ",".join(str(d) for d in run_dirs),
        "lenient_version": 2,
    }
    (model_dir / f"results_{stamp}.json").write_text(json.dumps(payload, indent=2))
    return {task: entry["exact_match,lenient"] for task, entry in results.items()}


def main() -> None:
    """Re-score each (run dir, output dir) pair given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pairs", nargs="+", help="RUN_DIR OUT_DIR pairs")
    args = parser.parse_args()
    if len(args.pairs) % 2:
        parser.error("arguments must be RUN_DIR OUT_DIR pairs")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for run, out in zip(args.pairs[::2], args.pairs[1::2]):
        accs = rescore([Path(r) for r in run.split(",")], Path(out))
        mean = 100 * sum(accs.values()) / len(accs)
        LOGGER.info("%s: %d languages, mean %.1f -> %s", run, len(accs), mean, out)


if __name__ == "__main__":
    main()
