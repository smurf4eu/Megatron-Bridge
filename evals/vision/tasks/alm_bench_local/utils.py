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

r"""ALM-Bench restricted to the 24 EU official languages, scored as multiple choice without a judge.

No upstream task exists in lmms-eval or VLMEvalKit, so this is a custom task over
`sonalsannigrahi/alm-bench-lang-split` (user decision 2026-09-15: multiple-choice only, rule-scored,
per-language plus an EU mean). That split of the dataset is already 100% `Multiple Choice Questions`, so
nothing has to be filtered by question type and no judge path exists to fall into.

**Answer/option format.** Each row's answer field is `<correct answer> (<localized "Options">: a, b, c, d)`.
The marker word is translated per language (Options / Možnosti / Optionen / Επιλογές / Għażliet / ...), so the
parser keys on the SHAPE -- a trailing parenthesis whose contents start `word:` -- rather than on knowing 24
translations. All 1396 EU rows parse this way.

**Aligning the gold answer to an option.** The gold text is not always a byte-identical copy of its option.
Measured over all 1396 EU rows: 967 match exactly, 286 more after normalisation (NFKC, casefold, collapsed
whitespace, trailing punctuation), 55 more by prefix, and **88 (6%) cannot be aligned at all** because the gold
is a genuine paraphrase of the option (e.g. Bulgarian "костюми се отличават със сложни бродерии" vs the option
"костюми включват сложни бродерии"). Those 88 are DROPPED rather than guessed: a fuzzy match could silently
mark a wrong option correct, and counting them wrong would charge the model for a dataset defect. The count
dropped per language is logged at load time so the exclusion is visible, not silent.

**Options MUST be shuffled.** The dataset lists the correct answer FIRST, so without shuffling 96% of gold
answers are option A (Dutch/Finnish/German: 100%). A model that always replies "A" would score ~96% and the
benchmark would measure position bias rather than understanding -- the first run of this task scored 67.7 that
way and was withdrawn. `alm_bench_process_docs` therefore shuffles each row's options with a per-row seed
derived from its ID, so the order is scrambled but identical across models and reruns (two checkpoints are
always compared on the same arrangement).

Note ~52 rows split into other than four options because an option itself contains a comma; they are kept
(the gold still aligns), they simply have a different number of choices.
"""

import hashlib
import random
import re
import string
import unicodedata
from typing import Any

import datasets


# The 24 official EU languages, as this dataset's split names spell them.
EU_LANGUAGES = [
    "Bulgarian",
    "Croatian",
    "Czech",
    "Danish",
    "Dutch",
    "English",
    "Estonian",
    "Finnish",
    "French",
    "German",
    "Greek",
    "Hungarian",
    "Irish",
    "Italian",
    "Latvian",
    "Lithuanian",
    "Maltese",
    "Polish",
    "Portuguese",
    "Romanian",
    "Slovak",
    "Slovenian",
    "Spanish",
    "Swedish",
]

# A-Z, not just A-H: commas inside an option split it into extra pieces, so a row can carry up to 13
# "options" (measured across the 24 EU splits: 1344 rows have 4, but some have 5-8, 10, even 13).
# An 8-letter alphabet raised IndexError in doc_to_text on those rows (job 2165651).
LETTERS = string.ascii_uppercase
_ANSWER_RE = re.compile(r"^(.*?)\s*\([^:]{2,30}:\s*(.+)\)\s*$", re.DOTALL)


def _normalize(text: str) -> str:
    """Casefold, NFKC-normalise, collapse whitespace and strip trailing punctuation."""
    text = unicodedata.normalize("NFKC", str(text)).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"[\s.,;:!?\"'’«»]+$", "", text)


def parse_answer_field(raw: str) -> tuple[str, list[str]] | None:
    """Split `<gold> (<localized Options>: a, b, c, ...)` into (gold, options), or None if unparseable."""
    match = _ANSWER_RE.match(str(raw).strip())
    if not match:
        return None
    gold = match.group(1).strip()
    options = [o.strip() for o in match.group(2).split(",") if o.strip()]
    return (gold, options) if gold and len(options) >= 2 else None


def align_gold(gold: str, options: list[str]) -> int | None:
    """Index of the option the gold answer refers to: exact, then normalised, then prefix. None if unalignable."""
    if gold in options:
        return options.index(gold)
    norm_gold, norm_options = _normalize(gold), [_normalize(o) for o in options]
    if norm_gold in norm_options:
        return norm_options.index(norm_gold)
    for i, option in enumerate(norm_options):
        if option and norm_gold and (option.startswith(norm_gold[:40]) or norm_gold.startswith(option[:40])):
            return i
    return None


def alm_bench_process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    """Attach parsed options and the gold letter; drop rows whose gold cannot be aligned to an option."""
    keep, options_col, letter_col = [], [], []
    for row in dataset:
        parsed = parse_answer_field(row["Translated_Answer"])
        index = align_gold(*parsed) if parsed else None
        keep.append(index is not None)
        if index is None:
            options_col.append(parsed[1] if parsed else [])
            letter_col.append("")
            continue
        # Deterministic per-row shuffle: seeded from the row ID so the arrangement is scrambled relative to
        # the dataset's answer-first ordering, yet identical across models and reruns.
        options = list(parsed[1])
        gold_text = options[index]
        seed = int(hashlib.sha256(str(row.get("ID", "")).encode()).hexdigest()[:16], 16)
        random.Random(seed).shuffle(options)
        options_col.append(options)
        letter_col.append(LETTERS[options.index(gold_text)])

    language = str(dataset[0]["Language"]) if len(dataset) else "?"
    dropped = len(keep) - sum(keep)
    print(
        f"[alm_bench] {language}: kept {sum(keep)}/{len(keep)} docs ({dropped} gold answers unalignable)", flush=True
    )

    dataset = dataset.add_column("alm_options", options_col).add_column("alm_answer_letter", letter_col)
    return dataset.filter(lambda _, i: keep[i], with_indices=True)


def alm_bench_doc_to_visual(doc: dict[str, Any]) -> list:
    """The image column is named `file_name` in this dataset but holds the decoded image."""
    return [doc["file_name"].convert("RGB")]


def alm_bench_doc_to_text(doc: dict[str, Any], lmms_eval_specific_kwargs=None) -> str:
    """Question and lettered options, both in the target language, with an answer-letter instruction."""
    choices = "\n".join(f"{LETTERS[i]}. {opt}" for i, opt in enumerate(doc["alm_options"]))
    return f"{str(doc['Translated_Question']).strip()}\n{choices}\nAnswer with the option's letter only."


def alm_bench_process_results(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    """Rule-based letter extraction: a leading letter, `(A)`/`A.`/`A:` forms, else the first option matched by text."""
    response = str(results[0] if results else "").strip()
    valid = LETTERS[: len(doc["alm_options"])]

    predicted = None
    match = re.match(rf"^[\s(\[]*([{valid}])\b[).:,\s\]]*", response, re.IGNORECASE)
    if match:
        predicted = match.group(1).upper()
    else:
        match = re.search(rf"\b([{valid}])[).:]", response, re.IGNORECASE)
        if match:
            predicted = match.group(1).upper()
        else:  # last resort: the model restated an option instead of its letter
            norm_response = _normalize(response)
            for i, option in enumerate(doc["alm_options"]):
                if norm_response and _normalize(option) == norm_response:
                    predicted = LETTERS[i]
                    break

    return {"alm_bench_acc": 1.0 if predicted == doc["alm_answer_letter"] else 0.0}
