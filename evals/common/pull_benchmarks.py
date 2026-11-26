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

"""Write evals/BENCHMARKS.md from the shared Google Sheet (tabs "Benchmarks" and "Multilingual").

The Sheet is the source of truth for the benchmark list: colleagues edit statuses, reasons and rows there. This script
only reads the Sheet and overwrites the markdown mirror, so pushing a regenerated tab can never erase Sheet edits.
Orange benchmark names (multilingual) get a 🟠 prefix; status counts are recomputed from the rows.

Usage (login node):
  python evals/common/pull_benchmarks.py --gsheet <sheet id> [--out evals/BENCHMARKS.md]
"""

import argparse
import os
from collections import Counter

import gspread
from sheet_backend import DEFAULT_SERVICE_ACCOUNT


DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "BENCHMARKS.md")

INTRO = [
    "# EuroVL benchmark suite",
    "",
    "> Generated from the shared Google Sheet by `evals/common/pull_benchmarks.py`. Edit the Sheet, not this file.",
    "",
    "What each benchmark measures, whether it already runs end-to-end in our pipeline, and if not, why not yet.",
    "**Verified** means a full run went through our pipeline (`evals/vision` lmms-eval + vLLM, `evals/text` lm-eval +",
    "vLLM, or `evals/caption_judge`) and the Qwen3-VL-2B-Instruct replication was checked against its published score.",
    "",
]


def md_cell(text: str) -> str:
    """Escape a cell value for a markdown table."""
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def is_orange(color: dict | None) -> bool:
    """Multilingual highlight (F9CB9C) in Sheets API 0-1 floats."""
    if not color:
        return False
    return color.get("red", 0) > 0.9 and 0.7 < color.get("green", 0) < 0.85 and 0.5 < color.get("blue", 0) < 0.7


def benchmarks_section(book) -> list[str]:
    """Legend with recomputed counts, then one table per category."""
    ws = book.worksheet("Benchmarks")
    vals = ws.get_all_values()
    header_idx = next(i for i, r in enumerate(vals) if r and r[0] == "Category")
    header = vals[header_idx]
    legend = [r for r in vals[1:header_idx] if r and r[0]]
    data = vals[header_idx + 1 :]

    meta = book.fetch_sheet_metadata(
        {
            "includeGridData": "true",
            "ranges": f"Benchmarks!B{header_idx + 2}:B{len(vals)}",
            "fields": "sheets(data(rowData(values(userEnteredFormat(backgroundColor)))))",
        }
    )
    row_data = meta["sheets"][0]["data"][0].get("rowData", [])
    orange = [
        is_orange((row.get("values") or [{}])[0].get("userEnteredFormat", {}).get("backgroundColor"))
        for row in row_data
    ]

    status_col = header.index("Status")
    counts = Counter(r[status_col] for r in data if len(r) > status_col and r[1])
    out = ["## Status tags", "", "| Tag | Meaning | # |", "|---|---|---|"]
    for tag, meaning in (r[:2] for r in legend):
        count = "" if tag.startswith("🟠") else counts.get(tag, 0)
        out.append(f"| {md_cell(tag)} | {md_cell(meaning)} | {count} |")

    category = None
    for i, row in enumerate(data):
        row = row + [""] * (len(header) - len(row))
        if not row[1]:
            continue
        if row[0]:
            category = row[0]
            out += [
                "",
                f"## {md_cell(category)}",
                "",
                "| " + " | ".join(md_cell(h) for h in header[1:]) + " |",
                "|" + "---|" * (len(header) - 1),
            ]
        name = f"🟠 {row[1]}" if i < len(orange) and orange[i] else row[1]
        out.append("| " + " | ".join(md_cell(c) for c in [name] + row[2 : len(header)]) + " |")
    return out


def multilingual_section(book) -> list[str]:
    """Coverage table, training-data rows and footnotes from the Multilingual tab, as laid out in the Sheet."""
    try:
        vals = book.worksheet("Multilingual").get_all_values()
    except gspread.WorksheetNotFound:
        return []
    header_idx = next(i for i, r in enumerate(vals) if r and r[0] == "Benchmark")
    width = len(vals[header_idx])
    notes_above = [r[0] for r in vals[:header_idx] if r and r[0]]
    out = (
        ["", "## Multilingual coverage", ""]
        + notes_above
        + ["", "| " + " | ".join(md_cell(h) for h in vals[header_idx]) + " |", "|" + "---|" * width]
    )
    trailing_notes = []
    for row in vals[header_idx + 1 :]:
        row = row + [""] * (width - len(row))
        if not any(row):
            continue
        if not any(row[1:]):
            trailing_notes.append(row[0])
            continue
        label = f"**{md_cell(row[0])}**" if not row[1] or row[2] == "language_counts.md" else md_cell(row[0])
        out.append("| " + " | ".join([label] + [md_cell(c) for c in row[1:width]]) + " |")
    if trailing_notes:
        out += [""] + trailing_notes
    return out


def main() -> None:
    """Pull the Benchmarks and Multilingual tabs and overwrite the markdown mirror."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gsheet", required=True, help="Google Sheet id (the part of the URL after /d/)")
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--service_account", default=DEFAULT_SERVICE_ACCOUNT)
    args = parser.parse_args()

    if not os.path.exists(args.service_account):
        raise SystemExit(f"Service account key not found: {args.service_account} (see evals/README.md 'Shared sheet')")
    book = gspread.service_account(filename=args.service_account).open_by_key(args.gsheet)
    lines = INTRO + benchmarks_section(book) + multilingual_section(book)
    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {args.out} ({len(lines)} lines) from https://docs.google.com/spreadsheets/d/{args.gsheet}/edit")


if __name__ == "__main__":
    main()
