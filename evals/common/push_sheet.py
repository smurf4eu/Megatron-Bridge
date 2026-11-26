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

"""Copy tabs of evals/eurovl_benchmark_results.xlsx into the shared Google Sheet, never over other people's edits.

The Google Sheet is the source of truth: colleagues edit it directly and ``fill_results_sheet.py --gsheet`` writes new
scores into it. Pushing a tab replaces it wholesale, so every push is guarded ("pull first"):

  * a tab that does not exist yet is created;
  * an existing tab is pulled first and compared with the snapshot saved at our last push. If it changed since, or we
    have no snapshot for it, the push is refused and the differing cells are printed. Merge those edits into the
    xlsx (or edit the Sheet in place instead), then re-run. ``--force`` overrides this after you have checked;
  * after a successful push the pushed values are saved as the new snapshot.

Copies values, formulas, cell comments as notes, bold, background fills, frozen panes and column widths.

Usage (login node):
  python evals/common/push_sheet.py --gsheet <sheet id> --tabs Multilingual [--xlsx ...] [--force]
"""

import argparse
import json
import os

import gspread
from gspread.utils import rowcol_to_a1
from openpyxl import load_workbook
from sheet_backend import DEFAULT_SERVICE_ACCOUNT


DEFAULT_XLSX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eurovl_benchmark_results.xlsx")
DEFAULT_SNAPSHOT_DIR = "/e/scratch/e-ext-2025e01-100/eurovl/sheet_snapshots"


def hex_to_rgb(hex_color: str) -> dict:
    """Convert an openpyxl ARGB/RGB hex colour to a Sheets API colour dict (0-1 floats)."""
    hex_color = hex_color[-6:]
    return {k: int(hex_color[i : i + 2], 16) / 255 for k, i in (("red", 0), ("green", 2), ("blue", 4))}


def snapshot_path(snapshot_dir: str, sheet_id: str, tab: str) -> str:
    """Location of the values we last pushed for ``tab``."""
    return os.path.join(snapshot_dir, sheet_id, f"{tab}.json")


def diff_values(live: list[list[str]], snapshot: list[list[str]]) -> list[tuple[str, str, str]]:
    """Cells whose displayed value differs between the live tab and the snapshot, as (A1, snapshot, live)."""
    rows = max(len(live), len(snapshot))
    cols = max([len(r) for r in live + snapshot] or [0])
    diffs = []
    for r in range(rows):
        for c in range(cols):
            old = snapshot[r][c] if r < len(snapshot) and c < len(snapshot[r]) else ""
            new = live[r][c] if r < len(live) and c < len(live[r]) else ""
            if old != new:
                diffs.append((rowcol_to_a1(r + 1, c + 1), old, new))
    return diffs


def check_tab_unchanged(book, tab: str, snapshot_file: str) -> bool:
    """Pull the live tab and compare with our last snapshot. True if safe to overwrite (or the tab is new)."""
    try:
        live = book.worksheet(tab).get_all_values()
    except gspread.WorksheetNotFound:
        print(f"{tab}: new tab, nothing to overwrite")
        return True
    if not os.path.exists(snapshot_file):
        print(
            f"{tab}: REFUSED. The tab exists but there is no snapshot of our last push ({snapshot_file}), so edits made in the Sheet cannot be ruled out."
        )
        return False
    diffs = diff_values(live, json.load(open(snapshot_file)))
    if diffs:
        print(f"{tab}: REFUSED. {len(diffs)} cell(s) changed in the Sheet since our last push (showing up to 20):")
        for a1, old, new in diffs[:20]:
            print(f"    {a1}: {old[:60]!r} -> {new[:60]!r}")
        return False
    print(f"{tab}: live tab matches our last push")
    return True


def save_snapshot(book, tab: str, snapshot_file: str) -> None:
    """Record the tab's values as stored by Google after our push."""
    os.makedirs(os.path.dirname(snapshot_file), exist_ok=True)
    json.dump(book.worksheet(tab).get_all_values(), open(snapshot_file, "w"), ensure_ascii=False)


def push_tab(book, ws_x) -> None:
    """Overwrite (or create) the Google Sheet tab named like ``ws_x`` with its values, formulas and formatting."""
    rows, cols = max(ws_x.max_row, 1), max(ws_x.max_column, 1)
    try:
        ws_g = book.worksheet(ws_x.title)
        ws_g.clear()
        ws_g.resize(rows=rows, cols=cols)
    except gspread.WorksheetNotFound:
        ws_g = book.add_worksheet(ws_x.title, rows=rows, cols=cols)

    grid, notes, formats = [], {}, []
    for r in range(1, rows + 1):
        line = []
        for c in range(1, cols + 1):
            cell = ws_x.cell(r, c)
            line.append("" if cell.value is None else cell.value)
            a1 = rowcol_to_a1(r, c)
            if cell.comment:
                notes[a1] = cell.comment.text
            fmt = {}
            if cell.font is not None and cell.font.bold:
                fmt["textFormat"] = {"bold": True}
            rgb = cell.fill.fgColor.rgb if cell.fill is not None and cell.fill.fill_type == "solid" else None
            if isinstance(rgb, str) and rgb not in ("00000000", "FFFFFFFF"):
                fmt["backgroundColor"] = hex_to_rgb(rgb)
            if isinstance(cell.value, float):
                fmt["numberFormat"] = {"type": "NUMBER", "pattern": "0.0"}
            if fmt:
                formats.append({"range": a1, "format": fmt})
        grid.append(line)

    # USER_ENTERED keeps "=IFERROR(AVERAGE(...))" cells as live formulas.
    ws_g.update(grid, "A1", value_input_option="USER_ENTERED")
    if formats:
        ws_g.batch_format(formats)
    if notes:
        ws_g.update_notes(notes)
    if ws_x.freeze_panes:
        frozen = ws_x[ws_x.freeze_panes]
        ws_g.freeze(rows=frozen.row - 1, cols=frozen.column - 1)
    width_requests = []
    for letter, dim in ws_x.column_dimensions.items():
        if dim.width:
            col = ws_x[f"{letter}1"].column
            width_requests.append(
                {
                    "updateDimensionProperties": {
                        "range": {
                            "sheetId": ws_g.id,
                            "dimension": "COLUMNS",
                            "startIndex": col - 1,
                            "endIndex": col,
                        },
                        "properties": {"pixelSize": int(dim.width * 7)},
                        "fields": "pixelSize",
                    }
                }
            )
    if width_requests:
        # One batch_update call for every column width, instead of one call per column: the latter blew through
        # the Sheets API's per-minute write-request quota on wide tabs (Multilingual has 29 columns).
        ws_g.spreadsheet.batch_update({"requests": width_requests})
    print(f"{ws_x.title}: {rows} rows x {cols} cols, {len(notes)} notes, {len(formats)} formatted cells")


def main() -> None:
    """Push the selected xlsx tabs into the Google Sheet, refusing tabs that were edited since our last push."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gsheet", required=True, help="Google Sheet id (the part of the URL after /d/)")
    parser.add_argument("--xlsx", default=DEFAULT_XLSX)
    parser.add_argument("--tabs", required=True, help="Comma-separated tabs to push (explicit on purpose)")
    parser.add_argument("--service_account", default=DEFAULT_SERVICE_ACCOUNT)
    parser.add_argument(
        "--snapshot_dir", default=DEFAULT_SNAPSHOT_DIR, help="Where the values of our last push are kept"
    )
    parser.add_argument("--force", action="store_true", help="Overwrite even if the tab changed since our last push")
    args = parser.parse_args()

    if not os.path.exists(args.service_account):
        raise SystemExit(f"Service account key not found: {args.service_account} (see evals/README.md 'Shared sheet')")
    book = gspread.service_account(filename=args.service_account).open_by_key(args.gsheet)
    wb = load_workbook(args.xlsx)
    tabs = args.tabs.split(",")
    unknown = [t for t in tabs if t not in wb.sheetnames]
    if unknown:
        raise SystemExit(f"Tabs not in {args.xlsx}: {unknown}")

    # Pull first: check every tab before touching any of them.
    refused = [t for t in tabs if not check_tab_unchanged(book, t, snapshot_path(args.snapshot_dir, args.gsheet, t))]
    if refused and not args.force:
        raise SystemExit(
            f"Nothing pushed. Refused tabs: {refused}. Merge the Sheet edits first, or re-run with --force after checking."
        )

    for tab in tabs:
        push_tab(book, wb[tab])
        save_snapshot(book, tab, snapshot_path(args.snapshot_dir, args.gsheet, tab))
    # Drop the empty default tab of a freshly created spreadsheet.
    for ws in book.worksheets():
        if ws.title in ("Sheet1", "Folha1", "Hoja1") and ws.title not in wb.sheetnames and len(book.worksheets()) > 1:
            book.del_worksheet(ws)
    print(f"done: https://docs.google.com/spreadsheets/d/{args.gsheet}/edit")


if __name__ == "__main__":
    main()
