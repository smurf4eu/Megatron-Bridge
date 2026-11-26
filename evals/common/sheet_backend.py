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

"""Read/write one tab of the shared results sheet, either a local xlsx or the shared Google Sheet.

Both backends expose the same 1-indexed cell API, so ``fill_results_sheet.py`` finds rows by benchmark name and columns
by model header without caring where the sheet lives.

Google Sheet access uses a service account (key JSON outside the repo, e.g. ``~/.config/gspread/service_account.json``,
``chmod 600``); the sheet must be shared with the service account's email as Editor.
"""

import os
from typing import Protocol


DEFAULT_SERVICE_ACCOUNT = os.path.expanduser("~/.config/gspread/service_account.json")


class Sheet(Protocol):
    """One worksheet with 1-indexed cells."""

    title: str
    max_row: int
    max_column: int

    def value(self, row: int, col: int): ...

    def write(self, row: int, col: int, value: float, note: str) -> None: ...

    def save(self) -> str: ...


class XlsxSheet:
    """A tab of a local .xlsx file (openpyxl)."""

    def __init__(self, path: str, tab: str, out: str | None = None):
        from openpyxl import load_workbook

        self._wb = load_workbook(path)
        self._ws = self._wb[tab]
        self._out = out or path
        self.title = tab
        self.max_row = self._ws.max_row
        self.max_column = self._ws.max_column

    def value(self, row: int, col: int):
        return self._ws.cell(row, col).value

    def write(self, row: int, col: int, value: float, note: str) -> None:
        from openpyxl.comments import Comment

        cell = self._ws.cell(row, col, value)
        cell.number_format = "0.0"
        cell.comment = Comment(note, "eurovl_bench")

    def save(self) -> str:
        self._wb.save(self._out)
        return self._out


class GoogleSheet:
    """A tab of a Google Sheet. Reads once on open; writes are batched and sent on ``save``."""

    def __init__(self, sheet_id: str, tab: str, service_account: str = DEFAULT_SERVICE_ACCOUNT):
        import gspread

        if not os.path.exists(service_account):
            raise SystemExit(f"Service account key not found: {service_account} (see evals/README.md 'Shared sheet')")
        self._ws = gspread.service_account(filename=service_account).open_by_key(sheet_id).worksheet(tab)
        self._values = self._ws.get_all_values()
        self._updates: list[dict] = []
        self._notes: dict[str, str] = {}
        self.title = tab
        self.max_row = len(self._values)
        self.max_column = max((len(r) for r in self._values), default=0)

    def value(self, row: int, col: int):
        try:
            text = self._values[row - 1][col - 1]
        except IndexError:
            return None
        return text if text != "" else None

    def write(self, row: int, col: int, value: float, note: str) -> None:
        from gspread.utils import rowcol_to_a1

        a1 = rowcol_to_a1(row, col)
        self._updates.append({"range": a1, "values": [[value]]})
        self._notes[a1] = note

    def save(self) -> str:
        if self._updates:
            ranges = [u["range"] for u in self._updates]
            # gspread's batch_update prefixes the sheet name into each dict's "range" in place, so pass copies.
            self._ws.batch_update([dict(u) for u in self._updates], value_input_option="RAW")
            self._ws.batch_format(
                [{"range": a1, "format": {"numberFormat": {"type": "NUMBER", "pattern": "0.0"}}} for a1 in ranges]
            )
            self._ws.update_notes(self._notes)
        return f"https://docs.google.com/spreadsheets/d/{self._ws.spreadsheet_id}/edit#gid={self._ws.id}"
