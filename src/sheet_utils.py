# src/sheet_utils.py
from __future__ import annotations

import time
import logging
from typing import Sequence, Any

import gspread
from gspread.exceptions import WorksheetNotFound
from google.oauth2.service_account import Credentials
import pandas as pd

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]


def init_sheet(service_account_file: str, sheet_url: str):
    """
    Initialize Google Sheets client (modern auth) and open the spreadsheet by URL.
    """
    try:
        creds = Credentials.from_service_account_file(service_account_file, scopes=SCOPES)
        gc = gspread.authorize(creds)
        return gc.open_by_url(sheet_url)
    except Exception as e:
        logging.error(f"Google Sheets Init Error: {e}")
        raise


def ensure_worksheet(sheet, sheet_name: str, rows: int = 1000, cols: int = 26):
    """
    Get a worksheet by name; create it if missing.
    """
    try:
        return sheet.worksheet(sheet_name)
    except WorksheetNotFound:
        logging.info(f"Worksheet '{sheet_name}' not found — creating it.")
        return sheet.add_worksheet(title=sheet_name, rows=str(rows), cols=str(cols))


def get_last_lessons(sheet, limit: int = 5) -> str:
    """
    Fetch the last few 'Lessons Learned' entries from the 'EOD Review' tab.
    Assumes lessons are in column E (index 4).
    """
    try:
        ws = ensure_worksheet(sheet, "EOD Review")
        data = ws.get_all_values()

        if not data:
            return ""

        # If the first row looks like headers, skip it.
        rows = data
        if data and any("lesson" in c.lower() for c in data[0]):
            rows = data[1:]

        lessons = [row[4] for row in rows[-limit:] if len(row) > 4 and row[4].strip()]
        return " | ".join(lessons)
    except Exception as e:
        logging.error(f"Google Sheets Fetch Error: {e}")
        return ""


def append_to_sheet(
    sheet,
    row: Sequence[Any],
    sheet_name: str = "Morning Prep",
    tries: int = 3,
    value_input_option: str = "RAW",
) -> bool:
    """
    Append a row to a worksheet with simple retry logic.

    - Accepts either a list/tuple or a scalar (wrapped into a single-cell row).
    - Creates the worksheet automatically if missing.
    - Uses value_input_option='RAW' by default to avoid Sheets auto-formatting.
    """
    if not isinstance(row, (list, tuple)):
        row = [row]

    for attempt in range(1, tries + 1):
        try:
            ws = ensure_worksheet(sheet, sheet_name)
            ws.append_row(list(row), value_input_option=value_input_option)
            logging.info(f"✅ Row appended to '{sheet_name}': {row}")
            return True
        except Exception as e:
            logging.error(f"❌ Append attempt {attempt} to '{sheet_name}' failed: {e}")
            if attempt < tries:
                time.sleep(attempt)  # simple backoff
            else:
                return False


def backup_sheet(sheet, backup_path: str, sheet_name: str = "Morning Prep"):
    """
    Backup a specific Google Sheet tab as CSV locally.
    """
    try:
        ws = ensure_worksheet(sheet, sheet_name)
        data = ws.get_all_values()
        df = pd.DataFrame(data)
        df.to_csv(backup_path, index=False, encoding="utf-8")
        logging.info(f"Google Sheets Backup Complete -> {sheet_name} -> {backup_path}")
    except Exception as e:
        logging.error(f"Backup Error: {e}")
