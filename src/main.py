# src/main.py
"""
Institutional Trading Assistant — MAIN ENTRY (G7FX-grade)
---------------------------------------------------------
This version integrates:
• Step 5 (TSV/SCSS + OCR) context with tags + ATR
• Institutional "Chart Insights" (last 50 rows per TSV) → Column E
• News-aware Scenarios → Column F
• Tactical Focus (+ Step 5 tags inline) → Column G
• Google Sheets append with payload safety + PDF (rolling daily)

Design goals:
• Robust, explicit step logging for easy diagnostics
• Safe defaults and defensive guards to prevent unbound variables
• Clean, institutional summaries geared to G7FX methodology
"""

import argparse
import logging
import glob
import os
import re
import shutil
import sys
from datetime import datetime
from typing import Optional, Dict, Any

import pandas as pd  # required for Chart Insights

# ------------ External project modules ------------
from config_loader import load_config
from gpt_utils import (
    init_openai,
    generate_evening_review,
    generate_morning_prep_institutional,
    generate_column_C_context,
    generate_column_B_lessons,
    generate_scenarios_with_news,
    generate_chart_insights, 
)
from sheet_utils import init_sheet, append_to_sheet, backup_sheet, get_last_lessons
from pdf_utils import append_to_pdf  # signature: append_to_pdf(text, img_path, pdf_path)
from scheduler import start_scheduler
from sierra_ws import start_websocket
from event_engine import calculate_atr
from parser_utils import parse_sierra_files  # optional (debug/validation)
from news_utils import get_event_timeline
from step5_context import step_5_extract_context

# Ensure logs/ exists
os.makedirs("logs", exist_ok=True)

# ------------ Logging setup ------------
logging.basicConfig(
    filename="logs/system.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


# =================================================
# Utility helpers
# =================================================
def _resolve_date_placeholder(path_like: Optional[str], date_str: str) -> Optional[str]:
    """Replace {DATE}/{TODAY} placeholders with YYYY-MM-DD in config paths."""
    if not path_like:
        return None
    for token in ("{DATE}", "${DATE}", "{TODAY}", "${TODAY}"):
        path_like = path_like.replace(token, date_str)
    return path_like


def _safe_bool(cfg: Dict[str, Any], key: str, default: bool = False) -> bool:
    val = cfg.get(key, default)
    if isinstance(val, str):
        return val.strip().lower() in {"1", "true", "yes", "y"}
    return bool(val)


def get_latest_data_dir(base_path: str) -> str:
    """Return absolute path to the most recent YYYY-MM-DD folder in base_path."""
    folders = [
        f for f in os.listdir(base_path)
        if os.path.isdir(os.path.join(base_path, f)) and re.match(r"\d{4}-\d{2}-\d{2}", f)
    ]
    if not folders:
        raise FileNotFoundError(f"No dated folders found in {base_path}")
    latest_folder = max(folders)  # YYYY-MM-DD comparison works lexicographically
    return os.path.join(base_path, latest_folder)


# =================================================
# File operations
# =================================================
def copy_sierra_files() -> Optional[str]:
    """
    Copy Sierra TSV/SCSS files to a dated folder and return that folder path.
    Adjust 'source_dir' and 'base_dest_dir' to your environment if needed.
    """
    try:
        source_dir = "C:\\SierraChart\\Data"
        base_dest_dir = "C:\\institutional-assistant\\data"

        # Create a new dated folder (YYYY-MM-DD)
        today_str = datetime.now().strftime("%Y-%m-%d")
        dated_dest_dir = os.path.join(base_dest_dir, today_str)
        os.makedirs(dated_dest_dir, exist_ok=True)

        # Copy TSV and SCSS
        for pattern in ("*.tsv", "*.scss"):
            for file_path in glob.glob(os.path.join(source_dir, pattern)):
                shutil.copy2(file_path, dated_dest_dir)

        print(f"✅ TSV/SCSS files copied to: {dated_dest_dir}")
        return dated_dest_dir
    except Exception as e:
        print(f"❌ Error copying TSV/SCSS files: {e}")
        logging.error(f"Error copying TSV/SCSS files: {e}")
        return None

# =================================================
# Morning Prep
# =================================================
def run_morning_prep():
    """Run the full Morning Prep, including Step 5 extraction and reporting."""
    try:
        print("🚀 Starting Morning Prep...")

        # Always initialize early so they're defined if something fails
        step5_tags_str = ""
        step5_sources_str = ""
        atr = None

        # -- Step 0: Copy inputs --
        print("DEBUG: Copying Sierra files...")
        data_dir = copy_sierra_files()
        if not data_dir:
            print("❌ Failed to prepare data folder.")
            return
        today_str = os.path.basename(data_dir)
        print(f"✅ TSV/SCSS files copied to: {data_dir}")

        # -- Step 1: Resolve config paths --
        charts_dir = _resolve_date_placeholder(config.get("charts_dir"), today_str)
        ohlc_file = _resolve_date_placeholder(config.get("ohlc_file"), today_str)
        prefer = config.get("step5_prefer", "tsv")  # or "ocr"

        # -- Step 2: Step 5 context (unified TSV/SCSS + OCR + ATR/tags) --
        print("DEBUG: Running Step 5 context extraction...")
        context_data = step_5_extract_context(
            data_dir=data_dir,
            charts_dir=charts_dir if charts_dir and os.path.isdir(charts_dir) else None,
            prefer=prefer,
            ohlc_file=ohlc_file,
        )
        print("✅ Step 5 context extracted.")
        step5_tags_str = str(context_data.get("_tags"))
        step5_sources_str = str(context_data.get("_sources"))
        logging.info(f"Step 5 Tags: {step5_tags_str}")
        logging.info(f"Step 5 Sources: {step5_sources_str}")

        # -- Step 3: ATR (do this first so insights can use it) --
        atr = context_data.get("atr") or (calculate_atr(ohlc_file) if ohlc_file else None)
        print(f"📏 Calculated ATR: {atr}")

        # -- Step 4: Chart Insights (Column E) — enhanced, bias-aware --
        print("DEBUG: Generating Chart Insights (enhanced)...")
        chart_insights_full = generate_chart_insights(
            data_dir=data_dir,
            step5_context=context_data,
            atr=atr,
        )
        chart_insights_path = os.path.join(data_dir, "chart_insights_full.txt")
        with open(chart_insights_path, "w", encoding="utf-8") as f:
            f.write(chart_insights_full)
        print(f"✅ Full Chart Insights saved to {chart_insights_path}")

        # Trim for Sheets cell safety (~45k chars conservative)
        chart_insights = chart_insights_full
        if len(chart_insights) > 45000:
            chart_insights = chart_insights[:45000] + "\n...[TRIMMED: see chart_insights_full.txt]"
        print("✅ Chart Insights ready.")


        # -- Step 5: Events timeline --
        print("DEBUG: Fetching event timeline...")
        event_timeline = get_event_timeline(config=config)
        print("📰 Event Timeline:\n", event_timeline)

        # -- Step 6: Scenarios (Column F) --
        print("DEBUG: Generating news-aware scenarios...")
        scenarios_news_aware = generate_scenarios_with_news(context_data, atr, event_timeline)
        print("✅ Scenarios generated.")

        # -- Step 7: Morning Lessons (Column B) --
        print("DEBUG: Fetching last lessons...")
        lesson_history = get_last_lessons(sheet, limit=30)
        column_b_lessons = generate_column_B_lessons(lesson_history)

        # -- Step 8: HTF + Overnight Context (Column C) --
        print("DEBUG: Generating Column C context...")
        column_c_context = generate_column_C_context(context_data, atr)

        # -- Step 9: Institutional prep dict (Tactical Focus) --
        print("DEBUG: Generating institutional prep dict...")
        prep_dict = generate_morning_prep_institutional(context_data, atr, event_timeline)
        base_tactical_focus = prep_dict.get("tactical_notes", "")
        tactical_focus_with_tags = f"{base_tactical_focus}\nTags: {step5_tags_str}"

        # Plan & Scenarios cell (from prep_dict for consistency with your pipeline)
        scenarios_cell = (
            "\n".join(prep_dict.get("scenarios", []))
            if isinstance(prep_dict.get("scenarios"), list)
            else prep_dict.get("scenarios", "")
        )

        # -- Step 10: Build & append Google Sheet row --
        row = [
            datetime.now().strftime("%Y-%m-%d"),  # A - Date
            column_b_lessons,                     # B - Morning Lessons
            column_c_context,                     # C - Overnight & HTF Context
            event_timeline,                       # D - Scheduled Events & News
            chart_insights,                       # E - Chart Insights (trimmed)
            scenarios_cell,                       # F - Plan & Scenarios
            tactical_focus_with_tags,             # G - Tactical Focus (+ tags inline)
        ]
        if _safe_bool(config, "sheet_extra_step5_columns", True):
            row += [step5_tags_str, step5_sources_str]  # H, I

        print("DEBUG: Appending to Google Sheet...")
        append_to_sheet(sheet, row, sheet_name="Morning Prep")
        print("✅ Row appended to Google Sheet.")

        # -- Step 11: PDF output (full text, untrimmed insights) --
        combined_text = f"""Morning Lessons:
{column_b_lessons}

Overnight & HTF Context:
{column_c_context}

Scheduled Events & News:
{event_timeline}

Chart Insights:
{chart_insights_full}

Plan & Scenarios:
{scenarios_news_aware}

Tactical Focus:
{base_tactical_focus}

Step 5 Summary:
Tags: {step5_tags_str}
Sources: {step5_sources_str}
"""
        reports_dir = config.get("reports_dir", config.get("output_dir", "reports"))
        os.makedirs(reports_dir, exist_ok=True)
        pdf_path = os.path.join(reports_dir, f"MorningPrep_{datetime.now().strftime('%Y-%m-%d')}.pdf")

        # NOTE: pdf_utils.append_to_pdf signature is (text, img_path, pdf_path)
        append_to_pdf(combined_text, config.get("ocr_image"), pdf_path)
        print("✅ Morning Prep Complete")

    except Exception as e:
        print(f"❌ Morning Prep failed: {e}")
        logging.exception("Morning Prep failed.")


# =================================================
# Evening Review
# =================================================
def run_evening_review():
    """Append a concise EOD review to Google Sheet and PDF."""
    try:
        print("🌇 Starting Evening Review...")

        # Optional: keep local data snapshot fresh
        copy_sierra_files()

        review_data = generate_evening_review()
        today = datetime.now().strftime("%Y-%m-%d")

        row = [
            today,
            review_data.get("market_recap", ""),
            review_data.get("what_went_well", ""),
            review_data.get("what_to_improve", ""),
            review_data.get("lessons_learned", ""),
        ]
        append_to_sheet(sheet, row, sheet_name="EOD Review")

        # Append to the rolling daily PDF (reuse reports_dir)
        reports_dir = config.get("reports_dir", config.get("output_dir", "reports"))
        os.makedirs(reports_dir, exist_ok=True)
        pdf_path = os.path.join(reports_dir, f"Rolling_Report_{datetime.now().strftime('%Y%m%d')}.pdf")
        append_to_pdf(str(review_data), None, pdf_path)

        # Optional backup
        backup_sheet(
            sheet,
            os.path.join("data", f"backup_EODReview_{datetime.now().strftime('%Y%m%d')}.csv"),
            sheet_name="EOD Review",
        )

        print("✅ Evening Review Complete")
        logging.info("Evening Review completed successfully.")
    except Exception as e:
        print(f"❌ Evening Review Failed: {e}")
        logging.exception("Evening Review Error")


# =================================================
# Entry Point
# =================================================
if __name__ == "__main__":
    try:
        print("DEBUG: Starting main.py with args:", sys.argv)

        parser = argparse.ArgumentParser(description="Institutional Trading Assistant CLI")
        parser.add_argument(
            "--task",
            choices=["morning-prep", "evening-review", "live"],
            required=True,
            help="Choose the task to run",
        )
        args = parser.parse_args()

        # Load config
        config = load_config()
        print("✅ Config loaded.")

        # Initialize OpenAI (LLM)
        init_openai(config["openai_api_key"])
        print("✅ OpenAI initialized.")

        # Initialize Google Sheets
        sheet = init_sheet(config["service_account_file"], config["google_sheet_url"])
        print(f"DEBUG: Sheet handle type = {type(sheet)}")
        print("✅ Google Sheets initialized.")

        # Dispatch
        if args.task == "morning-prep":
            run_morning_prep()
        elif args.task == "evening-review":
            run_evening_review()
        elif args.task == "live":
            print("✅ Starting Live Mode...")
            logging.info("Starting Live Mode...")
            # Kick off scheduled jobs + live Sierra WebSocket
            start_scheduler(config, run_morning_prep, run_evening_review)
            start_websocket(config)
            # Keep process alive
            while True:
                pass

    except Exception as e:
        print(f"❌ Fatal Error in main.py: {e}")
        logging.exception("Fatal error in main.py")
