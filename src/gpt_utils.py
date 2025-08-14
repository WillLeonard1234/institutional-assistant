# src/gpt_utils.py
"""
gpt_utils.py — OpenAI integration and prompt builders for the G7FX assistant.

Updates in this version (Step 5 aware):
- Prompts now accept and leverage Step 5 outputs: context['_tags'] and context['_sources'].
- Safer JSON extraction (handles code fences, stray text, and common formatting errors).
- Added helpers to format Step 5 tags for Sheets/PDF and to produce a human-friendly tag summary.
- Backward compatible function signatures (existing callers still work).
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional
import glob
import os
import pandas as pd

from parser_utils import try_read_file
from openai import OpenAI

# ----------------------------
# OpenAI Client Management
# ----------------------------

client: Optional[OpenAI] = None

DEFAULT_MODEL_CONTEXT = "gpt-4"         # general reasoning / structured outputs
DEFAULT_MODEL_FAST = "gpt-4o-mini"      # for lightweight, fast alerts
DEFAULT_TEMPERATURE = 0.1

import glob
import os
import pandas as pd

def generate_chart_insights(data_dir: str) -> str:
    """
    Reads the last 50 rows of each TSV file in data_dir and produces
    a descriptive text summary.
    """
    summaries = []

    # Find all TSV files in the folder
    for file_path in glob.glob(os.path.join(data_dir, "*.tsv")):
        try:
            df = pd.read_csv(file_path, sep="\t")
            if df.empty:
                summaries.append(f"{os.path.basename(file_path)}: No data found.")
                continue

            # Get the last 50 rows
            last_rows = df.tail(50)

            # Create a text description — you can replace this with GPT if desired
            desc = last_rows.describe(include="all").to_string()

            summaries.append(f"--- {os.path.basename(file_path)} ---\n{desc}")

        except Exception as e:
            summaries.append(f"{os.path.basename(file_path)}: Error reading file ({e})")

    # Combine all file summaries into one string
    return "\n\n".join(summaries) if summaries else "No TSV files found."


def init_openai(api_key: str) -> None:
    """
    Initialize OpenAI client (must be called once at startup).

    Parameters
    ----------
    api_key : str
        Your OpenAI API key.

    Raises
    ------
    ValueError if the API key is empty.
    """
    global client
    if not api_key:
        raise ValueError("OpenAI API key is required but was empty.")
    client = OpenAI(api_key=api_key)
    logging.info("✅ OpenAI client initialized.")


def _require_client() -> OpenAI:
    if client is None:
        raise RuntimeError("OpenAI client is not initialized. Call init_openai(api_key) first.")
    return client


# ----------------------------
# Utilities
# ----------------------------

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def _strip_code_fences(s: str) -> str:
    """
    If response content is wrapped in triple backticks, unwrap it.
    Returns the inner text if code fence found, else returns original.
    """
    m = _CODE_FENCE_RE.search(s or "")
    return m.group(1) if m else s


def _safe_json_loads(text: str) -> Dict[str, Any]:
    """
    Best-effort JSON loader:
    - Unwrap code fences
    - Try direct json.loads
    - If that fails, try common fixes (strip stray leading/trailing text)
    """
    if not text:
        return {}
    raw = _strip_code_fences(text).strip()

    # 1) Direct attempt
    try:
        return json.loads(raw)
    except Exception:
        pass

    # 2) Try to find first '{' and last '}' to isolate JSON block
    try:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(raw[start : end + 1])
    except Exception:
        pass

    # 3) Try to replace smart quotes and trailing commas
    try:
        cleaned = (
            raw.replace("“", '"')
               .replace("”", '"')
               .replace("’", "'")
        )
        # Remove trailing commas before } or ]
        cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
        return json.loads(cleaned)
    except Exception:
        logging.warning("⚠️ Failed to parse JSON from model response. Returning empty dict.")
        return {}


def _coerce_nonempty(s: Optional[str]) -> str:
    return s if (s is not None and str(s).strip()) else ""


def _coerce_lines(s: str) -> List[str]:
    """Split on newlines and discard empty lines."""
    return [ln.strip() for ln in (s or "").splitlines() if ln.strip()]


def _format_tags_for_prompt(step5_tags: Optional[Dict[str, Any]]) -> str:
    """
    Make a compact, readable single-line tags string for prompts.
    Example: inside_day_confirmed; poc_migration_up; vwap_skew_down (near lower band)
    """
    if not step5_tags:
        return "None"
    if isinstance(step5_tags, dict):
        parts = []
        for k, v in step5_tags.items():
            # If value is a string, prefer it; else compose k:v
            parts.append(str(v) if isinstance(v, str) else f"{k}={v}")
        return "; ".join(parts) if parts else "None"
    return str(step5_tags)


def format_step5_tags_for_sheet(step5_tags: Optional[Dict[str, Any]]) -> str:
    """
    Public helper to format the Step 5 tags in a friendly way for Google Sheets or PDFs.
    """
    if not step5_tags:
        return "Tags: —"
    pairs = []
    for k, v in step5_tags.items():
        if isinstance(v, dict):
            # nested objects, flatten one level
            inner = ", ".join(f"{ik}:{iv}" for ik, iv in v.items())
            pairs.append(f"{k} -> [{inner}]")
        else:
            pairs.append(f"{k}: {v}")
    return "Tags: " + " | ".join(pairs)


def summarize_step5_context(context: Dict[str, Any]) -> str:
    """
    Human-friendly one-paragraph summary of Step 5 context artifacts:
    - Sources (tsv / ocr)
    - Tags
    - Key intraday/high-timeframe anchors if present
    """
    tags = context.get("_tags") or {}
    sources = context.get("_sources") or {}
    daily = context.get("daily") or {}
    weekly = context.get("weekly") or {}
    quarterly = context.get("quarterly") or {}
    yearly = context.get("yearly") or {}

    parts: List[str] = []
    src_bits = []
    if sources.get("tsv"):
        src_bits.append("TSV")
    if sources.get("ocr"):
        src_bits.append("OCR")
    parts.append(f"Sources: {', '.join(src_bits) if src_bits else '—'}.")

    if tags:
        parts.append("Signals: " + _format_tags_for_prompt(tags) + ".")
    else:
        parts.append("Signals: —.")

    def _kv(d: Dict[str, Any], key: str) -> Optional[float]:
        v = d.get(key)
        try:
            return float(v)
        except Exception:
            return None

    keybits = []
    if _kv(daily, "VWAP") is not None:
        keybits.append(f"Day VWAP {daily.get('VWAP')}")
    if _kv(daily, "POC") is not None:
        keybits.append(f"Day POC {daily.get('POC')}")
    if _kv(daily, "ON_High") is not None and _kv(daily, "ON_Low") is not None:
        keybits.append(f"ON Range {daily.get('ON_Low')}–{daily.get('ON_High')}")
    if _kv(weekly, "POC") is not None:
        keybits.append(f"W POC {weekly.get('POC')}")
    if _kv(quarterly, "VWAP") is not None:
        keybits.append(f"Q VWAP {quarterly.get('VWAP')}")
    if _kv(yearly, "VWAP") is not None:
        keybits.append(f"Y VWAP {yearly.get('VWAP')}")
    if keybits:
        parts.append("Anchors: " + "; ".join(keybits) + ".")

    return " ".join(parts)


# ----------------------------
# Core Chat Call
# ----------------------------

def gpt_call(
    model: str,
    prompt: str,
    temperature: float = DEFAULT_TEMPERATURE,
    max_retries: int = 1
) -> str:
    """
    Generic GPT call using OpenAI v1.x API.

    Notes
    -----
    - Keeps system prompt minimal and scoped to our institutional trading role.
    - Returns the raw 'content' string (caller may parse JSON).
    """
    client_inst = _require_client()

    messages = [
        {
            "role": "system",
            "content": "You are an elite institutional trading assistant using G7FX methodology, auction theory, and order flow logic. Always tie conclusions to VWAP/POC/LVN and DOM + footprint confirmations."
        },
        {"role": "user", "content": prompt},
    ]

    last_err = None
    for attempt in range(max_retries + 1):
        try:
            resp = client_inst.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature
            )
            content = resp.choices[0].message.content or ""
            return content.strip()
        except Exception as e:
            last_err = e
            logging.warning(f"OpenAI call failed (attempt {attempt+1}/{max_retries+1}): {e}")
    raise RuntimeError(f"OpenAI call failed after {max_retries+1} attempts: {last_err}")


# ----------------------------
# Morning Prep — Main Structured Generator
# ----------------------------

def generate_morning_prep_institutional(
    context: Dict[str, Any],
    atr: Optional[float],
    event_timeline: str,
    step5_tags: Optional[Dict[str, Any]] = None,
    model: str = DEFAULT_MODEL_CONTEXT
) -> Dict[str, Any]:
    """
    Generate structured institutional morning prep.

    Input
    -----
    context        : Step 5 merged context dict (yearly/quarterly/monthly/weekly/daily/dom/footprint + _tags/_sources)
    atr            : ATR(14) value (float) or None
    event_timeline : Pipe-delimited rows (produced by news_utils.get_event_timeline)
    step5_tags     : Optional explicit tags dict. If None, will use context.get('_tags').
    model          : LLM to use (default 'gpt-4')

    Output (JSON)
    --------------
    {
      "macro_bias": str,
      "htf_context": str,
      "intraday": str,
      "scenarios": str OR [rows],
      "tactical_notes": str
    }
    """
    tags = step5_tags or context.get("_tags") or {}
    sources = context.get("_sources") or {}

    prompt = f"""
You are an institutional ES futures mentor using G7FX principles.

Analyze the following market state and produce a crisp plan.

High-Timeframe Context:
- Yearly: {context.get('yearly', {})}
- Quarterly: {context.get('quarterly', {})}
- Monthly: {context.get('monthly', {})}
- Weekly: {context.get('weekly', {})}

Intraday Context:
- Daily: {context.get('daily', {})}
- DOM: {context.get('dom', {})}
- Footprint: {context.get('footprint', {})}

Step 5 Diagnostics:
- Tags: {_format_tags_for_prompt(tags)}
- Sources: {sources}

ATR(14): {atr}
Scheduled Events (ET):
{event_timeline}

Return JSON with these KEYS ONLY:
- macro_bias        -> One short paragraph tying VWAP/POC/LVNs with auction type (responsive vs initiative).
- htf_context       -> 3-5 bullet lines summarizing Y/Q/M/W VWAP/POC position and any value migration.
- intraday          -> 3-5 bullet lines: ON range interaction, day VWAP skew/compression, LVN/HVN relevance, DOM stacks.
- scenarios         -> 2-3 short bullets or a mini-pipe-table with core paths (responsive fade vs initiative break); mention ATR‑based targets.
- tactical_notes    -> specific IF/THEN with DOM + footprint dual confirmation language; include how Step 5 tags influence execution.
"""
    response = gpt_call(model, prompt, temperature=0.12)
    data = _safe_json_loads(response)

    # Guarantee shape
    out = {
        "macro_bias": _coerce_nonempty(data.get("macro_bias")),
        "htf_context": _coerce_nonempty(data.get("htf_context")),
        "intraday": _coerce_nonempty(data.get("intraday")),
        "scenarios": data.get("scenarios", ""),
        "tactical_notes": _coerce_nonempty(data.get("tactical_notes")),
    }
    return out


# ----------------------------
# Plan & Scenarios (News-aware + Tags-aware)
# ----------------------------

def generate_scenarios_with_news(
    context: Dict[str, Any],
    atr: Optional[float],
    event_timeline: str,
    step5_tags: Optional[Dict[str, Any]] = None,
    model: str = DEFAULT_MODEL_CONTEXT
) -> str:
    """
    Output a 'Plan & Scenarios' table adjusted for today's scheduled events AND Step 5 tags.

    Must return lines formatted exactly as:
    Scenario | Condition | Execution | Entry | Stop | Targets | Risk Note
    """
    tags = step5_tags or context.get("_tags") or {}

    prompt = f"""
You are an institutional ES futures mentor using the G7FX methodology.

Today's scheduled events (ET):
{event_timeline}

Market context:
Yearly: {context.get('yearly', {})}
Quarterly: {context.get('quarterly', {})}
Monthly: {context.get('monthly', {})}
Weekly: {context.get('weekly', {})}
Intraday: {context.get('daily', {})}
Footprint: {context.get('footprint', {})}
DOM: {context.get('dom', {})}

Step 5 Tags: {_format_tags_for_prompt(tags)}
ATR(14): {atr}

Create a 'Plan & Scenarios' table with these columns (pipe-delimited):
Scenario | Condition | Execution | Entry | Stop | Targets | Risk Note

Rules:
- Use auction theory language (responsive vs initiative, LVN/HVN, VWAP skew).
- Explicit Entry/Stop/Targets with ATR multiples where useful (e.g., Entry: Retest ONH; Stop: 0.4x ATR; Targets: VWAP -> 1.5x ATR).
- Risk Note MUST reference any conflicting event windows (e.g., “Stand aside 2 min before/after 10:00”),
  or size adjustments (half-size, tighten stop) when events are near.
- Include how relevant Step 5 tags affect the scenario selection (e.g., inside day -> responsive bias until break).
- Return ONLY the table rows, one per line. No headings.
"""
    content = gpt_call(model, prompt, temperature=0.15)
    # Ensure we return only non-empty lines
    lines = _coerce_lines(content)
    return "\n".join(lines)


# ----------------------------
# Column B — Morning Lessons
# ----------------------------

def generate_column_B_lessons(
    lessons_text: str,
    model: str = DEFAULT_MODEL_CONTEXT
) -> str:
    """
    Format Morning Lessons (Column B) using structured bullets:
    • Core Principle
    • Yesterday’s Lessons & Debrief
    • Weekly Lessons & Debrief
    • Monthly Lessons & Debrief
    • Execution Cue
    • Contextual Note
    """
    prompt = f"""
You are an institutional futures mentor using G7FX methodology.

Summarize the following historical session lessons into this exact format:
• Core Principle:
• Yesterday’s Lessons & Debrief:
• Weekly Lessons & Debrief:
• Monthly Lessons & Debrief:
• Execution Cue:
• Contextual Note:

Lessons:
{_coerce_nonempty(lessons_text)}

Respond with ONLY the 6 formatted bullet points.
"""
    return gpt_call(model, prompt, temperature=0.1)


# ----------------------------
# Column C — Overnight & HTF Context
# ----------------------------

def generate_column_C_context(
    context: Dict[str, Any],
    atr: Optional[float],
    step5_tags: Optional[Dict[str, Any]] = None,
    model: str = DEFAULT_MODEL_CONTEXT
) -> str:
    """
    Generate Overnight & HTF Context using G7FX principles.
    Integrates Step 5 tags to inform auction bias and notes.
    """
    tags = step5_tags or context.get("_tags") or {}

    prompt = f"""
You are an institutional futures trader using G7FX methodology.

Using the following data, generate a full 'Overnight & HTF Context' in institutional auction format with the following structure:
• HTF Structure:
• Prior RTH Narrative:
• Overnight Auction:
• Contextual Notes:
• Auction Type Bias:

Context data:
Yearly VWAP: {context.get('yearly', {})}
Quarterly VWAP: {context.get('quarterly', {})}
Monthly VWAP: {context.get('monthly', {})}
Weekly VWAP: {context.get('weekly', {})}
Intraday VWAP: {context.get('daily', {})}
Footprint: {context.get('footprint', {})}
DOM: {context.get('dom', {})}
Step 5 Tags: {_format_tags_for_prompt(tags)}
ATR(14): {atr}

Use G7FX language — highlight LVNs, VWAP compression/skew, trapped traders, directional imbalance, and DOM stacking. Format as 5 bullet point sections exactly.
"""
    return gpt_call(model, prompt, temperature=0.1)


# ----------------------------
# Evening Review (unchanged shape)
# ----------------------------

def generate_evening_review(
    model: str = DEFAULT_MODEL_CONTEXT
) -> Dict[str, Any]:
    """
    Generate structured evening review in JSON format with these keys:
    - market_recap
    - what_went_well
    - what_to_improve
    - lessons_learned
    """
    prompt = """
You are creating an institutional evening review for ES Futures.
Respond in JSON format with ONLY these keys:
- market_recap: Brief summary of today's market context and price action.
- what_went_well: Key strengths or things done correctly today.
- what_to_improve: Areas that need improvement or mistakes to avoid.
- lessons_learned: Practical takeaways for future sessions.

Keep each value concise (2-3 sentences).
"""
    client_inst = _require_client()
    resp = client_inst.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a trading performance assistant for institutional futures traders."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.5
    )

    content = (resp.choices[0].message.content or "").strip()
    data = _safe_json_loads(content)
    return {
        "market_recap": _coerce_nonempty(data.get("market_recap")),
        "what_went_well": _coerce_nonempty(data.get("what_went_well")),
        "what_to_improve": _coerce_nonempty(data.get("what_to_improve")),
        "lessons_learned": _coerce_nonempty(data.get("lessons_learned")),
    }


# ----------------------------
# Real-Time Tactical Alert (kept lightweight; can be fed Step 5 if desired)
# ----------------------------

def generate_tactical_alert(
    event: str,
    price: Optional[float],
    vwap: Optional[float],
    atr: Optional[float],
    liquidity_summary: str,
    footprint_info: str,
    key_levels: str,
    model: str = DEFAULT_MODEL_FAST
) -> str:
    """
    Generate real-time tactical alert when an event is detected.
    Output structured guidance with priority and clear execution steps.
    """
    prompt = f"""
Event Detected: {event}
Current Price: {price}, VWAP: {vwap}, ATR: {atr}
Liquidity Changes: {liquidity_summary}
Footprint Info: {footprint_info}
Key Levels: {key_levels}

Write:
• Priority (HIGH/MED/LOW)
• Immediate Bias (initiative or responsive; tie to auction theory)
• Two IF/THEN scenarios:
  - Condition
  - Execution Steps (DOM + footprint confirmation)
  - Entry | Stop | Targets (use ATR multiples)
• Risk Filters: Event/news proximity or low-liquidity periods
"""
    return gpt_call(model, prompt, temperature=0.2)


def generate_chart_insights(data_dir):
    """
    Reads the last 50 rows of each TSV file in data_dir and produces
    a descriptive institutional-style summary per file.
    """

    def fmt(val):
        """Format numbers safely."""
        try:
            if pd.isna(val):
                return "—"
            return f"{float(val):.2f}"
        except Exception:
            return str(val)

    def match_col(df, pattern):
        """Return the first column name matching the regex pattern."""
        for col in df.columns:
            if re.search(pattern, str(col), re.IGNORECASE):
                return col
        return None

    summaries = []
    for file_path in sorted(glob.glob(os.path.join(data_dir, "*.tsv"))):
        fname = os.path.basename(file_path)
        try:
            df = pd.read_csv(file_path, sep="\t")
        except Exception as e:
            summaries.append(f"{fname}: Error reading file ({e})")
            continue

        if df.empty:
            summaries.append(f"{fname}: No data found.")
            continue

        last_rows = df.tail(50)
        desc_parts = []

        # --- Per file type logic ---
        if "RTHPriceCheck" in fname:
            high_col = match_col(last_rows, r"High")
            low_col = match_col(last_rows, r"Low")
            close_col = match_col(last_rows, r"Close|Last")
            vol_col = match_col(last_rows, r"Volume")

            if high_col: desc_parts.append(f"High {fmt(last_rows[high_col].max())}")
            if low_col: desc_parts.append(f"Low {fmt(last_rows[low_col].min())}")
            if close_col: desc_parts.append(f"Last {fmt(last_rows[close_col].iloc[-1])}")
            if vol_col: desc_parts.append(f"Vol {fmt(last_rows[vol_col].sum())}")

        elif "DAY_VWAP" in fname:
            vwap_col = match_col(last_rows, r"VWAP")
            high_col = match_col(last_rows, r"High")
            low_col = match_col(last_rows, r"Low")
            if vwap_col: desc_parts.append(f"VWAP {fmt(last_rows[vwap_col].iloc[-1])}")
            if high_col: desc_parts.append(f"HOD {fmt(last_rows[high_col].max())}")
            if low_col: desc_parts.append(f"LOD {fmt(last_rows[low_col].min())}")

        elif "DOM_Spreadsheet" in fname:
            price_col = match_col(last_rows, r"Price")
            bid_col = match_col(last_rows, r"Bid Size|Bid")
            ask_col = match_col(last_rows, r"Ask Size|Ask")
            if price_col: desc_parts.append(f"Top {fmt(last_rows[price_col].iloc[-1])}")
            if bid_col: desc_parts.append(f"Max Bid {fmt(last_rows[bid_col].max())}")
            if ask_col: desc_parts.append(f"Max Ask {fmt(last_rows[ask_col].max())}")

        elif "Footprint" in fname:
            delta_col = match_col(last_rows, r"Delta")
            buy_col = match_col(last_rows, r"Buy")
            sell_col = match_col(last_rows, r"Sell")
            if delta_col: desc_parts.append(f"Δ Last {fmt(last_rows[delta_col].iloc[-1])}")
            if buy_col: desc_parts.append(f"Buys {fmt(last_rows[buy_col].sum())}")
            if sell_col: desc_parts.append(f"Sells {fmt(last_rows[sell_col].sum())}")

        elif any(key in fname for key in ["DefaultSpreadsheetStudy", "Sheet_Month", "Sheet_Qtr", "Sheet_Yrly", "Spreadsheet_Weekly_"]):
            for level in ["VWAP", "POC", "VAH", "VAL"]:
                col = match_col(last_rows, level)
                if col:
                    desc_parts.append(f"{level} {fmt(last_rows[col].iloc[-1])}")

        else:
            # Generic numeric summary if no known file type matched
            numeric_df = last_rows.select_dtypes(include=["number"])
            if not numeric_df.empty:
                means = numeric_df.mean().to_dict()
                last_vals = numeric_df.tail(1).to_dict(orient="records")[0]
                for col in numeric_df.columns[:4]:
                    desc_parts.append(f"{col}: last {fmt(last_vals[col])}, μ {fmt(means[col])}")

        # Add to summaries
        summaries.append(f"{fname}:\n • " + " | ".join(desc_parts) if desc_parts else f"{fname}: No key data found")

    return "\n\n".join(summaries) if summaries else "No TSV files found."
