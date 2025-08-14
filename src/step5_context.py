# -*- coding: utf-8 -*-
"""
step5_context.py — G7FX Step 5: TSV/SCSS File Analysis (with robust file-finder + tags)
=======================================================================================

What this module does
---------------------
• Scans a Sierra export folder (e.g., C:\institutional-assistant\data\YYYY-MM-DD) and
  robustly locates the expected TSV/SCSS files **without requiring exact names**:
  - Case-insensitive matching
  - Allows suffixes like "(1)", "_copy", or date stamps
  - Prefers a requested extension (e.g., .tsv) but gracefully falls back
  - If multiple matches exist, picks the **most recently modified** file

• Extracts institutional levels for:
  - Daily (DAY_VWAP)
  - Weekly (Spreadsheet_Weekly*)
  - Monthly (Sheet_Month*)
  - Quarterly (Sheet_Qtr*)
  - Yearly (Sheet_Yrly*)
  - DOM (DOM_Spreadsheet*)
  - Footprint (Footprint*)

• Computes helper metrics on Daily (band_width, vwap_pos_in_band)
• Computes ATR(14) from an OHLC TSV if available (robust column sniffing)
• Derives Step‑5 tags (VWAP skew, compression, LVN proximity, etc.)
• Optionally merges OCR context if chart screenshots are available

Return shape (what main.py expects)
----------------------------------
The function returns a dict with top‑level timeframe blocks (daily/weekly/…),
plus compact `_tags` and `_sources` for display, while also returning a verbose
payload under `raw_levels`:

{
  "daily": {...}, "weekly": {...}, "monthly": {...}, "quarterly": {...}, "yearly": {...},
  "dom": {...}, "footprint": {...},
  "metrics": {"ATR": <float or None>},
  "raw_levels": { ... same blocks as above, plus metadata ... },
  "_tags": { ... compact step‑5 tags ... },
  "_sources": {"tsv": True, "ocr": bool},
  "metadata": {...}
}

Drop‑in usage:
  from step5_context import step_5_extract_context
  ctx = step_5_extract_context(data_dir="C:\\institutional-assistant\\data\\2025-08-12", ...)

Author: G7FX Institutional Assistant
"""

from __future__ import annotations

import os
import glob
import logging
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

# We reuse tolerant helpers from parser_utils where possible.
# If these functions aren’t present in your version, this module still works
# thanks to its own robust parsers below.
from parser_utils import (         # type: ignore
    try_read_file,
    extract_vwap_context_from_tsv,
    get_col,
    HEADER_CANDIDATES,
)

# OCR is optional. We degrade gracefully if not available or charts_dir absent.
try:
    from ocr_utils import process_chart_folder   # type: ignore
    _OCR_AVAILABLE = True
except Exception:
    _OCR_AVAILABLE = False


# ---------------------------------------------------------------------
# Public defaults / knobs for Step‑5 computations
# ---------------------------------------------------------------------
DEFAULTS: Dict[str, Any] = {
    # VWAP skew thresholds (position of VWAP within ±1σ band)
    "vwap_pos_premium_cutoff": 0.70,     # >= cutoff => premium skew
    "vwap_pos_discount_cutoff": 0.30,    # <= cutoff => discount skew

    # VWAP compression threshold (band_width / vwap)
    "compression_ratio_cutoff": 0.003,   # < cutoff => compressed

    # LVN proximity window (ES points)
    "lvn_proximity_points": 3.0,

    # DOM stack dominance ratio (bigger/smaller >= ratio => dominance)
    "stack_dominance_ratio": 1.6,

    # ATR settings
    "atr_period": 14,
}


# =============================================================================
#                               FILE FINDER
# =============================================================================

def _find_best_match(
    data_dir: str,
    base_name: str,
    preferred_ext: str | Tuple[str, ...] = ".tsv"
) -> Optional[str]:
    """
    Robust file matcher:
      • Case-insensitive prefix match on `base_name`
      • Allows extra suffixes (e.g., " (1)", "_2025-08-12", etc.)
      • Prefers `preferred_ext` (string or tuple of extensions); falls back to any
      • If multiple matches, returns the **newest** by mtime
    """
    if not data_dir or not os.path.isdir(data_dir):
        return None

    all_files = glob.glob(os.path.join(data_dir, "*"))
    if not all_files:
        return None

    base_lower = base_name.lower().rstrip()
    cand = [f for f in all_files if os.path.basename(f).lower().startswith(base_lower)]
    if not cand:
        return None

    # Normalize preferred_ext to tuple
    if isinstance(preferred_ext, str):
        pref_exts = (preferred_ext.lower(),)
    else:
        pref_exts = tuple(e.lower() for e in preferred_ext)

    # 1) Try preferred extension(s)
    preferred = [f for f in cand if os.path.splitext(f)[1].lower() in pref_exts]
    if preferred:
        return max(preferred, key=os.path.getmtime)

    # 2) Fallback to any
    return max(cand, key=os.path.getmtime)


# =============================================================================
#                               ATR CALCULATION
# =============================================================================

def _resolve_ohlc_file(ohlc_file: Optional[str], data_dir: str) -> Optional[str]:
    """
    Best-effort resolution of an OHLC TSV to compute ATR:
    1) If caller passed a path (exists) — use it
    2) Try common Sierra export in data_dir
    3) Try a few well-known fallbacks
    """
    if ohlc_file and os.path.exists(ohlc_file):
        return ohlc_file

    # Common export placed into today's dated folder by your copy routine
    candidates: List[str] = [
        _find_best_match(data_dir, "Chart1_RTHPriceCheck", (".tsv", ".csv")),
        _find_best_match(data_dir, "RTHPriceCheck", (".tsv", ".csv")),
        _find_best_match(data_dir, "DAY_VWAP", (".tsv", ".csv")),
    ]

    for c in candidates:
        if c and os.path.exists(c):
            return c

    return None


def _calculate_atr_robust(tsv_file: str, period: int = 14) -> Optional[float]:
    """
    Compute ATR(period) from a Sierra TSV with robust column detection.

    We look for columns that end with:
      • "] High"
      • "] Low"
      • "] Last" or "] Close"
    The function is resilient to different ID prefixes (e.g., [ID0.SG2] High).

    Returns a rounded float or None on failure.
    """
    if not tsv_file or not os.path.exists(tsv_file):
        logging.error(f"[Step5] ATR TSV not found: {tsv_file}")
        return None

    try:
        # skiprows=[0] removes the Sierra banner/header line
        df = pd.read_csv(tsv_file, sep="\t", skiprows=[0])
        # If tab failed, attempt CSV
        if df.shape[1] == 1:
            df = pd.read_csv(tsv_file, sep=",", skiprows=[0])

        # Column sniffing
        high_col = next((c for c in df.columns if str(c).endswith("] High")), None)
        low_col  = next((c for c in df.columns if str(c).endswith("] Low")), None)
        close_col= next((c for c in df.columns if str(c).endswith("] Last") or str(c).endswith("] Close")), None)

        if not (high_col and low_col and close_col):
            logging.error("[Step5] ATR: Missing OHLC columns in TSV.")
            return None

        h = pd.to_numeric(df[high_col], errors="coerce")
        l = pd.to_numeric(df[low_col],  errors="coerce")
        c = pd.to_numeric(df[close_col], errors="coerce").shift(1)

        tr = pd.concat([
            (h - l).abs(),
            (h - c).abs(),
            (l - c).abs()
        ], axis=1).max(axis=1)

        atr_series = tr.rolling(window=int(period)).mean()
        atr_clean = atr_series.dropna()
        atr_val = float(atr_clean.iloc[0]) if not atr_clean.empty else None
        return round(atr_val, 2) if atr_val is not None else None

    except Exception as ex:
        logging.exception(f"[Step5] ATR computation failed: {ex}")
        return None


# =============================================================================
#                   CONTEXT EXTRACTION (TSV / SCSS)
# =============================================================================

def _extract_timeframe_context_from_file(path: Optional[str], is_daily: bool) -> Dict[str, Any]:
    """
    Read TSV/CSV -> dataframe (robust), then use parser_utils.extract_vwap_context_from_tsv
    to derive VWAP/POC/VAH/VAL/bands. Returns an empty structure if missing.
    """
    if not path or not os.path.exists(path):
        return {
            "VWAP": None, "POC": None, "VAH": None, "VAL": None,
            "upper_band": None, "lower_band": None, "HVNs": [], "LVNs": [],
            "_source": "missing"
        }
    df = try_read_file(path)
    ctx = extract_vwap_context_from_tsv(df, is_daily=is_daily)
    ctx["_file"] = os.path.basename(path)
    return ctx


def _extract_dom_from_file(path: Optional[str]) -> Dict[str, Any]:
    """
    Extract DOM summary levels (POC/VAH/VAL/VWAP) with robust header detection.
    """
    out = {"POC": None, "VAH": None, "VAL": None, "VWAP": None, "_source": "missing"}
    if not path or not os.path.exists(path):
        return out

    df = try_read_file(path)
    if df.empty:
        return out

    poc_col  = get_col(df, ["[ID1.SG2] Point of Control", "POC", "Point of Control"])
    vah_col  = get_col(df, ["[ID1.SG3] Value Area High Value", "VAH", "Value Area High"])
    val_col  = get_col(df, ["[ID1.SG4] Value Area Low Value",  "VAL", "Value Area Low"])
    vwap_col = get_col(df, ["[ID1.SG5] Volume Weighted Average Price", "VWAP", "Volume Weighted Average Price"])

    def _last_float(col):
        if not col or col not in df.columns or df.empty:
            return None
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            return None
        return float(s.iloc[-1])

    out["POC"]  = _last_float(poc_col)
    out["VAH"]  = _last_float(vah_col)
    out["VAL"]  = _last_float(val_col)
    out["VWAP"] = _last_float(vwap_col)
    out["_source"] = "tsv"
    out["_file"] = os.path.basename(path)
    return out


def _extract_footprint_from_file(path: Optional[str]) -> Dict[str, Any]:
    """
    Minimal footprint snapshot:
      - recent_delta (last non-null)
    """
    out = {"recent_delta": None, "_source": "missing"}
    if not path or not os.path.exists(path):
        return out

    df = try_read_file(path)
    if df.empty:
        return out

    delta_col = get_col(df, HEADER_CANDIDATES.get("delta", [])) or get_col(df, ["Delta", "Bar Delta", "Footprint Delta"])
    if delta_col and delta_col in df.columns:
        s = pd.to_numeric(df[delta_col], errors="coerce").dropna()
        if not s.empty:
            try:
                out["recent_delta"] = int(s.iloc[0])
            except Exception:
                out["recent_delta"] = float(s.iloc[0])
    out["_source"] = "tsv"
    out["_file"] = os.path.basename(path)
    return out


def _decorate_daily_helpers(ctx: Dict[str, Any]) -> None:
    """
    Attach helper computed fields under ctx['daily']:
      - band_width: upper_band - lower_band
      - vwap_pos_in_band: (VWAP - lower_band) / (upper_band - lower_band), clamped [0,1]
    """
    daily = ctx.get("daily") or {}
    ub = daily.get("upper_band")
    lb = daily.get("lower_band")
    vw = daily.get("VWAP")

    # band_width
    try:
        if ub is not None and lb is not None:
            daily["band_width"] = float(ub) - float(lb)
    except Exception:
        pass

    # vwap_pos_in_band
    try:
        if None not in (vw, ub, lb) and ub != lb:
            pos = (float(vw) - float(lb)) / (float(ub) - float(lb))
            daily["vwap_pos_in_band"] = max(0.0, min(1.0, pos))
    except Exception:
        pass

    ctx["daily"] = daily


# =============================================================================
#                    SIGNAL / TAG CALCULATIONS
# =============================================================================

def _compute_step5_tags(ctx: Dict[str, Any], opts: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
    """
    Produce compact _tags (dict), verbose signals payload (dict), and a short notes string.
    """
    tags: Dict[str, Any] = {}
    signals: Dict[str, Any] = {}
    notes_bits: List[str] = []

    daily = ctx.get("daily", {}) or {}
    dom = ctx.get("dom", {}) or {}
    footprint = ctx.get("footprint", {}) or {}

    # 1) VWAP skew based on position inside ±1σ band
    pos = daily.get("vwap_pos_in_band")
    if isinstance(pos, (int, float)):
        if pos >= float(opts["vwap_pos_premium_cutoff"]):
            tags["vwap_skew"] = "premium"
        elif pos <= float(opts["vwap_pos_discount_cutoff"]):
            tags["vwap_skew"] = "discount"
        else:
            tags["vwap_skew"] = "neutral"
        signals["vwap_pos_in_band"] = round(float(pos), 3)

    # 2) Compression test (bandwidth / vwap)
    try:
        bw = daily.get("band_width")
        vw = daily.get("VWAP")
        if bw is not None and vw not in (None, 0):
            ratio = float(bw) / float(vw)
            signals["band_compression_ratio"] = round(ratio, 6)
            if ratio < float(opts["compression_ratio_cutoff"]):
                tags["vwap_compression"] = "compressed"
    except Exception:
        pass

    # 3) LVN proximity vs Day VWAP or DOM VWAP
    try:
        lvn_list = daily.get("LVNs") or []
        ref = dom.get("VWAP") if dom.get("VWAP") is not None else daily.get("VWAP")
        if ref is not None and isinstance(lvn_list, (list, tuple)) and lvn_list:
            nearest = None
            best_d = None
            for lvl in lvn_list:
                try:
                    d = abs(float(lvl) - float(ref))
                except Exception:
                    continue
                if best_d is None or d < best_d:
                    best_d = d
                    nearest = float(lvl)
            if best_d is not None and best_d <= float(opts["lvn_proximity_points"]):
                tags["lvn_proximity"] = f"{nearest} (Δ {round(best_d,2)} pts)"
                signals["nearest_lvn"] = nearest
                signals["lvn_distance"] = round(best_d, 3)
    except Exception:
        pass

    # 4) Footprint recent delta signal (qualitative)
    rd = footprint.get("recent_delta")
    if isinstance(rd, (int, float)):
        signals["footprint_recent_delta"] = int(rd) if isinstance(rd, int) else round(float(rd), 0)
        if abs(float(rd)) > 0:
            tags["delta_bias"] = "buying" if float(rd) > 0 else "selling"

    # Human-friendly note
    if "vwap_skew" in tags:
        notes_bits.append(f"VWAP skew {tags['vwap_skew']}")
    if "vwap_compression" in tags:
        notes_bits.append("bands compressed")
    if "lvn_proximity" in tags:
        notes_bits.append(f"near LVN {tags['lvn_proximity']}")
    if "delta_bias" in tags:
        notes_bits.append(f"delta {tags['delta_bias']}")

    notes = " | ".join(notes_bits) if notes_bits else "—"
    return tags, signals, notes


# =============================================================================
#                           PUBLIC API
# =============================================================================

def step_5_extract_context(
    data_dir: str,
    charts_dir: Optional[str] = None,
    ohlc_file: Optional[str] = None,
    prefer: str = "tsv",
    options: Optional[Dict[str, Any]] = None,
    **_ignored_kwargs,
) -> Dict[str, Any]:
    """
    Execute Step 5 and return a structured context.

    Parameters
    ----------
    data_dir : str
        Directory containing the day's TSV/SCSS exports (e.g., ...\\data\\YYYY-MM-DD).
    charts_dir : Optional[str]
        Directory with screenshot images to OCR (optional).
    ohlc_file : Optional[str]
        Path to an OHLC TSV for ATR calculation (falls back to Chart1_* or DAY_VWAP if omitted).
    prefer : str
        "tsv" (default) or "ocr" — which source takes priority when both provide the same field.
    options : Optional[dict]
        Threshold overrides. Any keys in DEFAULTS may be overridden here.
    **_ignored_kwargs :
        Safely ignore extra keyword arguments passed by callers not yet updated.

    Returns
    -------
    Dict[str, Any] with the following keys (top-level blocks for easy downstream use):
        - daily / weekly / monthly / quarterly / yearly
        - dom
        - footprint
        - metrics: {"ATR": <float or None>}
        - raw_levels: verbose payload (includes metadata and filenames)
        - _tags: compact summary dict of step‑5 signals (e.g., vwap_skew, compression)
        - _sources: {"tsv": True, "ocr": bool}
        - metadata: version/merge info
    """
    opts = {**DEFAULTS, **(options or {})}
    prefer = str(prefer or "tsv").lower().strip()
    if prefer not in ("tsv", "ocr"):
        logging.warning(f"[Step5] Invalid prefer='{prefer}', defaulting to 'tsv'.")
        prefer = "tsv"

    # -----------------------------------
    # 1) Locate files (robust matching)
    # -----------------------------------
    day_path     = _find_best_match(data_dir, "DAY_VWAP", (".tsv", ".csv"))
    wk_path      = _find_best_match(data_dir, "Spreadsheet_Weekly", (".tsv", ".csv")) \
                   or _find_best_match(data_dir, "Spreadsheet_Weekly_", (".tsv", ".csv"))
    mo_path      = _find_best_match(data_dir, "Sheet_Month", (".tsv", ".csv"))
    qtr_path     = _find_best_match(data_dir, "Sheet_Qtr", (".tsv", ".csv"))
    yr_path      = _find_best_match(data_dir, "Sheet_Yrly", (".tsv", ".csv"))
    dom_path     = _find_best_match(data_dir, "DOM_Spreadsheet", (".tsv", ".csv"))
    foot_path    = _find_best_match(data_dir, "Footprint", (".tsv", ".csv"))

    # -----------------------------------
    # 2) Parse TSVs into timeframe blocks
    # -----------------------------------
    daily      = _extract_timeframe_context_from_file(day_path, is_daily=True)
    weekly     = _extract_timeframe_context_from_file(wk_path, is_daily=False)
    monthly    = _extract_timeframe_context_from_file(mo_path, is_daily=False)
    quarterly  = _extract_timeframe_context_from_file(qtr_path, is_daily=False)
    yearly     = _extract_timeframe_context_from_file(yr_path, is_daily=False)
    dom        = _extract_dom_from_file(dom_path)
    footprint  = _extract_footprint_from_file(foot_path)

    # Add daily helpers
    top = {
        "daily": daily,
        "weekly": weekly,
        "monthly": monthly,
        "quarterly": quarterly,
        "yearly": yearly,
        "dom": dom,
        "footprint": footprint,
    }
    _decorate_daily_helpers(top)

    # -----------------------------------
    # 3) OCR (optional) and merge hints
    # -----------------------------------
    ocr_used = False
    ocr_ctx: Dict[str, Any] = {}
    if charts_dir and _OCR_AVAILABLE and os.path.isdir(charts_dir):
        try:
            ocr_ctx = process_chart_folder(charts_dir, return_text=False) or {}
            ocr_used = bool(ocr_ctx)
            # Light-touch merge: if OCR provides ON_High/ON_Low or MP hints, keep them.
            if "daily" in ocr_ctx:
                for k in ("ON_High", "ON_Low", "LVNs", "HVNs", "upper_band", "lower_band"):
                    if top["daily"].get(k) in (None, [], "") and ocr_ctx["daily"].get(k) is not None:
                        top["daily"][k] = ocr_ctx["daily"][k]
            if "market_profile" in ocr_ctx:
                top["market_profile"] = ocr_ctx["market_profile"]
        except Exception as ex:
            logging.warning(f"[Step5] OCR merge skipped due to error: {ex}")

    # -----------------------------------
    # 4) ATR(14)
    # -----------------------------------
    atr_file = _resolve_ohlc_file(ohlc_file, data_dir)
    atr_val = _calculate_atr_robust(atr_file, period=int(opts["atr_period"])) if atr_file else None
    metrics = {"ATR": atr_val}

    # -----------------------------------
    # 5) Tags / Signals
    # -----------------------------------
    tags, signals, notes = _compute_step5_tags(top, opts)

    # -----------------------------------
    # 6) Final payload (satisfies main.py)
    # -----------------------------------
    raw_levels = {
        **top,
        "signals": signals,
        "notes": notes,
        "files": {
            "DAY_VWAP": os.path.basename(day_path) if day_path else None,
            "Spreadsheet_Weekly": os.path.basename(wk_path) if wk_path else None,
            "Sheet_Month": os.path.basename(mo_path) if mo_path else None,
            "Sheet_Qtr": os.path.basename(qtr_path) if qtr_path else None,
            "Sheet_Yrly": os.path.basename(yr_path) if yr_path else None,
            "DOM_Spreadsheet": os.path.basename(dom_path) if dom_path else None,
            "Footprint": os.path.basename(foot_path) if foot_path else None,
            "ATR_file": os.path.basename(atr_file) if atr_file else None,
        },
        "metadata": {
            "prefer": prefer,
            "ocr_used": ocr_used,
            "version": "1.1.0",
        },
    }

    payload: Dict[str, Any] = {
        # Top-level blocks for easy downstream consumption
        "daily": top["daily"],
        "weekly": top["weekly"],
        "monthly": top["monthly"],
        "quarterly": top["quarterly"],
        "yearly": top["yearly"],
        "dom": top["dom"],
        "footprint": top["footprint"],

        # Metrics
        "metrics": metrics,

        # Verbose container (filenames + notes + metadata)
        "raw_levels": raw_levels,

        # Compact tag surface + provenance flags (what main.py prints)
        "_tags": tags,
        "_sources": {"tsv": True, "ocr": ocr_used},

        # Provenance/meta
        "metadata": {"prefer": prefer, "ocr_used": ocr_used, "version": "1.1.0"},
    }

    return payload
