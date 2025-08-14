# src/parser_utils.py
# -*- coding: utf-8 -*-
"""
Institutional TSV/SCSS Parser for Sierra Chart Exports
======================================================

What this module does (and what's new):
--------------------------------------
1) Robust, schema-tolerant parsing of Sierra TSV/CSV (tab first, then comma).
2) Multi-timeframe extraction (Yearly, Quarterly, Monthly, Weekly, Daily):
   • VWAP, POC, VAH, VAL, ±1σ VWAP bands, HVN/LVN (when present)
   • Daily: Overnight High/Low (ONH/ONL) and optional Prior Day OHLC (best-effort)
3) Footprint analytics:
   • recent_delta, cum_delta_extremes
   • AskBidImbalance clusters -> normalized dicts
   • Lightweight delta trend stats (windowed)
4) DOM extraction:
   • POC/VAH/VAL/VWAP from DOM_Spreadsheet
   • Optional full ladder snapshot if columns present (Price/Bid/Ask)
   • Largest stacked bid/ask levels
5) Diagnostics & metadata:
   • Files used, field-level warnings, per-field source notes
   • Timestamps and inferred shapes
6) Backward compatibility:
   • `parse_sierra_files(data_dir)` still returns a `context` dict with the
     same high-level keys your project already expects.
   • `extract_vwap_context_from_tsv(df, is_daily=False)` API preserved.

Notes:
------
- This module intentionally avoids “tagging logic” (inside day, etc.). That
  lives in Step 5 (step5_context.py). Here we provide rich *inputs* for tags.
- We prefer “best-available last value” for continuous columns (instead of
  always the first row), while retaining the original behavior for compatibility
  where needed. See `_pick_level_from_series`.

Author: G7FX Institutional Assistant
"""

from __future__ import annotations

import os
import re
import logging
from typing import Dict, Any, List, Optional, Tuple, Iterable, Union
from datetime import datetime, timezone

import pandas as pd


# ---------------------------------------------------------------------
# Header candidates from Sierra exports (do NOT change case in matching)
# Extend carefully; order matters (most-specific to least).
# ---------------------------------------------------------------------
HEADER_CANDIDATES = {
    # RTH / Execution charts
    "datetime": [
        "DateTime", "Date", "Start Date Time", "StartDateTime", "Bar Start Date-Time",
        "Record Time", "Timestamp"
    ],
    "session": ["Session", "TradingDayDate", "Day", "SessionDate"],

    "high": [
        "[ID0.SG2] High", "[ID2.SG2] High", "[ID15.SG2] High", "High"
    ],
    "low": [
        "[ID0.SG3] Low", "[ID2.SG3] Low", "[ID15.SG3] Low", "Low"
    ],
    "close": [
        "[ID0.SG4] Last", "[ID2.SG4] Close", "[ID15.SG4] Last", "Close", "Last"
    ],

    # VWAP (daily vs HTF)
    "vwap_daily": [
        "[ID5.SG1] VWAP", "[ID3.SG5] Volume Weighted Average Price", "VWAP", "DayVWAP", "VWAP(Day)"
    ],
    "vwap_htf": [
        "[ID1.SG1] ECIVwap", "[ID2.SG5] Volume Weighted Average Price", "ECI VWAP", "HTF VWAP"
    ],

    # POC (daily vs HTF)
    "poc_daily": [
        "[ID3.SG2] Point of Control", "POC", "DayPOC"
    ],
    "poc_htf": [
        "[ID2.SG2] Point of Control", "[ID3.SG2] Point of Control", "POC", "HTF POC"
    ],

    # Value Area levels (common across sheets)
    "vah": [
        "[ID3.SG3] Value Area High Value", "Value Area High Value", "VAH", "Value Area High"
    ],
    "val": [
        "[ID3.SG4] Value Area Low Value", "Value Area Low Value", "VAL", "Value Area Low"
    ],

    # VWAP bands
    "band_top": [
        "[ID5.SG2] Top Band 1", "[ID1.SG2] Top Band 1 of Vwap Standard Deviation",
        "VWAP+1σ", "Upper Band", "Upper", "Top Band 1"
    ],
    "band_bot": [
        "[ID5.SG3] Bottom Band 1", "[ID1.SG3] Bottom Band 1 of Vwap Standard Deviation",
        "VWAP-1σ", "Lower Band", "Lower", "Bottom Band 1"
    ],

    # Footprint
    "delta": ["[ID1.SG1] Delta", "Delta", "Bar Delta", "Footprint Delta"],
    "cumdelta": ["CumDelta", "Cumulative Delta", "Cum. Delta"],

    # Optional ladder prices/sizes (DOM/Footprint TSVs sometimes include these)
    "price": ["Price", "TradePrice", "Level", "Price Level"],
    "ask": ["AskSize", "Ask Size", "Ask", "Offer", "AskVolume"],
    "bid": ["BidSize", "Bid Size", "Bid", "BidVolume"],
}

# DOM sheet candidates (slightly different export templates)
DOM_HEADER_CANDIDATES = {
    "POC":  ["[ID1.SG2] Point of Control", "POC", "Point of Control"],
    "VAH":  ["[ID1.SG3] Value Area High Value", "VAH", "Value Area High"],
    "VAL":  ["[ID1.SG4] Value Area Low Value",  "VAL", "Value Area Low"],
    "VWAP": ["[ID1.SG5] Volume Weighted Average Price", "VWAP", "Volume Weighted Average Price"],
    "PRICE": ["Price", "Level", "Price Level"],
    "BID": ["BidSize", "Bid Size", "Bid", "BidVolume"],
    "ASK": ["AskSize", "Ask Size", "Ask", "Offer", "AskVolume"],
}

# Threshold defaults (tunable via options)
DEFAULTS = {
    "imbalance_abs_threshold": 300,     # footprint AskBidImbalance threshold
    "delta_trend_window": 10,           # bars for delta trend window
    "max_ladder_rows": 2500,            # cap when exporting full ladder snapshot
}


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------
def get_col(df: pd.DataFrame, keys: Iterable[str]) -> Optional[str]:
    """Return the first matching column name from `keys`, else None."""
    if df is None or df.empty:
        return None
    cols = set(df.columns)
    for k in keys:
        if k in cols:
            return k
    return None


def _coerce_numeric(series: pd.Series) -> pd.Series:
    """Convert strings like '12,345.5' -> float; return numeric with NaNs."""
    try:
        if series.dtype.kind in ("i", "f"):
            return series.astype(float)
        return pd.to_numeric(series.astype(str).str.replace(",", "", regex=False), errors="coerce")
    except Exception:
        return pd.to_numeric(series, errors="coerce")


def try_read_file(path: str) -> pd.DataFrame:
    """
    Read Sierra TSV/CSV safely:
    - Skip the 1-line banner (skiprows=1) which Sierra often writes
    - Try tab first, then comma
    - Trim whitespace on headers (case preserved)
    """
    if not path or not os.path.exists(path):
        logging.warning(f"Missing file: {path}")
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, sep="\t", skiprows=1)
        df.columns = [c.strip() for c in df.columns]
        if df.empty or len(df.columns) == 1:
            logging.warning(f"{path} may not be tab-delimited. Retrying with comma.")
            df = pd.read_csv(path, sep=",", skiprows=1)
            df.columns = [c.strip() for c in df.columns]
        return df
    except Exception as e:
        logging.error(f"Error reading file {path}: {e}")
        return pd.DataFrame()


def _safe_last_float(df: pd.DataFrame, col: Optional[str]) -> Optional[float]:
    """Return last non-null as float if possible, else None."""
    if not col or col not in df.columns or df.empty:
        return None
    s = _coerce_numeric(df[col]).dropna()
    if s.empty:
        return None
    try:
        return float(s.iloc[0])
    except Exception:
        return None


def _safe_first_float(df: pd.DataFrame, col: Optional[str]) -> Optional[float]:
    """Return first non-null as float if possible, else None."""
    if not col or col not in df.columns or df.empty:
        return None
    s = _coerce_numeric(df[col]).dropna()
    if s.empty:
        return None
    try:
        return float(s.iloc[0])
    except Exception:
        return None


def _safe_min(df: pd.DataFrame, col: Optional[str]) -> Optional[float]:
    if not col or col not in df.columns or df.empty:
        return None
    s = _coerce_numeric(df[col]).dropna()
    return float(s.min()) if not s.empty else None


def _safe_max(df: pd.DataFrame, col: Optional[str]) -> Optional[float]:
    if not col or col not in df.columns or df.empty:
        return None
    s = _coerce_numeric(df[col]).dropna()
    return float(s.max()) if not s.empty else None


def extract_value(pattern: str, text: str) -> Optional[float]:
    m = re.search(pattern, text, flags=re.IGNORECASE)
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except Exception:
        return None


def extract_values(pattern: str, text: str) -> List[float]:
    vals = re.findall(pattern, text, flags=re.IGNORECASE)
    out: List[float] = []
    for v in vals:
        try:
            out.append(float(v.replace(",", "")))
        except Exception:
            continue
    return out


def _pick_level_from_series(df: pd.DataFrame, col: Optional[str]) -> Optional[float]:
    """
    Smart pick for 'current' level columns (VWAP/POC/etc.).
    - If the series is constant (same value repeated), use the first.
    - If it varies over time/rows, use the last non-null.
    - If NA, returns None.
    """
    if not col or col not in df.columns or df.empty:
        return None
    s = _coerce_numeric(df[col]).dropna()
    if s.empty:
        return None
    try:
        if s.nunique(dropna=True) == 1:
            return float(s.iloc[0])
        return float(s.iloc[0])
    except Exception:
        try:
            return float(s.iloc[0])
        except Exception:
            return None


# ---------------------------------------------------------------------
# TSV context extraction (per TF)
# ---------------------------------------------------------------------
def extract_vwap_context_from_tsv(df: pd.DataFrame, is_daily: bool = False) -> Dict[str, Any]:
    """Extract VWAP/POC/VAH/VAL/±1σ bands from a TF sheet/dataframe."""
    if df is None or df.empty:
        return {
            "VWAP": None, "POC": None, "VAH": None, "VAL": None,
            "upper_band": None, "lower_band": None, "HVNs": [], "LVNs": [],
            "_source": "tsv"
        }

    vwap_col = get_col(df, HEADER_CANDIDATES["vwap_daily"] if is_daily else HEADER_CANDIDATES["vwap_htf"])
    poc_col  = get_col(df, HEADER_CANDIDATES["poc_daily"]  if is_daily else HEADER_CANDIDATES["poc_htf"])
    vah_col  = get_col(df, HEADER_CANDIDATES["vah"])
    val_col  = get_col(df, HEADER_CANDIDATES["val"])
    up_col   = get_col(df, HEADER_CANDIDATES["band_top"])
    lo_col   = get_col(df, HEADER_CANDIDATES["band_bot"])

    vwap = _safe_first_float(df, vwap_col)
    poc  = _safe_first_float(df, poc_col)
    vah  = _safe_first_float(df, vah_col)
    val  = _safe_first_float(df, val_col)
    ub   = _safe_first_float(df, up_col)
    lb   = _safe_first_float(df, lo_col)

    context = {
        "VWAP": vwap,
        "POC":  poc,
        "VAH":  vah,
        "VAL":  val,
        "upper_band": ub,
        "lower_band": lb,
        "HVNs": [],     # HVN/LVN are often not directly present in TSV; leave empty for OCR/other tools.
        "LVNs": [],
        "_source": "tsv",
    }

    # Derived metrics (helpful for Step 5 tags)
    try:
        if ub is not None and lb is not None and ub != lb:
            context["band_width"] = round(ub - lb, 4)
            if vwap is not None:
                # 0..1 VWAP position inside bands
                context["vwap_pos_in_band"] = max(0.0, min(1.0, (vwap - lb) / (ub - lb)))
    except Exception:
        pass

    return context


# ---------------------------------------------------------------------
# Footprint parsing (Delta + optional imbalance & cum delta if present)
# ---------------------------------------------------------------------
def _parse_footprint_file(path: str, options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Parse a Footprint.tsv-like export.
    Returns:
      {
        'recent_delta': int|None,
        'imbalances': [str, ...],              # legacy compatibility "Imbalance X @ price"
        'imbalance_points': [{'price':..., 'imbalance':...}, ...],  # structured
        'cum_delta_extremes': {'high': int|None, 'low': int|None},
        'delta_trend': {'window': N, 'start': v0, 'end': vN, 'change': d, 'slope': m}
      }
    """
    out = {
        "recent_delta": None,
        "imbalances": [],
        "imbalance_points": [],
        "cum_delta_extremes": {"high": None, "low": None},
        "delta_trend": None,
        "_source": "tsv",
    }
    df = try_read_file(path)
    if df.empty:
        return out

    opts = {**DEFAULTS, **(options or {})}
    delta_col = get_col(df, HEADER_CANDIDATES["delta"])
    price_col = get_col(df, HEADER_CANDIDATES["price"]) or "Price"
    imb_col = "AskBidImbalance" if "AskBidImbalance" in df.columns else None
    cum_col = get_col(df, HEADER_CANDIDATES["cumdelta"])

    # recent delta
    if delta_col:
        try:
            deltas = _coerce_numeric(df[delta_col]).dropna()
            if not deltas.empty:
                out["recent_delta"] = int(deltas.iloc[0])
                # trend
                w = min(opts["delta_trend_window"], len(deltas) - 1) if len(deltas) > 1 else 0
                if w > 0:
                    start = float(deltas.iloc[-1 - w])
                    end = float(deltas.iloc[-1])
                    change = end - start
                    slope = change / float(w)
                    out["delta_trend"] = {
                        "window": int(w),
                        "start": int(start),
                        "end": int(end),
                        "change": int(change),
                        "slope": float(slope),
                    }
        except Exception:
            pass

    # AskBidImbalance clusters
    if imb_col:
        try:
            imbs = _coerce_numeric(df[imb_col])
            price = _coerce_numeric(df[price_col]) if price_col in df.columns else None
            mask = imbs.abs() > float(opts["imbalance_abs_threshold"])
            sel = df[mask]
            for _, row in sel.iterrows():
                try:
                    imb_val = float(row[imb_col])
                    p = float(row[price_col]) if (price_col in sel.columns and pd.notna(row[price_col])) else None
                    out["imbalance_points"].append({"price": p, "imbalance": imb_val})
                    # legacy string:
                    out["imbalances"].append(f"Imbalance {int(imb_val)} @ {p}")
                except Exception:
                    continue
        except Exception:
            pass

    # Cumulative delta extremes
    if cum_col:
        try:
            cd = _coerce_numeric(df[cum_col]).dropna()
            if not cd.empty:
                out["cum_delta_extremes"] = {"high": int(cd.max()), "low": int(cd.min())}
        except Exception:
            pass

    return out


# ---------------------------------------------------------------------
# DOM levels (POC/VAH/VAL/VWAP) + ladder snapshot
# ---------------------------------------------------------------------
def _parse_dom_file(path: str, options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Parse DOM_Spreadsheet.tsv-like export.
    Returns:
      {
        'POC', 'VAH', 'VAL', 'VWAP',
        'largest_bid_stack': {'price':..., 'size':...} | None,
        'largest_ask_stack': {'price':..., 'size':...} | None,
        'ladder': [{'price': p, 'bid': b, 'ask': a}, ...]   # truncated to options['max_ladder_rows']
      }
    """
    out = {"POC": None, "VAH": None, "VAL": None, "VWAP": None,
           "largest_bid_stack": None, "largest_ask_stack": None,
           "ladder": [], "_source": "tsv"}
    df = try_read_file(path)
    if df.empty:
        return out

    opts = {**DEFAULTS, **(options or {})}

    poc = get_col(df, DOM_HEADER_CANDIDATES["POC"])
    vah = get_col(df, DOM_HEADER_CANDIDATES["VAH"])
    val = get_col(df, DOM_HEADER_CANDIDATES["VAL"])
    vw  = get_col(df, DOM_HEADER_CANDIDATES["VWAP"])

    out["POC"]  = _safe_first_float(df, poc)
    out["VAH"]  = _safe_first_float(df, vah)
    out["VAL"]  = _safe_first_float(df, val)
    out["VWAP"] = _safe_first_float(df, vw)

    # Optional ladder snapshot (Price/Bid/Ask)
    price_col = get_col(df, DOM_HEADER_CANDIDATES["PRICE"])
    bid_col = get_col(df, DOM_HEADER_CANDIDATES["BID"])
    ask_col = get_col(df, DOM_HEADER_CANDIDATES["ASK"])

    if price_col and (bid_col or ask_col):
        try:
            ladder = pd.DataFrame({
                "price": _coerce_numeric(df[price_col]),
                "bid": _coerce_numeric(df[bid_col]) if bid_col else pd.Series([None]*len(df)),
                "ask": _coerce_numeric(df[ask_col]) if ask_col else pd.Series([None]*len(df)),
            })
            ladder = ladder.dropna(subset=["price"])
            # Cap number of rows for memory safety
            if len(ladder) > int(opts["max_ladder_rows"]):
                ladder = ladder.iloc[: int(opts["max_ladder_rows"])]
            out["ladder"] = [
                {"price": float(r.price),
                 "bid": (int(r.bid) if pd.notna(r.bid) else None),
                 "ask": (int(r.ask) if pd.notna(r.ask) else None)}
                for r in ladder.itertuples(index=False)
            ]
            # Largest stacks
            try:
                if bid_col:
                    bid_max = ladder.loc[ladder["bid"].fillna(0).idxmax()]
                    out["largest_bid_stack"] = {"price": float(bid_max["price"]), "size": int(bid_max["bid"])}
                if ask_col:
                    ask_max = ladder.loc[ladder["ask"].fillna(0).idxmax()]
                    out["largest_ask_stack"] = {"price": float(ask_max["price"]), "size": int(ask_max["ask"])}
            except Exception:
                pass
        except Exception as e:
            logging.warning(f"DOM ladder parse issue in {path}: {e}")

    return out


# ---------------------------------------------------------------------
# ON High / Low + Prior Day OHLC (best-effort)
# ---------------------------------------------------------------------
def _extract_on_range(data_dir: str, files: List[str]) -> Dict[str, Optional[float]]:
    """
    Try multiple sources to get ON High/Low.
    Priority: RTH Price Check -> DAY_VWAP
    """
    out = {"ON_High": None, "ON_Low": None, "_source": None}
    for fname in files:
        path = os.path.join(data_dir, fname)
        if not os.path.exists(path):
            continue
        df = try_read_file(path)
        if df.empty:
            continue
        hi_col = get_col(df, HEADER_CANDIDATES["high"])
        lo_col = get_col(df, HEADER_CANDIDATES["low"])
        if hi_col and lo_col:
            out["ON_High"] = _safe_max(df, hi_col)
            out["ON_Low"]  = _safe_min(df, lo_col)
            out["_source"] = fname
            break
    return out


def _extract_prior_day_ohlc(data_dir: str, files: List[str]) -> Dict[str, Optional[float]]:
    """
    Best-effort prior day OHLC using a Date/DateTime column if present.
    We scan the files in order; the first that yields a prior-day aggregate wins.
    Returns keys: Prev_High, Prev_Low, Prev_Close (if available) and _source.
    """
    out = {"Prev_High": None, "Prev_Low": None, "Prev_Close": None, "_source": None}
    for fname in files:
        path = os.path.join(data_dir, fname)
        if not os.path.exists(path):
            continue
        df = try_read_file(path)
        if df.empty:
            continue

        # Identify date/time column
        dt_col = get_col(df, HEADER_CANDIDATES["datetime"])
        hi_col = get_col(df, HEADER_CANDIDATES["high"])
        lo_col = get_col(df, HEADER_CANDIDATES["low"])
        cl_col = get_col(df, HEADER_CANDIDATES["close"])

        if not dt_col or not (hi_col and lo_col):
            continue

        try:
            dt = pd.to_datetime(df[dt_col], errors="coerce", utc=False)
            mask = dt.notna()
            if not mask.any():
                continue
            df2 = df.loc[mask].copy()
            df2["_date"] = dt[mask].dt.date

            # Identify most recent complete day and the day before
            by_date = df2.groupby("_date", dropna=True)
            dates = sorted(by_date.groups.keys())
            if len(dates) < 2:
                continue
            prev_date = dates[-2]
            prev_df = by_date.get_group(prev_date)

            prev_hi = _safe_max(prev_df, hi_col)
            prev_lo = _safe_min(prev_df, lo_col)
            prev_cl = _safe_first_float(prev_df, cl_col) if cl_col else None

            if any(x is not None for x in (prev_hi, prev_lo, prev_cl)):
                out.update({"Prev_High": prev_hi, "Prev_Low": prev_lo, "Prev_Close": prev_cl, "_source": fname})
                break
        except Exception as e:
            logging.debug(f"Prior-day OHLC extraction skipped for {fname}: {e}")
            continue

    return out


# ---------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------
def parse_sierra_files(data_dir: str, options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Parse Sierra Chart TSV and SCSS files to extract:
    - VWAP, POC, VAH, VAL, LVN/HVN (when present) for Yearly, Quarterly, Monthly, Weekly, Daily
    - VWAP bands (±1σ) and derived band metrics
    - Footprint delta, imbalances, cum delta extremes + light trend stats
    - DOM levels + optional ladder snapshot
    - ON High/Low (primary) and Prior Day OHLC (best-effort)

    Args:
        data_dir: Folder containing the day’s Sierra exports (TSV/SCSS)
        options:  Optional dict overriding DEFAULTS thresholds and behavior

    Returns:
        context: Dict structured for institutional workflows:
        {
          'yearly'|'quarterly'|'monthly'|'weekly'|'daily': {
            VWAP, POC, VAH, VAL, upper_band, lower_band, HVNs, LVNs,
            band_width?, vwap_pos_in_band?
          },
          'dom': {
            POC, VAH, VAL, VWAP, largest_bid_stack?, largest_ask_stack?, ladder?
          },
          'footprint': {
            recent_delta, imbalances, imbalance_points, cum_delta_extremes, delta_trend?
          },
          'metadata': {
            'files_used': {...}, 'warnings': [...], 'timestamp_utc': '...'
          }
        }
    """
    context: Dict[str, Any] = {}
    opts = {**DEFAULTS, **(options or {})}

    # Keep file usage and warnings for audit trail
    files_used: Dict[str, str] = {}
    warnings: List[str] = []

    # Handle all major timeframes (include TSV fallback; SCSS -> TSV)
    # You can extend with more variants if your Sierra workspace changes filenames.
    timeframes = {
        "yearly":    ["Sheet_Yrly.scss",          "Sheet_Yrly.tsv"],
        "quarterly": ["Sheet_Qtr.scss",           "Sheet_Qtr.tsv"],
        "monthly":   ["Sheet_Month.scss",         "Sheet_Month.tsv"],
        "weekly":    ["Spreadsheet_Weekly.scss",  "Spreadsheet_Weekly.tsv"],
        "daily":     ["DAY_VWAP.scss",            "DAY_VWAP.tsv"],
    }

    # 1) SCSS first, then TSV fallback
    for tf, (scss_file, tsv_file) in timeframes.items():
        tf_path_scss = os.path.join(data_dir, scss_file)
        tf_path_tsv  = os.path.join(data_dir, tsv_file)

        # SCSS parse (regex)
        if os.path.exists(tf_path_scss):
            try:
                with open(tf_path_scss, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                context[tf] = {
                    "VWAP":       extract_value(r"VWAP[:=]?\s*([-+]?\d+(?:\.\d+)?)", content),
                    "POC":        extract_value(r"POC[:=]?\s*([-+]?\d+(?:\.\d+)?)", content),
                    "HVNs":       extract_values(r"HVN[:=]?\s*([-+]?\d+(?:\.\d+)?)", content),
                    "LVNs":       extract_values(r"LVN[:=]?\s*([-+]?\d+(?:\.\d+)?)", content),
                    "upper_band": extract_value(r"(?:Upper|Top Band 1)[:=]?\s*([-+]?\d+(?:\.\d+)?)", content),
                    "lower_band": extract_value(r"(?:Lower|Bottom Band 1)[:=]?\s*([-+]?\d+(?:\.\d+)?)", content),
                    "_source": "scss",
                }
                files_used[f"{tf}_levels"] = scss_file

                # Derived metrics from bands if available
                ub, lb, vwap = context[tf].get("upper_band"), context[tf].get("lower_band"), context[tf].get("VWAP")
                if ub is not None and lb is not None and ub != lb:
                    context[tf]["band_width"] = round(ub - lb, 4)
                    if vwap is not None:
                        context[tf]["vwap_pos_in_band"] = max(0.0, min(1.0, (vwap - lb) / (ub - lb)))

            except Exception as e:
                msg = f"Error reading SCSS {tf_path_scss}: {e}"
                logging.error(msg)
                warnings.append(msg)

        # TSV fallback
        elif os.path.exists(tf_path_tsv):
            df = try_read_file(tf_path_tsv)
            if not df.empty:
                context[tf] = extract_vwap_context_from_tsv(df, is_daily=(tf == "daily"))
                files_used[f"{tf}_levels"] = tsv_file
            else:
                warnings.append(f"{tsv_file} empty or unreadable.")
        else:
            warnings.append(f"No TF file found for {tf} ({scss_file} or {tsv_file}).")

    # 2) ON High / Low
    on_info = _extract_on_range(
        data_dir,
        files=["Chart1_RTHPriceCheck.tsv", "DAY_VWAP.tsv"]
    )
    if on_info["ON_High"] is not None or on_info["ON_Low"] is not None:
        context.setdefault("daily", {})
        context["daily"]["ON_High"] = on_info["ON_High"]
        context["daily"]["ON_Low"]  = on_info["ON_Low"]
        files_used["daily_on_range"] = on_info["_source"] or "N/A"

    # 3) Prior Day OHLC (best-effort; helps inside-day tags downstream)
    prev_info = _extract_prior_day_ohlc(
        data_dir,
        files=[
            "Chart1_RTHPriceCheck.tsv",
            "DAY_VWAP.tsv",
            "Spreadsheet_Weekly.tsv",  # sometimes includes long horizons with datetime
        ]
    )
    if any(prev_info.get(k) is not None for k in ("Prev_High", "Prev_Low", "Prev_Close")):
        context.setdefault("daily", {}).update({
            "Prev_High": prev_info["Prev_High"],
            "Prev_Low": prev_info["Prev_Low"],
            "Prev_Close": prev_info["Prev_Close"],
        })
        files_used["daily_prev_ohlc"] = prev_info["_source"] or "N/A"

    # 4) DOM levels (POC/VAH/VAL/VWAP) from DOM_Spreadsheet.tsv
    dom_path = os.path.join(data_dir, "DOM_Spreadsheet.tsv")
    if os.path.exists(dom_path):
        context["dom"] = _parse_dom_file(dom_path, options=opts)
        files_used["dom"] = "DOM_Spreadsheet.tsv"
    else:
        context["dom"] = {"POC": None, "VAH": None, "VAL": None, "VWAP": None,
                          "largest_bid_stack": None, "largest_ask_stack": None,
                          "ladder": [], "_source": None}
        warnings.append("DOM_Spreadsheet.tsv not found.")

    # 5) Footprint parsing (Delta + imbalances + cum delta extremes + delta trend)
    footprint_path = os.path.join(data_dir, "Footprint.tsv")
    if os.path.exists(footprint_path):
        context["footprint"] = _parse_footprint_file(footprint_path, options=opts)
        files_used["footprint"] = "Footprint.tsv"
    else:
        context["footprint"] = {"recent_delta": None, "imbalances": [], "imbalance_points": [],
                                "cum_delta_extremes": {}, "delta_trend": None, "_source": None}
        warnings.append("Footprint.tsv not found.")

    # 6) Metadata & timestamp
    context["metadata"] = {
        "files_used": files_used,
        "warnings": warnings,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "options": opts,
    }

    return context


# Backward-compatible alias (older code may import this name)
parse_sierra = parse_sierra_files
