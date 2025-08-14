# src/event_engine.py
"""
Event Engine (Upgraded)
======================

Purpose
-------
Real-time detection of *institutional-grade* order flow events for ES (or similar
futures), designed to be consumed by the Sierra Chart WebSocket loop (see
`sierra_ws.py`). This module now supports:

1) Robust ATR(14) calculation from Sierra TSV (unchanged API, more safeguards).
2) Enhanced streaming event detection with persistent state:
   • Liquidity Events (stack/pull by level)
   • Delta Flip (windowed, sign-aware, magnitude gated)
   • VWAP Breach (with delta / liquidity confirmation)
   • LVN Proximity (from Step 5 context)
   • VWAP Band Tests (Upper/Lower band proximity)
   • Value Area Transitions (below→inside, above→inside, etc.)
   • Liquidity Flip (stacked liquidity “on the wrong side” of VWAP)

3) Optional injection of **Step 5 static context** (VWAP bands, VAH/VAL, LVNs)
   via `set_static_context(context: dict)` so live detections align with
   the morning prep levels.

Backwards Compatibility
-----------------------
• `calculate_atr(tsv_file, period=14)` – same signature.
• `detect_events(dom_snapshot, delta, price, vwap, thresholds)` – same signature,
  now accepts additional optional `context` but defaults to `None`. The return
  type remains `(events, liquidity_changes)` where `events` is a list of tuples
  like `("Event Name", payload)` and `liquidity_changes` is a list of
  `(price_level, delta_size)` pairs. Existing callers (e.g., `sierra_ws.py`)
  continue to work unchanged.

Thresholds / Tuning
-------------------
`thresholds` is a dict the caller provides (see `sierra_ws.py`). New fields are optional:

- liquidity_threshold: int      # min absolute size change at a level to register a Liquidity Event
- delta_flip_threshold: int     # min |Δdelta_window| to call a Delta Flip
- vwap_delta_confirmation: int  # min delta at/near VWAP to confirm the breach
- lvn_proximity: float          # max distance (points) to flag LVN Proximity
- band_proximity_pct: float     # % proximity to bands for tests (e.g., 0.95 = within 5% of band)
- value_area_buffer: float      # small buffer (points) when checking VAH/VAL transitions
- delta_window: int             # number of recent deltas to retain for flip calc (default 10)
- price_window: int             # optional rolling price window for additional analytics (not required)

Implementation Notes
--------------------
- The engine maintains global state for DOM levels, rolling deltas, and last price.
- If Step 5 static context is provided, it’s cached globally and used for LVNs,
  VAH/VAL, and VWAP bands.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Dict, Tuple, List, Optional

import pandas as pd

# --------------------------------------------------------------------------------------
# Global State (kept intentionally simple; thread safety delegated to single WS thread)
# --------------------------------------------------------------------------------------
_dom_state: Dict[float, float] = {}     # last known size per price level
_delta_window: deque = deque(maxlen=10) # rolling recent deltas
_last_price: Optional[float] = None     # previous tick price
_static_ctx: Dict = {}                  # injected Step 5 context (optional)


# --------------------------------------------------------------------------------------
# Public API: Context Injection (from Step 5)
# --------------------------------------------------------------------------------------
def set_static_context(context: Dict) -> None:
    """
    Inject static institutional context computed in Step 5 (VWAP, VAH/VAL, LVNs, upper/lower bands, etc.)

    Parameters
    ----------
    context : dict
        Expected keys (any subset is fine):
        {
            'daily': {
                'VWAP': float,
                'VAH': float, 'VAL': float,
                'upper_band': float, 'lower_band': float,
                'LVNs': List[float], 'HVNs': List[float],
                'ON_High': float, 'ON_Low': float
            },
            'weekly': {...}, 'monthly': {...}, 'quarterly': {...}, 'yearly': {...}
        }
    """
    global _static_ctx
    _static_ctx = context or {}
    logging.info("EventEngine: Static context injected with keys: %s", list(_static_ctx.keys()))


# --------------------------------------------------------------------------------------
# ATR (unchanged API; improved robustness)
# --------------------------------------------------------------------------------------
def calculate_atr(tsv_file: str, period: int = 14) -> Optional[float]:
    """
    Compute ATR(period) from a Sierra TSV export.

    Parameters
    ----------
    tsv_file : str
        Path to Sierra TSV (tab-separated) with a 1-line banner header (skipped).
    period : int
        ATR lookback.

    Returns
    -------
    float or None
        Rounded ATR value or None on failure.
    """
    try:
        df = pd.read_csv(tsv_file, sep="\t", skiprows=[0])
        # Try to infer common Sierra column headers (agnostic to ID prefixes)
        high_col = next((c for c in df.columns if c.endswith("] High")), None)
        low_col  = next((c for c in df.columns if c.endswith("] Low")), None)
        close_col= next((c for c in df.columns if c.endswith("] Last") or c.endswith("] Close")), None)

        if not (high_col and low_col and close_col):
            raise ValueError("Missing OHLC columns in TSV. "
                             "Expected columns ending with '] High', '] Low', and '] Last'/' ] Close'.")

        # Coerce numerics safely
        h = pd.to_numeric(df[high_col], errors="coerce")
        l = pd.to_numeric(df[low_col], errors="coerce")
        c = pd.to_numeric(df[close_col], errors="coerce").shift(1)  # prior close for TR components

        tr = pd.concat([
            (h - l).abs(),
            (h - c).abs(),
            (l - c).abs()
        ], axis=1).max(axis=1)

        atr_series = tr.rolling(window=period, min_periods=period).mean()
        atr_first = atr_series.dropna()
        if atr_first.empty:
            return None
        return round(float(atr_first.iloc[0]), 2)
    
    except Exception as e:
        logging.error(f"ATR Calculation Error: {e}")
        return None


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _get_threshold(thresholds: Dict, key: str, default):
    try:
        val = thresholds.get(key, default)
        return default if val is None else val
    except Exception:
        return default

def _nearest_level(levels: List[float], price: float) -> Tuple[Optional[float], Optional[float]]:
    """
    Return (nearest_level, distance) to `price` from a list of levels.
    """
    if not levels or price is None:
        return None, None
    best = None
    best_dist = None
    for lvl in levels:
        try:
            d = abs(price - float(lvl))
        except Exception:
            continue
        if best_dist is None or d < best_dist:
            best, best_dist = float(lvl), d
    return best, best_dist

def _value_area_transition(prev_price: Optional[float], price: Optional[float],
                           val: Optional[float], vah: Optional[float],
                           buffer_pts: float) -> Optional[str]:
    """
    Detect transitions relative to Value Area with a small buffer.
    Returns a label like 'Below->Inside', 'Above->Inside', 'Inside->Above', etc.
    """
    if price is None or prev_price is None or val is None or vah is None:
        return None
    lo = min(val, vah)
    hi = max(val, vah)
    # Buffer to avoid false positives on tiny oscillations
    lo_b = lo - buffer_pts
    hi_b = hi + buffer_pts

    def where(px: float) -> str:
        if px < lo_b:
            return "Below"
        if px > hi_b:
            return "Above"
        return "Inside"

    before = where(prev_price)
    after = where(price)
    if before != after:
        return f"{before}->{after}"
    return None

def _liquidity_flip(dom_snapshot: Dict[float, float],
                    price: Optional[float],
                    vwap: Optional[float]) -> Optional[str]:
    """
    Detect a 'liquidity flip':
    - Largest stacked *bid* appears *above* VWAP (unexpected) or
    - Largest stacked *offer* appears *below* VWAP (unexpected).

    Returns a short label if detected, else None.
    """
    if not dom_snapshot or vwap is None:
        return None

    # Identify the largest bid side (<= price) and ask side (>= price) if price is provided.
    # If price is None, consider all levels vs vwap.
    largest_bid = (None, 0.0)  # (level, size)
    largest_ask = (None, 0.0)

    for lvl, sz in dom_snapshot.items():
        try:
            lvl_f = float(lvl)
            sz_f = float(sz)
        except Exception:
            continue

        # Simple heuristic classification around current price (if available).
        if price is not None:
            if lvl_f <= price and sz_f > largest_bid[1]:
                largest_bid = (lvl_f, sz_f)
            if lvl_f >= price and sz_f > largest_ask[1]:
                largest_ask = (lvl_f, sz_f)
        else:
            # Without last price, just track global maxima
            if sz_f > largest_bid[1]:
                largest_bid = (lvl_f, sz_f)
            if sz_f > largest_ask[1]:
                largest_ask = (lvl_f, sz_f)

    bid_lvl = largest_bid[0]
    ask_lvl = largest_ask[0]

    # Flip definitions relative to VWAP
    if bid_lvl is not None and bid_lvl > vwap:
        return "LiquidityFlip: Bid>VWAP"
    if ask_lvl is not None and ask_lvl < vwap:
        return "LiquidityFlip: Offer<VWAP"
    return None


# --------------------------------------------------------------------------------------
# Main: Event Detection
# --------------------------------------------------------------------------------------
def detect_events(dom_snapshot: Dict[float, float],
                  delta: int,
                  price: Optional[float],
                  vwap: Optional[float],
                  thresholds: Dict,
                  context: Optional[Dict] = None
                  ) -> Tuple[List[Tuple[str, object]], List[Tuple[float, float]]]:
    """
    Detect key live events. Returns (events, liquidity_changes).

    Parameters
    ----------
    dom_snapshot : dict[price_level -> size]
        Latest DOM picture (aggregated). Typically updated each message by Sierra WS.
    delta : int
        Last footprint delta (tick-level or aggregated per incoming message).
    price : float | None
        Last traded price if available.
    vwap : float | None
        Current session VWAP if provided by feed.
    thresholds : dict
        Tuning knobs. See header for supported keys.
    context : dict | None
        Optional, Step 5 static context (if not injected globally).
        If None, the engine uses any previously injected static context.

    Returns
    -------
    events : list[ (event_name: str, payload: object) ]
    liquidity_changes : list[ (price_level: float, size_delta: float) ]
    """
    # Resolve context from argument or global
    ctx = context if context is not None else _static_ctx
    daily_ctx = (ctx or {}).get("daily", {}) if ctx else {}

    # Thresholds (with safe defaults)
    liq_th = _get_threshold(thresholds, "liquidity_threshold", 300)
    delta_flip_th = _get_threshold(thresholds, "delta_flip_threshold", 800)
    vwap_delta_conf = _get_threshold(thresholds, "vwap_delta_confirmation", 300)
    lvn_prox_pts = _get_threshold(thresholds, "lvn_proximity", 1.0)                # points
    band_prox_pct = _get_threshold(thresholds, "band_proximity_pct", 0.95)         # 95% of band distance
    va_buffer = _get_threshold(thresholds, "value_area_buffer", 0.5)               # points
    delta_win = int(_get_threshold(thresholds, "delta_window", 10))

    # Update rolling state
    global _dom_state, _delta_window, _last_price
    if _delta_window.maxlen != max(1, delta_win):
        _delta_window = deque(_delta_window, maxlen=max(1, delta_win))

    # -------------------------------
    # 1) Liquidity Change Detection
    # -------------------------------
    liquidity_changes: List[Tuple[float, float]] = []
    try:
        for lvl, size in (dom_snapshot or {}).items():
            old = _dom_state.get(lvl, 0.0)
            diff = float(size) - float(old)
            if abs(diff) >= liq_th:
                liquidity_changes.append((float(lvl), float(diff)))
    except Exception as e:
        logging.error("Liquidity change calc error: %s", e)

    # Replace global snapshot
    _dom_state = dict(dom_snapshot or {})

    events: List[Tuple[str, object]] = []
    if liquidity_changes:
        events.append(("Liquidity Event", liquidity_changes))

    # -------------------------------
    # 2) Delta Flip (windowed)
    # -------------------------------
    try:
        _delta_window.append(int(delta))
        if len(_delta_window) >= 2:
            delta_change = _delta_window[-1] - _delta_window[0]
            # Sign-aware flip: change of sign with magnitude OR large net change
            if abs(delta_change) > delta_flip_th:
                # Optional sign test (keep permissive by default)
                sign_change = (_delta_window[-1] >= 0 > _delta_window[0]) or (_delta_window[-1] < 0 <= _delta_window[0])
                label = "Delta Flip" if sign_change else "Delta Momentum Shift"
                events.append((label, {
                    "start": _delta_window[0],
                    "end": _delta_window[-1],
                    "window": len(_delta_window),
                    "net_change": delta_change
                }))
    except Exception as e:
        logging.error("Delta flip calculation error: %s", e)

    # -------------------------------
    # 3) VWAP Breach (with confirmation)
    # -------------------------------
    try:
        if price is not None and vwap is not None:
            # within ~1 point of VWAP constitutes a "near" breach
            near_vwap = abs(float(price) - float(vwap)) < 1.0
            if near_vwap:
                # Confirmation by delta and/or notable liquidity change
                liquidity_confirm = any(abs(chg) >= (liq_th * 2) for _, chg in liquidity_changes)
                delta_confirm = abs(int(delta)) >= int(vwap_delta_conf)
                if delta_confirm or liquidity_confirm:
                    events.append(("VWAP Breach", {
                        "price": float(price),
                        "vwap": float(vwap),
                        "delta": int(delta),
                        "liquidity_confirm": liquidity_confirm
                    }))
    except Exception as e:
        logging.error("VWAP breach logic error: %s", e)

    # -------------------------------
    # 4) LVN Proximity (from Step 5)
    # -------------------------------
    try:
        if price is not None and daily_ctx:
            lvns = daily_ctx.get("LVNs") or []
            nearest_lvn, dist = _nearest_level(lvns, float(price))
            if nearest_lvn is not None and dist is not None and dist <= float(lvn_prox_pts):
                events.append(("LVN Proximity", {
                    "price": float(price),
                    "level": nearest_lvn,
                    "distance": round(dist, 2)
                }))
    except Exception as e:
        logging.error("LVN proximity logic error: %s", e)

    # -------------------------------
    # 5) VWAP Band Tests (Upper/Lower)
    # -------------------------------
    try:
        if price is not None and daily_ctx:
            ub = daily_ctx.get("upper_band")
            lb = daily_ctx.get("lower_band")
            if ub is not None and lb is not None and ub != lb:
                lo = float(lb)
                hi = float(ub)
                # Normalize position 0..1
                pos = (float(price) - lo) / (hi - lo)
                if pos >= float(band_prox_pct):
                    events.append(("VWAP Upper Band Test", {
                        "price": float(price),
                        "upper_band": hi,
                        "position": round(float(pos), 3)
                    }))
                elif pos <= (1.0 - float(band_prox_pct)):
                    events.append(("VWAP Lower Band Test", {
                        "price": float(price),
                        "lower_band": lo,
                        "position": round(float(pos), 3)
                    }))
    except Exception as e:
        logging.error("VWAP band test logic error: %s", e)

    # -------------------------------
    # 6) Value Area Transitions
    # -------------------------------
    try:
        if price is not None and _last_price is not None and daily_ctx:
            vah = daily_ctx.get("VAH")
            val = daily_ctx.get("VAL")
            if vah is not None and val is not None:
                trans = _value_area_transition(_last_price, float(price), float(val), float(vah), float(va_buffer))
                if trans:
                    events.append(("Value Area Transition", {
                        "transition": trans,
                        "price": float(price),
                        "VAH": float(vah),
                        "VAL": float(val),
                        "buffer": float(va_buffer)
                    }))
    except Exception as e:
        logging.error("Value area transition logic error: %s", e)

    # -------------------------------
    # 7) Liquidity Flip (unexpected stacks vs VWAP)
    # -------------------------------
    try:
        flip_label = _liquidity_flip(dom_snapshot or {}, price, vwap)
        if flip_label:
            events.append((flip_label, {}))
    except Exception as e:
        logging.error("Liquidity flip logic error: %s", e)

    # Update last price for next call
    _last_price = float(price) if price is not None else _last_price

    return events, liquidity_changes
