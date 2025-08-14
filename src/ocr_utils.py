# src/ocr_utils.py
"""
Institutional Chart Screenshot Interpreter (Enhanced)
-----------------------------------------------------
This module OCRs a folder of Sierra Chart screenshots and converts the
raw text into a structured, auction-theory friendly context.

What's new vs. the previous version:
- Stronger OCR preprocessing pipeline (multi-scale, sharpening, threshold variants)
- Smarter chart-type classification (filename + OCR-text inference)
- Expanded pattern library:
  • VWAP/POC/LVN/HVN + VAH/VAL + bands (+/- 1 stdev)
  • Overnight High/Low (ONH/ONL), RTH High/Low, Prior Day High/Low (PDH/PDL), IB High/Low
  • Footprint: Delta / Cum Delta / Imbalance + breadth
  • DOM stacks (largest bid/offer levels) with recent list
- Additional analytics:
  • Market Profile bias hints (trend/balance/double-dist) + value-area shift
  • VWAP band compression and skew
  • ON range placement hints vs. value
  • Poor high/low detection heuristics
- Debug payload (optional): per-file OCR text, match stats, and simple confidence proxy
- Backward compatibility: the public API is unchanged:
  * extract_levels_from_image(image_path)
  * interpret_chart_text(chart_type, text)
  * process_chart_folder(folder, return_text=False)

Dependencies
- Pillow (PIL)
- pytesseract
"""

from __future__ import annotations

import os
import re
import logging
from typing import Dict, Any, List, Tuple, Optional

import pytesseract
from PIL import Image, ImageOps, ImageFilter

# ------------------------------------------------------------
# OCR configuration
# ------------------------------------------------------------

_DEFAULT_TESSERACT_CONFIGS = [
    r"--oem 3 --psm 6",    # Assume a block of text
    r"--oem 3 --psm 4",    # Assume a single column of text
    r"--oem 3 --psm 11",   # Sparse text
]

# Price-like numbers. Handles 12,345.75 or 5432.0 or -12.5
_NUMBER = r"[-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?"

# ------------------------------------------------------------
# Utility helpers
# ------------------------------------------------------------

def _resize_variants(img: Image.Image) -> List[Image.Image]:
    """
    Generate scaled variants for better OCR robustness, especially on small fonts.
    """
    variants: List[Image.Image] = []
    try:
        # Base grayscale
        g = ImageOps.grayscale(img)
        base_w, base_h = g.size
        # Up-scale 1.25x and 1.5x (avoid >2x to limit noise)
        for scale in (1.0, 1.25, 1.5):
            if scale == 1.0:
                variants.append(g)
            else:
                variants.append(g.resize((int(base_w * scale), int(base_h * scale)), Image.BICUBIC))
    except Exception as e:
        logging.error(f"_resize_variants error: {e}")
        variants = [ImageOps.grayscale(img)]
    return variants


def _preprocess_variants(img: Image.Image) -> List[Image.Image]:
    """
    Create multiple preprocessing combinations to boost OCR yield:
    - sharpen, gaussian blur then sharpen again
    - simple threshold at several levels
    """
    out: List[Image.Image] = []
    try:
        for scaled in _resize_variants(img):
            out.append(scaled)  # raw grayscale
            out.append(scaled.filter(ImageFilter.SHARPEN))
            out.append(scaled.filter(ImageFilter.GaussianBlur(0.4)).filter(ImageFilter.SHARPEN))
            for th in (150, 170, 190, 210):
                bw = scaled.point(lambda p, t=th: 255 if p > t else 0)
                out.append(bw)
    except Exception as e:
        logging.error(f"_preprocess_variants error: {e}")
        out = [ImageOps.grayscale(img)]
    return out


def _ocr_image_with_meta(img_path: str, configs: Optional[List[str]] = None) -> Tuple[str, Dict[str, Any]]:
    """
    OCR an image with multiple preprocessing passes and Tesseract configs.
    Returns:
        text: concatenated OCR text
        meta: dict with per-pass stats for debugging
    """
    if configs is None:
        configs = _DEFAULT_TESSERACT_CONFIGS

    meta: Dict[str, Any] = {"passes": []}

    try:
        img = Image.open(img_path)
    except Exception as e:
        logging.error(f"Unable to open image {img_path}: {e}")
        return "", meta

    texts: List[str] = []
    try:
        for variant in _preprocess_variants(img):
            for cfg in configs:
                try:
                    txt = pytesseract.image_to_string(variant, config=cfg) or ""
                    txt = re.sub(r"[ \t]+", " ", txt)
                    texts.append(txt)
                    meta["passes"].append({"config": cfg, "chars": len(txt)})
                except Exception as e:
                    logging.warning(f"OCR pass failed ({cfg}) on {img_path}: {e}")
    except Exception as e:
        logging.error(f"OCR batch failed for {img_path}: {e}")

    # Join and lightly normalize newlines
    joined = "\n".join([t for t in texts if t.strip()])
    return joined, meta


def _ocr_image(img_path: str, configs: Optional[List[str]] = None) -> str:
    """
    Backward-compatible OCR helper that returns only the text.
    """
    text, _ = _ocr_image_with_meta(img_path, configs=configs)
    return text


def _to_float(s: str) -> Optional[float]:
    try:
        return float(str(s).replace(",", ""))
    except Exception:
        return None


def _find_all_numbers(pattern: re.Pattern, text: str) -> List[float]:
    values: List[float] = []
    for m in pattern.finditer(text):
        g = m.groups()[-1] if m.groups() else None
        if g is None:
            continue
        v = _to_float(g)
        if v is not None:
            values.append(v)
    return values


def _pct_pos(value: Optional[float], lo: Optional[float], hi: Optional[float]) -> Optional[float]:
    """
    0..1 position of value within [lo, hi]
    """
    try:
        if value is None or lo is None or hi is None or hi == lo:
            return None
        return (value - lo) / (hi - lo)
    except Exception:
        return None


# ------------------------------------------------------------
# Pattern library (expanded)
# ------------------------------------------------------------

_PATTERNS = {
    # Core levels
    "VWAP": re.compile(rf"\bVWAP\b\s*[:=]?\s*({_NUMBER})", re.I),
    "POC": re.compile(rf"\bPOC\b\s*[:=]?\s*({_NUMBER})", re.I),
    "LVN": re.compile(rf"\bLVN\b\s*[:=]?\s*({_NUMBER})", re.I),
    "HVN": re.compile(rf"\bHVN\b\s*[:=]?\s*({_NUMBER})", re.I),
    "VAH": re.compile(rf"\bVAH\b\s*[:=]?\s*({_NUMBER})", re.I),
    "VAL": re.compile(rf"\bVAL\b\s*[:=]?\s*({_NUMBER})", re.I),

    # Bands
    "UPPER": re.compile(rf"\b(?:Upper(?: Band)?(?: 1)?|Top Band 1)\b\s*[:=]?\s*({_NUMBER})", re.I),
    "LOWER": re.compile(rf"\b(?:Lower(?: Band)?(?: 1)?|Bottom Band 1)\b\s*[:=]?\s*({_NUMBER})", re.I),

    # ON & RTH & Prior Day & IB
    "ON_HIGH": re.compile(rf"\b(?:ONH|Overnight High|ON High)\b\s*[:=]?\s*({_NUMBER})", re.I),
    "ON_LOW":  re.compile(rf"\b(?:ONL|Overnight Low|ON Low)\b\s*[:=]?\s*({_NUMBER})", re.I),
    "RTH_HIGH": re.compile(rf"\b(?:RTH High|Regular(?: Trading)? Hours High)\b\s*[:=]?\s*({_NUMBER})", re.I),
    "RTH_LOW":  re.compile(rf"\b(?:RTH Low|Regular(?: Trading)? Hours Low)\b\s*[:=]?\s*({_NUMBER})", re.I),
    "PDH": re.compile(rf"\b(?:PDH|Prior Day High|Prev Day High)\b\s*[:=]?\s*({_NUMBER})", re.I),
    "PDL": re.compile(rf"\b(?:PDL|Prior Day Low|Prev Day Low)\b\s*[:=]?\s*({_NUMBER})", re.I),
    "IBH": re.compile(rf"\b(?:IB High|Initial Balance High|IBH)\b\s*[:=]?\s*({_NUMBER})", re.I),
    "IBL": re.compile(rf"\b(?:IB Low|Initial Balance Low|IBL)\b\s*[:=]?\s*({_NUMBER})", re.I),

    # Footprint / Delta / Imbalances
    "DELTA": re.compile(rf"\bDelta\b\s*[:=]?\s*([-+]?\d+)", re.I),
    "CUMDELTA": re.compile(rf"\bCum(?:\.|ulative)?\s*Delta\b\s*[:=]?\s*([-+]?\d+)", re.I),
    "IMBAL": re.compile(rf"\bImbalance\b\s*[:=]?\s*([-+]?\d+)", re.I),

    # DOM Stacks
    "BID_STACK": re.compile(rf"\b(?:Bid|Bids|BidSize)\b.*?({_NUMBER}).*?@\s*({_NUMBER})", re.I),
    "ASK_STACK": re.compile(rf"\b(?:Ask|Asks|AskSize|Offer)\b.*?({_NUMBER}).*?@\s*({_NUMBER})", re.I),

    # Possible current price printing on screenshots
    "PRICE": re.compile(rf"\b(?:Price|Last|Last Price)\b\s*[:=]?\s*({_NUMBER})", re.I),
}

# ------------------------------------------------------------
# Chart-type classification
# ------------------------------------------------------------

# Filename keywords → chart type
_CHART_MAP: List[Tuple[str, str]] = [
    ("rth price", "rth_price_check"),
    ("rth_price", "rth_price_check"),
    ("price check", "rth_price_check"),
    ("market profile", "market_profile"),
    ("tpo", "market_profile"),
    ("30m tpo", "market_profile"),
    ("day vwap", "day_vwap"),
    ("wr 100k", "weekly_absorption"),
    ("mnth vwap", "monthly_vwap"),
    ("month vwap", "monthly_vwap"),
    ("qtrly vwap", "quarterly_vwap"),
    ("quarter vwap", "quarterly_vwap"),
    ("yrly vwap", "yearly_vwap"),
    ("year vwap", "yearly_vwap"),
    ("footprint", "footprint"),
    ("cum delta", "cum_delta"),
    ("cumulative delta", "cum_delta"),
    ("dom", "dom"),
]

def classify_chart_type(filename: str, ocr_text: Optional[str] = None) -> str:
    """
    1) Filename heuristics
    2) Fallback to OCR-text signals if filename is inconclusive
    """
    name = os.path.basename(filename).lower()
    for key, chart_type in _CHART_MAP:
        if key in name:
            return chart_type

    # Text-based inference
    t = (ocr_text or "").lower()
    if not t:
        return "unknown"

    if "tpo" in t or "market profile" in t:
        return "market_profile"
    if "vwap" in t and ("upper" in t or "lower" in t or "band" in t):
        return "day_vwap"
    if "cumulative delta" in t or re.search(r"\bcum\s*\.?\s*delta\b", t):
        return "cum_delta"
    if "bid" in t and "ask" in t and "@" in t:
        return "dom"
    if "delta" in t and "imbalance" in t:
        return "footprint"
    if "overnight high" in t or "onh" in t or "rth high" in t:
        return "rth_price_check"

    return "unknown"

# ------------------------------------------------------------
# Interpreters per chart type
# ------------------------------------------------------------

def interpret_common_levels(text: str) -> Dict[str, Any]:
    """
    Extract shared institutional levels from any chart text block.
    """
    return {
        "VWAP": _find_all_numbers(_PATTERNS["VWAP"], text),
        "POC": _find_all_numbers(_PATTERNS["POC"], text),
        "LVNs": _find_all_numbers(_PATTERNS["LVN"], text),
        "HVNs": _find_all_numbers(_PATTERNS["HVN"], text),
        "VAH": (_find_all_numbers(_PATTERNS["VAH"], text) or []),
        "VAL": (_find_all_numbers(_PATTERNS["VAL"], text) or []),
        "upper_band": (_find_all_numbers(_PATTERNS["UPPER"], text) or [None])[-1],
        "lower_band": (_find_all_numbers(_PATTERNS["LOWER"], text) or [None])[-1],
    }


def _market_profile_bias_and_shifts(text: str) -> Dict[str, Any]:
    """
    Heuristics for Market Profile bias and value area shifts.
    Recognizes phrases commonly annotated on MP/TPO screenshots.
    """
    out: Dict[str, Any] = {"bias": None}
    t = text.lower()

    if re.search(r"\btrend day\b|single prints|elongated|no pullback", t):
        out["bias"] = "trend"
    elif re.search(r"\bbalance\b|bracketing|inside day|rotational", t):
        out["bias"] = "balance"
    elif re.search(r"double distribution|dday|split profile", t):
        out["bias"] = "double_distribution"

    if re.search(r"value\s*area\s*up|vah shift up|poc up|value higher", t):
        out["value_area_shift"] = "higher"
    elif re.search(r"value\s*area\s*down|val shift down|poc down|value lower", t):
        out["value_area_shift"] = "lower"

    # Poor high/low hints
    if re.search(r"poor high|weak high", t):
        out["poor_high"] = True
    if re.search(r"poor low|weak low", t):
        out["poor_low"] = True

    return out


def _extract_range_refs(text: str) -> Dict[str, Any]:
    """
    Get ONH/ONL, RTHH/RTHL, PDH/PDL, IBH/IBL from any text block.
    """
    return {
        "ON_High": (_find_all_numbers(_PATTERNS["ON_HIGH"], text) or [None])[-1],
        "ON_Low":  (_find_all_numbers(_PATTERNS["ON_LOW"],  text) or [None])[-1],
        "RTH_High": (_find_all_numbers(_PATTERNS["RTH_HIGH"], text) or [None])[-1],
        "RTH_Low":  (_find_all_numbers(_PATTERNS["RTH_LOW"],  text) or [None])[-1],
        "PDH": (_find_all_numbers(_PATTERNS["PDH"], text) or [None])[-1],
        "PDL": (_find_all_numbers(_PATTERNS["PDL"], text) or [None])[-1],
        "IBH": (_find_all_numbers(_PATTERNS["IBH"], text) or [None])[-1],
        "IBL": (_find_all_numbers(_PATTERNS["IBL"], text) or [None])[-1],
    }


def interpret_rth_price_check(text: str) -> Dict[str, Any]:
    """
    RTH/ON/PD range references + common levels.
    """
    d = _extract_range_refs(text)
    d.update(interpret_common_levels(text))
    # Prefer last value of level lists for single-valued fields
    if isinstance(d.get("VWAP"), list):
        vw = d.get("VWAP") or []
        d["VWAP"] = vw[-1] if vw else None
    if isinstance(d.get("POC"), list):
        pc = d.get("POC") or []
        d["POC"] = pc[-1] if pc else None
    # If bands exist, compute compression & skew metrics
    ub, lb, vw = d.get("upper_band"), d.get("lower_band"), d.get("VWAP")
    if ub is not None and lb is not None and vw is not None:
        width = abs(ub - lb)
        d["band_width"] = width
        pos = _pct_pos(vw, lb, ub)
        d["vwap_position_0_1"] = pos
        if width and abs(width) > 0:
            d["band_skew"] = "up" if pos is not None and pos >= 0.6 else ("down" if pos is not None and pos <= 0.4 else "neutral")
    return d


def interpret_market_profile(text: str) -> Dict[str, Any]:
    """
    Market Profile/TPO text, including bias/shift hints + common levels.
    """
    d = interpret_common_levels(text)
    d.update(_market_profile_bias_and_shifts(text))
    d.update(_extract_range_refs(text))
    # Normalize single-valued outputs for VWAP/POC
    if isinstance(d.get("VWAP"), list):
        vw = d.get("VWAP") or []
        d["VWAP"] = vw[-1] if vw else None
    if isinstance(d.get("POC"), list):
        pc = d.get("POC") or []
        d["POC"] = pc[-1] if pc else None
    return d


def interpret_vwap_block(text: str) -> Dict[str, Any]:
    """
    Day/Weekly/Monthly/Quarterly/Yearly VWAP block.
    Returns last VWAP value + compression and skew analytics if bands present.
    """
    d = interpret_common_levels(text)
    # Collapse lists for VWAP/POC to the last value
    vwap_list = d.get("VWAP", [])
    d["VWAP"] = vwap_list[-1] if vwap_list else None

    poc_list = d.get("POC", [])
    d["POC"] = poc_list[-1] if poc_list else None

    # Band compression/skew
    ub, lb, vw = d.get("upper_band"), d.get("lower_band"), d.get("VWAP")
    if ub is not None and lb is not None and vw is not None:
        width = abs(ub - lb)
        d["band_width"] = width
        pos = _pct_pos(vw, lb, ub)
        d["vwap_position_0_1"] = pos
        # Coarse compression hint (heuristic thresholds; adjust if needed)
        if width is not None:
            d["band_compression"] = "tight" if width <= 6 else ("medium" if width <= 12 else "wide")
        d["band_skew"] = "up" if pos is not None and pos >= 0.6 else ("down" if pos is not None and pos <= 0.4 else "neutral")

    return d


def interpret_footprint(text: str) -> Dict[str, Any]:
    """
    Footprint text: capture recent delta, imbalance mentions, cum delta extremes.
    """
    deltas = [int(x) for x in re.findall(_PATTERNS["DELTA"], text)]
    imbalances = [int(x) for x in re.findall(_PATTERNS["IMBAL"], text)]
    cum = [int(x) for x in re.findall(_PATTERNS["CUMDELTA"], text)]

    info = {
        "recent_delta": deltas[-1] if deltas else None,
        "imbalances": imbalances[-6:],  # keep last few mentions
        "imbalance_breadth": len(imbalances),
        "cum_delta_extremes": {"high": max(cum) if cum else None, "low": min(cum) if cum else None},
    }

    # Rough flip magnitude if multiple cum-deltas found
    if len(cum) >= 2:
        info["cum_delta_flip"] = cum[-1] - cum[0]

    return info


def interpret_cum_delta(text: str) -> Dict[str, Any]:
    """
    Dedicated cumulative delta panel (if present as its own chart).
    """
    cum = [int(x) for x in re.findall(_PATTERNS["CUMDELTA"], text)]
    out = {
        "cum_delta_extremes": {"high": max(cum) if cum else None, "low": min(cum) if cum else None},
        "cum_delta_last": cum[-1] if cum else None,
        "cum_delta_slope": (cum[-1] - cum[0]) if len(cum) >= 2 else None,
    }
    return out


def interpret_dom(text: str) -> Dict[str, Any]:
    """
    DOM: find largest stacked bid/offer levels and keep recent hits.
    """
    bid_hits: List[Tuple[float, float]] = []
    ask_hits: List[Tuple[float, float]] = []

    for m in _PATTERNS["BID_STACK"].finditer(text):
        size, price = _to_float(m.group(1)), _to_float(m.group(2))
        if size and price:
            bid_hits.append((size, price))

    for m in _PATTERNS["ASK_STACK"].finditer(text):
        size, price = _to_float(m.group(1)), _to_float(m.group(2))
        if size and price:
            ask_hits.append((size, price))

    bid_level = max(bid_hits, key=lambda x: x[0])[1] if bid_hits else None
    ask_level = max(ask_hits, key=lambda x: x[0])[1] if ask_hits else None

    return {
        "stacked_bid": bid_level,
        "stacked_offer": ask_level,
        "bid_stacks": bid_hits[-12:],   # keep a few
        "ask_stacks": ask_hits[-12:],
    }

# ------------------------------------------------------------
# Public chart interpreter router
# ------------------------------------------------------------

def interpret_chart_text(chart_type: str, text: str) -> Dict[str, Any]:
    """
    Routes OCR text through the appropriate interpreter. Adds a set of
    universal reference fields (ONH/ONL, PDH/PDL, RTHH/RTHL, IBH/IBL)
    for convenience, even if the specific interpreter doesn't populate them.
    """
    chart_type = chart_type or "unknown"

    if chart_type == "rth_price_check":
        d = interpret_rth_price_check(text)
    elif chart_type == "market_profile":
        d = interpret_market_profile(text)
    elif chart_type in {"day_vwap", "weekly_absorption", "monthly_vwap", "quarterly_vwap", "yearly_vwap"}:
        d = interpret_vwap_block(text)
    elif chart_type == "footprint":
        d = interpret_footprint(text)
    elif chart_type == "cum_delta":
        d = interpret_cum_delta(text)
    elif chart_type == "dom":
        d = interpret_dom(text)
    else:
        # Unknown → at least give common levels + ONH/ONL/PD/RTH/IB references if they exist
        d = interpret_common_levels(text)
        d.update(_extract_range_refs(text))
        # collapse VWAP/POC lists if needed
        if isinstance(d.get("VWAP"), list):
            vw = d.get("VWAP") or []
            d["VWAP"] = vw[-1] if vw else None
        if isinstance(d.get("POC"), list):
            pc = d.get("POC") or []
            d["POC"] = pc[-1] if pc else None

    # Universal refs (merge if not present)
    refs = _extract_range_refs(text)
    for k, v in refs.items():
        d.setdefault(k, v)

    # Current price (if printed on the image)
    price_vals = _find_all_numbers(_PATTERNS["PRICE"], text)
    d.setdefault("last_price", (price_vals or [None])[-1])

    return d

# ------------------------------------------------------------
# Main folder processor
# ------------------------------------------------------------

def process_chart_folder(folder: str, return_text: bool = False) -> Dict[str, Any]:
    """
    Walk a folder of screenshots, OCR each, infer chart types, and return a
    structured context dict compatible with parser_utils output.

    Args:
        folder: directory with chart images (png/jpg/jpeg/webp/bmp)
        return_text: if True, include raw OCR text and pass stats under _debug

    Returns:
        {
          rth_price_check: {...}, market_profile: {...}, day_vwap: {...},
          weekly_absorption: {...}, monthly_vwap: {...},
          quarterly_vwap: {...}, yearly_vwap: {...},
          footprint: {...}, cum_delta: {...}, dom: {...},
          daily: {...}, weekly: {...}, monthly: {...}, quarterly: {...}, yearly: {...},
          _debug: { <chart_key>: {file, text, stats, match_counts, confidence}, ... }
        }
    """
    if not os.path.isdir(folder):
        logging.error(f"Chart folder not found: {folder}")
        return {}

    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    out: Dict[str, Any] = {}
    debug: Dict[str, Any] = {}

    for fname in sorted(os.listdir(folder)):
        path = os.path.join(folder, fname)
        if not os.path.isfile(path) or os.path.splitext(fname)[1].lower() not in exts:
            continue

        # OCR the image with meta
        text, meta = _ocr_image_with_meta(path)

        # Classify chart type using filename + OCR text fallback
        chart_type = classify_chart_type(fname, ocr_text=text)

        # Interpret
        result = interpret_chart_text(chart_type, text)

        # Normalize lists to last value where appropriate (defensive)
        if isinstance(result.get("VWAP"), list):
            vw = result.get("VWAP")
            result["VWAP"] = vw[-1] if vw else None
        if isinstance(result.get("POC"), list):
            pc = result.get("POC")
            result["POC"] = pc[-1] if pc else None

        # Merge: prefer explicit chart type key; if unknown, collect under 'unknown_*'
        key = chart_type if chart_type != "unknown" else f"unknown_{os.path.splitext(fname)[0]}"
        out[key] = result

        if return_text:
            # Quick match counts / confidence proxy (non-authoritative)
            match_counts = {
                "VWAP": len(re.findall(_PATTERNS["VWAP"], text)),
                "POC": len(re.findall(_PATTERNS["POC"], text)),
                "LVN": len(re.findall(_PATTERNS["LVN"], text)),
                "HVN": len(re.findall(_PATTERNS["HVN"], text)),
                "VAH": len(re.findall(_PATTERNS["VAH"], text)),
                "VAL": len(re.findall(_PATTERNS["VAL"], text)),
                "ON": len(re.findall(_PATTERNS["ON_HIGH"], text)) + len(re.findall(_PATTERNS["ON_LOW"], text)),
                "RTH": len(re.findall(_PATTERNS["RTH_HIGH"], text)) + len(re.findall(_PATTERNS["RTH_LOW"], text)),
                "PD": len(re.findall(_PATTERNS["PDH"], text)) + len(re.findall(_PATTERNS["PDL"], text)),
                "IB": len(re.findall(_PATTERNS["IBH"], text)) + len(re.findall(_PATTERNS["IBL"], text)),
                "DELTA": len(re.findall(_PATTERNS["DELTA"], text)),
                "IMBAL": len(re.findall(_PATTERNS["IMBAL"], text)),
                "CUMDELTA": len(re.findall(_PATTERNS["CUMDELTA"], text)),
                "DOM": len(re.findall(_PATTERNS["BID_STACK"], text)) + len(re.findall(_PATTERNS["ASK_STACK"], text)),
            }
            # Heuristic confidence: sum(match_counts)*log(1+unique_chars)
            unique_chars = len(set(text))
            confidence = sum(match_counts.values()) * (1.0 + (unique_chars / 1000.0))
            debug[key] = {
                "file": fname,
                "chart_type": chart_type,
                "text": text[:10000],   # cap for safety
                "stats": meta,
                "match_counts": match_counts,
                "confidence": round(confidence, 3),
            }

    # ---- Promote recognized blocks into multi-timeframe structure ----
    # Day VWAP block → intraday daily levels/bands
    if "day_vwap" in out:
        dv = out["day_vwap"]
        out.setdefault("daily", {})
        out["daily"].update({
            "VWAP": dv.get("VWAP"),
            "POC": dv.get("POC"),
            "LVNs": dv.get("LVNs", []),
            "HVNs": dv.get("HVNs", []),
            "VAH": (dv.get("VAH") or [None])[-1] if isinstance(dv.get("VAH"), list) else dv.get("VAH"),
            "VAL": (dv.get("VAL") or [None])[-1] if isinstance(dv.get("VAL"), list) else dv.get("VAL"),
            "upper_band": dv.get("upper_band"),
            "lower_band": dv.get("lower_band"),
            "band_width": dv.get("band_width"),
            "vwap_position_0_1": dv.get("vwap_position_0_1"),
            "band_compression": dv.get("band_compression"),
            "band_skew": dv.get("band_skew"),
        })

    # RTH Price Check → ON / RTH / PD refs to daily
    if "rth_price_check" in out:
        rth = out["rth_price_check"]
        out.setdefault("daily", {})
        for k in ("ON_High", "ON_Low", "RTH_High", "RTH_Low", "PDH", "PDL", "IBH", "IBL"):
            if rth.get(k) is not None:
                out["daily"][k] = rth[k]
        # also opportunistically bring VAH/VAL if present on that chart
        for k in ("VAH", "VAL"):
            if rth.get(k) is not None:
                out["daily"][k] = rth[k]
        # VWAP bands if present
        for k in ("VWAP", "upper_band", "lower_band", "band_width", "vwap_position_0_1", "band_skew"):
            if rth.get(k) is not None:
                out["daily"][k] = rth[k]

    # Promote higher TF VWAP blocks
    for tf_key, ctx_key in (
        ("weekly_absorption", "weekly"),
        ("monthly_vwap", "monthly"),
        ("quarterly_vwap", "quarterly"),
        ("yearly_vwap", "yearly"),
    ):
        if tf_key in out:
            block = out[tf_key]
            out.setdefault(ctx_key, {})
            out[ctx_key].update({
                "VWAP": block.get("VWAP"),
                "POC": block.get("POC"),
                "LVNs": block.get("LVNs", []),
                "HVNs": block.get("HVNs", []),
                "VAH": (block.get("VAH") or [None])[-1] if isinstance(block.get("VAH"), list) else block.get("VAH"),
                "VAL": (block.get("VAL") or [None])[-1] if isinstance(block.get("VAL"), list) else block.get("VAL"),
                "upper_band": block.get("upper_band"),
                "lower_band": block.get("lower_band"),
                "band_width": block.get("band_width"),
                "vwap_position_0_1": block.get("vwap_position_0_1"),
                "band_compression": block.get("band_compression"),
                "band_skew": block.get("band_skew"),
            })

    # Attach footprint/DOM blocks as-is (they already map cleanly)
    # Return debug payload if requested
    if return_text and debug:
        out["_debug"] = debug

    return out

# ------------------------------------------------------------
# Backward-compatible single-image levels extractor
# ------------------------------------------------------------

def extract_levels_from_image(image_path: str):
    """
    Backward-compatible helper that returns lists of floats for VWAP/POC/LVN.
    This is kept only to avoid breaking any legacy imports/usages.
    """
    text = _ocr_image(image_path)
    vwap = re.findall(rf"VWAP\s*[:=]?\s*({_NUMBER})", text, flags=re.I)
    poc = re.findall(rf"POC\s*[:=]?\s*({_NUMBER})", text, flags=re.I)
    lvn = re.findall(rf"LVN\s*[:=]?\s*({_NUMBER})", text, flags=re.I)
    try:
        return [float(x.replace(',', '')) for x in vwap], \
               [float(x.replace(',', '')) for x in poc], \
               [float(x.replace(',', '')) for x in lvn]
    except Exception:
        return [], [], []


# ------------------------------------------------------------
# Optional standalone test
# ------------------------------------------------------------

if __name__ == "__main__":
    # Smoke test (requires a ./data/charts folder with some screenshots)
    test_dir = os.path.join(os.path.dirname(__file__), "..", "data", "charts")
    if os.path.isdir(test_dir):
        ctx = process_chart_folder(test_dir, return_text=True)
        print("Parsed context from charts:\n", ctx.keys())
        if "_debug" in ctx:
            print("Example debug entries:", list(ctx["_debug"].keys())[:3])
    else:
        print("No ./data/charts folder found for demo run.")
