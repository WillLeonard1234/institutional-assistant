# src/news_utils.py
"""
news_utils.py — Scheduled Events (ECON/FED/EARNINGS) with tight relevance + optional headlines

What’s new vs. prior versions
-----------------------------
• ECON (ForexFactory or Finnhub) and FED speakers come first.
• Earnings are STRICT-filtered to a compact, high-impact set:
  - "strict": S&P mega/large-cap shortlist + any `watch_tickers`
  - "watchlist_only": only `watch_tickers`
  - "all": show everything (not recommended)
• Earnings times normalized: exact HH:MM if provided; otherwise:
  - BMO → 08:00 ET, AMC → 16:05 ET, TBA → "--:--" (sorted to the end)
• De-duplication, sorting by time, and capping (max_earnings) to avoid floods.
• Headlines added ONLY if scheduled list is sparse.
• Backward-compatible: get_event_timeline(...) still returns a text block by default.
• Optional structured output for Step 5 proximity logic.

Environment/Config keys (optional)
----------------------------------
- finnhub_api_key: str
- news_source: "finnhub" | "forexfactory" | "auto" (default "finnhub")
- event_countries: ["USD","EUR",...]
- event_impacts: ["High","Medium","Low"]
- watch_tickers: ["AAPL","MSFT",...]
- earnings_mode: "strict" | "watchlist_only" | "all" (default "strict")
- max_earnings: int (default 12)
- timezone: "America/New_York" (default)
- max_headlines: int (default 5)
"""

from __future__ import annotations

import logging
import requests
import xml.etree.ElementTree as ET
import re
from typing import List, Dict, Optional, Tuple, Any
from datetime import datetime, date, timedelta

# ----------------------------
# Optional timezone support
# ----------------------------
try:
    from zoneinfo import ZoneInfo  # Python 3.9+
except Exception:
    ZoneInfo = None


# =============================================================================
#                         Helpers: time & formatting
# =============================================================================

def _get_tz(tz_name: str) -> Optional[Any]:
    if ZoneInfo is None:
        return None
    try:
        return ZoneInfo(tz_name)
    except Exception:
        return None

def _today_local_date(tz_name: str) -> date:
    tz = _get_tz(tz_name)
    now = datetime.now(tz) if tz else datetime.now()
    return now.date()

def _parse_hhmm_local_datetime(hhmm: str, tz_name: str) -> Optional[datetime]:
    if not hhmm or hhmm.strip().upper() in {"--:--", "TBA"}:
        return None
    try:
        hh, mm = [int(x) for x in hhmm.strip().split(":")]
        d = _today_local_date(tz_name)
        tz = _get_tz(tz_name)
        dt = datetime(d.year, d.month, d.day, hh, mm)
        return dt.replace(tzinfo=tz) if tz else dt
    except Exception:
        return None

def _fmt_line(hhmm: str, title: str, impact: str,
              forecast: str = "N/A", previous: str = "N/A", cue: str = "Wait for confirmation") -> str:
    return f"{hhmm} | {title} | {impact.upper()} | Forecast: {forecast} | Previous: {previous} | Cue: {cue}"

def _dedupe_preserve_order(lines: List[str]) -> List[str]:
    seen = set()
    out = []
    for l in lines:
        if l not in seen:
            seen.add(l)
            out.append(l)
    return out

def _sort_lines_by_time(lines: List[str], tz_name: str) -> List[str]:
    def key(line: str):
        hhmm = (line.split("|", 1)[0] or "").strip()
        dt = _parse_hhmm_local_datetime(hhmm, tz_name)
        # Put undated items (TBA/--:--) after timed ones
        return (1, None) if dt is None else (0, dt)
    return sorted(lines, key=key)


# =============================================================================
#                              ECON: Finnhub or FF RSS
# =============================================================================

def fetch_from_finnhub_econ(api_key: Optional[str],
                            countries: List[str]) -> List[str]:
    """Today’s economic calendar via Finnhub, filtered by currencies & impact."""
    out: List[str] = []
    if not api_key:
        return out
    try:
        url = f"https://finnhub.io/api/v1/calendar/economic?token={api_key}"
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        data = r.json()
        today = datetime.utcnow().strftime("%Y-%m-%d")
        for item in data.get("economicCalendar", []):
            if item.get("date") != today:
                continue
            ccy = (item.get("currency") or "").upper()
            impact = (item.get("impact") or "").capitalize()
            if ccy in countries and impact in {"High", "Medium", "Low"}:
                time_str = item.get("time") or "--:--"
                title = item.get("event") or "Economic Event"
                forecast = item.get("estimate", "N/A")
                previous = item.get("previous", "N/A")
                out.append(_fmt_line(time_str, title, impact, forecast, previous, "Wait for confirmation"))
    except Exception as ex:
        logging.error(f"Finnhub econ fetch failed: {ex}")
    return out

def fetch_from_forexfactory_econ(countries: List[str],
                                 impact_levels: List[str]) -> List[str]:
    """
    ForexFactory RSS (this week). We parse Country/Impact from description and
    prefer the event's annotated 'Time' when present; otherwise use pubDate time.
    """
    url = "https://nfs.faireconomy.media/ff_calendar_thisweek.xml"
    out: List[str] = []
    try:
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        root = ET.fromstring(r.content)

        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            desc = (item.findtext("description") or "")
            country_code, impact = "", ""
            event_time = None

            # Description lines look like "Country: USD<br />Impact: High<br />Time: 10:00"
            parts = [p.strip() for p in desc.split("<br />") if p.strip()]
            for p in parts:
                if p.lower().startswith("country"):
                    country_code = p.split(":", 1)[1].strip().upper()
                elif p.lower().startswith("impact"):
                    impact = p.split(":", 1)[1].strip().capitalize()
                elif p.lower().startswith("time"):
                    t = p.split(":", 1)[1].strip()
                    # keep as HH:MM or '--:--'
                    if re.match(r"^\d{1,2}:\d{2}$", t):
                        event_time = t

            if event_time is None:
                # Fallback: pubDate time (RSS publication)
                pub = item.findtext("pubDate") or ""
                try:
                    event_time = datetime.strptime(pub, "%a, %d %b %Y %H:%M:%S %z").strftime("%H:%M")
                except Exception:
                    event_time = "--:--"

            if country_code in countries and impact in impact_levels:
                out.append(_fmt_line(event_time, title, impact, "N/A", "N/A", "Wait for confirmation"))
    except Exception as ex:
        logging.error(f"ForexFactory econ fetch failed: {ex}")
    return out

def fetch_fed_speakers_from_ff() -> List[str]:
    """Fed/FOMC speakers via FF RSS (simple keyword pass)."""
    url = "https://nfs.faireconomy.media/ff_calendar_thisweek.xml"
    out: List[str] = []
    try:
        root = ET.fromstring(requests.get(url, timeout=15).content)
        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            if any(k in title.lower() for k in ("fomc", "fed", "powell")):
                pub = item.findtext("pubDate") or ""
                try:
                    hhmm = datetime.strptime(pub, "%a, %d %b %Y %H:%M:%S %z").strftime("%H:%M")
                except Exception:
                    hhmm = "--:--"
                out.append(_fmt_line(hhmm, title, "Medium", "N/A", "N/A", "Liquidity distortions near remarks"))
    except Exception as ex:
        logging.error(f"Fed speaker fetch failed: {ex}")
    return out


# =============================================================================
#                              EARNINGS (strict)
# =============================================================================

# A sane default "strict" universe (feel free to extend)
_STRICT_EARNINGS_SET = {
    "AAPL","MSFT","AMZN","NVDA","GOOGL","GOOG","META","TSLA",
    "AVGO","BRK.B","XOM","UNH","JNJ","JPM","WMT","V","PG","MA","HD",
    "BAC","PFE","KO","PEP","NKE","MRK","CSCO","ABBV","CVX","ADBE","CRM",
    "INTC","ORCL","T","QCOM","COST","AMAT","TXN","AMD","NFLX","PYPL",
    "LIN","ACN","PM","MCD","HON","DIS","IBM","AMT","CAT","NOW","SPGI",
    "ELV","LOW","GE","UPS","BKNG","BLK","SBUX","GS","LMT"
}

def _map_earnings_time(hour_field: Optional[str]) -> Tuple[str, str]:
    """
    Map Finnhub 'hour' field to ET HH:MM and a note (BMO/AMC/TBA).
    Returns (time_str, note)
    """
    if not hour_field:
        return "--:--", "TBA"
    h = str(hour_field).strip().lower()
    if h in {"bmo", "before market open"}:
        return "08:00", "BMO"
    if h in {"amc", "after market close"}:
        return "16:05", "AMC"
    # Try HH:MM (Finnhub sometimes returns "06:00" etc. in UTC; we keep as is)
    if re.match(r"^\d{1,2}:\d{2}$", h):
        # keep string; caller may treat as local display if already ET
        return h, "Exact"
    return "--:--", "TBA"

def fetch_earnings_from_finnhub(api_key: Optional[str],
                                mode: str,
                                watch_tickers: Optional[List[str]],
                                max_earnings: int) -> List[str]:
    """
    Strict, deduped, capped earnings list for *today*.
    mode: "strict" | "watchlist_only" | "all"
    """
    if not api_key:
        return []
    today = datetime.utcnow().strftime("%Y-%m-%d")
    out: List[str] = []
    try:
        url = f"https://finnhub.io/api/v1/calendar/earnings?from={today}&to={today}&token={api_key}"
        r = requests.get(url, timeout=15)
        if r.status_code != 200:
            return out
        rows = r.json().get("earningsCalendar", []) or []

        wl = set([t.upper() for t in (watch_tickers or []) if t])
        strict = set(_STRICT_EARNINGS_SET) | wl

        def include(sym: str) -> bool:
            s = (sym or "").upper()
            if mode == "watchlist_only":
                return s in wl
            if mode == "all":
                return True
            # strict
            return s in strict

        # Build entries, then dedupe and cap
        seen_syms = set()
        for e in rows:
            sym = (e.get("symbol") or "").upper()
            if not sym or not include(sym):
                continue
            if sym in seen_syms:
                continue
            seen_syms.add(sym)

            hour = e.get("hour")  # BMO/AMC/HH:MM/TBA
            time_str, _note = _map_earnings_time(hour)
            est_eps = e.get("epsEstimate", "N/A")
            prev_eps = e.get("epsActual", "N/A")
            impact = "HIGH" if sym in {"AAPL","MSFT","AMZN","NVDA","GOOGL","GOOG","META","TSLA","AVGO"} else "MEDIUM"

            out.append(_fmt_line(time_str, f"{sym} Earnings", impact, f"EPS {est_eps}", f"EPS {prev_eps}",
                                 "Correlation risk for ES"))

        # Sort by time and cap
        out = _sort_lines_by_time(out, "America/New_York")
        if max_earnings > 0 and len(out) > max_earnings:
            out = out[:max_earnings]
        return out
    except Exception as ex:
        logging.error(f"Earnings fetch failed: {ex}")
        return []


# =============================================================================
#                              Headlines (optional)
# =============================================================================

def fetch_top_es_news(api_key: Optional[str], max_headlines: int = 5) -> List[str]:
    """Market-moving headlines (Finnhub 'general') filtered for ES relevance."""
    if not api_key:
        return []
    try:
        url = f"https://finnhub.io/api/v1/news?category=general&token={api_key}"
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        data = r.json()
        lines: List[str] = []
        for item in data:
            ts = datetime.utcfromtimestamp(item["datetime"]).strftime("%H:%M")
            headline = item.get("headline") or ""
            if any(term in headline.lower() for term in [
                "federal reserve","inflation","cpi","ppi","jobs","payrolls","nfp","treasury","bond","yield",
                "rate","fomc","recession","growth","gdp","unemployment","ism","pmi","china","geopolitics",
                "oil","middle east","ukraine","shutdown","tariff","powell"
            ]):
                lines.append(_fmt_line(ts, headline, "NEWS", "N/A", "N/A", "Monitor sentiment impact"))
            if len(lines) >= max_headlines:
                break
        return lines
    except Exception as ex:
        logging.error(f"Top ES news fetch failed: {ex}")
        return []


# =============================================================================
#                       Structured parsing (for Step 5)
# =============================================================================

_PIPE_LINE_REGEX = re.compile(
    r"^\s*(?P<hhmm>[^|]+)\|\s*(?P<title>[^|]+)\|\s*(?P<impact>[^|]+)\|"
    r"\s*Forecast:\s*(?P<forecast>[^|]+)\|\s*Previous:\s*(?P<previous>[^|]+)\|\s*Cue:\s*(?P<cue>.+)\s*$"
)

def _classify_category(impact: str, title: str) -> str:
    imp = (impact or "").strip().upper()
    tit = (title or "").lower()
    if imp == "NEWS":
        return "NEWS"
    if "earnings" in tit:
        return "EARNINGS"
    if any(k in tit for k in ("fomc","fed","powell")):
        return "FED"
    return "ECON"

def _parse_line(line: str, tz_name: str) -> Optional[Dict[str, Any]]:
    m = _PIPE_LINE_REGEX.match(line)
    if not m:
        return None
    hhmm = (m.group("hhmm") or "").strip()
    title = (m.group("title") or "").strip()
    impact = (m.group("impact") or "").strip()
    forecast = (m.group("forecast") or "").strip()
    previous = (m.group("previous") or "").strip()
    cue = (m.group("cue") or "").strip()
    dt_loc = _parse_hhmm_local_datetime(hhmm, tz_name)
    return {
        "time_str": hhmm,
        "dt_local": dt_loc,
        "title": title,
        "impact": impact.upper(),
        "forecast": forecast,
        "previous": previous,
        "cue": cue,
        "category": _classify_category(impact, title),
        "source": "MIXED"
    }

def parse_timeline_lines_to_events(lines: List[str], tz_name: str = "America/New_York") -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for line in lines:
        try:
            ev = _parse_line(line, tz_name)
            if ev:
                out.append(ev)
        except Exception:
            continue
    return out


# =============================================================================
#                   Public API: get_event_timeline(...)
# =============================================================================

def get_event_timeline(
    config: Optional[Dict[str, Any]] = None,
    countries: Optional[List[str]] = None,
    impact_levels: Optional[List[str]] = None,
    return_structured: bool = False,
    tz_override: Optional[str] = None
) -> Any:
    """
    Merge ECON, FED, EARNINGS (strict), and optional NEWS into a single, ordered list.

    Returns:
      - str (default): pipe-delimited lines
      - dict (when return_structured=True): {"text": str, "events": [dict, ...]}
    """
    cfg = config or {}
    tz_name = tz_override or cfg.get("timezone") or "America/New_York"
    finnhub_key = cfg.get("finnhub_api_key")
    news_source = (cfg.get("news_source") or "finnhub").lower()
    countries = countries or cfg.get("event_countries") or ["USD","EUR","GBP","JPY","CNY","CAD"]
    impact_levels = impact_levels or cfg.get("event_impacts") or ["High","Medium","Low"]
    watch_tickers = cfg.get("watch_tickers") or []
    earnings_mode = (cfg.get("earnings_mode") or "strict").lower()
    max_earnings = int(cfg.get("max_earnings", 12))
    max_headlines = int(cfg.get("max_headlines", 5))

    lines: List[str] = []

    # 1) ECON
    econ_lines: List[str] = []
    if news_source in {"finnhub","auto"}:
        econ_lines = fetch_from_finnhub_econ(finnhub_key, countries)
    if not econ_lines:
        econ_lines = fetch_from_forexfactory_econ(countries, impact_levels)
    lines.extend(econ_lines)

    # 2) FED
    lines.extend(fetch_fed_speakers_from_ff())

    # 3) EARNINGS (strict / watchlist_only / all)
    earnings_lines = fetch_earnings_from_finnhub(finnhub_key, earnings_mode, watch_tickers, max_earnings)
    lines.extend(earnings_lines)

    # 4) If sparse, add a few ES-relevant headlines
    # (Do NOT add headlines if we already have a decent set of scheduled items)
    scheduled_count = len([l for l in lines if "| NEWS |" not in l])
    if finnhub_key and scheduled_count < 3:
        lines.extend(fetch_top_es_news(finnhub_key, max_headlines=max_headlines))

    # Clean up, sort, cap earnings already done; now dedupe & sort final
    lines = [l for l in lines if l and "No major events" not in l]
    lines = _dedupe_preserve_order(lines)
    lines = _sort_lines_by_time(lines, tz_name)

    text = "\n".join(lines) if lines else "No major events or headlines found today."

    if not return_structured:
        return text

    events = parse_timeline_lines_to_events(lines, tz_name)
    return {"text": text, "events": events}
