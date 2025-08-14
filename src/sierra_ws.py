# src/sierra_ws.py
import websocket
import json
import threading
import logging
import time
from datetime import datetime, timedelta
from typing import Dict, Any, List, Tuple, Optional

from gpt_utils import generate_tactical_alert
from pdf_utils import append_to_pdf
from sheet_utils import append_to_sheet, init_sheet
from event_engine import detect_events, calculate_atr
from step5_context import step_5_extract_context


def start_websocket(config: Dict[str, Any]):
    """
    Start WebSocket connection to Sierra Chart DTC protocol server.

    Expects (optional) Step 5-related config keys:
      - data_dir_live: path to the latest copied TSV/SCSS folder (optional)
      - charts_dir: path to screenshots for OCR (optional)
      - step5_prefer: 'tsv' (default) or 'ocr'
      - ohlc_file: TSV file for ATR calculation
      - output_dir: where PDFs are written
      - ocr_image: optional chart image to embed in PDF
      - service_account_file, google_sheet_url: for Google Sheets
      - liquidity_threshold, delta_flip_threshold, vwap_delta_confirmation: thresholds for event_engine
      - context_refresh_seconds: refresh Step 5 context every N seconds (default: 300)
    """

    # ----------------------------
    # Live state
    # ----------------------------
    dom_snapshot: Dict[float, float] = {}
    vwap_value: Optional[float] = None
    last_price: Optional[float] = None

    # Step 5 context cache
    cached_context: Dict[str, Any] = {}
    cached_tags: Dict[str, str] = {}
    last_ctx_refresh = datetime.min
    refresh_interval = int(config.get("context_refresh_seconds", 300))

    # Sheets (lazy init; keep a single handle)
    sheet = None
    try:
        sheet = init_sheet(config["service_account_file"], config["google_sheet_url"])
        logging.info("Google Sheet handle initialized for Live Alerts.")
    except Exception as e:
        logging.error(f"Live mode: unable to init Google Sheet: {e}")

    # ----------------------------
    # Helpers
    # ----------------------------
    def refresh_context(force: bool = False):
        nonlocal cached_context, cached_tags, last_ctx_refresh
        if not force and (datetime.now() - last_ctx_refresh).total_seconds() < refresh_interval:
            return
        try:
            data_dir = config.get("data_dir_live") or config.get("data_dir")  # allow either key
            charts_dir = config.get("charts_dir")
            prefer = config.get("step5_prefer", "tsv")
            ohlc_file = config.get("ohlc_file")

            if data_dir:
                cached_context = step_5_extract_context(
                    data_dir=data_dir,
                    charts_dir=charts_dir,
                    prefer=prefer,
                    ohlc_file=ohlc_file
                ) or {}
                cached_tags = cached_context.get("_tags", {}) or {}
                last_ctx_refresh = datetime.now()
                logging.info(f"Step 5 context refreshed. Tags: {cached_tags} Sources: {cached_context.get('_sources')}")
            else:
                logging.warning("Step 5: data_dir_live/data_dir not set in config; context not refreshed.")
        except Exception as ex:
            logging.error(f"Step 5 context refresh failed: {ex}")

    def build_key_levels_string(curr_vwap: Optional[float]) -> str:
        """Compose a compact key-levels string from Step 5 context + live VWAP."""
        d = (cached_context.get("daily") or {})
        dom_levels = (cached_context.get("dom") or {})
        parts = []
        # Prefer live VWAP if present; otherwise Step 5 daily VWAP
        vwap_str = None
        if curr_vwap is not None:
            vwap_str = f"VWAP {curr_vwap}"
        elif d.get("VWAP") is not None:
            vwap_str = f"VWAP {d.get('VWAP')}"
        if vwap_str:
            parts.append(vwap_str)

        for k in ("POC", "VAH", "VAL"):
            v = d.get(k)
            if v is not None:
                parts.append(f"{k} {v}")

        # Include DOM summary if we have it
        for k in ("POC", "VAH", "VAL", "VWAP"):
            v = dom_levels.get(k)
            if v is not None:
                parts.append(f"DOM_{k} {v}")

        return " | ".join(parts) if parts else "No key levels"

    def to_row(timestamp: datetime, event_name: str, price: Optional[float], vwap: Optional[float],
               atr_val: Optional[float], delta_val: Optional[int], tags: Dict[str, str], key_levels: str) -> List[str]:
        tag_str = ", ".join(f"{k}:{v}" for k, v in tags.items()) if tags else ""
        return [
            timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            event_name,
            f"Price {price}" if price is not None else "Price N/A",
            f"VWAP {vwap}" if vwap is not None else "VWAP N/A",
            f"ATR {atr_val}" if atr_val is not None else "ATR N/A",
            f"Delta {delta_val}" if delta_val is not None else "Delta N/A",
            key_levels,
            tag_str
        ]

    def handle_event(events, liquidity_changes, price, vwap, delta):
        """
        Single authoritative handler (fixes prior duplicate definition).
        Enrich with Step 5 tags & levels. Logs to PDF and Google Sheet.
        """
        # Refresh context periodically
        refresh_context()

        # Compute ATR (prefer Step 5 precomputed; fallback to file)
        atr_val = cached_context.get("atr")
        if atr_val is None and config.get("ohlc_file"):
            atr_val = calculate_atr(config["ohlc_file"])

        key_levels = build_key_levels_string(vwap)
        tags_for_log = cached_tags

        for event in events:
            event_name = event[0]
            # Build tactical alert (LLM)
            liquidity_summary = "\n".join([f"{lvl} {'+' if diff>0 else ''}{diff}" for lvl, diff in liquidity_changes]) if liquidity_changes else ""
            footprint_info = f"Delta: {delta}"
            key_levels_compact = key_levels

            alert_text = generate_tactical_alert(
                event_name, price, vwap, atr_val, liquidity_summary, footprint_info, key_levels_compact
            )

            # Include tags at the tail of the alert (so PDF captures them)
            if tags_for_log:
                alert_text = f"{alert_text}\n\nStep 5 Tags: {', '.join(f'{k}:{v}' for k, v in tags_for_log.items())}"

            # PDF log
            try:
                pdf_path = f"{config['output_dir']}/Rolling_Report_{datetime.now().strftime('%Y%m%d')}.pdf"
                append_to_pdf(alert_text, config.get("ocr_image"), pdf_path)
            except Exception as e:
                logging.error(f"PDF append failed: {e}")

            # Sheet log
            try:
                if sheet:
                    row = to_row(datetime.now(), event_name, price, vwap, atr_val, delta, tags_for_log, key_levels)
                    append_to_sheet(sheet, row, sheet_name="Live Alerts")
                else:
                    logging.warning("Google Sheet handle not available; skipping sheet append.")
            except Exception as e:
                logging.error(f"Google Sheet append failed: {e}")

            print(f"✅ Event Alert Logged: {event_name}")
            logging.info(f"Event Alert Logged: {event_name}")

    # ----------------------------
    # WebSocket callbacks
    # ----------------------------
    def on_message(ws, message: str):
        nonlocal last_price, vwap_value
        try:
            data = json.loads(message)

            msg_type = data.get("Type")
            if msg_type == "MarketDataFeed":
                last_price = data.get("Price")
            elif msg_type == "VWAPUpdate":
                vwap_value = data.get("VWAP")
            elif msg_type == "MarketDepthUpdateLevel":
                price_level = data.get("Price")
                size = data.get("Size")
                if price_level is not None and size is not None:
                    dom_snapshot[price_level] = size
            elif msg_type == "FootprintDelta":
                delta = data.get("Delta")
                thresholds = {
                    "liquidity_threshold": config.get("liquidity_threshold", 400),
                    "delta_flip_threshold": config.get("delta_flip_threshold", 1500),
                    "vwap_delta_confirmation": config.get("vwap_delta_confirmation", 500),
                }
                # Detect events
                events, liquidity_changes = detect_events(dom_snapshot, delta, last_price, vwap_value, thresholds)
                if events:
                    handle_event(events, liquidity_changes, last_price, vwap_value, delta)

        except Exception as e:
            logging.error(f"WebSocket Message Error: {e}")

    def on_close(ws, close_status_code, close_msg):
        logging.warning("WebSocket closed. Attempting reconnect in 5s...")
        # Simple backoff reconnect
        def _reconnect():
            try:
                start_websocket(config)
            except Exception as e:
                logging.error(f"Reconnect failed: {e}")
        threading.Timer(5, _reconnect).start()

    # ----------------------------
    # Start
    # ----------------------------
    # Prime Step 5 context before starting
    refresh_context(force=True)

    ws = websocket.WebSocketApp(
        config["sierra_ws_url"],
        on_message=on_message,
        on_close=on_close
    )

    logging.info("Starting WebSocket connection...")
    threading.Thread(target=ws.run_forever, daemon=True).start()
