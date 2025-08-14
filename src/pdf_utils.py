# src/pdf_utils.py

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image as RLImage,
    Table,
    TableStyle,
    PageBreak,
)
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from datetime import datetime
import logging
import os
import json

# -------------------------------------------------------------------
# Styles
# -------------------------------------------------------------------
styles = getSampleStyleSheet()
styles.add(
    ParagraphStyle(
        name="SectionHeader",
        fontSize=14,
        leading=16,
        spaceAfter=10,
        spaceBefore=12,
        textColor=colors.HexColor("#2A2A2A"),
        bold=True,
    )
)
styles.add(ParagraphStyle(name="NormalText", fontSize=10, leading=12))
styles.add(ParagraphStyle(name="SmallMono", fontSize=8, leading=10, fontName="Courier"))

# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------
def _ensure_parent_dir(path: str):
    try:
        parent = os.path.dirname(path)
        if parent and not os.path.isdir(parent):
            os.makedirs(parent, exist_ok=True)
    except Exception as e:
        logging.error(f"Failed to ensure directory for {path}: {e}")

def _now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M")

def _ledger_path(pdf_path: str) -> str:
    return f"{pdf_path}.log.jsonl"

def _guess_entry_type(text: str) -> str:
    """
    Heuristic:
    - If it contains your morning section headers, treat as 'morning'.
    - If it looks like an evening JSON dump (keys like market_recap), treat as 'evening'.
    - Otherwise treat as a real-time 'alert'.
    """
    t = (text or "").lower()
    if "morning lessons" in t or "overnight & htf context" in t or "plan & scenarios" in t:
        return "morning"
    if "market_recap" in t or "what_went_well" in t or "lessons_learned" in t:
        return "evening"
    return "alert"

def _append_ledger(pdf_path: str, text: str, entry_type: str):
    lp = _ledger_path(pdf_path)
    rec = {"ts": _now_str(), "type": entry_type, "text": text}
    try:
        with open(lp, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception as e:
        logging.error(f"Failed to append ledger {lp}: {e}")

def _read_ledger(pdf_path: str):
    lp = _ledger_path(pdf_path)
    entries = []
    if not os.path.exists(lp):
        return entries
    try:
        with open(lp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except Exception:
                    continue
    except Exception as e:
        logging.error(f"Failed to read ledger {lp}: {e}")
    return entries

def format_section(title):
    return Paragraph(f"<b>{title}</b>", styles["SectionHeader"])

# -------------------------------------------------------------------
# Sections parsing & tables
# -------------------------------------------------------------------
def split_sections(text):
    """
    Split the GPT output into sections: Lessons, Context, Events, Scenarios, Tactical Focus
    Based on headings in the structured prompt (backwards compatible).
    """
    sections = {
        "Morning Lessons": "",
        "Overnight & HTF Context": "",
        "Scheduled Events & News": "",
        "“Chart Insights”": "",
        "Plan & Scenarios": "",
        "Tactical Focus": "",
    }
    current_key = None
    for line in (text or "").split("\n"):
        if "Morning Lessons" in line:
            current_key = "Morning Lessons"
        elif "Overnight & HTF Context" in line:
            current_key = "Overnight & HTF Context"
        elif "Scheduled Events" in line:
            current_key = "Scheduled Events & News"
        elif "Plan & Scenarios" in line:
            current_key = "Plan & Scenarios"
        elif "Tactical Focus" in line:
            current_key = "Tactical Focus"
        elif current_key:
            sections[current_key] += line + "\n"
    return sections

def parse_events_to_table(events_text):
    """
    Convert events section text into a formatted table.

    Supported formats (pipe-delimited):
    1) Legacy (5 cols): Time | Event | Impact | Expected Market Reaction | Trading Plan Cue
    2) Normalized (6 cols): Time | Event | Impact | Forecast: X | Previous: Y | Cue: Z
       per Step 7: HH:MM | Title | HIGH|MEDIUM|LOW | Forecast: X | Previous: Y | Cue: ...
    """
    try:
        lines = [line.strip() for line in (events_text or "").split("\n") if "|" in line]
        if not lines:
            return None

        # Peek first to decide schema
        first_cols = [c.strip() for c in lines[0].split("|")]
        six_col = len(first_cols) == 6

        if six_col:
            data = [["Time", "Event", "Impact", "Forecast", "Previous", "Cue"]]
            col_widths = [50, 160, 55, 70, 70, 125]
        else:
            data = [["Time", "Event", "Impact", "Reaction", "Cue"]]
            col_widths = [60, 140, 60, 120, 140]

        # Build rows + color the Impact column
        for line in lines:
            cols = [c.strip() for c in line.split("|")]
            if six_col and len(cols) == 6:
                data.append(cols)
            elif not six_col and len(cols) == 5:
                data.append(cols)
            # ignore mismatched lines silently

        table = Table(data, colWidths=col_widths)
        style = TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#333333")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.gray),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
            ]
        )

        # Apply dynamic color to Impact column (index 2)
        for i, row in enumerate(data[1:], start=1):
            impact_txt = (row[2] or "").upper()
            if "HIGH" in impact_txt:
                style.add("TEXTCOLOR", (2, i), (2, i), colors.red)
            elif "MEDIUM" in impact_txt:
                style.add("TEXTCOLOR", (2, i), (2, i), colors.orange)
            else:
                style.add("TEXTCOLOR", (2, i), (2, i), colors.green)

        table.setStyle(style)
        return table
    except Exception as e:
        logging.error(f"Event Table Parse Error: {e}")
        return None

def parse_scenarios_to_table(scenarios_text):
    """
    Convert scenarios section into a formatted table.
    Expected: Scenario | Condition | Execution | Entry | Stop | Targets | Risk Note
    """
    try:
        lines = [line.strip() for line in (scenarios_text or "").split("\n") if "|" in line]
        if not lines:
            return None
        data = [["Scenario", "Condition", "Execution", "Entry", "Stop", "Targets", "Risk"]]
        for line in lines:
            cols = [c.strip() for c in line.split("|")]
            if len(cols) == 7:
                data.append(cols)

        table = Table(data, colWidths=[80, 100, 100, 50, 50, 70, 70])
        style = TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2A2A2A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.gray),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
            ]
        )
        table.setStyle(style)
        return table
    except Exception as e:
        logging.error(f"Scenario Table Parse Error: {e}")
        return None

# -------------------------------------------------------------------
# Public API
# -------------------------------------------------------------------
def append_to_pdf(text, img_path, pdf_path):
    """
    Rolling institutional PDF generator.

    Behavior:
    • Writes a JSONL sidecar (pdf_path + .log.jsonl) to accumulate entries across calls (alerts, morning, evening).
    • Rebuilds the full same-day PDF every call from the ledger, so Live alerts do not wipe earlier sections.
    • Renders:
        - Morning sections (Lessons, Context, Events table, Scenarios table, Tactical Focus)
        - Real-Time Alerts (chronological list with timestamps)
        - Evening Review (raw JSON/summary as a paragraph)
        - (Optional) a single chart image if provided

    Backwards compatible with prior usage where `text` already contains section headers.
    """
    try:
        _ensure_parent_dir(pdf_path)

        # 1) Update the ledger
        entry_type = _guess_entry_type(text or "")
        _append_ledger(pdf_path, text or "", entry_type)

        # 2) Re-read all entries (chronological)
        entries = _read_ledger(pdf_path)
        morning_blocks = [e for e in entries if e.get("type") == "morning"]
        alert_blocks = [e for e in entries if e.get("type") == "alert"]
        evening_blocks = [e for e in entries if e.get("type") == "evening"]

        # If we have multiple morning blocks, keep the latest (most recent prep)
        morning = morning_blocks[-1] if morning_blocks else None

        # 3) Build the PDF
        doc = SimpleDocTemplate(pdf_path, pagesize=letter)
        elements = []

        # Header
        header = Paragraph(
            f"Rolling Institutional Report | {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            styles["Heading2"],
        )
        elements.append(header)
        elements.append(Spacer(1, 12))

        # Morning Prep (if present)
        if morning:
            sections = split_sections(morning.get("text", ""))

            elements.append(format_section("Morning Lessons"))
            elements.append(Paragraph(sections["Morning Lessons"], styles["NormalText"]))
            elements.append(Spacer(1, 12))

            elements.append(format_section("Overnight & HTF Context"))
            elements.append(Paragraph(sections["Overnight & HTF Context"], styles["NormalText"]))
            elements.append(Spacer(1, 12))

            elements.append(format_section("Scheduled Events & News"))
            events_table = parse_events_to_table(sections["Scheduled Events & News"])
            if events_table:
                elements.append(events_table)
            else:
                elements.append(Paragraph(sections["Scheduled Events & News"], styles["NormalText"]))
            elements.append(Spacer(1, 12))

            elements.append(format_section("Plan & Scenarios"))
            scenarios_table = parse_scenarios_to_table(sections["Plan & Scenarios"])
            if scenarios_table:
                elements.append(scenarios_table)
            else:
                elements.append(Paragraph(sections["Plan & Scenarios"], styles["NormalText"]))
            elements.append(Spacer(1, 12))

            elements.append(format_section("Tactical Focus"))
            elements.append(Paragraph(sections["Tactical Focus"], styles["NormalText"]))
            elements.append(Spacer(1, 12))

        # If there was no morning block and the current text is an alert/raw,
        # still include it in a minimal section so the PDF isn't empty.
        elif text:
            elements.append(format_section("Real-Time Tactical Alert"))
            elements.append(Paragraph(f"{_now_str()} —", styles["SmallMono"]))
            elements.append(Paragraph(text, styles["NormalText"]))
            elements.append(Spacer(1, 12))

        # Optional image (shown once near the top)
        if img_path and os.path.exists(img_path):
            elements.append(Spacer(1, 10))
            elements.append(RLImage(img_path, width=480, height=280))
            elements.append(Spacer(1, 12))

        # Real-Time Alerts
        if alert_blocks:
            elements.append(format_section("Real-Time Alerts (Chronological)"))
            for a in alert_blocks:
                ts = a.get("ts", "")
                elements.append(Paragraph(f"{ts}", styles["SmallMono"]))
                elements.append(Paragraph(a.get("text", ""), styles["NormalText"]))
                elements.append(Spacer(1, 6))

        # Evening Review (if any)
        if evening_blocks:
            elements.append(Spacer(1, 12))
            elements.append(format_section("Evening Review"))
            # Render each evening entry as-is (you can pretty-print JSON in the future if desired)
            for ev in evening_blocks:
                elements.append(Paragraph(ev.get("ts", ""), styles["SmallMono"]))
                elements.append(Paragraph(ev.get("text", ""), styles["NormalText"]))
                elements.append(Spacer(1, 8))

        # Build PDF
        doc.build(elements)
        logging.info(f"PDF Updated: {pdf_path}")

    except Exception as e:
        logging.error(f"PDF Error: {e}")
