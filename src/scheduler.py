# src/scheduler.py
import logging
from datetime import datetime
from apscheduler.schedulers.background import BackgroundScheduler

# ---- Timezone helper (ZoneInfo first, fallback to pytz) ----------------------
try:
    from zoneinfo import ZoneInfo  # Python 3.9+
    def _get_tz(name: str):
        return ZoneInfo(name)
except Exception:  # pragma: no cover
    try:
        import pytz
        def _get_tz(name: str):
            return pytz.timezone(name)
    except Exception:
        def _get_tz(name: str):
            return None  # APScheduler will fallback to UTC if tz is None


def _parse_hhmm(s: str):
    """
    Accepts 'HH:MM' or 'H:MM' (optionally 'HH:MM:SS') and returns (hour, minute, second).
    Raises ValueError on bad input.
    """
    parts = str(s).strip().split(":")
    if len(parts) not in (2, 3):
        raise ValueError(f"Time must be HH:MM or HH:MM:SS, got: {s}")
    hour = int(parts[0])
    minute = int(parts[1])
    second = int(parts[2]) if len(parts) == 3 else 0
    if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
        raise ValueError(f"Invalid time values in: {s}")
    return hour, minute, second


def start_scheduler(config, morning_prep_fn, evening_review_fn):
    """
    Start the background scheduler and register cron jobs for Morning Prep and Evening Review.
    IMPORTANT: This function is NON-BLOCKING and returns the scheduler instance so the caller
    can keep the process alive (e.g., start WebSocket and then sleep in main).

    Args:
        config (dict): Loaded configuration (expects keys:
            - timezone (str, default 'America/New_York')
            - morning_prep_time (str 'HH:MM' or 'HH:MM:SS', default '08:30')
            - evening_review_time (str 'HH:MM' or 'HH:MM:SS', default '17:00')
        morning_prep_fn (callable): Function to run for morning prep.
        evening_review_fn (callable): Function to run for evening review.

    Returns:
        BackgroundScheduler: the started scheduler instance.
    """
    try:
        tz_name = config.get("timezone", "America/New_York")
        tzinfo = _get_tz(tz_name)
        scheduler = BackgroundScheduler(
            timezone=tzinfo,
            job_defaults={
                "coalesce": True,           # collapse missed runs into one
                "misfire_grace_time": 300,  # 5 minutes grace
                "max_instances": 1,
            },
        )

        # Parse times from config (with sensible defaults)
        m_time = config.get("morning_prep_time", "08:30")
        e_time = config.get("evening_review_time", "17:00")
        m_h, m_m, m_s = _parse_hhmm(m_time)
        e_h, e_m, e_s = _parse_hhmm(e_time)

        logging.info(f"📅 Scheduling Morning Prep at {m_h:02d}:{m_m:02d}:{m_s:02d} {tz_name}")
        logging.info(f"📅 Scheduling Evening Review at {e_h:02d}:{e_m:02d}:{e_s:02d} {tz_name}")

        # Morning Prep (cron trigger)
        scheduler.add_job(
            morning_prep_fn,
            trigger="cron",
            hour=m_h,
            minute=m_m,
            second=m_s,
            id="morning_prep",
            replace_existing=True,
        )

        # Evening Review (cron trigger)
        scheduler.add_job(
            evening_review_fn,
            trigger="cron",
            hour=e_h,
            minute=e_m,
            second=e_s,
            id="evening_review",
            replace_existing=True,
        )

        scheduler.start()
        logging.info("✅ Scheduler started successfully (non-blocking).")
        return scheduler

    except Exception as e:
        logging.error(f"❌ Scheduler failed to start: {e}", exc_info=True)
        # Re-raise so caller can decide whether to exit or continue without scheduling
        raise
