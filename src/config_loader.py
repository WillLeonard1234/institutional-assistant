# src/config_loader.py
"""
Robust configuration loader for the G7FX Institutional Assistant.

Key capabilities
---------------
1) Loads a YAML config file (default: config/config.yaml).
2) Applies sensible defaults and validates types/allowed values.
3) Expands placeholders and environment variables across ALL string fields:
   - ${TODAY} (YYYY-MM-DD in configured timezone)
   - ${DATE} (YYYYMMDD in configured timezone)
   - ${YYYY}, ${MM}, ${DD}
   - ${CWD}, ${HOME}
   - ${ENV:VARNAME} (from os.environ)
   - Standard shell-style env expansion via os.path.expandvars
4) Normalizes and verifies important paths (expands ~, makes absolute).
5) Adds derived fields under "computed" (e.g., timestamps, tz, resolved paths).
6) Explicit Step 5 knobs:
   - step5_prefer: "tsv" | "ocr" (default "tsv")
   - charts_dir: optional (may include placeholders)
   - step5_enable_ocr: bool (default True)
   - step5_enable_tags: list of tag names (defaults provided)
7) Sensible fallbacks:
   - OPENAI_API_KEY may be read from env if not in YAML.
   - Google Service Account path can come from env or a known default if present.

Raises
------
ConfigError
  For missing required fields or invalid configuration.

Notes
-----
- This module deliberately does NOT configure root logging; it only logs via the
  `logging` module if the caller has configured handlers.
"""

from __future__ import annotations

import os
import re
import copy
import yaml
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Union
from datetime import datetime, timezone
try:
    # Python 3.9+
    from zoneinfo import ZoneInfo  # type: ignore
except Exception:  # pragma: no cover
    ZoneInfo = None  # Fallback: UTC only if zoneinfo is unavailable


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class ConfigError(Exception):
    """Raised when configuration is missing, invalid, or cannot be processed."""


# ---------------------------------------------------------------------------
# Defaults & Schema
# ---------------------------------------------------------------------------

DEFAULT_TZ = "America/New_York"

DEFAULTS: Dict[str, Any] = {
    # Core integrations
    "openai_api_key": None,
    "google_sheet_url": None,
    "service_account_file": None,   # If not provided, resolve via env or common default if exists
    "output_dir": "reports",

    # Morning/Evening times (24h "HH:MM")
    "morning_prep_time": "08:30",
    "evening_review_time": "17:00",

    # News/events pipeline
    "news_source": "finnhub",  # "finnhub" or anything else to fall back to FF RSS
    "finnhub_api_key": None,
    "event_countries": ["USD", "EUR", "GBP", "JPY", "CNY", "CAD"],
    "event_impacts": ["High", "Medium", "Low"],
    "watch_tickers": [],

    # Live mode thresholds (used by event_engine/sierra_ws)
    "liquidity_threshold": 500,          # size delta for liquidity events
    "delta_flip_threshold": 1500,        # absolute delta change across window
    "vwap_delta_confirmation": 500,      # min delta to confirm VWAP breach

    # OHLC TSV for ATR
    "ohlc_file": None,

    # Step 5 (TSV/SCSS + OCR merge)
    "step5_prefer": "tsv",               # "tsv" | "ocr"
    "step5_enable_ocr": True,
    "step5_enable_tags": [               # tag names the system will attempt to compute
        "inside_day",
        "poc_migration",
        "vwap_skew",
        "footprint_traps",
        "liquidity_flip",
    ],
    "charts_dir": None,                  # optional; folder with screenshots for OCR

    # Timezone for date substitution & scheduling context
    "timezone": DEFAULT_TZ,
}

# Very lightweight schema/type expectations and constraints
ALLOWED_VALUES: Dict[str, Iterable[Any]] = {
    "step5_prefer": ("tsv", "ocr"),
    "news_source": ("finnhub", "forexfactory", "auto", "none"),
}

EXPECTED_TYPES: Dict[str, Union[type, tuple]] = {
    "openai_api_key": (str, type(None)),
    "google_sheet_url": (str, type(None)),
    "service_account_file": (str, type(None)),
    "output_dir": str,
    "morning_prep_time": str,
    "evening_review_time": str,
    "news_source": str,
    "finnhub_api_key": (str, type(None)),
    "event_countries": list,
    "event_impacts": list,
    "watch_tickers": list,
    "liquidity_threshold": (int, float),
    "delta_flip_threshold": (int, float),
    "vwap_delta_confirmation": (int, float),
    "ohlc_file": (str, type(None)),
    "step5_prefer": str,
    "step5_enable_ocr": bool,
    "step5_enable_tags": list,
    "charts_dir": (str, type(None)),
    "timezone": str,
}

# Keys that represent filesystem paths
PATH_KEYS: Iterable[str] = (
    "service_account_file",
    "output_dir",
    "ohlc_file",
    "charts_dir",
)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Recursively merge two mappings. Values in `override` take precedence.
    """
    out: Dict[str, Any] = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = _deep_merge(out[k], v)  # type: ignore
        else:
            out[k] = v
    return out


def _get_tz(tz_name: Optional[str]) -> timezone:
    """
    Return a tzinfo for the given name, defaulting to America/New_York if available.
    Fallback to UTC if zoneinfo is not available.
    """
    if tz_name and ZoneInfo:
        try:
            return ZoneInfo(tz_name)  # type: ignore
        except Exception:
            logging.warning("Unknown timezone '%s'; falling back to UTC", tz_name)
    if ZoneInfo:
        try:
            return ZoneInfo(DEFAULT_TZ)  # type: ignore
        except Exception:
            pass
    return timezone.utc


def _now_and_today_strings(tzinfo: timezone) -> Dict[str, str]:
    """
    Produce commonly-used timestamp strings in the given timezone.
    """
    now = datetime.now(tzinfo)
    return {
        "NOW_ISO": now.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "TODAY": now.strftime("%Y-%m-%d"),
        "DATE": now.strftime("%Y%m%d"),
        "YYYY": now.strftime("%Y"),
        "MM": now.strftime("%m"),
        "DD": now.strftime("%d"),
    }


_PLACEHOLDER_PATTERN = re.compile(
    r"\$\{(?:ENV:([A-Za-z_][A-Za-z0-9_]*))\}"         # ${ENV:VAR}
    r"|"
    r"\$\{(TODAY|DATE|YYYY|MM|DD|CWD|HOME)\}"          # ${TOKENS}
)


def _expand_placeholders_in_string(s: str, tokens: Dict[str, str]) -> str:
    """
    Expand custom placeholders and environment variables in a single string.
    Order of operations:
      1) ${ENV:VAR} from os.environ
      2) ${TODAY}, ${DATE}, ${YYYY}, ${MM}, ${DD}, ${CWD}, ${HOME}
      3) Standard shell-style env expansion via os.path.expandvars
      4) Expand ~ via os.path.expanduser
    """
    def repl(m: re.Match) -> str:
        env_var = m.group(1)
        token = m.group(2)

        if env_var:
            return os.environ.get(env_var, "")
        if token:
            if token in tokens:
                return tokens[token]
            if token == "CWD":
                return str(Path.cwd())
            if token == "HOME":
                return str(Path.home())
        return m.group(0)  # no change

    # Custom tokens first
    s2 = _PLACEHOLDER_PATTERN.sub(repl, s)

    # Standard env expansion (e.g., "$HOME/project")
    s3 = os.path.expandvars(s2)

    # ~ expansion
    s4 = os.path.expanduser(s3)

    return s4


def _expand_all_strings(obj: Any, tokens: Dict[str, str]) -> Any:
    """
    Recursively expand placeholders for all strings inside `obj`.
    """
    if isinstance(obj, str):
        return _expand_placeholders_in_string(obj, tokens)
    if isinstance(obj, list):
        return [_expand_all_strings(v, tokens) for v in obj]
    if isinstance(obj, dict):
        return {k: _expand_all_strings(v, tokens) for k, v in obj.items()}
    return obj


def _normalize_and_prepare_paths(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize and validate filesystem paths. Create output_dir if necessary.
    """
    out = dict(cfg)
    for key in PATH_KEYS:
        val = out.get(key)
        if not val:
            continue
        try:
            p = Path(str(val)).expanduser()
            # Only make absolute if it has a parent or startswith drive; else keep relative for caller.
            if not p.is_absolute():
                p = (Path.cwd() / p).resolve()
            out[key] = str(p)
        except Exception:
            # Keep original value but warn
            logging.warning("Could not normalize path for key '%s': %r", key, val)

    # Ensure output_dir exists
    out_dir = out.get("output_dir")
    if out_dir:
        try:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
        except Exception as ex:
            raise ConfigError(f"Cannot create or access output_dir '{out_dir}': {ex}")

    return out


def _validate_time_string(hhmm: str, key: str) -> None:
    if not isinstance(hhmm, str) or len(hhmm) not in (4, 5) or ":" not in hhmm:
        raise ConfigError(f"'{key}' must be in 'HH:MM' 24h format, got {hhmm!r}")
    try:
        hh, mm = hhmm.split(":")
        h, m = int(hh), int(mm)
        if not (0 <= h <= 23 and 0 <= m <= 59):
            raise ValueError
    except Exception:
        raise ConfigError(f"'{key}' must be a valid 'HH:MM' time, got {hhmm!r}")


def _ensure_types_and_values(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Enforce EXPECTED_TYPES and ALLOWED_VALUES.
    """
    for k, expected in EXPECTED_TYPES.items():
        if k not in cfg:
            continue
        v = cfg[k]
        if not isinstance(v, expected):
            raise ConfigError(f"Key '{k}' has wrong type. Expected {expected}, got {type(v)}")

    for k, allowed in ALLOWED_VALUES.items():
        if k in cfg and cfg[k] is not None:
            if cfg[k] not in allowed:
                raise ConfigError(f"Key '{k}' has invalid value {cfg[k]!r}. Allowed: {tuple(allowed)}")

    # Normalize lists
    if cfg.get("event_countries"):
        cfg["event_countries"] = [str(x).upper() for x in cfg["event_countries"] if str(x).strip()]
    if cfg.get("event_impacts"):
        # Ensure consistent capitalization (High/Medium/Low or ALLCAPS accepted)
        norm = []
        for x in cfg["event_impacts"]:
            xs = str(x).strip()
            if not xs:
                continue
            if xs.upper() in ("HIGH", "MEDIUM", "LOW"):
                norm.append(xs.capitalize())
            else:
                norm.append(xs)
        cfg["event_impacts"] = norm
    if cfg.get("watch_tickers"):
        cfg["watch_tickers"] = [str(x).upper() for x in cfg["watch_tickers"] if str(x).strip()]

    # Time strings
    _validate_time_string(cfg["morning_prep_time"], "morning_prep_time")
    _validate_time_string(cfg["evening_review_time"], "evening_review_time")

    # Threshold sanity
    for k in ("liquidity_threshold", "delta_flip_threshold", "vwap_delta_confirmation"):
        if k in cfg:
            try:
                # Force numeric types
                cfg[k] = float(cfg[k])
            except Exception:
                raise ConfigError(f"Key '{k}' must be numeric, got {cfg[k]!r}")

    # Step 5 toggles
    if cfg.get("step5_enable_tags") and not isinstance(cfg["step5_enable_tags"], list):
        raise ConfigError("step5_enable_tags must be a list of tag names")

    return cfg


def _inject_required_fallbacks(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Insert critical fallbacks:
     - openai_api_key from env OPENAI_API_KEY if missing
     - service_account_file from env GOOGLE_APPLICATION_CREDENTIALS (or a known default if present)
     - google_sheet_url must be provided, else raise
    """
    out = dict(cfg)

    # OpenAI API key
    if not out.get("openai_api_key"):
        env_key = os.environ.get("OPENAI_API_KEY")
        if env_key:
            out["openai_api_key"] = env_key

    # Service account file
    if not out.get("service_account_file"):
        env_cred = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
        if env_cred and Path(env_cred).expanduser().exists():
            out["service_account_file"] = str(Path(env_cred).expanduser())
        else:
            # Common local default (if present)
            # Check a few likely spots without assuming they exist
            candidates = [
                Path("config/GoogleSheetCreds.json"),
                Path("GoogleSheetCreds.json"),
                Path("/mnt/data/GoogleSheetCreds.json"),  # common in containerized runs
            ]
            for c in candidates:
                if c.expanduser().exists():
                    out["service_account_file"] = str(c.expanduser().resolve())
                    break

    # Required: google_sheet_url
    if not out.get("google_sheet_url"):
        raise ConfigError(
            "Missing 'google_sheet_url' in configuration. "
            "Provide it in YAML or set an override."
        )

    # Warn if still missing openai_api_key or service_account_file
    if not out.get("openai_api_key"):
        logging.warning("No 'openai_api_key' found (YAML/env). GPT features may fail.")
    if not out.get("service_account_file"):
        logging.warning("No 'service_account_file' found. Google Sheets features may fail.")

    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_config(path: Union[str, os.PathLike] = "config/config.yaml",
                overrides: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """
    Load, expand, validate, and return the configuration dictionary.

    Parameters
    ----------
    path : str | os.PathLike
        Filesystem path to the YAML config file. You can also set env `G7FX_CONFIG`
        to override this path; the function will prefer the explicit `path` arg,
        then fall back to `G7FX_CONFIG`, then to the default.
    overrides : Mapping[str, Any] | None
        A dict of values to merge *after* loading YAML (highest precedence).
        Useful for per-run substitutions in CI or CLI.

    Returns
    -------
    dict
        The processed and validated configuration with derived "computed" fields.

    Raises
    ------
    ConfigError
        If the file is missing, YAML is invalid, or post-processing fails.
    """
    # Resolve configuration file path
    cfg_path = Path(str(path))
    if not cfg_path.exists():
        env_cfg = os.environ.get("G7FX_CONFIG")
        if env_cfg and Path(env_cfg).expanduser().exists():
            cfg_path = Path(env_cfg).expanduser()
        else:
            raise ConfigError(f"Config file not found at '{path}'")

    # Load YAML
    try:
        with cfg_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict):
            raise ConfigError(f"Top-level YAML must be a mapping, got {type(raw)}")
    except yaml.YAMLError as ex:
        raise ConfigError(f"YAML parse error in '{cfg_path}': {ex}") from ex
    except Exception as ex:
        raise ConfigError(f"Failed reading config at '{cfg_path}': {ex}") from ex

    # Merge with defaults and overrides
    merged = _deep_merge(DEFAULTS, raw)
    if overrides:
        merged = _deep_merge(merged, dict(overrides))

    # Build timestamp tokens using configured timezone (post-merge)
    tzinfo = _get_tz(merged.get("timezone") or DEFAULT_TZ)
    time_tokens = _now_and_today_strings(tzinfo)
    # Add filesystem tokens
    time_tokens["CWD"] = str(Path.cwd())
    time_tokens["HOME"] = str(Path.home())

    # Expand placeholders across entire config
    expanded = _expand_all_strings(merged, time_tokens)

    # Normalize/validate types & values
    typed = _ensure_types_and_values(expanded)

    # Normalize paths, ensure output_dir exists
    normalized = _normalize_and_prepare_paths(typed)

    # Inject required fallbacks and re-normalize paths if a fallback was used
    finalized = _inject_required_fallbacks(normalized)
    finalized = _normalize_and_prepare_paths(finalized)

    # Build computed fields
    computed: Dict[str, Any] = {
        "config_path": str(cfg_path.resolve()),
        "loaded_at": time_tokens["NOW_ISO"],
        "today": time_tokens["TODAY"],
        "date_compact": time_tokens["DATE"],
        "tz": str(merged.get("timezone") or DEFAULT_TZ),
        # Common convenience paths (best-effort; may not exist)
        "service_account_file": finalized.get("service_account_file"),
        "output_dir": finalized.get("output_dir"),
        "charts_dir": finalized.get("charts_dir"),
        "ohlc_file": finalized.get("ohlc_file"),
    }

    # Attach "computed" for caller introspection
    finalized["computed"] = computed

    return finalized
