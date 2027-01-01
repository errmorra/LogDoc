"""
ingestion.py — Log Ingestion & Normalization
==============================================
Reads raw logs (CSV, JSON, Syslog) and normalises them into a
standard schema with typed fields ready for enrichment & scoring.
"""

import re
import json
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Union

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Canonical schema columns every downstream module expects
# ---------------------------------------------------------------------------
CANONICAL_COLUMNS = [
    "timestamp",
    "source_ip",
    "destination_ip",
    "user",
    "event_id",
    "action",
    "severity",
    "asset_type",
    "bytes_transferred",
    "country",
    "port",
    "log_type",       # injected during normalization
    "raw_line",       # original line preserved for audit
]

# ---------------------------------------------------------------------------
# Log-type classifier patterns (applied in order, first match wins)
# ---------------------------------------------------------------------------
LOG_TYPE_PATTERNS = [
    (re.compile(r"login|logon|authentication|4624|4625", re.I), "Authentication"),
    (re.compile(r"firewall|policy|5156|5157|4719",        re.I), "Firewall"),
    (re.compile(r"sql|database|query|1433",               re.I), "Database"),
    (re.compile(r"file.access|4663|4656",                 re.I), "FileAccess"),
    (re.compile(r"process|4688|4689",                     re.I), "Process"),
    (re.compile(r"group|privilege|4732|1102",             re.I), "Privilege"),
]

SEVERITY_ORDER = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}

class LogInputError(ValueError):
    """The input has no usable records. The message is safe to show to users."""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_logs(path: Union[str, Path]) -> pd.DataFrame:
    """
    Load logs from *path* (auto-detects CSV / JSON / JSONL / .log syslog).
    Returns a DataFrame normalised to CANONICAL_COLUMNS.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Log file not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".csv":
        df = _load_csv(path)
    elif suffix in (".json", ".jsonl"):
        df = _load_json(path)
    elif suffix in (".log", ".txt", ""):
        df = _load_syslog(path)
    else:
        # Try CSV as a fallback
        logger.warning("Unknown extension %s – attempting CSV parse.", suffix)
        df = _load_csv(path)

    if df.empty:
        raise LogInputError(
            "No log records could be parsed from the file. "
            "Check that the file format matches its extension."
        )

    df = _normalise(df)
    logger.info("Loaded %d log entries from %s", len(df), path)
    return df


def load_logs_from_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Accept an already-loaded DataFrame and apply normalisation."""
    df = df.copy()
    _attach_raw(df, df.to_dict("records"))
    return _normalise(df)


# ---------------------------------------------------------------------------
# Private loaders
# ---------------------------------------------------------------------------

def _load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    original = pd.read_csv(path, dtype=str, keep_default_na=False)
    _attach_raw(df, original.to_dict("records"))
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def _load_json(path: Path) -> pd.DataFrame:
    """Load a standard JSON document (array or object) or JSONL file."""
    text = path.read_text()

    try:
        data = json.loads(text)
        records = data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        # Fall back to line-delimited JSON (JSONL)
        records = []
        bad_lines = 0
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                bad_lines += 1
        if bad_lines:
            logger.warning("Skipped %d unparseable JSON lines in %s", bad_lines, path)

    df = pd.DataFrame(records)
    _attach_raw(df, records)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def _attach_raw(df: pd.DataFrame, records: list) -> None:
    """
    Store each original record as JSON in raw_line, keeping any value the
    input already provides. This is the record's content, not its exact bytes.
    """
    if not records:
        return
    raw = pd.Series(
        [json.dumps(r, ensure_ascii=False, default=str) for r in records], index=df.index
    )
    existing = [c for c in df.columns if str(c).strip().lower().replace(" ", "_") == "raw_line"]
    if existing:
        given = df[existing[0]]
        df[existing[0]] = given.where(given.notna() & (given.astype(str) != ""), raw)
    else:
        df["raw_line"] = raw


def _syslog_timestamp(text: str):
    """
    Classic syslog omits the year. Assume the most recent year that does not
    put the event in the future. Unrecognised text is returned unchanged.
    """
    latest = datetime.now() + timedelta(days=1)
    for year in range(latest.year, latest.year - 9, -1):   # 9 covers Feb 29
        try:
            parsed = datetime.strptime(f"{year} {text}", "%Y %b %d %H:%M:%S")
        except ValueError:
            continue
        if parsed <= latest:
            return parsed
    return text


def _load_syslog(path: Path) -> pd.DataFrame:
    """
    Very simple syslog parser.  Extracts timestamp, host, and message.
    The NLP classifier will figure out the log type from the message text.
    """
    # Example: Jan 15 08:23:11 hostname sshd[1234]: message
    pattern = re.compile(
        r"(?P<ts>\w{3}\s+\d+\s+[\d:]+)\s+(?P<host>\S+)\s+(?P<proc>\S+):\s+(?P<msg>.*)"
    )
    records = []
    with open(path) as fh:
        for line in fh:
            m = pattern.match(line.strip())
            if m:
                records.append({
                    "timestamp":        _syslog_timestamp(m.group("ts")),
                    "source_ip":        m.group("host"),
                    "destination_ip":   "",
                    "user":             "",
                    "event_id":         m.group("proc"),
                    "action":           m.group("msg")[:80],
                    "severity":         "Low",
                    "asset_type":       "Unknown",
                    "bytes_transferred": 0,
                    "country":          "Unknown",
                    "port":             0,
                    "raw_line":         line.strip(),
                })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Apply column aliasing, type coercion, and log-type classification."""

    # ── Column aliases ───────────────────────────────────────────────────────
    aliases = {
        "src_ip": "source_ip", "src": "source_ip",
        "dst_ip": "destination_ip", "dst": "destination_ip",
        "username": "user", "account": "user",
        "event": "event_id", "id": "event_id",
        "bytes": "bytes_transferred", "size": "bytes_transferred",
        "geo": "country", "location": "country",
    }
    df = _merge_columns(df, aliases)

    # ── Ensure all canonical columns exist ───────────────────────────────────
    numeric_columns = {"bytes_transferred", "port"}
    for col in CANONICAL_COLUMNS:
        if col not in df.columns:
            df[col] = 0 if col in numeric_columns else None

    # ── Type coercion ────────────────────────────────────────────────────────
    df["timestamp"] = _parse_timestamps(df["timestamp"])
    df["bytes_transferred"] = pd.to_numeric(df["bytes_transferred"], errors="coerce").fillna(0).astype(int)
    df["port"] = pd.to_numeric(df["port"], errors="coerce").fillna(0).astype(int)
    # A numeric column with gaps reads as float: "1102.0" must still equal "1102"
    df["event_id"] = df["event_id"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)

    # Normalise severity to known labels (robust to missing/non-string values)
    df["severity"] = df["severity"].astype(str).str.strip().str.title()
    df["severity"] = df["severity"].where(
        df["severity"].isin(SEVERITY_ORDER.keys()), other="Low"
    )

    df["asset_type"] = df["asset_type"].fillna("Unknown")

    # ── Log-type classification ──────────────────────────────────────────────
    df["log_type"] = df.apply(_classify_log_type, axis=1)

    # ── Drop rows with no usable timestamp ──────────────────────────────────
    before = len(df)
    df = df.dropna(subset=["timestamp"])
    if len(df) < before:
        logger.warning("Dropped %d rows with unparseable timestamps.", before - len(df))
    if df.empty:
        raise LogInputError(
            "No usable records: no row had a readable timestamp. "
            "Check the timestamp column."
        )

    return df.reset_index(drop=True)


def _merge_columns(df: pd.DataFrame, aliases: dict) -> pd.DataFrame:
    """
    Rename alias columns to canonical names. Where several columns map to one
    name, the canonical column wins and the others only fill its blanks.
    """
    merged = {}
    order = sorted(range(df.shape[1]), key=lambda i: df.columns[i] in aliases)
    for i in order:
        name = aliases.get(df.columns[i], df.columns[i])
        column = df.iloc[:, i]
        if name in merged:
            blank = merged[name].isna() | (merged[name].astype(str).str.strip() == "")
            merged[name] = merged[name].astype(object).where(~blank, column)
        else:
            merged[name] = column
    return pd.DataFrame(merged, index=df.index)


def _parse_timestamps(values: pd.Series) -> pd.Series:
    """
    Parse as one format first; retry only the rows that failed one at a time,
    so mixed-format files do not lose events. Timezones are dropped keeping
    the wall-clock time, which is what off-hours detection reads.
    """
    def naive(value):
        ts = pd.to_datetime(value, errors="coerce")
        return ts.tz_localize(None) if pd.notna(ts) and ts.tzinfo else ts

    try:
        parsed = pd.to_datetime(values, errors="coerce")
    except (ValueError, TypeError):      # e.g. mixed UTC offsets
        parsed = values.map(naive)
    else:
        if getattr(parsed.dtype, "tz", None) is not None:
            parsed = parsed.dt.tz_localize(None)
        failed = parsed.isna() & values.notna()
        if failed.any():
            parsed = parsed.astype(object)
            parsed.loc[failed] = values[failed].map(naive)
    return pd.to_datetime(parsed, errors="coerce")


def _classify_log_type(row: pd.Series) -> str:
    """
    Use the action text + event_id to determine the log category.
    Falls back to 'Other'.
    """
    haystack = " ".join(str(row.get(f, "")) for f in ("action", "event_id", "severity"))
    for pattern, label in LOG_TYPE_PATTERNS:
        if pattern.search(haystack):
            return label
    return "Other"
