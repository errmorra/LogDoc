"""
enrichment.py — Contextual Enrichment
=======================================
Augments normalised log rows with:
  • Threat Intelligence scores   (AbuseIPDB / VirusTotal or local mock)
  • VIP / high-value user flags
  • Asset criticality lookup
  • Geo-anomaly detection (impossible travel, off-hours logins)
"""

import os
import time
import logging
import hashlib
import ipaddress
from datetime import datetime
from typing import Optional

import requests
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Static lookup tables  (extend these to fit your org)
# ---------------------------------------------------------------------------

# Defaults; override with the VIP_USERS env var (comma-separated)
DEFAULT_VIP_USERS = {
    "ceo_jones", "cfo_smith", "cto_white", "admin", "root", "dbadmin",
    "netadmin", "sysadmin", "administrator",
}

ASSET_CRITICALITY: dict[str, int] = {
    # Asset type string → criticality value 1-10
    "Domain Controller": 10,
    "Database Server":   9,
    "Firewall":          8,
    "App Server":        7,
    "Backup Server":     7,
    "Workstation":       4,
    "Guest Wifi":        2,
    "Unknown":           3,
}

KNOWN_MALICIOUS_IPS = {
    # Seeded with well-known bogon/abuse ranges for demo purposes
    "185.220.101.45",   # Tor exit node
    "91.108.4.100",     # Reported C2
    "203.0.113.77",     # Documentation range (used as "bad" in demo)
    "198.51.100.22",    # Documentation range
}

# Demo default; override with the HIGH_RISK_COUNTRIES env var (comma-separated)
DEFAULT_HIGH_RISK_COUNTRIES = {"CN", "RU", "KP", "IR", "NL", "BR"}

# Work-hours window (24-h clock, inclusive)
WORK_HOUR_START = 7
WORK_HOUR_END   = 19


# ---------------------------------------------------------------------------
# VirusTotal scoring (see _query_virustotal)
VT_SUSPICIOUS_WEIGHT = 0.5
VT_DECAY = 0.7
VT_MAX_SCORE = 90

# In-memory cache of successful lookups only, to avoid hammering free API tiers during demo runs.
# Keyed by (ip, live) so toggling live lookups doesn't return stale
# offline scores; entries expire after _CACHE_TTL_SEC.
# ---------------------------------------------------------------------------
_ip_cache: dict[tuple, dict] = {}
_CACHE_TTL_SEC = 3600


def _configured(name: str, default: set) -> set:
    """Comma-separated env var as a set, read at call time."""
    values = {v.strip() for v in os.getenv(name, "").split(",") if v.strip()}
    return values or default


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def enrich(df: pd.DataFrame, use_live_api: bool = False) -> pd.DataFrame:
    """
    Main enrichment entry point.  Adds the following columns:
        threat_score    0-100  (higher = more suspicious)
        threat_status   known_bad | live | heuristic | unknown |
                        internal | not_checked
                        "unknown" means a live lookup failed: threat_score is
                        then 0, which is not a clean verdict — check the
                        status, not just the score.
        is_vip_user     bool
        asset_criticality 1-10
        is_off_hours    bool
        is_high_risk_geo bool
        enrichment_notes str   (human-readable summary)
    """
    df = df.copy()

    # Threat intel: one lookup per unique IP per run
    results = {ip: _lookup_threat(ip, use_live_api) for ip in df["source_ip"].dropna().unique()}
    found = [results.get(ip, (0, "not_checked")) for ip in df["source_ip"]]
    df["threat_score"] = [score for score, _ in found]
    df["threat_status"] = [status for _, status in found]

    # VIP flag
    vips = {u.lower() for u in _configured("VIP_USERS", DEFAULT_VIP_USERS)}
    df["is_vip_user"] = df["user"].astype(str).str.strip().str.lower().isin(vips)

    # Asset criticality (1-10)
    criticality = {name.lower(): value for name, value in ASSET_CRITICALITY.items()}
    df["asset_criticality"] = df["asset_type"].map(
        lambda a: criticality.get(str(a).strip().lower(), 3)
    )

    # Time-based anomaly
    df["is_off_hours"] = df["timestamp"].apply(_is_off_hours)

    # Geo risk
    countries = {c.upper() for c in _configured("HIGH_RISK_COUNTRIES", DEFAULT_HIGH_RISK_COUNTRIES)}
    df["is_high_risk_geo"] = df["country"].astype(str).str.strip().str.upper().isin(countries)

    # Compose a human-readable enrichment note per row
    df["enrichment_notes"] = df.apply(_compose_notes, axis=1)

    logger.info("Enrichment complete for %d rows.", len(df))
    return df


# ---------------------------------------------------------------------------
# Threat intelligence helpers
# ---------------------------------------------------------------------------

def _lookup_threat(ip, live: bool = False) -> tuple[int, str]:
    """Return (score 0-100, status) for *ip*. Failed lookups are never cached."""
    if pd.isna(ip) or not str(ip).strip():
        return 0, "not_checked"
    ip = str(ip).strip()

    if ip in KNOWN_MALICIOUS_IPS:
        return 95, "known_bad"

    queries = []
    if live and is_externally_queryable(ip):
        if os.getenv("ABUSEIPDB_API_KEY"):
            queries.append(_query_abuseipdb)
        if os.getenv("VIRUSTOTAL_API_KEY"):
            queries.append(_query_virustotal)

    if queries:
        cached = _ip_cache.get(ip)
        if cached and time.time() - cached["ts"] < _CACHE_TTL_SEC:
            return cached["score"], "live"
        for query in queries:
            score = query(ip)
            if score is not None:
                _ip_cache[ip] = {"score": score, "ts": time.time()}
                return score, "live"
        # No verdict: score 0 so no placeholder number drives ranking.
        # The "unknown" status is what distinguishes this from a clean IP.
        return 0, "unknown"

    if is_private_ip(ip):
        return 0, "internal"
    return _heuristic_score(ip), "heuristic"


def is_externally_queryable(ip) -> bool:
    """
    True only for public unicast addresses. Private, loopback, link-local,
    multicast, reserved, shared (CGNAT) and unparseable values are never sent
    to a third party.
    """
    try:
        addr = ipaddress.ip_address(str(ip).strip())
    except ValueError:
        return False
    addr = getattr(addr, "ipv4_mapped", None) or addr
    return addr.is_global and not (addr.is_multicast or addr.is_reserved)


def is_private_ip(ip) -> bool:
    """
    True if *ip* is a private/internal address (RFC1918, loopback,
    link-local, etc.). Unparseable values are treated as non-private.
    """
    try:
        return ipaddress.ip_address(str(ip).strip()).is_private
    except ValueError:
        return False


def _heuristic_score(ip: str) -> int:
    """
    Offline heuristic: score IPs without calling an external API.
    Uses the IP string's checksum for a deterministic demo value.
    Private/RFC1918 IPs always score 0.
    """
    if is_private_ip(ip):
        return 0

    # Deterministic pseudo-random score based on IP hash (for demo realism)
    digest = int(hashlib.md5(ip.encode()).hexdigest(), 16)
    return digest % 60  # 0-59 range so it's plausible, not always critical


def _query_abuseipdb(ip: str) -> Optional[int]:
    """Return AbuseIPDB's abuseConfidenceScore, or None if there is no verdict."""
    try:
        resp = requests.get(
            "https://api.abuseipdb.com/api/v2/check",
            headers={"Key": os.getenv("ABUSEIPDB_API_KEY", ""), "Accept": "application/json"},
            params={"ipAddress": ip, "maxAgeInDays": 90},
            timeout=5,
        )
        resp.raise_for_status()
        score = resp.json()["data"]["abuseConfidenceScore"]
        return max(0, min(int(score), 100))
    except Exception as exc:
        logger.warning("AbuseIPDB lookup failed for %s: %s", ip, exc)
        return None


def _query_virustotal(ip: str) -> Optional[int]:
    """
    Score VirusTotal v3 detections, or return None if there is no verdict.

    Based on the number of engines that flag the IP, not their share of all
    engines (most engines report nothing for any given IP):

        n     = malicious + 0.5 * suspicious
        score = min(90, 100 * (1 - 0.7 ** n))

    Gives 1 detection -> 30, 3 -> 66, 5 -> 83, capped at 90. A single engine
    stays well below the high-threat threshold (70), which needs 4 or more.
    The constants are a judgement call, not a calibrated probability.
    """
    try:
        resp = requests.get(
            f"https://www.virustotal.com/api/v3/ip_addresses/{ip}",
            headers={"x-apikey": os.getenv("VIRUSTOTAL_API_KEY", "")},
            timeout=5,
        )
        resp.raise_for_status()
        stats = resp.json()["data"]["attributes"]["last_analysis_stats"]
        if not sum(stats.values()):
            return None
        hits = stats.get("malicious", 0) + VT_SUSPICIOUS_WEIGHT * stats.get("suspicious", 0)
        return min(VT_MAX_SCORE, round(100 * (1 - VT_DECAY ** hits)))
    except Exception as exc:
        logger.warning("VirusTotal lookup failed for %s: %s", ip, exc)
        return None


# ---------------------------------------------------------------------------
# Anomaly helpers
# ---------------------------------------------------------------------------

def _is_off_hours(ts) -> bool:
    """Return True if the timestamp falls outside normal business hours."""
    if pd.isna(ts):
        return False
    hour = pd.Timestamp(ts).hour
    return not (WORK_HOUR_START <= hour < WORK_HOUR_END)


def _compose_notes(row: pd.Series) -> str:
    """Build a plain-English enrichment summary for the log entry."""
    notes = []

    if row.get("threat_status") == "unknown":
        notes.append("Threat intel UNKNOWN (lookup failed; score 0 is not a clean verdict)")
    elif row.get("threat_score", 0) >= 70:
        notes.append(f"⚠ HIGH-THREAT IP (score {row['threat_score']})")
    elif row.get("threat_score", 0) >= 30:
        notes.append(f"Suspicious IP (score {row['threat_score']})")

    if row.get("is_vip_user"):
        notes.append(f"VIP account '{row.get('user', 'unknown')}' involved")

    crit = row.get("asset_criticality", 0)
    if crit >= 8:
        notes.append(f"Critical asset ({row.get('asset_type', '')} — criticality {crit}/10)")

    if row.get("is_off_hours"):
        hr = pd.Timestamp(row.get("timestamp")).strftime("%H:%M") if pd.notna(row.get("timestamp")) else "?"
        notes.append(f"Off-hours activity at {hr}")

    if row.get("is_high_risk_geo"):
        notes.append(f"High-risk country: {row.get('country', '?')}")

    return " | ".join(notes) if notes else "No anomalies detected"
