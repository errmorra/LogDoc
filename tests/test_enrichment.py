import pandas as pd
import pytest
import requests

from src import enrichment as en


class Resp:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def frame(*ips):
    return pd.DataFrame({
        "source_ip": list(ips), "user": "u", "asset_type": "Workstation",
        "country": "US", "timestamp": pd.Timestamp("2024-01-15 10:00"),
    })


def fail(*a, **k):
    raise requests.Timeout("down")


@pytest.mark.parametrize("key", ["ABUSEIPDB_API_KEY", "VIRUSTOTAL_API_KEY"])
def test_failed_lookup_is_unknown_not_clean_and_not_cached(monkeypatch, key):
    monkeypatch.setenv(key, "fake")
    monkeypatch.setattr(requests, "get", fail)
    row = en.enrich(frame("8.8.8.8"), use_live_api=True).iloc[0]
    assert row["threat_status"] == "unknown"
    assert row["threat_score"] == 0
    assert "UNKNOWN" in row["enrichment_notes"]
    assert not en._ip_cache


@pytest.mark.parametrize("key,payload", [
    ("ABUSEIPDB_API_KEY", {"data": {}}),
    ("VIRUSTOTAL_API_KEY", {"data": {"attributes": {"last_analysis_stats": {}}}}),
])
def test_response_without_a_verdict_is_unknown(monkeypatch, key, payload):
    monkeypatch.setenv(key, "fake")
    monkeypatch.setattr(requests, "get", lambda *a, **k: Resp(payload))
    row = en.enrich(frame("8.8.8.8"), use_live_api=True).iloc[0]
    assert row["threat_status"] == "unknown" and row["threat_score"] == 0


def test_successful_clean_lookup_is_live_and_cached(monkeypatch):
    calls = []
    monkeypatch.setenv("ABUSEIPDB_API_KEY", "fake")
    monkeypatch.setattr(requests, "get", lambda *a, **k: calls.append(1) or Resp(
        {"data": {"abuseConfidenceScore": 0}}))
    for _ in range(2):
        row = en.enrich(frame("8.8.8.8"), use_live_api=True).iloc[0]
    assert (row["threat_status"], row["threat_score"], len(calls)) == ("live", 0, 1)


def test_failed_ip_is_queried_once_per_run(monkeypatch):
    calls = []
    monkeypatch.setenv("ABUSEIPDB_API_KEY", "fake")
    monkeypatch.setattr(requests, "get", lambda *a, **k: calls.append(1) or fail())
    en.enrich(frame("8.8.8.8", "8.8.8.8", "8.8.8.8"), use_live_api=True)
    assert len(calls) == 1


@pytest.mark.parametrize("ip", [
    "10.0.0.1", "192.168.1.1", "172.16.0.1", "127.0.0.1", "169.254.1.1",
    "224.0.0.1", "239.255.255.250", "240.0.0.1", "0.0.0.0", "100.64.0.1",
    "255.255.255.255", "::1", "fe80::1", "fc00::1", "ff02::1",
    "::ffff:10.0.0.1", "not-an-ip", "web01",
])
def test_non_public_addresses_are_never_sent_out(monkeypatch, ip):
    monkeypatch.setenv("ABUSEIPDB_API_KEY", "fake")
    monkeypatch.setenv("VIRUSTOTAL_API_KEY", "fake")
    en.enrich(frame(ip), use_live_api=True)   # conftest raises on any request
    assert not en.is_externally_queryable(ip)


def vt(monkeypatch, **stats):
    monkeypatch.setattr(requests, "get", lambda *a, **k: Resp(
        {"data": {"attributes": {"last_analysis_stats": stats}}}))
    return en._query_virustotal("8.8.8.8")


def test_virustotal_score_depends_on_detections_not_engine_count(monkeypatch):
    assert vt(monkeypatch, malicious=0, harmless=60, undetected=30) == 0
    one = vt(monkeypatch, malicious=1, undetected=89)
    assert one == vt(monkeypatch, malicious=1, undetected=5) == 30
    five = vt(monkeypatch, malicious=5, undetected=85)
    assert one < 70 <= five
    assert vt(monkeypatch, malicious=60) == 90          # capped
    assert 0 < vt(monkeypatch, suspicious=1, harmless=80) < one
