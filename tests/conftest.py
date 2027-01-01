"""Shared fixtures. No test may touch the network or read real credentials."""
import sys
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).parent.parent))

ENV_VARS = (
    "ABUSEIPDB_API_KEY", "VIRUSTOTAL_API_KEY", "ANTHROPIC_API_KEY",
    "ANTHROPIC_MODEL", "OLLAMA_HOST", "OLLAMA_MODEL",
    "VIP_USERS", "HIGH_RISK_COUNTRIES",
)


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("unmocked network call in test")

    monkeypatch.setattr(requests, "get", blocked)
    monkeypatch.setattr(requests, "post", blocked)
    # Keep a developer's local .env out of the test run
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)

    from src import enrichment
    enrichment._ip_cache.clear()
