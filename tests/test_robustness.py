import pandas as pd
import pytest

from src.enrichment import enrich
from src.ingestion import LogInputError, load_logs_from_dataframe
from src.pipeline import run_pipeline
from src.scoring import score

BRUTE = "Brute Force (≥5 failed logins from same IP)"


def events(n=1, **values):
    base = dict(timestamp="2024-01-15 10:00:00", source_ip="8.8.8.8", user="bob",
                action="x", asset_type="Workstation", country="US", event_id="1")
    return pd.DataFrame([{**base, **values}] * n)


def run(df):
    return score(enrich(load_logs_from_dataframe(df)))


def test_asset_and_country_matching_ignore_case():
    row = run(events(asset_type=" domain controller ", country="ru ")).iloc[0]
    assert row["asset_criticality"] == 10 and row["is_high_risk_geo"]


def test_alias_and_canonical_columns_are_merged():
    df = events(2).assign(src_ip=["1.1.1.1", "9.9.9.9"])
    df.loc[0, "source_ip"] = None
    out = load_logs_from_dataframe(df)
    assert list(out["source_ip"]) == ["1.1.1.1", "8.8.8.8"]
    assert "src_ip" not in out.columns


@pytest.mark.parametrize("event_id,rule", [("1102", "Log Cleared"), ("4719", "Firewall Policy Modified")])
def test_event_ids_match_exactly(event_id, rule):
    assert rule in run(events(event_id=event_id))["matched_rules"].iloc[0]
    assert rule in run(events(event_id=float(event_id)))["matched_rules"].iloc[0]
    assert rule not in run(events(event_id=event_id + "0"))["matched_rules"].iloc[0]


@pytest.mark.parametrize("values", [
    {"action": "Failed Logon"}, {"action": "An account failed to log on"},
    {"action": "Failed password for root"}, {"action": "Audit", "event_id": "4625"},
])
def test_brute_force_variants_tag_only_the_failed_rows(values):
    df = pd.concat([events(5, **values), events(action="File Access")], ignore_index=True)
    tagged = [BRUTE in rules for rules in run(df)["matched_rules"]]
    assert tagged == [True] * 5 + [False]


def test_vip_and_country_lists_are_configurable(monkeypatch):
    monkeypatch.setenv("VIP_USERS", "Bob, alice")
    monkeypatch.setenv("HIGH_RISK_COUNTRIES", "us")
    row = run(events()).iloc[0]
    assert row["is_vip_user"] and row["is_high_risk_geo"]


def test_library_use_loads_dotenv(monkeypatch):
    calls = []
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: calls.append(1))
    run_pipeline(events(6), llm_backend="rule_based")
    assert calls


@pytest.mark.parametrize("df", [events(3, timestamp="garbage"), pd.DataFrame()])
def test_empty_usable_dataset_gives_clear_error(df):
    with pytest.raises(LogInputError):
        run_pipeline(df, llm_backend="rule_based")


def test_mixed_timestamp_formats_are_not_dropped():
    df = pd.concat([events(timestamp=t) for t in
                    ("2024-01-01 10:00:00", "2024-01-01T23:00:00Z", "01/02/2024 12:00")])
    out = load_logs_from_dataframe(df)
    assert list(out["timestamp"].dt.hour) == [10, 23, 12]


def test_entirely_empty_column_does_not_crash_clustering():
    result = run_pipeline(events(8, country=None, action=None), llm_backend="rule_based")
    assert len(result["cluster_report"]) >= 1


def test_pipeline_smoke_on_synthetic_sample():
    result = run_pipeline("data/sample_logs.csv", llm_backend="rule_based")
    assert result["stats"]["total_logs"] == 30
    assert (result["top_alerts"]["ai_narrative"].str.len() > 40).all()
    assert (result["df"]["raw_line"].str.len() > 0).all()
