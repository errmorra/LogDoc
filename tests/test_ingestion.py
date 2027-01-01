import json

import pandas as pd
import pytest

from src.enrichment import enrich
from src.ingestion import LogInputError, load_logs, load_logs_from_dataframe
from src.scoring import score

RECORD = {"Timestamp": "2024-01-15 08:00:00", "src_ip": "8.8.8.8",
          "action": "Failed Login", "user": "007"}


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return path


@pytest.mark.parametrize("name,text", [
    ("a.csv", "Timestamp,src_ip,action,user\n2024-01-15 08:00:00,8.8.8.8,Failed Login,007\n"),
    ("a.json", json.dumps([RECORD])),
    ("a.jsonl", json.dumps(RECORD) + "\n" + json.dumps(RECORD) + "\n"),
])
def test_raw_line_preserves_original_record(tmp_path, name, text):
    df = load_logs(write(tmp_path, name, text))
    assert json.loads(df["raw_line"].iloc[0]) == RECORD
    assert len(score(enrich(df))) == len(df)


def test_raw_line_for_syslog_and_dataframe(tmp_path):
    line = "Jan 15 08:23:11 web01 sshd[1]: Failed password for root"
    assert load_logs(write(tmp_path, "a.log", line + "\n"))["raw_line"].iloc[0] == line
    record = {k.lower(): v for k, v in RECORD.items()}
    out = load_logs_from_dataframe(pd.DataFrame([record]))
    assert json.loads(out["raw_line"].iloc[0]) == record


def test_syslog_without_year_gets_a_recent_past_year(tmp_path):
    text = "".join(f"{day} 08:23:11 web01 sshd[1]: message\n" for day in ("Jan 15", "Feb 29", "Dec 31"))
    df = load_logs(write(tmp_path, "a.log", text))
    now = pd.Timestamp.now()
    assert len(df) == 3
    assert (df["timestamp"] <= now + pd.Timedelta(days=1)).all()
    assert (df["timestamp"].dt.year >= now.year - 8).all()
