# 🛡️ AI-Driven Log Triage Tool

> A portfolio SOC triage tool: scores log events, groups similar ones and explains the highest-risk alerts.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🧠 What It Does

A demonstration pipeline for helping an analyst decide what to look at first. It is not a production SIEM and has not been benchmarked on real SOC volumes. It works by:

1. **Ingesting** logs (CSV, JSON, Syslog) and normalising them to a canonical schema
2. **Enriching** each event with threat intelligence, VIP user detection, and asset criticality
3. **Scoring** events using a weighted Composite Risk Formula:
   ```
   Risk Score = (Severity × Asset Value)   [40%]
              + Threat Intelligence Factor [30%]
              + Behavioural Anomaly Score  [20%]
              + Rule Match Score           [10%]
   ```
4. **Clustering** similar events with K-Means so repeated patterns can be reviewed together
5. **Generating** plain-English incident narratives with an LLM, or a rule-based template when none is available

---

## 📐 Architecture

```
Raw Logs (CSV/JSON/Syslog)
        │
        ▼
┌─────────────────┐
│  1. Ingestion   │  Regex log-type classification
│  & Normalise    │  Canonical schema enforcement
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  2. Enrichment  │  AbuseIPDB / VirusTotal threat scores
│                 │  VIP user & asset criticality lookup
│                 │  Off-hours & geo-risk detection
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  3. Scoring     │  Weighted composite score (0-100)
│                 │  Z-Score IP frequency anomaly
│                 │  8 built-in attack rule signatures
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  4. Clustering  │  K-Means grouping of similar events
│                 │  Centroid-based cluster naming
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  5. LLM Summary │  Anthropic Claude / Ollama / Rule-based
│                 │  Plain-English incident narratives
└────────┬────────┘
         │
         ▼
   Streamlit Dashboard
   (risk heatmap · timelines · cluster report · top alerts)
```

---

## 🚀 Quick Start

### 1. Clone & install

```bash

python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt      # requirements-dev.txt to run the tests
```

### 2. Configure (optional)

```bash
cp .env.example .env
# Fill in API keys for live threat intel and/or LLM backend
```

### 3. Run the dashboard

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser, then click **▶ Run Triage Pipeline** using the included sample data.

### 4. Run tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

---

## 📁 Project Structure

```
ai-log-triage/
├── app.py                  # Streamlit dashboard (entry point)
├── requirements.txt
├── .env.example
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── ingestion.py        # Step 1: Load & normalise logs
│   ├── enrichment.py       # Step 2: Threat intel + context
│   ├── scoring.py          # Step 3: Composite risk scoring
│   ├── clustering.py       # Step 4: K-Means alert clustering
│   ├── llm_summary.py      # Step 5: AI narrative generation
│   ├── security.py         # Upload, export and HTML hardening
│   └── pipeline.py         # Orchestration glue
│
├── data/
│   └── sample_logs.csv     # Demo dataset (30 log entries)
│
└── tests/                  # Pytest suite (no network calls)
```

---

## ⚙️ Configuration

All settings are via environment variables in `.env`:

| Variable | Purpose | Required? |
|---|---|---|
| `ABUSEIPDB_API_KEY` | Live IP reputation lookups | No |
| `VIRUSTOTAL_API_KEY` | Alternative threat intel | No |
| `ANTHROPIC_API_KEY` | Claude AI narrative generation | No |
| `ANTHROPIC_MODEL` | Which Claude model to use | No (default: claude-sonnet-5-6) |
| `OLLAMA_HOST` | Local LLM host | No (default: localhost:11434) |
| `OLLAMA_MODEL` | Local model name | No (default: mistral) |
| `VIP_USERS` | Comma-separated VIP accounts | No (demo list) |
| `HIGH_RISK_COUNTRIES` | Comma-separated country codes | No (demo list: BR, CN, IR, KP, NL, RU) |

**No API keys needed.** Narratives fall back to a rule-based template. Offline "threat scores" for unlisted public IPs are **placeholders derived from a hash of the address, for demo purposes only**. They are not reputation data.

## 🔒 Security and Data Handling

- With `auto` or an LLM backend, log fields are sent to Anthropic (if a key is set) or to your Ollama host. Use `rule_based` to keep them local.
- Log values are passed to the LLM as delimited, untrusted data. This lowers prompt-injection risk but cannot eliminate it, so verify narratives against the raw events.
- Live lookups send only public unicast IPs. A failed lookup is marked `threat_status = unknown` with `threat_score = 0` — that 0 means "no verdict", not clean.
- Uploads are limited to 10 MB text files, and CSV exports neutralise spreadsheet formulas.
- The dashboard has no authentication. Do not expose it to untrusted networks.

---

## 🔬 Scoring Heuristic Deep Dive

### Composite Risk Formula

```
score = (asset_severity_component  × 0.40)
      + (threat_intel_component    × 0.30)
      + (behavioural_component     × 0.20)
      + (rule_match_component      × 0.10)
```

### Component Breakdown

**Asset × Severity (40%)**
Combines the event's native severity (Low=10, Medium=40, High=75, Critical=100) with the target asset's criticality (Domain Controller=10, Database=9, Workstation=4, …).

**Threat Intel (30%)**
AbuseIPDB's `abuseConfidenceScore`; or a VirusTotal score based on detection count, `min(90, 100 × (1 − 0.7ⁿ))` where `n = malicious + 0.5 × suspicious`; or the offline placeholder. Four known demo IPs always score 95.

**Behavioural Anomaly (20%)**
Additive flags: off-hours activity, before 07:00 or from 19:00 (+40), high-risk country (+30), VIP user (+20), data transfer over 100 MB (+15) or 1000 MB (+30), capped at 100.

**Rule Match (10%)**
8 built-in rules add 25 points each, capped at 100:
- Brute Force (≥5 failed logins from the same IP, tagged on the failed events; no time window)
- Log Cleared (`EventID 1102`)
- Off-Hours Critical Asset Access
- Massive Data Exfiltration (>500 MB)
- Privilege Escalation Indicators
- Firewall Policy Modified
- VIP Account from High-Risk Geography
- Root/Admin Login from External IP

### Risk Labels
Critical ≥ 80 · High ≥ 55 · Medium ≥ 30 · Low < 30

### Z-Score Frequency Boost
IPs connecting significantly more than average (Z > 2 std deviations) receive an automatic +10 score boost.

---

## 🧪 Testing Your Setup with Real Data

### Your own data
CSV and JSON inputs should use the column names in `data/sample_logs.csv` (a few aliases such as `src_ip` are accepted). Public datasets such as CIC-IDS2017 use different column names and need mapping first; this has not been tested.

Syslog support is basic: the hostname is recorded as the source, the user is not extracted and severity is always Low. Do not rely on it for detection.

### The sample dataset
30 synthetic events, including:
- An external IP logging into a Database Server at 02:47, followed by file access of 500 MB and 1 GB
- A separate root session on a Domain Controller with a group change and a cleared log
- A repeated failed-login burst

---

## 📊 Dashboard Features

| Tab | Contents |
|---|---|
| 🚨 Top Alerts | AI-narrated incident cards sorted by risk score |
| 📊 Analytics | Risk distribution donut, IP bar chart, timeline scatter, component heatmap |
| 🔵 Clusters | K-Means cluster report with avg/max scores and lead indicators |
| 📋 Raw Data | Full filterable table + CSV export |

---

## 🗺️ Roadmap

- [ ] MITRE ATT&CK technique tagging
- [ ] Webhook output (PagerDuty, Slack)
- [ ] Elasticsearch / OpenSearch log source connector
- [ ] LSTM time-series anomaly model
- [ ] Multi-tenant analyst assignment workflow
- [ ] SOAR playbook auto-generation

---

## 📄 License

MIT — free for personal, educational, and commercial use.

---

*Built as a portfolio project demonstrating applied ML in cybersecurity: unsupervised learning (K-Means), statistical anomaly detection (Z-Score), rule-based expert systems, and LLM-powered human-readable output.*
