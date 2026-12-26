# driftwatch

**Zero-dependency model drift and prediction monitoring for tabular, text, and schema pipelines — with SQLite rolling trends and self-contained interactive HTML dashboards.**

[![CI](https://github.com/advikannad78-hash/driftwatch/actions/workflows/ci.yml/badge.svg)](https://github.com/advikannad78-hash/driftwatch/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Dependencies: Zero](https://img.shields.io/badge/dependencies-zero-emerald.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

`driftwatch` runs completely locally on Python's standard library — **no NumPy/SciPy bloat, no SaaS lock-in, no CDN calls**. Drop it into cron jobs, Airflow/Prefect tasks, or GitHub Actions to detect silent data, text, schema, and prediction regressions before users do.

---

## Key Capabilities

| Domain | Implemented Metrics (Pure Python Math) |
| :--- | :--- |
| **Numeric Drift** | **PSI** (Population Stability Index on baseline quantile bins), **2-sample Kolmogorov-Smirnov (KS)** statistic + Stephens-corrected asymptotic *p*-value, normalized **Jensen-Shannon divergence** (base-2, `[0, 1]`), mean/std/quantile shifts (`p10`–`p95`). |
| **Categorical Drift** | Two-sample Pearson **Chi-square** homogeneity test + exact regularized-incomplete-gamma *p*-value, **Total Variation Distance (TVD)**, **JS divergence**, unseen & dropped category tracking (count + traffic share). |
| **Text / NLP Drift** | **TF-IDF centroid cosine shift**, **OOV token rate** vs baseline vocabulary, top emerging/shifted terms, **token & char length distribution shift** (mean/p50/p95, KS, JS divergence). |
| **Prediction & Schema** | Prediction **confidence drop** & low-confidence rate spike, **class-balance shift** (TVD, Chi², unseen predicted classes), missing/unexpected columns, inferred type mismatches, per-column **missing-rate delta**. |
| **Alerting & History** | `OK` / `WARN` / `CRITICAL` threshold rules via **JSON or YAML** (with per-feature overrides!), CI exit codes (`0`/`1`/`2`), persistent **SQLite history store** for rolling trend monitoring, optional **webhook emitter** (`generic`, `slack`, `discord`, `--webhook-dry-run`). |
| **Interactive Dashboard** | Single-file, **zero-CDN HTML report**: overall health banner, KPI summary grid, SQLite trend sparkline SVGs, overlaid baseline-vs-production SVG histograms, sortable/filterable PSI/KS/JS table, dark/light theme toggle, copyable Markdown summary. |

---

## Installation

```bash
git clone https://github.com/advikannad78-hash/driftwatch.git
cd driftwatch
pip install -e .
```

Optional extras:

```bash
pip install -e ".[yaml]"   # Full PyYAML support (zero-dep YAML subset built in)
pip install -e ".[dev]"    # pytest, ruff, mypy
```

---

## Quickstart

### 1. Run the built-in multi-snapshot demo

Generates **synthetic, reproducible illustrative** loan/fraud snapshots (`week-01` → `week-04`) plus a synthetic support-ticket text drift dataset, stores rolling metrics in SQLite, and produces self-contained HTML dashboards:

```bash
driftwatch demo --output-dir demo_output
```

Open `demo_output/driftwatch_dashboard.html` or `demo_output/driftwatch_text_dashboard.html` in any browser — works fully offline.

### 2. Check a tabular loan/fraud dataset with JSON thresholds & SQLite history

```bash
driftwatch check \
  examples/baseline_loans.csv \
  examples/prod_loans_drifted.csv \
  --config examples/thresholds.json \
  --label week-04 \
  --db drift_history.db \
  --html-out reports/loans_week04.html \
  --md-out reports/loans_week04.md \
  --fail-on critical
```

### 3. Check NLP support-ticket text drift with YAML config & dry-run webhook

```bash
driftwatch check \
  examples/baseline_tickets.jsonl \
  examples/prod_tickets_drifted.jsonl \
  --config examples/thresholds.yaml \
  --label week-04 \
  --webhook-dry-run \
  --webhook-style slack \
  --html-out reports/tickets_week04.html
```

### 4. Inspect SQLite snapshot history & regenerate reports

```bash
driftwatch history --db drift_history.db --model-name loan-risk-xgb
driftwatch report --db drift_history.db --model-name loan-risk-xgb --format html -o latest.html
driftwatch report --db drift_history.db --model-name loan-risk-xgb --format markdown
```

---

## CI Exit Codes

| Exit Code | Meaning |
| :---: | :--- |
| `0` | Healthy (`OK`), or `WARN` when `--fail-on critical` (default) |
| `1` | `WARN` threshold breached when `--fail-on warn` |
| `2` | `CRITICAL` threshold breached (unless `--fail-on never`) |
| `3` | Input / configuration / missing DB error |

---

## Python API

```python
from driftwatch import DriftConfig, HistoryStore, ThresholdConfig, run_drift_check
from driftwatch.report import render_html_dashboard

cfg = DriftConfig(
    model_name="loan-risk-xgb",
    snapshot_label="2026-12-26",
    prediction_col="prediction",
    confidence_col="confidence",
    thresholds=ThresholdConfig(psi_warn=0.10, psi_critical=0.25),
)

report = run_drift_check(
    "examples/baseline_loans.csv",
    "examples/prod_loans_drifted.csv",
    config=cfg,
)

print(report["summary"]["overall_severity"], report["summary"]["max_psi"])

with HistoryStore("drift_history.db") as store:
    store.save_run(report)
    trends = store.get_trends("loan-risk-xgb")

html = render_html_dashboard(report, trends=trends)
```

---

## Architecture

```text
src/driftwatch/
├── config.py              # Severity enum, ThresholdConfig (+ per-feature overrides), DriftConfig
├── io_utils.py            # CSV / JSONL / JSON loaders & automatic column type inference
├── metrics/
│   ├── numeric.py         # Quantile-binned PSI, exact 2-sample KS + p-value, JS divergence, shift stats
│   ├── categorical.py     # Two-sample Chi² + reg-gamma p-value, TVD, JS, unseen categories
│   ├── text.py            # TF-IDF centroid cosine shift, OOV rate, top shifted terms, length KS/JS
│   ├── prediction.py      # Confidence drop, low-confidence rate, class-balance TVD/Chi²
│   └── schema.py          # Missing/unexpected columns, type mismatches, missing-rate deltas
├── engine.py              # Full orchestrator + composite Drift Index
├── alerts.py              # JSON/YAML config loader, exit codes, dry-run webhook emitter
├── store.py               # SQLite HistoryStore for rolling snapshot & feature trends
├── report.py              # Self-contained zero-CDN HTML dashboard + Markdown formatter
├── demo.py                # Reproducible multi-snapshot loan/fraud & ticket-text generator
└── cli.py                 # argparse CLI: check, history, report, demo
```

---

## Bundled Examples

> **Note:** All datasets in `examples/` and generated by `driftwatch demo` are **synthetic, illustrative demo data** created deterministically by `src/driftwatch/demo.py` — no real customer, loan, or support-ticket records are included.

- `examples/baseline_loans.csv` — 600 synthetic baseline loan underwriting records (numeric, categorical, prediction, confidence)
- `examples/prod_loans_mild.csv` — 450 synthetic mild-drift records for intermediate trend checks
- `examples/prod_loans_drifted.csv` — 450 synthetic heavily drifted records (shifted income/credit/DTI, unseen `crypto_bridge` & `bnpl_refi` loan purposes, unseen `review_fraud` class, missing-rate spike, extra `device_fingerprint_v2` column)
- `examples/baseline_tickets.jsonl` — 260 synthetic baseline billing/account support tickets
- `examples/prod_tickets_drifted.jsonl` — 240 synthetic drifted AI-ops/infra support tickets (high TF-IDF cosine shift, emerging OOV terms, longer messages)
- `examples/thresholds.json` / `examples/thresholds.yaml` — Ready-to-edit alerting configs

---

## Testing

```bash
pytest -v
ruff check src tests
```

The test suite verifies exact statistical invariants:
- Identical numeric/categorical/text distributions yield `PSI == 0`, `KS == 0` (`p = 1.0`), `JS == 0`, `TVD == 0`, `cosine_shift == 0`.
- Heavily shifted distributions trigger `CRITICAL` alerts with low asymptotic *p*-values.
- Known Chi-square upper-tail probabilities and Kolmogorov survival values match analytical reference values.
- Unseen categories, schema column drops/additions, type changes, null spikes, and prediction confidence degradation are detected accurately.
- SQLite snapshot persistence & trend queries, webhook dry-run payloads (Slack/Discord/generic), zero-CDN HTML output, and CLI exit codes all pass end-to-end.

---

## License

MIT License — see [LICENSE](LICENSE).
