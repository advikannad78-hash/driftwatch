"""Tests for self-contained zero-CDN HTML dashboard and Markdown renderer."""

from __future__ import annotations

from pathlib import Path

from driftwatch.config import DriftConfig
from driftwatch.engine import run_drift_check
from driftwatch.report import render_html_dashboard, render_markdown_summary
from driftwatch.store import HistoryStore

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_html_dashboard_is_zero_cdn_and_contains_key_elements(tmp_path: Path) -> None:
    cfg = DriftConfig(
        model_name="loan-risk-xgb",
        snapshot_label="week-04",
        prediction_col="prediction",
        confidence_col="confidence",
    )
    r_ok = run_drift_check(
        EXAMPLES / "baseline_loans.csv",
        EXAMPLES / "baseline_loans.csv",
        config=DriftConfig(model_name="loan-risk-xgb", snapshot_label="week-01"),
        timestamp="2026-12-01T00:00:00Z",
    )
    r_crit = run_drift_check(
        EXAMPLES / "baseline_loans.csv",
        EXAMPLES / "prod_loans_drifted.csv",
        config=cfg,
        timestamp="2026-12-22T00:00:00Z",
    )

    with HistoryStore(tmp_path / "hist.db") as store:
        store.save_run(r_ok)
        store.save_run(r_crit)
        trends = store.get_trends("loan-risk-xgb")

    html = render_html_dashboard(r_crit, trends=trends)

    # Zero CDN / external resource assertions
    assert "http://" not in html
    assert "https://" not in html
    assert "<script src=" not in html
    assert "fonts.googleapis.com" not in html

    # Interactive & visual component checks
    assert 'id="theme-toggle"' in html
    assert 'id="summary-table"' in html
    assert 'id="sev-filters"' in html
    assert 'class="sparkline"' in html
    assert 'class="hist-svg"' in html
    assert "CRITICAL" in html
    assert "loan_purpose" in html
    assert "crypto_bridge" in html
    assert "device_fingerprint_v2" in html


def test_markdown_summary_renders_table() -> None:
    rep = run_drift_check(
        EXAMPLES / "baseline_tickets.jsonl",
        EXAMPLES / "prod_tickets_drifted.jsonl",
        config=DriftConfig(
            model_name="support-router-nlp",
            text_cols=["ticket_text"],
            ignore_cols=["ticket_id"],
        ),
    )
    md = render_markdown_summary(rep)
    assert "## driftwatch Report" in md
    assert "ticket_text" in md
    assert "CosShift" in md
