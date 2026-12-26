"""Tests for threshold configs (JSON/YAML), exit codes, and dry-run webhook emitter."""

from __future__ import annotations

from pathlib import Path

from driftwatch.alerts import (
    apply_config_file,
    build_webhook_payload,
    compute_exit_code,
    emit_webhook_alert,
)
from driftwatch.config import DriftConfig, Severity
from driftwatch.engine import run_drift_check

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_apply_json_config_with_feature_overrides() -> None:
    cfg = apply_config_file(DriftConfig(), EXAMPLES / "thresholds.json")
    assert cfg.model_name == "loan-risk-xgb"
    assert cfg.prediction_col == "prediction"
    assert cfg.confidence_col == "confidence"
    cs_thr = cfg.thresholds.for_feature("credit_score")
    assert cs_thr.psi_warn == 0.08
    assert cs_thr.psi_critical == 0.20


def test_apply_yaml_config_without_pyyaml() -> None:
    cfg = apply_config_file(DriftConfig(), EXAMPLES / "thresholds.yaml")
    assert cfg.model_name == "support-router-nlp"
    assert cfg.text_cols == ["ticket_text"]
    assert cfg.ignore_cols == ["ticket_id"]
    assert cfg.thresholds.n_bins == 8


def test_exit_codes() -> None:
    assert compute_exit_code(Severity.OK, fail_on="critical") == 0
    assert compute_exit_code(Severity.WARN, fail_on="critical") == 0
    assert compute_exit_code(Severity.CRITICAL, fail_on="critical") == 2

    assert compute_exit_code(Severity.OK, fail_on="warn") == 0
    assert compute_exit_code(Severity.WARN, fail_on="warn") == 1
    assert compute_exit_code(Severity.CRITICAL, fail_on="warn") == 2

    assert compute_exit_code(Severity.CRITICAL, fail_on="never") == 0


def test_webhook_dry_run_styles() -> None:
    rep = run_drift_check(
        EXAMPLES / "baseline_loans.csv",
        EXAMPLES / "prod_loans_drifted.csv",
        config=DriftConfig(model_name="loan-risk-xgb", snapshot_label="week-04"),
    )
    for style in ("generic", "slack", "discord"):
        payload = build_webhook_payload(rep, style=style)
        assert isinstance(payload, dict)
        if style == "slack":
            assert "attachments" in payload
        elif style == "discord":
            assert "embeds" in payload
        else:
            assert payload["severity"] == "CRITICAL"
            assert payload["counts"]["critical"] > 0

    res = emit_webhook_alert(
        rep, "https://example.invalid/hook", min_severity=Severity.WARN, dry_run=True
    )
    assert res["sent"] is False
    assert res["dry_run"] is True
    assert res["payload"] is not None
