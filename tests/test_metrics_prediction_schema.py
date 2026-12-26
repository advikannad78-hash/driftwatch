"""Tests for prediction drift and schema drift detection."""

from __future__ import annotations

from driftwatch.config import Severity
from driftwatch.metrics.prediction import compute_prediction_drift
from driftwatch.metrics.schema import compute_schema_drift


def test_prediction_drift_identical_is_ok() -> None:
    rows = [
        {"prediction": "approve", "confidence": 0.91},
        {"prediction": "approve", "confidence": 0.88},
        {"prediction": "reject", "confidence": 0.82},
    ] * 40
    rep = compute_prediction_drift(
        rows, list(rows), prediction_col="prediction", confidence_col="confidence"
    )
    assert rep["enabled"] is True
    assert rep["severity"] == Severity.OK.value
    assert rep["class_balance"]["tvd"] == 0.0
    assert rep["confidence"]["confidence_drop"] == 0.0
    assert rep["confidence"]["psi"] == 0.0


def test_prediction_confidence_drop_and_unseen_class_critical() -> None:
    ref = (
        [{"prediction": "approve", "confidence": 0.90}] * 70
        + [{"prediction": "reject", "confidence": 0.86}] * 30
    )
    cur = (
        [{"prediction": "approve", "confidence": 0.55}] * 30
        + [{"prediction": "reject", "confidence": 0.52}] * 40
        + [{"prediction": "review_fraud", "confidence": 0.48}] * 30
    )
    rep = compute_prediction_drift(
        ref, cur, prediction_col="prediction", confidence_col="confidence"
    )
    assert rep["severity"] == Severity.CRITICAL.value
    assert rep["class_balance"]["unseen_classes"] == ["review_fraud"]
    assert rep["confidence"]["confidence_drop"] > 0.30
    assert rep["confidence"]["cur_low_rate"] == 1.0


def test_schema_drift_detects_missing_unexpected_type_mismatch_and_null_spike() -> None:
    ref = [{"age": 30, "city": "NYC", "dropped": 1, "income": 50000}] * 20
    cur = [{"age": "thirty", "city": "NYC", "income": "", "new_col": "x"}] * 20
    rep = compute_schema_drift(
        ref,
        cur,
        ["age", "city", "dropped", "income"],
        ["age", "city", "income", "new_col"],
        {"age": "numeric", "city": "categorical", "dropped": "numeric", "income": "numeric"},
        {
            "age": "categorical",
            "city": "categorical",
            "income": "categorical",
            "new_col": "categorical",
        },
    )
    assert rep["severity"] == Severity.CRITICAL.value
    assert rep["missing_columns"] == ["dropped"]
    assert rep["unexpected_columns"] == ["new_col"]
    assert any(m["column"] == "age" for m in rep["type_mismatches"])
    assert any(s["column"] == "income" and s["delta"] == 1.0 for s in rep["missing_rate_shifts"])
