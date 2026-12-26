"""Tests for SQLite HistoryStore persistence and rolling trend queries."""

from __future__ import annotations

from pathlib import Path

from driftwatch.config import DriftConfig
from driftwatch.engine import run_drift_check
from driftwatch.store import HistoryStore

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_sqlite_store_roundtrip_and_trends(tmp_path: Path) -> None:
    db_path = tmp_path / "history.db"
    cfg_base = DriftConfig(model_name="loan-risk-xgb", snapshot_label="week-01")
    cfg_mild = DriftConfig(model_name="loan-risk-xgb", snapshot_label="week-02")
    cfg_crit = DriftConfig(model_name="loan-risk-xgb", snapshot_label="week-03")

    r1 = run_drift_check(
        EXAMPLES / "baseline_loans.csv",
        EXAMPLES / "baseline_loans.csv",
        config=cfg_base,
        timestamp="2026-12-01T00:00:00Z",
    )
    r2 = run_drift_check(
        EXAMPLES / "baseline_loans.csv",
        EXAMPLES / "prod_loans_mild.csv",
        config=cfg_mild,
        timestamp="2026-12-08T00:00:00Z",
    )
    r3 = run_drift_check(
        EXAMPLES / "baseline_loans.csv",
        EXAMPLES / "prod_loans_drifted.csv",
        config=cfg_crit,
        timestamp="2026-12-15T00:00:00Z",
    )

    with HistoryStore(db_path) as store:
        store.save_run(r1)
        store.save_run(r2)
        store.save_run(r3)

        runs = store.list_runs(model_name="loan-risk-xgb")
        assert len(runs) == 3
        assert runs[0]["snapshot_label"] == "week-03"
        assert runs[-1]["snapshot_label"] == "week-01"

        latest = store.get_report(model_name="loan-risk-xgb")
        assert latest["meta"]["run_id"] == r3["meta"]["run_id"]

        loaded_r1 = store.get_report(run_id=r1["meta"]["run_id"])
        assert loaded_r1["summary"]["overall_severity"] == "OK"

        trends = store.get_trends("loan-risk-xgb")
        snaps = trends["snapshots"]
        assert [s["label"] for s in snaps] == ["week-01", "week-02", "week-03"]
        # Drift index monotonically increases from baseline -> mild -> severe drift
        assert snaps[0]["drift_index"] < snaps[1]["drift_index"] < snaps[2]["drift_index"]
        assert len(trends["features"]) > 0
