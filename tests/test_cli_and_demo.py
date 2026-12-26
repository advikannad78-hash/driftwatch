"""End-to-end CLI tests for check, history, report, and demo commands."""

from __future__ import annotations

import json
from pathlib import Path

from driftwatch.cli import main

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_cli_check_identical_exits_zero(tmp_path: Path) -> None:
    html_out = tmp_path / "ok.html"
    code = main(
        [
            "check",
            str(EXAMPLES / "baseline_loans.csv"),
            str(EXAMPLES / "baseline_loans.csv"),
            "--model-name",
            "loan-risk-xgb",
            "--html-out",
            str(html_out),
        ]
    )
    assert code == 0
    assert html_out.exists()
    assert "OK" in html_out.read_text(encoding="utf-8")


def test_cli_check_drifted_with_sqlite_history_and_report(tmp_path: Path, capsys: object) -> None:
    db_path = tmp_path / "drift.db"
    json_out = tmp_path / "report.json"
    html_out = tmp_path / "report.html"

    code = main(
        [
            "check",
            str(EXAMPLES / "baseline_loans.csv"),
            str(EXAMPLES / "prod_loans_drifted.csv"),
            "--config",
            str(EXAMPLES / "thresholds.json"),
            "--label",
            "week-04",
            "--db",
            str(db_path),
            "--json-out",
            str(json_out),
            "--webhook-dry-run",
            "--fail-on",
            "critical",
        ]
    )
    assert code == 2
    assert db_path.exists()
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["summary"]["overall_severity"] == "CRITICAL"

    assert main(["history", "--db", str(db_path), "--format", "json"]) == 0
    assert main(["report", "--db", str(db_path), "--format", "html", "-o", str(html_out)]) == 0
    assert html_out.exists()
    assert 'class="hist-svg"' in html_out.read_text(encoding="utf-8")


def test_cli_demo_generates_all_artifacts(tmp_path: Path) -> None:
    out_dir = tmp_path / "demo"
    code = main(["demo", "--output-dir", str(out_dir)])
    assert code == 0
    assert (out_dir / "driftwatch.db").exists()
    assert (out_dir / "driftwatch_dashboard.html").exists()
    assert (out_dir / "driftwatch_text_dashboard.html").exists()
    assert (out_dir / "latest_report.json").exists()
    assert (out_dir / "latest_report.md").exists()

    rep = json.loads((out_dir / "latest_report.json").read_text(encoding="utf-8"))
    assert rep["summary"]["overall_severity"] == "CRITICAL"
    assert rep["summary"]["critical_count"] >= 3
