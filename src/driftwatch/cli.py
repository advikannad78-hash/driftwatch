"""Command-line interface for driftwatch (`check`, `history`, `report`, `demo`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from driftwatch import __version__
from driftwatch.alerts import apply_config_file, compute_exit_code, emit_webhook_alert
from driftwatch.config import DriftConfig, Severity
from driftwatch.demo import run_demo
from driftwatch.engine import run_drift_check
from driftwatch.report import render_html_dashboard, render_markdown_summary
from driftwatch.store import HistoryStore


def _print_console_summary(report: dict[str, Any]) -> None:
    meta = report["meta"]
    summary = report["summary"]
    schema = report["schema"]
    pred = report["prediction"]

    print(
        f"driftwatch v{meta.get('driftwatch_version', __version__)} | "
        f"model={meta['model_name']} | snapshot={meta['snapshot_label']} | "
        f"status={summary['overall_severity']}"
    )
    print(
        f"  rows: baseline={meta['ref_rows']:,} vs prod={meta['cur_rows']:,} | "
        f"features={summary['total_features']} "
        f"({summary['critical_count']} CRIT, {summary['warn_count']} WARN, "
        f"{summary['ok_count']} OK)"
    )
    print(
        f"  max_psi={summary['max_psi']:.3f} | max_js={summary['max_js_divergence']:.3f} | "
        f"drift_index={summary['drift_index']:.3f} | "
        f"schema={schema['severity']} | prediction={pred['severity']}"
    )

    flagged = [f for f in report["features"] if f["severity"] != Severity.OK.value]
    if flagged:
        print("  flagged features:")
        for feat in flagged[:10]:
            reasons = "; ".join(feat.get("reasons", []))
            print(
                f"    [{feat['severity']:8s}] {feat['feature']} ({feat['type']}) "
                f"{feat['primary_metric']}={feat['primary_score']:.3f} — {reasons}"
            )
        if len(flagged) > 10:
            print(f"    ... and {len(flagged) - 10} more")


def _cmd_check(args: argparse.Namespace) -> int:
    cfg = DriftConfig(
        model_name=args.model_name or "default-model",
        snapshot_label=args.label or "",
        prediction_col=args.pred_col,
        confidence_col=args.conf_col,
        text_cols=args.text_col or [],
        ignore_cols=args.ignore_col or [],
    )
    if args.config:
        cfg = apply_config_file(cfg, args.config)
        if args.model_name:
            cfg.model_name = args.model_name
        if args.pred_col:
            cfg.prediction_col = args.pred_col
        if args.conf_col:
            cfg.confidence_col = args.conf_col
        if args.text_col:
            cfg.text_cols = args.text_col
        if args.ignore_col:
            cfg.ignore_cols = args.ignore_col

    report = run_drift_check(args.baseline, args.production, config=cfg)

    trends = None
    if args.db:
        with HistoryStore(args.db) as store:
            store.save_run(report)
            trends = store.get_trends(cfg.model_name, limit=args.trend_limit)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.md_out:
        out_p = Path(args.md_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(render_markdown_summary(report), encoding="utf-8")

    if args.html_out:
        out_p = Path(args.html_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(render_html_dashboard(report, trends=trends), encoding="utf-8")

    if args.webhook_url or args.webhook_dry_run:
        target = args.webhook_url or cfg.webhook_url
        min_sev = (
            Severity(args.webhook_min_severity.upper())
            if args.webhook_min_severity
            else cfg.webhook_min_severity
        )
        wh_result = emit_webhook_alert(
            report,
            target,
            min_severity=min_sev,
            dry_run=args.webhook_dry_run,
            style=args.webhook_style,
        )
        if args.webhook_dry_run and wh_result.get("payload") is not None:
            print("  webhook dry-run payload:")
            print(json.dumps(wh_result["payload"], indent=2))
        elif wh_result.get("sent"):
            print(f"  webhook sent -> {target} (HTTP {wh_result.get('status_code')})")
        elif wh_result.get("error"):
            print(f"  webhook error: {wh_result['error']}", file=sys.stderr)
        elif wh_result.get("skipped_reason"):
            print(f"  webhook skipped: {wh_result['skipped_reason']}")

    if args.format == "json":
        print(json.dumps(report, indent=2))
    elif args.format == "markdown":
        print(render_markdown_summary(report))
    else:
        _print_console_summary(report)
        if args.html_out:
            print(f"  html dashboard: {args.html_out}")
        if args.db:
            print(f"  saved snapshot to sqlite: {args.db}")

    return compute_exit_code(report["summary"]["overall_severity"], fail_on=args.fail_on)


def _cmd_history(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    if not db_path.exists():
        print(f"SQLite history DB not found: {db_path}", file=sys.stderr)
        return 3

    with HistoryStore(db_path) as store:
        runs = store.list_runs(model_name=args.model_name, limit=args.limit)

    if args.format == "json":
        print(json.dumps(runs, indent=2))
        return 0

    if not runs:
        print("No snapshots found.")
        return 0

    header = (
        f"{'RUN ID':<14} {'MODEL':<20} {'SNAPSHOT':<12} {'SEV':<9} "
        f"{'IDX':>6} {'MAX PSI':>8} {'CRIT':>5} {'WARN':>5}  TIMESTAMP"
    )
    print(header)
    print("-" * len(header))
    for r in runs:
        print(
            f"{r['run_id']:<14} {r['model_name'][:20]:<20} {r['snapshot_label'][:12]:<12} "
            f"{r['overall_severity']:<9} {r['drift_index']:>6.3f} {r['max_psi']:>8.3f} "
            f"{r['critical_count']:>5} {r['warn_count']:>5}  {r['timestamp']}"
        )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    if not db_path.exists():
        print(f"SQLite history DB not found: {db_path}", file=sys.stderr)
        return 3

    with HistoryStore(db_path) as store:
        report = store.get_report(run_id=args.run_id, model_name=args.model_name)
        trends = store.get_trends(report["meta"]["model_name"], limit=args.trend_limit)

    if args.format == "json":
        content = json.dumps(report, indent=2)
    elif args.format == "markdown":
        content = render_markdown_summary(report)
    else:
        content = render_html_dashboard(report, trends=trends)

    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(content, encoding="utf-8")
        print(f"Wrote {args.format} report to {out_p}")
    else:
        print(content)
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    res = run_demo(args.output_dir)
    tab = res["tabular_summary"]
    txt = res["text_summary"]
    print(f"driftwatch demo complete -> {res['output_dir']}")
    print("  note: generated demo datasets are synthetic/illustrative sample data.")
    print(
        f"  tabular (loan-risk-xgb):     status={tab['overall_severity']} | "
        f"features={tab['total_features']} "
        f"(CRIT={tab['critical_count']}, WARN={tab['warn_count']}, OK={tab['ok_count']}) | "
        f"max_psi={tab['max_psi']:.3f}"
    )
    print(
        f"  text (support-router-nlp):   status={txt['overall_severity']} | "
        f"features={txt['total_features']} "
        f"(CRIT={txt['critical_count']}, WARN={txt['warn_count']}, OK={txt['ok_count']})"
    )
    print(f"  SQLite history store:        {res['db_path']}")
    print(f"  Tabular HTML dashboard:      {res['html_dashboard']}")
    print(f"  Text HTML dashboard:         {res['text_html_dashboard']}")
    print(f"  JSON report:                 {res['json_report']}")
    print(f"  Markdown summary:            {res['markdown_report']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="driftwatch",
        description=(
            "Model Drift & Prediction Monitor "
            "(tabular + text + predictions, zero cloud lock-in)."
        ),
    )
    parser.add_argument("--version", action="version", version=f"driftwatch {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # check
    p_check = sub.add_parser("check", help="Compare baseline vs production datasets for drift.")
    p_check.add_argument("baseline", help="Baseline dataset path (.csv, .jsonl, .json).")
    p_check.add_argument("production", help="Production dataset path (.csv, .jsonl, .json).")
    p_check.add_argument("-c", "--config", help="Threshold/model config file (.json, .yaml, .yml).")
    p_check.add_argument("--model-name", help="Model identifier stored in reports and SQLite.")
    p_check.add_argument("--label", help="Snapshot label (e.g. '2026-12-26' or 'week-04').")
    p_check.add_argument("--pred-col", help="Prediction class column name.")
    p_check.add_argument("--conf-col", help="Prediction confidence/probability column name.")
    p_check.add_argument("--text-col", action="append", help="Force column as text (repeatable).")
    p_check.add_argument("--ignore-col", action="append", help="Ignore column (repeatable).")
    p_check.add_argument("--db", help="Optional SQLite history DB path to save snapshot.")
    p_check.add_argument(
        "--trend-limit", type=int, default=20, help="Max snapshots for trend charts."
    )
    p_check.add_argument("--html-out", help="Write self-contained interactive HTML dashboard.")
    p_check.add_argument("--json-out", help="Write full JSON drift report.")
    p_check.add_argument("--md-out", help="Write Markdown summary report.")
    p_check.add_argument(
        "--format",
        choices=["text", "json", "markdown"],
        default="text",
        help="Stdout output format.",
    )
    p_check.add_argument(
        "--fail-on",
        choices=["critical", "warn", "never"],
        default="critical",
        help="CI exit-code policy (default: fail with code 2 on CRITICAL).",
    )
    p_check.add_argument("--webhook-url", help="Optional webhook endpoint URL for alert delivery.")
    p_check.add_argument(
        "--webhook-dry-run",
        action="store_true",
        help="Print webhook JSON payload without making network requests.",
    )
    p_check.add_argument(
        "--webhook-style",
        choices=["generic", "slack", "discord"],
        default="generic",
        help="Webhook JSON payload format.",
    )
    p_check.add_argument(
        "--webhook-min-severity",
        choices=["OK", "WARN", "CRITICAL"],
        help="Minimum severity required to emit webhook alert.",
    )
    p_check.set_defaults(func=_cmd_check)

    # history
    p_hist = sub.add_parser("history", help="List historical drift snapshots from SQLite.")
    p_hist.add_argument("--db", required=True, help="SQLite history DB path.")
    p_hist.add_argument("--model-name", help="Filter runs by model name.")
    p_hist.add_argument("--limit", type=int, default=20, help="Number of recent runs to show.")
    p_hist.add_argument("--format", choices=["table", "json"], default="table")
    p_hist.set_defaults(func=_cmd_history)

    # report
    p_rep = sub.add_parser("report", help="Render HTML/Markdown/JSON report from SQLite history.")
    p_rep.add_argument("--db", required=True, help="SQLite history DB path.")
    p_rep.add_argument("--run-id", help="Specific run ID (defaults to latest run).")
    p_rep.add_argument("--model-name", help="Model name when selecting latest run.")
    p_rep.add_argument(
        "--trend-limit", type=int, default=20, help="Max snapshots for trend charts."
    )
    p_rep.add_argument("--format", choices=["html", "markdown", "json"], default="html")
    p_rep.add_argument("-o", "--output", help="Output file path (prints to stdout if omitted).")
    p_rep.set_defaults(func=_cmd_report)

    # demo
    p_demo = sub.add_parser(
        "demo",
        help="Generate realistic loan/fraud + text drift datasets, SQLite trends, and dashboards.",
    )
    p_demo.add_argument(
        "--output-dir",
        default="demo_output",
        help="Directory for demo artifacts (default: demo_output).",
    )
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, LookupError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
