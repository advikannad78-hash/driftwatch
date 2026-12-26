"""Synthetic, reproducible illustrative dataset generator and multi-snapshot demo runner."""

from __future__ import annotations

import csv
import json
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from driftwatch.config import DriftConfig
from driftwatch.engine import run_drift_check
from driftwatch.report import render_html_dashboard, render_markdown_summary
from driftwatch.store import HistoryStore

_LOAN_FIELDS = [
    "applicant_age",
    "annual_income",
    "credit_score",
    "debt_to_income",
    "loan_amount",
    "employment_years",
    "loan_purpose",
    "region",
    "home_ownership",
    "channel",
    "prediction",
    "confidence",
]

_BASELINE_TICKET_TEMPLATES = [
    "I cannot reset my {product} password and the verification email never arrives in my inbox.",
    "My monthly {product} invoice shows a duplicate charge on my credit card statement today.",
    "Please help me update the billing address and download the PDF receipt for last quarter.",
    "The {product} mobile app crashes immediately whenever I open the account settings screen.",
    "How do I add two new team members to our workspace subscription before renewal?",
    "Our SSO login redirect returns an invalid token error after rotating the certificate.",
    "We need to export last month usage metrics CSV for our finance team audit review.",
    "Account locked after three failed login attempts, kindly unlock user access urgently.",
]

_DRIFTED_TICKET_TEMPLATES = [
    "Webhook signature verification failed for our autonomous {topic} agent pipeline retry queue.",
    "Latency spike and HTTP 429 rate limit throttling on the streaming {topic} endpoint.",
    "Vector embedding index sync stalled after enabling multi-region {topic} shard replication.",
    "Token quota exhausted unexpectedly during batch {topic} RAG ingestion job overnight.",
    "GPU inference container OOM killed while serving quantized {topic} checkpoints.",
    "Please rotate the scoped API key for our {topic} MCP connector and revoke legacy tokens.",
]


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def generate_loan_rows(
    n_rows: int,
    *,
    seed: int = 42,
    drift_level: float = 0.0,
    include_schema_drift: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Generate realistic loan/fraud underwriting records with controllable drift.

    drift_level: 0.0 = baseline, 0.45 = mild drift, 1.0 = severe production drift.
    """
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    fieldnames = list(_LOAN_FIELDS)
    if include_schema_drift:
        fieldnames.append("device_fingerprint_v2")

    purposes_base = (
        ["debt_consolidation"] * 38
        + ["home_improvement"] * 22
        + ["auto"] * 18
        + ["education"] * 12
        + ["medical"] * 10
    )
    purposes_drift = (
        ["debt_consolidation"] * 24
        + ["crypto_bridge"] * 26
        + ["bnpl_refi"] * 18
        + ["home_improvement"] * 12
        + ["auto"] * 10
        + ["medical"] * 10
    )

    regions = ["northeast", "midwest", "south", "west"]
    reg_weights_base = [0.28, 0.22, 0.30, 0.20]
    reg_weights_drift = [0.24, 0.19, 0.34, 0.23]
    reg_w = [
        b + (d - b) * drift_level
        for b, d in zip(reg_weights_base, reg_weights_drift, strict=True)
    ]

    ownership = ["MORTGAGE", "RENT", "OWN"]
    own_w_base = [0.48, 0.40, 0.12]
    own_w_drift = [0.35, 0.53, 0.12]
    own_w = [
        b + (d - b) * drift_level
        for b, d in zip(own_w_base, own_w_drift, strict=True)
    ]

    channels = ["web", "mobile", "branch", "partner_api"]
    ch_w_base = [0.45, 0.30, 0.18, 0.07]
    ch_w_drift = [0.22, 0.40, 0.05, 0.33]
    ch_w = [
        b + (d - b) * drift_level
        for b, d in zip(ch_w_base, ch_w_drift, strict=True)
    ]

    for _ in range(n_rows):
        # Keep age and employment_years realistic/stable for OK + WARN + CRITICAL mix
        age = int(_clamp(rng.gauss(41 - 0.8 * drift_level, 10.0), 19, 78))
        income_raw = rng.gauss(82000 - 19000 * drift_level, 22000 + 8000 * drift_level)
        income = round(_clamp(income_raw, 18000, 240000), 2)
        credit = int(_clamp(rng.gauss(710 - 68 * drift_level, 52 + 18 * drift_level), 440, 850))
        dti = round(
            _clamp(rng.gauss(0.27 + 0.14 * drift_level, 0.09 + 0.03 * drift_level), 0.04, 0.85),
            4,
        )
        loan_amt = round(
            _clamp(rng.gauss(18500 + 7500 * drift_level, 7500 + 3500 * drift_level), 2000, 75000),
            2,
        )
        emp_years = round(_clamp(rng.gauss(7.8 - 0.3 * drift_level, 4.2), 0.0, 35.0), 1)

        use_drifted_cat = rng.random() < drift_level
        purpose = rng.choice(purposes_drift if use_drifted_cat else purposes_base)
        region = rng.choices(regions, weights=reg_w, k=1)[0]
        home = rng.choices(ownership, weights=own_w, k=1)[0]
        channel = rng.choices(channels, weights=ch_w, k=1)[0]

        # Simulate realistic underwriting risk score & confidence degradation under drift
        risk_logit = (
            -0.014 * (credit - 660)
            + 3.6 * (dti - 0.30)
            + 0.000045 * (loan_amt - 20000)
            - 0.000018 * (income - 70000)
            + (0.55 if purpose in {"crypto_bridge", "bnpl_refi"} else 0.0)
            + rng.gauss(0, 0.55)
        )
        prob_default = 1.0 / (1.0 + pow(2.718281828, -risk_logit))
        if prob_default >= 0.62:
            pred = "review_fraud" if (drift_level > 0.7 and rng.random() < 0.28) else "reject"
        elif prob_default >= 0.38:
            pred = "review"
        else:
            pred = "approve"

        base_conf = _clamp(
            0.88 - 0.28 * abs(0.5 - (1.0 - prob_default)) * 0.1 - 0.18 * drift_level,
            0.36,
            0.99,
        )
        conf = round(_clamp(rng.gauss(base_conf, 0.07 + 0.05 * drift_level), 0.32, 0.99), 4)

        row: dict[str, Any] = {
            "applicant_age": age,
            "annual_income": income,
            "credit_score": "" if (rng.random() < 0.01 + 0.09 * drift_level) else credit,
            "debt_to_income": "" if (rng.random() < 0.005 + 0.04 * drift_level) else dti,
            "loan_amount": loan_amt,
            "employment_years": emp_years,
            "loan_purpose": purpose,
            "region": region,
            "home_ownership": home,
            "channel": channel,
            "prediction": pred,
            "confidence": conf,
        }
        if include_schema_drift:
            row["device_fingerprint_v2"] = f"fp_{rng.randint(10000, 99999)}"
        rows.append(row)

    return rows, fieldnames


def generate_ticket_rows(
    n_rows: int, *, seed: int = 101, drift_ratio: float = 0.0
) -> list[dict[str, Any]]:
    """Generate realistic support-ticket JSONL rows with vocabulary & length drift."""
    rng = random.Random(seed)
    products = ["cloud", "billing", "portal", "workspace", "sync"]
    topics = ["copilot", "embedding", "workflow", "inference", "orchestrator"]
    rows: list[dict[str, Any]] = []

    for i in range(n_rows):
        if rng.random() < drift_ratio:
            tmpl = rng.choice(_DRIFTED_TICKET_TEMPLATES)
            extra = (
                " Cluster telemetry attached with trace spans and retry backoff metrics."
                if rng.random() < 0.65
                else ""
            )
            text = tmpl.format(topic=rng.choice(topics)) + extra
            priority = rng.choices(["p1", "p2", "p3"], weights=[0.42, 0.40, 0.18], k=1)[0]
            pred = rng.choices(
                ["platform_eng", "security_ops", "billing"], weights=[0.66, 0.24, 0.10], k=1
            )[0]
            conf = round(_clamp(rng.gauss(0.66, 0.13), 0.31, 0.96), 4)
        else:
            tmpl = rng.choice(_BASELINE_TICKET_TEMPLATES)
            text = tmpl.format(product=rng.choice(products))
            priority = rng.choices(["p1", "p2", "p3"], weights=[0.12, 0.40, 0.48], k=1)[0]
            pred = rng.choices(
                ["billing", "account_access", "tech_support"], weights=[0.38, 0.34, 0.28], k=1
            )[0]
            conf = round(_clamp(rng.gauss(0.87, 0.06), 0.55, 0.99), 4)

        rows.append(
            {
                "ticket_id": f"TKT-{seed}-{i + 1:04d}",
                "ticket_text": text,
                "priority": priority,
                "prediction": pred,
                "confidence": conf,
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def run_demo(output_dir: str | Path = "demo_output") -> dict[str, Any]:
    """Generate realistic multi-snapshot datasets, run checks into SQLite, and emit HTML report."""
    out = Path(output_dir)
    data_dir = out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    base_rows, base_cols = generate_loan_rows(600, seed=42, drift_level=0.0)
    base_csv = data_dir / "baseline_loans.csv"
    write_csv(base_csv, base_rows, base_cols)

    # Generate 4 progressive snapshots so rolling SQLite sparklines show realistic drift evolution
    snapshot_specs = [
        ("week-01", 0.02, False, 101),
        ("week-02", 0.22, False, 102),
        ("week-03", 0.55, False, 103),
        ("week-04", 0.95, True, 104),
    ]
    db_path = out / "driftwatch.db"
    if db_path.exists():
        db_path.unlink()

    start_time = datetime.now(UTC) - timedelta(days=28)
    latest_report: dict[str, Any] = {}
    with HistoryStore(db_path) as store:
        for idx, (label, d_lvl, schema_drift, seed) in enumerate(snapshot_specs):
            rows, cols = generate_loan_rows(
                450, seed=seed, drift_level=d_lvl, include_schema_drift=schema_drift
            )
            cur_csv = data_dir / f"prod_loans_{label}.csv"
            write_csv(cur_csv, rows, cols)
            cfg = DriftConfig(
                model_name="loan-risk-xgb",
                snapshot_label=label,
                prediction_col="prediction",
                confidence_col="confidence",
            )
            ts = (
                (start_time + timedelta(days=idx * 7))
                .isoformat(timespec="seconds")
                .replace("+00:00", "Z")
            )
            rep = run_drift_check(base_csv, cur_csv, config=cfg, timestamp=ts)
            store.save_run(rep)
            latest_report = rep

        trends = store.get_trends("loan-risk-xgb", limit=20, max_features=6)

    # Also run a text drift demo snapshot for support tickets
    base_tkt = data_dir / "baseline_tickets.jsonl"
    prod_tkt = data_dir / "prod_tickets_drifted.jsonl"
    write_jsonl(base_tkt, generate_ticket_rows(260, seed=201, drift_ratio=0.0))
    write_jsonl(prod_tkt, generate_ticket_rows(240, seed=202, drift_ratio=0.72))
    text_cfg = DriftConfig(
        model_name="support-router-nlp",
        snapshot_label="week-04",
        prediction_col="prediction",
        confidence_col="confidence",
        text_cols=["ticket_text"],
        ignore_cols=["ticket_id"],
    )
    text_report = run_drift_check(base_tkt, prod_tkt, config=text_cfg)
    with HistoryStore(db_path) as store:
        store.save_run(text_report)

    html_path = out / "driftwatch_dashboard.html"
    html_path.write_text(
        render_html_dashboard(latest_report, trends=trends), encoding="utf-8"
    )

    text_html_path = out / "driftwatch_text_dashboard.html"
    text_html_path.write_text(render_html_dashboard(text_report), encoding="utf-8")

    json_path = out / "latest_report.json"
    json_path.write_text(json.dumps(latest_report, indent=2), encoding="utf-8")

    md_path = out / "latest_report.md"
    md_path.write_text(render_markdown_summary(latest_report), encoding="utf-8")

    return {
        "output_dir": str(out),
        "db_path": str(db_path),
        "html_dashboard": str(html_path),
        "text_html_dashboard": str(text_html_path),
        "json_report": str(json_path),
        "markdown_report": str(md_path),
        "tabular_summary": latest_report["summary"],
        "text_summary": text_report["summary"],
    }
