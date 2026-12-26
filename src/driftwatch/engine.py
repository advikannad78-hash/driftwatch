"""Orchestration engine that combines schema, feature, text, and prediction drift."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from driftwatch.config import DriftConfig, Severity
from driftwatch.io_utils import (
    extract_column,
    infer_column_type,
    is_missing,
    load_records,
    missing_rate,
    to_float,
)
from driftwatch.metrics import (
    compute_categorical_drift,
    compute_numeric_drift,
    compute_prediction_drift,
    compute_schema_drift,
    compute_text_drift,
)

_AUTO_PRED_COLS = ("prediction", "pred", "pred_label", "predicted_label", "y_pred", "label_pred")
_AUTO_CONF_COLS = ("confidence", "pred_prob", "probability", "score", "prob", "proba", "y_prob")


def _detect_col(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _compute_overall_drift_score(
    features: list[dict[str, Any]],
    schema_report: dict[str, Any],
    prediction_report: dict[str, Any],
) -> float:
    """Compute a normalized [0, 1] composite drift index for trend sparklines."""
    scores: list[float] = []
    for f in features:
        ftype = f["type"]
        if ftype == "numeric":
            # PSI >= 0.5 saturates at 1.0
            scores.append(min(1.0, float(f.get("psi", 0.0)) / 0.5))
        elif ftype == "categorical":
            scores.append(min(1.0, float(f.get("tvd", 0.0)) / 0.5))
        elif ftype == "text":
            scores.append(min(1.0, float(f.get("cosine_shift", 0.0)) / 0.5))

    if prediction_report.get("enabled"):
        cb = prediction_report.get("class_balance")
        if cb:
            scores.append(min(1.0, float(cb.get("tvd", 0.0)) / 0.5))
        cf = prediction_report.get("confidence")
        if cf:
            scores.append(min(1.0, max(0.0, float(cf.get("confidence_drop", 0.0))) / 0.25))

    schema_penalty = 0.0
    if schema_report.get("missing_columns"):
        schema_penalty += 0.25
    if schema_report.get("type_mismatches"):
        schema_penalty += 0.25

    base = (sum(scores) / len(scores)) if scores else 0.0
    return round(min(1.0, base + schema_penalty), 4)


def run_drift_check_records(
    ref_records: list[dict[str, Any]],
    cur_records: list[dict[str, Any]],
    ref_cols: list[str],
    cur_cols: list[str],
    *,
    config: DriftConfig | None = None,
    ref_label: str = "baseline",
    cur_label: str = "production",
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Run full drift analysis on in-memory baseline and production records."""
    cfg = config or DriftConfig()
    ignore_set = set(cfg.ignore_cols)
    explicit_text = set(cfg.text_cols)

    # Auto-detect prediction and confidence columns if not explicitly provided
    pred_col = cfg.prediction_col or _detect_col(ref_cols, _AUTO_PRED_COLS)
    conf_col = cfg.confidence_col or _detect_col(ref_cols, _AUTO_CONF_COLS)
    pred_col_active = None if pred_col and pred_col not in cur_cols else pred_col
    conf_col_active = None if conf_col and conf_col not in cur_cols else conf_col

    ref_types = {
        col: infer_column_type(
            extract_column(ref_records, col),
            col_name=col,
            explicit_text_cols=explicit_text,
            categorical_max_unique=cfg.categorical_max_unique,
            text_min_avg_len=cfg.text_min_avg_len,
        )
        for col in ref_cols
        if col not in ignore_set
    }
    cur_types = {
        col: infer_column_type(
            extract_column(cur_records, col),
            col_name=col,
            explicit_text_cols=explicit_text,
            categorical_max_unique=cfg.categorical_max_unique,
            text_min_avg_len=cfg.text_min_avg_len,
        )
        for col in cur_cols
        if col not in ignore_set
    }

    schema_report = compute_schema_drift(
        ref_records,
        cur_records,
        ref_cols,
        cur_cols,
        ref_types,
        cur_types,
        ignore_cols=ignore_set,
        thresholds=cfg.thresholds,
    )

    prediction_report = compute_prediction_drift(
        ref_records,
        cur_records,
        prediction_col=pred_col_active,
        confidence_col=conf_col_active,
        thresholds=cfg.thresholds,
    )

    shared_cols = [c for c in ref_cols if c in cur_cols and c not in ignore_set]
    feature_reports: list[dict[str, Any]] = []
    for col in shared_cols:
        r_raw = extract_column(ref_records, col)
        c_raw = extract_column(cur_records, col)
        r_miss = missing_rate(r_raw)
        c_miss = missing_rate(c_raw)
        col_type = ref_types.get(col, "categorical")

        if col_type == "numeric":
            r_num = [f for f in (to_float(v) for v in r_raw) if f is not None]
            c_num = [f for f in (to_float(v) for v in c_raw) if f is not None]
            if not r_num or not c_num:
                continue
            feat_res = compute_numeric_drift(
                col,
                r_num,
                c_num,
                ref_missing_rate=r_miss,
                cur_missing_rate=c_miss,
                thresholds=cfg.thresholds,
            )
        elif col_type == "text":
            r_txt = [str(v).strip() for v in r_raw if not is_missing(v)]
            c_txt = [str(v).strip() for v in c_raw if not is_missing(v)]
            if not r_txt or not c_txt:
                continue
            feat_res = compute_text_drift(
                col,
                r_txt,
                c_txt,
                ref_missing_rate=r_miss,
                cur_missing_rate=c_miss,
                thresholds=cfg.thresholds,
            )
        else:
            r_cat = [str(v).strip() for v in r_raw if not is_missing(v)]
            c_cat = [str(v).strip() for v in c_raw if not is_missing(v)]
            if not r_cat or not c_cat:
                continue
            feat_res = compute_categorical_drift(
                col,
                r_cat,
                c_cat,
                ref_missing_rate=r_miss,
                cur_missing_rate=c_miss,
                thresholds=cfg.thresholds,
            )

        feat_res["is_prediction_col"] = col in {pred_col_active, conf_col_active}
        feature_reports.append(feat_res)

    # Sort features: severity desc, then primary_score desc
    feature_reports.sort(
        key=lambda f: (Severity(f["severity"]).rank, float(f["primary_score"])),
        reverse=True,
    )

    critical_count = sum(1 for f in feature_reports if f["severity"] == Severity.CRITICAL.value)
    warn_count = sum(1 for f in feature_reports if f["severity"] == Severity.WARN.value)
    ok_count = sum(1 for f in feature_reports if f["severity"] == Severity.OK.value)

    overall_sev = Severity.max_of(
        Severity(schema_report["severity"]),
        Severity(prediction_report["severity"]),
        *[Severity(f["severity"]) for f in feature_reports],
    )

    numeric_psis = [float(f["psi"]) for f in feature_reports if f["type"] == "numeric"]
    max_psi = max(numeric_psis) if numeric_psis else 0.0
    max_js = max((float(f.get("js_divergence", 0.0)) for f in feature_reports), default=0.0)
    drift_index = _compute_overall_drift_score(feature_reports, schema_report, prediction_report)

    ts = timestamp or datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    run_id = uuid.uuid4().hex[:12]

    return {
        "meta": {
            "run_id": run_id,
            "model_name": cfg.model_name,
            "snapshot_label": cfg.snapshot_label or cur_label,
            "timestamp": ts,
            "ref_source": ref_label,
            "cur_source": cur_label,
            "ref_rows": len(ref_records),
            "cur_rows": len(cur_records),
            "driftwatch_version": "0.1.0",
        },
        "summary": {
            "overall_severity": overall_sev.value,
            "drift_index": drift_index,
            "total_features": len(feature_reports),
            "critical_count": critical_count,
            "warn_count": warn_count,
            "ok_count": ok_count,
            "max_psi": round(max_psi, 6),
            "max_js_divergence": round(max_js, 6),
            "schema_issues": (
                len(schema_report["missing_columns"])
                + len(schema_report["unexpected_columns"])
                + len(schema_report["type_mismatches"])
            ),
        },
        "thresholds": cfg.thresholds.to_dict(),
        "schema": schema_report,
        "prediction": prediction_report,
        "features": feature_reports,
    }


def run_drift_check(
    ref_path: str | Path,
    cur_path: str | Path,
    *,
    config: DriftConfig | None = None,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Load baseline and production dataset files and execute a full drift check."""
    ref_records, ref_cols = load_records(ref_path)
    cur_records, cur_cols = load_records(cur_path)
    return run_drift_check_records(
        ref_records,
        cur_records,
        ref_cols,
        cur_cols,
        config=config,
        ref_label=str(Path(ref_path).name),
        cur_label=str(Path(cur_path).name),
        timestamp=timestamp,
    )
