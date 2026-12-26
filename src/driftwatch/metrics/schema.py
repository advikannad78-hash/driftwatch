"""Schema drift detection: missing/unexpected columns, type mismatches, missing-rate deltas."""

from __future__ import annotations

from typing import Any

from driftwatch.config import Severity, ThresholdConfig
from driftwatch.io_utils import extract_column, missing_rate


def compute_schema_drift(
    ref_records: list[dict[str, Any]],
    cur_records: list[dict[str, Any]],
    ref_cols: list[str],
    cur_cols: list[str],
    ref_types: dict[str, str],
    cur_types: dict[str, str],
    *,
    ignore_cols: set[str] | None = None,
    thresholds: ThresholdConfig | None = None,
) -> dict[str, Any]:
    """Compare baseline and production schemas for structural and null-rate drift."""
    ignored = ignore_cols or set()
    thr = thresholds or ThresholdConfig()

    ref_set = {c for c in ref_cols if c not in ignored}
    cur_set = {c for c in cur_cols if c not in ignored}

    missing_columns = sorted(ref_set - cur_set)
    unexpected_columns = sorted(cur_set - ref_set)
    shared_columns = sorted(ref_set & cur_set)

    type_mismatches: list[dict[str, str]] = []
    missing_rate_shifts: list[dict[str, Any]] = []

    severity = Severity.OK
    reasons: list[str] = []

    if missing_columns:
        severity = Severity.max_of(severity, Severity.CRITICAL)
        reasons.append(f"Missing columns: {', '.join(missing_columns)}")

    if unexpected_columns:
        severity = Severity.max_of(severity, Severity.WARN)
        reasons.append(f"Unexpected columns: {', '.join(unexpected_columns)}")

    for col in shared_columns:
        r_type = ref_types.get(col, "categorical")
        c_type = cur_types.get(col, "categorical")
        r_miss = missing_rate(extract_column(ref_records, col))
        c_miss = missing_rate(extract_column(cur_records, col))
        delta = c_miss - r_miss

        if r_type != c_type and c_miss < 1.0:
            # Only flag mismatch when production column is not completely null
            type_mismatches.append(
                {"column": col, "ref_type": r_type, "cur_type": c_type}
            )
            severity = Severity.max_of(severity, Severity.CRITICAL)
            reasons.append(f"Type mismatch on '{col}': {r_type} -> {c_type}")

        abs_delta = abs(delta)
        col_thr = thr.for_feature(col)
        col_sev = Severity.OK
        if abs_delta >= col_thr.missing_delta_critical:
            col_sev = Severity.CRITICAL
            severity = Severity.max_of(severity, Severity.CRITICAL)
            reasons.append(f"Null spike on '{col}': {delta:+.1%}")
        elif abs_delta >= col_thr.missing_delta_warn:
            col_sev = Severity.WARN
            severity = Severity.max_of(severity, Severity.WARN)

        if abs_delta > 0.0001 or col_sev != Severity.OK:
            missing_rate_shifts.append(
                {
                    "column": col,
                    "ref_missing_rate": round(r_miss, 6),
                    "cur_missing_rate": round(c_miss, 6),
                    "delta": round(delta, 6),
                    "severity": col_sev.value,
                }
            )

    missing_rate_shifts.sort(key=lambda item: abs(item["delta"]), reverse=True)

    return {
        "severity": severity.value,
        "reasons": reasons,
        "ref_column_count": len(ref_set),
        "cur_column_count": len(cur_set),
        "missing_columns": missing_columns,
        "unexpected_columns": unexpected_columns,
        "type_mismatches": type_mismatches,
        "missing_rate_shifts": missing_rate_shifts,
    }
