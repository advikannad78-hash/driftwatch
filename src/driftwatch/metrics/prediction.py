"""Prediction drift metrics: confidence drop, class-balance shift, score distribution."""

from __future__ import annotations

from collections import Counter
from typing import Any

from driftwatch.config import Severity, ThresholdConfig
from driftwatch.io_utils import is_missing, to_float
from driftwatch.metrics.categorical import chi2_2sample, total_variation_distance
from driftwatch.metrics.numeric import (
    _mean_and_std,
    _quantile,
    jensen_shannon_divergence,
    ks_2sample,
    population_stability_index,
)


def compute_prediction_drift(
    ref_records: list[dict[str, Any]],
    cur_records: list[dict[str, Any]],
    *,
    prediction_col: str | None = None,
    confidence_col: str | None = None,
    thresholds: ThresholdConfig | None = None,
) -> dict[str, Any]:
    """Compute prediction & confidence drift when relevant columns are available."""
    thr = thresholds or ThresholdConfig()
    result: dict[str, Any] = {
        "enabled": False,
        "severity": Severity.OK.value,
        "reasons": [],
        "prediction_col": prediction_col,
        "confidence_col": confidence_col,
        "class_balance": None,
        "confidence": None,
    }

    overall_sev = Severity.OK
    reasons: list[str] = []

    if prediction_col:
        ref_raw = [
            r.get(prediction_col)
            for r in ref_records
            if not is_missing(r.get(prediction_col))
        ]
        cur_raw = [
            r.get(prediction_col)
            for r in cur_records
            if not is_missing(r.get(prediction_col))
        ]
        if ref_raw and cur_raw:
            result["enabled"] = True
            ref_labels = [str(v).strip() for v in ref_raw]
            cur_labels = [str(v).strip() for v in cur_raw]
            ref_counts = Counter(ref_labels)
            cur_counts = Counter(cur_labels)
            n_ref = len(ref_labels)
            n_cur = len(cur_labels)
            ref_probs = {k: v / n_ref for k, v in ref_counts.items()}
            cur_probs = {k: v / n_cur for k, v in cur_counts.items()}
            all_classes = sorted(set(ref_counts) | set(cur_counts))

            tvd = total_variation_distance(ref_probs, cur_probs)
            chi2_stat, chi2_pvalue, chi2_df = chi2_2sample(dict(ref_counts), dict(cur_counts))
            js_div = jensen_shannon_divergence(
                [ref_probs.get(c, 0.0) for c in all_classes],
                [cur_probs.get(c, 0.0) for c in all_classes],
            )
            unseen_classes = sorted(set(cur_counts) - set(ref_counts))
            class_deltas = [
                {
                    "label": cls,
                    "ref_pct": round(ref_probs.get(cls, 0.0), 6),
                    "cur_pct": round(cur_probs.get(cls, 0.0), 6),
                    "delta": round(cur_probs.get(cls, 0.0) - ref_probs.get(cls, 0.0), 6),
                    "unseen": cls in unseen_classes,
                }
                for cls in all_classes
            ]

            cb_sev = Severity.OK
            if tvd >= thr.class_tvd_critical:
                cb_sev = Severity.CRITICAL
                reasons.append(f"Class balance TVD {tvd:.3f} >= {thr.class_tvd_critical:.2f}")
            elif tvd >= thr.class_tvd_warn:
                cb_sev = Severity.WARN
                reasons.append(f"Class balance TVD {tvd:.3f} >= {thr.class_tvd_warn:.2f}")
            if unseen_classes:
                cb_sev = Severity.max_of(cb_sev, Severity.CRITICAL)
                reasons.append(f"Unseen predicted classes: {', '.join(unseen_classes)}")

            overall_sev = Severity.max_of(overall_sev, cb_sev)
            result["class_balance"] = {
                "severity": cb_sev.value,
                "tvd": round(tvd, 6),
                "chi2_stat": round(chi2_stat, 4),
                "chi2_pvalue": round(chi2_pvalue, 8),
                "chi2_df": chi2_df,
                "js_divergence": round(js_div, 6),
                "unseen_classes": unseen_classes,
                "classes": class_deltas,
            }

    if confidence_col:
        ref_conf = [
            f for f in (to_float(r.get(confidence_col)) for r in ref_records) if f is not None
        ]
        cur_conf = [
            f for f in (to_float(r.get(confidence_col)) for r in cur_records) if f is not None
        ]
        if ref_conf and cur_conf:
            result["enabled"] = True
            ref_mean, ref_std = _mean_and_std(ref_conf)
            cur_mean, cur_std = _mean_and_std(cur_conf)
            ref_sorted = sorted(ref_conf)
            cur_sorted = sorted(cur_conf)
            conf_drop = ref_mean - cur_mean  # positive = confidence deteriorated

            cutoff = thr.low_confidence_cutoff
            ref_low = sum(1 for v in ref_conf if v < cutoff) / len(ref_conf)
            cur_low = sum(1 for v in cur_conf if v < cutoff) / len(cur_conf)
            psi, edges, ref_probs_b, cur_probs_b = population_stability_index(
                ref_conf, cur_conf, n_bins=thr.n_bins
            )
            ks_stat, ks_pvalue = ks_2sample(ref_conf, cur_conf)
            js_div = jensen_shannon_divergence(ref_probs_b, cur_probs_b)

            cf_sev = Severity.OK
            if conf_drop >= thr.confidence_drop_critical:
                cf_sev = Severity.CRITICAL
                reasons.append(
                    f"Confidence drop {conf_drop:.3f} >= {thr.confidence_drop_critical:.2f}"
                )
            elif conf_drop >= thr.confidence_drop_warn:
                cf_sev = Severity.WARN
                reasons.append(
                    f"Confidence drop {conf_drop:.3f} >= {thr.confidence_drop_warn:.2f}"
                )

            if psi >= thr.psi_critical:
                cf_sev = Severity.max_of(cf_sev, Severity.CRITICAL)
                reasons.append(f"Confidence PSI {psi:.3f} >= {thr.psi_critical:.2f}")
            elif psi >= thr.psi_warn:
                cf_sev = Severity.max_of(cf_sev, Severity.WARN)
                reasons.append(f"Confidence PSI {psi:.3f} >= {thr.psi_warn:.2f}")

            overall_sev = Severity.max_of(overall_sev, cf_sev)
            result["confidence"] = {
                "severity": cf_sev.value,
                "ref_mean": round(ref_mean, 6),
                "cur_mean": round(cur_mean, 6),
                "confidence_drop": round(conf_drop, 6),
                "ref_std": round(ref_std, 6),
                "cur_std": round(cur_std, 6),
                "ref_p50": round(_quantile(ref_sorted, 0.50), 6),
                "cur_p50": round(_quantile(cur_sorted, 0.50), 6),
                "low_confidence_cutoff": cutoff,
                "ref_low_rate": round(ref_low, 6),
                "cur_low_rate": round(cur_low, 6),
                "low_rate_delta": round(cur_low - ref_low, 6),
                "psi": round(psi, 6),
                "ks_stat": round(ks_stat, 6),
                "ks_pvalue": round(ks_pvalue, 8),
                "js_divergence": round(js_div, 6),
                "histogram": [
                    {
                        "label": f"[{edges[i]:.3g}, {edges[i + 1]:.3g}]",
                        "ref_pct": round(ref_probs_b[i], 6),
                        "cur_pct": round(cur_probs_b[i], 6),
                    }
                    for i in range(len(ref_probs_b))
                ],
            }

    result["severity"] = overall_sev.value
    result["reasons"] = reasons
    return result
