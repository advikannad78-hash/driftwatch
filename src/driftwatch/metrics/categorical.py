"""Pure-Python categorical drift metrics: Chi-square, TVD, JS divergence, unseen categories."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from driftwatch.config import Severity, ThresholdConfig
from driftwatch.metrics.numeric import jensen_shannon_divergence


def _gamma_inc_series(a: float, x: float) -> float:
    """Regularized lower incomplete gamma P(a, x) via series expansion."""
    if x <= 0.0:
        return 0.0
    gln = math.lgamma(a)
    ap = a
    summ = 1.0 / a
    term = summ
    for _ in range(200):
        ap += 1.0
        term *= x / ap
        summ += term
        if abs(term) < abs(summ) * 1e-13:
            break
    return summ * math.exp(-x + a * math.log(x) - gln)


def _gamma_inc_cf(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) via modified Lentz continued fraction."""
    tiny = 1e-30
    gln = math.lgamma(a)
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b if abs(b) > tiny else 1.0 / tiny
    h = d
    for i in range(1, 200):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def chi2_sf(chi2: float, df: int) -> float:
    """Upper-tail p-value P(X >= chi2) for chi-square distribution with df degrees of freedom."""
    if chi2 <= 0.0 or df <= 0:
        return 1.0
    a = 0.5 * df
    x = 0.5 * chi2
    p = 1.0 - _gamma_inc_series(a, x) if x < a + 1.0 else _gamma_inc_cf(a, x)
    return max(0.0, min(1.0, p))


def chi2_2sample(
    ref_counts: dict[str, int], cur_counts: dict[str, int]
) -> tuple[float, float, int]:
    """Two-sample Pearson chi-square test of homogeneity across union of categories."""
    categories = sorted(set(ref_counts) | set(cur_counts))
    n_ref = sum(ref_counts.values())
    n_cur = sum(cur_counts.values())
    total = n_ref + n_cur
    if n_ref == 0 or n_cur == 0 or len(categories) <= 1:
        return 0.0, 1.0, max(1, len(categories) - 1)

    chi2 = 0.0
    for cat in categories:
        o_ref = ref_counts.get(cat, 0)
        o_cur = cur_counts.get(cat, 0)
        col_sum = o_ref + o_cur
        if col_sum == 0:
            continue
        e_ref = col_sum * (n_ref / total)
        e_cur = col_sum * (n_cur / total)
        if e_ref > 0:
            chi2 += ((o_ref - e_ref) ** 2) / e_ref
        if e_cur > 0:
            chi2 += ((o_cur - e_cur) ** 2) / e_cur

    df = max(1, len(categories) - 1)
    p_value = chi2_sf(chi2, df)
    return max(0.0, chi2), p_value, df


def total_variation_distance(ref_probs: dict[str, float], cur_probs: dict[str, float]) -> float:
    """Compute Total Variation Distance TVD(P, Q) = 0.5 * sum |p_i - q_i| in [0, 1]."""
    keys = set(ref_probs) | set(cur_probs)
    if not keys:
        return 0.0
    tvd = 0.5 * sum(abs(ref_probs.get(k, 0.0) - cur_probs.get(k, 0.0)) for k in keys)
    return max(0.0, min(1.0, tvd))


def compute_categorical_drift(
    feature: str,
    ref_vals: list[str],
    cur_vals: list[str],
    *,
    ref_missing_rate: float = 0.0,
    cur_missing_rate: float = 0.0,
    thresholds: ThresholdConfig | None = None,
    max_display_categories: int = 12,
) -> dict[str, Any]:
    """Compute categorical drift diagnostics: chi-square, TVD, JS, unseen categories."""
    thr = (thresholds or ThresholdConfig()).for_feature(feature)
    ref_counter = Counter(ref_vals)
    cur_counter = Counter(cur_vals)
    n_ref = len(ref_vals)
    n_cur = len(cur_vals)

    ref_probs = {k: v / n_ref for k, v in ref_counter.items()} if n_ref else {}
    cur_probs = {k: v / n_cur for k, v in cur_counter.items()} if n_cur else {}

    all_cats = sorted(
        set(ref_counter) | set(cur_counter),
        key=lambda c: max(ref_probs.get(c, 0.0), cur_probs.get(c, 0.0)),
        reverse=True,
    )
    tvd = total_variation_distance(ref_probs, cur_probs)
    chi2_stat, chi2_pvalue, chi2_df = chi2_2sample(dict(ref_counter), dict(cur_counter))
    js_div = jensen_shannon_divergence(
        [ref_probs.get(c, 0.0) for c in all_cats],
        [cur_probs.get(c, 0.0) for c in all_cats],
    )

    unseen_cats = sorted(set(cur_counter) - set(ref_counter))
    dropped_cats = sorted(set(ref_counter) - set(cur_counter))
    unseen_count = sum(cur_counter[c] for c in unseen_cats)
    unseen_share = unseen_count / n_cur if n_cur else 0.0
    missing_delta = cur_missing_rate - ref_missing_rate

    severity = Severity.OK
    reasons: list[str] = []

    if tvd >= thr.tvd_critical:
        severity = Severity.max_of(severity, Severity.CRITICAL)
        reasons.append(f"TVD {tvd:.3f} >= {thr.tvd_critical:.2f}")
    elif tvd >= thr.tvd_warn:
        severity = Severity.max_of(severity, Severity.WARN)
        reasons.append(f"TVD {tvd:.3f} >= {thr.tvd_warn:.2f}")

    if chi2_stat > 0 and chi2_pvalue <= thr.chi2_pvalue_critical and tvd >= thr.tvd_warn * 0.5:
        severity = Severity.max_of(severity, Severity.CRITICAL)
        reasons.append(f"chi2 {chi2_stat:.1f} (p={chi2_pvalue:.2g})")
    elif chi2_stat > 0 and chi2_pvalue <= thr.chi2_pvalue_warn and tvd >= thr.tvd_warn * 0.4:
        severity = Severity.max_of(severity, Severity.WARN)
        reasons.append(f"chi2 {chi2_stat:.1f} (p={chi2_pvalue:.2g})")

    if unseen_share >= thr.unseen_share_critical:
        severity = Severity.max_of(severity, Severity.CRITICAL)
        reasons.append(f"Unseen categories {unseen_share:.1%} ({len(unseen_cats)})")
    elif unseen_share >= thr.unseen_share_warn:
        severity = Severity.max_of(severity, Severity.WARN)
        reasons.append(f"Unseen categories {unseen_share:.1%} ({len(unseen_cats)})")

    abs_miss = abs(missing_delta)
    if abs_miss >= thr.missing_delta_critical:
        severity = Severity.max_of(severity, Severity.CRITICAL)
        reasons.append(f"Missing delta {missing_delta:+.1%}")
    elif abs_miss >= thr.missing_delta_warn:
        severity = Severity.max_of(severity, Severity.WARN)
        reasons.append(f"Missing delta {missing_delta:+.1%}")

    displayed = all_cats[:max_display_categories]
    histogram: list[dict[str, Any]] = []
    for cat in displayed:
        histogram.append(
            {
                "label": cat,
                "ref_pct": round(ref_probs.get(cat, 0.0), 6),
                "cur_pct": round(cur_probs.get(cat, 0.0), 6),
                "unseen": cat in unseen_cats,
                "dropped": cat in dropped_cats,
            }
        )
    if len(all_cats) > max_display_categories:
        other = all_cats[max_display_categories:]
        histogram.append(
            {
                "label": f"(other: {len(other)})",
                "ref_pct": round(sum(ref_probs.get(c, 0.0) for c in other), 6),
                "cur_pct": round(sum(cur_probs.get(c, 0.0) for c in other), 6),
                "unseen": any(c in unseen_cats for c in other),
                "dropped": False,
            }
        )

    return {
        "feature": feature,
        "type": "categorical",
        "severity": severity.value,
        "reasons": reasons,
        "tvd": round(tvd, 6),
        "chi2_stat": round(chi2_stat, 4),
        "chi2_pvalue": round(chi2_pvalue, 8),
        "chi2_df": chi2_df,
        "js_divergence": round(js_div, 6),
        "primary_score": round(tvd, 6),
        "primary_metric": "TVD",
        "unseen_categories": unseen_cats,
        "unseen_count": unseen_count,
        "unseen_share": round(unseen_share, 6),
        "dropped_categories": dropped_cats,
        "ref_unique": len(ref_counter),
        "cur_unique": len(cur_counter),
        "missing_ref": round(ref_missing_rate, 6),
        "missing_cur": round(cur_missing_rate, 6),
        "missing_delta": round(missing_delta, 6),
        "histogram": histogram,
    }
