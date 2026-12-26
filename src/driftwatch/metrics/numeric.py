"""Pure-Python numeric drift metrics: PSI, 2-sample KS, JS divergence, and shift stats."""

from __future__ import annotations

import math
from typing import Any

from driftwatch.config import Severity, ThresholdConfig

_EPS = 1e-6


def _quantile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated quantile matching NumPy's default method."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _mean_and_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    mean = sum(vals) / len(vals)
    if len(vals) < 2:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in vals) / (len(vals) - 1)
    return mean, math.sqrt(max(0.0, var))


def build_quantile_edges(ref_sorted: list[float], n_bins: int = 10) -> list[float]:
    """Build strictly increasing bin edges based on baseline quantiles."""
    if not ref_sorted:
        return [0.0, 1.0]
    lo = ref_sorted[0]
    hi = ref_sorted[-1]
    if lo == hi:
        return [lo - 0.5, hi + 0.5]

    bins = max(2, n_bins)
    raw = [_quantile(ref_sorted, i / bins) for i in range(bins + 1)]
    edges: list[float] = [raw[0]]
    for edge in raw[1:]:
        if edge > edges[-1]:
            edges.append(edge)
    if len(edges) < 3:
        step = (hi - lo) / min(bins, 5)
        edges = [lo + i * step for i in range(min(bins, 5))] + [hi]
    return edges


def _histogram_counts(vals: list[float], edges: list[float]) -> list[int]:
    """Assign values into histogram bins; out-of-range values clamp to end bins."""
    n_bins = len(edges) - 1
    counts = [0] * n_bins
    for x in vals:
        if x <= edges[0]:
            counts[0] += 1
        elif x >= edges[-1]:
            counts[-1] += 1
        else:
            # Binary search for rightmost edge < x
            lo, hi = 0, n_bins
            while lo < hi:
                mid = (lo + hi) // 2
                if edges[mid + 1] < x:
                    lo = mid + 1
                else:
                    hi = mid
            counts[min(lo, n_bins - 1)] += 1
    return counts


def _normalize_probs(counts: list[int], eps: float = 0.0) -> list[float]:
    total = sum(counts)
    if total == 0:
        return [1.0 / len(counts)] * len(counts) if counts else []
    probs = [c / total for c in counts]
    if eps > 0.0:
        probs = [max(p, eps) for p in probs]
        norm = sum(probs)
        probs = [p / norm for p in probs]
    return probs


def jensen_shannon_divergence(p: list[float], q: list[float]) -> float:
    """Compute normalized Jensen-Shannon divergence (base-2 log, bounded in [0, 1])."""
    if not p or not q or len(p) != len(q):
        return 0.0
    sum_p = sum(p)
    sum_q = sum(q)
    if sum_p <= 0.0 or sum_q <= 0.0:
        return 0.0
    pn = [max(0.0, v) / sum_p for v in p]
    qn = [max(0.0, v) / sum_q for v in q]

    div = 0.0
    for pi, qi in zip(pn, qn, strict=True):
        mi = 0.5 * (pi + qi)
        if mi <= 0.0:
            continue
        if pi > 0.0:
            div += 0.5 * pi * math.log2(pi / mi)
        if qi > 0.0:
            div += 0.5 * qi * math.log2(qi / mi)
    return max(0.0, min(1.0, div))


def population_stability_index(
    ref_vals: list[float],
    cur_vals: list[float],
    *,
    n_bins: int = 10,
    edges: list[float] | None = None,
) -> tuple[float, list[float], list[float], list[float]]:
    """Compute Population Stability Index (PSI) using baseline quantile bins.

    Returns:
        (psi_value, bin_edges, ref_proportions, cur_proportions)
    """
    if not ref_vals or not cur_vals:
        return 0.0, [0.0, 1.0], [0.0], [0.0]

    ref_sorted = sorted(ref_vals)
    bin_edges = edges if edges is not None else build_quantile_edges(ref_sorted, n_bins=n_bins)
    ref_counts = _histogram_counts(ref_vals, bin_edges)
    cur_counts = _histogram_counts(cur_vals, bin_edges)

    ref_raw = _normalize_probs(ref_counts, eps=0.0)
    cur_raw = _normalize_probs(cur_counts, eps=0.0)

    # Identical bin distributions must yield exact 0.0 PSI
    if all(abs(a - b) < 1e-15 for a, b in zip(ref_raw, cur_raw, strict=True)):
        return 0.0, bin_edges, ref_raw, cur_raw

    ref_s = _normalize_probs(ref_counts, eps=_EPS)
    cur_s = _normalize_probs(cur_counts, eps=_EPS)
    psi = sum((q - p) * math.log(q / p) for p, q in zip(ref_s, cur_s, strict=True))
    return max(0.0, psi), bin_edges, ref_raw, cur_raw


def ks_2sample(ref_vals: list[float], cur_vals: list[float]) -> tuple[float, float]:
    """Compute exact 2-sample Kolmogorov-Smirnov statistic D and asymptotic p-value.

    Uses Stephens' effective-sample-size correction and the Kolmogorov series.
    """
    n1 = len(ref_vals)
    n2 = len(cur_vals)
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0

    s1 = sorted(ref_vals)
    s2 = sorted(cur_vals)

    i = 0
    j = 0
    max_d = 0.0
    while i < n1 and j < n2:
        v1 = s1[i]
        v2 = s2[j]
        if v1 <= v2:
            while i < n1 and s1[i] == v1:
                i += 1
        if v2 <= v1:
            while j < n2 and s2[j] == v2:
                j += 1
        d = abs(i / n1 - j / n2)
        if d > max_d:
            max_d = d

    if max_d <= 0.0:
        return 0.0, 1.0

    en = math.sqrt((n1 * n2) / (n1 + n2))
    lam = (en + 0.12 + 0.11 / en) * max_d
    p_value = _kolmogorov_sf(lam)
    return max_d, p_value


def _kolmogorov_sf(lam: float) -> float:
    """Survival function Q_KS(lambda) = P(sup |B(t)| >= lambda)."""
    if lam <= 1e-12:
        return 1.0
    if lam > 4.0:
        return 0.0
    total = 0.0
    fac = 2.0
    term_prev = 0.0
    lam_sq = -2.0 * lam * lam
    for k in range(1, 101):
        term = fac * math.exp(lam_sq * k * k)
        total += term
        if abs(term) <= 1e-12 * abs(term_prev) or abs(term) <= 1e-15:
            return max(0.0, min(1.0, total))
        fac = -fac
        term_prev = term
    return max(0.0, min(1.0, total))


def _summarize(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {
            "count": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "p10": 0.0,
            "p25": 0.0,
            "p50": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "max": 0.0,
        }
    s = sorted(vals)
    mean, std = _mean_and_std(vals)
    return {
        "count": float(len(vals)),
        "mean": mean,
        "std": std,
        "min": s[0],
        "p10": _quantile(s, 0.10),
        "p25": _quantile(s, 0.25),
        "p50": _quantile(s, 0.50),
        "p75": _quantile(s, 0.75),
        "p90": _quantile(s, 0.90),
        "p95": _quantile(s, 0.95),
        "max": s[-1],
    }


def _evaluate_numeric_severity(
    psi: float,
    ks_stat: float,
    ks_pvalue: float,
    js_div: float,
    missing_delta: float,
    thr: ThresholdConfig,
) -> tuple[Severity, list[str]]:
    reasons: list[str] = []
    severity = Severity.OK

    if psi >= thr.psi_critical:
        severity = Severity.max_of(severity, Severity.CRITICAL)
        reasons.append(f"PSI {psi:.3f} >= {thr.psi_critical:.2f}")
    elif psi >= thr.psi_warn:
        severity = Severity.max_of(severity, Severity.WARN)
        reasons.append(f"PSI {psi:.3f} >= {thr.psi_warn:.2f}")

    if ks_stat >= thr.ks_critical and ks_pvalue <= thr.ks_pvalue_critical:
        severity = Severity.max_of(severity, Severity.CRITICAL)
        reasons.append(f"KS {ks_stat:.3f} (p={ks_pvalue:.2g})")
    elif ks_stat >= thr.ks_warn and ks_pvalue <= thr.ks_pvalue_warn:
        severity = Severity.max_of(severity, Severity.WARN)
        reasons.append(f"KS {ks_stat:.3f} (p={ks_pvalue:.2g})")

    if js_div >= thr.js_critical:
        severity = Severity.max_of(severity, Severity.CRITICAL)
        reasons.append(f"JS {js_div:.3f} >= {thr.js_critical:.2f}")
    elif js_div >= thr.js_warn:
        severity = Severity.max_of(severity, Severity.WARN)
        reasons.append(f"JS {js_div:.3f} >= {thr.js_warn:.2f}")

    abs_miss = abs(missing_delta)
    if abs_miss >= thr.missing_delta_critical:
        severity = Severity.max_of(severity, Severity.CRITICAL)
        reasons.append(f"Missing delta {missing_delta:+.1%}")
    elif abs_miss >= thr.missing_delta_warn:
        severity = Severity.max_of(severity, Severity.WARN)
        reasons.append(f"Missing delta {missing_delta:+.1%}")

    return severity, reasons


def compute_numeric_drift(
    feature: str,
    ref_vals: list[float],
    cur_vals: list[float],
    *,
    ref_missing_rate: float = 0.0,
    cur_missing_rate: float = 0.0,
    thresholds: ThresholdConfig | None = None,
) -> dict[str, Any]:
    """Compute complete numeric drift diagnostics for a single feature."""
    thr = (thresholds or ThresholdConfig()).for_feature(feature)
    psi, edges, ref_probs, cur_probs = population_stability_index(
        ref_vals, cur_vals, n_bins=thr.n_bins
    )
    ks_stat, ks_pvalue = ks_2sample(ref_vals, cur_vals)
    js_div = jensen_shannon_divergence(ref_probs, cur_probs)

    ref_stats = _summarize(ref_vals)
    cur_stats = _summarize(cur_vals)
    mean_shift = cur_stats["mean"] - ref_stats["mean"]
    std_shift = cur_stats["std"] - ref_stats["std"]
    mean_shift_pct = (
        (mean_shift / abs(ref_stats["mean"])) * 100.0 if abs(ref_stats["mean"]) > 1e-12 else 0.0
    )
    quantile_shifts = {
        q: round(cur_stats[q] - ref_stats[q], 6) for q in ("p10", "p25", "p50", "p75", "p90", "p95")
    }
    missing_delta = cur_missing_rate - ref_missing_rate

    severity, reasons = _evaluate_numeric_severity(
        psi, ks_stat, ks_pvalue, js_div, missing_delta, thr
    )

    bins: list[dict[str, Any]] = []
    for idx in range(len(ref_probs)):
        bins.append(
            {
                "label": f"[{edges[idx]:.4g}, {edges[idx + 1]:.4g}]",
                "lo": round(edges[idx], 6),
                "hi": round(edges[idx + 1], 6),
                "ref_pct": round(ref_probs[idx], 6),
                "cur_pct": round(cur_probs[idx], 6),
            }
        )

    return {
        "feature": feature,
        "type": "numeric",
        "severity": severity.value,
        "reasons": reasons,
        "psi": round(psi, 6),
        "ks_stat": round(ks_stat, 6),
        "ks_pvalue": round(ks_pvalue, 8),
        "js_divergence": round(js_div, 6),
        "primary_score": round(psi, 6),
        "primary_metric": "PSI",
        "missing_ref": round(ref_missing_rate, 6),
        "missing_cur": round(cur_missing_rate, 6),
        "missing_delta": round(missing_delta, 6),
        "mean_shift": round(mean_shift, 6),
        "mean_shift_pct": round(mean_shift_pct, 3),
        "std_shift": round(std_shift, 6),
        "quantile_shifts": quantile_shifts,
        "ref_stats": {k: round(v, 6) for k, v in ref_stats.items()},
        "cur_stats": {k: round(v, 6) for k, v in cur_stats.items()},
        "histogram": bins,
    }
