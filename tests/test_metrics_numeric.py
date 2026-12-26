"""Mathematical correctness tests for numeric drift metrics."""

from __future__ import annotations

import math
import random

from driftwatch.config import Severity, ThresholdConfig
from driftwatch.metrics.numeric import (
    compute_numeric_drift,
    jensen_shannon_divergence,
    ks_2sample,
    population_stability_index,
)


def _sample_gauss(n: int, mu: float, sigma: float, seed: int) -> list[float]:
    rng = random.Random(seed)
    return [rng.gauss(mu, sigma) for _ in range(n)]


def test_identical_numeric_distributions_yield_zero_drift() -> None:
    vals = _sample_gauss(500, 100.0, 15.0, seed=1)
    psi, _, ref_p, cur_p = population_stability_index(vals, list(vals))
    ks_stat, ks_p = ks_2sample(vals, list(vals))
    js = jensen_shannon_divergence(ref_p, cur_p)

    assert psi == 0.0
    assert ks_stat == 0.0
    assert ks_p == 1.0
    assert js == 0.0

    report = compute_numeric_drift("score", vals, list(vals))
    assert report["severity"] == Severity.OK.value
    assert report["psi"] == 0.0
    assert report["ks_stat"] == 0.0
    assert report["mean_shift"] == 0.0
    assert report["std_shift"] == 0.0
    assert all(v == 0.0 for v in report["quantile_shifts"].values())


def test_same_distribution_different_seeds_is_ok() -> None:
    ref = _sample_gauss(1000, 50.0, 10.0, seed=101)
    cur = _sample_gauss(1000, 50.0, 10.0, seed=202)
    report = compute_numeric_drift("age", ref, cur)

    assert report["psi"] < 0.05
    assert report["ks_stat"] < 0.08
    assert report["ks_pvalue"] > 0.05
    assert report["js_divergence"] < 0.02
    assert report["severity"] == Severity.OK.value


def test_kolmogorov_survival_critical_values() -> None:
    from driftwatch.metrics.numeric import _kolmogorov_sf

    assert math.isclose(_kolmogorov_sf(1.358), 0.05, abs_tol=1e-3)
    assert math.isclose(_kolmogorov_sf(1.628), 0.01, abs_tol=1e-3)
    assert _kolmogorov_sf(0.0) == 1.0


def test_heavily_shifted_distribution_is_critical() -> None:
    ref = _sample_gauss(800, 710.0, 45.0, seed=3)
    cur = _sample_gauss(800, 610.0, 55.0, seed=4)
    report = compute_numeric_drift("credit_score", ref, cur)

    assert report["severity"] == Severity.CRITICAL.value
    assert report["psi"] > 0.5
    assert report["ks_stat"] > 0.5
    assert report["ks_pvalue"] < 1e-10
    assert report["js_divergence"] > 0.2
    assert report["mean_shift"] < -80.0


def test_disjoint_distributions_ks_is_one_and_js_is_one() -> None:
    ref = [float(x) for x in range(0, 100)]
    cur = [float(x) for x in range(200, 300)]
    ks_stat, ks_p = ks_2sample(ref, cur)
    assert math.isclose(ks_stat, 1.0, abs_tol=1e-12)
    assert ks_p < 1e-10

    js = jensen_shannon_divergence([1.0, 0.0], [0.0, 1.0])
    assert math.isclose(js, 1.0, abs_tol=1e-12)


def test_js_symmetry_and_bounds() -> None:
    p = [0.1, 0.2, 0.3, 0.4]
    q = [0.4, 0.1, 0.2, 0.3]
    js_pq = jensen_shannon_divergence(p, q)
    js_qp = jensen_shannon_divergence(q, p)
    assert math.isclose(js_pq, js_qp, abs_tol=1e-12)
    assert 0.0 <= js_pq <= 1.0


def test_constant_feature_edge_case() -> None:
    ref = [5.0] * 100
    cur = [5.0] * 100
    report = compute_numeric_drift("const_col", ref, cur)
    assert report["psi"] == 0.0
    assert report["ks_stat"] == 0.0
    assert report["severity"] == Severity.OK.value


def test_per_feature_threshold_override() -> None:
    ref = _sample_gauss(600, 0.0, 1.0, seed=11)
    cur = _sample_gauss(600, 0.35, 1.0, seed=12)
    strict = ThresholdConfig(
        feature_overrides={"tight_feat": {"psi_warn": 0.02, "psi_critical": 0.05}}
    )
    rep = compute_numeric_drift("tight_feat", ref, cur, thresholds=strict)
    assert rep["severity"] == Severity.CRITICAL.value


def test_missing_rate_spike_triggers_critical() -> None:
    vals = _sample_gauss(400, 10.0, 2.0, seed=7)
    rep = compute_numeric_drift(
        "income", vals, list(vals), ref_missing_rate=0.01, cur_missing_rate=0.18
    )
    assert rep["severity"] == Severity.CRITICAL.value
    assert math.isclose(rep["missing_delta"], 0.17, abs_tol=1e-6)
