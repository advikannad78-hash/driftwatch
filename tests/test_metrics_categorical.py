"""Mathematical correctness tests for categorical drift metrics."""

from __future__ import annotations

import math

from driftwatch.config import Severity
from driftwatch.metrics.categorical import (
    chi2_2sample,
    chi2_sf,
    compute_categorical_drift,
    total_variation_distance,
)


def test_chi2_sf_known_analytical_values() -> None:
    # df=2: P(X >= x) = exp(-x/2) exact!
    for x in (0.5, 2.0, 4.60517, 9.21034):
        expected = math.exp(-x / 2.0)
        assert math.isclose(chi2_sf(x, 2), expected, rel_tol=1e-5)
    # df=1: chi2=3.8414588 -> p ~ 0.05
    assert math.isclose(chi2_sf(3.8414588, 1), 0.05, abs_tol=1e-4)
    # df=3: chi2=11.3449 -> p ~ 0.01
    assert math.isclose(chi2_sf(11.3449, 3), 0.01, abs_tol=1e-3)


def test_identical_categorical_yields_zero_drift() -> None:
    vals = ["web"] * 120 + ["mobile"] * 80 + ["branch"] * 50
    rep = compute_categorical_drift("channel", vals, list(vals))

    assert rep["tvd"] == 0.0
    assert rep["chi2_stat"] == 0.0
    assert rep["chi2_pvalue"] == 1.0
    assert rep["js_divergence"] == 0.0
    assert rep["unseen_categories"] == []
    assert rep["severity"] == Severity.OK.value


def test_disjoint_categorical_tvd_is_one() -> None:
    tvd = total_variation_distance({"a": 0.6, "b": 0.4}, {"c": 0.3, "d": 0.7})
    assert math.isclose(tvd, 1.0, abs_tol=1e-12)


def test_unseen_categories_and_heavy_shift_are_critical() -> None:
    ref = ["debt"] * 150 + ["home"] * 100 + ["auto"] * 50
    cur = ["debt"] * 60 + ["crypto_bridge"] * 140 + ["bnpl_refi"] * 100
    rep = compute_categorical_drift("loan_purpose", ref, cur)

    assert rep["severity"] == Severity.CRITICAL.value
    assert rep["tvd"] > 0.7
    assert rep["chi2_pvalue"] < 1e-20
    assert set(rep["unseen_categories"]) == {"bnpl_refi", "crypto_bridge"}
    assert rep["unseen_count"] == 240
    assert math.isclose(rep["unseen_share"], 0.8, abs_tol=1e-6)


def test_chi2_2sample_handles_identical_counts() -> None:
    counts = {"a": 40, "b": 35, "c": 25}
    chi2, pval, df = chi2_2sample(counts, dict(counts))
    assert chi2 == 0.0
    assert pval == 1.0
    assert df == 2
