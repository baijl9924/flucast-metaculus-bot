"""Tests for exact distributions, weighted quantiles, and proper scoring rules."""

import math

import numpy as np
import pytest

from flucast.stats import (
    FLUSIGHT_QUANTILES,
    betainc,
    crps_from_samples,
    log_score_from_samples,
    norm_cdf,
    paired_block_bootstrap,
    student_t_cdf,
    student_t_pdf,
    weighted_interval_score,
    weighted_quantile,
)


def test_norm_cdf_known_values():
    assert norm_cdf(0.0) == pytest.approx(0.5, abs=1e-12)
    assert norm_cdf(1.95996398454) == pytest.approx(0.975, abs=1e-6)
    assert norm_cdf(-1.95996398454) == pytest.approx(0.025, abs=1e-6)


def test_student_t_exact_closed_forms():
    # df=1 is Cauchy: CDF(x) = 0.5 + atan(x) / pi
    for x in (-3.0, -1.0, 0.0, 0.5, 2.5):
        expected = 0.5 + math.atan(x) / math.pi
        assert student_t_cdf(x, df=1.0) == pytest.approx(expected, abs=1e-9)
    # df=2 closed form: 0.5 + x / (2 * sqrt(x^2 + 2))
    for x in (-2.0, 1.0, 4.0):
        expected = 0.5 + x / (2.0 * math.sqrt(x * x + 2.0))
        assert student_t_cdf(x, df=2.0) == pytest.approx(expected, abs=1e-9)
    # Large df converges to Normal
    assert student_t_cdf(1.5, df=math.inf) == pytest.approx(norm_cdf(1.5), abs=1e-12)
    assert student_t_pdf(0.0, df=1.0) == pytest.approx(1.0 / math.pi, abs=1e-9)


def test_betainc_symmetry():
    assert betainc(2.0, 3.0, 0.0) == 0.0
    assert betainc(2.0, 3.0, 1.0) == 1.0
    assert betainc(2.0, 3.0, 0.4) == pytest.approx(1.0 - betainc(3.0, 2.0, 0.6), abs=1e-9)


def test_weighted_quantile_and_proper_scoring():
    q = weighted_quantile([1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0], [0.25, 0.5, 0.75])
    assert q[1] == pytest.approx(2.5, abs=1e-9)

    rng = np.random.default_rng(7)
    good = rng.normal(5.0, 1.0, size=2000)
    bad = rng.normal(9.0, 1.0, size=2000)
    assert crps_from_samples(good, 5.0) < crps_from_samples(bad, 5.0)
    assert log_score_from_samples(good, 5.0) > log_score_from_samples(bad, 5.0)

    wis_good = weighted_interval_score(np.quantile(good, FLUSIGHT_QUANTILES), FLUSIGHT_QUANTILES, 5.0)
    wis_bad = weighted_interval_score(np.quantile(bad, FLUSIGHT_QUANTILES), FLUSIGHT_QUANTILES, 5.0)
    assert wis_good < wis_bad


def test_paired_bootstrap_detects_improvement():
    diffs = np.full(100, -0.5) + np.random.default_rng(0).normal(0, 0.1, 100)
    res = paired_block_bootstrap(diffs, n_boot=500, seed=1)
    assert res["mean_diff"] < -0.4
    assert res["ci_high"] < 0.0
    assert res["p_value"] == 0.0
