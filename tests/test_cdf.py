"""Strict Metaculus API CDF compliance tests across numeric, discrete, date, and log axes."""

import numpy as np
import pytest

from flucast.cdf import (
    QuestionScaling,
    cdf_from_callable,
    cdf_from_samples,
    cdf_quantiles,
    format_axis_value,
    max_pmf_step,
    standardize_cdf,
    validate_metaculus_cdf,
)
from flucast.stats import norm_cdf


def test_numeric_201_closed_bounds():
    sc = QuestionScaling(range_min=0.0, range_max=100.0, open_lower_bound=False, open_upper_bound=False, cdf_size=201)
    cdf = cdf_from_callable(lambda x: norm_cdf((x - 85.0) / 8.0), sc)
    assert len(cdf) == 201
    assert cdf[0] == 0.0
    assert cdf[-1] == 1.0
    validate_metaculus_cdf(cdf, sc)


def test_discrete_inbound_42_and_182_open_bounds():
    for inbound in (41, 151, 181):
        sc = QuestionScaling(
            range_min=3.95,
            range_max=22.05,
            open_lower_bound=True,
            open_upper_bound=True,
            cdf_size=inbound + 1,
        )
        rng = np.random.default_rng(inbound)
        samples = rng.normal(11.0, 3.0, size=3000)
        cdf = cdf_from_samples(samples, sc)
        assert len(cdf) == inbound + 1
        assert cdf[0] >= 0.001
        assert cdf[-1] <= 0.999
        validate_metaculus_cdf(cdf, sc)


def test_date_201_open_bounds_formatting():
    sc = QuestionScaling(
        range_min=1794355200.0,
        range_max=1809471600.0,
        open_lower_bound=True,
        open_upper_bound=True,
        cdf_size=201,
        is_date=True,
    )
    samples = np.random.default_rng(3).normal(1799000000.0, 14 * 86400.0, size=2000)
    cdf = cdf_from_samples(samples, sc)
    validate_metaculus_cdf(cdf, sc)
    qs = cdf_quantiles(cdf, sc)
    assert format_axis_value(qs[0.5], sc).startswith("202")


def test_log_scaled_axis():
    sc = QuestionScaling(
        range_min=1.0,
        range_max=100.0,
        open_lower_bound=True,
        open_upper_bound=True,
        cdf_size=201,
        zero_point=0.0,
    )
    xs = sc.x_axis()
    assert xs[0] == pytest.approx(1.0)
    assert xs[-1] == pytest.approx(100.0)
    assert xs[100] == pytest.approx(10.0, rel=1e-6)  # geometric midpoint!
    cdf = cdf_from_callable(lambda x: norm_cdf((np.log(x) - np.log(10.0)) / 0.7), sc)
    validate_metaculus_cdf(cdf, sc)


def test_dirac_spike_capped_safely():
    sc = QuestionScaling(range_min=0.0, range_max=100.0, open_lower_bound=False, open_upper_bound=False, cdf_size=201)
    samples = np.full(1000, 99.0)
    cdf = cdf_from_samples(samples, sc)
    validate_metaculus_cdf(cdf, sc)
    steps = np.diff(cdf)
    assert float(steps.max()) <= max_pmf_step(201, include_wiggle_room=False) + 1e-9
    assert float(steps.min()) >= 5e-5 - 1e-9


def test_out_of_bounds_mass_degenerate_fallback():
    raw = [1.0] * 201  # all mass below lower bound
    cdf = standardize_cdf(raw, open_lower_bound=False, open_upper_bound=False)
    sc = QuestionScaling(0.0, 1.0, False, False, 201)
    validate_metaculus_cdf(cdf, sc)
