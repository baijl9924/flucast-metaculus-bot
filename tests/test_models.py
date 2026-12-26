"""Tests for ensemble invariants, zero-lookahead guard, NHSN lag factor, and FluView parser."""

from datetime import date
from pathlib import Path

import numpy as np

from flucast.cdf import QuestionScaling, validate_metaculus_cdf
from flucast.data.flusight import load_hospital_admissions
from flucast.data.fluview import parse_fluview_html
from flucast.data.nhsn import NHSNWeekRecord, estimate_reporting_completeness_factor
from flucast.models.ensemble import forecast_trajectory
from flucast.models.subquestions import (
    forecast_h1n1_share_cdf,
    forecast_severity_mc,
    forecast_vaccine_coverage_cdf,
    forecast_vaccine_effectiveness_cdf,
)

FIXTURE = Path(__file__).parent / "fixtures" / "flusight_target.csv"


def test_zero_lookahead_and_peak_monotonicity():
    data = load_hospital_admissions(local_path=FIXTURE)
    origin = date(2025, 12, 20)
    fc1 = forecast_trajectory(data, "US", origin, n_samples=600, seed=42)

    # Truncate dataset strictly to <= origin and confirm IDENTICAL output!
    truncated = {
        loc: [o for o in obs if o.obs_date <= origin]
        for loc, obs in data.items()
    }
    truncated = {k: v for k, v in truncated.items() if v}
    fc2 = forecast_trajectory(truncated, "US", origin, n_samples=600, seed=42)

    assert np.allclose(fc1.future_paths, fc2.future_paths)
    assert np.allclose(fc1.peak_rates, fc2.peak_rates)
    # Peak can never be lower than season-to-date peak
    assert float(np.min(fc1.peak_rates)) >= fc1.season_to_date_peak - 1e-12


def test_state_national_shrinkage_applies_for_virginia():
    data = load_hospital_admissions(local_path=FIXTURE)
    fc_va = forecast_trajectory(data, "51", date(2026, 12, 19), n_samples=400, seed=7)
    assert fc_va.component_weights["state_national_shrinkage"] > 0.0
    assert fc_va.future_paths.shape[0] == 400


def test_reporting_completeness_factor():
    recs = [
        NHSNWeekRecord(date(2026, 11, 7), "USA", 10000, 3.0, 88.0),
        NHSNWeekRecord(date(2026, 11, 14), "USA", 12000, 3.6, 87.5),
        NHSNWeekRecord(date(2026, 11, 21), "USA", 15000, 4.5, 87.0),
        NHSNWeekRecord(date(2026, 12, 12), "USA", 20509, 6.08, 80.11),
    ]
    mult, extra = estimate_reporting_completeness_factor(recs, target_date=date(2026, 12, 12))
    assert 1.02 <= mult <= 1.08
    assert extra > 0.03


def test_parse_fluview_html_and_subquestions():
    sample_html = """
    <html><body>
    Results of tests from Public Health Laboratories
    <table>
      <tr><td>Subtyping performed</td><td>744 (74.7%)</td><td>14,313 (88.3%)</td></tr>
      <tr><td>(H1N1)pdm09</td><td>744 (100%)</td><td>14,174 (99.1%)</td></tr>
      <tr><td>H3N2</td><td>0 (0%)</td><td>133 (0.9%)</td></tr>
      <tr><td>Influenza B</td><td>38 (3.7%)</td><td>303 (1.8%)</td></tr>
    </table>
    <p>The preliminary in-season severity assessment has classified the severity of influenza activity
    at this point in the season as low overall. For older adults (&ge; 65 years) is classified as moderate.</p>
    </body></html>
    """
    rep = parse_fluview_html(sample_html, 2026, 49, "https://example.com/w49")
    assert rep.cumulative_h1n1 == 14174
    assert rep.cumulative_h3n2 == 133
    assert rep.cumulative_b == 303
    assert rep.preliminary_severity_overall == "low"
    assert rep.preliminary_severity_older_adults == "moderate"

    sc_h1 = QuestionScaling(0.0, 100.0, False, False, 201)
    cdf_h1, meta_h1 = forecast_h1n1_share_cdf(sc_h1, rep, n_samples=1000)
    validate_metaculus_cdf(cdf_h1, sc_h1)
    assert meta_h1["median_pct"] > 70.0

    sc_ve = QuestionScaling(19.5, 60.5, True, True, 42)
    cdf_ve, _ = forecast_vaccine_effectiveness_cdf(sc_ve, rep, description="G155E drift mutation")
    validate_metaculus_cdf(cdf_ve, sc_ve)

    sc_cov = QuestionScaling(44.95, 60.05, True, True, 152)
    cdf_cov, _ = forecast_vaccine_coverage_cdf(sc_cov, "6 Months - 17 Years")
    validate_metaculus_cdf(cdf_cov, sc_cov)

    data = load_hospital_admissions(local_path=FIXTURE)
    traj = forecast_trajectory(data, "US", date(2026, 12, 19), n_samples=500, seed=11)
    probs, _ = forecast_severity_mc(
        ["Very High (or higher)", "High", "Moderate", "Low (or lower)"],
        traj,
        fluview=rep,
    )
    assert sum(probs.values()) == np.round(1.0, 4)
    assert all(0.0 < v < 1.0 for v in probs.values())
