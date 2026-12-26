"""Expanding-window historical backtest regression test on bundled real FluSight data."""

from pathlib import Path

from flucast.backtest import run_expanding_backtest
from flucast.data.flusight import load_hospital_admissions

FIXTURE = Path(__file__).parent / "fixtures" / "flusight_target.csv"


def test_ensemble_beats_baselines_out_of_sample():
    data = load_hospital_admissions(local_path=FIXTURE)
    summary = run_expanding_backtest(
        data,
        eval_seasons=("2024-2025", "2025-2026"),
        locations=("US", "51"),
        horizons=(1, 2, 3, 4),
        n_samples=600,
    )
    ens = summary.metrics["ensemble"]
    pers = summary.metrics["persistence"]
    seas = summary.metrics["seasonal"]

    assert summary.n_forecasts >= 250
    assert ens["crps"] < pers["crps"]
    assert ens["wis"] < pers["wis"]
    assert ens["log_score"] > pers["log_score"]
    assert ens["crps"] < seas["crps"]
    assert ens["wis"] < seas["wis"]
    assert summary.vs_persistence["crps"]["p_value"] < 0.05
    assert summary.vs_seasonal["crps"]["p_value"] < 0.05
    # Verify non-degenerate calibration around nominal intervals
    assert 0.40 <= ens["cov50"] <= 0.72
    assert 0.70 <= ens["cov80"] <= 0.96
    assert 0.82 <= ens["cov90"] <= 0.995
