"""Specialized calibrated models for non-hospitalization FluCasting 2026/27 questions."""

from __future__ import annotations

import math

import numpy as np

from flucast.cdf import QuestionScaling, cdf_from_samples
from flucast.data.fluview import FluViewReport, ILINetPoint
from flucast.models.ensemble import TrajectoryForecast
from flucast.stats import student_t_cdf

# Official CDC Adjusted Overall Flu Vaccine Effectiveness (%) 2004-05 through 2025-26
# Source: CDC Seasonal Flu Vaccine Effectiveness Studies (median ~42%, range 10%-60%, 2025-26=36%)
HISTORICAL_CDC_VE_ALL: tuple[float, ...] = (
    10.0, 21.0, 52.0, 37.0, 41.0, 56.0, 60.0, 47.0, 49.0, 52.0, 19.0,
    48.0, 40.0, 38.0, 29.0, 39.0, 36.0, 30.0, 42.0, 42.0, 36.0,
)
# Subset of H1N1-predominant seasons (typically higher VE than H3N2-drift seasons: ~45%-55%)
HISTORICAL_CDC_VE_H1N1_DOM: tuple[float, ...] = (56.0, 52.0, 49.0, 39.0, 42.0, 48.0)

# Official CDC FluVaxView final seasonal coverage (%) from 2019-20 to 2025-26
FLUVAXVIEW_PED_HISTORY: tuple[float, ...] = (63.7, 58.6, 57.8, 57.4, 55.4, 50.2, 51.4)
FLUVAXVIEW_ADULT_HISTORY: tuple[float, ...] = (48.4, 50.2, 49.4, 46.9, 44.9, 41.9, 41.6)


def forecast_h1n1_share_cdf(
    scaling: QuestionScaling,
    fluview: FluViewReport | None,
    seed: int = 45130,
    n_samples: int = 6000,
) -> tuple[list[float], dict[str, float | int | str]]:
    """Forecast final-season A(H1N1)pdm09 % share of subtyped Influenza A (QID 45130).

    Models total subtyped Influenza A as:
      N_total = N_obs + N_rem
    where early-season counts come from live CDC FluView cumulative subtyping, and
    remaining-season share p_rem is a mixture:
      - No major H3N2 wave replacement (~72% probability): Beta posterior centered near
        observed share with mild overdispersion.
      - Late-season H3N2 emergence/replacement wave (~28% probability): draws from a
        moderate-to-large H3N2 share mixture (15%-60% of remaining A specimens).
    """
    rng = np.random.default_rng(seed)
    if fluview and fluview.cumulative_h1n1 is not None and fluview.cumulative_h3n2 is not None:
        h1 = fluview.cumulative_h1n1
        h3 = fluview.cumulative_h3n2
        n_obs = max(1, h1 + h3)
        wk = fluview.week
        source_note = f"CDC FluView {fluview.year}-W{wk:02d} ({h1:,} H1N1 / {h3:,} H3N2)"
    else:
        # Neutral historical prior when FluView HTML is unavailable
        h1, h3, n_obs, wk = 50, 50, 100, 40
        source_note = "Historical neutral prior (live FluView unavailable)"

    # Remaining season fraction based on cumulative epiweek progression (season runs W40..W18 ~31 weeks)
    weeks_elapsed = (wk - 40) if wk >= 40 else (wk + 12)
    weeks_elapsed = max(1, min(weeks_elapsed, 30))
    frac_complete = float(np.clip(0.08 + 0.85 * (weeks_elapsed / 22.0) ** 1.25, 0.10, 0.96))
    expected_rem_mult = (1.0 - frac_complete) / frac_complete

    # Mildly informative Beta prior to prevent extreme 0%/100% degeneracy
    obs_share = (h1 + 1.0) / (n_obs + 2.0)
    # Overdispersed Beta posterior on continued dominant-strain share
    kappa = min(max(n_obs * 0.02, 12.0), 60.0)
    p_cont = rng.beta(kappa * obs_share + 0.5, kappa * (1.0 - obs_share) + 0.5, size=n_samples)

    # Late-season H3N2 replacement hazard scales down as season nears May and as dominance grows
    base_switch_prob = 0.22 * max(0.05, 1.0 - frac_complete)
    if obs_share > 0.95 and weeks_elapsed >= 8:
        base_switch_prob *= 0.80
    has_switch = rng.random(n_samples) < base_switch_prob
    # Even during a late H3N2 resurgence, H1N1 typically retains substantial cumulative share
    p_switch = rng.beta(3.5, 2.5, size=n_samples) * obs_share
    p_rem = np.where(has_switch, p_switch, p_cont)

    # Remaining volume uncertainty (log-normal around expected multiplier)
    rem_mult = expected_rem_mult * np.exp(rng.normal(0.0, 0.35, size=n_samples))
    rem_weight = rem_mult / (1.0 + rem_mult)
    final_pct = 100.0 * ((1.0 - rem_weight) * (h1 / n_obs) + rem_weight * p_rem)
    final_pct = np.clip(final_pct, 0.0, 100.0)

    cdf = cdf_from_samples(final_pct, scaling)
    meta: dict[str, float | int | str] = {
        "source": source_note,
        "observed_h1n1": h1,
        "observed_h3n2": h3,
        "observed_pct": round(100.0 * h1 / n_obs, 2),
        "est_fraction_complete": round(frac_complete, 3),
        "late_switch_prob": round(base_switch_prob, 3),
        "median_pct": round(float(np.median(final_pct)), 2),
        "q10_pct": round(float(np.percentile(final_pct, 10)), 2),
        "q90_pct": round(float(np.percentile(final_pct, 90)), 2),
    }
    return cdf, meta


def forecast_severity_mc(
    options: list[str],
    us_traj: TrajectoryForecast,
    fluview: FluViewReport | None = None,
    ilinet: list[ILINetPoint] | None = None,
) -> tuple[dict[str, float], dict[str, float | str]]:
    """Forecast CDC In-Season Flu Severity Assessment (QID 45113).

    Maps our simulated US peak weekly hospital admission rate (per 100k) onto
    ordered CDC severity thresholds calibrated against recent seasons:
      - 2022-23 peak 7.94/100k -> Moderate
      - 2023-24 peak 6.42/100k -> Moderate
      - 2024-25 peak 16.45/100k -> High (borderline Very High; CDC final High overall)
      - 2025-26 peak 12.60/100k -> High (moderate-high overall)
    Adds threshold uncertainty (logistic noise) to reflect ILI & mortality components.
    """
    peaks = us_traj.peak_rates
    # Add uncertainty for the other 2 CDC severity pillars (ILI visits + flu deaths)
    rng = np.random.default_rng(45113)
    noise = rng.normal(0.0, 0.16, size=peaks.size)
    eff_peak = peaks * np.exp(noise)

    # Calibrated thresholds (per 100k peak weekly rate) from historical CDC intensity thresholds
    p_low = float(np.mean(eff_peak < 5.6))
    p_mod = float(np.mean((eff_peak >= 5.6) & (eff_peak < 10.8)))
    p_high = float(np.mean((eff_peak >= 10.8) & (eff_peak < 18.5)))
    p_vhigh = float(np.mean(eff_peak >= 18.5))

    # Mild Bayesian anchor if CDC preliminary severity is already published & season is past early Dec
    prelim = fluview.preliminary_severity_overall if fluview else None
    if prelim == "high":
        p_low *= 0.25
        p_high += 0.08
    elif prelim == "very high":
        p_low *= 0.10
        p_vhigh += 0.12

    # Mild bump from high national wILI (>= 5.0%)
    latest_wili = ilinet[-1].wili if ilinet else None
    if latest_wili is not None and latest_wili >= 6.0:
        p_mod *= 0.85
        p_high += 0.07

    # Normalize and enforce clean Metaculus probability bounds [0.005, 0.99]
    raw_map = {
        "very high": max(p_vhigh, 0.008),
        "high": max(p_high, 0.02),
        "moderate": max(p_mod, 0.02),
        "low": max(p_low, 0.008),
    }
    probs: dict[str, float] = {}
    for opt in options:
        low_opt = opt.lower()
        if "very high" in low_opt:
            probs[opt] = raw_map["very high"]
        elif "high" in low_opt:
            probs[opt] = raw_map["high"]
        elif "moderate" in low_opt:
            probs[opt] = raw_map["moderate"]
        elif "low" in low_opt:
            probs[opt] = raw_map["low"]
        else:
            probs[opt] = 0.05

    s = sum(probs.values())
    probs = {k: round(v / s, 4) for k, v in probs.items()}
    # Fix rounding residual on largest option
    max_k = max(probs, key=lambda k: probs[k])
    probs[max_k] = round(probs[max_k] + (1.0 - sum(probs.values())), 4)

    meta: dict[str, float | str] = {
        "us_peak_median": round(float(np.median(peaks)), 2),
        "us_peak_q90": round(float(np.percentile(peaks, 90)), 2),
        "prelim_severity": prelim or "unavailable",
        "latest_wili": round(latest_wili, 2) if latest_wili is not None else -1.0,
    }
    return probs, meta


def forecast_vaccine_effectiveness_cdf(
    scaling: QuestionScaling,
    fluview: FluViewReport | None = None,
    description: str = "",
) -> tuple[list[float], dict[str, float | str]]:
    """Forecast CDC Adjusted Overall Flu VE (%) (QID 46810).

    Combines historical H1N1-predominant VE distribution (~48% mean) vs overall
    historical VE distribution (~41% mean), penalized when antigenic drift mutations
    (e.g., G155E / subclade mismatch) are reported in circulating A(H1N1)pdm09.
    """
    h1_share = 0.5
    if fluview and fluview.cumulative_h1n1 is not None and fluview.cumulative_h3n2 is not None:
        tot = fluview.cumulative_h1n1 + fluview.cumulative_h3n2
        if tot > 0:
            h1_share = fluview.cumulative_h1n1 / tot

    # Detect documented drift cue in question context or FluView
    drift_mentioned = any(tok in description.lower() for tok in ("g155e", "drift", "mutat", "evade"))
    mu_all = float(np.mean(HISTORICAL_CDC_VE_ALL))
    mu_h1 = float(np.mean(HISTORICAL_CDC_VE_H1N1_DOM))
    mu = h1_share * mu_h1 + (1.0 - h1_share) * mu_all
    if drift_mentioned:
        # Partial immune-evasion drift typically reduces VE by ~5-10 percentage points
        mu -= 7.5
    # Heavy-tailed Student-t uncertainty matching historical inter-season VE variance
    scale = 9.5
    df = 7.0

    from flucast.cdf import cdf_from_callable

    cdf = cdf_from_callable(lambda x: student_t_cdf(x, df=df, loc=mu, scale=scale), scaling)
    meta: dict[str, float | str] = {
        "loc_ve_pct": round(mu, 1),
        "scale_ve_pct": scale,
        "h1n1_share_prior": round(h1_share, 3),
        "drift_adjustment": "yes (-7.5 pp)" if drift_mentioned else "no",
    }
    return cdf, meta


def forecast_vaccine_coverage_cdf(
    scaling: QuestionScaling,
    age_label: str,
) -> tuple[list[float], dict[str, float | str]]:
    """Forecast CDC FluVaxView seasonal coverage (%) via damped AR(1) change model."""
    is_ped = "17" in age_label or "6 month" in age_label.lower() or "child" in age_label.lower()
    hist = np.array(FLUVAXVIEW_PED_HISTORY if is_ped else FLUVAXVIEW_ADULT_HISTORY, dtype=float)
    diffs = np.diff(hist)
    # Damped post-pandemic drift (recent 3 deltas weighted slightly higher, shrunk to 0)
    recent_drift = float(0.45 * np.mean(diffs[-3:]) + 0.55 * 0.0)
    # Mild upward pressure only if previous season ticked up (ped 2025-26 +1.2 pp)
    loc = float(hist[-1] + np.clip(recent_drift, -1.2, 0.8))
    sigma = float(max(np.std(diffs, ddof=1), 1.8))

    from flucast.cdf import cdf_from_callable

    cdf = cdf_from_callable(lambda x: student_t_cdf(x, df=6.0, loc=loc, scale=sigma), scaling)
    meta: dict[str, float | str] = {
        "cohort": "6m-17y" if is_ped else "18+",
        "last_season_pct": float(hist[-1]),
        "loc_pct": round(loc, 2),
        "scale_pct": round(sigma, 2),
    }
    return cdf, meta
