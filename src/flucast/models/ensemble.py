"""Calibrated probabilistic epidemiological ensemble for influenza hospital admissions.

Combines three complementary components using strictly prior-season data (zero lookahead):
1. Seasonal trajectory analogues across jurisdictions (weighted by log-growth slope,
   log-level, epiweek offset, and same-jurisdiction match).
2. Log-scale damped-trend state-space model with Student-t innovations (heavy tails),
   empirical seasonal mean-drift reversion, reporting-completeness uncertainty adjustment,
   optional leading ED-visit growth signal, and a calibrated late-season second-wave hazard.
3. Hierarchical national-state shrinkage for state-level targets (e.g. Virginia).

All sample paths simulate weekly hospital admission rates through season end (week 32,
early May), producing jointly coherent distributions for:
- k-week-ahead weekly rates (1-4 weeks ahead for FluSight backtesting),
- season peak weekly rate per 100k (Metaculus post 46502),
- season peak week-ending date (Metaculus post 46509).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from flucast.data.flusight import (
    WeeklyObservation,
    season_label_for_date,
    season_week_index,
)

STABILIZER = 0.25  # per-100k additive stabilizer for log transform near zero
SEASON_END_WEEK_IDX = 32  # ~mid-May (covers Metaculus date range through May 4)


@dataclass(frozen=True)
class SeasonSeries:
    season: str
    location: str
    dates: tuple[date, ...]
    week_indices: np.ndarray  # integer indices aligned to Oct 1 (~EW40)
    rates: np.ndarray  # weekly admissions per 100k


@dataclass(frozen=True)
class TrajectoryForecast:
    location: str
    as_of: date
    season: str
    horizon_dates: list[date]
    # Matrix shape (n_samples, len(horizon_dates)) for future weekly rates
    future_paths: np.ndarray
    # Full-season peak rate per 100k across season-to-date + simulated future
    peak_rates: np.ndarray
    # Full-season peak week-ending Unix timestamps (float seconds UTC)
    peak_timestamps: np.ndarray
    current_rate: float
    season_to_date_peak: float
    season_to_date_peak_date: date
    component_weights: dict[str, float]
    diagnostics: dict[str, float | str]


def build_season_index(
    admissions_by_loc: dict[str, list[WeeklyObservation]],
) -> dict[tuple[str, str], SeasonSeries]:
    """Group WeeklyObservations into (season, location) SeasonSeries objects."""
    buckets: dict[tuple[str, str], list[WeeklyObservation]] = {}
    for loc, obs_list in admissions_by_loc.items():
        for obs in obs_list:
            s = season_label_for_date(obs.obs_date)
            buckets.setdefault((s, loc), []).append(obs)

    out: dict[tuple[str, str], SeasonSeries] = {}
    for key, obs_list in buckets.items():
        obs_list.sort(key=lambda o: o.obs_date)
        season, loc = key
        out[key] = SeasonSeries(
            season=season,
            location=loc,
            dates=tuple(o.obs_date for o in obs_list),
            week_indices=np.array([season_week_index(o.obs_date) for o in obs_list], dtype=int),
            rates=np.array([max(0.0, o.weekly_rate) for o in obs_list], dtype=float),
        )
    return out


def _estimate_prior_dynamics(
    prior_series: list[SeasonSeries],
    target_loc: str,
) -> tuple[dict[int, float], float, float]:
    """Estimate (seasonal_mean_log_growth_by_week, step_sigma, wave_prob) from prior seasons."""
    week_growths: dict[int, list[float]] = {}
    target_resids: list[float] = []
    all_resids: list[float] = []
    second_waves = 0
    eligible_seasons = 0

    for ser in prior_series:
        if len(ser.rates) < 8:
            continue
        log_r = np.log(ser.rates + STABILIZER)
        diffs = np.diff(log_r)
        w_next = ser.week_indices[1:]
        for w, g in zip(w_next, diffs):
            if abs(g) < 2.0:
                week_growths.setdefault(int(w), []).append(float(g))
                all_resids.append(float(g))
                if ser.location == target_loc:
                    target_resids.append(float(g))

        # Measure fraction of completed seasons that had a >=1.25x rebound after an early peak (w <= 16)
        early_mask = (ser.week_indices >= 4) & (ser.week_indices <= 16)
        late_mask = (ser.week_indices >= 17) & (ser.week_indices <= 30)
        if np.any(early_mask) and np.any(late_mask):
            eligible_seasons += 1
            early_peak = float(np.max(ser.rates[early_mask]))
            late_peak = float(np.max(ser.rates[late_mask]))
            # Check if there was a dip between early peak and late peak
            e_idx = int(np.where(early_mask)[0][np.argmax(ser.rates[early_mask])])
            l_idx = int(np.where(late_mask)[0][np.argmax(ser.rates[late_mask])])
            if early_peak >= 2.0 and l_idx > e_idx + 2:
                trough = float(np.min(ser.rates[e_idx : l_idx + 1]))
                if trough < 0.90 * early_peak and late_peak > 1.15 * trough and late_peak >= 0.75 * early_peak:
                    second_waves += 1

    mean_by_week: dict[int, float] = {}
    for w, vals in week_growths.items():
        if vals:
            # Slightly damp empirical mean for stability
            mean_by_week[w] = float(np.clip(np.mean(vals), -0.35, 0.35))

    # Empirical innovation std of AR(1) residuals: r_t - 0.65 * r_{t-1}
    ar_resids: list[float] = []
    source_pool = target_resids if len(target_resids) >= 30 else all_resids
    for i in range(1, len(source_pool)):
        mu = 0.0
        ar_resids.append(source_pool[i] - 0.65 * source_pool[i - 1] - mu)
    if len(ar_resids) >= 15:
        raw_sigma = float(np.std(ar_resids, ddof=1))
        # Inflate gently for Student-t df=5 variance scaling (var = nu/(nu-2) = 5/3)
        step_sigma = float(np.clip(raw_sigma / math.sqrt(5.0 / 3.0), 0.09, 0.30))
    else:
        step_sigma = 0.16 if target_loc == "US" else 0.21

    # Beta-smoothed prior for late-season secondary wave hazard
    wave_prob = float((second_waves + 1.5) / (eligible_seasons + 10.0))
    wave_prob = float(np.clip(wave_prob, 0.08, 0.28))
    return mean_by_week, step_sigma, wave_prob


def _sample_analogue_paths(
    prior_series: list[SeasonSeries],
    target_loc: str,
    cur_rate: float,
    cur_log_level: float,
    cur_slope: float,
    cur_week_idx: int,
    horizon: int,
    n_samples: int,
    rng: np.random.Generator,
    extra_sigma: float = 0.0,
) -> np.ndarray | None:
    """Kernel-weighted multiplicative log-ratio trajectories from prior seasons."""
    candidates: list[tuple[np.ndarray, float]] = []
    for ser in prior_series:
        if len(ser.rates) < 12:
            continue
        log_r = np.log(ser.rates + STABILIZER)
        w_idx = ser.week_indices
        loc_bonus = 3.0 if ser.location == target_loc else 1.0
        # Allow any historical anchor point with at least 2 weeks behind and enough horizon (or tail pad)
        for i in range(2, len(ser.rates) - 4):
            d_w = abs(int(w_idx[i]) - cur_week_idx)
            if d_w > 7:
                continue
            hist_level = float(log_r[i])
            hist_slope = float((log_r[i] - log_r[i - 2]) / 2.0)
            # Gaussian similarity kernel over slope (key), level, and season timing
            z_slope = (hist_slope - cur_slope) / 0.16
            z_level = (hist_level - cur_log_level) / 0.70
            z_week = d_w / 4.5
            weight = loc_bonus * math.exp(-0.5 * (z_slope * z_slope + 0.75 * z_level * z_level + 0.45 * z_week * z_week))
            if weight < 1e-4:
                continue
            # Build relative multiplicative trajectory on stabilized log scale
            rel = np.empty(horizon, dtype=float)
            avail = len(log_r) - 1 - i
            take = min(avail, horizon)
            rel[:take] = log_r[i + 1 : i + 1 + take] - log_r[i]
            if take < horizon:
                # Extrapolate tail with gentle decay toward baseline
                last_rel = float(rel[take - 1])
                tail_steps = np.arange(1, horizon - take + 1, dtype=float)
                rel[take:] = last_rel - 0.12 * tail_steps
            candidates.append((rel, weight))

    if len(candidates) < 8:
        return None

    weights = np.array([c[1] for c in candidates], dtype=float)
    weights /= weights.sum()
    rels = np.vstack([c[0] for c in candidates])

    chosen = rng.choice(len(candidates), size=n_samples, replace=True, p=weights)
    base_log = math.log(cur_rate + STABILIZER)
    # Small smoothing noise scaling with horizon sqrt(k) to avoid discrete analogue spikes
    h_scale = np.sqrt(np.arange(1, horizon + 1, dtype=float))
    noise = rng.normal(0.0, 0.025 + 0.4 * extra_sigma, size=(n_samples, horizon)) * h_scale[None, :]
    log_paths = base_log + rels[chosen] + noise
    max_log = 3.35 if target_loc == "US" else 3.68
    return np.maximum(0.0, np.exp(np.clip(log_paths, -4.0, max_log)) - STABILIZER)


def _sample_damped_state_space_paths(
    cur_rate: float,
    cur_slope: float,
    cur_week_idx: int,
    horizon: int,
    mean_by_week: dict[int, float],
    step_sigma: float,
    wave_prob: float,
    n_samples: int,
    rng: np.random.Generator,
    extra_sigma: float = 0.0,
    phi: float = 0.66,
    df: float = 7.0,
    is_us: bool = False,
) -> np.ndarray:
    """Log-scale damped-trend AR(1) state-space simulation with Student-t innovations."""
    log_y = np.full(n_samples, math.log(cur_rate + STABILIZER), dtype=float)
    r = np.full(n_samples, float(np.clip(cur_slope, -0.42, 0.45)), dtype=float)

    # Pre-draw optional late-season second wave (e.g. Influenza B or drifted H3N2 wave)
    has_wave = rng.random(n_samples) < wave_prob
    wave_start_k = rng.integers(low=3, high=max(4, min(horizon, 15)), size=n_samples)
    wave_amp = rng.uniform(0.04, 0.12, size=n_samples)
    wave_len = rng.integers(low=3, high=6, size=n_samples)

    shock_lim = 0.48 if is_us else 0.60
    r_lo, r_hi = (-0.45, 0.45) if is_us else (-0.55, 0.52)
    max_log = 3.35 if is_us else 3.68
    sat_anchor = math.log(10.5 + STABILIZER) if is_us else math.log(12.5 + STABILIZER)

    paths = np.empty((n_samples, horizon), dtype=float)
    base_floor = math.log(0.15 + STABILIZER)
    for k in range(horizon):
        wk = cur_week_idx + k + 1
        mu_wk = mean_by_week.get(wk, -0.08 if wk >= 16 else 0.03)
        # Slightly wider noise at k=0 when NHSN reporting completeness is low
        sig_k = step_sigma + (extra_sigma if k == 0 else 0.25 * extra_sigma)
        # Heavy-tailed Student-t shocks capture sharp surges and decays without explosive blowups
        shocks = rng.standard_t(df=df, size=n_samples) * sig_k
        shocks = np.clip(shocks, -shock_lim, shock_lim)
        r = phi * r + (1.0 - phi) * mu_wk + shocks
        # Apply second-wave pulse if active at horizon step k (only plausible in Jan-Mar)
        if 12 <= wk <= 28:
            active = has_wave & (k >= wave_start_k) & (k < wave_start_k + wave_len)
            r = np.where(active, r + wave_amp, r)
        # Epidemic saturation prevents perpetual exponential blowup past high-season incidence
        high_damp = np.maximum(0.0, log_y - sat_anchor) * 0.20
        r = np.clip(r - high_damp, r_lo, r_hi)
        log_y = np.clip(log_y + r, base_floor, max_log)
        paths[:, k] = np.maximum(0.0, np.exp(log_y) - STABILIZER)
    return paths


def _robust_recent_slope(
    rates: np.ndarray,
    week_indices: np.ndarray,
    ed_series: list[tuple[date, float]] | None = None,
    as_of: date | None = None,
    national_slope: float | None = None,
    state_shrinkage: float = 0.0,
) -> float:
    """Compute stabilized 1-2 week log growth slope with optional ED lead and US shrinkage."""
    log_r = np.log(rates + STABILIZER)
    if len(log_r) >= 4:
        g1 = float(log_r[-1] - log_r[-2])
        g2 = float((log_r[-1] - log_r[-3]) / 2.0)
        g3 = float((log_r[-1] - log_r[-4]) / 3.0)
        slope = 0.45 * g1 + 0.35 * g2 + 0.20 * g3
    elif len(log_r) == 3:
        slope = 0.55 * float(log_r[-1] - log_r[-2]) + 0.45 * float((log_r[-1] - log_r[-3]) / 2.0)
    elif len(log_r) == 2:
        slope = float(log_r[-1] - log_r[-2])
    else:
        slope = 0.0

    # Blend leading ED visit growth signal if fresh within 14 days
    if ed_series and as_of is not None:
        ed_hist = [(d, v) for d, v in ed_series if d <= as_of and v >= 0.0]
        if len(ed_hist) >= 3 and (as_of - ed_hist[-1][0]).days <= 14:
            e1 = max(ed_hist[-1][1], 1e-4)
            e0 = max(ed_hist[-3][1], 1e-4)
            ed_slope = float(np.clip(math.log(e1 / e0) / 2.0, -0.55, 0.55))
            slope = 0.80 * slope + 0.20 * ed_slope

    # Hierarchical state-to-national shrinkage
    if national_slope is not None and state_shrinkage > 0.0:
        slope = (1.0 - state_shrinkage) * slope + state_shrinkage * national_slope

    return float(np.clip(slope, -0.50, 0.55))


def forecast_trajectory(
    admissions_by_loc: dict[str, list[WeeklyObservation]],
    location: str,
    as_of: date,
    *,
    horizon: int | None = None,
    n_samples: int = 4000,
    analogue_weight: float = 0.65,
    state_shrinkage: float = 0.30,
    reporting_multiplier: float = 1.0,
    extra_sigma: float = 0.0,
    ed_series: list[tuple[date, float]] | None = None,
    seed: int = 20261226,
    season_index: dict[tuple[str, str], SeasonSeries] | None = None,
) -> TrajectoryForecast:
    """Produce calibrated probabilistic trajectory, peak height, and peak date forecasts.

    Strictly uses only:
    - current-season observations with obs_date <= as_of
    - prior completed seasons with season < current_season (zero lookahead!)
    """
    season = season_label_for_date(as_of)
    idx = season_index if season_index is not None else build_season_index(admissions_by_loc)

    # Filter strictly to current-season observations <= as_of
    loc_obs = [
        o for o in admissions_by_loc[location]
        if o.obs_date <= as_of and season_label_for_date(o.obs_date) == season
    ]
    if not loc_obs:
        raise ValueError(f"No observations for location={location} in season={season} <= {as_of}")
    loc_obs.sort(key=lambda o: o.obs_date)

    obs_dates = [o.obs_date for o in loc_obs]
    obs_rates = np.array([max(0.0, o.weekly_rate) for o in loc_obs], dtype=float)
    # Apply conservative reporting-completeness adjustment ONLY to latest potentially incomplete week
    adjusted_rates = obs_rates.copy()
    if reporting_multiplier != 1.0:
        adjusted_rates[-1] = obs_rates[-1] * reporting_multiplier

    cur_date = obs_dates[-1]
    cur_week_idx = season_week_index(cur_date)
    cur_rate = float(adjusted_rates[-1])
    cur_log_level = math.log(cur_rate + STABILIZER)

    if horizon is None:
        horizon = max(4, SEASON_END_WEEK_IDX - cur_week_idx)

    # Strictly prior completed seasons (>= 2022-2023 and < current season, >= 35 weeks)
    prior_series = [
        ser for (s, _loc), ser in idx.items()
        if s < season and s >= "2022-2023" and len(ser.rates) >= 35
    ]
    # Also ensure zero date leakage even if caller passed unusual dates
    prior_series = [ser for ser in prior_series if ser.dates[-1] < as_of]

    # Hierarchical national slope for non-US jurisdictions
    national_slope = None
    used_shrinkage = 0.0
    if location != "US" and "US" in admissions_by_loc:
        us_obs = [
            o for o in admissions_by_loc["US"]
            if o.obs_date <= as_of and season_label_for_date(o.obs_date) == season
        ]
        us_obs.sort(key=lambda o: o.obs_date)
        if len(us_obs) >= 2:
            us_rates = np.array([max(0.0, o.weekly_rate) for o in us_obs], dtype=float)
            us_weeks = np.array([season_week_index(o.obs_date) for o in us_obs], dtype=int)
            national_slope = _robust_recent_slope(us_rates, us_weeks)
            used_shrinkage = state_shrinkage

    week_indices = np.array([season_week_index(d) for d in obs_dates], dtype=int)
    cur_slope = _robust_recent_slope(
        adjusted_rates,
        week_indices,
        ed_series=ed_series,
        as_of=as_of,
        national_slope=national_slope,
        state_shrinkage=used_shrinkage,
    )

    mean_by_week, step_sigma, wave_prob = _estimate_prior_dynamics(prior_series, location)
    rng = np.random.default_rng(seed)

    # Allocate samples across Ensemble components
    n_ana = int(round(n_samples * analogue_weight))
    ana_paths = _sample_analogue_paths(
        prior_series=prior_series,
        target_loc=location,
        cur_rate=cur_rate,
        cur_log_level=cur_log_level,
        cur_slope=cur_slope,
        cur_week_idx=cur_week_idx,
        horizon=horizon,
        n_samples=n_ana,
        rng=rng,
        extra_sigma=extra_sigma,
    )
    if ana_paths is None:
        n_ana = 0
        w_ana = 0.0
        w_ss = 1.0
    else:
        w_ana = n_ana / n_samples
        w_ss = 1.0 - w_ana

    n_ss = n_samples - n_ana
    ss_paths = _sample_damped_state_space_paths(
        cur_rate=cur_rate,
        cur_slope=cur_slope,
        cur_week_idx=cur_week_idx,
        horizon=horizon,
        mean_by_week=mean_by_week,
        step_sigma=step_sigma,
        wave_prob=wave_prob,
        n_samples=n_ss,
        rng=rng,
        extra_sigma=extra_sigma,
        is_us=(location == "US"),
    )

    future_paths = np.vstack([ana_paths, ss_paths]) if ana_paths is not None else ss_paths
    # Shuffle so rows aren't ordered by component
    rng.shuffle(future_paths)

    horizon_dates = [cur_date + timedelta(days=7 * (k + 1)) for k in range(horizon)]

    # Compute full-season peaks (season-to-date + simulated future), ties -> earliest week
    std_peak_idx = int(np.argmax(obs_rates))
    std_peak = float(obs_rates[std_peak_idx])
    std_peak_date = obs_dates[std_peak_idx]

    all_dates = obs_dates + horizon_dates
    all_ts = np.array(
        [
            float(
                int(
                    (
                        d.toordinal() - date(1970, 1, 1).toordinal()
                    )
                    * 86400
                )
            )
            for d in all_dates
        ],
        dtype=float,
    )
    obs_matrix = np.broadcast_to(obs_rates[None, :], (n_samples, len(obs_rates)))
    full_paths = np.hstack([obs_matrix, future_paths])
    peak_idx = np.argmax(full_paths, axis=1)
    peak_rates = full_paths[np.arange(n_samples), peak_idx]
    # Smooth within the 7-day week bucket so continuous date CDF has no artificial Dirac spikes
    peak_timestamps = all_ts[peak_idx] + rng.uniform(-3.0 * 86400.0, 3.0 * 86400.0, size=n_samples)

    return TrajectoryForecast(
        location=location,
        as_of=as_of,
        season=season,
        horizon_dates=horizon_dates,
        future_paths=future_paths,
        peak_rates=peak_rates,
        peak_timestamps=peak_timestamps,
        current_rate=cur_rate,
        season_to_date_peak=std_peak,
        season_to_date_peak_date=std_peak_date,
        component_weights={
            "seasonal_analogues": round(w_ana, 3),
            "damped_state_space": round(w_ss, 3),
            "state_national_shrinkage": round(used_shrinkage, 3),
        },
        diagnostics={
            "prior_season_trajectories": str(len(prior_series)),
            "cur_week_idx": float(cur_week_idx),
            "cur_slope_log": round(cur_slope, 4),
            "step_sigma": round(step_sigma, 4),
            "late_wave_prob": round(wave_prob, 3),
            "reporting_multiplier": round(reporting_multiplier, 4),
            "extra_sigma": round(extra_sigma, 4),
        },
    )


def forecast_persistence_baseline(
    admissions_by_loc: dict[str, list[WeeklyObservation]],
    location: str,
    as_of: date,
    horizon: int = 4,
    n_samples: int = 2000,
    seed: int = 99,
    season_index: dict[tuple[str, str], SeasonSeries] | None = None,
) -> np.ndarray:
    """Naive persistence random-walk baseline in log space (sigma calibrated on prior seasons)."""
    season = season_label_for_date(as_of)
    loc_obs = [
        o for o in admissions_by_loc[location]
        if o.obs_date <= as_of and season_label_for_date(o.obs_date) == season
    ]
    loc_obs.sort(key=lambda o: o.obs_date)
    cur_rate = max(0.0, float(loc_obs[-1].weekly_rate))

    # Empirical weekly difference std from prior seasons only
    idx = season_index if season_index is not None else build_season_index(admissions_by_loc)
    diffs = []
    for (s, loc), ser in idx.items():
        if s < season and s >= "2022-2023" and loc == location and len(ser.rates) >= 20:
            diffs.extend(np.diff(np.log(ser.rates + STABILIZER)).tolist())
    sig = float(np.clip(np.std(diffs, ddof=1), 0.12, 0.35)) if len(diffs) >= 10 else 0.22

    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, sig, size=(n_samples, horizon))
    log_paths = math.log(cur_rate + STABILIZER) + np.cumsum(steps, axis=1)
    return np.maximum(0.0, np.exp(np.clip(log_paths, -4.0, 4.5)) - STABILIZER)


def forecast_seasonal_baseline(
    admissions_by_loc: dict[str, list[WeeklyObservation]],
    location: str,
    as_of: date,
    horizon: int = 4,
    n_samples: int = 2000,
    seed: int = 101,
    season_index: dict[tuple[str, str], SeasonSeries] | None = None,
) -> np.ndarray:
    """Naive seasonal-average baseline: samples prior-season rates at matching epiweeks."""
    season = season_label_for_date(as_of)
    loc_obs = [
        o for o in admissions_by_loc[location]
        if o.obs_date <= as_of and season_label_for_date(o.obs_date) == season
    ]
    loc_obs.sort(key=lambda o: o.obs_date)
    cur_week_idx = season_week_index(loc_obs[-1].obs_date)

    idx = season_index if season_index is not None else build_season_index(admissions_by_loc)
    prior_same = [
        ser for (s, loc), ser in idx.items()
        if s < season and s >= "2022-2023" and loc == location and len(ser.rates) >= 20
    ]
    if not prior_same:
        prior_same = [
            ser for (s, _), ser in idx.items()
            if s < season and s >= "2022-2023" and len(ser.rates) >= 20
        ]

    rng = np.random.default_rng(seed)
    out = np.empty((n_samples, horizon), dtype=float)
    for k in range(horizon):
        target_w = cur_week_idx + k + 1
        vals = []
        for ser in prior_same:
            mask = np.abs(ser.week_indices - target_w) <= 1
            vals.extend(ser.rates[mask].tolist())
        if not vals:
            vals = [float(loc_obs[-1].weekly_rate)]
        mu = float(np.mean(np.log(np.array(vals) + STABILIZER)))
        sig = float(np.std(np.log(np.array(vals) + STABILIZER))) if len(vals) > 2 else 0.65
        sig = max(sig, 0.35)
        log_draw = rng.normal(mu, sig, size=n_samples)
        out[:, k] = np.maximum(0.0, np.exp(np.clip(log_draw, -4.0, 4.5)) - STABILIZER)
    return out
