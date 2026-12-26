"""Strict expanding-window historical backtest with zero lookahead leakage."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np

from flucast.data.flusight import WeeklyObservation, season_label_for_date, season_week_index
from flucast.models.ensemble import (
    build_season_index,
    forecast_persistence_baseline,
    forecast_seasonal_baseline,
    forecast_trajectory,
)
from flucast.stats import (
    FLUSIGHT_QUANTILES,
    crps_from_samples,
    log_score_from_samples,
    paired_block_bootstrap,
    weighted_interval_score,
)


@dataclass(frozen=True)
class BacktestSummary:
    n_forecasts: int
    seasons: list[str]
    locations: list[str]
    horizons: list[int]
    metrics: dict[str, dict[str, float]]
    vs_persistence: dict[str, dict[str, float]]
    vs_seasonal: dict[str, dict[str, float]]
    peak_metrics: dict[str, float]


def run_expanding_backtest(
    admissions_by_loc: dict[str, list[WeeklyObservation]],
    *,
    eval_seasons: tuple[str, ...] = ("2023-2024", "2024-2025", "2025-2026"),
    locations: tuple[str, ...] = ("US", "51", "06", "12", "36", "48"),
    horizons: tuple[int, ...] = (1, 2, 3, 4),
    n_samples: int = 1200,
    analogue_weight: float = 0.65,
    state_shrinkage: float = 0.30,
) -> BacktestSummary:
    """Evaluate 1-4 week ahead forecasts strictly out-of-sample across historical seasons."""
    idx = build_season_index(admissions_by_loc)
    max_h = max(horizons)

    scores: dict[str, dict[str, list[float]]] = {
        m: {"crps": [], "wis": [], "log_score": [], "cov50": [], "cov80": [], "cov90": []}
        for m in ("ensemble", "persistence", "seasonal")
    }
    peak_crps: list[float] = []
    peak_cov80: list[float] = []
    peak_cov90: list[float] = []

    eval_locs = [loc for loc in locations if loc in admissions_by_loc]

    for season in eval_seasons:
        for loc in eval_locs:
            key = (season, loc)
            if key not in idx:
                continue
            ser = idx[key]
            obs_map = {d: float(r) for d, r in zip(ser.dates, ser.rates)}
            true_peak = float(np.max(ser.rates))
            # Evaluate every weekly origin from week idx 4 (~late Oct) through week idx 26 (~early Apr)
            for t_i, origin_date in enumerate(ser.dates):
                w_idx = int(ser.week_indices[t_i])
                if w_idx < 4 or w_idx > 26:
                    continue
                target_dates = [origin_date + timedelta(days=7 * h) for h in horizons]
                if not all(td in obs_map for td in target_dates):
                    continue

                seed_base = 1000 + int(season[:4]) * 10 + t_i + (hash(loc) % 97)
                ens = forecast_trajectory(
                    admissions_by_loc,
                    loc,
                    origin_date,
                    horizon=max(max_h, 32 - w_idx),
                    n_samples=n_samples,
                    analogue_weight=analogue_weight,
                    state_shrinkage=state_shrinkage,
                    seed=seed_base,
                    season_index=idx,
                )
                pers = forecast_persistence_baseline(
                    admissions_by_loc, loc, origin_date, horizon=max_h, n_samples=n_samples, seed=seed_base + 1, season_index=idx
                )
                seas = forecast_seasonal_baseline(
                    admissions_by_loc, loc, origin_date, horizon=max_h, n_samples=n_samples, seed=seed_base + 2, season_index=idx
                )

                # Track season peak calibration (from origin weeks before peak window closes)
                if w_idx <= 20:
                    peak_crps.append(crps_from_samples(ens.peak_rates, true_peak))
                    p_lo80, p_hi80 = np.percentile(ens.peak_rates, [10, 90])
                    p_lo90, p_hi90 = np.percentile(ens.peak_rates, [5, 95])
                    peak_cov80.append(float(p_lo80 <= true_peak <= p_hi80))
                    peak_cov90.append(float(p_lo90 <= true_peak <= p_hi90))

                for h in horizons:
                    td = origin_date + timedelta(days=7 * h)
                    y_true = obs_map[td]
                    for name, paths in (("ensemble", ens.future_paths), ("persistence", pers), ("seasonal", seas)):
                        samp = paths[:, h - 1]
                        qs = np.quantile(samp, FLUSIGHT_QUANTILES)
                        scores[name]["crps"].append(crps_from_samples(samp, y_true))
                        scores[name]["wis"].append(weighted_interval_score(qs, FLUSIGHT_QUANTILES, y_true))
                        scores[name]["log_score"].append(log_score_from_samples(samp, y_true))
                        lo50, hi50 = np.percentile(samp, [25, 75])
                        lo80, hi80 = np.percentile(samp, [10, 90])
                        lo90, hi90 = np.percentile(samp, [5, 95])
                        scores[name]["cov50"].append(float(lo50 <= y_true <= hi50))
                        scores[name]["cov80"].append(float(lo80 <= y_true <= hi80))
                        scores[name]["cov90"].append(float(lo90 <= y_true <= hi90))

    n_fc = len(scores["ensemble"]["crps"])
    metrics = {
        name: {k: round(float(np.mean(vals)), 4) if vals else 0.0 for k, vals in d.items()}
        for name, d in scores.items()
    }
    vs_pers = {
        "crps": paired_block_bootstrap(np.array(scores["ensemble"]["crps"]) - np.array(scores["persistence"]["crps"])),
        "wis": paired_block_bootstrap(np.array(scores["ensemble"]["wis"]) - np.array(scores["persistence"]["wis"])),
        "log_score_gain": paired_block_bootstrap(
            np.array(scores["persistence"]["log_score"]) - np.array(scores["ensemble"]["log_score"])
        ),
    }
    vs_seas = {
        "crps": paired_block_bootstrap(np.array(scores["ensemble"]["crps"]) - np.array(scores["seasonal"]["crps"])),
        "wis": paired_block_bootstrap(np.array(scores["ensemble"]["wis"]) - np.array(scores["seasonal"]["wis"])),
        "log_score_gain": paired_block_bootstrap(
            np.array(scores["seasonal"]["log_score"]) - np.array(scores["ensemble"]["log_score"])
        ),
    }
    peak_summary = {
        "n_origins": float(len(peak_crps)),
        "mean_crps": round(float(np.mean(peak_crps)), 4) if peak_crps else 0.0,
        "cov80": round(float(np.mean(peak_cov80)), 4) if peak_cov80 else 0.0,
        "cov90": round(float(np.mean(peak_cov90)), 4) if peak_cov90 else 0.0,
    }

    return BacktestSummary(
        n_forecasts=n_fc,
        seasons=list(eval_seasons),
        locations=eval_locs,
        horizons=list(horizons),
        metrics=metrics,
        vs_persistence=vs_pers,
        vs_seasonal=vs_seas,
        peak_metrics=peak_summary,
    )


def format_backtest_markdown(summary: BacktestSummary) -> str:
    """Format backtest metrics into a clean summary table."""
    lines = [
        f"Expanding-window backtest ({summary.n_forecasts} forecast-horizon pairs; "
        f"seasons: {', '.join(summary.seasons)}; locations: {', '.join(summary.locations)})",
        "",
        "| Model | CRPS | WIS | Log Score | Cov 50% | Cov 80% | Cov 90% |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model in ("ensemble", "persistence", "seasonal"):
        m = summary.metrics[model]
        lines.append(
            f"| {model} | {m['crps']:.4f} | {m['wis']:.4f} | {m['log_score']:.4f} "
            f"| {m['cov50']*100:.1f}% | {m['cov80']*100:.1f}% | {m['cov90']*100:.1f}% |"
        )
    ep_crps = summary.vs_persistence["crps"]
    ep_wis = summary.vs_persistence["wis"]
    es_crps = summary.vs_seasonal["crps"]
    es_wis = summary.vs_seasonal["wis"]
    lines.extend(
        [
            "",
            f"Ensemble vs persistence: CRPS diff {ep_crps['mean_diff']:+.4f} "
            f"(95% CI [{ep_crps['ci_low']:+.4f}, {ep_crps['ci_high']:+.4f}], p={ep_crps['p_value']:.4f}); "
            f"WIS diff {ep_wis['mean_diff']:+.4f} "
            f"(95% CI [{ep_wis['ci_low']:+.4f}, {ep_wis['ci_high']:+.4f}], p={ep_wis['p_value']:.4f}).",
            f"Ensemble vs seasonal: CRPS diff {es_crps['mean_diff']:+.4f} "
            f"(95% CI [{es_crps['ci_low']:+.4f}, {es_crps['ci_high']:+.4f}], p={es_crps['p_value']:.4f}); "
            f"WIS diff {es_wis['mean_diff']:+.4f} "
            f"(95% CI [{es_wis['ci_low']:+.4f}, {es_wis['ci_high']:+.4f}], p={es_wis['p_value']:.4f}).",
            f"Peak rate calibration ({int(summary.peak_metrics['n_origins'])} pre-late origins): "
            f"CRPS {summary.peak_metrics['mean_crps']:.4f}, "
            f"Cov80 {summary.peak_metrics['cov80']*100:.1f}%, "
            f"Cov90 {summary.peak_metrics['cov90']*100:.1f}%.",
        ]
    )
    return "\n".join(lines)
