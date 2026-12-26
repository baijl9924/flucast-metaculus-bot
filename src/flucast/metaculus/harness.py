"""Reusable question-routing harness for Flucasting 2026/27, MiniBench, and FutureEval."""

from __future__ import annotations

from datetime import date
from typing import Protocol

from flucast.cdf import QuestionScaling, cdf_from_samples, cdf_quantiles, format_axis_value
from flucast.data.flusight import WeeklyObservation, resolve_location_code
from flucast.data.fluview import FluViewReport, ILINetPoint
from flucast.data.nhsn import FIPS_TO_NHSN, NHSNWeekRecord, estimate_reporting_completeness_factor
from flucast.metaculus.client import OpenQuestion, build_forecast_payload
from flucast.metaculus.rationale import ForecastRecord
from flucast.models.ensemble import TrajectoryForecast, build_season_index, forecast_trajectory
from flucast.models.subquestions import (
    forecast_h1n1_share_cdf,
    forecast_severity_mc,
    forecast_vaccine_coverage_cdf,
    forecast_vaccine_effectiveness_cdf,
)


class QuestionForecaster(Protocol):
    """Protocol for pluggable tournament forecasters (MiniBench / FutureEval ready)."""

    def forecast(self, question: OpenQuestion) -> ForecastRecord | None: ...


class FlucastContext:
    """Shared live epidemiological inputs cached across all questions in a single run."""

    def __init__(
        self,
        admissions_by_loc: dict[str, list[WeeklyObservation]],
        as_of: date,
        *,
        ed_visits: dict[str, list[tuple[date, float]]] | None = None,
        nhsn_by_jurisdiction: dict[str, list[NHSNWeekRecord]] | None = None,
        fluview: FluViewReport | None = None,
        ilinet: list[ILINetPoint] | None = None,
        n_samples: int = 4000,
    ) -> None:
        self.admissions_by_loc = admissions_by_loc
        self.as_of = as_of
        self.ed_visits = ed_visits or {}
        self.nhsn_by_jurisdiction = nhsn_by_jurisdiction or {}
        self.fluview = fluview
        self.ilinet = ilinet or []
        self.n_samples = n_samples
        self._season_index = build_season_index(admissions_by_loc)
        self._traj_cache: dict[str, TrajectoryForecast] = {}

    def get_trajectory(self, location_code: str) -> TrajectoryForecast:
        if location_code not in self._traj_cache:
            nhsn_code = FIPS_TO_NHSN.get(location_code)
            nhsn_rows = self.nhsn_by_jurisdiction.get(nhsn_code, []) if nhsn_code else []
            latest_date = self.admissions_by_loc[location_code][-1].obs_date
            mult, extra_sig = estimate_reporting_completeness_factor(nhsn_rows, target_date=latest_date)
            self._traj_cache[location_code] = forecast_trajectory(
                self.admissions_by_loc,
                location_code,
                self.as_of,
                n_samples=self.n_samples,
                reporting_multiplier=mult,
                extra_sigma=extra_sig,
                ed_series=self.ed_visits.get(location_code),
                season_index=self._season_index,
            )
        return self._traj_cache[location_code]


class FlucastForecaster:
    """Routes live Flucasting 2026/27 questions to calibrated epidemiological models."""

    def __init__(self, ctx: FlucastContext) -> None:
        self.ctx = ctx

    def forecast(self, q: OpenQuestion) -> ForecastRecord | None:
        title_low = q.post_title.lower()
        qtitle_low = q.question_title.lower()
        combined = f"{title_low} {qtitle_low}"

        # 1. Peak weekly flu hospital admissions rate per 100k (post 46502)
        if "how high" in combined and "hospital admission" in combined and q.qtype in ("numeric", "discrete"):
            loc = self._resolve_loc(q)
            traj = self.ctx.get_trajectory(loc)
            scaling = QuestionScaling.from_question(q.raw_question)
            cdf = cdf_from_samples(traj.peak_rates, scaling)
            qs = cdf_quantiles(cdf, scaling)
            q_fmt = {f"p{int(p*100)}": format_axis_value(v, scaling, q.unit) for p, v in qs.items()}
            summary = (
                f"Latest {traj.current_rate:.2f}/100k (STD peak {traj.season_to_date_peak:.2f} on "
                f"{traj.season_to_date_peak_date}); peak rate median {q_fmt['p50']} "
                f"(80% range {q_fmt['p10']} to {q_fmt['p90']})."
            )
            return ForecastRecord(
                post_id=q.post_id,
                question_id=q.question_id,
                post_title=q.post_title,
                label=q.label,
                qtype=q.qtype,
                model_name="EpidemiologicalEnsemble-PeakRate",
                summary=summary,
                payload=build_forecast_payload(q.qtype, continuous_cdf=cdf),
                metadata={
                    "location": loc,
                    "current_rate": round(traj.current_rate, 3),
                    "std_peak": round(traj.season_to_date_peak, 3),
                    "weights": traj.component_weights,
                    "diagnostics": traj.diagnostics,
                },
                close_time=q.close_time,
                unit=q.unit,
                quantiles=q_fmt,
            )

        # 2. Peak timing date (post 46509)
        if "when will" in combined and "peak" in combined and q.qtype == "date":
            loc = self._resolve_loc(q)
            traj = self.ctx.get_trajectory(loc)
            scaling = QuestionScaling.from_question(q.raw_question)
            cdf = cdf_from_samples(traj.peak_timestamps, scaling)
            qs = cdf_quantiles(cdf, scaling)
            q_fmt = {f"p{int(p*100)}": format_axis_value(v, scaling, q.unit) for p, v in qs.items()}
            summary = (
                f"STD peak date {traj.season_to_date_peak_date} ({traj.season_to_date_peak:.2f}/100k); "
                f"peak week median {q_fmt['p50']} (80% range {q_fmt['p10']} to {q_fmt['p90']})."
            )
            return ForecastRecord(
                post_id=q.post_id,
                question_id=q.question_id,
                post_title=q.post_title,
                label=q.label,
                qtype=q.qtype,
                model_name="EpidemiologicalEnsemble-PeakDate",
                summary=summary,
                payload=build_forecast_payload(q.qtype, continuous_cdf=cdf),
                metadata={
                    "location": loc,
                    "std_peak_date": str(traj.season_to_date_peak_date),
                    "weights": traj.component_weights,
                    "diagnostics": traj.diagnostics,
                },
                close_time=q.close_time,
                unit=q.unit,
                quantiles=q_fmt,
            )

        # 3. H1N1 proportion of Influenza A (post 44977)
        if "h1n1" in combined and q.qtype in ("numeric", "discrete"):
            scaling = QuestionScaling.from_question(q.raw_question)
            cdf, meta = forecast_h1n1_share_cdf(scaling, self.ctx.fluview)
            qs = cdf_quantiles(cdf, scaling)
            q_fmt = {f"p{int(p*100)}": format_axis_value(v, scaling, q.unit) for p, v in qs.items()}
            summary = (
                f"{meta['source']} ({meta['observed_pct']}% H1N1 so far); "
                f"final-season median {q_fmt['p50']} (80% range {q_fmt['p10']} to {q_fmt['p90']})."
            )
            return ForecastRecord(
                post_id=q.post_id,
                question_id=q.question_id,
                post_title=q.post_title,
                label=q.label,
                qtype=q.qtype,
                model_name="BetaBinomialSwitch-H1N1",
                summary=summary,
                payload=build_forecast_payload(q.qtype, continuous_cdf=cdf),
                metadata=meta,
                close_time=q.close_time,
                unit=q.unit,
                quantiles=q_fmt,
            )

        # 4. CDC In-Season Flu Severity Assessment (post 44967)
        if "severity" in combined and q.qtype == "multiple_choice":
            us_traj = self.ctx.get_trajectory("US")
            probs, meta = forecast_severity_mc(
                list(q.options),
                us_traj,
                fluview=self.ctx.fluview,
                ilinet=self.ctx.ilinet,
            )
            p_str = ", ".join(f"{k}: {v*100:.1f}%" for k, v in probs.items())
            summary = (
                f"US peak rate median {meta['us_peak_median']}/100k (p90 {meta['us_peak_q90']}); "
                f"prelim severity={meta['prelim_severity']}. Probabilities: {p_str}."
            )
            return ForecastRecord(
                post_id=q.post_id,
                question_id=q.question_id,
                post_title=q.post_title,
                label=q.label,
                qtype=q.qtype,
                model_name="OrderedPeakThreshold-Severity",
                summary=summary,
                payload=build_forecast_payload(q.qtype, probability_yes_per_category=probs),
                metadata=meta,
                close_time=q.close_time,
                unit=q.unit,
                probabilities=probs,
            )

        # 5. Seasonal influenza vaccine effectiveness (post 46546)
        if "vaccine effectiveness" in combined and q.qtype in ("numeric", "discrete"):
            scaling = QuestionScaling.from_question(q.raw_question)
            cdf, meta = forecast_vaccine_effectiveness_cdf(
                scaling, fluview=self.ctx.fluview, description=q.description
            )
            qs = cdf_quantiles(cdf, scaling)
            q_fmt = {f"p{int(p*100)}": format_axis_value(v, scaling, q.unit) for p, v in qs.items()}
            summary = (
                f"Historical CDC VE conditioned on H1N1 share {meta['h1n1_share_prior']} "
                f"(drift adj: {meta['drift_adjustment']}); median {q_fmt['p50']} "
                f"(80% range {q_fmt['p10']} to {q_fmt['p90']})."
            )
            return ForecastRecord(
                post_id=q.post_id,
                question_id=q.question_id,
                post_title=q.post_title,
                label=q.label,
                qtype=q.qtype,
                model_name="HistoricalVE-StudentT",
                summary=summary,
                payload=build_forecast_payload(q.qtype, continuous_cdf=cdf),
                metadata=meta,
                close_time=q.close_time,
                unit=q.unit,
                quantiles=q_fmt,
            )

        # 6. Flu vaccine coverage (post 46545)
        if "vaccine coverage" in combined and q.qtype in ("numeric", "discrete"):
            scaling = QuestionScaling.from_question(q.raw_question)
            cdf, meta = forecast_vaccine_coverage_cdf(scaling, q.label or q.question_title)
            qs = cdf_quantiles(cdf, scaling)
            q_fmt = {f"p{int(p*100)}": format_axis_value(v, scaling, q.unit) for p, v in qs.items()}
            summary = (
                f"FluVaxView {meta['cohort']} last season {meta['last_season_pct']}%; "
                f"median {q_fmt['p50']} (80% range {q_fmt['p10']} to {q_fmt['p90']})."
            )
            return ForecastRecord(
                post_id=q.post_id,
                question_id=q.question_id,
                post_title=q.post_title,
                label=q.label,
                qtype=q.qtype,
                model_name="FluVaxView-DampedAR1",
                summary=summary,
                payload=build_forecast_payload(q.qtype, continuous_cdf=cdf),
                metadata=meta,
                close_time=q.close_time,
                unit=q.unit,
                quantiles=q_fmt,
            )

        return None

    def _resolve_loc(self, q: OpenQuestion) -> str:
        if q.label:
            return resolve_location_code(q.label, self.ctx.admissions_by_loc)
        for alias in ("virginia", "united states"):
            if alias in q.question_title.lower() or alias in q.post_title.lower():
                return resolve_location_code(alias, self.ctx.admissions_by_loc)
        return "US"


class TournamentHarness:
    """Generic tournament runner ready for Flucasting, MiniBench, and FutureEval."""

    def __init__(self, forecasters: list[QuestionForecaster]) -> None:
        self.forecasters = forecasters

    def generate(self, questions: list[OpenQuestion]) -> tuple[list[ForecastRecord], list[OpenQuestion]]:
        produced: list[ForecastRecord] = []
        skipped: list[OpenQuestion] = []
        for q in questions:
            rec = None
            for fc in self.forecasters:
                rec = fc.forecast(q)
                if rec is not None:
                    break
            if rec is not None:
                produced.append(rec)
            else:
                skipped.append(q)
        return produced, skipped
