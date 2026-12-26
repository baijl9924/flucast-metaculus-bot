"""Metaculus-compliant CDF builder and validator.

Follows the exact rules in Metaculus/forecasting-tools numeric_report.py:
- Numeric and date questions use 201 points (inbound_outcome_count = 200).
- Discrete questions use inbound_outcome_count + 1 points (e.g., 42, 152, 182).
- Open lower bound requires cdf[0] >= 0.001; closed lower bound forces cdf[0] == 0.0.
- Open upper bound requires cdf[-1] <= 0.999; closed upper bound forces cdf[-1] == 1.0.
- Minimum adjacent step size >= 5e-05 (standardization guarantees ~0.01 / inbound).
- Maximum adjacent step size <= 0.2 * (200 / inbound_outcome_count) * 0.95 wiggle room.
- Supports linear and log-scaled (zero_point != None) question axes.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

import numpy as np

DEFAULT_CDF_SIZE = 201
DEFAULT_INBOUND_OUTCOME_COUNT = DEFAULT_CDF_SIZE - 1
MAX_NUMERIC_PMF_VALUE = 0.2
MIN_CDF_STEP = 5e-05


def max_pmf_step(cdf_size: int, include_wiggle_room: bool = True) -> float:
    """Maximum allowed single-bin probability mass matching Metaculus validation."""
    inbound = cdf_size - 1
    cap = MAX_NUMERIC_PMF_VALUE * (DEFAULT_INBOUND_OUTCOME_COUNT / inbound)
    return cap * 0.95 if include_wiggle_room else cap


@dataclass(frozen=True)
class QuestionScaling:
    """Parsed Metaculus question scaling metadata."""

    range_min: float
    range_max: float
    open_lower_bound: bool
    open_upper_bound: bool
    cdf_size: int
    zero_point: float | None = None
    is_date: bool = False

    @classmethod
    def from_question(cls, question: dict[str, Any]) -> "QuestionScaling":
        sc = question.get("scaling") or {}
        qtype = question.get("type", "numeric")
        range_min = float(sc["range_min"])
        range_max = float(sc["range_max"])
        inbound = sc.get("inbound_outcome_count")
        if inbound is None:
            cr = sc.get("continuous_range")
            inbound = (len(cr) - 1) if cr else DEFAULT_INBOUND_OUTCOME_COUNT
        cdf_size = int(inbound) + 1
        zero_point_raw = sc.get("zero_point")
        zero_point = float(zero_point_raw) if zero_point_raw is not None else None
        open_lower = bool(sc.get("open_lower_bound", question.get("open_lower_bound", False)))
        open_upper = bool(sc.get("open_upper_bound", question.get("open_upper_bound", False)))
        return cls(
            range_min=range_min,
            range_max=range_max,
            open_lower_bound=open_lower,
            open_upper_bound=open_upper,
            cdf_size=cdf_size,
            zero_point=zero_point,
            is_date=(qtype == "date"),
        )

    def x_axis(self) -> np.ndarray:
        """Nominal x-axis values corresponding to uniform CDF grid points [0, 1]."""
        locs = np.linspace(0.0, 1.0, self.cdf_size)
        if self.zero_point is None:
            return self.range_min + (self.range_max - self.range_min) * locs
        deriv_ratio = (self.range_max - self.zero_point) / (self.range_min - self.zero_point)
        return self.range_min + (self.range_max - self.range_min) * (
            (deriv_ratio ** locs) - 1.0
        ) / (deriv_ratio - 1.0)


def standardize_cdf(
    raw_cdf: list[float] | np.ndarray,
    open_lower_bound: bool,
    open_upper_bound: bool,
) -> list[float]:
    """Standardize a non-decreasing CDF to satisfy every Metaculus server rule."""
    arr = np.asarray(raw_cdf, dtype=float).copy()
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("raw_cdf must be a 1-D array with at least 2 points")
    if not np.all(np.isfinite(arr)):
        raise ValueError("raw_cdf contains non-finite values")
    arr = np.clip(arr, 0.0, 1.0)
    arr = np.maximum.accumulate(arr)

    scale_lower_to = 0.0 if open_lower_bound else float(arr[0])
    scale_upper_to = 1.0 if open_upper_bound else float(arr[-1])
    inbound_mass = scale_upper_to - scale_lower_to
    if inbound_mass <= 1e-12:
        # Degenerate mass entirely outside closed/clipped range -> uniform fallback inside
        arr = np.linspace(0.0, 1.0, arr.size)
        scale_lower_to = 0.0
        scale_upper_to = 1.0
        inbound_mass = 1.0

    locs = np.linspace(0.0, 1.0, arr.size)
    rescaled = (arr - scale_lower_to) / inbound_mass
    if open_lower_bound and open_upper_bound:
        cdf = 0.988 * rescaled + 0.01 * locs + 0.001
    elif open_lower_bound:
        cdf = 0.989 * rescaled + 0.01 * locs + 0.001
    elif open_upper_bound:
        cdf = 0.989 * rescaled + 0.01 * locs
    else:
        cdf = 0.99 * rescaled + 0.01 * locs

    cdf = np.maximum.accumulate(cdf)
    if not open_lower_bound:
        cdf[0] = 0.0
    if not open_upper_bound:
        cdf[-1] = 1.0

    # Operate in PMF space to cap max step size cleanly while keeping exact tail mass.
    pmf = np.diff(cdf, prepend=0.0, append=1.0)
    cap = max_pmf_step(arr.size, include_wiggle_room=True)
    # Guard against impossible cap when inbound is very small
    inbound_n = arr.size - 1
    target_inbound = float(cdf[-1] - cdf[0])
    if cap * inbound_n < target_inbound:
        cap = max_pmf_step(arr.size, include_wiggle_room=False)

    def _cap_pmf(scale: float) -> np.ndarray:
        out = pmf.copy()
        out[1:-1] = np.minimum(cap, scale * pmf[1:-1])
        return out

    lo = 0.0
    hi = 1.0
    for _ in range(100):
        if float(_cap_pmf(hi).sum()) >= 1.0:
            break
        hi *= 1.5
    else:
        # Uniform inner fallback if caller passed extreme Dirac spike
        pmf[1:-1] = target_inbound / inbound_n
        out = np.cumsum(pmf)[:-1]
        return [round(float(v), 10) for v in out]

    scale = 1.0
    for _ in range(100):
        scale = 0.5 * (lo + hi)
        s = float(_cap_pmf(scale).sum())
        if s < 1.0:
            lo = scale
        else:
            hi = scale
        if s == 1.0 or (hi - lo) < 2e-6:
            break

    pmf = _cap_pmf(scale)
    inner_sum = float(pmf[1:-1].sum())
    if inner_sum > 0.0:
        pmf[1:-1] *= target_inbound / inner_sum
    out_cdf = np.cumsum(pmf)[:-1]

    # Exact float cleanup without breaking monotonicity or bounds.
    out_cdf = np.round(out_cdf, 10)
    if not open_lower_bound:
        out_cdf[0] = 0.0
    if not open_upper_bound:
        out_cdf[-1] = 1.0
    return [float(v) for v in out_cdf]


def cdf_from_callable(
    cdf_fn: Callable[[float], float],
    scaling: QuestionScaling,
) -> list[float]:
    """Evaluate a theoretical CDF callable on the question axis and standardize."""
    xs = scaling.x_axis()
    raw = [float(cdf_fn(float(x))) for x in xs]
    cdf = standardize_cdf(raw, scaling.open_lower_bound, scaling.open_upper_bound)
    validate_metaculus_cdf(cdf, scaling)
    return cdf


def cdf_from_samples(
    samples: np.ndarray,
    scaling: QuestionScaling,
    smoothing_bw: float | None = None,
) -> list[float]:
    """Build a smooth standardized Metaculus CDF from Monte Carlo samples."""
    x = np.asarray(samples, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        raise ValueError("samples must contain at least one finite value")
    xs = scaling.x_axis()
    if smoothing_bw is not None and smoothing_bw > 0.0:
        # Smooth empirical CDF with Gaussian kernel so steps stay well-behaved
        from flucast.stats import norm_cdf

        inv_bw = 1.0 / smoothing_bw
        raw = [float(np.mean([norm_cdf((gx - s) * inv_bw) for s in x])) for gx in xs]
    else:
        sorted_x = np.sort(x)
        raw = (np.searchsorted(sorted_x, xs, side="right") / float(sorted_x.size)).tolist()
    cdf = standardize_cdf(raw, scaling.open_lower_bound, scaling.open_upper_bound)
    validate_metaculus_cdf(cdf, scaling)
    return cdf


def validate_metaculus_cdf(cdf: list[float], scaling: QuestionScaling) -> None:
    """Assert that cdf obeys all Metaculus API validation rules."""
    if len(cdf) != scaling.cdf_size:
        raise ValueError(f"Expected CDF length {scaling.cdf_size}, got {len(cdf)}")
    if any(not (0.0 <= v <= 1.0) or not np.isfinite(v) for v in cdf):
        raise ValueError("CDF values must be finite and within [0, 1]")
    if scaling.open_lower_bound and cdf[0] < 0.001 - 1e-9:
        raise ValueError(f"Open lower bound requires cdf[0] >= 0.001, got {cdf[0]}")
    if not scaling.open_lower_bound and abs(cdf[0]) > 1e-9:
        raise ValueError(f"Closed lower bound requires cdf[0] == 0.0, got {cdf[0]}")
    if scaling.open_upper_bound and cdf[-1] > 0.999 + 1e-9:
        raise ValueError(f"Open upper bound requires cdf[-1] <= 0.999, got {cdf[-1]}")
    if not scaling.open_upper_bound and abs(cdf[-1] - 1.0) > 1e-9:
        raise ValueError(f"Closed upper bound requires cdf[-1] == 1.0, got {cdf[-1]}")

    cap = max_pmf_step(scaling.cdf_size, include_wiggle_room=False) + 1e-9
    for i in range(len(cdf) - 1):
        step = cdf[i + 1] - cdf[i]
        if step < MIN_CDF_STEP - 1e-9:
            raise ValueError(
                f"Step at index {i}->{i+1} too small ({step:.8f} < {MIN_CDF_STEP})"
            )
        if step > cap:
            raise ValueError(
                f"Step at index {i}->{i+1} too large ({step:.8f} > {cap:.8f})"
            )


def cdf_quantiles(
    cdf: list[float],
    scaling: QuestionScaling,
    probs: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9),
) -> dict[float, float]:
    """Invert a Metaculus CDF to approximate nominal quantiles."""
    xs = scaling.x_axis()
    ys = np.asarray(cdf, dtype=float)
    return {p: float(np.interp(p, ys, xs)) for p in probs}


def format_axis_value(val: float, scaling: QuestionScaling, unit: str = "") -> str:
    """Human-readable formatting for numeric, discrete, or Unix-timestamp date values."""
    if scaling.is_date:
        return datetime.fromtimestamp(val, tz=timezone.utc).strftime("%Y-%m-%d")
    u = unit.strip()
    if u == "%":
        return f"{val:.1f}%"
    if u:
        return f"{val:.2f} {u}"
    return f"{val:.2f}"
