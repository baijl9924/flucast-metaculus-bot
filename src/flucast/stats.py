"""Exact probability distributions and proper scoring rules (stdlib + numpy only)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

FLUSIGHT_QUANTILES: tuple[float, ...] = (
    0.01,
    0.025,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    0.975,
    0.99,
)


def norm_cdf(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_pdf(x: float) -> float:
    """Standard normal PDF."""
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for regularized incomplete beta (Lentz's algorithm)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError("Beta parameters a and b must be positive")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(x: float, df: float, loc: float = 0.0, scale: float = 1.0) -> float:
    """Student-t CDF with degrees of freedom df, location, and positive scale."""
    if df <= 0.0 or scale <= 0.0:
        raise ValueError("df and scale must be positive")
    if math.isinf(df):
        return norm_cdf((x - loc) / scale)
    z = (x - loc) / scale
    if z == 0.0:
        return 0.5
    t2 = z * z
    ib = betainc(0.5 * df, 0.5, df / (df + t2))
    return 1.0 - 0.5 * ib if z > 0.0 else 0.5 * ib


def student_t_pdf(x: float, df: float, loc: float = 0.0, scale: float = 1.0) -> float:
    """Student-t PDF."""
    if df <= 0.0 or scale <= 0.0:
        raise ValueError("df and scale must be positive")
    if math.isinf(df):
        return norm_pdf((x - loc) / scale) / scale
    z = (x - loc) / scale
    ln_c = (
        math.lgamma(0.5 * (df + 1.0))
        - math.lgamma(0.5 * df)
        - 0.5 * math.log(df * math.pi)
        - math.log(scale)
    )
    return math.exp(ln_c - 0.5 * (df + 1.0) * math.log1p((z * z) / df))


def weighted_quantile(
    values: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray,
    probs: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Weighted empirical quantiles via linear interpolation on midpoint CDF."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    p = np.asarray(probs, dtype=float)
    if v.size == 0 or v.size != w.size:
        raise ValueError("values and weights must be non-empty and equal length")
    if np.any(w < 0) or float(w.sum()) <= 0:
        raise ValueError("weights must be non-negative with positive sum")
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cdf = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(p, cdf, v)


def crps_from_samples(samples: np.ndarray, y: float) -> float:
    """Exact empirical CRPS: E|X - y| - 0.5 E|X - X'| in O(n log n)."""
    x = np.sort(np.asarray(samples, dtype=float))
    n = x.size
    if n == 0:
        raise ValueError("samples must be non-empty")
    term1 = float(np.mean(np.abs(x - y)))
    if n == 1:
        return term1
    # E|X - X'| = (2 / n^2) * sum_i x_i * (2*i - n + 1) for 0-indexed sorted x
    idx = np.arange(n, dtype=float)
    term2 = float(np.sum(x * (2.0 * idx - n + 1.0))) / (n * n)
    return term1 - term2


def weighted_interval_score(
    quantiles: Sequence[float] | np.ndarray,
    probs: Sequence[float] | np.ndarray,
    y: float,
) -> float:
    """Official CDC FluSight Weighted Interval Score (WIS), strictly proper.

    Equivalent to (2 / (2K + 1)) * (0.5 * |y - m| + sum_k IS_{alpha_k}(l_k, u_k, y)).
    """
    q = np.asarray(quantiles, dtype=float)
    p = np.asarray(probs, dtype=float)
    if q.size != p.size or q.size == 0:
        raise ValueError("quantiles and probs must have matching non-empty length")
    q_map = {round(float(prob), 6): float(val) for prob, val in zip(p, q)}
    median = q_map.get(0.5, float(np.interp(0.5, p, q)))
    total = 0.5 * abs(y - median)
    pairs = 0
    for prob in sorted(q_map):
        if prob >= 0.5:
            break
        upper_prob = round(1.0 - prob, 6)
        if upper_prob in q_map:
            alpha = 2.0 * prob
            lo = q_map[prob]
            hi = q_map[upper_prob]
            width = hi - lo
            penalty = (2.0 / alpha) * (
                (lo - y) if y < lo else ((y - hi) if y > hi else 0.0)
            )
            total += 0.5 * alpha * (width + penalty)
            pairs += 1
    return total / (pairs + 0.5)


def log_score_from_samples(
    samples: np.ndarray,
    y: float,
    bandwidth: float | None = None,
    floor: float = -10.0,
) -> float:
    """Silverman Gaussian KDE log predictive density at observation y."""
    x = np.asarray(samples, dtype=float)
    n = x.size
    if n < 2:
        raise ValueError("need at least 2 samples for KDE log score")
    std = float(np.std(x, ddof=1))
    iqr = float(np.percentile(x, 75) - np.percentile(x, 25))
    sigma = min(std, iqr / 1.34) if iqr > 0 else std
    if bandwidth is None:
        bw = max(0.9 * max(sigma, 1e-3) * (n ** -0.2), 0.15)
    else:
        bw = max(bandwidth, 1e-3)
    z = (y - x) / bw
    # log-sum-exp for numerical stability
    log_k = -0.5 * z * z - math.log(bw) - 0.5 * math.log(2.0 * math.pi)
    m = float(np.max(log_k))
    lpd = m + math.log(float(np.mean(np.exp(log_k - m))))
    return max(lpd, floor)


def paired_block_bootstrap(
    diffs: Sequence[float] | np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap CI and one-sided p-value for mean(model - baseline) < 0."""
    d = np.asarray(diffs, dtype=float)
    n = d.size
    if n == 0:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = d[idx].mean(axis=1)
    return {
        "mean_diff": float(d.mean()),
        "ci_low": float(np.percentile(boot_means, 2.5)),
        "ci_high": float(np.percentile(boot_means, 97.5)),
        "p_value": float(np.mean(boot_means >= 0.0)),
    }
