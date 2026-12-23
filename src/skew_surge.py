"""Skew surges per tidal cycle, their GPD tail, and the convolution with the tide to RP levels.

Skew surge: highest level in a tidal cycle minus the predicted high water, cycles bounded
halfway between predicted high waters (Williams et al., 2016); both maxima taken on the same
samples (hourly), so their sampling offsets cancel. A GPD on the declustered
exceedances above THRESHOLD_Q (clusters separated by more than DECLUSTER_HR between high waters;
extremal index = clusters / exceedances) with the empirical distribution below. Assuming skew surge
independent of the tide, the annual rate of a level z is
    lambda(z) = cycles per year x theta x mean over predicted high waters t_k of P(S > z - t_k).
"""

import numpy as np
from scipy.ndimage import median_filter
from scipy.stats import genpareto

from earth import HOURS_PER_YEAR
from tide_statistics import high_waters, peak_values

THRESHOLD_Q = 0.995
# 4-day storm window of Sweet et al. (2020, 2022) and Collings et al. (2024), about the length of surge
# storms (Haigh et al., 2016); in hours, so it does not depend on the tide type
DECLUSTER_HR = 96
SPIKE_M = 2.0  # GTSM residual jumps no storm produces within the SPIKE_HALF_HR median window
SPIKE_HALF_HR = 2
LEVEL_SEARCH_M = 20.0  # above the highest high water: the upper bracket of the level search


def annual_rate(rp) -> np.ndarray:
    """Annual exceedance rate -ln(1 - 1/RP) of return periods in years."""
    return -np.log1p(-1.0 / np.asarray(rp, dtype=float))


def skew_surges(total: np.ndarray, hw: np.ndarray, hw_height: np.ndarray) -> np.ndarray:
    """Skew surge per cycle around each high water; NaN where the cycle is not fully observed.

    The first and last cycles are NaN: they run to the series ends, not halfway to a neighbouring
    high water, and can hold the neighbouring (higher) high water of a mixed tide.
    """
    bounds = np.r_[0, (hw[:-1] + hw[1:]) // 2]
    peak = np.maximum.reduceat(np.where(np.isfinite(total), total, -np.inf), bounds)
    gaps = np.add.reduceat(~np.isfinite(total), bounds)
    out = np.where(gaps == 0, peak - hw_height, np.nan)
    if out.size:
        out[[0, -1]] = np.nan
    return out


def cluster_excesses(s: np.ndarray, hw_hr: np.ndarray) -> tuple[float, np.ndarray, int]:
    """Threshold, declustered cluster-maximum excesses above it and the number of exceedances.

    `hw_hr`: time (h) of each skew surge's high water, increasing.
    """
    u = float(np.quantile(s, THRESHOLD_Q))
    exc = np.flatnonzero(s > u)
    starts = np.r_[0, np.flatnonzero(np.diff(np.asarray(hw_hr)[exc]) > DECLUSTER_HR) + 1]
    return u, np.maximum.reduceat(s[exc], starts) - u, len(exc)


def surge_model(s: np.ndarray, hw_hr: np.ndarray, n_years: float, max_shape: float | None = None,
                shape: float | None = None) -> dict:
    """Empirical body + GPD tail of per-cycle skew surges, with the extremal index.

    `hw_hr`: time (h) of each skew surge's high water (`cluster_excesses`).

    `shape` fixes the GPD shape (e.g. a regionally pooled one) and fits only the scale. With
    `max_shape`, a shape above it is fixed at max_shape and the scale refitted.
    """
    u, x, n_exc = cluster_excesses(s, hw_hr)
    c, _, scale = genpareto.fit(x, floc=0)
    shape_mle = float(c)
    target = c if shape is None else shape
    if max_shape is not None and target > max_shape:
        target = max_shape
    if target != c:
        c, _, scale = genpareto.fit(x, f0=target, floc=0)
    return {"sorted": np.sort(s), "u": u, "p_u": n_exc / len(s), "shape": float(c), "scale": float(scale),
            "shape_mle": shape_mle, "theta": len(x) / n_exc, "cycles_per_yr": len(s) / n_years,
            "n_years": n_years}


def profile_loglik(x: np.ndarray, shapes: np.ndarray) -> np.ndarray:
    """GPD log-likelihood of excesses x at each of `shapes`, maximised over the scale (-inf if infeasible)."""
    xi = shapes[:, None]
    lo = np.log(np.maximum(np.where(shapes < 0, -shapes * x.max() * (1 + 1e-9), 0.0), 1e-4 * x.mean()))
    hi = np.full(len(shapes), np.log(20.0 * x.max()))

    def loglik(log_scale):
        s = np.exp(log_scale)[:, None]
        z = 1.0 + xi * x[None, :] / s
        with np.errstate(divide="ignore", invalid="ignore"):
            core = np.where(xi == 0, x[None, :] / s, (1.0 + 1.0 / xi) * np.log(z))
            v = -len(x) * np.log(s[:, 0]) - core.sum(axis=1)
        return np.where((z > 0).all(axis=1) & np.isfinite(v), v, -np.inf)

    golden = (np.sqrt(5.0) - 1.0) / 2.0  # the profile is unimodal in log scale
    for _ in range(60):
        c, d = hi - golden * (hi - lo), lo + golden * (hi - lo)
        left = loglik(c) >= loglik(d)
        hi, lo = np.where(left, d, hi), np.where(left, lo, c)
    return loglik((lo + hi) / 2.0)


def scaled(model: dict, r: float) -> dict:
    """The model of r x S for S > 0 (the negative skew surges stay as they are)."""
    srt = model["sorted"]
    return {**model, "sorted": np.sort(np.where(srt > 0, r * srt, srt)), "u": model["u"] * r if model["u"] > 0
            else model["u"], "scale": model["scale"] * r}


def shifted(model: dict, d: float) -> dict:
    """The model of S + d for S > 0 (the negative skew surges stay as they are)."""
    srt = model["sorted"]
    return {**model, "sorted": np.sort(np.where(srt > 0, srt + d, srt)), "u": model["u"] + d if model["u"] > 0
            else model["u"]}


def exceedance(model: dict, s: np.ndarray) -> np.ndarray:
    srt = model["sorted"]
    body = 1.0 - np.searchsorted(srt, s, side="right") / len(srt)
    tail = model["p_u"] * genpareto.sf(s - model["u"], model["shape"], 0, model["scale"])
    return np.where(s > model["u"], tail, body)


def skew_level(model: dict, rp: float) -> float:
    """Skew surge exceeded at a rate of -ln(1 - 1/rp) clusters per year."""
    p = float(annual_rate(rp)) / (model["cycles_per_yr"] * model["theta"] * model["p_u"])
    return float(model["u"] + genpareto.isf(p, model["shape"], 0, model["scale"])) if p < 1 else np.nan


def etc_rate(model: dict, peaks: np.ndarray, weights: np.ndarray, cycles_per_yr: float):
    """lambda(z): annual rate of level z (m) over the high waters (`tide_peaks`)."""
    return lambda z: cycles_per_yr * model["theta"] * float(np.sum(weights * exceedance(model, z - peaks)))


def level_at_rate(rate, target: float, lo: float, hi: float) -> float:
    """Level where the decreasing `rate` falls to `target` (annual), by bisection on [lo, hi]."""
    for _ in range(50):
        z = 0.5 * (lo + hi)
        lo, hi = (z, hi) if rate(z) > target else (lo, z)
    return 0.5 * (lo + hi)


def total_level(model: dict, peaks: np.ndarray, weights: np.ndarray, cycles_per_yr: float, rp: float) -> float:
    """Level (m) whose lambda(z) over the high waters (`tide_peaks`) is -ln(1 - 1/rp)."""
    return level_at_rate(etc_rate(model, peaks, weights, cycles_per_yr), float(annual_rate(rp)),
                         float(peaks.min()), float(peaks.max()) + LEVEL_SEARCH_M)


def tide_peaks(tide: np.ndarray, step_hr: float) -> tuple[np.ndarray, np.ndarray, float]:
    """High-water heights (`tide_statistics.high_waters`) binned to 1 cm (values, weights) and high waters per year."""
    h = peak_values(tide, high_waters(tide, step_hr * 3600.0))
    v, n = np.unique(np.round(h, 2), return_counts=True)
    return v, n / n.sum(), len(h) / (len(tide) * step_hr / HOURS_PER_YEAR)


def despike(g: np.ndarray) -> np.ndarray:
    """Drop hours more than SPIKE_M from their (2 SPIKE_HALF_HR + 1)-h median (NaN)."""
    med = median_filter(np.nan_to_num(g), 2 * SPIKE_HALF_HR + 1, mode="nearest")
    return np.where(np.abs(g - med) > SPIKE_M, np.nan, g)
