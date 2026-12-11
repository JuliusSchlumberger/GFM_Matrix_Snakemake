"""Storm-tide hydrograph per return period: the local tide plus a surge shape scaled to the level.

Main entry: `rp_hydrograph`. The surge shape is the median of the station's annual maxima of
matching empirical return period (`annual_maximum_events`, `rp_event_selection`,
`median_surge_parts`) and is laid on a high water at the station's own tide level during extremes
(`high_water_window`); studies/boundary_forcing/INPUT_ANALYSIS.md §8.3 derives and tests it.
Levels are relative to local MSL, as COAST-RP; MDT and SLR are added by the caller.
"""

import numpy as np
import pandas as pd
import scipy.signal as ss
from scipy.ndimage import maximum_filter1d

STEPS_PER_HR = 6  # 10-min, as HGRAPHER
HIGH_WATER_SEPARATION_HR = 6
SURGE_SEARCH_HR = 12  # surge maximum of an event: this close to its water-level peak
RP_WINDOW_FACTOR = 2.0
# Targets beyond the record's largest empirical RP take its LARGEST_EVENTS largest events; on a
# 46-y record this is the validated selection (RP >= 50: the events of empirical RP >= 20)
LARGEST_EVENTS = 2


def gaussian_shape(half_width_hr: float, half_window_hr: float) -> np.ndarray:
    """Gaussian surge with half width at half maximum `half_width_hr` (dur50 = 2 x half width)."""
    half = int(round(half_window_hr * STEPS_PER_HR))
    t = np.arange(-half, half + 1) / STEPS_PER_HR
    return np.exp(-np.log(2.0) * (t / half_width_hr) ** 2)


def window_maxima(tide10: np.ndarray, half_window_hr: float) -> np.ndarray:
    """Highest tide within +-half_window_hr of each 10-min step (`high_water_window`'s ceiling test)."""
    return maximum_filter1d(tide10, 2 * int(round(half_window_hr * STEPS_PER_HR)) + 1)


def high_water_window(tide10: np.ndarray, hw_idx: np.ndarray, target_m: float,
                      half_window_hr: float, ceiling_m: float | None = None,
                      maxima: np.ndarray | None = None, tolerance_m: float | None = None,
                      reference_idx: int | None = None) -> np.ndarray:
    """Return the tide on +-half_window_hr around the high water in `hw_idx` closest to target_m.

    With `tolerance_m`, of the high waters within tolerance_m of target_m the one closest in
    time to the 10-min step `reference_idx` (the closest in height where none is that close):
    points with near-equal tides then share the date, where the closest in height over a long
    series is a draw among many high waters within millimetres of the target.
    With `ceiling_m`, only high waters whose whole window stays below it qualify (all of them
    when none does), so that a surge scaled to a peak of ceiling_m sits on the centre high water.
    `maxima`: `window_maxima` of the same tide and window, when several windows are cut from it.
    """
    if tolerance_m is not None and reference_idx is None:
        raise ValueError("tolerance_m needs a reference_idx")
    half = int(round(half_window_hr * STEPS_PER_HR))
    valid = hw_idx[(hw_idx - half >= 0) & (hw_idx + half < len(tide10))]
    if valid.size == 0:
        raise ValueError("tide series shorter than the hydrograph window around every high water")
    if ceiling_m is not None:
        maxima = window_maxima(tide10, half_window_hr) if maxima is None else maxima
        below = valid[maxima[valid] < ceiling_m]
        valid = below if below.size else valid
    deviation = np.abs(tide10[valid] - target_m)
    near = valid[deviation <= tolerance_m] if tolerance_m is not None else valid[:0]
    if near.size:
        centre = int(near[np.argmin(np.abs(near - reference_idx))])
    else:
        centre = int(valid[np.argmin(deviation)])
    return tide10[centre - half: centre + half + 1]


def high_water_indices(tide10: np.ndarray) -> np.ndarray:
    """10-min positions of all tidal high waters (local maxima at least 6 h apart)."""
    return ss.find_peaks(tide10, distance=HIGH_WATER_SEPARATION_HR * STEPS_PER_HR)[0]


def annual_maximum_events(level: np.ndarray, years: np.ndarray, half_window_hr: int,
                          min_year_coverage: float = 0.8, min_window_coverage: float = 0.9) -> pd.DataFrame:
    """Annual maxima of an hourly water-level series, with their empirical return period.

    `years`: calendar year of every hour. A year counts when >= min_year_coverage of it is
    present; its maximum is kept when its +-half_window_hr window is >= min_window_coverage
    complete. Empirical RP = (n + 1) / rank among the n kept maxima. Returns centre (hour
    index), peak_m and rp_yr.
    """
    rows = []
    for year in np.unique(years):
        sel = np.flatnonzero(years == year)
        if np.isfinite(level[sel]).mean() < min_year_coverage:
            continue
        centre = int(sel[np.nanargmax(level[sel])])
        lo, hi = centre - half_window_hr, centre + half_window_hr + 1
        if lo < 0 or hi > len(level) or np.isfinite(level[lo:hi]).mean() < min_window_coverage:
            continue
        rows.append({"centre": centre, "peak_m": float(level[centre])})
    events = pd.DataFrame(rows, columns=["centre", "peak_m"])
    rank = events.peak_m.rank(ascending=False, method="first")
    return events.assign(rp_yr=(len(events) + 1) / rank)


def rp_event_selection(rp_yr: np.ndarray, target_rp_yr: float) -> np.ndarray:
    """Indices of events whose empirical RP is within RP_WINDOW_FACTOR of the target RP.

    `rp_yr` holds every annual maximum of the record, so its largest value, n + 1, is the
    record's largest empirical RP. Targets above it take the LARGEST_EVENTS largest events: the
    record holds nothing rarer, so the largest observed events give the shape.
    """
    rp_yr = np.asarray(rp_yr, dtype=float)
    if target_rp_yr > rp_yr.max():
        return np.argsort(rp_yr)[-LARGEST_EVENTS:]
    return np.flatnonzero((rp_yr > target_rp_yr / RP_WINDOW_FACTOR) & (rp_yr <= target_rp_yr * RP_WINDOW_FACTOR))


def _centred_events(windows: np.ndarray, centre_on_max: bool, search_hr: int,
                    half_window_hr: int | None) -> tuple[np.ndarray, np.ndarray, int]:
    c = windows.shape[1] // 2
    half = c if half_window_hr is None else half_window_hr
    hours = np.arange(-half, half + 1)
    events, peaks = [], []
    for w in windows:
        seg = w[c - search_hr: c + search_hr + 1]
        if not np.isfinite(seg).any():
            continue
        k = c - search_hr + int(np.nanargmax(seg)) if centre_on_max else c
        if not w[k] > 0:
            continue
        finite = np.flatnonzero(np.isfinite(w))
        events.append(np.interp(k + hours, finite, w[finite]))
        peaks.append(w[k])
    if not events:
        raise ValueError("no event with a positive surge at its peak")
    return np.vstack(events), np.array(peaks), half


def _to_10min_steps(hourly: np.ndarray, half_window_hr: int) -> np.ndarray:
    steps = np.arange(-half_window_hr * STEPS_PER_HR, half_window_hr * STEPS_PER_HR + 1) / STEPS_PER_HR
    return np.interp(steps, np.arange(-half_window_hr, half_window_hr + 1), hourly)


def median_surge_parts(windows: np.ndarray, search_hr: int = SURGE_SEARCH_HR,
                       half_window_hr: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Median positive surge shape (1 at the centre) and median negative surge (m, <= 0), 10 min.

    Events are centred as in `median_surge_shape`. Only the positive part is normalised, as only it
    is scaled to a return level: a rarer storm raises the water, it does not deepen the lows around
    it. Normalised, the background of events with a surge peak of millimetres would become drops of
    metres.
    """
    events, peaks, half = _centred_events(windows, True, search_hr, half_window_hr)
    positive = np.median(np.maximum(events, 0.0) / peaks[:, None], axis=0)
    negative_m = np.median(np.minimum(events, 0.0), axis=0)
    return _to_10min_steps(positive, half), _to_10min_steps(negative_m, half)


def rp_hydrograph(tide_window: np.ndarray, shape: np.ndarray, target_level_m: float) -> dict:
    """Storm-tide hydrograph of the per-RP generator: tide window + surge scaled to the target.

    `tide_window` and `shape` share the 10-min axis with the selected high water / surge peak
    at the centre. Returns time_hr, level and amplitude_m (surge scale).
    """
    level, amplitude = scale_to_peak(tide_window, shape, target_level_m)
    half = len(level) // 2
    return {"time_hr": np.arange(-half, half + 1) / STEPS_PER_HR, "level": level, "amplitude_m": amplitude}


def shape_kink(shape: np.ndarray) -> float:
    """Largest change of a normalised surge shape's slope between 10-min steps (fraction of the peak)."""
    return float(np.abs(np.diff(shape, n=2)).max())


def scale_to_peak(tide: np.ndarray, shape: np.ndarray, target_m: float) -> tuple[np.ndarray, float]:
    """Scale the surge so that max(tide + a * shape) = target_m; returns (hydrograph, a).

    The combined maximum need not sit at t = 0 (tide and surge peaks of different width), so
    `a` is found by bisection; a = 0 when the tide alone reaches the target.
    """
    if tide.max() >= target_m:
        return tide.copy(), 0.0
    lo, hi = 0.0, max(1.0, 2.0 * (target_m - tide.min()))
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if (tide + mid * shape).max() < target_m:
            lo = mid
        else:
            hi = mid
    a = 0.5 * (lo + hi)
    return tide + a * shape, a
