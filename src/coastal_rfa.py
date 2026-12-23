"""Global coastal RFA v2 return levels on the pipeline's product stations and coastline nodes.

Entry: `support_levels`. Source: Collings, Haigh and Quinn (2026), Coastal Engineering 208, 105007
(data catalog `coastal_rfa_v2`): `local_ewl` above EGM2008 at the mean sea level of 2002-2021, one
wave-setup class per point (setup = 0.2 Hs0 where exposed).
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.neighbors import BallTree

from earth import EARTH_RADIUS_KM

logger = logging.getLogger(__name__)

RFA_RPS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
# The RFA removes each record's mean over the 19-year epoch centred on 2011.5; the pipeline's 2020
# offset (slr_baseline_offset_m, regionalised) counts from AR6's 1995-2014 baseline, centred on 2005.
RFA_EPOCH_YEAR = 2011.5
AR6_BASELINE_YEAR = 2005.0
LEVEL_YEAR = 2020.0
FALL_TOLERANCE_M = 1e-3
QUERY_CHUNK = 100_000  # query points per neighbour search, bounds memory on dense coasts
IDW_NEIGHBOURS = 5
IDW_POWER = 3.0


def read_rfa(path: str | Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Points (lon, lat, setup, record_type) and their levels (points, RFA_RPS), m above EGM2008."""
    with xr.open_dataset(path) as ds:
        rps = tuple(int(r) for r in ds.return_period.values)
        if rps != RFA_RPS:
            raise ValueError(f"{path}: return periods {rps}, expected {RFA_RPS}")
        points = pd.DataFrame({"lon": ds.lon.values.astype(np.float64), "lat": ds.lat.values.astype(np.float64),
                               "setup": ds.setup_classification.values.astype(np.int8),
                               "record_type": ds.record_type.values.astype(str)})
        levels = ds.local_ewl.values.astype(np.float64)
    if levels.shape != (len(points), len(RFA_RPS)):
        raise ValueError(f"{path}: local_ewl {levels.shape}, expected (points, return_period)")
    return points, levels


def ball_tree(lon, lat) -> BallTree:
    return BallTree(_radians(lon, lat), metric="haversine")


def _radians(lon, lat) -> np.ndarray:
    return np.radians(np.column_stack([lat, lon]))


def nearest(tree: BallTree, lon, lat) -> tuple[np.ndarray, np.ndarray]:
    """Return (index, great-circle distance km) of the nearest tree point to each query point."""
    dist, idx = tree.query(_radians(lon, lat), k=1)
    return idx[:, 0], dist[:, 0] * EARTH_RADIUS_KM


def outliers(points: pd.DataFrame, rp100_m: np.ndarray, radius_km: float, threshold_m: float,
             neighbours: int) -> np.ndarray:
    """True where RP100 lies more than threshold_m from the median of same-setup-class neighbours.

    Neighbours: the `neighbours` nearest within radius_km. Points of the other setup class are left
    out: across a class switch the level steps by the setup, which is not an error.
    """
    tree = ball_tree(points.lon, points.lat)
    dist, idx = tree.query(_radians(points.lon, points.lat), k=neighbours + 1)
    setup = points.setup.to_numpy()
    same = (dist[:, 1:] * EARTH_RADIUS_KM <= radius_km) & (setup[idx[:, 1:]] == setup[:, None])
    others = np.where(same, rp100_m[idx[:, 1:]], np.nan)
    with np.errstate(all="ignore"):
        median = np.nanmedian(others, axis=1)
    return np.abs(rp100_m - median) > threshold_m


def falling(levels: np.ndarray) -> np.ndarray:
    """True where a level falls by more than FALL_TOLERANCE_M from one RP to the next."""
    return (np.diff(levels, axis=1) < -FALL_TOLERANCE_M).any(axis=1)


def repair_falling_tails(points: pd.DataFrame, levels: np.ndarray, donor_km: float) -> tuple[np.ndarray, dict]:
    """Replace each falling curve's tail by the growth of its nearest rising curve; (levels, counts).

    A return level cannot fall with RP. The RFA's falls start at RP20 or later, from blending each
    RP's regional curve separately. A curve keeps its levels up to the last RP before its first fall
    and continues with the RP-to-RP increments of the nearest rising curve with the same setup class
    and record type within donor_km (neighbours share their region's growth curve); without one, it
    stays at that level (running maximum).
    """
    out = levels.copy()
    bad = falling(levels)
    counts = {"falling": int(bad.sum()), "donor": 0, "running_max": 0}
    if not bad.any():
        return out, counts
    first_fall = np.argmax(np.diff(levels, axis=1) < -FALL_TOLERANCE_M, axis=1)
    for (setup, record), group in points.groupby(["setup", "record_type"]):
        rows = group.index.to_numpy()
        broken, donors = rows[bad[rows]], rows[~bad[rows]]
        if not len(broken):
            continue
        donor = np.full(len(broken), -1)
        if len(donors):
            idx, km = nearest(ball_tree(points.lon.to_numpy()[donors], points.lat.to_numpy()[donors]),
                              points.lon.to_numpy()[broken], points.lat.to_numpy()[broken])
            donor = np.where(km <= donor_km, donors[idx], -1)
        for row, d in zip(broken, donor):
            k = first_fall[row]
            if d >= 0:
                out[row, k + 1:] = levels[row, k] + np.cumsum(np.diff(levels[d, k:]))
                counts["donor"] += 1
            else:
                out[row] = np.maximum.accumulate(levels[row])
                counts["running_max"] += 1
    return out, counts


def gaussian_mean(tree: BallTree, values: np.ndarray, lon, lat, sigma_km: float) -> np.ndarray:
    """Gaussian-weighted mean (great circle, cut at 3 sigma) of `values` (tree points, m) per query point."""
    query = _radians(lon, lat)
    out = np.full((len(query), *values.shape[1:]), np.nan)
    for start in range(0, len(query), QUERY_CHUNK):
        near, dist = tree.query_radius(query[start:start + QUERY_CHUNK], r=3.0 * sigma_km / EARTH_RADIUS_KM,
                                       return_distance=True)
        for q, (n, d) in enumerate(zip(near, dist), start):
            if len(n):
                w = np.exp(-0.5 * (d * EARTH_RADIUS_KM / sigma_km) ** 2)
                out[q] = w @ values[n] / w.sum()
    return out


def idw(tree: BallTree, values: np.ndarray, lon, lat) -> np.ndarray:
    """Inverse-distance mean (great circle) of `values` over the IDW_NEIGHBOURS nearest tree points."""
    dist, idx = tree.query(_radians(lon, lat), k=IDW_NEIGHBOURS)
    w = 1.0 / np.maximum(dist * EARTH_RADIUS_KM, 1e-3) ** IDW_POWER
    w /= w.sum(axis=1, keepdims=True)
    return np.einsum("qk,qkm->qm", w, values[idx])


def support_levels(points: pd.DataFrame, levels: np.ndarray, lon, lat, *, sigma_km: float, coast_km: float,
                   fallback_km: float, donor_km: float, outlier_km: float, outlier_m: float,
                   outlier_neighbours: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """RFA levels (m above EGM2008) at the support points `lon`, `lat`; (levels, source, counts).

    RFA points farther than coast_km from every support point (rivers, deltas, lagoons) and outliers
    (`outliers`) are left out, falling tails repaired (`repair_falling_tails`), then each support point
    takes the Gaussian mean of the RFA points within 3 sigma_km, which smooths the steps between the
    two wave-setup classes; one without any takes the inverse-distance mean of the nearest within
    fallback_km. `source`: "rfa", "rfa_fallback" or "none" (levels NaN).
    """
    lon, lat = np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
    _, to_support_km = nearest(ball_tree(lon, lat), points.lon, points.lat)
    keep = to_support_km <= coast_km
    pts, lev = points[keep].reset_index(drop=True), levels[keep]
    bad = outliers(pts, lev[:, RFA_RPS.index(100)], outlier_km, outlier_m, outlier_neighbours)
    pts, lev = pts[~bad].reset_index(drop=True), lev[~bad]
    lev, counts = repair_falling_tails(pts, lev, donor_km)
    counts.update({"points": len(points), "beyond_coast": int((~keep).sum()), "outliers": int(bad.sum())})
    tree = ball_tree(pts.lon, pts.lat)
    out = gaussian_mean(tree, lev, lon, lat, sigma_km)
    _, near_km = nearest(tree, lon, lat)
    gap = np.isnan(out[:, 0]) & (near_km <= fallback_km)
    if gap.any():
        out[gap] = idw(tree, lev, lon[gap], lat[gap])
    source = np.where(gap, "rfa_fallback", np.where(np.isnan(out[:, 0]), "none", "rfa"))
    counts.update({"support_fallback": int(gap.sum()), "support_none": int((source == "none").sum())})
    return out, source, counts


def epoch_offset_m(baseline_offset_m: np.ndarray) -> np.ndarray:
    """Sea-level rise from the RFA's epoch to 2020: the pipeline's 2020 offset, pro rata.

    Assumes a constant rate over 2005-2020 (AR6 global mean 0.049 m over 15 years, 3.3 mm/yr).
    """
    return np.asarray(baseline_offset_m) * (LEVEL_YEAR - RFA_EPOCH_YEAR) / (LEVEL_YEAR - AR6_BASELINE_YEAR)


def local_msl_levels(egm2008_m: np.ndarray, geoid_offset_m: np.ndarray, mdt_m: np.ndarray,
                     baseline_offset_m: np.ndarray) -> np.ndarray:
    """Take RFA levels from EGM2008 to the product's local-MSL frame (levels (points, RP), terms (points,)).

    The scenario build adds MDT (+ its convention shift) + baseline_offset_m to local-MSL levels; this
    returns rfa + (N_EGM2008 - N_XGM2019e) + epoch offset - MDT - baseline_offset_m, so the scenario
    level is the RFA level on the DEM's level surface at the 2020 sea level, plus the convention shift
    where the pipeline converts the MDT (which brings it to single-site gauge levels outside cyclone
    areas: studies/coastal_rfa/gauge_scores.py). MDT NaN counts as 0, as in the scenario build.
    """
    mdt = np.nan_to_num(np.asarray(mdt_m, dtype=np.float64), nan=0.0)
    shift = np.asarray(geoid_offset_m) + epoch_offset_m(baseline_offset_m) - mdt - np.asarray(baseline_offset_m)
    return np.asarray(egm2008_m) + shift[:, None]
