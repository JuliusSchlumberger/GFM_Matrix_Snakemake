"""Wave setup for the storm-tide product: a share of ERA5 Hs on the skew surge, scaled by coastal exposure.

Setup at a high water is SETUP_FRACTION x the deep-water significant wave height Hs of the nearest
ERA5 wave cell (Dean and Walton, 2010; the 20 % rule of Collings et al., 2024), with no de-shoaling.
Exposure e in [0, 1] scales it per point: how open the point is to the directions the extreme high waters'
waves come from (`storm_directions`, from ERA5's mean wave direction), the largest fetch factor
min(fetch / FETCH_KM, 1) (`fetch_factors`, Gaussian-smoothed along the water) over those directions.
Entry points: `fetch_factors`, `storm_directions`, `build_wave_store`, `station_wave`.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import xarray as xr
from scipy import ndimage
from shapely import STRtree, box

from along_water import (COAST_WATER_CELL_M, COAST_WATER_SUPERSAMPLE, k_nearest_through_water, land_water_window,
                         window_bounds)
from earth import KM_PER_DEG
from process_pool import process_pool

logger = logging.getLogger(__name__)

SETUP_FRACTION = 0.2
FETCH_KM = 50.0  # Collings et al. (2024), Sect. 3.1, p. 2407
SECTOR_DEG = 10.0
N_DIRECTIONS = int(round(360.0 / SECTOR_DEG))
FETCH_CELL_M = 100.0  # OSM water at 100 m, as the coastline masks see the shore
NO_WATER_KM = 1.0  # a point with no water this close is not on the coast: no fetch in any direction
SMOOTH_SIGMA_KM = 5.0
SMOOTH_RADIUS_KM = 15.0
SMOOTH_NEIGHBOURS = 48  # ~25 points lie within SMOOTH_RADIUS_KM on the 2.4 km node spacing
SPREAD_S = 10  # cos^2s(dθ/2) directional spreading, ~±25° (Longuet-Higgins et al., 1963)
STORM_COVERAGE = 0.9  # the storm directions: the largest shares that hold this much of the storm share
EXPOSURE_BLOCK_DEG = 1.0
EXPOSURE_CHUNK = 256  # points per ray batch: chunk x directions x steps cell lookups in memory
# ERA5 variables of the wave store: name -> scale of its uint16 encoding. swh: significant height of wind
# waves and swell (m); mwd: mean wave direction, where the waves come from (degrees clockwise from north).
WAVE_SCALES = {"swh": 0.01, "mwd": 0.01}
WAVE_FILL = np.iinfo(np.uint16).max
WAVE_STORE_START = np.datetime64("1950-01-01T00:00")  # first hour of the store; ERA5 waves start here


def ray_fetch_km(water: np.ndarray, start_rc: np.ndarray, cell_m: float) -> np.ndarray:
    """(point, direction) open-water fetch (km, capped at FETCH_KM) along each direction's centre bearing.

    Direction k points to (k + 0.5) x SECTOR_DEG clockwise from north, where waves from that bearing come
    from. Rays start at each point's water cell (row, col), north up, and step one cell at a time; the fetch
    ends before the first land cell. A ray leaving the window ends there, so the window must reach FETCH_KM
    beyond every point.
    """
    angles = np.radians((np.arange(N_DIRECTIONS) + 0.5) * SECTOR_DEG)
    steps = np.arange(1, int(np.ceil(FETCH_KM * 1000.0 / cell_m)) + 1)
    dr = np.rint(-np.cos(angles)[:, None] * steps[None, :]).astype(np.int64)
    dc = np.rint(np.sin(angles)[:, None] * steps[None, :]).astype(np.int64)
    out = np.zeros((len(start_rc), N_DIRECTIONS))
    n_rows, n_cols = water.shape
    for a in range(0, len(start_rc), EXPOSURE_CHUNK):
        rc = start_rc[a:a + EXPOSURE_CHUNK]
        rows, cols = rc[:, 0, None, None] + dr[None], rc[:, 1, None, None] + dc[None]
        inside = (rows >= 0) & (rows < n_rows) & (cols >= 0) & (cols < n_cols)
        wet = water[np.clip(rows, 0, n_rows - 1), np.clip(cols, 0, n_cols - 1)] & inside
        open_steps = np.where(wet.all(axis=2), len(steps), np.argmin(wet, axis=2))
        out[a:a + EXPOSURE_CHUNK] = np.minimum(open_steps * cell_m / 1000.0, FETCH_KM)
    return out


def point_fetch_factors(water: np.ndarray, rc, points_lonlat: np.ndarray, cell_m: float) -> np.ndarray:
    """(point, direction) min(fetch / FETCH_KM, 1) from each point's nearest water cell; 0 beyond NO_WATER_KM."""
    if not water.any():
        return np.zeros((len(points_lonlat), N_DIRECTIONS))
    dist, (near_r, near_c) = ndimage.distance_transform_edt(~water, return_indices=True)
    r, c = rc(points_lonlat).T
    start = np.column_stack([near_r[r, c], near_c[r, c]])
    f = ray_fetch_km(water, start, cell_m) / FETCH_KM
    return np.where((dist[r, c] * cell_m <= NO_WATER_KM * 1000.0)[:, None], f, 0.0)


def _blocks(points_lonlat: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    block = np.floor(points_lonlat / EXPOSURE_BLOCK_DEG).astype(np.int64)
    keys, inverse = np.unique(block, axis=0, return_inverse=True)
    order = np.argsort(inverse.ravel(), kind="stable")
    groups = np.split(order, np.cumsum(np.bincount(inverse.ravel()))[:-1])
    return [((k + 0.5) * EXPOSURE_BLOCK_DEG, g) for k, g in zip(keys, groups)]


def _raw_task(args) -> tuple[np.ndarray, np.ndarray]:
    rows, lonlat, land, centre, half_km = args
    water, rc = land_water_window(land, centre[0], centre[1], half_km, FETCH_CELL_M, 1)
    return rows, point_fetch_factors(water, rc, lonlat, FETCH_CELL_M)


def _smooth_task(args) -> tuple[np.ndarray, np.ndarray]:
    rows, lonlat, src_lonlat, src_f, land, centre, half_km = args
    water, rc = land_water_window(land, centre[0], centre[1], half_km, COAST_WATER_CELL_M, COAST_WATER_SUPERSAMPLE)
    k = min(SMOOTH_NEIGHBOURS, len(src_lonlat))
    i, d = k_nearest_through_water(water, COAST_WATER_CELL_M, rc(src_lonlat), rc(lonlat), k,
                                   SMOOTH_RADIUS_KM * 1000.0)
    w = np.where(np.isfinite(d), np.exp(-0.5 * (d / (SMOOTH_SIGMA_KM * 1000.0)) ** 2), 0.0)
    with np.errstate(invalid="ignore"):
        return rows, np.einsum("pk,pkd->pd", w, src_f[i]) / w.sum(axis=1)[:, None]


def _block_land(land: np.ndarray, tree: STRtree, centre: np.ndarray, half_km: float) -> np.ndarray:
    return land[tree.query(box(*window_bounds(centre[0], centre[1], half_km)))]


def fetch_factors(points_lonlat: np.ndarray, land: np.ndarray, workers: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """(raw, smoothed) (point, direction) fetch factors in [0, 1] over the water outside the `land` polygons.

    raw: `point_fetch_factors` on FETCH_CELL_M water. smoothed: per direction, the Gaussian (SMOOTH_SIGMA_KM)
    mean of the raw factors of the points within SMOOTH_RADIUS_KM along the water (`along_water`, 500 m
    cells), each point's own included; points with no water within NO_WATER_KM stay 0 and are left out of
    their neighbours' means.
    """
    land = np.asarray(land)
    tree = STRtree(land)
    block_half_km = EXPOSURE_BLOCK_DEG / 2.0 * KM_PER_DEG
    half_km = block_half_km + FETCH_KM + 2.0 * FETCH_CELL_M / 1000.0
    raw = np.zeros((len(points_lonlat), N_DIRECTIONS))
    items = [(rows, points_lonlat[rows], _block_land(land, tree, centre, half_km), centre, half_km)
             for centre, rows in _blocks(points_lonlat)]
    logger.info("Wave exposure: fetch of %d points in %d blocks", len(points_lonlat), len(items))
    with process_pool(workers) as pool:
        for rows, f in pool.map(_raw_task, items):
            raw[rows] = f

    coastal = np.flatnonzero(raw.any(axis=1))
    smoothed = np.zeros_like(raw)
    margin_deg = SMOOTH_RADIUS_KM / KM_PER_DEG
    half_km = block_half_km + SMOOTH_RADIUS_KM + 2.0 * COAST_WATER_CELL_M / 1000.0
    items = []
    src = points_lonlat[coastal]
    for centre, rows in _blocks(src):
        rows = coastal[rows]
        lon_margin = margin_deg / max(np.cos(np.radians(abs(centre[1]) + EXPOSURE_BLOCK_DEG)), 0.05)
        near = ((np.abs(src[:, 1] - centre[1]) <= EXPOSURE_BLOCK_DEG / 2 + margin_deg)
                & (np.abs((src[:, 0] - centre[0] + 180.0) % 360.0 - 180.0) <= EXPOSURE_BLOCK_DEG / 2 + lon_margin))
        items.append((rows, points_lonlat[rows], src[near], raw[coastal][near],
                      _block_land(land, tree, centre, half_km), centre, half_km))
    logger.info("Wave exposure: smoothing %d coastal points along the water", len(coastal))
    with process_pool(workers) as pool:
        for rows, f in pool.map(_smooth_task, items):
            smoothed[rows] = f
    return raw, smoothed


def storm_directions(mwd_deg: np.ndarray, hs_m: np.ndarray) -> np.ndarray:
    """Hs-weighted share of the high waters per direction (N_DIRECTIONS, sums to 1; zeros without any).

    `mwd_deg`: mean wave direction (degrees, where the waves come from) and `hs_m` Hs of the high waters
    that set the extremes; those without either are left out.
    """
    ok = np.isfinite(mwd_deg) & np.isfinite(hs_m)
    k = np.floor(np.mod(mwd_deg[ok], 360.0) / SECTOR_DEG).astype(int) % N_DIRECTIONS
    p = np.bincount(k, weights=hs_m[ok], minlength=N_DIRECTIONS)
    return p / p.sum() if p.sum() > 0 else p


def spread(factors: np.ndarray, s: float = SPREAD_S) -> np.ndarray:
    """Fetch factors seen by waves spread cos^2s(dθ/2) around each direction (last axis, circular)."""
    n = factors.shape[-1]
    kernel = np.cos(np.radians(np.arange(n) * 360.0 / n) / 2.0) ** (2 * s)
    kernel /= kernel.sum()
    return np.real(np.fft.ifft(np.fft.fft(factors, axis=-1) * np.fft.fft(kernel), axis=-1))


def storm_mask(directions: np.ndarray, coverage: float = STORM_COVERAGE) -> np.ndarray:
    """Directions holding `coverage` of each row's storm share, largest first (all False without any)."""
    order = np.argsort(-directions, axis=-1)
    ranked = np.take_along_axis(directions, order, axis=-1)
    keep = (np.cumsum(ranked, axis=-1) - ranked < coverage) & (ranked > 0)
    mask = np.zeros_like(keep)
    np.put_along_axis(mask, order, keep, axis=-1)
    return mask


def exposure(directions: np.ndarray, factors: np.ndarray, s: float = SPREAD_S,
             coverage: float = STORM_COVERAGE) -> np.ndarray:
    """Wave exposure e: the largest spread fetch factor over the storm directions (rows of both, or one of each).

    Max rather than storm-share mean: a coast open to the directions the extreme waves come from gets full
    setup however the share splits among them. The spreading keeps a single open or blocked 10° sector
    from setting e. 0 without storm directions.
    """
    directions, factors = np.asarray(directions, dtype=float), np.asarray(factors, dtype=float)
    f = spread(factors, s) if s > 0 else factors
    return np.where(storm_mask(directions, coverage), f, 0.0).max(axis=-1)


def _cell_series(path: Path, n_hours: int) -> dict[str, np.ndarray]:
    with xr.open_dataset(path) as ds:
        t = ds["valid_time"].to_numpy().astype("datetime64[h]")
        values = {name: ds[name].to_numpy().astype(np.float64) for name in WAVE_SCALES}
    idx = (t - WAVE_STORE_START.astype("datetime64[h]")).astype(np.int64)
    out = {}
    for name, v in values.items():
        keep = (idx >= 0) & (idx < n_hours) & np.isfinite(v)
        series = np.full(n_hours, WAVE_FILL, dtype=np.uint16)
        series[idx[keep]] = np.clip(np.rint(v[keep] / WAVE_SCALES[name]), 0, WAVE_FILL - 1).astype(np.uint16)
        out[name] = series
    return out


def build_wave_store(cell_paths: list[Path], end: np.datetime64, dests: dict[str, Path], workers: int = 8) -> None:
    """Write the cells' hourly WAVE_SCALES variables from WAVE_STORE_START to `end`, one store per variable.

    dests: variable -> .npy path, each (cell, hour) uint16 in units of its WAVE_SCALES, WAVE_FILL missing.
    Reads ERA5 wave time series files (preparation/download_era5_wave_timeseries.py), one per cell.
    """
    n_hours = int((end - WAVE_STORE_START) // np.timedelta64(1, "h"))
    stores = {name: np.lib.format.open_memmap(path, mode="w+", dtype=np.uint16, shape=(len(cell_paths), n_hours))
              for name, path in dests.items()}
    with ThreadPoolExecutor(workers) as pool:
        for k, series in enumerate(pool.map(lambda p: _cell_series(p, n_hours), cell_paths)):
            for name, store in stores.items():
                store[k] = series[name]
            if k % 1000 == 0:
                logger.info("  ERA5 waves of %d/%d cells", k + 1, len(cell_paths))
    for store in stores.values():
        store.flush()


def station_wave(store_path: Path | str, name: str, row: int, start: np.datetime64, n_hours: int) -> np.ndarray:
    """Hourly values of variable `name` (WAVE_SCALES units, NaN missing) of store row `row`, n_hours from `start`."""
    store = np.load(store_path, mmap_mode="r")
    offset = int((start - WAVE_STORE_START) // np.timedelta64(1, "h"))
    out = np.full(n_hours, np.nan)
    lo, hi = max(offset, 0), min(offset + n_hours, store.shape[1])
    if hi > lo:
        v = store[row, lo:hi].astype(np.float64)
        out[lo - offset:hi - offset] = np.where(v == WAVE_FILL, np.nan, v * WAVE_SCALES[name])
    return out
