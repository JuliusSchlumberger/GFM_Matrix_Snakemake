"""SFINCS forced at the eikonal's coastline cells (variant C1 of docs/findings/sfincs_coast_boundary.md).

Boundary cells (msk 2) are the coastline cells of the native mask coarsened to the SFINCS grid:
ocean next to land, lake or river in sea reaching the domain edge (subgrid_coast.subgrid_coastline_mask),
or, with an offset of k cells, the open-sea cells k cells (8-connected) seaward of them, the sea in
between active. The rest of that sea is inactive, everything else active. Each boundary cell's series peaks at
production's seed level (`production_seed_levels`, nearest seed) with the blended hydrograph shape
(`blended_shapes`), its first hours blended in from the cell's local MSL, where every ocean cell
starts (`initial_levels`, `spin_up`). The forcing points are thinned, then densified until SFINCS's own
two-point interpolation reproduces every boundary cell's series within INTERP_TOL_M. Used by
build_sfincs_tile.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from pyproj import Transformer
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_paths import BOUNDARIES_FILENAME, WATERLEVEL_NAME, read_calibration_boundaries  # noqa: E402
from subgrid_coast import NODATA_CODE, OCEAN_CODE, domain_edge, open_sea, subgrid_coastline_mask  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_utils import retry_transient_io  # noqa: E402
from flood_model import coastline_mask, idw_seed_values_at, seed_water_neighbours  # noqa: E402
from earth import EARTH_RADIUS_KM  # noqa: E402
from event_volume import COAST_HG_VARIABLE, GENERATOR_VARIABLE  # noqa: E402
from rasters import decode_waterlevel_cm  # noqa: E402

OCEAN_FRACTION_MIN = 0.5
MSK_INACTIVE, MSK_ACTIVE, MSK_BOUNDARY = 0, 1, 2
THIN_BLOCK_CELLS = 4  # first guess: one forcing point per 4 x 4 block of SFINCS cells
INTERP_TOL_M = 0.05   # max |SFINCS-interpolated - own series| over the window, per boundary cell
MAX_DENSIFY_ROUNDS = 50
BLEND_CHUNK = 2000    # boundary cells per blending chunk (memory: chunk x knn x time steps)
MAX_MATCH_KM = 55.0  # ~0.5 deg of latitude; the hydrograph stations are dense along real coastline


def coarsen_mask(mask: np.ndarray, factor: int, ocean_code: int = OCEAN_CODE) -> np.ndarray:
    """Coarsen a class mask by `factor`: ocean where >= OCEAN_FRACTION_MIN of the block is ocean.

    Other blocks take their most frequent non-ocean class. Trailing rows/columns that do not fill
    a block are dropped.
    """
    h, w = (mask.shape[0] // factor) * factor, (mask.shape[1] // factor) * factor
    blocks = mask[:h, :w].reshape(h // factor, factor, w // factor, factor).transpose(0, 2, 1, 3)
    blocks = blocks.reshape(h // factor, w // factor, factor * factor).astype(np.int64)
    ocean = (blocks == ocean_code).mean(axis=2) >= OCEAN_FRACTION_MIN
    non_ocean = [c for c in np.unique(blocks) if c != ocean_code]
    if not non_ocean:
        return np.full(ocean.shape, ocean_code, dtype=mask.dtype)
    counts = np.stack([(blocks == c).sum(axis=2) for c in non_ocean], axis=2)
    out = np.asarray(non_ocean)[counts.argmax(axis=2)]
    return np.where(ocean, ocean_code, out).astype(mask.dtype)


def coast_msk(mask: np.ndarray, offset_cells: int = 0, ocean_code: int = OCEAN_CODE) -> np.ndarray:
    """Return SFINCS msk: boundary 2, open sea beyond it and no-data 0, else 1.

    The boundary is the coastline (`offset_cells` 0) or the open-sea cells at chessboard distance
    `offset_cells` from it; open sea closer than that is active, and boundary too where it meets
    the domain edge or no-data (else a wall). Ocean bodies that do not reach the domain edge
    (unresolved lagoons) stay active and unforced, as in the eikonal.
    """
    sea = open_sea(mask, ocean_code)
    coast = subgrid_coastline_mask(mask, ocean_code, sea)
    msk = np.full(mask.shape, MSK_ACTIVE, dtype=np.int8)
    msk[sea | (mask == NODATA_CODE)] = MSK_INACTIVE
    if offset_cells == 0:
        msk[coast] = MSK_BOUNDARY
        return msk
    dist = ndimage.distance_transform_cdt(~coast, metric="chessboard")
    band = sea & (dist < offset_cells)
    msk[band] = MSK_ACTIVE
    msk[(sea & (dist == offset_cells)) | (band & domain_edge(mask))] = MSK_BOUNDARY
    return msk


def initial_levels(mask: np.ndarray, msk: np.ndarray, msl_m: np.ndarray, ocean_code: int = OCEAN_CODE) -> np.ndarray:
    """Return zsini: local MSL `msl_m` (m) on every active ocean cell of `msk`, NaN elsewhere.

    Boundary cells, the open sea inside them and unresolved lagoons start at MSL. Land, lakes and
    rivers start dry: lakes and rivers stand on production's lake/river surface, and MSL on a
    mixed cell would wet its land pixels below MSL.
    """
    return np.where((mask == ocean_code) & (msk != MSK_INACTIVE), msl_m, np.nan).astype(np.float32)


def spin_up(series: np.ndarray, elapsed_hr: np.ndarray, start_m: np.ndarray, ramp_hr: float) -> np.ndarray:
    """Blend each series (n, t) in from `start_m` (n,) over its first `ramp_hr` hours.

    start + w (series - start), w rising from 0 to 1 as a half-cosine: a series starts at rest at
    `start_m`, meets its hydrograph with the hydrograph's own slope and stays between the two, so
    it neither jumps, kinks nor overshoots. Later steps are the series unchanged.
    """
    t = elapsed_hr - elapsed_hr[0]
    if not 0.0 <= ramp_hr <= t[-1]:
        raise ValueError(f"the start ramp must lie within the series' {t[-1]:g} h, got {ramp_hr} h")
    out = series.copy()
    k = t < ramp_hr
    w = (1.0 - np.cos(np.pi * t[k] / ramp_hr)) / 2.0
    out[:, k] = start_m[:, None] + w * (series[:, k] - start_m[:, None])
    return out


def sfincs_interpolation(cell_xy: np.ndarray, point_xy: np.ndarray, point_series: np.ndarray) -> np.ndarray:
    """Return each cell's series as SFINCS builds it from the forcing points.

    SFINCS v2.4.0 (sfincs_boundaries.f90, find_boundary_indices): the two nearest points by
    straight-line distance in model coordinates, point 1 weighted dst2 / (dst1 + dst2).
    """
    if len(point_xy) == 1:
        return np.repeat(point_series, len(cell_xy), axis=0)
    d, j = cKDTree(point_xy).query(cell_xy, k=2)
    total = d.sum(axis=1)
    w1 = np.where(total > 0, d[:, 1] / np.where(total > 0, total, 1.0), 1.0)
    return w1[:, None] * point_series[j[:, 0]] + (1.0 - w1)[:, None] * point_series[j[:, 1]]


def choose_points(cell_xy: np.ndarray, rows: np.ndarray, cols: np.ndarray, series: np.ndarray,
                  block: int = THIN_BLOCK_CELLS, tol_m: float = INTERP_TOL_M) -> tuple[np.ndarray, int, float]:
    """Return (cell indices used as forcing points, densify rounds, max interpolation error m).

    Start with one point per `block` x `block` cells (the cell nearest the block's mean position),
    then add every cell whose SFINCS-interpolated series (`sfincs_interpolation`) differs from its
    own by more than `tol_m` at any time, until none does.
    """
    blocks = pd.DataFrame({"b": (rows // block) * (cols.max() + 1) + cols // block,
                           "x": cell_xy[:, 0], "y": cell_xy[:, 1]})
    centre = blocks.groupby("b")[["x", "y"]].transform("mean").to_numpy()
    blocks["d"] = np.hypot(*(cell_xy - centre).T)
    chosen = np.zeros(len(cell_xy), dtype=bool)
    chosen[blocks.groupby("b")["d"].idxmin().to_numpy()] = True
    for rounds in range(1, MAX_DENSIFY_ROUNDS + 1):
        idx = np.flatnonzero(chosen)
        err = np.abs(sfincs_interpolation(cell_xy, cell_xy[idx], series[idx]) - series).max(axis=1)
        bad = err > tol_m
        if not bad.any():
            return idx, rounds, float(err.max())
        chosen |= bad
    raise RuntimeError(f"forcing points did not converge in {MAX_DENSIFY_ROUNDS} rounds")


def read_hydrographs(nc_path: Path, return_period: int,
                     rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (lon, lat, series (n, t) m above local MSL, hours from the storm peak (t,)).

    Product: the `return_period` (years) series, +-72 h around the peak (all NaN at a point without
    hydrographs), of its stations and coastline nodes. COAST-HG (one shape for every return period):
    149 h, every station's peak at the same step. `rows` (`hydrograph_rows`) reads only those points.
    """
    with retry_transient_io(xr.open_dataset, nc_path) as ds:
        lon, lat = ds.station_x_coordinate.values, ds.station_y_coordinate.values
        rows = np.arange(len(lon)) if rows is None else rows
        if GENERATOR_VARIABLE not in ds:
            series, times = ds[COAST_HG_VARIABLE].isel(stations=rows).values, ds.time.values
            times = times - times[int(np.nanargmax(np.nanmean(series, axis=0)))]
        else:
            series = ds[GENERATOR_VARIABLE].sel(return_period=return_period).isel(stations=rows).values
            series = series.astype(np.float64)
            times = ds.time.values.astype("timedelta64[m]")  # xarray versions differ in decoding it
    return lon[rows], lat[rows], series, times / np.timedelta64(1, "h")


def hydrograph_rows(nc_path: Path, lonlat: np.ndarray, knn: int) -> np.ndarray:
    """Rows of the hydrograph file among the `knn` nearest of any position in `lonlat`, sorted.

    Every position has the same blending neighbours (`blended_shapes`) among these rows as among all,
    so a tile reads its own few hundred of the product's ~480,000 stations and coastline nodes.
    """
    with retry_transient_io(xr.open_dataset, nc_path) as ds:
        hg_lonlat = np.column_stack([ds.station_x_coordinate.values, ds.station_y_coordinate.values])
    return np.unique(_neighbours(lonlat, hg_lonlat, knn)[1])

def common_window(series: np.ndarray) -> slice:
    """Return the time steps in which every row of `series` has data.

    A shorter series has no levels outside its window: holding its end level instead would flood
    the land below it for days.
    """
    steps = np.flatnonzero(np.isfinite(series).all(axis=0))
    if steps.size < 2 or steps[-1] - steps[0] + 1 != steps.size:
        raise ValueError("the hydrograph stations have no unbroken common window")
    return slice(int(steps[0]), int(steps[-1]) + 1)

def production_seed_levels(tile_dir: Path, seed_rule: dict, return_period: int,
                           waterlevel_name: str = WATERLEVEL_NAME) -> tuple[np.ndarray, np.ndarray]:
    """Return ((n, 2) lon/lat, (n,) level_m) of production's eikonal seeds on the tile's native mask.

    As flood_model.flood_depth_dense seeds a production tile: coastline_mask cells, each the IDW
    (k = seed_rule["knn"], weights distance^-seed_rule["idw_power"]) of every
    RP<return_period>_<waterlevel_name> row of the tile's boundaries.gpkg (stations and coastline
    nodes): through the water outside the OSM land of seed_rule["land_path"] where given
    (flood_model.seed_water_neighbours), else in a straight line within its own ocean component.
    """
    with retry_transient_io(rasterio.open, tile_dir / "inputs" / "mask.tif") as src:
        mask, transform = src.read(1), src.transform
    rows, cols = np.nonzero(coastline_mask(mask, ocean_code=OCEAN_CODE))
    if not len(rows):
        raise ValueError(f"{tile_dir}: no coastline cell in inputs/mask.tif - nothing to take the forcing from")
    stations_gpkg = tile_dir / "inputs" / BOUNDARIES_FILENAME
    st = read_calibration_boundaries(stations_gpkg, return_period, waterlevel_name)
    if st.empty:
        raise ValueError(f"{stations_gpkg}: no RP{return_period}_{waterlevel_name} station")
    # cell centres, as rasterio.transform.xy
    c, r = cols + 0.5, rows + 0.5
    cells = np.column_stack([transform.c + transform.a * c + transform.b * r,
                             transform.f + transform.d * c + transform.e * r])
    station_levels = decode_waterlevel_cm(st[waterlevel_name].to_numpy())
    stations = np.column_stack([st.geometry.x, st.geometry.y])
    knn = int(seed_rule["knn"])
    neighbours = (seed_water_neighbours(cells, stations, seed_rule["land_path"], knn)
                  if seed_rule.get("land_path") else None)
    levels = idw_seed_values_at(cells, rows, cols, stations, station_levels, knn, mask, OCEAN_CODE,
                                float(seed_rule["idw_power"]), neighbours=neighbours)
    return cells, levels

def level_at_nearest_seed(points_lonlat: np.ndarray, seed_lonlat: np.ndarray,
                          seed_levels: np.ndarray) -> np.ndarray:
    """Return the level of each point's nearest seed (longitude scaled by cos(latitude))."""
    scale = np.array([np.cos(np.radians(np.mean(seed_lonlat[:, 1]))), 1.0])
    _, j = cKDTree(seed_lonlat * scale).query(points_lonlat * scale)
    return seed_levels[j]

def peak_relative_shapes(hg: np.ndarray) -> np.ndarray:
    """Return each hydrograph (n, t) minus its own peak (float64, max 0; NaN where it has no data)."""
    hg = hg.astype(np.float64)
    return hg - np.fmax.reduce(hg, axis=1, keepdims=True)

def _sphere_xyz_km(lonlat: np.ndarray) -> np.ndarray:
    lon, lat = np.radians(lonlat).T
    return EARTH_RADIUS_KM * np.column_stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])

def _neighbours(lonlat: np.ndarray, hg_lonlat: np.ndarray, knn: int) -> tuple[np.ndarray, np.ndarray]:
    # Straight-line distance on the sphere, so a position has the same neighbours in any batch.
    k = min(knn, len(hg_lonlat))
    d, j = cKDTree(_sphere_xyz_km(hg_lonlat)).query(_sphere_xyz_km(lonlat), k=k)
    return d.reshape(len(lonlat), k), j.reshape(len(lonlat), k)

def stations_used(lonlat: np.ndarray, hg_lonlat: np.ndarray, knn: int) -> np.ndarray:
    """Return the stations blended at any position; a position with none near counts its nearest."""
    d, j = _neighbours(lonlat, hg_lonlat, knn)
    near = d <= MAX_MATCH_KM
    near[:, 0] = True
    return np.unique(j[near])

def blended_shapes(lonlat: np.ndarray, hg_lonlat: np.ndarray, shapes: np.ndarray, knn: int,
                   idw_power: float) -> dict[str, np.ndarray]:
    """IDW-blend the peak-relative `shapes` of each position's `knn` nearest stations.

    Weights distance^-idw_power over the stations within MAX_MATCH_KM. Returns "shape" (n, t; maximum 0 also where the blended stations peak at
    different times), "nearest" station index, "nearest_km" and "n_used"; a position with n_used
    0 has an all-zero shape. `shapes` is finite for every station used (`common_window`).
    """
    d, j = _neighbours(lonlat, hg_lonlat, knn)
    near = d <= MAX_MATCH_KM
    w = np.where(near, np.maximum(d, 1e-6) ** -idw_power, 0.0)
    has = near.any(axis=1)
    w[has] /= w[has].sum(axis=1, keepdims=True)
    # Stations beyond MAX_MATCH_KM may have no data in the window: weight 0, not 0 x NaN.
    shape = np.einsum("pk,pkt->pt", w, np.where(near[:, :, None], shapes[j], 0.0))
    return {"shape": shape - shape.max(axis=1, keepdims=True), "nearest": j[:, 0],
            "nearest_km": np.round(d[:, 0], 1), "n_used": near.sum(axis=1)}


def _cell_shapes(lonlat: np.ndarray, hg_lonlat: np.ndarray, shapes: np.ndarray, knn: int,
                 idw_power: float) -> dict[str, np.ndarray]:
    parts = [blended_shapes(lonlat[s:s + BLEND_CHUNK], hg_lonlat, shapes, knn, idw_power)
             for s in range(0, len(lonlat), BLEND_CHUNK)]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    far = out["n_used"] == 0  # no station within MAX_MATCH_KM: the nearest one's shape all the same
    out["shape"][far] = shapes[out["nearest"][far]]
    return out


def coast_forcing(msk: np.ndarray, transform, crs, tile_dir: Path, seed_rule: dict, hydrograph_nc: Path,
                  msl_m: np.ndarray, *, return_period: int, ramp_hr: float,
                  waterlevel_name: str = WATERLEVEL_NAME) -> tuple[gpd.GeoDataFrame, pd.DataFrame, dict]:
    """Build the forcing of the msk-2 cells of `msk` (SFINCS grid `transform`, `crs`) at `return_period`.

    Seed levels are the `return_period` (years) ones at SLR scenario `waterlevel_name`, the
    hydrograph shapes the `return_period` ones, so an SLR scenario lifts the whole series. The series cover
    the whole hydrographs, the window all stations used have data for, their first `ramp_hr` hours
    blended in from the cell's local MSL `msl_m` (m, on the msk grid; `spin_up`). Returns
    (forcing points EPSG:4326, hydrographs: elapsed_hr from the window's start + one column per
    point, stats).
    """
    rows, cols = np.nonzero(msk == MSK_BOUNDARY)
    c, r = cols + 0.5, rows + 0.5
    cell_xy = np.column_stack([transform.c + transform.a * c + transform.b * r,
                               transform.f + transform.d * c + transform.e * r])
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(cell_xy[:, 0], cell_xy[:, 1])
    lonlat = np.column_stack([lon, lat])
    seed_lonlat, seed_levels = production_seed_levels(tile_dir, seed_rule, return_period, waterlevel_name)
    level = level_at_nearest_seed(lonlat, seed_lonlat, seed_levels).astype(np.float64)

    knn, power = int(seed_rule["knn"]), float(seed_rule["idw_power"])
    hg_rows = hydrograph_rows(hydrograph_nc, lonlat, knn)
    hg_lon, hg_lat, hg, peak_hr = read_hydrographs(hydrograph_nc, return_period, hg_rows)
    hg_lonlat = np.column_stack([hg_lon, hg_lat])
    used = stations_used(lonlat, hg_lonlat, knn)
    window = common_window(hg[used])
    shapes = peak_relative_shapes(hg[:, window])
    cell = _cell_shapes(lonlat, hg_lonlat, shapes, knn, power)
    window_hr = peak_hr[window] - peak_hr[window][0]
    msl = msl_m[rows, cols].astype(np.float64)
    series = spin_up(cell["shape"] + level[:, None], window_hr, msl, ramp_hr)
    idx, rounds, max_err = choose_points(cell_xy, rows, cols, series)

    point_shapes = _cell_shapes(lonlat[idx], hg_lonlat, shapes, knn, power)["shape"]
    hydro = pd.DataFrame(spin_up(point_shapes + level[idx, None], window_hr, msl[idx], ramp_hr).T)
    hydro.insert(0, "elapsed_hr", window_hr)
    points = gpd.GeoDataFrame(
        {"kind": "coast", "row": rows[idx], "col": cols[idx], "seed_level_m": level[idx],
         "hydrograph_station": hg_rows[cell["nearest"][idx]], "hydrograph_dist_km": cell["nearest_km"][idx],
         "n_hydrographs": cell["n_used"][idx]},
        geometry=gpd.points_from_xy(lonlat[idx, 0], lonlat[idx, 1]), crs="EPSG:4326")
    longest = np.isfinite(hg[used]).any(axis=0)
    stats = {"window_start_hr": float(peak_hr[window][0]), "window_end_hr": float(peak_hr[window][-1]),
             "start_ramp_hr": float(ramp_hr),
             "longest_station_hr": float(np.ptp(peak_hr[longest])), "n_boundary_cells": len(rows), "n_forcing_points": len(idx), "densify_rounds": rounds,
             "max_interp_error_m": round(max_err, 4), "seed_m_min": float(level.min()), "seed_m_max": float(level.max()),
             "msl_m_min": float(msl.min()), "msl_m_max": float(msl.max()),
             "n_cells_no_station_within_cap": int((cell["n_used"] == 0).sum())}
    return points, hydro, stats
