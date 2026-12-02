"""Build one tile's SFINCS elevation: DeltaDTM on land, GEBCO at sea, both on local MSL.

On dem.tif's native EPSG:4326 grid; the eikonal model reads dem.tif instead.
"""

from __future__ import annotations

import heapq
import math
import sys
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr
from numba import njit
from rasterio.fill import fillnodata
from rasterio.warp import Resampling, reproject
from scipy.ndimage import binary_dilation, distance_transform_edt, minimum_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retry_io import retry_transient_io  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from flood_model import local_msl_grid  # noqa: E402
from local_msl import msl_station_levels  # noqa: E402

LAND_CODE = 0
OCEAN_CODE = 1
LAKE_CODE = 2
RIVER_CODE = 3
LAKE_RIVER_SURFACES = ("filled", "msl", "carved")

# GEBCO bounds relative to local MSL. Storm surge never reaches deeper; deeper bathymetry only
# shrinks the CFL timestep.
MIN_BATHYMETRY_M = -10.0
# Above the sea surface: spikes from GEBCO's ~450 m resolution at the DeltaDTM transition.
MAX_OCEAN_ELEVATION_M = 0.0

# hydromt_sfincs subgrid_v_table clamps subgrid pixels below zvolmin = -20 m, while depth
# uses the unclamped elevation: unfloored land there floods spuriously. 5 m margin
# (applies to whole dem.tif pixels); all land cells, not just lake/river.
LAND_MIN_ELEVATION_M = -15.0

# fillnodata search radius (px); unreached cells fall back to the local MSL floor.
LAKE_RIVER_INTERP_MAX_SEARCH_DISTANCE_PX = 200

GEBCO_COAST_CLIP_M = 200.0  # GEBCO discarded and interpolated within this of land
GEBCO_COAST_CLIP_MAX_SEARCH_DISTANCE_PX = 50  # margin over the ~7 px (200 m / ~30 m) gap

# 2D minimum filter (not channel-direction-aware), so no bank peak blocks propagation.
LAKE_RIVER_SMOOTH_WINDOW_M = 500.0

# "carved" surface: the mouth's offset to local MSL decays upstream with this e-folding length.
LAKE_RIVER_MOUTH_EFOLD_M = 2000.0


def _fill_lake_river_elevation(
    dem_m: np.ndarray, mask: np.ndarray, transform, lat_deg: float,
    interp_max_search_distance_px: float = LAKE_RIVER_INTERP_MAX_SEARCH_DISTANCE_PX,
    smooth_window_m: float = LAKE_RIVER_SMOOTH_WINDOW_M,
) -> np.ndarray:
    # extract_dem.py flat-fills lake/river to 0.0 m: no real DeltaDTM data there
    land = mask == LAND_CODE
    lake_river = (mask == LAKE_CODE) | (mask == RIVER_CODE)
    if not lake_river.any():
        return dem_m

    fill_source = np.where(land, dem_m, np.nan).astype(np.float32)
    valid_mask = (~np.isnan(fill_source)).astype(np.uint8)
    interpolated = fillnodata(
        fill_source, mask=valid_mask, max_search_distance=interp_max_search_distance_px,
    )

    px_w_m = abs(transform.a) * 111320.0 * np.cos(np.radians(lat_deg))
    px_h_m = abs(transform.e) * 110540.0
    win_px = max(1, round(smooth_window_m / max(min(px_w_m, px_h_m), 1e-6)))
    smoothed = minimum_filter(interpolated, size=win_px)

    return np.where(lake_river, smoothed, dem_m)


@njit(cache=True)
def _sea_distance(channel, seed_rows, seed_cols, px_w, px_h):
    # Dijkstra over 8-connected channel pixels; returns (distance m, flat index of the seed it came from).
    h, w = channel.shape
    dist = np.full((h, w), np.inf, dtype=np.float32)
    root = np.full((h, w), -1, dtype=np.int32)
    diag = np.float32(math.sqrt(px_w * px_w + px_h * px_h))
    heap = [(np.float32(0.0), np.int64(0))]
    heap.pop()
    for k in range(seed_rows.size):
        r, c = seed_rows[k], seed_cols[k]
        dist[r, c] = 0.0
        root[r, c] = r * w + c
        heapq.heappush(heap, (np.float32(0.0), np.int64(r * w + c)))
    while len(heap) > 0:
        d, flat = heapq.heappop(heap)
        r = flat // w
        c = flat - r * w
        if d > dist[r, c]:
            continue
        for dr in range(-1, 2):
            for dc in range(-1, 2):
                rr, cc = r + dr, c + dc
                if (dr == 0 and dc == 0) or rr < 0 or rr >= h or cc < 0 or cc >= w or not channel[rr, cc]:
                    continue
                step = diag if (dr != 0 and dc != 0) else (px_h if dr != 0 else px_w)
                nd = np.float32(d + step)
                if nd < dist[rr, cc]:
                    dist[rr, cc] = nd
                    root[rr, cc] = root[r, c]
                    heapq.heappush(heap, (nd, np.int64(rr * w + cc)))
    return dist, root


@njit(cache=True)
def _carve_upstream(surface, dist, order):
    # `order`: reached pixels by descending distance, so every upstream neighbour is final when read.
    h, w = surface.shape
    out = surface.copy()
    for k in range(order.size):
        flat = order[k]
        r = flat // w
        c = flat - r * w
        d0 = dist[r, c]
        v = out[r, c]
        for dr in range(-1, 2):
            for dc in range(-1, 2):
                rr, cc = r + dr, c + dc
                if (dr == 0 and dc == 0) or rr < 0 or rr >= h or cc < 0 or cc >= w:
                    continue
                du = dist[rr, cc]
                if np.isfinite(du) and du > d0 and out[rr, cc] < v:
                    v = out[rr, cc]
        out[r, c] = v
    return out


def _carve_from_sea(
    surface_m: np.ndarray, msl_m: np.ndarray, lake_river: np.ndarray, ocean: np.ndarray, transform, lat_deg: float,
    efold_m: float = LAKE_RIVER_MOUTH_EFOLD_M,
) -> tuple[np.ndarray, dict]:
    # Upstream = farther from the sea along lake/river pixels (8-connected, from those touching ocean).
    seeds = lake_river & binary_dilation(ocean, structure=np.ones((3, 3), dtype=bool))
    px_w = abs(transform.a) * 111320.0 * np.cos(np.radians(lat_deg))
    px_h = abs(transform.e) * 110540.0
    rows, cols = np.nonzero(seeds)
    dist, root = _sea_distance(lake_river, rows.astype(np.int64), cols.astype(np.int64),
                               np.float32(px_w), np.float32(px_h))
    reached = np.flatnonzero(np.isfinite(dist))
    if reached.size == 0:
        return surface_m, {"n_lake_river_sea_connected": 0, "n_lake_river_lowered": 0, "lake_river_lowered_max_m": 0.0}
    order = reached[np.argsort(-dist.ravel()[reached], kind="stable")]
    carved = _carve_upstream(surface_m, dist, order)
    # Local MSL varies: a value carved down from upstream can sit below the local MSL here, which
    # would make the mouth offset negative and raise the channel.
    np.fmax(carved, msl_m, out=carved)
    flat_root = root.ravel()[reached]
    mouth_offset = carved.ravel()[flat_root] - msl_m.ravel()[flat_root]
    z = carved.ravel()[reached] - mouth_offset * np.exp(-dist.ravel()[reached].astype(np.float64) / efold_m)
    carved.ravel()[reached] = np.fmax(z, msl_m.ravel()[reached])
    lowered = surface_m.ravel()[reached] - carved.ravel()[reached]
    return carved, {"n_lake_river_sea_connected": int(reached.size),
                    "n_lake_river_lowered": int((lowered > 0.01).sum()),
                    "lake_river_lowered_max_m": float(lowered.max())}


def _fill_coastal_transition_elevation(
    gebco_corrected: np.ndarray, land_lake_river: np.ndarray, ocean: np.ndarray, transform, lat_deg: float,
    clip_m: float = GEBCO_COAST_CLIP_M,
    interp_max_search_distance_px: float = GEBCO_COAST_CLIP_MAX_SEARCH_DISTANCE_PX,
) -> tuple[np.ndarray, dict]:
    # At ~450 m the nearest GEBCO sample can already be clamped at MIN_BATHYMETRY_M,
    # so bilinear alone gives no gradual approach to shore.
    if not ocean.any():
        return gebco_corrected, {"n_coastal_transition_cells": 0}

    land = ~ocean & ~np.isnan(land_lake_river)  # land_lake_river is finite everywhere land/lake/river
    px_w_m = abs(transform.a) * 111320.0 * np.cos(np.radians(lat_deg))
    px_h_m = abs(transform.e) * 110540.0
    dist_to_land_m = distance_transform_edt(~land, sampling=(px_h_m, px_w_m))

    near_coast_ocean = ocean & (dist_to_land_m <= clip_m)
    if not near_coast_ocean.any():
        return gebco_corrected, {"n_coastal_transition_cells": 0}

    combined_pre = np.where(ocean, gebco_corrected, land_lake_river).astype(np.float32)
    fill_source = np.where(near_coast_ocean, np.nan, combined_pre)
    valid_mask = (~np.isnan(fill_source)).astype(np.uint8)
    interpolated = fillnodata(
        fill_source, mask=valid_mask, max_search_distance=interp_max_search_distance_px,
    )
    gebco_filled = np.where(near_coast_ocean, interpolated, gebco_corrected)
    return gebco_filled, {"n_coastal_transition_cells": int(near_coast_ocean.sum())}


def build_combined_elevation(
    dem_path: Path,
    mask_path: Path,
    gebco_path: Path,
    msl_stations: tuple[np.ndarray, np.ndarray],
    knn: int,
    idw_power: float,
    lake_river_surface: str = "filled",
    min_bathymetry_m: float = MIN_BATHYMETRY_M,
    max_ocean_elevation_m: float = MAX_OCEAN_ELEVATION_M,
    land_min_elevation_m: float = LAND_MIN_ELEVATION_M,
) -> tuple[np.ndarray, dict]:
    """Return the combined elevation (m, DEM datum) on dem.tif's grid plus diagnostics.

    dem.tif is int16 cm (DeltaDTM); mask.tif must be pixel-identical. The 2020 local MSL is
    production's (`flood_model.local_msl_grid` of `msl_stations`, `knn`, `idw_power`).
    GEBCO, relative to local MSL, is clipped to [min_bathymetry_m, max_ocean_elevation_m] and
    lifted onto it. Lakes and rivers: "filled" the bank-derived surface floored at local MSL,
    "msl" flat at local MSL, "carved" the filled surface of sea-connected lakes/rivers lowered so
    it never falls going upstream (no sills), with the mouth pulled to local MSL by an offset
    decaying upstream (e-folding LAKE_RIVER_MOUTH_EFOLD_M); unconnected ones stay "filled".
    Raises ValueError on a grid mismatch or no ocean cells.
    """
    if lake_river_surface not in LAKE_RIVER_SURFACES:
        raise ValueError(f"lake_river_surface must be one of {LAKE_RIVER_SURFACES}, not {lake_river_surface!r}")
    with retry_transient_io(rasterio.open, dem_path) as src:
        dem_cm = src.read(1)
        dem_nodata = src.nodata
        profile = src.profile.copy()
        transform = src.transform
        crs = src.crs
        shape = src.shape
        bounds = src.bounds
    dem_m = np.where(dem_cm == dem_nodata, np.nan, dem_cm.astype(np.float64) / 100.0)

    with retry_transient_io(rasterio.open, mask_path) as src:
        mask = src.read(1)
        if mask.shape != shape:
            raise ValueError(f"mask.tif shape {mask.shape} != dem.tif shape {shape} - expected pixel-identical grids")

    ocean = mask == OCEAN_CODE
    lake_river = (mask == LAKE_CODE) | (mask == RIVER_CODE)
    if not ocean.any():
        raise ValueError("No ocean cells (mask==1) in this tile - nothing for GEBCO to fill in")

    # Bilinear: GEBCO's 15" (~450 m) under ~30 m pixels would, with nearest, leave a
    # hard artificial cliff against DeltaDTM.
    with retry_transient_io(rasterio.open, gebco_path) as src:
        gebco_arr = np.empty(shape, dtype=np.float64)
        reproject(
            source=rasterio.band(src, 1), destination=gebco_arr,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=transform, dst_crs=crs,
            src_nodata=src.nodata, dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

    msl_m = local_msl_grid(shape, transform, *msl_stations, k=knn, idw_power=idw_power, crs=crs).astype(np.float64)
    gebco_corrected = np.clip(gebco_arr, min_bathymetry_m, max_ocean_elevation_m) + msl_m

    cy = (bounds.bottom + bounds.top) / 2.0
    carve_info = {}
    if lake_river_surface == "msl":
        lake_river_elevation = msl_m
        n_lake_river_floored = int(lake_river.sum())
    else:
        lake_river_elevation = _fill_lake_river_elevation(dem_m, mask, transform, lat_deg=cy)
        n_lake_river_floored = int(np.sum(~(lake_river_elevation[lake_river] >= msl_m[lake_river])))
        lake_river_elevation = np.fmax(lake_river_elevation, msl_m)  # fmax: unfilled (NaN) -> MSL
        if lake_river_surface == "carved":
            lake_river_elevation, carve_info = _carve_from_sea(lake_river_elevation, msl_m, lake_river, ocean,
                                                               transform, lat_deg=cy)
            n_lake_river_floored = int(np.sum(lake_river_elevation[lake_river] <= msl_m[lake_river]))

    land = mask == LAND_CODE
    land_floored = np.where(land, np.maximum(dem_m, land_min_elevation_m), dem_m)
    land_lake_river = np.where(lake_river, lake_river_elevation, land_floored)

    gebco_corrected, coastal_transition_info = _fill_coastal_transition_elevation(
        gebco_corrected, land_lake_river, ocean, transform, lat_deg=cy,
    )
    combined = np.where(ocean, gebco_corrected, land_lake_river)

    return combined, {
        "profile": profile, "transform": transform, "crs": crs,
        "msl_m_min": float(msl_m.min()), "msl_m_max": float(msl_m.max()),
        "n_ocean_nan": int(np.isnan(gebco_arr[ocean]).sum()),
        "n_floored": int(np.nansum(gebco_arr[ocean] < min_bathymetry_m)),
        "n_ceiled": int(np.nansum(gebco_arr[ocean] > max_ocean_elevation_m)),
        "n_lake_river_cells": int(lake_river.sum()),
        "n_lake_river_at_msl": n_lake_river_floored,
        "n_land_floored": int(np.nansum(dem_m[land] < land_min_elevation_m)) if land.any() else 0,
        **coastal_transition_info,
        **carve_info,
    }


def read_msl_stations(mdt_path: Path, convert_mdt: bool, static_level_m: float | None) -> tuple[np.ndarray, np.ndarray]:
    """Return (lonlat, 2020 local MSL m) per station from the MDT station file (`local_msl`)."""
    with retry_transient_io(xr.open_dataset, mdt_path) as ds:
        return msl_station_levels(ds, convert_mdt, static_level_m)


def write_elevation(out_path: Path, combined: np.ndarray, info: dict) -> None:
    """Write `combined` as float32 GeoTIFF (NaN nodata) with dem.tif's profile."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile = {**info["profile"], "dtype": "float32", "nodata": np.nan, "count": 1}
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(combined.astype(np.float32), 1)


def main() -> None:
    """Build and write elevation_combined.tif for one tile."""
    import argparse

    import yaml

    _repo_root = Path(__file__).resolve().parent.parent
    from gfm_config import msl_inputs, read_root, resolve_catalog_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile-id", required=True)
    parser.add_argument("--config", default=str(_repo_root / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--out", default=None, help="output GeoTIFF path (default: {base-dir-name}/{tile_id}/sfincs_model/elevation_combined.tif)")
    parser.add_argument("--base-dir-name", default="calibration_roughness_SFINCS", help="output root directory name under paths.root (default: calibration_roughness_SFINCS)")
    parser.add_argument("--lake-river-surface", choices=LAKE_RIVER_SURFACES, default="filled",
                        help="filled: bank-derived surface floored at local MSL; msl: flat at local MSL; "
                             "carved: filled, sea-connected channels never falling upstream, mouth at local MSL")
    args = parser.parse_args()

    config_path = Path(args.config)
    root = read_root(config_path)
    catalog_path = _repo_root / "snakemake_workflow" / "config" / "data_catalog_gfm.yml"
    flooding = yaml.safe_load(config_path.read_text(encoding="utf-8"))["simulation"]["flooding"]

    tile_dir = root / args.base_dir_name / args.tile_id / "inputs"
    combined, info = build_combined_elevation(
        tile_dir / "dem.tif", tile_dir / "mask.tif", resolve_catalog_path(catalog_path, root, "gebco"),
        read_msl_stations(*msl_inputs(config_path)), int(flooding["knn"]), float(flooding["idw_power"]),
        lake_river_surface=args.lake_river_surface,
    )

    print(f"Local MSL (DEM datum): {info['msl_m_min']:+.4f} to {info['msl_m_max']:+.4f} m")
    print(f"Ocean cells with no valid GEBCO value: {info['n_ocean_nan']}")
    print(f"Ocean cells floored at {MIN_BATHYMETRY_M:.0f} m below MSL: {info['n_floored']}")
    print(f"Ocean cells ceiled at MSL: {info['n_ceiled']}")
    print(f"Lake/river cells ({args.lake_river_surface}): {info['n_lake_river_cells']}, "
          f"at local MSL: {info['n_lake_river_at_msl']}")
    print(f"Land cells floored at {LAND_MIN_ELEVATION_M:.0f} m: {info['n_land_floored']}")
    print(f"Ocean cells within {GEBCO_COAST_CLIP_M:.0f} m of the coast: GEBCO discarded and "
          f"interpolated instead: {info['n_coastal_transition_cells']}")
    finite = combined[np.isfinite(combined)]
    print(f"Combined elevation range: {finite.min():.2f} to {finite.max():.2f} m (n={finite.size})")

    out_path = Path(args.out) if args.out else root / args.base_dir_name / args.tile_id / "sfincs_model" / "elevation_combined.tif"
    write_elevation(out_path, combined, info)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
