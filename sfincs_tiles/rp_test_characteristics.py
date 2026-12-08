"""Compute the return-period test's tile characteristics from production's tile inputs.

Every selectable hop-0 tile of the tile grid (select_calibration_tiles.selectable_tiles): its production
inputs (dem, mask, friction, boundaries.gpkg), the storm-tide product's hydrographs and station flags
and the population raster; rp_test_sample.py draws the test's tiles from them. Writes
<root>/<base>/_analysis/tile_characteristics.csv. Tiles already in it are kept; with --shard K/N only
the missing tiles of that share of the selectable tiles are computed and added to its part file
(tile_characteristics.partKofN.csv); a run without --shard computes what is still missing and merges
the parts into the main file. read_characteristics reads main file and parts together.

Run under the gfm env:
    python rp_test_characteristics.py --config <cfg> [--base-dir-name sfincs_rp_test] [--workers 4] [--shard K/N]
"""

from __future__ import annotations

import argparse
import functools
import math
import sys
import warnings
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_paths import ANALYSIS_DIR, BOUNDARIES_FILENAME, RP_TEST_DIR_NAME, WATERLEVEL_NAME, shard  # noqa: E402
from compute_tile_drivers import connected_bathtub, forcing_drivers, tile_fields  # noqa: E402
from gfm_config import read_root, tile_inputs_root  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boundaries import scenario_name, storm_tide_hydrograph_path, storm_tide_levels_path  # noqa: E402
from config_utils import atomic_write, catalog_source_path, load_config, retry_transient_io  # noqa: E402
from event_volume import load_coast_hg  # noqa: E402
from population_grid import population_per_pixel  # noqa: E402
from process_pool import available_cpus  # noqa: E402
from rasters import WATERLEVEL_NODATA_INT16, decode_dem_cm, decode_friction_int16, decode_waterlevel_cm, grid_spacing_m  # noqa: E402

CHARACTERISTICS_NAME = "tile_characteristics.csv"
LOW_RP, MID_RP, HIGH_RP = 10, 100, 500
EDGE_BAND_M = 1000.0  # zone cells this close to the raster edge are where the flood reaches the tile's sides
SAME_STATION_DEG = 1e-4  # a boundary station and a product station this close are the same station
CHARACTERISTIC_COLUMNS = [
    "lon_deg", "lat_deg", "n_stations", "level_rp10_m", "level_rp100_m", "level_rp500_m", "level_rise_m",
    "coast_km", "zone_rp10_km2", "zone_rp500_km2", "zone_growth_km2_per_m_per_km", "enclosed_rp500_pct",
    "river_pct", "lake_pct", "friction_rp10_m_per_km", "friction_band_m_per_km", "friction_shift_m_per_km",
    "edge_rp500_pct", "tc_coast_pct", "hydrograph_range_rp10_m", "peak_hold_rp10_h", "peak_hold_rp500_h",
    "storage_inflow_ratio_rp10", "storage_inflow_ratio_rp500", "population_rp500",
]


def station_levels(stations: pd.DataFrame, return_periods: tuple[int, ...] = (LOW_RP, MID_RP, HIGH_RP)) -> pd.DataFrame:
    """Return the SLR_0 levels (m, the DEM's datum) of boundaries.gpkg's stations, a column per return period.

    NaN where a station has no level at that return period.
    """
    out = {}
    for rp in return_periods:
        column = scenario_name(f"RP{rp}", WATERLEVEL_NAME)
        if column not in stations.columns:
            raise ValueError(f"boundaries file holds no levels of scenario {column}")
        raw = stations[column].to_numpy()
        out[rp] = np.where(raw == WATERLEVEL_NODATA_INT16, np.nan, decode_waterlevel_cm(raw.astype(np.int16)))
    return pd.DataFrame(out, index=stations.index)


def level_summary(levels_m: pd.DataFrame) -> dict[str, float]:
    """Return the median level per return period and the median per-station rise from LOW_RP to HIGH_RP."""
    rise = (levels_m[HIGH_RP] - levels_m[LOW_RP]).dropna()
    return {"n_stations": int(levels_m.notna().any(axis=1).sum()),
            **{f"level_rp{rp}_m": float(levels_m[rp].median()) for rp in (LOW_RP, MID_RP, HIGH_RP)},
            "level_rise_m": float(rise.median()) if len(rise) else np.nan}


def front_inflow_m3(ground_m: np.ndarray, hydrograph_m: np.ndarray, dt_s: float, width_m: float,
                    velocity_m_s: float) -> float:
    """Return the volume (m3) coast cells on `ground_m` let in while the sea follows `hydrograph_m`.

    Each cell takes velocity x (sea - ground) x width whenever the sea stands above its ground: the
    volume cap's entry flow (event_volume.VolumeCap) without water inside pushing back.
    """
    h = np.sort(hydrograph_m[np.isfinite(hydrograph_m)])[::-1]
    if not h.size or not ground_m.size:
        return 0.0
    above = np.searchsorted(-h, -np.asarray(ground_m, dtype=np.float64), side="left")  # steps with sea > ground
    summed = np.concatenate([[0.0], np.cumsum(h)])
    depth_time_m = summed[above] - above * ground_m  # sum over those steps of sea - ground
    return float(velocity_m_s * width_m * dt_s * depth_time_m.sum())


def storage_inflow_ratio(dem_m: np.ndarray, zone: np.ndarray, front: np.ndarray, level_m: float,
                         hydrograph_m: np.ndarray, dt_s: float, cell_dx_m: float, cell_dy_m: float,
                         velocity_m_s: float) -> float:
    """Return the connected bathtub's storage at `level_m` over the volume its coast front lets in.

    `hydrograph_m` is shifted to peak at `level_m`: the product's hydrographs are relative to the
    local MSL, the boundary levels in the DEM's datum. Above 1 the storm cannot fill the bathtub.
    NaN without a zone or a hydrograph.
    """
    finite = hydrograph_m[np.isfinite(hydrograph_m)]
    if not zone.any() or not finite.size:
        return np.nan
    area_m2 = cell_dx_m * cell_dy_m
    storage_m3 = float(np.sum(level_m - dem_m[zone]) * area_m2)
    sea_m = hydrograph_m - finite.max() + level_m
    inflow_m3 = front_inflow_m3(dem_m[front], sea_m, dt_s, math.sqrt(area_m2), velocity_m_s)
    return storage_m3 / inflow_m3 if inflow_m3 > 0 else np.inf


def edge_share_pct(zone: np.ndarray, cell_dx_m: float, cell_dy_m: float, band_m: float = EDGE_BAND_M) -> float:
    """Return the share (%) of `zone` within `band_m` of the raster edge."""
    if not zone.any():
        return np.nan
    rows, cols = max(1, math.ceil(band_m / cell_dy_m)), max(1, math.ceil(band_m / cell_dx_m))
    edge = np.zeros_like(zone)
    edge[:rows], edge[-rows:], edge[:, :cols], edge[:, -cols:] = True, True, True, True
    return float(100.0 * (zone & edge).sum() / zone.sum())


def _median_hydrograph(series_m: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN steps outside every station's window
        return np.nanmedian(series_m, axis=0) if len(series_m) else np.array([])


def _hold_and_range(series_m: np.ndarray, dt_s: float) -> tuple[float, float]:
    rows = series_m[np.isfinite(series_m).any(axis=1)]
    if not len(rows):
        return np.nan, np.nan
    forcing = forcing_drivers(np.nanmax(rows, axis=1), rows.T, dt_s)
    return forcing["peak_hold_h"], forcing["surge_range_m"]


def tile_characteristics(dem_m: np.ndarray, mask: np.ndarray, friction_per_m: np.ndarray, levels_m: pd.DataFrame,
                         hydrographs_m: dict[int, np.ndarray], hydrograph_dt_s: float, cell_dx_m: float,
                         cell_dy_m: float, velocity_m_s: float, people: np.ndarray | None = None,
                         tc_flags: np.ndarray | None = None) -> dict[str, float]:
    """Return one tile's characteristics but its position.

    `levels_m`: station_levels of its boundary stations. `hydrographs_m`: per return period (LOW_RP,
    HIGH_RP) the product's series near the tile, (stations, time) in m, NaN outside a station's
    window. `people`: people per cell. `tc_flags`: flag_tc_coast of the boundary stations found in
    the product's levels.
    """
    levels = level_summary(levels_m)
    high_levels = levels_m[HIGH_RP].dropna().to_numpy()
    if not high_levels.size:
        raise ValueError(f"no boundary station has an RP{HIGH_RP} level")
    fields = tile_fields(dem_m, mask, high_levels)
    zone_high, coast = fields["zone"], fields["coast"]
    zone_low = connected_bathtub(dem_m, mask, levels[f"level_rp{LOW_RP}_m"])["zone"]
    cell_km2 = cell_dx_m * cell_dy_m / 1e6
    coast_km = float(coast.sum() * math.sqrt(cell_dx_m * cell_dy_m) / 1000.0)
    zone_low_km2, zone_high_km2 = float(zone_low.sum() * cell_km2), float(zone_high.sum() * cell_km2)
    rise_m = levels["level_rise_m"]
    growth = ((zone_high_km2 - zone_low_km2) / rise_m / coast_km
              if np.isfinite(rise_m) and rise_m > 0 and coast_km > 0 else np.nan)
    n_valid = int(fields["valid"].sum())
    rate_m_per_km = friction_per_m.astype(np.float64) * 1000.0
    band = zone_high & ~zone_low
    friction_low = float(np.median(rate_m_per_km[zone_low])) if zone_low.any() else np.nan
    friction_band = float(np.median(rate_m_per_km[band])) if band.any() else np.nan

    hold, ratio = {}, {}
    hydrograph_range_m = np.nan
    for rp in (LOW_RP, HIGH_RP):
        series = hydrographs_m.get(rp, np.empty((0, 0)))
        hold[rp], spread_m = _hold_and_range(series, hydrograph_dt_s)
        if rp == LOW_RP:
            hydrograph_range_m = spread_m
        zone = zone_low if rp == LOW_RP else zone_high
        level = levels[f"level_rp{rp}_m"]
        ratio[rp] = storage_inflow_ratio(dem_m, zone, coast & (dem_m < level), level, _median_hydrograph(series),
                                         hydrograph_dt_s, cell_dx_m, cell_dy_m, velocity_m_s)
    return {
        **levels,
        "coast_km": coast_km,
        "zone_rp10_km2": zone_low_km2,
        "zone_rp500_km2": zone_high_km2,
        "zone_growth_km2_per_m_per_km": float(growth),
        "enclosed_rp500_pct": float(100.0 * fields["enclosed"].sum() / zone_high.sum()) if zone_high.any() else np.nan,
        "river_pct": float(100.0 * fields["river"].sum() / n_valid) if n_valid else np.nan,
        "lake_pct": float(100.0 * fields["lake"].sum() / n_valid) if n_valid else np.nan,
        "friction_rp10_m_per_km": friction_low,
        "friction_band_m_per_km": friction_band,
        "friction_shift_m_per_km": friction_band - friction_low,
        "edge_rp500_pct": edge_share_pct(zone_high, cell_dx_m, cell_dy_m),
        "tc_coast_pct": float(100.0 * np.mean(tc_flags)) if tc_flags is not None and len(tc_flags) else np.nan,
        "hydrograph_range_rp10_m": float(hydrograph_range_m),
        "peak_hold_rp10_h": float(hold[LOW_RP]),
        "peak_hold_rp500_h": float(hold[HIGH_RP]),
        "storage_inflow_ratio_rp10": float(ratio[LOW_RP]),
        "storage_inflow_ratio_rp500": float(ratio[HIGH_RP]),
        "population_rp500": float(people[zone_high].sum()) if people is not None else np.nan,
    }


def match_station_flags(station_lonlat: np.ndarray, product_lonlat: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """Return the flags of the product stations at `station_lonlat` (within SAME_STATION_DEG); unmatched left out.

    boundaries.gpkg's station_index counts the scenario NetCDFs' stations, which leave out the
    Antarctic ones, so stations are matched by position, not by index.
    """
    from scipy.spatial import cKDTree

    if not len(station_lonlat) or not len(product_lonlat):
        return np.array([], dtype=flags.dtype)
    distance, index = cKDTree(product_lonlat).query(station_lonlat, distance_upper_bound=SAME_STATION_DEG)
    return flags[index[np.isfinite(distance)]]


@functools.lru_cache(maxsize=2)
def _product_flags(levels_path: str) -> tuple[np.ndarray, np.ndarray] | None:
    import xarray as xr

    with retry_transient_io(xr.open_dataset, levels_path) as ds:
        if "flag_tc_coast" not in ds:
            return None
        lonlat = np.column_stack([ds["station_x_coordinate"].values, ds["station_y_coordinate"].values])
        return lonlat.astype(np.float64), ds["flag_tc_coast"].values.astype(np.int8)


def _read_raster(path: Path) -> tuple[np.ndarray, rasterio.Affine, object, float | None]:
    with retry_transient_io(rasterio.open, path) as src:
        return src.read(1), src.transform, src.crs, src.nodata


def _one(tile_id: int, context: dict) -> dict:
    """Read one tile's inputs and return its characteristics row; only tile_id when that fails."""
    minx, miny, maxx, maxy = context["bounds"][tile_id]
    inputs = Path(context["inputs_root"]) / str(tile_id) / "inputs"
    try:
        dem_cm, transform, crs, nodata = _read_raster(inputs / "dem.tif")
        dem_m = decode_dem_cm(dem_cm)
        dem_m[dem_cm == nodata] = np.nan
        dx, dy = grid_spacing_m(transform, crs, dem_m.shape[0])
        mask = _read_raster(inputs / "mask.tif")[0]
        friction = decode_friction_int16(_read_raster(inputs / "friction.tif")[0])
        stations = retry_transient_io(gpd.read_file, inputs / BOUNDARIES_FILENAME)
        levels = station_levels(stations)
        hydrographs, dt_s = {}, np.nan
        for rp in (LOW_RP, HIGH_RP):
            # COAST-HG (storm_tide_source coast_rp) has one hydrograph for every return period.
            _, series, dt_s = retry_transient_io(load_coast_hg, context["hydrograph_path"], (minx, miny, maxx, maxy),
                                                 return_period=rp)
            hydrographs[rp] = np.where(np.isfinite(series), series, np.nan)
        product = _product_flags(context["levels_path"])
        tc_flags = None
        if product is not None:
            has_level = levels.notna().any(axis=1).to_numpy()
            lonlat = np.column_stack([stations.geometry.x.to_numpy(), stations.geometry.y.to_numpy()])[has_level]
            tc_flags = match_station_flags(lonlat, *product)
        people = population_per_pixel(context["population_path"], dem_m.shape, transform, crs,
                                      open_raster=lambda p: retry_transient_io(rasterio.open, p))[0]
        row = tile_characteristics(dem_m, mask, friction, levels, hydrographs, dt_s, dx, dy,
                                   context["velocity_m_s"], people=people, tc_flags=tc_flags)
    except (OSError, ValueError, KeyError) as e:
        print(f"tile {tile_id}: characteristics failed ({e!r})", flush=True)
        return {"tile_id": tile_id}
    return {"tile_id": tile_id, "lon_deg": (minx + maxx) / 2, "lat_deg": (miny + maxy) / 2, **row}


def _part_paths(analysis_dir: Path) -> list[Path]:
    return sorted(analysis_dir.glob(f"{Path(CHARACTERISTICS_NAME).stem}.part*of*.csv"))


def _complete(df: pd.DataFrame) -> pd.DataFrame:
    # Rows of the current column set; a failed tile (tile_id only) is computed again.
    if not set(CHARACTERISTIC_COLUMNS) <= set(df.columns):
        return df.iloc[:0].reindex(columns=["tile_id", *CHARACTERISTIC_COLUMNS])
    return df.dropna(subset=CHARACTERISTIC_COLUMNS, how="all")


def read_characteristics(analysis_dir: Path) -> pd.DataFrame:
    """Return the tile characteristics in `analysis_dir`: main file and shard parts, one row per tile, sorted."""
    paths = [analysis_dir / CHARACTERISTICS_NAME, *_part_paths(analysis_dir)]
    frames = [_complete(retry_transient_io(pd.read_csv, p)) for p in paths if p.exists()]
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame(columns=["tile_id", *CHARACTERISTIC_COLUMNS])
    out = pd.concat(frames, ignore_index=True).drop_duplicates("tile_id").sort_values("tile_id")
    return out.reset_index(drop=True)


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    retry_transient_io(atomic_write, path, lambda f: df.to_csv(f, index=False), newline="")


def update_characteristics(analysis_dir: Path, tile_ids: list[int], compute: Callable[[int], dict],
                           shard_spec: str | None, workers: int) -> tuple[Path, int]:
    """Compute the missing tiles of shard `shard_spec` of `tile_ids`; return the file written and the failures.

    With a shard the rows go to its part file, without one main file, parts and new rows to the main file.
    """
    done = read_characteristics(analysis_dir)
    kept = set(done["tile_id"].astype(int))
    todo = [t for t in shard(sorted(tile_ids), shard_spec) if t not in kept]
    print(f"{len(kept)} tile(s) already computed, {len(todo)} to compute"
          + (f" (shard {shard_spec} of {len(tile_ids)})" if shard_spec else ""), flush=True)
    if workers > 1 and len(todo) > 1:
        with ProcessPoolExecutor(min(workers, len(todo))) as ex:
            rows = list(ex.map(compute, todo, chunksize=1))
    else:
        rows = [compute(t) for t in todo]
    new = pd.DataFrame(rows).reindex(columns=["tile_id", *CHARACTERISTIC_COLUMNS])
    if shard_spec:
        k, n = shard_spec.split("/")
        path = analysis_dir / f"{Path(CHARACTERISTICS_NAME).stem}.part{k}of{n}.csv"
        held = _complete(retry_transient_io(pd.read_csv, path)) if path.exists() else new.iloc[:0]
        out = pd.concat([f for f in (held, new) if len(f)] or [new], ignore_index=True)
    else:
        path = analysis_dir / CHARACTERISTICS_NAME
        out = pd.concat([f for f in (done, new) if len(f)] or [new], ignore_index=True)
    out = out.drop_duplicates("tile_id", keep="last").sort_values("tile_id")
    _write_csv(out, path)
    n_failed = int(new[CHARACTERISTIC_COLUMNS].isna().all(axis=1).sum())
    return path, n_failed


def main() -> None:
    from select_calibration_tiles import selectable_tiles

    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(repo_root / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--base-dir-name", default=RP_TEST_DIR_NAME)
    parser.add_argument("--workers", type=int, default=None, help="default: every core this process may use")
    parser.add_argument("--shard", default=None, metavar="K/N", help="compute only every N-th selectable tile from the K-th")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(config_path)
    _, tiles, _ = selectable_tiles(config_path)
    bounds = tiles.set_index("tile_id").geometry.bounds
    context = {
        "bounds": {int(t): tuple(map(float, b)) for t, b in zip(bounds.index, bounds.to_numpy())},
        "inputs_root": str(tile_inputs_root(config_path)),
        "hydrograph_path": str(storm_tide_hydrograph_path(config)),
        "levels_path": str(storm_tide_levels_path(config, catalog_source_path(config, "coast_rp"))),
        "population_path": str(catalog_source_path(config, "population")),
        "velocity_m_s": float(config["simulation"]["flooding"]["volume_cap"]["velocity_m_s"]),
    }
    analysis = read_root(config_path) / args.base_dir_name / ANALYSIS_DIR
    path, n_failed = update_characteristics(analysis, sorted(context["bounds"]), functools.partial(_one, context=context),
                                            args.shard, args.workers or available_cpus())
    print(f"Wrote {path}")
    if n_failed:
        print(f"{n_failed} tile(s) failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
