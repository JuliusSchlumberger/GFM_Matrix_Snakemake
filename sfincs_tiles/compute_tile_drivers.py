"""Compute per-tile characteristics (candidate drivers of model-vs-SFINCS disagreement) over the whole tile.

Run under the gfm env:
    python compute_tile_drivers.py [--base-dir-name sfincs_comparison] [--workers 4]
Writes _analysis/tile_drivers.csv. Tiles already in it are kept (their inputs do not change between runs)
unless the file lacks a driver column, then all are recomputed. With --shard K/N only the missing
tiles of that share of the scored tiles are computed and added to its part file
(tile_drivers.partKofN.csv); a run without --shard merges the parts into the main file.
read_drivers reads main file and parts together.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_paths import (  # noqa: E402
    ANALYSIS_DIR, BASE_DIR_NAME, BOUNDARIES_FILENAME, HYDROGRAPHS_NAME, calibration_return_period,
    calibration_waterlevel_name, read_calibration_boundaries, read_hydrograph_table, shard,
)
from calibration_results import RESULT_NAME  # noqa: E402
from gfm_config import read_root  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from event_volume import spill_level  # noqa: E402
from config_utils import atomic_write, load_config, retry_transient_io  # noqa: E402
from flood_model import open_sea_mask  # noqa: E402
from lake_river_surface import LAKE_CODE, LAND_CODE, OCEAN_CODE, RIVER_CODE  # noqa: E402
from process_pool import available_cpus  # noqa: E402
from rasters import DEM_NODATA_M, WATERLEVEL_SCALE, decode_dem_cm, decode_friction_int16, grid_spacing_m  # noqa: E402

DRIVERS_NAME = "tile_drivers.csv"
ENCLOSED_DEPTH_M = 0.2  # a cell is behind a sill when its spill level is this far above its ground
PEAK_HOLD_FRACTION = 0.8  # of the hydrograph's own range, from its minimum
DRIVER_COLUMNS = ["coast_km", "bathtub_zone_km2", "reach_km", "friction_m_per_km", "river_pct", "lake_pct",
                  "overtop_coast_pct", "enclosed_pct", "land_km2", "land_pct", "coast_density_km_per_km2",
                  "zone_land_pct", "zone_depth_m", "surge_range_m", "surge_range_iqr_m", "peak_level_m",
                  "peak_level_spread_m", "peak_hold_h"]
_S8 = np.ones((3, 3), dtype=bool)


def connected_bathtub(dem_m: np.ndarray, mask: np.ndarray, level_m: float) -> dict[str, np.ndarray]:
    """Return the land, open sea, coast and connected-bathtub cells of a tile at `level_m` (DEM datum).

    zone: land below `level_m`, 8-connected to the open sea through such land; coast: land
    touching the open sea.
    """
    land = mask == LAND_CODE
    sea = open_sea_mask(mask.astype(np.int8), OCEAN_CODE)
    coast = land & ndimage.binary_dilation(sea, _S8)
    low = land & (dem_m < level_m)
    labels, _ = ndimage.label(low | sea, _S8)
    seaward = np.unique(labels[sea])
    return {"land": land, "sea": sea, "coast": coast, "zone": low & np.isin(labels, seaward[seaward > 0])}


def tile_fields(dem_m: np.ndarray, mask: np.ndarray, peak_levels_m: np.ndarray) -> dict[str, np.ndarray]:
    """Return the tile's cell classes the area drivers count, from connectivity over the whole tile.

    zone: land below the median boundary peak level, 8-connected to the open sea (the connected
    bathtub). enclosed: zone cells whose spill level (lowest level connecting them to the open
    sea, priority flood) is at least ENCLOSED_DEPTH_M above their ground, i.e. behind a sill,
    dike or ridge. coast: land touching the open sea; front: coast below the peak level.
    headroom_m: median peak level minus ground, the still-water depth a bathtub would give.
    """
    peak_m = np.median(peak_levels_m)
    bathtub = connected_bathtub(dem_m, mask, peak_m)
    land, sea, coast, zone = bathtub["land"], bathtub["sea"], bathtub["coast"], bathtub["zone"]
    enclosed = np.zeros_like(zone)
    if zone.any():
        ground = np.where(np.isfinite(dem_m), dem_m, DEM_NODATA_M).astype(np.float64)
        enclosed = zone & (spill_level(ground, sea) > ground + ENCLOSED_DEPTH_M)
    return {"coast": coast, "front": coast & (dem_m < peak_m), "zone": zone, "enclosed": enclosed,
            "valid": np.isfinite(dem_m) | (mask != LAND_CODE), "land": land & np.isfinite(dem_m),
            "lake": mask == LAKE_CODE, "river": mask == RIVER_CODE, "headroom_m": peak_m - dem_m}


def area_drivers(fields: dict[str, np.ndarray], friction_per_m: np.ndarray, cell_dx_m: float,
                 cell_dy_m: float) -> dict[str, float]:
    """Return the area drivers of the tile.

    reach_km: connected-bathtub area per km of coastline. friction_m_per_km: median unscaled
    land-cover attenuation over the bathtub zone. river_pct / lake_pct: river / lake cells per
    valid cell. overtop_coast_pct: coastline below the peak level. enclosed_pct: share of the
    bathtub zone behind a sill. land_pct: land per valid cell. coast_density_km_per_km2:
    coastline per km2 of land. zone_land_pct: share of the land in the bathtub zone.
    zone_depth_m: median bathtub depth (peak level minus ground) over the zone.
    """
    f = fields
    coast_km = f["coast"].sum() * np.sqrt(cell_dx_m * cell_dy_m) / 1000.0
    zone, n_zone, n_valid, n_land = f["zone"], int(f["zone"].sum()), int(f["valid"].sum()), int(f["land"].sum())
    zone_km2 = n_zone * cell_dx_m * cell_dy_m / 1e6
    land_km2 = n_land * cell_dx_m * cell_dy_m / 1e6
    return {
        "coast_km": float(coast_km),
        "bathtub_zone_km2": float(zone_km2),
        "reach_km": float(zone_km2 / coast_km) if coast_km > 0 else np.nan,
        "friction_m_per_km": float(np.median(friction_per_m[zone]) * 1000.0) if n_zone else np.nan,
        "river_pct": float(100.0 * f["river"].sum() / n_valid) if n_valid else np.nan,
        "lake_pct": float(100.0 * f["lake"].sum() / n_valid) if n_valid else np.nan,
        "overtop_coast_pct": float(100.0 * f["front"].sum() / f["coast"].sum()) if f["coast"].any() else np.nan,
        "enclosed_pct": float(100.0 * f["enclosed"].sum() / n_zone) if n_zone else np.nan,
        "land_km2": float(land_km2),
        "land_pct": float(100.0 * n_land / n_valid) if n_valid else np.nan,
        "coast_density_km_per_km2": float(coast_km / land_km2) if n_land else np.nan,
        "zone_land_pct": float(100.0 * n_zone / n_land) if n_land else np.nan,
        "zone_depth_m": float(np.median(f["headroom_m"][zone])) if n_zone else np.nan,
    }


def forcing_drivers(peak_levels_m: np.ndarray, hydrographs_m: np.ndarray, hydrograph_dt_s: float) -> dict[str, float]:
    """Return the drivers of the tile's SFINCS forcing (its boundary points, owned area or not).

    surge_range_m: median over boundary points of the hydrograph's max - min (tide plus surge);
    surge_range_iqr_m: its interquartile range over the points. peak_level_m: median boundary
    peak level. peak_level_spread_m: max - min of the boundary peak levels. peak_hold_h: median over
    boundary points of the longest unbroken time the hydrograph stays above
    min + PEAK_HOLD_FRACTION x (max - min) (separate high tides do not add up; relative, so a
    microtidal sea is not near its peak all record long).
    """
    hold = [_longest_run(h >= np.nanmin(h) + PEAK_HOLD_FRACTION * np.ptp(h[np.isfinite(h)])) for h in hydrographs_m.T]
    ranges = np.nanmax(hydrographs_m, axis=0) - np.nanmin(hydrographs_m, axis=0)
    q25, q75 = np.percentile(ranges, [25, 75])
    return {"surge_range_m": float(np.median(ranges)), "surge_range_iqr_m": float(q75 - q25),
            "peak_level_m": float(np.median(peak_levels_m)),
            "peak_level_spread_m": float(np.ptp(peak_levels_m)),
            "peak_hold_h": float(np.median(hold) * hydrograph_dt_s / 3600.0)}


def tile_drivers(dem_m: np.ndarray, mask: np.ndarray, friction_per_m: np.ndarray, peak_levels_m: np.ndarray,
                 hydrographs_m: np.ndarray, hydrograph_dt_s: float, cell_dx_m: float, cell_dy_m: float) -> dict[str, float]:
    """Return one tile's drivers."""
    fields = tile_fields(dem_m, mask, peak_levels_m)
    return {**area_drivers(fields, friction_per_m, cell_dx_m, cell_dy_m),
            **forcing_drivers(peak_levels_m, hydrographs_m, hydrograph_dt_s)}


def _longest_run(flags: np.ndarray) -> int:
    padded = np.concatenate([[0], flags.astype(np.int8), [0]])
    edges = np.flatnonzero(np.diff(padded))
    return int((edges[1::2] - edges[::2]).max()) if edges.size else 0


def _read_tile(tile_dir: Path, return_period: int, waterlevel_name: str) -> dict:
    with retry_transient_io(rasterio.open, tile_dir / "inputs" / "dem.tif") as src:
        dem_cm = src.read(1)
        dem = decode_dem_cm(dem_cm)
        dem[dem_cm == src.nodata] = np.nan
        dx, dy = grid_spacing_m(src.transform, src.crs, src.height)
    with retry_transient_io(rasterio.open, tile_dir / "inputs" / "mask.tif") as src:
        mask = src.read(1)
    with retry_transient_io(rasterio.open, tile_dir / "inputs" / "friction.tif") as src:
        friction = decode_friction_int16(src.read(1))
    levels = read_calibration_boundaries(tile_dir / "inputs" / BOUNDARIES_FILENAME, return_period,
                                         waterlevel_name)[waterlevel_name]  # cm
    hydro = read_hydrograph_table(tile_dir / "sfincs_model" / HYDROGRAPHS_NAME).set_index("elapsed_hr")
    inputs = {"dem_m": dem, "mask": mask, "friction_per_m": friction,
              "peak_levels_m": levels.to_numpy(dtype=float) / WATERLEVEL_SCALE,
              "hydrographs_m": hydro.to_numpy(dtype=float),
              "hydrograph_dt_s": float(np.diff(hydro.index.to_numpy(dtype=float)).mean() * 3600.0),
              "cell_dx_m": dx, "cell_dy_m": dy}
    return inputs


def _one(tile_dir: Path, return_period: int, waterlevel_name: str) -> dict:
    tid = {"tile_id": int(tile_dir.name)}
    try:
        return {**tid, **tile_drivers(**_read_tile(tile_dir, return_period, waterlevel_name))}
    except (OSError, ValueError, KeyError) as e:
        print(f"tile {tile_dir.name}: drivers failed ({e!r})", flush=True)
        return tid


def _part_paths(base: Path, name: str) -> list[Path]:
    return sorted(base.glob(f"{Path(name).stem}.part*of*.csv"))


def _complete(df: pd.DataFrame) -> pd.DataFrame:
    # Rows of the current driver set (a file written before a driver was added has none).
    if not set(DRIVER_COLUMNS) <= set(df.columns):
        return df.iloc[:0].reindex(columns=["tile_id", *DRIVER_COLUMNS])
    return df.dropna(subset=DRIVER_COLUMNS, how="all")


def read_drivers(analysis_dir: Path, name: str = DRIVERS_NAME) -> pd.DataFrame:
    """Return the drivers of `name` in `analysis_dir`: the main file and any shard parts, one row per tile."""
    frames = [_complete(pd.read_csv(p)) for p in [analysis_dir / name, *_part_paths(analysis_dir, name)]
              if p.exists()]
    if not frames:
        return pd.DataFrame(columns=["tile_id", *DRIVER_COLUMNS])
    return pd.concat(frames, ignore_index=True).drop_duplicates("tile_id").sort_values("tile_id")


def _part_with_new_rows(path: Path, new: pd.DataFrame) -> pd.DataFrame:
    held = _complete(retry_transient_io(pd.read_csv, path)) if path.exists() else new.iloc[:0]
    frames = [f for f in (held, new) if len(f)]
    if not frames:
        return new
    return pd.concat(frames, ignore_index=True).drop_duplicates("tile_id", keep="last").sort_values("tile_id")


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    retry_transient_io(atomic_write, path, lambda f: df.to_csv(f, index=False), newline="")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(repo_root / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--base-dir-name", default=BASE_DIR_NAME)
    parser.add_argument("--workers", type=int, default=None, help="default: every core this process may use")
    parser.add_argument("--shard", default=None, metavar="K/N", help="compute only every N-th missing tile from the K-th")
    args = parser.parse_args()
    args.workers = args.workers or available_cpus()

    base = read_root(Path(args.config)) / args.base_dir_name
    config = load_config(args.config)
    return_period, waterlevel_name = calibration_return_period(config), calibration_waterlevel_name(config)
    analysis = base / ANALYSIS_DIR
    done = read_drivers(analysis)
    kept = set(done["tile_id"].astype(int))
    # The share is taken of every scored tile, not of the missing ones: shards starting at different
    # times then still split the same tiles, and a rerun of a shard adds to its own part.
    scored = sorted(int(p.parent.parent.name) for p in base.glob(f"*/outputs/{RESULT_NAME}"))
    todo = [base / str(t) for t in shard(scored, args.shard) if t not in kept]
    print(f"{len(kept)} tile(s) already computed, {len(todo)} to compute"
          + (f" (shard {args.shard} of {len(scored)} scored)" if args.shard else ""), flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(_one, todo, repeat(return_period), repeat(waterlevel_name), chunksize=4))
    new = pd.DataFrame(rows) if rows else done.iloc[:0]
    if args.shard:
        kk, nn = args.shard.split("/")
        path = analysis / f"{Path(DRIVERS_NAME).stem}.part{kk}of{nn}.csv"
        out = _part_with_new_rows(path, new)
    else:
        path, out = analysis / DRIVERS_NAME, pd.concat([done, new], ignore_index=True).sort_values("tile_id")
    _write_csv(out, path)
    print(f"Wrote {path} ({len(out)} tile(s))")
    n_failed = int(new.reindex(columns=DRIVER_COLUMNS).isna().all(axis=1).sum()) if len(new) else 0
    if n_failed:
        print(f"{n_failed} tile(s) failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
