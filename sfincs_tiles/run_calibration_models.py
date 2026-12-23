"""Run the flood-model variants for one calibration tile on SFINCS's 30 m subgrid.

Every tile runs the bathtubs, straight_line and eikonal_uniform over the uniform rates and
eikonal_landcover over the friction scale factors of the calibration's sweep grid
(calibration_paths.sweep_grid of --config; src/flood_variants.py), each capped too, or only the
calibration's variants (calibration_paths.calibration_variants).
Seeds, coastline and solver settings are
production's (flood_model, config simulation.flooding), water cells on production's ground (the local
MSL, lakes and rivers on simulation.flooding.lake_river_surface with the same-hop partners' second
surfaces, resampled nearest onto the subgrid);
the forcing is the SFINCS run's, the volume cap takes its boundary hydrographs. Seeds and runs are at the
calibration's SLR scenario (calibration_paths.calibration_waterlevel_name). At SLR_0 there is no static
(two-component) level; at another scenario with slr_propagation two_component, production's static level
(MDT + 2020 offset + SLR fingerprint, boundaries.static_station_levels) floods the coast-connected land below
it, crossed at water_friction (or the uniform rate). A capped run (correction C) reuses its base run's solve.
The solves run in parallel, one per core of the job as far as its memory allows (SOLVE_BYTES_PER_CELL).
Existing outputs are skipped unless --overwrite; each raster is written to a temp file and renamed.

Usage:
    python run_calibration_models.py --config <resolved_config.yml> --tile-id 1122
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import as_completed
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.warp import Resampling, reproject

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from logs import configure_logging  # noqa: E402
from boundaries import msl_stations, static_level_inputs, static_station_levels  # noqa: E402
from config_utils import atomic_write, catalog_source_path, load_config, retry_transient_io  # noqa: E402
from eikonal_runner import compute_tile_lake_river_surface  # noqa: E402
from event_volume import VolumeCap  # noqa: E402
from flood_model import (  # noqa: E402
    apply_volume_cap, flood_depth_dense, idw_seed_values_at, local_msl_grid, seed_water_neighbours, static_level_grid,
)
from flood_variants import VARIANTS, base_variant, run_key, variant_flooding  # noqa: E402
from lake_river_surface import lake_river_cells, water_surface  # noqa: E402
from process_pool import process_pool, workers_for_memory  # noqa: E402
from rasters import (  # noqa: E402
    DEM_NODATA_M, WATERDEPTH_NODATA_INT16, decode_waterlevel_cm, encode_waterdepth_cm, grid_spacing_m,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_paths import (  # noqa: E402
    BASE_DIR_NAME, BOUNDARIES_FILENAME, HYDROGRAPHS_NAME, INPUT_BYTES_PER_CELL, RUNS_NAME, SOLVE_BYTES_PER_CELL,
    WATERLEVEL_NAME, SweepGrid, calibration_return_period, calibration_variants, calibration_waterlevel_name,
    read_calibration_boundaries, read_hydrograph_table, run_path, same_hop_surfaces, sweep_grid,
)
from subgrid_coast import (  # noqa: E402
    LAND_CODE, NODATA_CODE, OCEAN_CODE, native_mask_on_grid, subgrid_coastline_mask,
)


def build_inputs_from_sfincs_subgrid(
    sfincs_dir: Path, native_mask_path: Path,
    friction_scale_factor: float, default_friction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, rasterio.Affine, str]:
    """Load (dem, mask, friction, transform, crs) on SFINCS's subgrid UTM grid.

    DEM NaN -> the DEM_NODATA_M dry sentinel. The lon/lat mask is reprojected
    nearest; the UTM rectangle overshoots it at the corners (meridian convergence), and
    those cells get NODATA_CODE. Friction = manning_subgrid.tif / 100 * friction_scale_factor,
    NaN filled with default_friction * 100 before scaling.
    """
    dep_path = sfincs_dir / "subgrid" / "dep_subgrid.tif"
    man_path = sfincs_dir / "subgrid" / "manning_subgrid.tif"

    with retry_transient_io(rasterio.open, dep_path) as src:
        dem = src.read(1).astype(np.float32)
        transform = src.transform
        crs = src.crs
        shape = src.shape
    dem = np.where(np.isnan(dem), np.float32(DEM_NODATA_M), dem)

    with retry_transient_io(rasterio.open, man_path) as src:
        manning_n = src.read(1).astype(np.float32)
    manning_n = np.where(np.isnan(manning_n), np.float32(default_friction * 100.0), manning_n)
    friction = (manning_n / np.float32(100.0)) * np.float32(friction_scale_factor)

    mask = native_mask_on_grid(native_mask_path, transform, crs, shape)
    return dem, mask, friction, transform, crs


def _write_waterdepth(waterdepth: np.ndarray, transform, crs, output_path: Path) -> None:
    encoded = encode_waterdepth_cm(waterdepth)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff", "dtype": "int16", "count": 1,
        "height": waterdepth.shape[0], "width": waterdepth.shape[1],
        "transform": transform, "crs": crs, "nodata": WATERDEPTH_NODATA_INT16,
        "compress": "zstd", "predictor": 1, "tiled": True, "blockxsize": 512, "blockysize": 512,
    }
    atomic_write(output_path, lambda dst: dst.write(encoded, indexes=1), "w", opener=rasterio.open, **profile)


def solver_inputs(dem: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Turn NODATA_CODE cells into dry land at DEM_NODATA_M for `flood_depth_dense`.

    flood_depth_dense zeroes every non-land cell, so the no-data frame would be a 0 m
    channel carrying water along the border (tile 631: Gran Bajo de San Julian flooded
    past its 20-30 m rim). Coastline and seeds still use the original mask.
    """
    nodata = mask == NODATA_CODE
    return (np.where(nodata, np.float32(DEM_NODATA_M), dem).astype(dem.dtype),
            np.where(nodata, np.int8(LAND_CODE), mask).astype(mask.dtype))


def tile_water_surface(
    native_inputs: Path, transform, crs, mask: np.ndarray, msl: tuple[np.ndarray, np.ndarray], k: int,
    idw_power: float, settings: dict,
) -> np.ndarray:
    """Return production's ground of non-land cells on the subgrid (float32 m).

    As build_elevation.py sets SFINCS's: the local MSL (`msl` stations, `k`, `idw_power`), lakes and rivers on the surface production
    computes on the native grid (`compute_tile_lake_river_surface` with `settings` and the same-hop
    partners' second surfaces linked into `native_inputs`), resampled nearest as `native_mask_on_grid`
    resamples the mask.
    """
    native, _, _ = compute_tile_lake_river_surface(native_inputs / "dem.tif", native_inputs / "mask.tif", msl, k=k,
                                                   idw_power=idw_power, settings=settings,
                                                   same_hop_surface_paths=same_hop_surfaces(native_inputs))
    with retry_transient_io(rasterio.open, native_inputs / "dem.tif") as src:
        native_transform, native_crs = src.transform, src.crs
    on_grid = np.full(mask.shape, np.nan, dtype=np.float32)
    reproject(source=native, destination=on_grid, src_transform=native_transform, src_crs=native_crs,
              src_nodata=np.nan, dst_transform=transform, dst_crs=crs, dst_nodata=np.nan,
              resampling=Resampling.nearest)
    # Mask and surface are resampled separately: on a few lake/river edge cells (tile 598: 17 of
    # 5.6M) GDAL's nearest picks a land pixel for the surface; those take the nearest surface value.
    for r, c in zip(*np.nonzero(lake_river_cells(mask) & ~np.isfinite(on_grid))):
        r0, c0 = max(r - 2, 0), max(c - 2, 0)
        window = on_grid[r0:r + 3, c0:c + 3]
        rows, cols = np.nonzero(np.isfinite(window))
        if rows.size:
            nearest = np.argmin((rows + r0 - r) ** 2 + (cols + c0 - c) ** 2)
            on_grid[r, c] = window[rows[nearest], cols[nearest]]
    _fill_from_native(on_grid, mask, transform, crs, native, native_transform, native_crs)
    return water_surface(local_msl_grid(mask.shape, transform, *msl, k=k, idw_power=idw_power, crs=crs), mask,
                         on_grid)


def _fill_from_native(on_grid: np.ndarray, mask: np.ndarray, transform, crs, native: np.ndarray,
                      native_transform, native_crs) -> None:
    # A lake/river cell with no surface within 2 cells (tile 119: a one-pixel lake off the Mississippi delta)
    # takes the native surface nearest its centre within one native pixel. The surface's warp (NaN nodata)
    # and the mask's pick different native pixels only for centres within ~0.12 px of a pixel edge, so the
    # mask's water is the centre's pixel or a neighbour (tile 119: 263 and 4 of 267 such cells); a cell left
    # without a surface makes water_surface raise.
    rows, cols = np.nonzero(lake_river_cells(mask) & ~np.isfinite(on_grid))
    if not rows.size:
        return
    xs, ys = rasterio.transform.xy(transform, rows, cols)
    xs, ys = Transformer.from_crs(crs, native_crs, always_xy=True).transform(np.asarray(xs), np.asarray(ys))
    native_cols, native_rows = ~native_transform * (xs, ys)
    for r, c, nr, nc in zip(rows, cols, native_rows, native_cols):
        r0, c0 = max(int(np.floor(nr)) - 1, 0), max(int(np.floor(nc)) - 1, 0)
        window = native[r0:int(np.floor(nr)) + 2, c0:int(np.floor(nc)) + 2]
        wr, wc = np.nonzero(np.isfinite(window))
        if wr.size:
            nearest = np.argmin((wr + r0 + 0.5 - nr) ** 2 + (wc + c0 + 0.5 - nc) ** 2)
            on_grid[r, c] = window[wr[nearest], wc[nearest]]


def production_seeds(mask, transform, crs, boundaries: gpd.GeoDataFrame, knn: int, idw_power: float,
                     waterlevel_name: str = WATERLEVEL_NAME, land_path: Path | None = None):
    """Return (rows, cols, level_m) eikonal seeds on the subgrid coastline, or None if none.

    Each cell gets the inverse-distance average (weights distance^-idw_power) of its `knn` nearest
    stations (flood_model.idw_seed_values_at, as production), computed in lon/lat: through the water
    outside the OSM land of `land_path` where given, else in a straight line within its ocean component.
    """
    coast = subgrid_coastline_mask(mask, OCEAN_CODE)
    rows, cols = np.nonzero(coast)
    if len(rows) == 0:
        return None
    xs, ys = rasterio.transform.xy(transform, rows, cols)
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(np.asarray(xs), np.asarray(ys))
    st = boundaries.to_crs("EPSG:4326")
    values = decode_waterlevel_cm(st[waterlevel_name].to_numpy())
    cells, stations = np.column_stack([lon, lat]), np.column_stack([st.geometry.x, st.geometry.y])
    neighbours = None if land_path is None else seed_water_neighbours(cells, stations, land_path, knn)
    seeds = idw_seed_values_at(cells, rows, cols, stations, values, knn, mask, OCEAN_CODE, idw_power,
                               neighbours=neighbours)
    return rows.astype(np.int64), cols.astype(np.int64), seeds.astype(np.float32)


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if hasattr(o, "item"):
        return o.item()
    return o


BATHTUBS = ("bathtub", "bathtub_connected", "bathtub_connected_cap")


def calibration_runs(grid: SweepGrid, variants: tuple[str, ...] | None = None) -> list[tuple[str, float | None]]:
    """Return the (variant, parameter) runs of `grid`, the same on every tile; of `variants` only, if given.

    The run of each variant is picked by calibration_results.select_runs.
    """
    runs = [(name, None) for name in BATHTUBS]
    runs += [(v, r) for v in ("straight_line", "straight_line_cap", "eikonal_uniform", "eikonal_uniform_cap")
             for r in grid.uniform_rates_m_per_km]
    runs += [(v, f) for v in ("eikonal_landcover", "eikonal_landcover_cap") for f in grid.friction_scale_factors]
    return runs if variants is None else [r for r in runs if r[0] in variants]


def simulated_hours(sfincs_inp: Path) -> float:
    """Return the hours between tstart and tstop of a SFINCS input file."""
    found = dict(re.findall(r"^(tstart|tstop)\s*=\s*(\d{8} \d{6})\s*$", sfincs_inp.read_text(), flags=re.M))
    start, stop = (datetime.strptime(found[k], "%Y%m%d %H%M%S") for k in ("tstart", "tstop"))
    return (stop - start).total_seconds() / 3600.0


def sfincs_hydrographs(sfincs_dir: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the SFINCS run's boundary hydrographs: (station lonlat, series m, dt s).

    Raises ValueError where they do not span SFINCS's simulated time: the volume cap then
    would not see the event SFINCS saw.
    """
    hydro = read_hydrograph_table(sfincs_dir / HYDROGRAPHS_NAME)
    span_hr = float(hydro.elapsed_hr.iloc[-1] - hydro.elapsed_hr.iloc[0])
    simulated_hr = simulated_hours(sfincs_dir / "sfincs.inp")
    if abs(span_hr - simulated_hr) > 0.01:
        raise ValueError(f"{sfincs_dir}: hydrographs span {span_hr:g} h, SFINCS simulates {simulated_hr:g} h; "
                         "rebuild the SFINCS model (build_sfincs_tile.py)")
    points = gpd.read_file(sfincs_dir / "matched_boundary_points.gpkg").to_crs("EPSG:4326")
    series = np.vstack([hydro[str(i)].to_numpy(dtype=np.float64) for i in range(len(points))])
    return (np.column_stack([points.geometry.x, points.geometry.y]), series,
            float(np.median(np.diff(hydro.elapsed_hr))) * 3600.0)


def sfincs_volume_cap(sfincs_dir: Path, crs, cap_config: dict) -> VolumeCap:
    """Build correction C from the SFINCS run's own boundary hydrographs (matched points)."""
    return VolumeCap(*sfincs_hydrographs(sfincs_dir), velocity_m_s=float(cap_config["velocity_m_s"]), crs=crs)


def main() -> None:
    """Run the calibration runs for one tile, skipping existing outputs."""
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tile-id", required=True)
    parser.add_argument("--config", required=True, help="config.yml or the base dir's resolved_config.yml")
    parser.add_argument("--base-dir-name", default=BASE_DIR_NAME)
    parser.add_argument("--overwrite", action="store_true", help="redo outputs that already exist")
    args = parser.parse_args()

    config = load_config(args.config)
    flooding = config["simulation"]["flooding"]
    base_dir = Path(config["paths"]["root"]) / args.base_dir_name
    tile_dir = base_dir / args.tile_id
    out_dir = tile_dir / "outputs"
    sfincs_dir = tile_dir / "sfincs_model"

    return_period, waterlevel_name = calibration_return_period(config), calibration_waterlevel_name(config)
    runs = calibration_runs(sweep_grid(config), calibration_variants(config))
    todo = [r for r in runs
            if args.overwrite or not run_path(out_dir, run_key(*r), return_period, waterlevel_name).exists()]
    if not todo:
        print(f"tile {args.tile_id}: {len(runs)} run(s) already done")
        return

    boundaries = read_calibration_boundaries(tile_dir / "inputs" / BOUNDARIES_FILENAME, return_period, waterlevel_name)
    if boundaries.empty:
        raise SystemExit(f"tile {args.tile_id}: no RP{return_period}_{waterlevel_name} station in {BOUNDARIES_FILENAME}")
    dem, mask, base_friction, transform, crs = build_inputs_from_sfincs_subgrid(
        sfincs_dir, tile_dir / "inputs" / "mask.tif", friction_scale_factor=1.0,
        default_friction=float(flooding["default_friction"]))
    cell_dx_m, cell_dy_m = grid_spacing_m(transform, crs, dem.shape[0])
    seeds = production_seeds(mask, transform, crs, boundaries, int(flooding["knn"]), float(flooding["idw_power"]),
                             waterlevel_name, catalog_source_path(config, "land_polygons"))
    if seeds is None:
        raise SystemExit(f"tile {args.tile_id}: no coastline cell on the subgrid - nothing to seed")
    seed_rows, seed_cols, seed_values = seeds
    water_surface_m = tile_water_surface(
        tile_dir / "inputs", transform, crs, mask, msl_stations(static_level_inputs(config)), int(flooding["knn"]),
        float(flooding["idw_power"]), flooding["lake_river_surface"])
    print(f"tile {args.tile_id}: {len(todo)} run(s), {len(seed_rows)} coastline seed cell(s), levels "
          f"{seed_values.min():.2f}-{seed_values.max():.2f} m", flush=True)

    solver_dem, solver_mask = solver_inputs(dem, mask)
    runs_path = out_dir / RUNS_NAME
    all_runs = json.loads(runs_path.read_text()) if runs_path.exists() else {}
    # One solve per base run; its capped twin post-processes the same depth.
    solves: dict[tuple, list[str]] = {}
    for name, parameter in todo:
        solves.setdefault((base_variant(name), parameter), []).append(name)
    static_level = None
    if waterlevel_name != WATERLEVEL_NAME and flooding["slr_propagation"] == "two_component":
        if any(VARIANTS[name]["cap"] for name, _ in todo):
            raise SystemExit("the volume cap of a calibration run takes no static level: run uncapped variants")
        static_level = static_level_grid(
            dem.shape, transform, *static_station_levels(**static_level_inputs(config), return_period=f"RP{return_period}",
                                                         waterlevel_name=waterlevel_name),
            k=int(flooding["knn"]), idw_power=float(flooding["idw_power"]), crs=crs)
    tile = {"dem": solver_dem, "mask": solver_mask, "base_friction": base_friction, "transform": transform,
            "crs": crs, "seed_rows": seed_rows, "seed_cols": seed_cols, "seed_values": seed_values,
            "cell_dx_m": cell_dx_m, "cell_dy_m": cell_dy_m, "flooding": flooding,
            "sfincs_dir": sfincs_dir, "out_dir": out_dir, "water_surface_m": water_surface_m,
            "return_period": return_period, "waterlevel_name": waterlevel_name, "static_level": static_level}
    # The solves are independent: one per core of the job, as many as fit in its memory.
    n_workers = workers_for_memory(len(solves), SOLVE_BYTES_PER_CELL * solver_dem.size,
                                   INPUT_BYTES_PER_CELL * solver_dem.size)
    print(f"tile {args.tile_id}: {len(solves)} solve(s) on {n_workers} worker(s), {solver_dem.size / 1e6:.1f} Mcells",
          flush=True)
    with process_pool(n_workers, initializer=_set_tile, initargs=(tile,)) as pool:
        futures = [pool.submit(_solve, *run, outputs) for run, outputs in solves.items()]
        for future in as_completed(futures):
            for key, record, n_flooded in future.result():
                all_runs[key] = record
                runs_path.write_text(json.dumps(dict(sorted(all_runs.items())), indent=1))
                print(f"tile {args.tile_id}: {key} - {n_flooded} flooded cell(s), {record['runtime_s']:.0f} s",
                      flush=True)


_TILE: dict = {}


def _set_tile(tile: dict) -> None:
    _TILE.update(tile)


def _solve(name: str, parameter: float | None, outputs: list[str]) -> list[tuple[str, dict, int]]:
    """Solve one base run on the worker's tile, write it and its capped twin; return their records."""
    t = _TILE
    flooding = t["flooding"]
    spec = VARIANTS[name]
    v_flooding = variant_flooding(flooding, name, parameter)
    rate_m_per_m = float(v_flooding["uniform_attenuation_m_per_km"]) / 1000.0
    if spec["friction_source"] == "uniform":
        friction = np.full(t["dem"].shape, rate_m_per_m, dtype=np.float32)
        water_friction_m_per_m = rate_m_per_m
    else:
        friction = t["base_friction"] * np.float32(v_flooding["friction_scale_factor"])
        water_friction_m_per_m = float(flooding["water_friction"]) * float(v_flooding["friction_scale_factor"])
    static = {} if t["static_level"] is None else {"static_level": t["static_level"],
                                                   "water_friction_m_per_m": water_friction_m_per_m}
    t0 = time.monotonic()
    waterdepth, diagnostics = flood_depth_dense(
        t["dem"], t["mask"], friction, t["transform"],
        seed_rows=t["seed_rows"], seed_cols=t["seed_cols"], seed_values=t["seed_values"],
        cell_dx_m=t["cell_dx_m"], cell_dy_m=t["cell_dy_m"], k=int(flooding["knn"]),
        idw_power=float(flooding["idw_power"]), ocean_code=OCEAN_CODE,
        waterlevel_epsilon_m=float(flooding["waterlevel_epsilon_m"]),
        model=spec["model"], attenuation_m_per_m=rate_m_per_m,
        water_surface_m=t["water_surface_m"], **static,
    )
    solve_s = time.monotonic() - t0
    records = []
    for output in outputs:
        t1 = time.monotonic()
        depth, diag = waterdepth, diagnostics
        if VARIANTS[output]["cap"]:
            cap_config = variant_flooding(flooding, output, parameter)["volume_cap"]
            depth, cap_diag = apply_volume_cap(
                waterdepth, t["dem"], t["mask"], t["seed_rows"], t["seed_cols"], t["seed_values"],
                sfincs_volume_cap(t["sfincs_dir"], t["crs"], cap_config), t["transform"],
                t["cell_dx_m"], t["cell_dy_m"], spec["model"], water_surface_m=t["water_surface_m"])
            diag = {**diagnostics, **cap_diag, "base_run": run_key(name, parameter)}
        key = run_key(output, parameter)
        _write_waterdepth(depth, t["transform"], t["crs"],
                          run_path(t["out_dir"], key, t["return_period"], t["waterlevel_name"]))
        runtime = solve_s + time.monotonic() - t1
        records.append((key, {"variant": output, "parameter": parameter,
                              "solver": _jsonable(diag), "solve_s": round(solve_s, 3),
                              "runtime_s": round(runtime, 3)}, int((depth > 0).sum())))
    return records


if __name__ == "__main__":
    main()
