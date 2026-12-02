"""Run the flood-model variants for one calibration tile on SFINCS's 30 m subgrid.

Every tile runs the bathtubs, straight_line and eikonal_uniform over UNIFORM_RATES_M_PER_KM and
eikonal_landcover over FRICTION_SCALE_FACTORS (src/flood_variants.py), each capped too.
A tile's group is calibration_split.split_group. Seeds, coastline and solver settings are
production's (flood_model, config simulation.flooding), water cells at production's local MSL;
the forcing is the SFINCS run's, the volume cap takes its boundary hydrographs. No static (two-component) level: the
SFINCS runs have no separate SLR part. A capped run (correction C) reuses its base run's solve.
The solves run in parallel, one per core of the job as far as its memory allows (SOLVE_BYTES_PER_CELL).
Existing outputs are skipped.

Usage:
    python run_calibration_models.py --config <resolved_config.yml> --tile-id 1122
    python run_calibration_models.py --config <resolved_config.yml> --tile-id 1122 --run eikonal_uniform:0.1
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
import pandas as pd
import rasterio
import yaml
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from boundaries import msl_stations, static_level_inputs  # noqa: E402
from event_volume import VolumeCap  # noqa: E402
from flood_model import (  # noqa: E402
    SolveTrace, apply_volume_cap, flood_depth_dense, idw_seed_values_at, local_msl_grid,
)
from flood_variants import VARIANTS, base_variant, max_rounds, run_key, variant_flooding  # noqa: E402
from process_pool import process_pool, workers_for_memory  # noqa: E402
from rasters import WATERDEPTH_NODATA_INT16, decode_waterlevel_cm, encode_waterdepth_cm, grid_spacing_m  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_paths import (  # noqa: E402
    FRICTION_SCALE_FACTORS, INPUT_BYTES_PER_CELL, RETURN_PERIOD, RUNS_NAME, SOLVE_BYTES_PER_CELL,
    UNIFORM_RATES_M_PER_KM, WATERLEVEL_NAME, run_path,
)
from calibration_split import split_group  # noqa: E402
from gfm_config import read_root  # noqa: E402
from retry_io import retry_transient_io  # noqa: E402
from subgrid_coast import (  # noqa: E402
    LAND_CODE, NODATA_CODE, OCEAN_CODE, native_mask_on_grid, subgrid_coastline_mask,
)


def build_inputs_from_sfincs_subgrid(
    sfincs_dir: Path, native_mask_path: Path,
    friction_scale_factor: float, default_friction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, rasterio.Affine, str]:
    """Load (dem, mask, friction, transform, crs) on SFINCS's subgrid UTM grid.

    DEM NaN -> 99.0 m dry sentinel (rasters.DEM_NODATA_M). The lon/lat mask is reprojected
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
    dem = np.where(np.isnan(dem), np.float32(99.0), dem)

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
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(encoded, indexes=1)


def solver_inputs(dem: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Turn NODATA_CODE cells into dry land at 99 m for `flood_depth_dense`.

    flood_depth_dense zeroes every non-land cell, so the no-data frame would be a 0 m
    channel carrying water along the border (tile 631: Gran Bajo de San Julian flooded
    past its 20-30 m rim). Coastline and seeds still use the original mask.
    """
    nodata = mask == NODATA_CODE
    return (np.where(nodata, np.float32(99.0), dem).astype(dem.dtype),
            np.where(nodata, np.int8(LAND_CODE), mask).astype(mask.dtype))


def production_seeds(mask, transform, crs, boundaries: gpd.GeoDataFrame, knn: int, river_code: int,
                     idw_power: float):
    """Return (rows, cols, level_m) eikonal seeds on the subgrid coastline, or None if none.

    Each cell gets the inverse-distance average (weights distance^-idw_power) of its `knn` nearest
    connected stations (flood_model.idw_seed_values_at, as production), computed in lon/lat.
    """
    coast = subgrid_coastline_mask(mask, OCEAN_CODE, river_code)
    rows, cols = np.nonzero(coast)
    if len(rows) == 0:
        return None
    xs, ys = rasterio.transform.xy(transform, rows, cols)
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(np.asarray(xs), np.asarray(ys))
    st = boundaries.to_crs("EPSG:4326")
    values = decode_waterlevel_cm(st[WATERLEVEL_NAME].to_numpy())
    seeds = idw_seed_values_at(np.column_stack([lon, lat]), rows, cols,
                               np.column_stack([st.geometry.x, st.geometry.y]), values, knn, mask, OCEAN_CODE,
                               idw_power)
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


def calibration_runs() -> list[tuple[str, float | None]]:
    """Return the (variant, parameter) runs, the same on every tile.

    Both groups run every run, so each group gets the same per-run table; the runs are
    picked by calibration_results.select_runs.
    """
    runs = [(name, None) for name in BATHTUBS]
    runs += [(v, r) for v in ("straight_line", "straight_line_cap", "eikonal_uniform", "eikonal_uniform_cap")
             for r in UNIFORM_RATES_M_PER_KM]
    runs += [(v, f) for v in ("eikonal_landcover", "eikonal_landcover_cap") for f in FRICTION_SCALE_FACTORS]
    return runs


def parse_run(spec: str) -> tuple[str, float | None]:
    """Parse VARIANT[:PARAMETER]."""
    name, _, parameter = spec.partition(":")
    if name not in VARIANTS:
        raise SystemExit(f"--run {spec}: unknown variant {name!r} (one of {', '.join(VARIANTS)})")
    return name, float(parameter) if parameter else None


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
    hydro = pd.read_csv(sfincs_dir / "corrected_hydrographs.csv")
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
    return VolumeCap(*sfincs_hydrographs(sfincs_dir), velocity_m_s=float(cap_config["velocity_m_s"]),
                     n_rings=int(cap_config["n_rings"]), crs=crs)


def main() -> None:
    """Run the calibration runs (or the --run list) for one tile, skipping existing outputs."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tile-id", required=True)
    parser.add_argument("--config", required=True, help="config.yml or the base dir's resolved_config.yml")
    parser.add_argument("--base-dir-name", default="calibration_roughness_SFINCS")
    parser.add_argument("--run", action="append", default=None, metavar="VARIANT[:PARAMETER]",
                        help="run these instead (repeatable)")
    parser.add_argument("--out-dir", type=Path, default=None, help="default: the tile's outputs directory")
    parser.add_argument("--overwrite", action="store_true", help="redo outputs that already exist")
    parser.add_argument("--workers", type=int, default=None,
                        help="at most this many parallel solves (default: the job's cores, as memory allows)")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    root = read_root(Path(args.config))
    flooding = config["simulation"]["flooding"]
    river_code = int(config["tile_generation"]["river_code"])
    base_dir = root / args.base_dir_name
    tile_dir = base_dir / args.tile_id
    out_dir = args.out_dir or tile_dir / "outputs"
    sfincs_dir = tile_dir / "sfincs_model"
    group = split_group(args.tile_id)

    runs = [parse_run(spec) for spec in args.run] if args.run else calibration_runs()
    todo = [r for r in runs if args.overwrite or not run_path(out_dir, run_key(*r)).exists()]
    if not todo:
        print(f"tile {args.tile_id} ({group}): {len(runs)} run(s) already done")
        return

    boundaries = retry_transient_io(gpd.read_file, tile_dir / "inputs" / f"boundaries_{RETURN_PERIOD}_{WATERLEVEL_NAME}.gpkg")
    if boundaries.empty:
        raise SystemExit(f"tile {args.tile_id}: no station in boundaries_{RETURN_PERIOD}_{WATERLEVEL_NAME}.gpkg")
    dem, mask, base_friction, transform, crs = build_inputs_from_sfincs_subgrid(
        sfincs_dir, tile_dir / "inputs" / "mask.tif", friction_scale_factor=1.0,
        default_friction=float(flooding["default_friction"]))
    cell_dx_m, cell_dy_m = grid_spacing_m(transform, crs, dem.shape[0])
    seeds = production_seeds(mask, transform, crs, boundaries, int(flooding["knn"]), river_code,
                             float(flooding["idw_power"]))
    if seeds is None:
        raise SystemExit(f"tile {args.tile_id}: no coastline cell on the subgrid - nothing to seed")
    seed_rows, seed_cols, seed_values = seeds
    water_surface_m = local_msl_grid(dem.shape, transform, *msl_stations(static_level_inputs(config)),
                                     k=int(flooding["knn"]), idw_power=float(flooding["idw_power"]), crs=crs)
    print(f"tile {args.tile_id} ({group}): {len(todo)} run(s), {len(seed_rows)} coastline seed cell(s), levels "
          f"{seed_values.min():.2f}-{seed_values.max():.2f} m", flush=True)

    solver_dem, solver_mask = solver_inputs(dem, mask)
    runs_path = out_dir / RUNS_NAME
    all_runs = json.loads(runs_path.read_text()) if runs_path.exists() else {}
    # One solve per base run; its capped twin post-processes the same depth.
    solves: dict[tuple, list[str]] = {}
    for name, parameter in todo:
        solves.setdefault((base_variant(name), parameter), []).append(name)
    tile = {"dem": solver_dem, "mask": solver_mask, "base_friction": base_friction, "transform": transform,
            "crs": crs, "seed_rows": seed_rows, "seed_cols": seed_cols, "seed_values": seed_values,
            "cell_dx_m": cell_dx_m, "cell_dy_m": cell_dy_m, "flooding": flooding, "river_code": river_code,
            "sfincs_dir": sfincs_dir, "out_dir": out_dir, "water_surface_m": water_surface_m}
    # The solves are independent: one per core of the job, as many as fit in its memory.
    n_workers = workers_for_memory(len(solves), SOLVE_BYTES_PER_CELL * solver_dem.size,
                                   INPUT_BYTES_PER_CELL * solver_dem.size)
    if args.workers:
        n_workers = min(n_workers, args.workers)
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


class LastRoundTrace(SolveTrace):
    """Record how much the flood depth changes in the last round of each solve stopped at the cap.

    `per_outer` has one entry per outer iteration: None for a converged solve, else the cells whose
    depth changes by more than epsilon_m (all and land), their summed and their largest change (m).
    Depth, not water level: a cell first reached above its ground jumps by ~99 m in level.
    """

    def __init__(self, mask: np.ndarray, max_rounds: int, epsilon_m: float) -> None:
        self.land = mask == LAND_CODE
        self.last_round_start = 4 * (max_rounds - 1)
        self.epsilon_m = epsilon_m
        self.per_outer: list[dict | None] = []

    def solve_started(self, outer: int, depth_of) -> None:
        self.depth_of, self.n_sweeps, self.before = depth_of, 0, None

    def sweep(self, t: np.ndarray, change: float) -> None:
        # the state before the last round is the one after the sweep that ends the round before it
        self.n_sweeps += 1
        if self.n_sweeps == self.last_round_start:
            self.before = self.depth_of(-t[1:, 1:])

    def outer_done(self, outer, waterlevel, blocked, pct_newly_blocked, inner) -> None:
        if inner["converged"] or self.before is None:
            self.per_outer.append(None)
            return
        change = np.abs(self.depth_of(waterlevel) - self.before)
        changed = change > self.epsilon_m
        self.per_outer.append({"n_cells": int(changed.sum()), "n_land_cells": int((changed & self.land).sum()),
                               "depth_change_sum_m": float(change[changed].sum(dtype=np.float64)),
                               "depth_change_max_m": float(change.max())})


_TILE: dict = {}


def _set_tile(tile: dict) -> None:
    _TILE.update(tile)


def _solve(name: str, parameter: float | None, outputs: list[str]) -> list[tuple[str, dict, int]]:
    """Solve one base run on the worker's tile, write it and its capped twin; return their records."""
    t = _TILE
    flooding, oc = t["flooding"], t["flooding"]["obstacle_coupling"]
    spec = VARIANTS[name]
    v_flooding = variant_flooding(flooding, name, parameter)
    rate_m_per_m = float(v_flooding["uniform_attenuation_m_per_km"]) / 1000.0
    if spec["friction_source"] == "uniform":
        friction = np.full(t["dem"].shape, rate_m_per_m, dtype=np.float32)
    else:
        friction = t["base_friction"] * np.float32(v_flooding["friction_scale_factor"])
    solver = flooding["eikonal_solver"]
    trace = (LastRoundTrace(t["mask"], max_rounds(v_flooding), float(flooding["waterlevel_epsilon_m"]))
             if spec["model"] == "eikonal" and solver == "sweeps" else None)
    t0 = time.monotonic()
    waterdepth, diagnostics = flood_depth_dense(
        t["dem"], t["mask"], friction, t["transform"],
        seed_rows=t["seed_rows"], seed_cols=t["seed_cols"], seed_values=t["seed_values"],
        cell_dx_m=t["cell_dx_m"], cell_dy_m=t["cell_dy_m"], k=int(flooding["knn"]),
        idw_power=float(flooding["idw_power"]), ocean_code=OCEAN_CODE, river_code=t["river_code"],
        obstacle_coupling=bool(oc["enabled"]),
        max_outer_iterations=int(oc["max_outer_iterations"]),
        outer_convergence_pct=float(oc["outer_convergence_pct"]),
        max_rounds=max_rounds(v_flooding),
        waterlevel_epsilon_m=float(flooding["waterlevel_epsilon_m"]),
        model=spec["model"], eikonal_solver=solver, attenuation_m_per_m=rate_m_per_m, trace=trace,
        water_surface_m=t["water_surface_m"],
    )
    if trace is not None and trace.per_outer:
        diagnostics["last_round_per_outer"] = trace.per_outer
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
        _write_waterdepth(depth, t["transform"], t["crs"], run_path(t["out_dir"], key))
        runtime = solve_s + time.monotonic() - t1
        records.append((key, {"variant": output, "parameter": parameter,
                              "solver": _jsonable(diag), "solve_s": round(solve_s, 1),
                              "runtime_s": round(runtime, 1)}, int((depth > 0).sum())))
    return records


if __name__ == "__main__":
    main()
