"""Score eikonal variants against the existing SFINCS RP100 calibration results, per tile.

Variants: land-cover-indexed rate (fsf sweep), uniform attenuation (critique 2), basin volume
cap A (critique 3). Solves on SFINCS's 30 m subgrid with the
production solver settings, scored as compute_calibration_result (land & SFINCS-active,
wet > 0.10 m). Reads the calibration tiles read-only; appends records to --out-dir/results.jsonl.

Usage:
    python review_critiques/calibration_experiments.py --out-dir <dir> [--n-random 60] [--workers 2]
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from scipy import ndimage
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))

import run_calibration_models as rcm  # noqa: E402
from event_volume import basin_volume_cap, spill_level  # noqa: E402
from flood_agreement import WET_THRESHOLD_M, confusion_counts  # noqa: E402
from flood_model import effective_dem, flood_depth_dense, prune_to_coast_connected  # noqa: E402
from sfincs_grid import active_on_subgrid  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sfincs_tiles"))
from gfm_config import read_root  # noqa: E402

DATA_ROOT = read_root(Path(__file__).resolve().parents[1] / "snakemake_workflow" / "config" / "config.yml")

BASE = DATA_ROOT / "calibration_roughness_SFINCS"
LU_FSF = [6.0, 9.0, 12.0, 15.0, 18.0]
UNIFORM_M_PER_KM = [0.1, 0.15, 0.2, 0.3, 0.45, 0.6]
SOLVER = dict(ocean_code=1, river_code=3, waterlevel_epsilon_m=0.03)
MAP_TILES_DOWNSAMPLE = 3


def _csv_hydrographs(sfincs_dir: Path) -> tuple[np.ndarray, np.ndarray, float]:
    # run_calibration_models.sfincs_hydrographs for BASE's tiles, whose hydrographs are corrected_hydrographs.csv.
    hydro = pd.read_csv(sfincs_dir / "corrected_hydrographs.csv")
    span_hr = float(hydro.elapsed_hr.iloc[-1] - hydro.elapsed_hr.iloc[0])
    simulated_hr = rcm.simulated_hours(sfincs_dir / "sfincs.inp")
    if abs(span_hr - simulated_hr) > 0.01:
        raise ValueError(f"{sfincs_dir}: hydrographs span {span_hr:g} h, SFINCS simulates {simulated_hr:g} h")
    points = gpd.read_file(sfincs_dir / "matched_boundary_points.gpkg").to_crs("EPSG:4326")
    series = np.vstack([hydro[str(i)].to_numpy(dtype=np.float64) for i in range(len(points))])
    return (np.column_stack([points.geometry.x, points.geometry.y]), series,
            float(np.median(np.diff(hydro.elapsed_hr))) * 3600.0)


def load_tile(tile_id: str) -> dict:
    tile_dir = BASE / tile_id
    sfincs_dir = tile_dir / "sfincs_model"
    dem, mask, base_friction, transform, crs = rcm.build_inputs_from_sfincs_subgrid(
        sfincs_dir, tile_dir / "inputs" / "mask.tif", friction_scale_factor=1.0, default_friction=0.002,
    )
    boundaries = gpd.read_file(tile_dir / "inputs" / "boundaries_RP100_SLR_0.gpkg")
    seeds = rcm.production_seeds(mask, transform, crs, boundaries, knn=15, river_code=3, idw_power=2.0)
    solver_dem, solver_mask = rcm.solver_inputs(dem, mask)
    with rasterio.open(sfincs_dir / "hmax_subgrid.tif") as src:
        sfincs = src.read(1).astype(np.float32)
        if src.nodata is not None and not np.isnan(src.nodata):
            sfincs[sfincs == src.nodata] = np.nan
    score = (mask == rcm.LAND_CODE) & active_on_subgrid(sfincs_dir, dem.shape, transform)
    cell_m2 = abs(transform.a * transform.e - transform.b * transform.d)
    lonlat, series, dt_s = _csv_hydrographs(sfincs_dir)
    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    px, py = to_utm.transform(lonlat[:, 0], lonlat[:, 1])
    prow, pcol = rasterio.transform.rowcol(transform, px, py)
    return dict(tile_id=tile_id, dem=solver_dem, mask=solver_mask, friction=base_friction, transform=transform,
                seeds=seeds, sfincs=sfincs, score=score, cell_m2=cell_m2, crs=crs,
                cell_m=float(np.hypot(transform.a, transform.d)),
                weight=np.full(dem.shape, cell_m2 / 1e6), series=list(series),
                point_tree=cKDTree(np.column_stack([prow, pcol])),
                dt_s=dt_s)


def solve(t: dict, friction: np.ndarray) -> np.ndarray:
    # `friction` is per grid step here (fsf includes the step); the solver takes it per metre.
    rows, cols, values = t["seeds"]
    depth, _ = flood_depth_dense(t["dem"], t["mask"], (friction / t["cell_m"]).astype(np.float32), t["transform"],
                                 seed_rows=rows, seed_cols=cols, seed_values=values, cell_dx_m=t["cell_m"],
                                 cell_dy_m=t["cell_m"], **SOLVER)
    return depth


def score(t: dict, depth: np.ndarray) -> dict:
    sfincs_wet = t["score"] & np.isfinite(t["sfincs"]) & (t["sfincs"] > WET_THRESHOLD_M)
    # Stored calibration rasters are int16 cm; round alike so the threshold matches theirs.
    wet = np.round(depth * 100.0) / 100.0 > WET_THRESHOLD_M
    m, mo, so = confusion_counts(wet, sfincs_wet, t["score"], t["weight"])
    return {"matched_km2": m, "model_only_km2": mo, "sfincs_only_km2": so}


def run_tile(tile_id: str, out_dir: str, save_maps: bool) -> list[dict]:
    t0 = time.perf_counter()
    t = load_tile(tile_id)
    if t["seeds"] is None:
        return [{"tile_id": tile_id, "variant": "no_seeds"}]
    sources = np.zeros(t["dem"].shape, dtype=bool)
    sources[t["seeds"][0], t["seeds"][1]] = True
    fill = spill_level(t["dem"], sources | (t["mask"] == rcm.OCEAN_CODE))

    def hydro_cell(r, c):
        return t["series"][int(t["point_tree"].query([r, c])[1])]

    land = t["score"]
    records = []
    maps = {"sfincs": t["sfincs"]}

    def add(variant: str, param: float, depth: np.ndarray, **extra) -> None:
        records.append({"tile_id": tile_id, "variant": variant, "param": param, **score(t, depth), **extra})

    for fsf in LU_FSF:
        base = solve(t, t["friction"] * fsf)
        add("landcover", fsf, base, mean_m_per_km=float((t["friction"][land] * fsf).mean() / t["cell_m"] * 1000)
            if land.any() else np.nan)
        capped, basins = basin_volume_cap(base, t["dem"], fill, hydro_cell, t["dt_s"], t["cell_m2"], t["cell_m"])
        add("A_volume_cap", fsf, capped, n_basins=len(basins), n_capped=sum(b["capped"] for b in basins),
            n_edge=sum(b["touches_edge"] for b in basins))
        if fsf == 12.0:
            maps["landcover_fsf12"], maps["A_fsf12"] = base, capped
            mean_cost = float(t["friction"][land].mean() * fsf) if land.any() else float(t["friction"].mean() * fsf)
            add("uniform_equal_mean", mean_cost / t["cell_m"] * 1000, solve(t, np.full(t["dem"].shape, mean_cost)))
            with open(Path(out_dir) / "basins.jsonl", "a", encoding="utf-8") as f:
                for b in basins:
                    f.write(json.dumps({"tile_id": tile_id, **b}) + "\n")
    for rate in UNIFORM_M_PER_KM:
        depth = solve(t, np.full(t["dem"].shape, rate * t["cell_m"] / 1000))
        add("uniform", rate, depth)
        if rate == 0.2:
            maps["uniform_0.2"] = depth
    if save_maps:
        k = MAP_TILES_DOWNSAMPLE
        np.savez_compressed(Path(out_dir) / "maps" / f"{tile_id}.npz",
                            dem=t["dem"][::k, ::k], score=land[::k, ::k], fill=fill[::k, ::k],
                            **{n: a[::k, ::k].astype(np.float16) for n, a in maps.items()})
    for r in records:
        r["elapsed_s_tile"] = round(time.perf_counter() - t0, 1)
    return records


def run_tile_validation(tile_id: str, out_dir: str, save_maps: bool, configs: list | None = None) -> list[dict]:
    """Out-of-sample stage: the candidate configurations (VALIDATION_CONFIGS) on fresh tiles."""
    t0 = time.perf_counter()
    t = load_tile(tile_id)
    if t["seeds"] is None:
        return [{"tile_id": tile_id, "variant": "no_seeds"}]
    records = []
    for variant, param in VALIDATION_CONFIGS if configs is None else configs:
        if variant == "uniform":
            friction = np.full(t["dem"].shape, param * t["cell_m"] / 1000)
        else:
            friction = t["friction"] * param
        records.append({"tile_id": tile_id, "variant": variant, "param": param, **score(t, solve(t, friction)),
                        "elapsed_s_tile": round(time.perf_counter() - t0, 1)})
    return records


# (variant, fsf or m/km), chosen from the main stage.
VALIDATION_CONFIGS = [
    ("landcover", 9.0),
    ("landcover", 12.0),
    ("uniform", 0.1),
    ("uniform", 0.15),
]

# Representative comparison: land-cover vs uniform on REPRESENTATIVE_N random tiles.
REPRESENTATIVE_N = 500
REP_LU_FSF = [6.0, 7.5, 9.0, 12.0]
REP_UNIFORM_M_PER_KM = [0.075, 0.1, 0.125]


def run_tile_representative(tile_id: str, out_dir: str, save_maps: bool) -> list[dict]:
    """Representative stage: land-cover and uniform friction."""
    t0 = time.perf_counter()
    t = load_tile(tile_id)
    if t["seeds"] is None:
        return [{"tile_id": tile_id, "variant": "no_seeds"}]
    shape = t["dem"].shape
    records = []
    runs = [("landcover", fsf, t["friction"] * fsf) for fsf in REP_LU_FSF]
    runs += [("uniform", rate, np.full(shape, rate * t["cell_m"] / 1000)) for rate in REP_UNIFORM_M_PER_KM]
    for variant, param, friction in runs:
        records.append({"tile_id": tile_id, "variant": variant, "param": param, **score(t, solve(t, friction))})
    for r in records:
        r["elapsed_s_tile"] = round(time.perf_counter() - t0, 1)
    return records


def select_representative_tiles(n: int, seed: int = 2) -> list[str]:
    per_tile = pd.read_csv(BASE / "friction_sweep_per_tile_metrics.csv")
    pool = sorted({str(int(i)) for i in per_tile[(per_tile.friction_scale_factor == 12.0)
                                                  & per_tile.CSI.notna()].tile_id})
    return sorted(np.random.default_rng(seed).choice(pool, size=min(n, len(pool)), replace=False))


# Straight-line attenuation: level = nearest seed level - rate x Euclidean distance to that seed,
# no solver and no routing round terrain; with and without coast connectivity.
DIST_M_PER_KM = [0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0]


def run_tile_distance(tile_id: str, out_dir: str, save_maps: bool) -> list[dict]:
    """Distance stage: straight-line attenuation from the nearest coastline seed."""
    t0 = time.perf_counter()
    t = load_tile(tile_id)
    if t["seeds"] is None:
        return [{"tile_id": tile_id, "variant": "no_seeds"}]
    rows, cols, values = t["seeds"]
    coastline = np.zeros(t["dem"].shape, dtype=bool)
    coastline[rows, cols] = True
    seed_level = np.full(t["dem"].shape, np.nan, dtype=np.float32)
    seed_level[rows, cols] = values
    dist_px, (near_r, near_c) = ndimage.distance_transform_edt(~coastline, return_indices=True)
    distance_m = dist_px * t["cell_m"]
    nearest_level = seed_level[near_r, near_c]
    dem_eff = effective_dem(t["dem"], t["mask"], 0.0)  # as its flood_depth_dense solves (default surface)
    candidate = t["mask"] != rcm.OCEAN_CODE
    records = []
    for rate in DIST_M_PER_KM:
        level = nearest_level - rate / 1000.0 * distance_m
        wet = candidate & (level > dem_eff)
        for name, region in [("distance", prune_to_coast_connected(wet, coastline)),
                             ("distance_unconnected", wet)]:
            depth = np.where(region, level - dem_eff, 0.0)
            records.append({"tile_id": tile_id, "variant": name, "param": rate, **score(t, depth)})
    for r in records:
        r["elapsed_s_tile"] = round(time.perf_counter() - t0, 1)
    return records


# Brackets the uniform-rate optimum on the fitting sample.
BRACKET_CONFIGS = [("uniform", 0.125)]


def run_tile_bracket(tile_id: str, out_dir: str, save_maps: bool) -> list[dict]:
    return run_tile_validation(tile_id, out_dir, save_maps, BRACKET_CONFIGS)


STAGES = {"main": (run_tile, "results.jsonl"),
          "bracket": (run_tile_bracket, "results_bracket.jsonl"),
          "representative": (run_tile_representative, "representative/results.jsonl"),
          "distance": (run_tile_distance, "representative/results_distance.jsonl"),
          "validation": (run_tile_validation, "results_validation.jsonl")}


def select_tiles(n_random: int, seed: int = 0) -> tuple[list[str], set[str]]:
    worst = pd.read_csv(BASE / "figures" / "worst_tiles_selection_fsf12.csv")
    id_col = "tile_id" if "tile_id" in worst.columns else worst.columns[0]
    worst_ids = {str(int(i)) for i in worst[id_col]}
    per_tile = pd.read_csv(BASE / "friction_sweep_per_tile_metrics.csv")
    pool = per_tile[(per_tile.friction_scale_factor == 12.0) & per_tile.CSI.notna()]
    pool = sorted({str(int(i)) for i in pool.tile_id} - worst_ids)
    rng = np.random.default_rng(seed)
    sample = list(rng.choice(pool, size=min(n_random, len(pool)), replace=False))
    return sorted(worst_ids) + sample, worst_ids


def select_validation_tiles(n: int, exclude: set[str], seed: int = 1) -> list[str]:
    per_tile = pd.read_csv(BASE / "friction_sweep_per_tile_metrics.csv")
    pool = per_tile[(per_tile.friction_scale_factor == 12.0) & per_tile.CSI.notna()]
    pool = sorted({str(int(i)) for i in pool.tile_id} - exclude)
    return list(np.random.default_rng(seed).choice(pool, size=min(n, len(pool)), replace=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-random", type=int, default=60)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--tile-ids", nargs="+", default=None)
    parser.add_argument("--stage", choices=list(STAGES), default="main")
    args = parser.parse_args()
    run_fn, results_name = STAGES[args.stage]
    out_dir = Path(args.out_dir)
    (out_dir / "maps").mkdir(parents=True, exist_ok=True)
    tiles, worst = select_tiles(args.n_random)
    if args.stage == "validation":
        tiles, worst = select_validation_tiles(args.n_random, set(tiles)), set()
    elif args.stage in ("representative", "distance"):
        tiles, worst = select_representative_tiles(REPRESENTATIVE_N), set()
        (out_dir / "representative").mkdir(exist_ok=True)
    if args.tile_ids:
        tiles = args.tile_ids
    results = out_dir / results_name
    done = set()
    if results.exists():
        done = {json.loads(line)["tile_id"] for line in results.read_text().splitlines() if line.strip()}
    todo = [t for t in tiles if t not in done]
    sample_name = {"validation": "sample_validation.json",
                   "representative": "representative/sample.json",
                   "distance": "representative/sample.json"}.get(args.stage, "sample.json")
    (out_dir / sample_name).write_text(json.dumps({"tiles": tiles, "worst": sorted(worst)}, indent=1))
    print(f"{len(todo)} of {len(tiles)} tiles to run, {args.workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_fn, t, str(out_dir), t in worst): t for t in todo}
        for future in as_completed(futures):
            tile = futures[future]
            try:
                recs = future.result()
            except Exception as exc:  # one bad tile must not stop the batch; recorded for the report
                recs = [{"tile_id": tile, "variant": "error", "error": repr(exc)}]
            with open(results, "a", encoding="utf-8") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            print(f"done {tile}: {recs[-1].get('elapsed_s_tile', '?')} s", flush=True)


if __name__ == "__main__":
    main()
