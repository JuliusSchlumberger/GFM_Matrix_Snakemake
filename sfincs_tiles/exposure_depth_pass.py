"""Raster pass of the exposure/depth assessment: population-weighted agreement per tile.

For each tile, on SFINCS's 30 m subgrid over SFINCS-active land, each cell weighted by its coverage
share as in the calibration scoring: area- and population-weighted matched / model-only /
SFINCS-only counts per population-density class and the depth error sums (model - SFINCS) on the
cells both flood, of the best variant's run (variant_selection.json). Population: WorldPop counts,
each subgrid pixel weighted count x pixel area / cell area (production's equal share,
average_pool_to_grid). Reads the calibration directory; writes one npz + json per tile to
--out-dir/tiles (default <base>/_analysis/exposure_depth); a tile already passed for the same run,
with every array of PASS_ARRAYS, is kept. Exits 1 when a tile failed, after passing the others.

Usage (a step of the calibration's post job, generate_calibration_jobs.py):
    python exposure_depth_pass.py select --config <config.yml>
    python exposure_depth_pass.py pass --config <config.yml>
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_paths import (  # noqa: E402
    ANALYSIS_DIR, BASE_DIR_NAME, SELECTION_NAME, WATERLEVEL_NAME, calibration_return_period,
    calibration_waterlevel_name, read_waterdepth, run_path,
)
from flood_agreement import DEPTH_ERROR_KEYS, WET_THRESHOLD_M, depth_error_sums  # noqa: E402
from gfm_config import read_root  # noqa: E402
from sfincs_grid import active_on_subgrid, coverage_weight, load_footprints  # noqa: E402
from subgrid_coast import LAND_CODE, native_mask_on_grid  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_utils import catalog_source_path, load_config, retry_transient_io  # noqa: E402
from population_grid import population_per_pixel  # noqa: E402
from process_pool import available_cpus  # noqa: E402

DENSITY_EDGES = (10.0, 100.0, 1000.0)  # people per km2: classes < 10, 10-100, 100-1000, > 1000
DENSITY_LABELS = ("<10", "10-100", "100-1000", ">1000")
WEIGHTS = ("area", "pop")
# Arrays of a tile's npz: counts_<weight> (density class, matched / model-only / SFINCS-only) and
# depth_error_<weight> (flood_agreement.DEPTH_ERROR_KEYS).
PASS_ARRAYS = tuple(f"{kind}_{w}" for kind in ("counts", "depth_error") for w in WEIGHTS)
N_PER_DENSITY_CLASS = 25
# Tiles kept in the subset if they exist: SF Bay, Severn estuary, Bay of Fundy (lon, lat).
NAMED_SITES = {"SF Bay": (-122.3, 37.8), "Severn": (-3.0, 51.4), "Fundy": (-64.5, 45.3)}


def tile_pass(tile_dir: Path, run_key: str, return_period: int, pop_path: Path, footprints,
              waterlevel_name: str = WATERLEVEL_NAME) -> dict:
    """Compute one tile's accumulators of run `run_key` in a scenario (dict of arrays and scalars)."""
    sfincs_dir = tile_dir / "sfincs_model"
    with retry_transient_io(rasterio.open, sfincs_dir / "hmax_subgrid.tif") as src:
        sf = src.read(1).astype(np.float32)
        nodata, transform, crs, shape = src.nodata, src.transform, src.crs, src.shape
    if nodata is not None and not np.isnan(nodata):
        sf[sf == nodata] = np.nan
    path = run_path(tile_dir / "outputs", run_key, return_period, waterlevel_name)
    model, _, _, mshape = read_waterdepth(path)
    if mshape != shape:
        raise ValueError(f"{path.name} {mshape} does not match the subgrid {shape}")
    land = native_mask_on_grid(tile_dir / "inputs" / "mask.tif", transform, crs, shape) == LAND_CODE
    share = coverage_weight(shape, transform, crs, tile_dir.name, footprints).astype(np.float64)
    score = land & active_on_subgrid(sfincs_dir, shape, transform) & (share > 0)
    people, density = population_per_pixel(pop_path, shape, transform, crs)
    people = people * share
    pixel_km2 = abs(transform.a * transform.e - transform.b * transform.d) / 1e6
    dclass = np.digitize(density, DENSITY_EDGES)

    sf_wet = score & np.isfinite(sf) & (sf > WET_THRESHOLD_M)
    m_wet = score & np.isfinite(model) & (model > WET_THRESHOLD_M)
    both, m_only, s_only = m_wet & sf_wet, m_wet & ~sf_wet, ~m_wet & sf_wet
    out = {"tile_id": tile_dir.name, "run_key": run_key, "pixel_km2": pixel_km2,
           "pop_total": float(people[score].sum()), "area_km2": float((pixel_km2 * share)[score].sum())}
    weights = dict(zip(WEIGHTS, (pixel_km2 * share, people)))
    for wname, w in weights.items():
        out[f"counts_{wname}"] = np.array([[w[sel & (dclass == c)].sum() for sel in (both, m_only, s_only)]
                                           for c in range(len(DENSITY_LABELS))])  # (density class, 3)
        sums = depth_error_sums(model, sf, both, w)
        out[f"depth_error_{wname}"] = np.array([sums[k] for k in DEPTH_ERROR_KEYS])
    return out


def _pass_task(args) -> tuple[str, str | None]:
    tile_dir, out_dir, run_key, return_period, waterlevel_name, pop_path, footprints = args
    try:
        res = tile_pass(tile_dir, run_key, return_period, pop_path, footprints, waterlevel_name)
    except Exception as exc:  # one broken tile must not stop the pass; it is reported
        return tile_dir.name, f"{type(exc).__name__}: {exc}"
    arrays = {k: v for k, v in res.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(out_dir / f"{tile_dir.name}.npz", **arrays)
    (out_dir / f"{tile_dir.name}.json").write_text(
        json.dumps({k: v for k, v in res.items() if not isinstance(v, np.ndarray)}))
    return tile_dir.name, None


def select(args) -> None:
    """Stratify tiles with SFINCS flooding by population density; write subset_tiles.csv."""
    config = load_config(args.config)
    base = Path(config["paths"]["root"]) / args.base_dir_name
    pop_path = catalog_source_path(config, "population")
    rows = []
    for p in sorted(base.glob("*/outputs/calibration_result.json")):
        r = json.loads(p.read_text())
        if r["sfincs"]["flooded_km2"] <= 0:
            continue
        with rasterio.open(p.parent.parent / "inputs" / "mask.tif") as m:
            b = transform_bounds(m.crs, "EPSG:4326", *m.bounds)
        with rasterio.open(pop_path) as src:
            win = from_bounds(*b, src.transform).round_offsets().round_lengths()
            c = src.read(1, window=win, boundless=True, fill_value=0).astype(np.float64)
            c[(c == src.nodata) | (c < 0)] = 0.0
        land = r["domain"]["land_km2"]
        rows.append({"tile_id": int(r["tile_id"]), "lon": (b[0] + b[2]) / 2, "lat": (b[1] + b[3]) / 2,
                     "bounds": b, "pop": c.sum(), "land_km2": land,
                     "density": c.sum() / land if land > 0 else 0.0})
    tiles = pd.DataFrame(rows)
    tiles["density_class"] = [DENSITY_LABELS[i] for i in np.digitize(tiles.density, DENSITY_EDGES)]
    picked = [g.sample(min(len(g), N_PER_DENSITY_CLASS), random_state=0) for _, g in tiles.groupby("density_class")]
    subset = pd.concat(picked)
    for name, (lon, lat) in NAMED_SITES.items():
        hit = tiles[[b[0] <= lon <= b[2] and b[1] <= lat <= b[3] for b in tiles.bounds]]
        subset = pd.concat([subset, hit.assign(site=name)])
    subset = subset.drop_duplicates("tile_id").drop(columns="bounds")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    tiles.drop(columns="bounds").to_csv(out / "tile_density.csv", index=False)
    subset.to_csv(out / "subset_tiles.csv", index=False)
    print(tiles.density_class.value_counts().to_string())
    print(f"{len(subset)} tile(s) in the subset -> {out / 'subset_tiles.csv'}")


def selected_run_key(base: Path) -> str:
    """Return the run of the best variant in the calibration's variant_selection.json."""
    selection = json.loads((base / ANALYSIS_DIR / SELECTION_NAME).read_text())
    return selection["variants"][selection["best_variant"]]["run_key"]


def _passed(tiles_out: Path, tile_id: str, run_key: str) -> bool:
    info, arrays = tiles_out / f"{tile_id}.json", tiles_out / f"{tile_id}.npz"
    if not (arrays.exists() and info.exists() and json.loads(info.read_text()).get("run_key") == run_key):
        return False
    with np.load(arrays) as npz:
        return current_arrays(npz)


def current_arrays(arrays) -> bool:
    """Return whether a tile's pass arrays hold every PASS_ARRAYS entry and the current depth-error sums."""
    return set(PASS_ARRAYS) <= set(arrays) and all(
        len(arrays[f"depth_error_{w}"]) == len(DEPTH_ERROR_KEYS) for w in WEIGHTS)


def pass_tiles(args) -> None:
    config = load_config(args.config)
    base = Path(config["paths"]["root"]) / args.base_dir_name
    pop_path = catalog_source_path(config, "population")
    run_key = selected_run_key(base)
    tiles_out = args.out_dir / "tiles"
    tiles_out.mkdir(parents=True, exist_ok=True)
    ids = (pd.read_csv(args.out_dir / "subset_tiles.csv").tile_id.astype(str).tolist() if not args.all_tiles
           else (base / "tile_ids.txt").read_text().split())
    todo = [t for t in ids if not _passed(tiles_out, t, run_key)]
    footprints = load_footprints(base / ANALYSIS_DIR / "tile_selection.gpkg")
    print(f"run {run_key}: {len(todo)} of {len(ids)} tile(s) to pass", flush=True)
    return_period, waterlevel_name = calibration_return_period(config), calibration_waterlevel_name(config)
    jobs = [(base / t, tiles_out, run_key, return_period, waterlevel_name, pop_path, footprints) for t in todo]
    failed = []
    with ProcessPoolExecutor(available_cpus()) as pool:
        for k, fut in enumerate(as_completed([pool.submit(_pass_task, j) for j in jobs]), 1):
            tid, err = fut.result()
            if err:
                failed.append(tid)
                print(f"  tile {tid} failed: {err}", flush=True)
            if k % 10 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} done, {len(failed)} failed", flush=True)
    if failed:
        print(f"Failed tiles: {', '.join(sorted(failed, key=int))}", flush=True)
        sys.exit(1)


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options this pass and exposure_depth.py share."""
    parser.add_argument("--config", required=True)
    parser.add_argument("--base-dir-name", default=BASE_DIR_NAME)
    parser.add_argument("--out-dir", type=Path, default=None, help="default: <base>/_analysis/exposure_depth")
    parser.add_argument("--all-tiles", action="store_true", help="every tile instead of the stratified subset")


def resolve_out_dir(args) -> Path:
    """Return --out-dir, else the calibration's _analysis/exposure_depth."""
    return args.out_dir or read_root(Path(args.config)) / args.base_dir_name / ANALYSIS_DIR / "exposure_depth"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["select", "pass"])
    add_common_arguments(parser)
    args = parser.parse_args()
    args.out_dir = resolve_out_dir(args)
    {"select": select, "pass": pass_tiles}[args.stage](args)


if __name__ == "__main__":
    main()
