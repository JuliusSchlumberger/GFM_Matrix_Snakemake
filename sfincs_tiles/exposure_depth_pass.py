"""Raster pass of the exposure/depth assessment: population-weighted agreement per tile.

For each tile, on SFINCS's 30 m subgrid over SFINCS-active land, each cell weighted by its coverage
share as in the calibration scoring: area- and population-weighted matched / model-only /
SFINCS-only counts per population-density class, exact depth-difference histograms per SFINCS depth
class on both-wet cells, and the depths in each model's own-only cells, of one run (--run-key,
default the best variant's run of variant_selection.json). Population: WorldPop counts, each subgrid
pixel weighted count x pixel area / cell area (production's equal share, average_pool_to_grid).
Reads the calibration directory; writes one npz + json per tile to --out-dir/tiles (default
<base>/_analysis/exposure_depth); a tile already passed for the same run is kept. Exits 1 when
a tile failed, after passing the others.

Usage (a step of the calibration's post job, generate_calibration_jobs.py):
    python exposure_depth_pass.py select --config <config.yml>
    python exposure_depth_pass.py pass --config <config.yml> [--run-key KEY] [--workers 4]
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
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_paths import (  # noqa: E402
    ANALYSIS_DIR, BASE_DIR_NAME, SELECTION_NAME, read_waterdepth, run_path,
)
from flood_agreement import DIFF_EDGES, SFINCS_CLASS_EDGES, WET_THRESHOLD_M  # noqa: E402
from gfm_config import read_root  # noqa: E402
from sfincs_grid import active_on_subgrid, coverage_weight, load_footprints  # noqa: E402
from subgrid_coast import LAND_CODE  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_utils import catalog_source_path, load_config, retry_transient_io  # noqa: E402
from population_grid import population_per_pixel  # noqa: E402
from process_pool import available_cpus  # noqa: E402

DENSITY_EDGES = (10.0, 100.0, 1000.0)  # people per km2: classes < 10, 10-100, 100-1000, > 1000
DENSITY_LABELS = ("<10", "10-100", "100-1000", ">1000")
DEPTH_EDGES = np.round(np.arange(0.0, 3.001, 0.1), 1)  # m, own-only cell depths (+ > 3 m)
N_PER_DENSITY_CLASS = 25
# Tiles kept in the subset if they exist: SF Bay, Severn estuary, Bay of Fundy (lon, lat).
NAMED_SITES = {"SF Bay": (-122.3, 37.8), "Severn": (-3.0, 51.4), "Fundy": (-64.5, 45.3)}


def _weighted_hist(values: np.ndarray, weights: np.ndarray, edges: np.ndarray) -> np.ndarray:
    full = np.concatenate(([-np.inf], edges, [np.inf]))
    return np.histogram(values, bins=full, weights=weights)[0]


def tile_pass(tile_dir: Path, run_key: str, pop_path: Path, footprints) -> dict:
    """Compute one tile's accumulators of run `run_key` (dict of arrays and scalars)."""
    sfincs_dir = tile_dir / "sfincs_model"
    with retry_transient_io(rasterio.open, sfincs_dir / "hmax_subgrid.tif") as src:
        sf = src.read(1).astype(np.float32)
        nodata, transform, crs, shape = src.nodata, src.transform, src.crs, src.shape
    if nodata is not None and not np.isnan(nodata):
        sf[sf == nodata] = np.nan
    path = run_path(tile_dir / "outputs", run_key)
    model, _, _, mshape = read_waterdepth(path)
    if mshape != shape:
        raise ValueError(f"{path.name} {mshape} does not match the subgrid {shape}")
    mog = np.empty(shape, dtype=np.float32)
    with retry_transient_io(rasterio.open, tile_dir / "inputs" / "mask.tif") as src:
        reproject(source=rasterio.band(src, 1), destination=mog, src_transform=src.transform, src_crs=src.crs,
                  dst_transform=transform, dst_crs=crs, resampling=Resampling.nearest)
    share = coverage_weight(shape, transform, crs, tile_dir.name, footprints).astype(np.float64)
    score = (mog == LAND_CODE) & active_on_subgrid(sfincs_dir, shape, transform) & (share > 0)
    people, density = population_per_pixel(pop_path, shape, transform, crs)
    people = people * share
    pixel_km2 = abs(transform.a * transform.e - transform.b * transform.d) / 1e6
    dclass = np.digitize(density, DENSITY_EDGES)

    sf_wet = score & np.isfinite(sf) & (sf > WET_THRESHOLD_M)
    m_wet = score & np.isfinite(model) & (model > WET_THRESHOLD_M)
    both, m_only, s_only = m_wet & sf_wet, m_wet & ~sf_wet, ~m_wet & sf_wet
    out = {"tile_id": tile_dir.name, "run_key": run_key, "pixel_km2": pixel_km2,
           "pop_total": float(people[score].sum()), "area_km2": float((pixel_km2 * share)[score].sum())}
    weights = {"area": pixel_km2 * share, "pop": people}
    for wname, w in weights.items():
        out[f"counts_{wname}"] = np.array([[w[sel & (dclass == c)].sum() for sel in (both, m_only, s_only)]
                                           for c in range(len(DENSITY_LABELS))])  # (density class, 3)
        d = (model - sf)[both]
        sclass = np.digitize(sf[both], SFINCS_CLASS_EDGES)
        out[f"diff_{wname}"] = np.stack([_weighted_hist(d[sclass == c], w[both][sclass == c], DIFF_EDGES)
                                         for c in range(len(SFINCS_CLASS_EDGES) + 1)])
        out[f"model_only_depth_{wname}"] = _weighted_hist(model[m_only], w[m_only], DEPTH_EDGES)
        out[f"sfincs_only_depth_{wname}"] = _weighted_hist(sf[s_only], w[s_only], DEPTH_EDGES)
    return out


def _pass_task(args) -> tuple[str, str | None]:
    tile_dir, out_dir, run_key, pop_path, footprints = args
    try:
        res = tile_pass(tile_dir, run_key, pop_path, footprints)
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
    info = tiles_out / f"{tile_id}.json"
    return ((tiles_out / f"{tile_id}.npz").exists() and info.exists()
            and json.loads(info.read_text()).get("run_key") == run_key)


def pass_tiles(args) -> None:
    config = load_config(args.config)
    base = Path(config["paths"]["root"]) / args.base_dir_name
    pop_path = catalog_source_path(config, "population")
    run_key = args.run_key or selected_run_key(base)
    tiles_out = args.out_dir / "tiles"
    tiles_out.mkdir(parents=True, exist_ok=True)
    ids = (pd.read_csv(args.out_dir / "subset_tiles.csv").tile_id.astype(str).tolist() if not args.all_tiles
           else (base / "tile_ids.txt").read_text().split())
    todo = [t for t in ids if not _passed(tiles_out, t, run_key)]
    footprints = load_footprints(base / ANALYSIS_DIR / "tile_selection.gpkg")
    print(f"run {run_key}: {len(todo)} of {len(ids)} tile(s) to pass", flush=True)
    jobs = [(base / t, tiles_out, run_key, pop_path, footprints) for t in todo]
    failed = []
    with ProcessPoolExecutor(args.workers) as pool:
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
    parser.add_argument("--run-key", default=None, help="pass: default the best variant's run (variant_selection.json)")
    parser.add_argument("--workers", type=int, default=None, help="default: every core this process may use (the job's allocation)")
    args = parser.parse_args()
    args.workers = args.workers or available_cpus()
    args.out_dir = resolve_out_dir(args)
    {"select": select, "pass": pass_tiles}[args.stage](args)


if __name__ == "__main__":
    main()
