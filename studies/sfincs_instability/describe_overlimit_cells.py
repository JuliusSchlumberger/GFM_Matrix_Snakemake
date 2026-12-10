"""Describe over-limit cells against wet cells at the same distance from the boundary.

Picks flagged runs of a scan (scan_overshoot.py) up to a forcing swing; writes cells.csv and runs.csv.
zb is the map bed, the lowest subgrid level of the cell; the subgrid relief is read in an axis-aligned
window of one cell from subgrid/dep_subgrid.tif. Entry point `main()`, e.g.
``python describe_overlimit_cells.py --base-dir-name sfincs_comparison --max-swing-m 2 --out-dir <scratch>``.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage

from instability_paths import CONFIG, run_dirs, study_dir, tile_model_dir
from overshoot_maps import ACTIVE, BOUNDARY, OVER_LIMIT_M, excess_above, load_run, over_limit, point_spikes, read_inp

BASELINE_SAMPLE = 2000


def _neighbour_beds(zb: np.ndarray, flat: np.ndarray) -> np.ndarray:
    n, m = zb.shape
    r, c = np.unravel_index(flat, (n, m))
    out = np.full((8, flat.size), np.nan)
    for k, (dr, dc) in enumerate((dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)):
        rr, cc = r + dr, c + dc
        ok = (rr >= 0) & (rr < n) & (cc >= 0) & (cc < m)
        out[k, ok] = zb[rr[ok], cc[ok]]
    return out


def _subgrid_relief(tif: Path, x: np.ndarray, y: np.ndarray, cell_m: float) -> tuple[np.ndarray, np.ndarray]:
    with rasterio.open(tif) as src:
        dem = src.read(1, masked=True).filled(np.nan)
        half = max(int(round(cell_m / 2 / abs(src.transform.a))), 1)
        rows, cols = rasterio.transform.rowcol(src.transform, x, y)
    lo, hi = np.full(x.size, np.nan), np.full(x.size, np.nan)
    for k, (r, c) in enumerate(zip(rows, cols)):
        w = dem[max(r - half, 0):r + half, max(c - half, 0):c + half]
        if w.size and np.isfinite(w).any():
            lo[k], hi[k] = np.nanmin(w), np.nanmax(w)
    return lo, hi


def describe(job: tuple[Path, str, int]) -> pd.DataFrame:
    run_dir, scenario, tile = job
    d = tile_model_dir(run_dir, tile)
    r = load_run(d)
    cell_m = float(read_inp(d)["dx"])
    msk, zb, wet = r["msk"], r["zb"], r["wet"]
    dist_bnd = ndimage.distance_transform_edt(msk != BOUNDARY)
    dist_edge = ndimage.distance_transform_edt(msk != 0)
    excess = excess_above(r, float(r["peak"].max()))
    over = over_limit(excess)
    band = float(dist_bnd.ravel()[over].max()) if over.size else 0.0
    pool = np.setdiff1d(np.flatnonzero(wet & (msk == ACTIVE) & (dist_bnd <= band)), over)
    base = np.random.default_rng(0).choice(pool, min(BASELINE_SAMPLE, pool.size), replace=False)
    rows = []
    for group, flat in (("over-limit", over), ("baseline", base)):
        if not flat.size:
            continue
        nb = _neighbour_beds(zb, flat)
        z = zb.ravel()[flat]
        sub_lo, sub_hi = _subgrid_relief(d / "subgrid" / "dep_subgrid.tif", r["x"].ravel()[flat], r["y"].ravel()[flat],
                                         cell_m)
        rows.append(pd.DataFrame({
            "scenario": scenario, "tile_id": tile, "group": group, "cell": flat, "zb_m": z,
            "start_depth_m": r["zs0"].ravel()[flat] - z, "excess_m": excess.ravel()[flat],
            "spike_m": point_spikes(r["zsmax"], flat), "dist_boundary_cells": dist_bnd.ravel()[flat],
            "dist_edge_cells": dist_edge.ravel()[flat], "step_up_m": np.nanmax(nb, axis=0) - z,
            "step_down_m": z - np.nanmin(nb, axis=0),
            "wet_neighbours": (np.isfinite(_neighbour_beds(np.where(wet, 1.0, np.nan), flat))).sum(axis=0),
            "subgrid_min_m": sub_lo, "subgrid_max_m": sub_hi, "subgrid_relief_m": sub_hi - sub_lo}))
    return pd.concat(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base-dir-name", help="a calibration run under paths.root (default: the RP test)")
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--scan-dir", type=Path, help="its scan (default <study>/rp_test_scan or <study>/<name>_scan)")
    p.add_argument("--max-swing-m", type=float, default=2.0, help="describe flagged runs with at most this forcing swing")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    scan = args.scan_dir or study_dir(args.config) / (
        "rp_test_scan" if args.base_dir_name is None else f"{args.base_dir_name}_scan")
    runs = pd.read_csv(scan / "runs.csv").merge(pd.read_csv(scan / "features.csv")[["scenario", "tile_id", "amp_max_m"]],
                                                on=["scenario", "tile_id"])
    pick = runs[(runs["excess_tile_max_m"] > OVER_LIMIT_M) & (runs["amp_max_m"] <= args.max_swing_m)]
    dirs = run_dirs(args.config, args.base_dir_name)
    jobs = [(dirs[s], s, int(t)) for s, t in zip(pick["scenario"], pick["tile_id"])]
    with ProcessPoolExecutor(args.workers) as ex:
        cells = pd.concat(list(ex.map(describe, jobs)))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cells.to_csv(args.out_dir / "cells.csv", index=False)
    pick.to_csv(args.out_dir / "runs.csv", index=False)
    print(f"{len(jobs)} runs, {int((cells['group'] == 'over-limit').sum())} over-limit cells -> {args.out_dir}")


if __name__ == "__main__":
    main()
