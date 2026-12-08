"""Rerun one calibration tile's SFINCS model with its land walls opened, and compare the variants.

`prepare` copies the tile's built model from the calibration run into --work-dir and writes three
variants sharing its subgrid table: wall (as built), outflow (wall cells msk 3: depth held at zero) and
neumann (msk 6: zero water-level gradient). Wall cells within one cell of a waterlevel boundary stay
active. Run sfincs in each variant folder, then `compare`: each variant's peak depth downscaled
onto the subgrid (zsmax minus the subgrid bed, land only) against the wall variant, the calibration's own
run and the overlapping tiles' solves away from their walls, and the eikonal_landcover sweep re-selected
against each variant. Writes boundary_runs.csv, boundary_profile.csv, boundary_selection.csv and
boundary_runs_quicklook.png to --work-dir.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, reproject
from scipy import ndimage

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wall_effect import (  # noqa: E402
    FSF_SWEEP, RETURN_PERIOD, WALL_EDGES_KM, WET_M, _upsample, map_zsmax, tile_boxes, tile_grid,
)
from calibration_paths import read_waterdepth, run_path  # noqa: E402
from sfincs_grid import parse_sfincs_inp, read_sfincs_mask  # noqa: E402
from config_utils import load_config  # noqa: E402
from lake_river_surface import LAND_CODE  # noqa: E402

VARIANTS = {"wall": None, "outflow": 3, "neumann": 6}
MODEL_FILES = ("sfincs.inp", "sfincs.msk", "sfincs.ind", "sfincs.bnd", "sfincs.bzs", "sfincs.ini")
REFERENCE_MIN_KM = 5.0  # a neighbour's solve is the reference where it lies this far from its own wall
NEAR_MAX_KM = 5.0  # ... and the tile's place this near to the tile's wall


def opened_wall_cells(grid: dict) -> np.ndarray:
    """Return the land, lake and river wall cells not within one cell of a waterlevel boundary."""
    near_boundary = ndimage.binary_dilation(grid["msk"] == 2, structure=np.ones((3, 3), dtype=bool))
    return grid["wall"] & ~grid["ocean"] & ~near_boundary


def prepare(base: Path, tile_id: str, work: Path) -> None:
    """Copy the tile's model into `work`/common and write one folder per VARIANTS entry."""
    src = base / tile_id / "sfincs_model"
    common = work / "common"
    common.mkdir(parents=True, exist_ok=True)
    for name in (*MODEL_FILES, "sfincs_subgrid.nc"):
        shutil.copy2(src / name, common / name)
    shutil.copy2(src / "subgrid" / "dep_subgrid.tif", common / "dep_subgrid.tif")
    grid = tile_grid(base, tile_id)
    wall = opened_wall_cells(grid)
    inp = parse_sfincs_inp(common / "sfincs.inp")
    mmax, nmax = int(inp["mmax"]), int(inp["nmax"])
    ind_raw = np.fromfile(common / "sfincs.ind", dtype="<u4")
    ind = ind_raw[1:1 + int(ind_raw[0])].astype(np.int64) - 1
    values = np.fromfile(common / "sfincs.msk", dtype="u1")
    position = np.full(mmax * nmax, -1, dtype=np.int64)
    position[ind] = np.arange(ind.size)
    rows, cols = np.nonzero(wall)
    at = position[cols * nmax + rows]  # read_sfincs_mask: grid.reshape(mmax, nmax).T
    if (at < 0).any() or (values[at] != 1).any():
        raise ValueError(f"tile {tile_id}: wall cells do not map onto active cells of sfincs.msk")
    lines = (common / "sfincs.inp").read_text().splitlines()
    for name, code in VARIANTS.items():
        run = work / name
        run.mkdir(exist_ok=True)
        for fn in MODEL_FILES[2:]:
            shutil.copy2(common / fn, run / fn)
        v = values.copy()
        if code is not None:
            v[at] = code
        v.tofile(run / "sfincs.msk")
        out = []
        for line in lines:
            key = line.split("=")[0].strip()
            if key == "sbgfile":
                line = f"{'sbgfile':<21}= ../common/sfincs_subgrid.nc"
            elif key == "dtmapout":
                line = f"{'dtmapout':<21}= {inp['dtmaxout']}"  # one map: no step reads the snapshots
            out.append(line)
        (run / "sfincs.inp").write_text("\n".join(out) + "\n")
    (work / "prepare.json").write_text(json.dumps({"tile_id": tile_id, "base": str(base),
                                                   "opened_wall_cells": int(wall.sum())}, indent=1))
    print(f"tile {tile_id}: {int(wall.sum())} wall cells opened; run sfincs in {', '.join(VARIANTS)}")


def downscaled_depth(sfincs_dir: Path, grid: dict, dep: np.ndarray, land: np.ndarray) -> np.ndarray:
    """Return zsmax minus the subgrid bed on land (m), 0 where dry, NaN off land."""
    msk, _, _ = read_sfincs_mask(sfincs_dir)
    zsmax, _ = map_zsmax(sfincs_dir, msk)
    h = _upsample(zsmax, grid["factor"]) - dep
    return np.where(land, np.clip(np.nan_to_num(h, nan=0.0), 0.0, None), np.nan).astype(np.float32)


def _agreement(h: np.ndarray, ref: np.ndarray, cells: np.ndarray, px_km2: float) -> dict:
    wet, wet_ref = (h > WET_M) & cells, (ref > WET_M) & cells
    both = wet & wet_ref
    tp, fp, fn = both.sum(), (wet & ~wet_ref).sum(), (~wet & wet_ref).sum()
    diff = (h - ref)[both]
    return {"wet_km2": float(wet.sum() * px_km2), "ref_wet_km2": float(wet_ref.sum() * px_km2),
            "CSI": float(tp / (tp + fp + fn)) if tp + fp + fn else np.nan,
            "bias": float((tp + fp) / (tp + fn)) if tp + fn else np.nan,
            "mean_diff_m": float(diff.mean()) if diff.size else np.nan,
            "rms_diff_m": float(np.sqrt((diff ** 2).mean())) if diff.size else np.nan,
            "volume_diff_mm3": float(np.nansum(np.where(cells, h - ref, 0.0)) * px_km2)}


def _neighbour_reference(base: Path, tile_id: str, grid: dict, shape: tuple) -> tuple[np.ndarray, np.ndarray]:
    boxes = tile_boxes(base).set_index("tile_id")
    own = boxes.geometry[tile_id]
    ref = np.zeros(shape, dtype=np.float32)
    ref_km = np.full(shape, -1.0, dtype=np.float32)  # -1: no active neighbour cell here
    for other in boxes.index[boxes.intersects(own) & (boxes.index != tile_id)]:
        g = tile_grid(base, other)
        h = np.full(shape, -2.0, dtype=np.float32)
        with rasterio.open(base / other / "sfincs_model" / "hmax_subgrid.tif") as src:
            reproject(rasterio.band(src, 1), h, dst_transform=grid["sub_tr"], dst_crs=grid["crs"],
                      resampling=Resampling.nearest, dst_nodata=-2.0)
        d = np.full(shape, -1.0, dtype=np.float32)
        d_active = np.where(g["msk"] > 0, g["wall_km"], -1.0).astype(np.float32)
        reproject(d_active, d, src_transform=g["coarse_tr"], src_crs=g["crs"], dst_transform=grid["sub_tr"],
                  dst_crs=grid["crs"], resampling=Resampling.nearest, src_nodata=-9.0, dst_nodata=-1.0)
        better = d > ref_km
        ref = np.where(better, np.where(h > 0, h, 0.0), ref)  # no value on active land: dry
        ref_km = np.where(better, d, ref_km)
    return ref, ref_km


def compare(base: Path, work: Path) -> None:
    tile_id = json.loads((work / "prepare.json").read_text())["tile_id"]
    grid = tile_grid(base, tile_id)
    shape, f = grid["shape"], grid["factor"]
    land = grid["native"] == LAND_CODE
    with rasterio.open(work / "common" / "dep_subgrid.tif") as src:
        dep = src.read(1).astype(np.float32)
    with rasterio.open(base / tile_id / "sfincs_model" / "hmax_subgrid.tif") as src:
        hpc_hmax = np.where(np.isfinite(h := src.read(1).astype(np.float32)), h, 0.0)
    px_km2 = abs(grid["sub_tr"].a * grid["sub_tr"].e - grid["sub_tr"].b * grid["sub_tr"].d) / 1e6
    active = _upsample(grid["msk"] > 0, f)
    cells = land & active & ~_upsample(grid["wall"], f)
    wall_km = _upsample(grid["wall_km"], f)
    depth = {"hpc_wall": downscaled_depth(base / tile_id / "sfincs_model", grid, dep, land)}
    for name in VARIANTS:
        depth[name] = downscaled_depth(work / name, grid, dep, land)
    ref, ref_km = _neighbour_reference(base, tile_id, grid, shape)

    rows = [{"comparison": "downscale check: hpc_wall vs hmax_subgrid.tif",
             **_agreement(depth["hpc_wall"], np.where(land, hpc_hmax, np.nan), cells, px_km2)},
            {"comparison": "version: wall (local) vs hpc_wall", **_agreement(depth["wall"], depth["hpc_wall"],
                                                                              cells, px_km2)}]
    for name in ("outflow", "neumann"):
        rows.append({"comparison": f"{name} vs wall", **_agreement(depth[name], depth["wall"], cells, px_km2)})
    zone = cells & (wall_km < NEAR_MAX_KM) & (ref_km >= REFERENCE_MIN_KM)
    for name in ("hpc_wall", *VARIANTS):
        rows.append({"comparison": f"{name} vs neighbour interior (wall < {NEAR_MAX_KM:g} km, "
                                   f"neighbour wall >= {REFERENCE_MIN_KM:g} km)",
                     **_agreement(depth[name], ref, zone, px_km2), "zone_km2": float(zone.sum() * px_km2)})
    pd.DataFrame(rows).to_csv(work / "boundary_runs.csv", index=False)

    bins = np.digitize(wall_km, WALL_EDGES_KM)
    profile = []
    for b in range(len(WALL_EDGES_KM) + 1):
        sel = cells & (bins == b)
        for name in ("outflow", "neumann"):
            profile.append({"wall_bin": b, "variant": name, **_agreement(depth[name], depth["wall"], sel, px_km2)})
        zsel = zone & (bins == b)
        if zsel.any():
            for name in ("hpc_wall", *VARIANTS):
                profile.append({"wall_bin": b, "variant": f"{name} vs neighbour",
                                **_agreement(depth[name], ref, zsel, px_km2)})
    pd.DataFrame(profile).to_csv(work / "boundary_profile.csv", index=False)

    selection = []
    for name in ("hpc_wall", *VARIANTS):
        for v in FSF_SWEEP:
            p = run_path(base / tile_id / "outputs", f"eikonal_landcover_fsf{v}", RETURN_PERIOD)
            model, _, _, mshape = read_waterdepth(p)
            if mshape != shape:
                continue
            model = np.where(np.isfinite(model), model, 0.0)
            for mask_name, sel in (("all", cells), ("wall >= 5 km", cells & (wall_km >= 5.0))):
                selection.append({"sfincs": name, "fsf": float(v), "mask": mask_name,
                                  **_agreement(model, depth[name], sel, px_km2)})
    pd.DataFrame(selection).to_csv(work / "boundary_selection.csv", index=False)
    _quicklook(depth, ref, zone, grid, work, tile_id)


def _quicklook(depth: dict, ref: np.ndarray, zone: np.ndarray, grid: dict, work: Path, tile_id: str) -> None:
    step = 8
    wall_px = _upsample(grid["wall"], grid["factor"])[::step, ::step]
    panels = [("wall: peak depth (m)", depth["wall"], "viridis", (0, 3)),
              ("outflow - wall (m)", depth["outflow"] - depth["wall"], "RdBu", (-0.5, 0.5)),
              ("neumann - wall (m)", depth["neumann"] - depth["wall"], "RdBu", (-0.5, 0.5)),
              ("wall - neighbour interior, in zone (m)", np.where(zone, depth["wall"] - ref, np.nan), "RdBu",
               (-0.5, 0.5))]
    fig, axes = plt.subplots(1, 4, figsize=(16, 6))
    for ax, (title, arr, cmap, (lo, hi)) in zip(axes, panels):
        a = arr[::step, ::step]
        im = ax.imshow(np.where(np.isfinite(a), a, np.nan), cmap=cmap, vmin=lo, vmax=hi, origin="lower"
                       if grid["sub_tr"].e > 0 else "upper", interpolation="nearest")
        ax.contour(wall_px, levels=[0.5], colors="k", linewidths=0.5,
                   origin="lower" if grid["sub_tr"].e > 0 else "upper")
        ax.set_title(title, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, shrink=0.6)
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                         cwd=Path(__file__).parent).stdout.strip()
    fig.suptitle(f"SFINCS boundary variants, tile {tile_id}, RP{RETURN_PERIOD}, git {git}", fontsize=9)
    fig.tight_layout()
    fig.savefig(work / "boundary_runs_quicklook.png", dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("prepare", "compare"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--base-dir-name", required=True, help="the calibration run under paths.root")
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--tile-id", help="prepare: the tile to copy")
    args = parser.parse_args()
    base = Path(load_config(args.config)["paths"]["root"]) / args.base_dir_name
    if args.step == "prepare":
        if not args.tile_id:
            parser.error("prepare needs --tile-id")
        prepare(base, args.tile_id, args.work_dir)
    else:
        compare(base, args.work_dir)


if __name__ == "__main__":
    main()
