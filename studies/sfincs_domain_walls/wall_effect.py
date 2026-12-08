"""Measure how the walled sides of SFINCS tile domains shape its flood and the calibration scores.

SFINCS closes a tile side wherever land, a lake or a river reaches it (an active cell next to the grid
edge or an inactive no-data cell: no flux), so a flood reaching the side ponds there, while the flood
models have no mass to pond. Read-only on a calibration run (--base-dir-name), RP100:

- tiles: per tile the wall cells, how much of them SFINCS wets, and each run of RUNS against SFINCS by
  distance to the wall x distance to the coast, split by whether the place lies in a flood patch
  (SFINCS or connected-bathtub wet land, 8-connected) that reaches a wall (tile_bins.csv,
  tile_summary.csv, tiles/<id>.npz with the coarse wall distance for the pair pass);
- pairs: overlapping tiles solve the same place twice, once nearer to a wall and once farther from one;
  per place the two solves of SFINCS and of each run of PAIR_RUNS (pair_bins.csv).

Entry point `main()`, e.g. ``python wall_effect.py --config <cfg> --base-dir-name
calibration_roughness_SFINCS --bbox 88 21 92 24 --out-dir <scratch>``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from affine import Affine
from rasterio.warp import Resampling, reproject
from scipy import ndimage
from shapely.geometry import box

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "sfincs_tiles"))
from calibration_paths import read_waterdepth, run_path  # noqa: E402
from sfincs_grid import read_sfincs_mask  # noqa: E402
from subgrid_coast import NODATA_CODE, native_mask_on_grid  # noqa: E402

sys.path.insert(0, str(_REPO / "src"))
from config_utils import load_config  # noqa: E402
from lake_river_surface import LAKE_CODE, LAND_CODE, OCEAN_CODE, RIVER_CODE  # noqa: E402

RETURN_PERIOD = 100
WET_M = 0.01  # flood_agreement.WET_THRESHOLD_M
WALL_WET_M = 0.05  # zsmax above the cell's lowest bed level (map zb): water stood at the wall cell
WALL_EDGES_KM = np.array([0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0])
COAST_EDGES_KM = np.array([1.0, 2.0, 5.0, 10.0, 20.0])
N_WALL, N_COAST = len(WALL_EDGES_KM) + 1, len(COAST_EDGES_KM) + 1
N_BIN = N_WALL * N_COAST
FSF_SWEEP = ("0.1", "0.15", "0.2", "0.25", "0.3", "0.35", "0.4", "0.5", "0.6", "0.8")
RATE_SWEEP = ("0.05", "0.075", "0.1", "0.125", "0.15", "0.2", "0.3", "0.45")
RUNS = (*(f"eikonal_landcover_fsf{v}" for v in FSF_SWEEP), *(f"eikonal_uniform_rate{v}" for v in RATE_SWEEP),
        "eikonal_landcover_cap_fsf0.35", "bathtub_connected", "bathtub")
PAIR_RUNS = ("eikonal_landcover_fsf0.35", "bathtub_connected")
CLASS_NAMES = {LAND_CODE: "land", OCEAN_CODE: "ocean", LAKE_CODE: "lake", RIVER_CODE: "river"}
_STRUCTURE_8 = np.ones((3, 3), dtype=bool)


def _block_count(a: np.ndarray, f: int) -> np.ndarray:
    r, c = a.shape[0] // f, a.shape[1] // f
    return a[: r * f, : c * f].reshape(r, f, c, f).sum(axis=(1, 3), dtype=np.int32)


def _upsample(a: np.ndarray, f: int) -> np.ndarray:
    return np.repeat(np.repeat(a, f, axis=0), f, axis=1)


def _cell_m(transform: Affine) -> tuple[float, float]:
    return float(np.hypot(transform.b, transform.e)), float(np.hypot(transform.a, transform.d))


def wall_cells(msk: np.ndarray, beyond_tile: np.ndarray) -> np.ndarray:
    """Mark active (msk 1) cells with a face on the grid edge or on an inactive `beyond_tile` cell."""
    beyond = np.pad((msk == 0) & beyond_tile, 1, constant_values=True)
    face = beyond[:-2, 1:-1] | beyond[2:, 1:-1] | beyond[1:-1, :-2] | beyond[1:-1, 2:]
    return (msk == 1) & face


def map_zsmax(sfincs_dir: Path, msk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (zsmax, zb) of sfincs_map.nc (m) in read_sfincs_mask's orientation of `msk`."""
    with xr.open_dataset(sfincs_dir / "sfincs_map.nc") as ds:
        zsmax = ds["zsmax"].values.reshape(ds["zsmax"].shape[-2:]).astype(np.float32)
        zb = ds["zb"].values.astype(np.float32)
        map_msk = np.nan_to_num(ds["msk"].values).astype(np.uint8)
    if not np.array_equal(map_msk, msk):
        zsmax, zb, map_msk = np.flipud(zsmax), np.flipud(zb), np.flipud(map_msk)
    if not np.array_equal(map_msk, msk):
        raise ValueError(f"{sfincs_dir}: sfincs_map.nc msk does not match sfincs.msk/ind")
    zsmax = np.where(np.isfinite(zsmax) & (zsmax > -1000.0), zsmax, np.nan).astype(np.float32)
    return zsmax, zb


def map_depth(sfincs_dir: Path, msk: np.ndarray) -> np.ndarray:
    """Return zsmax minus the cell's lowest bed level (m), NaN where zsmax is missing."""
    zsmax, zb = map_zsmax(sfincs_dir, msk)
    return zsmax - zb


def _bincount(idx: np.ndarray, weights: np.ndarray | None, n: int) -> np.ndarray:
    return np.bincount(idx, weights=weights, minlength=n)[:n]


def tile_grid(base: Path, tile_id: str) -> dict:
    """Return a tile's SFINCS grid, native mask on its subgrid, wall cells and wall/coast distances (km)."""
    sfincs_dir = base / tile_id / "sfincs_model"
    msk, coarse_tr, crs = read_sfincs_mask(sfincs_dir)
    with rasterio.open(sfincs_dir / "hmax_subgrid.tif") as src:
        sub_tr, shape = src.transform, src.shape
    f = int(round(_cell_m(coarse_tr)[1] / _cell_m(sub_tr)[1]))
    if (msk.shape[0] * f, msk.shape[1] * f) != shape:
        raise ValueError(f"tile {tile_id}: SFINCS grid {msk.shape} x {f} does not nest into subgrid {shape}")
    native = native_mask_on_grid(base / tile_id / "inputs" / "mask.tif", sub_tr, crs, shape)
    half = f * f / 2.0
    beyond_tile = _block_count(native == NODATA_CODE, f) >= half
    shares = np.stack([_block_count(native == code, f) for code in CLASS_NAMES])
    coarse_class = np.array(list(CLASS_NAMES))[shares.argmax(axis=0)]
    ocean_c = shares[list(CLASS_NAMES).index(OCEAN_CODE)] >= half
    wall = wall_cells(msk, beyond_tile)
    rows_m, cols_m = _cell_m(coarse_tr)
    wall_km = (ndimage.distance_transform_edt(~wall, sampling=(rows_m, cols_m)) / 1000.0
               if wall.any() else np.full(msk.shape, np.inf)).astype(np.float32)
    coast_km = (ndimage.distance_transform_edt(~ocean_c, sampling=(rows_m, cols_m)) / 1000.0
                if ocean_c.any() else np.full(msk.shape, np.inf)).astype(np.float32)
    return {"msk": msk, "coarse_tr": coarse_tr, "crs": crs, "sub_tr": sub_tr, "shape": shape, "factor": f,
            "native": native, "coarse_class": coarse_class, "ocean": ocean_c, "wall": wall,
            "wall_km": wall_km, "coast_km": coast_km}


def tile_pass(base: Path, tile_id: str, out_dir: Path) -> tuple[list[dict], dict]:
    """Bin every run of RUNS against SFINCS for one tile; save its coarse wall distance for the pairs."""
    sfincs_dir = base / tile_id / "sfincs_model"
    g = tile_grid(base, tile_id)
    msk, coarse_tr, crs, sub_tr, shape, f = (g[k] for k in ("msk", "coarse_tr", "crs", "sub_tr", "shape", "factor"))
    native, coarse_class, wall, wall_km, coast_km = (g[k] for k in ("native", "coarse_class", "wall", "wall_km",
                                                                    "coast_km"))
    with rasterio.open(sfincs_dir / "hmax_subgrid.tif") as src:
        sfincs = src.read(1).astype(np.float32)
        nodata = src.nodata
    if nodata is not None and not np.isnan(nodata):
        sfincs[sfincs == nodata] = np.nan
    cols_m = _cell_m(coarse_tr)[1]
    wall_depth = map_depth(sfincs_dir, msk)

    land = native == LAND_CODE
    score = land & _upsample(msk > 0, f)
    wet_s = score & np.isfinite(sfincs) & (sfincs > WET_M)
    def _run(key: str) -> np.ndarray | None:
        p = run_path(base / tile_id / "outputs", key, RETURN_PERIOD)
        if not p.exists():
            return None
        depth, _, _, rshape = read_waterdepth(p)
        return depth if rshape == shape else None

    envelope = wet_s.copy()
    connected = _run("bathtub_connected")
    if connected is not None:
        envelope |= score & np.isfinite(connected) & (connected > WET_M)
    del connected
    labels, _ = ndimage.label(envelope, structure=_STRUCTURE_8)
    touching = np.unique(labels[_upsample(wall, f) & (labels > 0)])
    keep = np.zeros(labels.max() + 1, dtype=bool)
    keep[touching] = True
    reach = keep[labels]
    del labels

    bin_c = (np.digitize(wall_km, WALL_EDGES_KM) * N_COAST + np.digitize(coast_km, COAST_EDGES_KM)).astype(np.uint8)
    idx_all = _upsample(bin_c, f) + (N_BIN * reach).astype(np.uint8)
    n = 2 * N_BIN
    px_km2 = abs(sub_tr.a * sub_tr.e - sub_tr.b * sub_tr.d) / 1e6
    idx = idx_all[score]
    s_wet = wet_s[score]
    s_depth = np.where(np.isfinite(sfincs), sfincs, 0.0)[score].astype(np.float64)
    base_cols = {"scored_km2": _bincount(idx, None, n) * px_km2,
                 "sfincs_wet_km2": _bincount(idx[s_wet], None, n) * px_km2,
                 "sfincs_depth_sum": _bincount(idx[s_wet], s_depth[s_wet], n) * px_km2}
    rows = []
    for key in ("sfincs", *RUNS):
        cols = dict(base_cols)
        if key != "sfincs":
            depth = _run(key)
            if depth is None:
                continue
            m_wet = (np.isfinite(depth) & (depth > WET_M))[score]
            m_depth = np.where(np.isfinite(depth), depth, 0.0)[score].astype(np.float64)
            both = m_wet & s_wet
            err = m_depth[both] - s_depth[both]
            cols.update(matched_km2=_bincount(idx[both], None, n) * px_km2,
                        model_only_km2=_bincount(idx[m_wet & ~s_wet], None, n) * px_km2,
                        sfincs_only_km2=_bincount(idx[~m_wet & s_wet], None, n) * px_km2,
                        err_sum=_bincount(idx[both], err, n) * px_km2,
                        abs_err_sum=_bincount(idx[both], np.abs(err), n) * px_km2,
                        sq_err_sum=_bincount(idx[both], err * err, n) * px_km2,
                        both_sfincs_depth_sum=_bincount(idx[both], s_depth[both], n) * px_km2,
                        model_wet_km2=_bincount(idx[m_wet], None, n) * px_km2)
        for b in np.flatnonzero(base_cols["scored_km2"] > 0):
            r, wc = divmod(int(b), N_BIN)
            wb, cb = divmod(wc, N_COAST)
            rows.append({"tile_id": tile_id, "run": key, "reach": bool(r), "wall_bin": wb, "coast_bin": cb,
                         **{k: float(v[b]) for k, v in cols.items()}})

    cell_km = cols_m / 1000.0
    wet_wall = wall & np.isfinite(wall_depth) & (wall_depth > WALL_WET_M)
    sfincs_wet_km2 = float(wet_s.sum() * px_km2)
    wall_sg_km = _upsample(wall_km, f)
    summary = {"tile_id": tile_id, "cell_km": cell_km, "sfincs_wet_km2": sfincs_wet_km2,
               "sfincs_wet_reach_km2": float((wet_s & reach).sum() * px_km2),
               "max_wall_depth_m": float(np.nanmax(wall_depth[wall])) if wet_wall.any() else 0.0,
               "p90_wet_wall_depth_m": float(np.percentile(wall_depth[wet_wall], 90)) if wet_wall.any() else 0.0}
    for km in (1.0, 2.0, 5.0):
        summary[f"sfincs_wet_within_{km:g}km_km2"] = float((wet_s & (wall_sg_km < km)).sum() * px_km2)
    for code, name in CLASS_NAMES.items():
        summary[f"wall_{name}_km"] = float((wall & (coarse_class == code)).sum() * cell_km)
        summary[f"wet_wall_{name}_km"] = float((wet_wall & (coarse_class == code)).sum() * cell_km)
    del wall_sg_km

    reach_c = _block_count(reach, f) > 0
    (out_dir / "tiles").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "tiles" / f"{tile_id}.npz", msk=msk, wall_km=wall_km, reach=reach_c,
                        coarse_tr=np.array(coarse_tr)[:6], sub_tr=np.array(sub_tr)[:6], crs=str(crs), factor=f)
    return rows, summary


def _load_npz(out_dir: Path, tile_id: str) -> dict:
    with np.load(out_dir / "tiles" / f"{tile_id}.npz") as z:
        d = {k: z[k] for k in z.files}
    d["coarse_tr"], d["sub_tr"] = Affine(*d["coarse_tr"]), Affine(*d["sub_tr"])
    d["crs"], d["factor"] = str(d["crs"]), int(d["factor"])
    return d


def _window(a: dict, overlap_lonlat, shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    poly = gpd.GeoSeries([overlap_lonlat], crs="EPSG:4326").segmentize(0.01).to_crs(a["crs"]).iloc[0]
    xs, ys = np.asarray(poly.exterior.coords).T
    cols, rows = ~a["sub_tr"] * (xs, ys)
    r0, r1 = max(int(np.floor(rows.min())), 0), min(int(np.ceil(rows.max())), shape[0])
    c0, c1 = max(int(np.floor(cols.min())), 0), min(int(np.ceil(cols.max())), shape[1])
    return (r0, r1, c0, c1) if r1 > r0 and c1 > c0 else None


def _reproject_file(path: Path, dst_tr: Affine, crs: str, shape: tuple[int, int], decode: bool) -> np.ndarray:
    if decode:
        depth, src_tr, src_crs, _ = read_waterdepth(path)
        src_arr = np.where(np.isfinite(depth), depth, -1.0).astype(np.float32)
    else:
        with rasterio.open(path) as src:
            src_arr, src_tr, src_crs = src.read(1).astype(np.float32), src.transform, src.crs
            if src.nodata is not None and not np.isnan(src.nodata):
                src_arr[src_arr == src.nodata] = np.nan
        src_arr = np.where(np.isfinite(src_arr), src_arr, -1.0).astype(np.float32)
    out = np.full(shape, -1.0, dtype=np.float32)
    reproject(src_arr, out, src_transform=src_tr, src_crs=src_crs, dst_transform=dst_tr, dst_crs=crs,
              resampling=Resampling.nearest, src_nodata=-2.0, dst_nodata=-2.0)
    return out


def pair_pass(base: Path, out_dir: Path, a_id: str, b_id: str, overlap_lonlat) -> list[dict]:
    """Bin the nearer-to-wall and farther-from-wall solves of one overlap, SFINCS and PAIR_RUNS."""
    a, b = _load_npz(out_dir, a_id), _load_npz(out_dir, b_id)
    f = a["factor"]
    shape = (a["msk"].shape[0] * f, a["msk"].shape[1] * f)
    win = _window(a, overlap_lonlat, shape)
    if win is None:
        return []
    r0, r1, c0, c1 = win
    wshape = (r1 - r0, c1 - c0)
    win_tr = a["sub_tr"] * Affine.translation(c0, r0)
    rr, cc = np.arange(r0, r1) // f, np.arange(c0, c1) // f
    active_a = (a["msk"] > 0)[np.ix_(rr, cc)]
    d_a = a["wall_km"][np.ix_(rr, cc)]
    reach_a = a["reach"][np.ix_(rr, cc)]
    land = native_mask_on_grid(base / a_id / "inputs" / "mask.tif", win_tr, a["crs"], wshape) == LAND_CODE

    def _coarse_b(arr: np.ndarray, fill: float) -> np.ndarray:
        out = np.full(wshape, fill, dtype=np.float32)
        reproject(arr.astype(np.float32), out, src_transform=b["coarse_tr"], src_crs=b["crs"], dst_transform=win_tr,
                  dst_crs=a["crs"], resampling=Resampling.nearest, src_nodata=-9.0, dst_nodata=-9.0)
        return out

    active_b = _coarse_b(b["msk"], -9.0) > 0
    d_b = _coarse_b(b["wall_km"], -9.0)
    reach_b = _coarse_b(b["reach"], -9.0) > 0
    valid = land & active_a & active_b & (d_b >= 0)
    if not valid.any():
        return []
    near_is_a = d_a <= d_b
    d_near, d_far = np.minimum(d_a, d_b)[valid], np.maximum(d_a, d_b)[valid]
    reach_near = np.where(near_is_a, reach_a, reach_b)[valid]
    idx = ((np.digitize(d_near, WALL_EDGES_KM) * N_WALL + np.digitize(d_far, WALL_EDGES_KM))
           + N_WALL * N_WALL * reach_near).astype(np.int64)
    n = 2 * N_WALL * N_WALL
    px_km2 = abs(win_tr.a * win_tr.e - win_tr.b * win_tr.d) / 1e6
    near_sel = near_is_a[valid]

    sources = {"sfincs": ("sfincs_model/hmax_subgrid.tif", False)}
    sources.update({k: (str(run_path(Path("outputs"), k, RETURN_PERIOD)), True) for k in PAIR_RUNS})
    rows = []
    area = _bincount(idx, None, n) * px_km2
    for name, (rel, decode) in sources.items():
        pa, pb = base / a_id / rel, base / b_id / rel
        if not (pa.exists() and pb.exists()):
            continue
        h_a = _reproject_file(pa, win_tr, a["crs"], wshape, decode)[valid]
        h_b = _reproject_file(pb, win_tr, a["crs"], wshape, decode)[valid]
        h_near, h_far = np.where(near_sel, h_a, h_b), np.where(near_sel, h_b, h_a)
        wet_near, wet_far = h_near > WET_M, h_far > WET_M
        both = wet_near & wet_far
        diff = (h_near - h_far)[both].astype(np.float64)
        cols = {"area_km2": area,
                "both_km2": _bincount(idx[both], None, n) * px_km2,
                "near_only_km2": _bincount(idx[wet_near & ~wet_far], None, n) * px_km2,
                "far_only_km2": _bincount(idx[~wet_near & wet_far], None, n) * px_km2,
                "diff_sum": _bincount(idx[both], diff, n) * px_km2,
                "abs_diff_sum": _bincount(idx[both], np.abs(diff), n) * px_km2,
                "sq_diff_sum": _bincount(idx[both], diff * diff, n) * px_km2,
                "far_depth_sum": _bincount(idx[both], h_far[both].astype(np.float64), n) * px_km2}
        for k in np.flatnonzero(area > 0):
            r, nf = divmod(int(k), N_WALL * N_WALL)
            nb, fb = divmod(nf, N_WALL)
            rows.append({"tile_a": a_id, "tile_b": b_id, "source": name, "reach_near": bool(r),
                         "near_bin": nb, "far_bin": fb, **{c: float(v[k]) for c, v in cols.items()}})
    return rows


def _tile_job(base: Path, tile_id: str, out_dir: Path):
    try:
        return tile_id, *tile_pass(base, tile_id, out_dir), None
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        return tile_id, [], {}, f"{type(exc).__name__}: {exc}"


def _pair_job(base: Path, out_dir: Path, a_id: str, b_id: str, geom):
    try:
        return (a_id, b_id), pair_pass(base, out_dir, a_id, b_id, geom), None
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        return (a_id, b_id), [], f"{type(exc).__name__}: {exc}"


def tile_boxes(base: Path) -> gpd.GeoDataFrame:
    """Return the lon/lat model boxes (inputs/model_bbox.json) of the run's tiles with a SFINCS result."""
    def _box(d: Path) -> dict | None:
        bbox_path = d / "inputs" / "model_bbox.json"
        if bbox_path.exists() and (d / "sfincs_model" / "hmax_subgrid.tif").exists():
            return {"tile_id": d.name, "geometry": box(*json.loads(bbox_path.read_text()))}
        return None

    dirs = sorted((p for p in base.iterdir() if p.name.isdigit()), key=lambda p: int(p.name))
    with ThreadPoolExecutor(32) as pool:  # network stat calls dominate
        rows = [r for r in pool.map(_box, dirs) if r is not None]
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


def overlapping_pairs(tiles: gpd.GeoDataFrame) -> list[tuple[str, str, object]]:
    """Return (a, b, lon/lat overlap) for every pair of `tiles` sharing an area, a < b by id."""
    j = gpd.sjoin(tiles, tiles, predicate="intersects")
    j = j[j["tile_id_left"].astype(int) < j["tile_id_right"].astype(int)]
    geoms = tiles.set_index("tile_id").geometry
    out = []
    for a, b in zip(j["tile_id_left"], j["tile_id_right"]):
        g = geoms[a].intersection(geoms[b])
        if g.area > 0:
            out.append((a, b, g))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--base-dir-name", required=True, help="the calibration run under paths.root")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--bbox", nargs=4, type=float, metavar=("W", "S", "E", "N"),
                        help="only the tiles intersecting these lon/lat bounds (default: every tile)")
    parser.add_argument("--tile-ids-file", type=Path, help="only these tiles (whitespace-separated ids)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-tiles", action="store_true", help="reuse tile_bins.csv and tiles/*.npz")
    args = parser.parse_args()

    base = Path(load_config(args.config)["paths"]["root"]) / args.base_dir_name
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tiles = tile_boxes(base)
    if args.bbox:
        tiles = tiles[tiles.intersects(box(*args.bbox))].reset_index(drop=True)
    if args.tile_ids_file:
        tiles = tiles[tiles["tile_id"].isin(args.tile_ids_file.read_text().split())].reset_index(drop=True)
    print(f"{len(tiles)} tile(s)", flush=True)
    failed, t0 = [], time.time()

    if not args.skip_tiles:
        rows, summaries = [], []
        with ProcessPoolExecutor(args.workers) as pool:
            futures = [pool.submit(_tile_job, base, t, args.out_dir) for t in tiles["tile_id"]]
            for i, fut in enumerate(as_completed(futures), 1):
                tile_id, r, s, err = fut.result()
                if err:
                    failed.append(tile_id)
                    print(f"  [FAILED] tile {tile_id}: {err}", flush=True)
                rows += r
                if s:
                    summaries.append(s)
                print(f"  tiles {i}/{len(futures)} - {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(args.out_dir / "tile_bins.csv", index=False)
        pd.DataFrame(summaries).sort_values("tile_id", key=lambda s: s.astype(int)).to_csv(
            args.out_dir / "tile_summary.csv", index=False)

    done = {p.stem for p in (args.out_dir / "tiles").glob("*.npz")}
    pairs = [p for p in overlapping_pairs(tiles) if p[0] in done and p[1] in done]
    print(f"{len(pairs)} overlapping pair(s)", flush=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(_pair_job, base, args.out_dir, a, b, g) for a, b, g in pairs]
        for i, fut in enumerate(as_completed(futures), 1):
            pair, r, err = fut.result()
            if err:
                failed.append("-".join(pair))
                print(f"  [FAILED] pair {pair}: {err}", flush=True)
            rows += r
            if i % 10 == 0 or i == len(futures):
                print(f"  pairs {i}/{len(futures)} - {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(args.out_dir / "pair_bins.csv", index=False)
    if failed:
        print("Failed:", ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
