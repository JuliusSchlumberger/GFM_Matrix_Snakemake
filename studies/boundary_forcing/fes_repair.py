"""Prototype a rule-based FES2022 repair and score it at the GESLA tide gauges.

Automates Collings et al. (2026, Suppl. S2), who flag FES2022 cells by eye and re-extrapolate the
atlas from the rest. Here a native FES2022 cell is flagged where its tide jumps above the native
cells within NEIGHBOUR_STEPS grid steps through water (flagged cells peeled off until none is added)
or exceeds MAX_OBSERVED_FACTOR x the largest tide any usable gauge records. A target within
NEAR_FLAG_KM of a flagged cell then takes the inverse-distance mean of the complex constants of its
K_SOURCES nearest unflagged native cells through water outside the OSM land polygons; every other
target keeps FES2022. Tide amplitude is the sum of the five TIDE_SPEEDS amplitudes (m), the measure
of the gauge tide correction. The gauges take no part in the rule; they score it against FES2014,
production's version rule and, leave-one-out, after the kriged gauge correction.

Usage:
    python studies/boundary_forcing/fes_repair.py --out-dir <scratch> [--workers 8]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from scipy.ndimage import binary_dilation  # noqa: E402
from shapely import STRtree, box, unary_union  # noqa: E402
from sklearn.neighbors import BallTree  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from study_paths import CONFIG, catalog_path  # noqa: E402
from along_water import along_water_distances, land_water_window, window_bounds  # noqa: E402
from config_utils import load_config  # noqa: E402
from earth import EARTH_RADIUS_KM, KM_PER_DEG  # noqa: E402
from process_pool import process_pool  # noqa: E402
import tide_correction as tc  # noqa: E402
from gesla import DEDUP_KM  # noqa: E402
from tide_correction import TIDE_SPEEDS, WATER_CELL_M, WATER_SUPERSAMPLE  # noqa: E402

logger = logging.getLogger(__name__)

CONSTITUENTS = tuple(TIDE_SPEEDS)
CELLS_PER_DEG = 30
N_LAT, N_LON = 5401, 10800
NATIVE, LAKE = 0, 3  # mask_fes2022B.nc: 0 native ocean, 1 extrapolated, 2 land, 3 lake
CANDIDATE_CELLS = 5  # native cells this close (grid steps) to a non-native cell are tested
NEIGHBOUR_STEPS = 3
SPIKE_RATIO = 1.5
SPIKE_DIFF_M = 0.5
MIN_NEIGHBOURS = 3
MAX_OBSERVED_FACTOR = 1.1
MAX_PEEL = 30
K_SOURCES = 4
LIMIT_KM = 40.0
BLOCK_DEG = 0.25
WIDEN_FACTORS = (1, 2, 4, 8)
NEAR_FLAG_KM = 20.0  # FES's own extrapolation reaches 20 km (tide_prediction.CUTOFF_KM); beyond, FES is kept
LOG_OFF = 0.25  # |ln(gauge / FES)| above it: "off by more than ~25 %"

REGIONS = {  # (west, east, south, north): the known FES2022 problem areas and real macrotidal checks
    "fundy": (-67.0, -63.3, 44.3, 46.1),
    "forth": (-3.8, -2.5, 55.9, 56.15),
    "sf_bay": (-122.6, -121.8, 37.4, 38.2),
    "bangladesh": (88.5, 92.5, 21.0, 23.0),
    "gulf_of_california": (-115.2, -114.0, 30.8, 32.0),
    "magellan": (-70.6, -68.2, -53.7, -52.2),
    "st_lawrence": (-72.0, -69.0, 46.5, 48.5),
    "lynn_canal": (-136.0, -134.5, 58.0, 59.6),
}


def load_grids(fes_dir: Path, mask_path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """FES2022 mask and complex constants (m) of CONSTITUENTS on the native 1/30 deg grid."""
    with xr.open_dataset(mask_path) as ds:
        mask = ds["mask"].values
    mask = np.where(np.isfinite(mask), mask, 2).astype(np.uint8)
    hc = {}
    for c in CONSTITUENTS:
        with xr.open_dataset(fes_dir / f"{c}_fes2022.nc") as ds:
            if ds.amplitude.attrs.get("units") != "cm":
                raise ValueError(f"{c}: FES2022 amplitude units {ds.amplitude.attrs.get('units')!r}, expected cm")
            amp = ds.amplitude.values.astype(np.float32) / 100.0
            ph = np.radians(ds.phase.values.astype(np.float32))
        hc[c] = (amp * np.exp(-1j * ph)).astype(np.complex64)
        logger.info("loaded %s", c)
    if mask.shape != (N_LAT, N_LON):
        raise ValueError(f"FES2022 mask shape {mask.shape}, expected {(N_LAT, N_LON)}")
    return mask, hc


def amplitude_sum(hc: dict[str, np.ndarray]) -> np.ndarray:
    return sum(np.abs(v) for v in hc.values())


def cell_index(lonlat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    i = np.clip(np.round((lonlat[:, 1] + 90.0) * CELLS_PER_DEG).astype(int), 0, N_LAT - 1)
    j = np.round(np.mod(lonlat[:, 0], 360.0) * CELLS_PER_DEG).astype(int) % N_LON
    return i, j


def cell_lonlat(i: np.ndarray, j: np.ndarray) -> np.ndarray:
    lon = j / CELLS_PER_DEG
    return np.column_stack([np.where(lon > 180.0, lon - 360.0, lon), i / CELLS_PER_DEG - 90.0])


def candidates(mask: np.ndarray) -> np.ndarray:
    """Native cells within CANDIDATE_CELLS steps of a non-native cell (columns wrap)."""
    pad = CANDIDATE_CELLS
    other = np.pad(mask != NATIVE, ((0, 0), (pad, pad)), mode="wrap")
    near = binary_dilation(other, structure=np.ones((3, 3), bool), iterations=CANDIDATE_CELLS)[:, pad:-pad]
    return (mask == NATIVE) & near


def _offsets(steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    off = np.array([(di, dj) for di in range(-steps, steps + 1) for dj in range(-steps, steps + 1)
                    if (di, dj) != (0, 0)])
    adj = (np.abs(off[:, None, :] - off[None, :, :]).max(axis=2) == 1)
    return off, adj, np.abs(off).max(axis=1) == 1


def flag_cells(a: np.ndarray, mask: np.ndarray, a_max: float, ratio: float = SPIKE_RATIO,
               diff_m: float = SPIKE_DIFF_M, steps: int = NEIGHBOUR_STEPS) -> tuple[np.ndarray, pd.DataFrame]:
    """Flag native cells that jump above their native neighbours through water, or exceed a_max (m).

    Neighbours: native cells reached in <= `steps` 8-connected steps over native cells. A cell is a
    jump where its tide is `ratio` times and `diff_m` above the median of its unflagged
    neighbours (at least MIN_NEIGHBOURS); flagged cells leave the medians and the test repeats.
    """
    native = mask == NATIVE
    ci, cj = np.nonzero(candidates(mask))
    off, adj, first = _offsets(steps)
    ri = np.clip(ci[:, None] + off[None, :, 0], 0, N_LAT - 1)
    rj = (cj[:, None] + off[None, :, 1]) % N_LON
    nat = native[ri, rj]
    reach = nat & first[None, :]
    for _ in range(steps - 1):
        reach = nat & (first[None, :] | ((reach.astype(np.uint8) @ adj.astype(np.uint8)) > 0))
    vals = np.where(reach, a[ri, rj], np.nan).astype(np.float32)
    own = a[ci, cj]
    flagged = np.zeros(native.shape, bool)
    bound = own > a_max
    flagged[ci[bound], cj[bound]] = True
    rows = []
    for it in range(MAX_PEEL):
        v = np.where(flagged[ri, rj], np.nan, vals)
        n = np.isfinite(v).sum(axis=1)
        with np.errstate(all="ignore"):
            med = np.nanmedian(v, axis=1)
        ok = n >= MIN_NEIGHBOURS
        # upward only: FES overamplifies in under-resolved basins; a sharp drop behind an inlet is real
        jump = ok & (own > ratio * med) & (own - med > diff_m)
        new = jump & ~flagged[ci, cj]
        rows.append({"iteration": it, "new": int(new.sum())})
        if not new.any():
            break
        flagged[ci[new], cj[new]] = True
    logger.info("flagged %d cells (%d over the bound) of %d candidates", flagged.sum(), bound.sum(), len(ci))
    return flagged, pd.DataFrame(rows)


def _block_task(args) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    out = []
    for tgt_idx, tgt_lonlat, src_lonlat, src_hc, land, centre, half_km in args:
        d_line = BallTree(np.radians(src_lonlat[:, ::-1]), metric="haversine")
        water, rc = land_water_window(land, centre[0], centre[1], half_km, WATER_CELL_M, WATER_SUPERSAMPLE)
        d = (along_water_distances(water, WATER_CELL_M, rc(tgt_lonlat), rc(src_lonlat), limit_m=LIMIT_KM * 1000.0)
             if water.any() else np.full((len(tgt_lonlat), len(src_lonlat)), np.inf))
        fallback = ~np.isfinite(d).any(axis=1)
        if fallback.any():
            dist, idx = d_line.query(np.radians(tgt_lonlat[fallback][:, ::-1]), k=min(K_SOURCES, len(src_lonlat)))
            line = np.full((fallback.sum(), len(src_lonlat)), np.inf)
            np.put_along_axis(line, idx, dist * EARTH_RADIUS_KM * 1000.0, axis=1)
            d[fallback] = line
        k = min(K_SOURCES, d.shape[1])
        order = np.argsort(d, axis=1)[:, :k]
        dk = np.take_along_axis(d, order, axis=1)
        w = np.where(np.isfinite(dk), 1.0 / np.maximum(dk, 1.0) ** 2, 0.0)
        hc = np.einsum("tk,tkc->tc", w, src_hc[order]) / w.sum(axis=1, keepdims=True)
        out.append((tgt_idx, hc, fallback))
    return out


def reextrapolate(targets: np.ndarray, hc: dict[str, np.ndarray], source_ok: np.ndarray, land_path: Path,
                  workers: int) -> tuple[np.ndarray, np.ndarray]:
    """Constants (target, constituent) from the K_SOURCES nearest `source_ok` cells through water.

    Targets are batched per BLOCK_DEG cell; each batch searches a water window reaching LIMIT_KM
    beyond its block. Targets that reach no source through water take straight-line distances.
    """
    block = np.floor(targets / BLOCK_DEG).astype(int)
    _, inv = np.unique(block, axis=0, return_inverse=True)
    inv = inv.ravel()
    margin_rows = int(np.ceil(LIMIT_KM / KM_PER_DEG * CELLS_PER_DEG)) + 2
    batches, windows = [], []
    for b in range(inv.max() + 1):
        t = np.flatnonzero(inv == b)
        lon0, lat0 = targets[t].min(axis=0)
        lon1, lat1 = targets[t].max(axis=0)
        centre = np.array([(lon0 + lon1) / 2, (lat0 + lat1) / 2])
        half_km = LIMIT_KM + 0.5 * 111.0 * max(lat1 - lat0, (lon1 - lon0) * np.cos(np.radians(centre[1]))) + 2.0
        i0, j0 = cell_index(np.array([[lon0, lat0]]))
        i1, j1 = cell_index(np.array([[lon1, lat1]]))
        # far up a river no source lies within LIMIT_KM: widen the source search (straight-line fallback)
        for grow in WIDEN_FACTORS:
            m_rows = margin_rows * grow
            m_cols = int(np.ceil(m_rows / max(np.cos(np.radians(max(abs(lat0), abs(lat1)))), 0.05)))
            rows = np.arange(max(i0[0] - m_rows, 0), min(i1[0] + m_rows, N_LAT - 1) + 1)
            span = (j1[0] - j0[0]) % N_LON
            cols = (j0[0] - m_cols + np.arange(span + 2 * m_cols + 1)) % N_LON
            si, sj = np.nonzero(source_ok[np.ix_(rows, cols)])
            if len(si):
                break
        else:
            raise ValueError(f"no unflagged native FES2022 cell within {WIDEN_FACTORS[-1]} x {LIMIT_KM} km of {centre}")
        gi, gj = rows[si], cols[sj]
        src_hc = np.stack([hc[c][gi, gj] for c in CONSTITUENTS], axis=1)
        batches.append([t, targets[t], cell_lonlat(gi, gj), src_hc, centre, half_km])
        windows.append(box(*window_bounds(centre[0], centre[1], half_km)))
    land = gpd.read_file(land_path, mask=unary_union(windows)).geometry.to_numpy()
    tree = STRtree(land)
    items = [(t, tl, sl, sh, land[tree.query(w)], c, h) for (t, tl, sl, sh, c, h), w in zip(batches, windows)]
    out = np.full((len(targets), len(CONSTITUENTS)), np.nan + 0j, dtype=np.complex128)
    fallback = np.zeros(len(targets), bool)
    chunks = [items[i:i + 4] for i in range(0, len(items), 4)]
    with process_pool(workers) as pool:
        for res in pool.map(_block_task, chunks):
            for t, h, fb in res:
                out[t], fallback[t] = h, fb
    return out, fallback


def gauge_scores(g: pd.DataFrame, columns: dict[str, str]) -> pd.DataFrame:
    """Mean |ln(gauge / FES)| and the count off by more than LOG_OFF, overall and by group."""
    rows = []
    for group, sel in [("all", np.ones(len(g), bool)),
                       ("on native cell", g.fes_class == "native"),
                       ("on extrapolated cell", g.fes_class == "extrapolated"),
                       ("on land or lake cell", g.fes_class.isin(["land", "lake"])),
                       ("gauge tide > 2 m", g.a_gauge_m > 2.0),
                       ("near a flagged cell", g.near_flag)]:
        for name, col in columns.items():
            e = np.abs(np.log(g.loc[sel, "a_gauge_m"] / g.loc[sel, col]))
            rows.append({"group": group, "n": int(sel.sum()), "fes": name, "mae_log": float(e.mean()),
                         f"n_off_{LOG_OFF}": int((e > LOG_OFF).sum())})
    return pd.DataFrame(rows)


def plot_regions(nodes: pd.DataFrame, flagged_lonlat: np.ndarray, out: Path) -> None:
    """Quick-look: per region, node tide amplitude before and after the repair, flagged cells marked."""
    names = [r for r in REGIONS if (nodes.region == r).any()]
    fig, axes = plt.subplots(len(names), 2, figsize=(10, 3.2 * len(names)), squeeze=False)
    for row, r in zip(axes, names):
        sel = nodes[nodes.region == r]
        w, e, s, n = REGIONS[r]
        vmax = float(np.nanpercentile(np.r_[sel.a_prod_m, sel.a_repair_m], 99))
        f = flagged_lonlat[(flagged_lonlat[:, 0] >= w) & (flagged_lonlat[:, 0] <= e)
                           & (flagged_lonlat[:, 1] >= s) & (flagged_lonlat[:, 1] <= n)]
        for ax, col, label in zip(row, ("a_prod_m", "a_repair_m"), ("production FES2022", "repaired")):
            sc = ax.scatter(sel.lon, sel.lat, c=sel[col], s=3, cmap="viridis", vmin=0, vmax=vmax)
            ax.scatter(f[:, 0], f[:, 1], marker="x", s=10, c="red", lw=0.6)
            ax.set_xlim(w, e)
            ax.set_ylim(s, n)
            ax.set_title(f"{r}: {label} (x = flagged cell)", fontsize=8)
            fig.colorbar(sc, ax=ax, label="Tide amplitude sum (m)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config(CONFIG)
    product = Path(cfg["boundary_conditions"]["storm_tide_product_dir"])
    fes_dir = product / "cache" / "fes2022" / "fes2022b" / "ocean_tide_extrapolated"
    mask_path = catalog_path("fes2022_ocean_tide").parent / "mask_fes2022B.nc"
    land_path = catalog_path("land_polygons")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    gauges = pd.read_parquet(product / "gauges" / "tide_gauges.parquet")
    gauges = gauges[gauges.usable & np.isfinite(gauges.log_ratio_fes2022)].reset_index(drop=True)
    gauges["a_gauge_m"] = gauges[[f"amp_{c}_m" for c in CONSTITUENTS]].sum(axis=1)
    a_max = MAX_OBSERVED_FACTOR * float(gauges.a_gauge_m.max())
    logger.info("bound: %.2f m (%.2f x the largest gauge tide)", a_max, MAX_OBSERVED_FACTOR)

    mask, hc = load_grids(fes_dir, mask_path)
    a = amplitude_sum(hc)
    flagged, peel = flag_cells(a, mask, a_max)
    peel.to_csv(args.out_dir / "peel_iterations.csv", index=False)
    fi, fj = np.nonzero(flagged)
    flagged_lonlat = cell_lonlat(fi, fj)
    pd.DataFrame({"lon": flagged_lonlat[:, 0], "lat": flagged_lonlat[:, 1], "a_m": a[fi, fj],
                  "over_bound": a[fi, fj] > a_max}).to_csv(args.out_dir / "flagged_cells.csv", index=False)
    native = mask == NATIVE

    gl = gauges[["lon", "lat"]].to_numpy(dtype=float)
    gi, gj = cell_index(gl)
    gauges["fes_class"] = pd.Series(mask[gi, gj]).map({0: "native", 1: "extrapolated", 2: "land", 3: "lake"}).to_numpy()
    tree = BallTree(np.radians(flagged_lonlat[:, ::-1]), metric="haversine") if len(fi) else None
    flag_km = tree.query(np.radians(gl[:, ::-1]))[0][:, 0] * EARTH_RADIUS_KM if tree else np.full(len(gl), np.inf)
    gauges["near_flag"] = flag_km < tc.CORRECTION_KM
    h, fb = reextrapolate(gl, hc, native & ~flagged, land_path, args.workers)
    local = flag_km < NEAR_FLAG_KM
    gauges["a_repair_m"] = np.where(local, np.abs(h).sum(axis=1), gauges.amp_fes2022_m)
    gauges["fallback_repair"] = fb & local

    # production's version rule, as the atlas of each gauge's nearest coastline node
    nodes_all = pd.read_parquet(product / "node_levels.parquet", columns=["lon", "lat", "atlas"])
    node_tree = BallTree(np.radians(nodes_all[["lat", "lon"]].to_numpy()), metric="haversine")
    use14 = nodes_all.atlas.to_numpy()[node_tree.query(np.radians(gl[:, ::-1]))[1][:, 0]] == "fes2014"
    gauges["atlas_fes2014"] = use14
    gauges["a_version_m"] = np.where(use14, gauges.amp_fes2014_m, gauges.amp_fes2022_m)
    gauges["a_repair_version_m"] = np.where(local, gauges.a_repair_m, gauges.a_version_m)
    variants = {"FES2022": "amp_fes2022_m", "FES2014": "amp_fes2014_m", "FES2022 + version rule": "a_version_m",
                "FES2022 repaired": "a_repair_m", "repaired + version rule": "a_repair_version_m"}

    # leave-one-out gauge correction, as production applies it at the nodes
    links = tc.water_links(gl, gl, land_path, args.workers)
    for name, col in list(variants.items()):
        factor, _ = tc.correction_factors(gl, gl, np.log(gauges.a_gauge_m / gauges[col]).to_numpy(),
                                          exclude_km=DEDUP_KM, links=links)
        gauges[f"{col}_corrected"] = gauges[col] * factor
        variants[f"{name}, corrected"] = f"{col}_corrected"
    gauges.to_parquet(args.out_dir / "gauge_amplitudes.parquet")
    scores = gauge_scores(gauges, variants)
    scores.to_csv(args.out_dir / "gauge_scores.csv", index=False)
    print(scores.to_string(index=False))

    nz = np.load(product / "cache" / "node_fes_constants.npz")
    cons = list(nz["constituents"]) if "constituents" in nz.files else None
    nl = nz["lonlat"]
    region = np.full(len(nl), "", dtype=object)
    for r, (w, e, s, n) in REGIONS.items():
        region[(nl[:, 0] >= w) & (nl[:, 0] <= e) & (nl[:, 1] >= s) & (nl[:, 1] <= n)] = r
    sel = np.flatnonzero(region != "")
    nodes = pd.DataFrame({"lon": nl[sel, 0], "lat": nl[sel, 1], "region": region[sel]})
    if cons is None:
        from tide_prediction import fes2022_model
        cons = list(fes2022_model(product / "cache" / "fes2022").constituents)
    nodes["a_prod_m"] = np.abs(nz["fes2022"][sel][:, [cons.index(c) for c in CONSTITUENTS]]).sum(axis=1)
    h, fb = reextrapolate(nl[sel], hc, native & ~flagged, land_path, args.workers)
    node_flag_km = (tree.query(np.radians(nl[sel][:, ::-1]))[0][:, 0] * EARTH_RADIUS_KM if tree
                    else np.full(len(sel), np.inf))
    node_local = node_flag_km < NEAR_FLAG_KM
    nodes["a_repair_m"] = np.where(node_local, np.abs(h).sum(axis=1), nodes.a_prod_m)
    nodes["fallback"] = fb & node_local
    nodes.to_parquet(args.out_dir / "region_nodes.parquet")
    summary = nodes.groupby("region").agg(n=("lon", "size"), prod_p50=("a_prod_m", "median"),
                                          prod_max=("a_prod_m", "max"), repair_p50=("a_repair_m", "median"),
                                          repair_max=("a_repair_m", "max"), fallback=("fallback", "sum"))
    summary.to_csv(args.out_dir / "region_summary.csv")
    print(summary.round(2).to_string())
    plot_regions(nodes, flagged_lonlat, args.out_dir / "fes_repair_regions.png")


if __name__ == "__main__":
    main()
