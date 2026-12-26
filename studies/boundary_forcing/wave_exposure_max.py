"""Compare node wave exposure as the max over storm directions (`wave_setup.exposure`) with the share-weighted mean.

Reads the storm-tide product's cached fetch factors, storm directions and node stations; writes a
table and quick-look maps to --out. Usage: python wave_exposure_max.py --out <scratch>
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.neighbors import BallTree  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
import wave_setup as ws  # noqa: E402
from config_utils import load_config  # noqa: E402

logger = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6371.0
STEP_KM = 3.0
BOXES = {
    "Fiji": (176.5, 180.5, -19.5, -15.5),
    "New Caledonia": (163.5, 168.5, -23.0, -19.5),
    "Puerto Rico": (-67.5, -65.2, 17.8, 18.6),
    "Cagayan": (120.5, 122.5, 17.5, 19.0),
    "Hainan": (108.5, 111.2, 18.0, 20.2),
    "Netherlands": (3.3, 7.3, 51.3, 53.6),
}


def node_directions(neighbours: np.ndarray, weights: np.ndarray, station_directions: np.ndarray) -> np.ndarray:
    has = station_directions.sum(axis=1) > 0
    w = np.where(has[neighbours], weights, 0.0)
    total = w.sum(axis=1, keepdims=True)
    out = np.einsum("nk,nkd->nd", w, station_directions[neighbours])
    return np.divide(out, total, out=np.zeros_like(out), where=total > 0)


def along_coast_step(lonlat: np.ndarray, values: dict[str, np.ndarray]) -> pd.DataFrame:
    """|difference| to the nearest other node within STEP_KM, quantiles per field."""
    tree = BallTree(np.radians(lonlat[:, ::-1]), metric="haversine")
    d, i = tree.query(np.radians(lonlat[:, ::-1]), k=2)
    near = d[:, 1] * EARTH_RADIUS_KM <= STEP_KM
    rows = {name: np.quantile(np.abs(v[near] - v[i[near, 1]]), [0.5, 0.9, 0.99]) for name, v in values.items()}
    return pd.DataFrame(rows, index=["p50", "p90", "p99"]).T


def load_inputs(product: Path, knn_power: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Node lon/lat, node storm directions, node smoothed fetch factors and the product's node exposure."""
    levels = pd.read_parquet(product / "levels.parquet", columns=["lon", "lat"])
    with np.load(product / "cache" / "wave_fetch_factors.npz") as f:
        factors = f["smoothed"][len(levels):].astype(np.float64)
    with np.load(product / "cache" / "node_water_stations.npz") as c:
        lonlat, st_lonlat, nb, km = c["lonlat"], c["station_lonlat"], c["neighbours"].copy(), c["km"].copy()
    straight = ~np.isfinite(km[:, 0])
    d, i = BallTree(np.radians(st_lonlat[:, ::-1]), metric="haversine").query(
        np.radians(lonlat[straight][:, ::-1]), k=nb.shape[1])
    nb[straight], km[straight] = i, d * EARTH_RADIUS_KM
    w = np.where(np.isfinite(km), np.maximum(km, 1e-3) ** -knn_power, 0.0)
    w /= w.sum(axis=1, keepdims=True)
    row = pd.Series(np.arange(len(levels)), index=pd.MultiIndex.from_arrays(
        [levels.lon.to_numpy(), levels.lat.to_numpy()]))
    st_rows = row.reindex(pd.MultiIndex.from_arrays([st_lonlat[:, 0], st_lonlat[:, 1]])).to_numpy()
    if np.isnan(st_rows).any():
        raise ValueError(f"{int(np.isnan(st_rows).sum())} node stations not found in levels.parquet")
    directions = pd.read_parquet(product / "setup_storm_directions.parquet").reindex(levels.index).fillna(0.0)
    station_dirs = directions.to_numpy(dtype=float)[st_rows.astype(int)]
    nodes = pd.read_parquet(product / "node_levels.parquet", columns=["wave_exposure"])
    return lonlat, node_directions(nb, w, station_dirs), factors, nodes.wave_exposure.to_numpy()


def _git_hash() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "nogit"


def quicklook(lonlat: np.ndarray, e_today: np.ndarray, e_max: np.ndarray, out: Path) -> list[Path]:
    tag = f"wave exposure, git {_git_hash()}"
    order = np.argsort(e_today)
    fig, axes = plt.subplots(3, 1, figsize=(12, 15), constrained_layout=True)
    for ax, v, name, cmap, lim in ((axes[0], e_today, "e share-weighted", "viridis", (0, 1)),
                                   (axes[1], e_max, "e_max", "viridis", (0, 1)),
                                   (axes[2], e_max - e_today, "e_max - e share-weighted", "RdBu_r", (-1, 1))):
        o = np.argsort(np.abs(v)) if name.startswith("e_max -") else np.argsort(v) if name == "e_max" else order
        sc = ax.scatter(lonlat[o, 0], lonlat[o, 1], c=v[o], s=0.3, cmap=cmap, vmin=lim[0], vmax=lim[1],
                        rasterized=True)
        fig.colorbar(sc, ax=ax, shrink=0.7)
        ax.set_title(f"{name} | {tag}")
        ax.set_xlim(-180, 180)
        ax.set_ylim(-60, 80)
    paths = [out / "wave_exposure_global.png"]
    fig.savefig(paths[0], dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(len(BOXES), 3, figsize=(15, 4 * len(BOXES)), constrained_layout=True)
    for row, (region, (x0, x1, y0, y1)) in zip(axes, BOXES.items()):
        sel = (lonlat[:, 0] >= x0) & (lonlat[:, 0] <= x1) & (lonlat[:, 1] >= y0) & (lonlat[:, 1] <= y1)
        for ax, v, name, cmap, lim in ((row[0], e_today, "e share-weighted", "viridis", (0, 1)),
                                       (row[1], e_max, "e_max", "viridis", (0, 1)),
                                       (row[2], e_max - e_today, "e_max - e share-weighted", "RdBu_r", (-1, 1))):
            sc = ax.scatter(lonlat[sel, 0], lonlat[sel, 1], c=v[sel], s=3, cmap=cmap, vmin=lim[0], vmax=lim[1])
            fig.colorbar(sc, ax=ax, shrink=0.8)
            ax.set_title(f"{region}: {name}, median {np.median(v[sel]):.2f}" if sel.any() else region)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect(1.0 / np.cos(np.radians(0.5 * (y0 + y1))))
    fig.suptitle(tag)
    paths.append(out / "wave_exposure_zooms.png")
    fig.savefig(paths[1], dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    bins = np.linspace(0, 1, 41)
    ax.hist(e_today, bins, histtype="step", label="e share-weighted")
    ax.hist(e_max, bins, histtype="step", label="e_max")
    ax.set_xlabel("Wave exposure (-)")
    ax.set_ylabel("Nodes")
    ax.legend(frameon=False)
    ax.set_title(tag)
    paths.append(out / "wave_exposure_hist.png")
    fig.savefig(paths[2], dpi=150)
    plt.close(fig)
    return paths


def summary(lonlat: np.ndarray, fields: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = {}
    for name, v in fields.items():
        r = {"p10": np.quantile(v, 0.1), "p50": np.median(v), "p90": np.quantile(v, 0.9),
             "share_gt_0.5": np.mean(v > 0.5), "share_gt_0.8": np.mean(v > 0.8), "share_eq_0": np.mean(v == 0)}
        for region, (x0, x1, y0, y1) in BOXES.items():
            sel = (lonlat[:, 0] >= x0) & (lonlat[:, 0] <= x1) & (lonlat[:, 1] >= y0) & (lonlat[:, 1] <= y1)
            r[f"median_{region}"] = np.median(v[sel])
        rows[name] = r
    return pd.DataFrame(rows).T


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Output directory (scratch)")
    parser.add_argument("--config", default=str(REPO / "snakemake_workflow" / "config" / "config.yml"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_config(args.config)
    product = Path(config["boundary_conditions"]["storm_tide_product_dir"])
    args.out.mkdir(parents=True, exist_ok=True)

    lonlat, directions, factors, e_product = load_inputs(product, float(config["simulation"]["flooding"]["idw_power"]))
    e_today = np.sum(directions * factors, axis=1)
    fields = {"e_today": e_today, "e_max": ws.exposure(directions, factors),
              "e_max_no_spread": ws.exposure(directions, factors, s=0),
              "e_max_all_dirs": ws.exposure(directions, factors, coverage=1.0)}
    for name in ("e_today", "e_max"):
        logger.info("Product wave_exposure vs %s: max |difference| %.2e", name,
                    np.nanmax(np.abs(fields[name] - e_product)))
    table = summary(lonlat, fields).join(along_coast_step(lonlat, fields).add_prefix("step_"))
    table.to_csv(args.out / "wave_exposure_summary.csv", float_format="%.3f")
    print(table.T.round(3).to_string())
    for path in quicklook(lonlat, e_today, fields["e_max"], args.out):
        print(path)


if __name__ == "__main__":
    main()
