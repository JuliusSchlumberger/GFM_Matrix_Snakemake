"""Compare COAST-RP, RFA v2 and production with and without wave setup on the coastline nodes.

All in local mean sea level, at the return periods all four have. Production with setup: the
product's node levels; without setup: its rp<RP>_no_setup_m (surge + tide only); COAST-RP: the
nearest product station's COAST-RP level (no setup); RFA v2: the coastal_rfa source's node levels
(smoothed, falling tails repaired, datum converted). Groups: the setup class of the nearest RFA
point (within COAST_KM) and production's wave exposure (setup blend weight, 0 sheltered to 1 exposed).
Writes <study>/tables/nodes_differences.csv, nodes_setup_response.csv and <study>/figures/fig10_nodes.

Usage:
    python studies/coastal_rfa/node_comparison.py [--rfa-levels <coastal_rfa product_dir>/GFM_storm_tide_levels.nc]
        [--out-dir DIR]
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfa_figures as rf  # noqa: E402
import rfa_paths as sp  # noqa: E402

sys.path.insert(0, str(sp.REPO / "src"))
import coastal_rfa as cr  # noqa: E402
import storm_tide_product as stp  # noqa: E402
from boundaries import PRODUCT_LEVELS_FILENAME  # noqa: E402

log = logging.getLogger(__name__)
RPS = [rp for rp in stp.RPS if rp in cr.RFA_RPS]
FIGURE_RP = 100
COAST_KM = 5.0
EXPOSURE_BINS = [0.0, 0.1, 0.5, 0.9, 1.0]
SETUP_BINS = np.concatenate([[-1e-9], np.arange(0.1, 1.01, 0.1)])  # first bin keeps nodes without setup
DIFF_BREAKS = [-1.0, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1.0]
DIFF_TICKS = [-1.0, -0.5, -0.1, 0.1, 0.5, 1.0]
# Each against production without setup (surge + tide only), the term all four share.
VERSUS_NO_SETUP = {"COAST-RP": "coast_rp", "Production": "prod", "RFA v2": "rfa"}
COMPARISONS = {
    "production setup (with - without)": ("prod", "prod_ns"),
    "COAST-RP - production without setup": ("coast_rp", "prod_ns"),
    "RFA v2 - production without setup": ("rfa", "prod_ns"),
    "RFA v2 - production with setup": ("rfa", "prod"),
    "RFA v2 - COAST-RP": ("rfa", "coast_rp"),
}


def quantile_row(d: np.ndarray, **keys) -> dict:
    d = d[np.isfinite(d)]
    row = {**keys, "n": len(d)}
    if len(d):
        row |= {"median_m": np.median(d), "p05_m": np.quantile(d, 0.05), "p95_m": np.quantile(d, 0.95),
                "mean_abs_m": np.abs(d).mean()}
    return row


def difference_table(levels: dict[str, np.ndarray], groups: dict[str, np.ndarray], rps: list[int]) -> pd.DataFrame:
    """Quantiles of each COMPARISONS difference per RP, over all nodes and per group value."""
    rows = []
    for name, (a, b) in COMPARISONS.items():
        d = levels[a] - levels[b]
        for j, rp in enumerate(rps):
            rows.append(quantile_row(d[:, j], comparison=name, return_period=f"RP{rp}", group="all", value="all"))
            for group, values in groups.items():
                for v in pd.unique(values[pd.notna(values)]):
                    rows.append(quantile_row(d[values == v, j], comparison=name, return_period=f"RP{rp}",
                                             group=group, value=str(v)))
    return pd.DataFrame(rows)


def node_levels(product_dir: Path, rfa_levels: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    nodes = pd.read_parquet(product_dir / "node_levels.parquet",
                            columns=["lon", "lat", "wave_exposure", *[f"rp{rp}_m" for rp in RPS],
                                     *[f"rp{rp}_no_setup_m" for rp in RPS]])
    stations = pd.read_parquet(product_dir / "levels.parquet",
                               columns=["lon", "lat", *[f"coast_rp_rp{rp}_m" for rp in RPS]])
    n_stations = pq.ParquetFile(product_dir / "levels.parquet").metadata.num_rows
    near, near_km = cr.nearest(cr.ball_tree(stations.lon, stations.lat), nodes.lon, nodes.lat)
    nodes["coast_rp_station_km"] = near_km
    with xr.open_dataset(rfa_levels) as ds:
        x = ds.station_x_coordinate.values[n_stations:]
        if len(x) != len(nodes) or not np.allclose(x, nodes.lon) or not np.allclose(
                ds.station_y_coordinate.values[n_stations:], nodes.lat):
            raise ValueError(f"{rfa_levels} holds other coastline nodes than {product_dir}: rebuild the RFA source")
        rfa = np.column_stack([ds[f"storm_tide_rp_{rp:04d}"].values[n_stations:] for rp in RPS])
    levels = {"prod": nodes[[f"rp{rp}_m" for rp in RPS]].to_numpy(),
              "prod_ns": nodes[[f"rp{rp}_no_setup_m" for rp in RPS]].to_numpy(),
              "coast_rp": stations[[f"coast_rp_rp{rp}_m" for rp in RPS]].to_numpy()[near],
              "rfa": rfa}
    return nodes, levels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rfa-levels", default=None,
                        help="the coastal_rfa source's levels file (default: from the coastal_rfa scenario config)")
    parser.add_argument("--out-dir", default=None, help="tables/ and figures/ go here (default: <study>)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    product_dir = sp.product_dir()
    rfa_levels = Path(args.rfa_levels) if args.rfa_levels else Path(sp.config(
        str(sp.REPO / "snakemake_workflow" / "config" / "coastal_rfa_materialized.yml"))[
        "boundary_conditions"]["coastal_rfa"]["product_dir"]) / PRODUCT_LEVELS_FILENAME
    out = Path(args.out_dir) if args.out_dir else sp.study_dir()
    tables, figures = out / "tables", out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    nodes, levels = node_levels(product_dir, rfa_levels)
    points, _ = cr.read_rfa(sp.rfa_path())
    idx, km = cr.nearest(cr.ball_tree(points.lon, points.lat), nodes.lon, nodes.lat)
    rfa_setup = np.where(km <= COAST_KM, np.where(points.setup.to_numpy()[idx] == 1, "setup", "no setup"), None)
    exposure = pd.cut(nodes.wave_exposure, EXPOSURE_BINS, include_lowest=True).astype(str).to_numpy()
    groups = {"rfa_setup_class": rfa_setup, "production_wave_exposure": exposure}
    difference_table(levels, groups, RPS).to_csv(tables / "nodes_differences.csv", index=False)

    j = RPS.index(FIGURE_RP)
    setup_term = levels["prod"][:, j] - levels["prod_ns"][:, j]
    rfa_term = levels["rfa"][:, j] - levels["prod_ns"][:, j]
    response = []
    for cls in ("no setup", "setup"):
        b = rf.binned_median(setup_term[rfa_setup == cls], rfa_term[rfa_setup == cls], SETUP_BINS)
        response.append(b.assign(rfa_setup_class=cls))
    response = pd.concat(response, ignore_index=True)
    response.to_csv(tables / "nodes_setup_response.csv", index=False)

    rf.apply_style()
    fig = rf.plt.figure(figsize=(rf.DOUBLE_COLUMN_MM / 25.4, 150 / 25.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.2], hspace=0.35, wspace=0.3)
    ax = fig.add_subplot(grid[0, 0])
    for name, key in VERSUS_NO_SETUP.items():
        st = rf.DATASET_STYLES[name]
        q = np.nanquantile(levels[key] - levels["prod_ns"], [0.05, 0.5, 0.95], axis=0)
        ax.fill_between(RPS, q[0], q[2], color=st["color"], alpha=0.15, linewidth=0)
        ax.plot(RPS, q[1], color=st["color"], ls=st["ls"], marker=st["marker"], ms=3,
                label="Production (with setup)" if name == "Production" else name)
    ax.axhline(0, color="0.6", linewidth=0.5)
    ax.set_xscale("log")
    ax.set_xticks(RPS, ["" if rp == 500 else str(rp) for rp in RPS])  # 500 and 1000 collide at this width
    ax.minorticks_off()
    ax.set_xlabel("Return period (years, log scale)")
    ax.set_ylabel("Minus production without setup (m)")
    ax.legend(frameon=False, loc="upper left")
    rf.panel_letters(ax, "a", fontsize=9)

    ax = fig.add_subplot(grid[0, 1])
    st = rf.DATASET_STYLES["RFA v2"]
    for cls, ls in (("no setup", "--"), ("setup", "-")):
        b = response[response.rfa_setup_class == cls]
        b = b[b.n >= 50]
        ax.fill_between(b.x, b.q25, b.q75, color=st["color"], alpha=0.15, linewidth=0)
        ax.plot(b.x, b["median"], color=st["color"], ls=ls, label=f"RFA point: {cls}")
    ax.plot([0, 1], [0, 1], color="0.6", linewidth=0.5)
    ax.text(0.8, 0.86, "1:1", color="0.5", fontsize=7)
    ax.axhline(0, color="0.6", linewidth=0.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"Production setup, RP{FIGURE_RP} (m)")
    ax.set_ylabel("RFA v2 − production without setup (m)")
    ax.legend(frameon=False, loc="upper left")
    rf.panel_letters(ax, "b", fontsize=9)

    ax = fig.add_subplot(grid[1, :], projection=rf.MAP_PROJ)
    sc = rf.global_map(ax, nodes.lon, nodes.lat, levels["rfa"][:, j] - levels["prod"][:, j], DIFF_BREAKS, rf.DIFF_CMAP,
                       label=f"RFA v2 − production with setup, RP{FIGURE_RP} (m)", ticks=DIFF_TICKS)
    sc.colorbar.set_ticklabels([f"{v:g}".replace("-", "−") for v in DIFF_TICKS])
    rf.panel_letters(ax, "c", fontsize=9)
    path = figures / "fig10_nodes"
    rf.save_figure(fig, path)
    rf.plt.close(fig)

    def med(a: np.ndarray) -> float:
        return float(np.nanmedian(a))

    exposed = rfa_setup == "setup"
    rf.write_caption(path, [
        f"On the coastline nodes at RP{FIGURE_RP}, production adds a median {med(setup_term):.2f} m of wave setup, "
        f"COAST-RP lies {med(levels['coast_rp'][:, j] - levels['prod_ns'][:, j]):+.2f} m from production without "
        f"setup, and RFA v2 lies {med(rfa_term):+.2f} m above it ({med(rfa_term[exposed]):+.2f} m where the nearest "
        f"RFA point has setup, {med(rfa_term[rfa_setup == 'no setup']):+.2f} m where it has none).",
        "All in local mean sea level on the product's coastline nodes. Production with setup: the storm-tide "
        "product's node levels; without setup: the same levels with the setup model left out (surge + tide); "
        "COAST-RP: the nearest product station's COAST-RP level (no setup); RFA v2: the pipeline's coastal_rfa "
        "source (2 km smoothing, falling tails repaired, datum converted).",
        "(a) Each dataset minus production without setup per return period: median (line) and 5–95 % range "
        "(band) over the nodes; blue solid circles: RFA v2, orange dashed squares: production with setup, green "
        "dotted triangles: COAST-RP.",
        f"(b) RP{FIGURE_RP}: RFA v2 minus production without setup against production's setup, median (line) and "
        "25–75 % range (band) in 0.1 m bins with at least 50 nodes; solid: nodes whose nearest RFA point (within "
        f"{COAST_KM:g} km) has setup, dashed: has none; grey: 1:1.",
        f"(c) RFA v2 minus production with setup at RP{FIGURE_RP}, median per 1° cell; diverging scale centred on 0, "
        "arrows: beyond ±1 m.",
        rf.CRS_NOTE,
        f"Product: {product_dir} (modified {os.path.getmtime(product_dir / 'node_levels.parquet'):.0f}); "
        f"RFA v2 levels: {rfa_levels}.",
    ])
    log.info("tables in %s, figure %s", tables, path)


if __name__ == "__main__":
    main()
