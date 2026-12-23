"""How smooth are neighbouring RFA levels, what causes their jumps, and how do they compare at model spacing.

1. RFA points: each point and its 2 nearest others within PAIR_KM; |level difference| per RP,
   attributed to the first of: setup class, record type, 1-degree region, none that differs.
2. Common spacing: the same measure between neighbouring coastline nodes (production) and the RFA
   median within 2 km of the same nodes; and between product stations for COAST-RP.
Writes <study>/tables/smoothness_*.csv and figures/fig01_smoothness.{png,pdf,txt}.

Usage:
    python studies/coastal_rfa/smoothness.py
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rfa  # noqa: E402
import rfa_data as rd  # noqa: E402
import rfa_figures as rf  # noqa: E402
import rfa_paths as sp  # noqa: E402

log = logging.getLogger(__name__)
PAIR_KM = 1.5
NODE_PAIR_KM = 8.0  # coastline nodes: one per FES2022 cell (1/30 deg)
STATION_PAIR_KM = 50.0
JUMP_RPS = (2, 10, 100, 1000)
THRESHOLDS_M = (0.1, 0.25, 0.5)
CAUSE_COLORS = {"setup class": "#E69F00", "record type": "#56B4E9", "1° region": "#CC79A7", "none": "0.5"}
CAUSE_LS = {"setup class": "-", "record type": "--", "1° region": "-.", "none": ":"}


def jump_table(jumps: pd.DataFrame, by: str | None) -> pd.DataFrame:
    rows = []
    groups = jumps.groupby(by) if by else [("all", jumps)]
    for key, g in groups:
        for rp in JUMP_RPS:
            d = g[f"d{rp}"]
            row = {"group": key, "rp": rp, "n_pairs": len(g), "p50_m": d.median(), "p90_m": d.quantile(0.9),
                   "p99_m": d.quantile(0.99)}
            row.update({f"share_gt_{t}m": float((d > t).mean()) for t in THRESHOLDS_M})
            rows.append(row)
    return pd.DataFrame(rows)


def point_jumps(points: pd.DataFrame) -> pd.DataFrame:
    pairs = rfa.neighbour_pairs(points.lon.to_numpy(), points.lat.to_numpy(), PAIR_KM)
    pairs["cause"] = rfa.jump_cause(pairs, points.setup.to_numpy(), points.record_type.to_numpy(),
                                    points.region_tile.to_numpy())
    for rp in JUMP_RPS:
        v = points[rd.col("rfa", rp)].to_numpy()
        pairs[f"d{rp}"] = np.abs(v[pairs.i] - v[pairs.j])
    pairs["lon"], pairs["lat"] = points.lon.to_numpy()[pairs.i], points.lat.to_numpy()[pairs.i]
    return pairs


def gradient_pairs(df: pd.DataFrame, columns: dict[str, str], max_km: float) -> pd.DataFrame:
    """|difference| between neighbouring rows (within max_km) for each named column, rows all finite."""
    df = df.dropna(subset=list(columns.values())).reset_index(drop=True)
    pairs = rfa.neighbour_pairs(df.lon.to_numpy(), df.lat.to_numpy(), max_km)
    pairs = pairs[pairs.distance_km > 0.1]
    for name, c in columns.items():
        v = df[c].to_numpy()
        pairs[name] = np.abs(v[pairs.i] - v[pairs.j])
    return pairs


def summary(pairs: pd.DataFrame, names: list[str], spacing: str) -> pd.DataFrame:
    rows = []
    for name in names:
        d = pairs[name]
        rows.append({"spacing": spacing, "dataset": name, "n_pairs": len(d), "median_km": pairs.distance_km.median(),
                     "p50_m": d.median(), "p90_m": d.quantile(0.9), "p99_m": d.quantile(0.99),
                     **{f"share_gt_{t}m": float((d > t).mean()) for t in THRESHOLDS_M}})
    return pd.DataFrame(rows)


def plot(jumps: pd.DataFrame, nodes: pd.DataFrame, stations: pd.DataFrame, out: Path) -> None:
    rf.apply_style()
    fig = rf.plt.figure(figsize=(rf.DOUBLE_COLUMN_MM / 25.4, 150 / 25.4))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0], hspace=0.35, wspace=0.35)
    ax = fig.add_subplot(grid[0, :], projection=rf.MAP_PROJ)
    rf.global_map(ax, jumps.lon, jumps.lat, (jumps.d100 > 0.25).astype(float),
                  (0.0, 0.01, 0.02, 0.05, 0.1, 0.2), "Oranges", extend="max",
                  label="Share of neighbouring RFA points (≤ 1.5 km) differing by > 0.25 m at RP100", stat="mean")
    rf.panel_letters(ax, "a", fontsize=9)
    ax = fig.add_subplot(grid[1, 0])
    x = np.logspace(-3, 1, 200)
    for cause in rfa.JUMP_CAUSES:
        d = jumps.loc[jumps.cause == cause, "d100"].to_numpy()
        if len(d):
            ax.plot(x, [(d > t).mean() for t in x], color=CAUSE_COLORS[cause], ls=CAUSE_LS[cause],
                    label=f"{cause} ({len(d) / len(jumps):.1%})")
    ax.set(xscale="log", yscale="log", ylim=(1e-5, 1), xlabel="RP100 difference (m, log)",
           ylabel="Share of pairs exceeding (log)")
    ax.legend(frameon=False, fontsize=6.5, title="Differs in", title_fontsize=6.5)
    rf.panel_letters(ax, "b", fontsize=9)
    for k, (pairs, spacing, letter) in enumerate(((nodes, "coastline nodes", "c"), (stations, "product stations", "d"))):
        ax = fig.add_subplot(grid[1, k + 1])
        for name in [c for c in rf.DATASET_STYLES if c in pairs.columns]:
            d = pairs[name].to_numpy() / pairs.distance_km.to_numpy()
            st = rf.DATASET_STYLES[name]
            ax.plot(x, [(d > t).mean() for t in x], color=st["color"], ls=st["ls"], label=name)
        ax.set(xscale="log", yscale="log", ylim=(1e-4, 1), xlabel="RP100 gradient (m/km, log)",
               ylabel="Share of pairs exceeding (log)")
        ax.legend(frameon=False, fontsize=6.5)
        rf.panel_letters(ax, letter, fontsize=9, label=spacing)
    rf.save_figure(fig, out)
    rf.plt.close(fig)
    rf.write_caption(out, [
        "Neighbouring RFA v2 levels mostly differ by centimetres, but a small share of pairs jumps by decimetres, "
        "most of them where the wave-setup class switches.",
        "(a) Share of neighbouring RFA point pairs (each point and its two nearest within 1.5 km) whose RP100 levels "
        "differ by more than 0.25 m, per 1° cell. " + rf.CRS_NOTE,
        "(b) Exceedance curve of the RP100 difference between neighbouring RFA points, by the first attribute that "
        "differs between the two points: wave-setup class (orange, solid), record type GESLA/GTSM/non-RFA (light blue, "
        "dashed), 1° RFA region (pink, dash-dot), none (grey, dotted); legend: share of all pairs.",
        "(c) RP100 gradient between neighbouring coastline nodes (≤ 8 km): production (vermilion, dashed) and the RFA "
        "median within 2 km of the same nodes (blue, solid), both in the DEM datum. (d) The same between product "
        "stations (≤ 50 km), with COAST-RP (green, dotted).",
        f"Production build: {sp.production_stamp()}.",
    ])


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tables = sp.study_dir() / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    sp.figures_dir().mkdir(parents=True, exist_ok=True)
    points = rd.load_points(["lon", "lat", "setup", "record_type", "region_tile", "outlier",
                             *[rd.col("rfa", rp) for rp in JUMP_RPS]])
    points = points[~points.outlier].reset_index(drop=True)
    jumps = point_jumps(points)
    pd.concat([jump_table(jumps, None), jump_table(jumps, "cause")]).to_csv(tables / "smoothness_points.csv", index=False)
    s = rd.load_support()
    cols = {"Production": rd.col("prod_dem", 100), "RFA v2": rd.col(f"rfa{rd.PRIMARY}_dem", 100)}
    nodes = gradient_pairs(s[s.is_node], cols, NODE_PAIR_KM)
    stations = gradient_pairs(s[~s.is_node], {**cols, "COAST-RP": rd.col("coastrp_total_dem", 100)}, STATION_PAIR_KM)
    pd.concat([summary(nodes, list(cols), "coastline nodes"),
               summary(stations, [*cols, "COAST-RP"], "product stations")]).to_csv(tables / "smoothness_support.csv",
                                                                                 index=False)
    plot(jumps, nodes, stations, sp.figures_dir() / "fig01_smoothness")
    log.info("wrote tables and fig01")


if __name__ == "__main__":
    main()
