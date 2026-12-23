"""How strongly the level grows with return period in the RFA, production and COAST-RP.

Growth measures per point: RP100 - RP10, RP1000 - RP100 and their ratio (tail curvature: 1 for a
Gumbel tail, > 1 heavy, < 1 bounded). RFA points by setup class, record type and region edges;
the three datasets compared at product stations. Writes <study>/tables/rp_growth_*.csv and
figures/fig02_rp_growth.{png,pdf,txt}.

Usage:
    python studies/coastal_rfa/rp_growth.py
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
GROWTH_BREAKS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)
PAIR_KM = 1.5
DATASETS = {"RFA v2": f"rfa{rd.PRIMARY}_dem", "Production": "prod_dem", "COAST-RP": "coastrp_total_dem"}


def growth(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    g = pd.DataFrame(index=df.index)
    g["rp10_to_100_m"] = df[rd.col(prefix, 100)] - df[rd.col(prefix, 10)]
    g["rp100_to_1000_m"] = df[rd.col(prefix, 1000)] - df[rd.col(prefix, 100)]
    g["tail_ratio"] = g.rp100_to_1000_m / g.rp10_to_100_m.where(g.rp10_to_100_m > 0.01)
    return g


def describe(g: pd.DataFrame, label: dict) -> dict:
    return {**label, "n": len(g), **{f"{c}_{q}": g[c].quantile(p) for c in g.columns
                                     for q, p in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))}}


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tables = sp.study_dir() / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    pts = rd.load_points(["lon", "lat", "setup", "record_type", "region_tile", "outlier", "decreasing",
                          *[rd.col("rfa", rp) for rp in rfa.RFA_RPS]])
    pts = pts[~pts.outlier].reset_index(drop=True)
    g = growth(pts, "rfa")
    rows = [describe(g, {"group": "all"})]
    rows += [describe(g[pts.setup == k], {"group": f"setup={k}"}) for k in (0, 1)]
    rows += [describe(g[pts.record_type == k], {"group": f"record={k}"}) for k in sorted(pts.record_type.unique())]
    rows.append({"group": "levels falling with RP", "n": int(pts.decreasing.sum())})
    # Tail-shape steps at 1-degree region edges against those inside a region (same setup and record type).
    pairs = rfa.neighbour_pairs(pts.lon.to_numpy(), pts.lat.to_numpy(), PAIR_KM)
    pairs["cause"] = rfa.jump_cause(pairs, pts.setup.to_numpy(), pts.record_type.to_numpy(), pts.region_tile.to_numpy())
    d = np.abs(g.rp100_to_1000_m.to_numpy()[pairs.i] - g.rp100_to_1000_m.to_numpy()[pairs.j])
    for cause in rfa.JUMP_CAUSES:
        sel = d[pairs.cause == cause]
        rows.append({"group": f"|step in RP100-1000 growth| across {cause}", "n": len(sel),
                     "rp100_to_1000_m_p50": np.median(sel), "rp100_to_1000_m_p90": np.quantile(sel, 0.9)})
    pd.DataFrame(rows).to_csv(tables / "rp_growth_points.csv", index=False)

    st = rd.load_stations()
    st = st[st.rfa_n > 0]
    comp = []
    for name, prefix in DATASETS.items():
        gs = growth(st, prefix)
        comp.append(describe(gs, {"dataset": name}))
        for tc in (False, True):
            sel = (st.tc_per_year >= 0.5) == tc
            comp.append(describe(gs[sel], {"dataset": name, "group": "TC ≥ 0.5/yr" if tc else "TC < 0.5/yr"}))
    pd.DataFrame(comp).to_csv(tables / "rp_growth_stations.csv", index=False)

    rf.apply_style()
    fig = rf.plt.figure(figsize=(rf.DOUBLE_COLUMN_MM / 25.4, 150 / 25.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0], hspace=0.3, wspace=0.3)
    ax = fig.add_subplot(grid[0, :], projection=rf.MAP_PROJ)
    rf.global_map(ax, pts.lon, pts.lat, g.rp10_to_100_m, GROWTH_BREAKS, rf.SEQ_CMAP, extend="max",
                  label="RFA v2: RP100 − RP10 (m)", high_on_top=True)
    rf.panel_letters(ax, "a", fontsize=9)
    for k, (c, xlabel, rng) in enumerate((("rp10_to_100_m", "RP100 − RP10 (m)", (0, 2)),
                                          ("tail_ratio", "(RP1000 − RP100) / (RP100 − RP10)", (0, 3)))):
        ax = fig.add_subplot(grid[1, k])
        bins = np.linspace(*rng, 61)
        for name, prefix in DATASETS.items():
            v = growth(st, prefix)[c].dropna()
            st_ = rf.DATASET_STYLES[name]
            ax.hist(v.clip(*rng), bins=bins, histtype="step", density=True, color=st_["color"], ls=st_["ls"],
                    label=f"{name} (median {v.median():.2f})")
        if c == "tail_ratio":
            ax.axvline(1.0, color="0.6", lw=0.6)
        ax.set(xlabel=xlabel, ylabel="Density of stations")
        ax.legend(frameon=False, fontsize=6.5)
        rf.panel_letters(ax, "bc"[k], fontsize=9)
    out = sp.figures_dir() / "fig02_rp_growth"
    rf.save_figure(fig, out)
    rf.plt.close(fig)
    rf.write_caption(out, [
        "How much the level rises from RP10 to RP100 and on to RP1000, in RFA v2 compared with production "
        "and COAST-RP.",
        "(a) RFA v2 RP100 − RP10, median per 1° cell of the RFA points (outliers left out). " + rf.CRS_NOTE,
        "(b) Distribution of RP100 − RP10 over product stations with an RFA point within 2 km: RFA v2 (blue, solid), "
        "production (vermilion, dashed), COAST-RP (green, dotted). Values beyond the axis are drawn in the last bin.",
        "(c) Tail ratio (RP1000 − RP100) / (RP100 − RP10) at the same stations; 1 (grey line) is a Gumbel tail, "
        "above 1 a heavy tail, below 1 a bounded one. Stations with RP100 − RP10 ≤ 1 cm are left out.",
        f"Production build: {sp.production_stamp()}.",
    ])
    log.info("wrote tables and fig02")


if __name__ == "__main__":
    main()
