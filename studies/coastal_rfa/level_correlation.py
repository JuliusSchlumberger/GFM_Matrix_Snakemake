"""Correlation of Dullaart et al., GFM-ST and Collings et al. levels per pair across return periods (fig08).

Per pair, the joint density of the two datasets' levels at the tile nodes (or stations) at each TABLE_RPS
return period with the 1:1 line and a least-squares line, and the fit statistics across return periods.
Inputs as node_comparison (Collings et al.: the published levels, datum converted, unless --rfa-levels is given).
Writes <study>/tables/level_correlation*.csv and <study>/figures/fig08*.

Usage:
    python studies/coastal_rfa/level_correlation.py [--rfa-levels <coastal_rfa product_dir>/GFM_storm_tide_levels.nc]
        [--points nodes|stations] [--out-dir DIR]
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import node_comparison as nc  # noqa: E402
import rfa_figures as rf  # noqa: E402
import rfa_paths as sp  # noqa: E402

log = logging.getLogger(__name__)
RPS = nc.TABLE_RPS
DATASET_NAMES = {"prod": "GFM-ST", "rfa": "Collings et al.", "coast_rp": "Dullaart et al."}
FIGURES = {
    "fig08a_production_vs_coast_rp": "GFM-ST − Dullaart et al.",
    "fig08b_rfa_vs_production": "Collings et al. − GFM-ST",
    "fig08c_rfa_vs_coast_rp": "Collings et al. − Dullaart et al.",
}
# statistic column: (label, Okabe-Ito colour, marker)
STATISTICS = {
    "pearson_r": ("Pearson r", "#0072B2", "o"),
    "spearman_rho": ("Spearman ρ", "#009E73", "^"),
}


def correlation_table(nodes: pd.DataFrame) -> pd.DataFrame:
    """Fit of each pair's first dataset on its second at every RPS (rfa_figures.fit_stats)."""
    rows = []
    for pair, (a, b, _) in nc.PAIRS.items():
        for rp in RPS:
            rows.append({"pair": pair, "y": DATASET_NAMES[a], "x": DATASET_NAMES[b], "return_period": f"RP{rp}",
                         **rf.fit_stats(nodes[f"{b}_rp{rp}_m"], nodes[f"{a}_rp{rp}_m"])})
    return pd.DataFrame(rows)


def figure_pair(nodes: pd.DataFrame, pair: str, fits: pd.DataFrame, path: Path) -> None:
    a, b, _ = nc.PAIRS[pair]
    fits = fits[fits.pair == pair].set_index("return_period")
    xlim = rf.level_limits(*[nodes[f"{b}_rp{rp}_m"] for rp in RPS])
    ylim = rf.level_limits(*[nodes[f"{a}_rp{rp}_m"] for rp in RPS])
    fig, axes = rf.plt.subplots(2, 3, figsize=(rf.DOUBLE_COLUMN_MM / 25.4, 130 / 25.4),
                                gridspec_kw={"hspace": 0.45, "wspace": 0.45})
    axes = axes.ravel()
    for i, rp in enumerate(RPS):
        ax = axes[i]
        rf.density_panel(ax, nodes[f"{b}_rp{rp}_m"], nodes[f"{a}_rp{rp}_m"], xlim, ylim, fits.loc[f"RP{rp}"])
        ax.set_xlabel(f"{DATASET_NAMES[b]} (m)")
        ax.set_ylabel(f"{DATASET_NAMES[a]} (m)")
        rf.panel_letters(ax, "abcde"[i], fontsize=8, label=f"RP{rp}")
    ax = axes[-1]
    x = range(len(RPS))
    for col, (label, color, marker) in STATISTICS.items():
        y = [fits.at[f"RP{rp}", col] for rp in RPS]
        ax.plot(x, y, color=color, marker=marker, ms=3.5, lw=1.0, label=label)
    ax.axhline(1.0, color="0.6", lw=0.6, zorder=0)
    ax.set_xticks(list(x), [f"{rp}" for rp in RPS])
    ax.set_xlabel("Return period (years)")
    ax.set_ylabel("Correlation (–)")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, loc="lower left", fontsize=6.5)
    rf.panel_letters(ax, "f", fontsize=8)
    rf.save_figure(fig, path)
    rf.plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rfa-levels", default=None,
                        help="use the built coastal_rfa source's levels file instead of the published RFA levels")
    parser.add_argument("--points", choices=sorted(nc.POINT_FILES), default="nodes",
                        help="compare at the coastline nodes or the COAST-RP/GTSM stations (outputs suffixed _stations)")
    parser.add_argument("--out-dir", default=None, help="tables/ and figures/ go here (default: <study>)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rfa_levels = Path(args.rfa_levels) if args.rfa_levels else None
    out = Path(args.out_dir) if args.out_dir else sp.study_dir()
    tables, figures = out / "tables", out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    points = args.points
    sfx = "" if points == "nodes" else "_stations"

    nodes, n_all = nc.tile_nodes(sp.product_dir(), rfa_levels, points)
    fits = correlation_table(nodes)
    fits.to_csv(tables / f"level_correlation{sfx}.csv", index=False)

    rf.apply_style()
    for name, pair in FIGURES.items():
        a, b, _ = nc.PAIRS[pair]
        ya, xb = DATASET_NAMES[a], DATASET_NAMES[b]
        path = figures / f"{name}{sfx}"
        figure_pair(nodes, pair, fits, path)
        f = fits[fits.pair == pair].set_index("return_period")
        r, rho = f.pearson_r, f.spearman_rho
        rf.write_caption(path, [
            f"{ya} against {xb}: Pearson r {r[f'RP{RPS[0]}']:.2f} at RP{RPS[0]} and {r[f'RP{RPS[-1]}']:.2f} at "
            f"RP{RPS[-1]}, Spearman ρ {rho[f'RP{RPS[0]}']:.2f} and {rho[f'RP{RPS[-1]}']:.2f}.",
            nc.datasets_note(rfa_levels, points) + " " + nc.nodes_note(len(nodes), n_all, points),
            f"(a–e) {ya} against {xb} at the same {points}, RP{RPS[0]} to RP{RPS[-1]}: "
            + rf.count_classes_note(points) + "; axes from 0 m to the highest level of each dataset at any return "
            "period, the same in all panels; dashed grey: 1:1; black: least-squares line of "
            f"{ya} on {xb} over all finite pairs (r: Pearson correlation, ρ: Spearman rank correlation).",
            "(f) Pearson r and Spearman ρ across the return periods; grey line at 1. Slopes, intercepts and counts "
            f"in tables/level_correlation{sfx}.csv.",
        ])
    log.info("tables in %s, figures in %s", tables, figures)


if __name__ == "__main__":
    main()
