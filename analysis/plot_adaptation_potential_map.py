"""Map each country's adaptation potential as its coastline, coloured by relative and sized by absolute reduction.

Adaptation potential = EAI without adaptation minus EAI with the strategy, at one SSP and year,
from compute_exposure_analysis.py's exposure_baseline_ssp.csv and
exposure_{strategy}_{design}_ssp.csv. Country coastlines are Natural Earth 10m map subunits
(downloaded by cartopy on first use), cached as a GeoPackage in the output dir.

Usage:
    python analysis/plot_adaptation_potential_map.py \\
        --config snakemake_workflow/config/config.yml \\
        --exposure-dir <merged_results>/exposure \\
        --out-dir <figures> \\
        [--ssp SSP2] [--year 2100] [--design SLR_500]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import STRATEGY_NAMES  # noqa: E402
from coastline_maps import (  # noqa: E402
    ABSOLUTE_LABELS, COASTLINE_CACHE_NAME, EQUAL_EARTH, LAT_RANGE_DEG, add_width_legend, cached_coastlines,
    coastless_countries, draw_coast_map, map_window, single_hue_classes,
)
from config_utils import load_config  # noqa: E402
from figure_style import DOUBLE_COLUMN_MM, MM_PER_INCH, apply_style, panel_letters, save_figure, write_caption  # noqa: E402

log = logging.getLogger(__name__)

STRATEGIES = ["protect", "avoid", "retreat", "protect_avoid"]

# Finer classes near 100 %: most countries exceed 80 % under protect and retreat.
RELATIVE_BREAKS_PCT = [0, 20, 40, 60, 80, 90, 95, 99, 100]


def adaptation_potential(baseline: pd.Series, strategy: pd.Series) -> pd.DataFrame:
    """Return per-country reduction in EAI (people/yr) and its share of `baseline` (%).

    Countries without baseline exposure are left out; a strategy table missing a country
    means it was not exposed there either.
    """
    exposed = baseline[baseline > 0]
    reduction = exposed - strategy.reindex(exposed.index, fill_value=0.0)
    return pd.DataFrame({"baseline": exposed, "reduction": reduction,
                         "reduction_pct": 100.0 * reduction / exposed})


def plot_adaptation_potential(
    land: gpd.GeoDataFrame, coasts: gpd.GeoDataFrame, potential: dict[str, pd.DataFrame],
) -> plt.Figure:
    """Draw one map panel per strategy in `potential`; `land` and `coasts` in Equal Earth metres."""
    cmap = single_hue_classes("Blues", len(RELATIVE_BREAKS_PCT) - 1)
    norm = BoundaryNorm(RELATIVE_BREAKS_PCT, cmap.N)
    window = map_window(land)
    xmin, xmax, ymin, ymax = window

    ncols = 2
    nrows = int(np.ceil(len(potential) / ncols))
    width_in = DOUBLE_COLUMN_MM / MM_PER_INCH
    panel_h_in = width_in / ncols * (ymax - ymin) / (xmax - xmin)
    legend_h_in = 0.75
    fig, axes = plt.subplots(nrows, ncols, figsize=(width_in, nrows * (panel_h_in + 0.2) + legend_h_in), squeeze=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=legend_h_in / (nrows * (panel_h_in + 0.2) + legend_h_in),
                        wspace=0.03, hspace=0.12)

    for ax, letter, (strategy, pot) in zip(axes.flat, "abcdefgh", potential.items()):
        # Clip float noise (reductions of -1e-9 people) into the scale.
        shown = pot.assign(reduction_pct=pot["reduction_pct"].clip(0.0, 100.0))
        draw_coast_map(ax, land, coasts, shown, "reduction_pct", "reduction", cmap, norm, window)
        panel_letters(ax, letter, fontsize=8, label=STRATEGY_NAMES[strategy])
    for ax in axes.flat[len(potential):]:
        ax.set_visible(False)

    cax = fig.add_axes([0.06, 0.45 * legend_h_in / fig.get_figheight(), 0.38, 0.12 * legend_h_in / fig.get_figheight() * 1.4])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_ticks(RELATIVE_BREAKS_PCT)
    cb.set_label("Reduction in expected annual people exposed (%)")
    cb.outline.set_linewidth(0.5)

    add_width_legend(fig, "Reduction in expected annual people exposed (people per year)",
                     loc="lower left", bbox_to_anchor=(0.52, 0.02))
    return fig


def _caption(potential: dict[str, pd.DataFrame], ssp: str, year: int, design_m: float, unmatched: list[str]) -> list[str]:
    shares = {s: 100.0 * p["reduction"].sum() / p["baseline"].sum() for s, p in potential.items()}
    ranked = ", ".join(f"{shares[s]:.0f} % ({STRATEGY_NAMES[s].lower()})" for s in sorted(shares, key=shares.get, reverse=True))
    best = max(shares, key=shares.get)
    top = potential[best]["reduction"].nlargest(3)
    lines = [
        f"In {year} under {ssp}, adaptation designed for {design_m:g} m of sea-level rise avoids {ranked} of global "
        f"expected annual people exposed to coastal flooding; the largest absolute reductions "
        f"({STRATEGY_NAMES[best].lower()}) are in {', '.join(top.index)}.",
        f"One panel per adaptation strategy. Each country's coastline (Natural Earth 10m, land borders removed) is "
        f"drawn where the country has exposure without adaptation. Line colour: reduction in expected annual people "
        f"exposed relative to no adaptation (%, classes with breaks at {', '.join(map(str, RELATIVE_BREAKS_PCT[1:-1]))} %). Line width: absolute reduction (people per year, "
        f"classes {', '.join(ABSOLUTE_LABELS)}). Lines with larger absolute reduction are drawn on top.",
        "Exposure follows the SSP's median sea-level-rise trajectory and population projection; no uncertainty shown.",
        "Projection: Equal Earth (WGS84), latitudes "
        f"{LAT_RANGE_DEG[0]:g} to {LAT_RANGE_DEG[1]:g} degrees. Land in light grey.",
    ]
    if unmatched:
        lines.append(f"Not drawn (no Natural Earth coastline): {', '.join(unmatched)}.")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--exposure-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--ssp", default="SSP2")
    parser.add_argument("--year", type=int, default=2100)
    parser.add_argument("--design", default="SLR_500", help="adaptation.slr_intensities entry")
    parser.add_argument("--strategies", nargs="+", default=STRATEGIES)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    log.setLevel(logging.INFO)

    cfg = load_config(args.config)
    if args.ssp not in cfg["population_growth"]["ssps"]:
        sys.exit(f"--ssp {args.ssp} not in population_growth.ssps {cfg['population_growth']['ssps']}")
    if args.design not in cfg["adaptation"]["slr_intensities"]:
        sys.exit(f"--design {args.design} not in adaptation.slr_intensities {cfg['adaptation']['slr_intensities']}")
    column = f"EAI_{args.ssp}_{args.year}"
    tables = {"baseline": args.exposure_dir / "exposure_baseline_ssp.csv",
              **{s: args.exposure_dir / f"exposure_{s}_{args.design}_ssp.csv" for s in args.strategies}}
    missing = [str(p) for p in tables.values() if not p.exists()]
    if missing:
        sys.exit(f"Missing exposure tables: {missing}")
    eai = {k: pd.read_csv(p, index_col=0) for k, p in tables.items()}
    no_column = [k for k, df in eai.items() if column not in df.columns]
    if no_column:
        sys.exit(f"{column} not in the exposure tables of {no_column}")
    potential = {s: adaptation_potential(eai["baseline"][column], eai[s][column]) for s in args.strategies}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    land, coasts = cached_coastlines(args.out_dir / COASTLINE_CACHE_NAME)
    exposed = potential[args.strategies[0]]
    unmatched = coastless_countries(exposed["baseline"].sort_values(ascending=False, kind="stable").index, coasts)
    if unmatched:
        log.warning("No coastline for exposed countries (EAI %s): %s", column,
                    {iso: round(float(exposed.loc[iso, "baseline"])) for iso in unmatched})

    apply_style()
    fig = plot_adaptation_potential(land.to_crs(EQUAL_EARTH), coasts.to_crs(EQUAL_EARTH), potential)
    out = args.out_dir / f"adaptation_potential_map_{args.ssp}_{args.year}_{args.design}"
    save_figure(fig, out)
    plt.close(fig)
    design_m = int(args.design.removeprefix("SLR_")) / 1000.0
    write_caption(out, _caption(potential, args.ssp, args.year, design_m, unmatched))
    log.info("Written: %s.png/.pdf/.txt", out)


if __name__ == "__main__":
    main()
