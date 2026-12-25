"""Plot how coastal flood exposure without adaptation grows: per-country maps and a global time series.

Maps: each country's coastline coloured by its EAI increase factor (end year / reference year)
and sized by the absolute increase, one panel per mapped SSP. Time series: global EAI per SSP
along the AR6 p50 sea-level-rise trajectory, with its likely range (p17-p83, land-motion range added
in quadrature, `land_motion.shifted_levels_mm`) as end-year bars. EAI comes
from `exposure_analysis.resolve_ssp_scenario_eai` on the baseline land-motion matrix, the code
that writes exposure_baseline_ssp.csv; its p50 must match that table.

Usage:
    python analysis/plot_exposure_change_figure.py \\
        --config snakemake_workflow/config/config.yml \\
        --exposure-dir <merged_results>/exposure \\
        --out-dir <figures> \\
        [--map-ssps SSP2 SSP5] [--year 2100]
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
from analysis_figures import load_growth_matrix_csv, load_slr_trajectories  # noqa: E402
from coastline_maps import (  # noqa: E402
    ABSOLUTE_LABELS, COASTLINE_CACHE_NAME, EQUAL_EARTH, LAT_RANGE_DEG, add_width_legend, cached_coastlines,
    coastless_countries, draw_coast_map, map_window, single_hue_classes,
)
from config_utils import load_config, load_data_catalog  # noqa: E402
from exposure_analysis import resolve_ssp_scenario_eai  # noqa: E402
from figure_style import (  # noqa: E402
    DOUBLE_COLUMN_MM, MM_PER_INCH, SSP_COLORS, SSP_LINESTYLES, SSP_MARKERS, apply_style, panel_letters, save_figure,
    write_caption,
)
from land_motion import PERCENTILE_BOUND, land_motion_matrix_name  # noqa: E402
from population_growth import load_ssp_growth_factors  # noqa: E402

log = logging.getLogger(__name__)

REFERENCE_YEAR = 2020  # SLR trajectories are relative to it; population growth factors are 1 there
SLR_QUANTILES = ("p17", "p50", "p83")
# Increase factor classes; the top class is open (extend arrow) and holds countries without
# exposure in the reference year. The lowest class would also hold any decrease.
FACTOR_BREAKS = [0, 5, 10, 25, 50, 100]
PARITY_RTOL = 1e-6
RANGE_BAR_OFFSET_YEARS = 5
RANGE_BAR_SPACING_YEARS = 3


def ssp_label(ssp: str, rcp_codes: dict[str, int]) -> str:
    """Return 'SSP2-4.5' from the CMIP6 code 245."""
    return f"{ssp}-{(rcp_codes[ssp] % 100) / 10:.1f}"


def eai_by_slr_quantile(
    by_class: pd.DataFrame, slr_mm: list[float], growth_df: pd.DataFrame, ssps: list[str],
    years: list[int], trajectories: pd.DataFrame, isos: list[str],
) -> dict[str, pd.DataFrame]:
    """Return per-country EAI_{SSP}_{year} tables for each SLR trajectory quantile in SLR_QUANTILES.

    `trajectories` has {SSP}_{quantile} columns in mm relative to REFERENCE_YEAR; population
    follows each SSP's median growth factors in every quantile. p17 / p83 add each class's land-motion
    likely range to the climate one in quadrature.
    """
    def quantile(q: str) -> pd.DataFrame:
        return trajectories[[f"{s}_{q}" for s in ssps]].rename(columns=lambda c: c.rsplit("_", 1)[0])

    median = quantile("p50")
    return {q: resolve_ssp_scenario_eai(by_class, slr_mm, growth_df, ssps, years, quantile(q), isos,
                                        PERCENTILE_BOUND[q], median)
            for q in SLR_QUANTILES}


def check_median_matches_table(p50: pd.DataFrame, table: pd.DataFrame) -> None:
    """Raise if the recomputed p50 EAI differs from exposure_baseline_ssp.csv where both have columns."""
    shared = [c for c in p50.columns if c in table.columns]
    if not shared:
        raise ValueError("Recomputed EAI shares no EAI_{SSP}_{year} column with exposure_baseline_ssp.csv")
    diff = (p50[shared] - table.reindex(p50.index)[shared].fillna(0.0)).abs().to_numpy().max()
    scale = table[shared].abs().to_numpy().max()
    if diff > PARITY_RTOL * scale:
        raise ValueError(f"Recomputed p50 EAI differs from exposure_baseline_ssp.csv by up to {diff:.3g} people/yr: "
                         "the land-motion matrix, growth factors or SLR trajectories do not match that run")


def exposure_change(reference: pd.Series, end: pd.Series) -> pd.DataFrame:
    """Return per-country increase (people/yr) and increase factor end / reference.

    Countries exposed in neither year are left out; a country exposed only at the end gets factor inf.
    """
    exposed = (reference > 0) | (end > 0)
    ref, fin = reference[exposed], end[exposed]
    factor = (fin / ref.where(ref > 0)).fillna(np.inf)
    return pd.DataFrame({"reference": ref, "end": fin, "increase": fin - ref, "factor": factor})


def plot_exposure_change(
    land: gpd.GeoDataFrame, coasts: gpd.GeoDataFrame, change: dict[str, pd.DataFrame],
    global_eai: dict[str, pd.DataFrame], ssps: list[str], labels: dict[str, str], end_year: int,
) -> plt.Figure:
    """Draw one map per SSP in `change` and the global time series of `global_eai` (people/yr).

    `global_eai[q]` has one row per year and one column per SSP; `land` and `coasts` in Equal Earth metres.
    """
    cmap = single_hue_classes("Reds", len(FACTOR_BREAKS))
    norm = BoundaryNorm(FACTOR_BREAKS, cmap.N, extend="max")
    window = map_window(land)
    xmin, xmax, ymin, ymax = window

    width_in = DOUBLE_COLUMN_MM / MM_PER_INCH
    map_h_in = width_in / 2 * (ymax - ymin) / (xmax - xmin)
    series_h_in = 2.0
    top_in, gap_in, bottom_in = 0.2, 0.4, 0.45
    height_in = top_in + map_h_in + gap_in + series_h_in + bottom_in
    fig = plt.figure(figsize=(width_in, height_in))
    maps = fig.add_gridspec(1, 2, left=0.01, right=0.99, wspace=0.03,
                            top=1 - top_in / height_in, bottom=1 - (top_in + map_h_in) / height_in)
    lower = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.9], left=0.08, right=0.98, wspace=0.45,
                             top=(series_h_in + bottom_in) / height_in, bottom=bottom_in / height_in)

    for col, (ssp, chg) in enumerate(change.items()):
        ax = fig.add_subplot(maps[0, col])
        draw_coast_map(ax, land, coasts, chg, "factor", "increase", cmap, norm, window)
        panel_letters(ax, "ab"[col], fontsize=8, label=labels[ssp])

    ax = fig.add_subplot(lower[0, 0])
    years = global_eai["p50"].index.to_numpy()
    # End-year ranges as bars right of the axis: overlapping bands would hide each other.
    bar_x = years[-1] + RANGE_BAR_OFFSET_YEARS + RANGE_BAR_SPACING_YEARS * np.arange(len(ssps))
    for ssp, x in zip(ssps, bar_x):
        p17, p50, p83 = (global_eai[q][ssp].iloc[-1] / 1e6 for q in SLR_QUANTILES)
        ax.plot(years, global_eai["p50"][ssp] / 1e6, color=SSP_COLORS[ssp], linestyle=SSP_LINESTYLES[ssp])
        ax.errorbar(x, p50, yerr=[[p50 - p17], [p83 - p50]], fmt=SSP_MARKERS[ssp], color=SSP_COLORS[ssp],
                    markersize=3, linewidth=1.2, capsize=0)
        ax.annotate(labels[ssp], (bar_x[-1], p50), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=7, color=SSP_COLORS[ssp])
    ax.set_xlim(years[0], bar_x[-1] + RANGE_BAR_SPACING_YEARS / 2)
    ax.spines["bottom"].set_bounds(years[0], years[-1])
    ax.set_xticks(np.arange(years[0], years[-1] + 1, 20))
    ax.set_ylim(0, None)
    ax.set_xlabel("Year")
    ax.set_ylabel("Expected annual people\nexposed (millions)")
    panel_letters(ax, "c", fontsize=8, label="Global")

    legend_ax = fig.add_subplot(lower[0, 1])
    legend_ax.set_axis_off()
    cax = legend_ax.inset_axes([0.0, 0.78, 1.0, 0.08])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                      extend="max")
    cb.set_ticks(FACTOR_BREAKS[1:])
    cb.set_label(f"Growth factor of expected annual\npeople exposed, {REFERENCE_YEAR}–{end_year}")
    cb.outline.set_linewidth(0.5)
    add_width_legend(fig, f"Increase in expected annual people\nexposed, {REFERENCE_YEAR}–{end_year} (people per year)",
                     ncol=3, loc="upper left", bbox_to_anchor=(-0.02, 0.4), bbox_transform=legend_ax.transAxes)
    return fig


def _caption(change: dict[str, pd.DataFrame], global_eai: dict[str, pd.DataFrame], ssps: list[str],
             labels: dict[str, str], end_year: int, unmatched: list[str]) -> list[str]:
    p50 = global_eai["p50"]
    ref_m = p50.loc[REFERENCE_YEAR, ssps[0]] / 1e6
    ends = {s: p50.loc[end_year, s] / 1e6 for s in ssps}
    lo, hi = min(ends, key=ends.get), max(ends, key=ends.get)
    first_ssp, first = next(iter(change.items()))
    decreasing = int((first["increase"] < 0).sum())
    trend = "increasing in every exposed country" if decreasing == 0 else f"increasing in all but {decreasing} countries"
    top = first["increase"].nlargest(3)
    ranges = "; ".join(
        f"{labels[s]} {ends[s]:.0f} M ({global_eai['p17'].loc[end_year, s] / 1e6:.0f}–"
        f"{global_eai['p83'].loc[end_year, s] / 1e6:.0f} M)" for s in ssps)
    new = {s: int(np.isinf(c["factor"]).sum()) for s, c in change.items()}
    lines = [
        f"Without adaptation, expected annual people exposed to coastal flooding grows from {ref_m:.1f} million in "
        f"{REFERENCE_YEAR} to {ends[lo]:.0f}–{ends[hi]:.0f} million in {end_year} across SSPs ({labels[lo]} to "
        f"{labels[hi]}), {trend}; the largest absolute increases ({labels[first_ssp]}) are in {', '.join(top.index)}.",
        f"(a, b) Each country's coastline (Natural Earth 10m, land borders removed) for {', '.join(labels[s] for s in change)}. "
        f"Line colour: factor by which expected annual people exposed grows from {REFERENCE_YEAR} to {end_year} "
        f"(classes with breaks at {', '.join(map(str, FACTOR_BREAKS[1:]))}; the top class also holds countries "
        f"without exposure in {REFERENCE_YEAR}: {', '.join(f'{labels[s]} {n}' for s, n in new.items())}). "
        f"Line width: absolute increase (people per year, classes {', '.join(ABSOLUTE_LABELS)}); larger increases on top.",
        f"(c) Global expected annual people exposed per SSP (colour and line style per SSP); bars right of the axis: {end_year} range with median marker. In {end_year}: {ranges}.",
        "Lines and maps follow each SSP's median (p50) global-mean sea-level-rise trajectory (AR6) and SSP population "
        "projection, including vertical land motion; existing protection standards (FLOPROS) are kept unchanged. "
        "Bars: likely range (p17–p83) of the sea-level-rise trajectory and of AR6 vertical land motion, added in "
        "quadrature as independent, with the same population; population uncertainty is not shown.",
        f"Projection: Equal Earth (WGS84), latitudes {LAT_RANGE_DEG[0]:g} to {LAT_RANGE_DEG[1]:g} degrees. "
        "Land in light grey.",
    ]
    if unmatched:
        lines.append(f"Not drawn (no Natural Earth coastline): {', '.join(unmatched)}.")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--exposure-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--map-ssps", nargs="+", default=["SSP2", "SSP5"])
    parser.add_argument("--year", type=int, default=2100)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    log.setLevel(logging.INFO)

    cfg = load_config(args.config)
    ssps = list(cfg["population_growth"]["ssps"])
    unknown = [s for s in args.map_ssps if s not in ssps]
    if unknown:
        sys.exit(f"--map-ssps {unknown} not in population_growth.ssps {ssps}")
    years = sorted({REFERENCE_YEAR, args.year, *map(int, cfg["population_growth"]["output_years"])})
    years = [y for y in years if y <= args.year]
    labels = {s: ssp_label(s, cfg["visualization"]["ssp_rcp_codes"]) for s in ssps}

    matrix_csv = args.exposure_dir / land_motion_matrix_name("baseline")
    table_csv = args.exposure_dir / "exposure_baseline_ssp.csv"
    missing = [str(p) for p in (matrix_csv, table_csv) if not p.exists()]
    if missing:
        sys.exit(f"Missing exposure tables: {missing}")
    matrix, slr_mm, _ = load_growth_matrix_csv(matrix_csv)
    by_class = matrix.xs(0.0, axis=1, level=1)
    table = pd.read_csv(table_csv, index_col=0)
    growth_df = load_ssp_growth_factors(load_data_catalog(cfg).get_source("ssp_population_growth_factors").path)
    trajectories = load_slr_trajectories(cfg["visualization"]["slr_trajectories_csv"])

    eai = eai_by_slr_quantile(by_class, slr_mm, growth_df, ssps, years, trajectories, list(table.index))
    check_median_matches_table(eai["p50"], table)
    global_eai = {q: pd.DataFrame({s: [df[f"EAI_{s}_{y}"].sum() for y in years] for s in ssps}, index=years)
                  for q, df in eai.items()}
    change = {s: exposure_change(eai["p50"][f"EAI_{s}_{REFERENCE_YEAR}"], eai["p50"][f"EAI_{s}_{args.year}"])
              for s in args.map_ssps}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    land, coasts = cached_coastlines(args.out_dir / COASTLINE_CACHE_NAME)
    first = change[args.map_ssps[0]]
    unmatched = coastless_countries(first["end"].sort_values(ascending=False, kind="stable").index, coasts)
    if unmatched:
        log.warning("No coastline for exposed countries (EAI %d): %s", args.year,
                    {iso: round(float(first.loc[iso, "end"])) for iso in unmatched})

    apply_style()
    fig = plot_exposure_change(land.to_crs(EQUAL_EARTH), coasts.to_crs(EQUAL_EARTH), change, global_eai, ssps,
                               labels, args.year)
    out = args.out_dir / f"exposure_change_{REFERENCE_YEAR}_{args.year}_{'_'.join(args.map_ssps)}"
    save_figure(fig, out)
    plt.close(fig)
    write_caption(out, _caption(change, global_eai, ssps, labels, args.year, unmatched))
    log.info("Written: %s.png/.pdf/.txt", out)


if __name__ == "__main__":
    main()
