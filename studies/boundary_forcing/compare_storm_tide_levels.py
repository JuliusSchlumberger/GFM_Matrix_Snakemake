"""Compare the GFM storm-tide product's return levels with COAST-RP's at the COAST-RP stations.

Two figures, one panel per RP: all stations with a product level (hexbin of storm tide), and the
strong-surge stations alone (scatter of storm tide above MHWS, by storm type), so that the many
low-surge stations do not set the agreement. Strong surge: COAST-RP's RP100 level minus the
station's tidal MHWS (product levels.parquet) in its top `--surge-quantile`. The station set is
the same in every panel. Stations whose product level fell back to COAST-RP's are left out.

Writes storm_tide_comparison_{all,strong_surge}.{png,pdf,txt} and storm_tide_comparison_stats.csv
to --out-dir (default <study>/figures/storm_tide_comparison).

Usage:
    python studies/boundary_forcing/compare_storm_tide_levels.py [--surge-quantile 0.9] [--out-dir <dir>]
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from study_paths import CONFIG, catalog_path, study_dir  # noqa: E402
from boundaries import PRODUCT_LEVELS_FILENAME  # noqa: E402
from config_utils import load_config, retry_transient_io  # noqa: E402
from figure_style import (  # noqa: E402
    DOUBLE_COLUMN_MM, MM_PER_INCH, MUTED, STORM_CLASS_STYLES, apply_style, panel_letters, save_figure,
    write_caption,
)

RPS_YEARS = (2, 10, 100, 500, 1000)
SELECTION_RP_YEARS = 100
PRODUCT_LEVEL_SOURCE = "product"
PRODUCT_TABLE_FILENAME = "levels.parquet"  # per-station table of the product build, with tidal MHWS
HEXBIN_GRIDSIZE = 60
HEXBIN_CMAP = "viridis_r"  # reversed so that few stations are light
N_COLS = 3


def _level_var(rp_years: int) -> str:
    return f"storm_tide_rp_{rp_years:04d}"


def load_station_pairs(coast_rp_path: Path, product_path: Path, product_table_path: Path,
                       rps_years=RPS_YEARS) -> pd.DataFrame:
    """Return one row per station with a product level: both levels per RP (m above MSL), MHWS and storm type.

    `storm_class_rp{rp}` is "tropical cyclone" where COAST-RP's TC level exceeds its extratropical one.
    Raises ValueError if the product's station rows do not follow COAST-RP's.
    """
    with retry_transient_io(xr.open_dataset, coast_rp_path) as coast, \
            retry_transient_io(xr.open_dataset, product_path) as product:
        n = coast.sizes["stations"]
        ids = coast.station_id.values.astype(str)
        if product.sizes["stations"] < n or not (product.station_id.values[:n].astype(str) == ids).all():
            raise ValueError(f"{product_path} does not start with the stations of {coast_rp_path} in their order")
        stations = product.isel(stations=slice(0, n))
        df = pd.DataFrame({"station_id": ids, "level_source": stations.level_source.values.astype(str)})
        for rp in rps_years:
            df[f"coast_rp_rp{rp}_m"] = coast[_level_var(rp)].values.astype(float)
            df[f"product_rp{rp}_m"] = stations[_level_var(rp)].values.astype(float)
    table = retry_transient_io(pd.read_parquet, product_table_path).set_index("station_id")
    table.index = table.index.astype(str)
    df["mhws_m"] = table.mhws_m.reindex(df.station_id).to_numpy()
    for rp in rps_years:
        tc = table[f"coast_rp_tc_rp{rp}_m"].reindex(df.station_id).to_numpy()
        etc = table[f"coast_rp_etc_rp{rp}_m"].reindex(df.station_id).to_numpy()
        df[f"storm_class_rp{rp}"] = np.where(tc > etc, "tropical cyclone", "extratropical")
    return df[df.level_source == PRODUCT_LEVEL_SOURCE].reset_index(drop=True)


def strong_surge_stations(pairs: pd.DataFrame, quantile: float) -> pd.DataFrame:
    """Return the stations whose COAST-RP RP100 level above MHWS is in the top (1 - quantile)."""
    surge = pairs[f"coast_rp_rp{SELECTION_RP_YEARS}_m"] - pairs.mhws_m
    return pairs[surge >= surge.quantile(quantile)].reset_index(drop=True)


def _xy(pairs: pd.DataFrame, rp: int, above_mhws: bool) -> tuple[np.ndarray, np.ndarray]:
    offset = pairs.mhws_m.to_numpy() if above_mhws else 0.0
    return pairs[f"coast_rp_rp{rp}_m"].to_numpy() - offset, pairs[f"product_rp{rp}_m"].to_numpy() - offset


def comparison_stats(pairs: pd.DataFrame, above_mhws: bool = False, rps_years=RPS_YEARS) -> pd.DataFrame:
    """Per RP: n, Pearson r, bias and RMSD of product minus COAST-RP (m), and the OLS fit of product on COAST-RP.

    `above_mhws` correlates the levels above MHWS; the differences do not change.
    """
    rows = []
    for rp in rps_years:
        x, y = _xy(pairs, rp, above_mhws)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        diff = y - x
        slope, intercept = np.polyfit(x, y, 1)
        rows.append({"rp_years": rp, "n_stations": int(ok.sum()), "pearson_r": float(np.corrcoef(x, y)[0, 1]),
                     "mean_diff_m": float(diff.mean()), "median_diff_m": float(np.median(diff)),
                     "rmsd_m": float(np.sqrt(np.mean(diff**2))),
                     "ols_slope": float(slope), "ols_intercept_m": float(intercept)})
    return pd.DataFrame(rows)


def _panel_grid(n_panels: int):
    n_rows = int(np.ceil((n_panels + 1) / N_COLS))
    width_in = DOUBLE_COLUMN_MM / MM_PER_INCH
    fig, axes = plt.subplots(n_rows, N_COLS, figsize=(width_in, width_in * n_rows / N_COLS * 1.02),
                             sharex=True, sharey=True, layout="constrained")
    return fig, axes.ravel()


def _decorate(ax, i: int, rp: int, s: pd.Series, lims: tuple[float, float], n_panels: int, quantity: str) -> None:
    ref = np.array(lims)
    ax.plot(ref, ref, color=MUTED, lw=0.8, ls="--", zorder=3)
    ax.plot(ref, s.ols_slope * ref + s.ols_intercept_m, color="black", lw=0.8, zorder=4)
    ax.text(0.04, 0.96, f"r = {s.pearson_r:.3f}\nbias = {s.median_diff_m:+.2f} m\nRMSD = {s.rmsd_m:.2f} m\n"
            f"slope = {s.ols_slope:.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=7)
    ax.set_xlim(*lims)
    ax.set_ylim(*lims)
    ax.set_aspect("equal")
    ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    panel_letters(ax, "abcdefgh"[i], fontsize=8, label=f"RP{rp}")
    if i % N_COLS == 0:
        ax.set_ylabel(f"GFM product {quantity}")
    if i >= n_panels - N_COLS:
        ax.set_xlabel(f"COAST-RP {quantity}")
        ax.xaxis.set_tick_params(labelbottom=True)


def _line_handles() -> list[Line2D]:
    return [Line2D([], [], color=MUTED, lw=0.8, ls="--", label="1:1"),
            Line2D([], [], color="black", lw=0.8, label="Least-squares fit")]


def _limits(pairs: pd.DataFrame, rps_years, above_mhws: bool) -> tuple[float, float]:
    values = np.concatenate([np.concatenate(_xy(pairs, rp, above_mhws)) for rp in rps_years])
    return float(min(0.0, np.floor(np.nanmin(values)))), float(np.ceil(np.nanmax(values)))


def plot_all_stations(pairs: pd.DataFrame, stats: pd.DataFrame, out_path: Path, rps_years=RPS_YEARS) -> None:
    """Draw one hexbin panel of storm tide per RP, on shared axes and a shared log colour scale."""
    lims = _limits(pairs, rps_years, above_mhws=False)
    extent = (*lims, *lims)
    fig, axes = _panel_grid(len(rps_years))
    max_count = 1
    for rp in rps_years:
        hb = axes[0].hexbin(*_xy(pairs, rp, False), gridsize=HEXBIN_GRIDSIZE, extent=extent, mincnt=1)
        max_count = max(max_count, int(hb.get_array().max()))
        hb.remove()
    norm = LogNorm(vmin=1, vmax=max_count)
    stats = stats.set_index("rp_years")
    for i, (ax, rp) in enumerate(zip(axes, rps_years)):
        hb = ax.hexbin(*_xy(pairs, rp, False), gridsize=HEXBIN_GRIDSIZE, extent=extent, mincnt=1,
                       cmap=HEXBIN_CMAP, norm=norm, linewidths=0.1, rasterized=True)
        _decorate(ax, i, rp, stats.loc[rp], lims, len(rps_years), "storm tide (m above MSL)")
    for ax in axes[len(rps_years):]:
        ax.set_axis_off()
    key = axes[len(rps_years)]
    key.legend(handles=_line_handles(), loc="upper left", frameon=False, fontsize=7)
    cax = key.inset_axes([0.05, 0.25, 0.85, 0.07])
    fig.colorbar(hb, cax=cax, orientation="horizontal", label="Stations per hexagon")
    save_figure(fig, out_path)
    plt.close(fig)


def plot_strong_surge(pairs: pd.DataFrame, stats: pd.DataFrame, out_path: Path, rps_years=RPS_YEARS) -> None:
    """Draw one scatter panel of storm tide above MHWS per RP, by RP100 storm type, on shared axes."""
    lims = _limits(pairs, rps_years, above_mhws=True)
    fig, axes = _panel_grid(len(rps_years))
    stats = stats.set_index("rp_years")
    for i, (ax, rp) in enumerate(zip(axes, rps_years)):
        x, y = _xy(pairs, rp, True)
        for storm_class, (color, marker) in STORM_CLASS_STYLES.items():
            sel = (pairs[f"storm_class_rp{SELECTION_RP_YEARS}"] == storm_class).to_numpy()
            ax.scatter(x[sel], y[sel], s=3, c=color, marker=marker, alpha=0.35, linewidths=0, rasterized=True)
        _decorate(ax, i, rp, stats.loc[rp], lims, len(rps_years), "storm tide (m above MHWS)")
    for ax in axes[len(rps_years):]:
        ax.set_axis_off()
    classes = [Line2D([], [], color=c, marker=m, ls="", markersize=4, label=f"{k.capitalize()}-dominated")
               for k, (c, m) in STORM_CLASS_STYLES.items()]
    axes[len(rps_years)].legend(handles=[*classes, *_line_handles()], loc="upper left", frameon=False, fontsize=7)
    save_figure(fig, out_path)
    plt.close(fig)


def _stats_summary(stats: pd.DataFrame) -> str:
    return "; ".join(f"RP{r.rp_years}: r {r.pearson_r:.2f}, bias {r.median_diff_m:+.2f} m, RMSD {r.rmsd_m:.2f} m"
                     for r in stats.itertuples())


def caption_all(stats: pd.DataFrame, n_excluded: int) -> list[str]:
    rps = ", ".join(str(rp) for rp in stats.rp_years)
    return [
        f"GFM storm-tide return levels follow COAST-RP closely over all stations at every return period "
        f"(Pearson r {stats.pearson_r.min():.3f}-{stats.pearson_r.max():.3f}).",
        f"Each panel (RP {rps} years) pairs the storm-tide level of the GFM product (y) with COAST-RP's (x) at "
        f"the {int(stats.n_stations.iloc[0]):,} COAST-RP stations with a product level, in metres above local "
        f"mean sea level; {n_excluded} stations whose product level fell back to COAST-RP's are left out.",
        "Hexagon colour: number of stations (log scale, shared by all panels). Grey dashed line: 1:1. "
        "Black line: least-squares fit of product on COAST-RP.",
        "Panel text: Pearson r, bias (median of product minus COAST-RP), root-mean-square difference (RMSD) "
        "and the fit's slope.",
    ]


def caption_strong_surge(stats: pd.DataFrame, quantile: float, threshold_m: float, n_tc: int) -> list[str]:
    rps = ", ".join(str(rp) for rp in stats.rp_years)
    return [
        f"At strong-surge stations the GFM product and COAST-RP agree less than over all stations "
        f"({_stats_summary(stats)}).",
        f"Each panel (RP {rps} years) pairs the storm-tide level above the station's tidal mean high water "
        f"springs (MHWS) of the GFM product (y) with COAST-RP's (x) at the {int(stats.n_stations.iloc[0]):,} "
        f"stations whose COAST-RP RP{SELECTION_RP_YEARS} level above MHWS is in the top "
        f"{100 * (1 - quantile):.0f} % (at least {threshold_m:.2f} m); the same stations in every panel. "
        "Subtracting MHWS leaves the differences unchanged but removes the tidal range from the correlation.",
        f"Blue circles: extratropical-dominated, orange triangles: tropical-cyclone-dominated stations (COAST-RP's "
        f"TC level above its extratropical one at RP{SELECTION_RP_YEARS}; {n_tc:,} stations). Grey dashed line: "
        "1:1. Black line: least-squares fit of product on COAST-RP.",
        "Panel text: Pearson r, bias (median of product minus COAST-RP), root-mean-square difference (RMSD) "
        "and the fit's slope, over all stations of the panel.",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--surge-quantile", type=float, default=0.9,
                        help="strong surge: COAST-RP RP100 level above MHWS at or above this quantile")
    parser.add_argument("--out-dir", default=None, help="default: <study>/figures/storm_tide_comparison")
    args = parser.parse_args()
    if not 0.0 < args.surge_quantile < 1.0:
        parser.error("--surge-quantile must lie between 0 and 1")

    cfg = load_config(args.config)
    out_dir = Path(args.out_dir) if args.out_dir else study_dir(args.config) / "figures" / "storm_tide_comparison"
    retry_transient_io(out_dir.mkdir, parents=True, exist_ok=True)
    coast_rp_path = catalog_path("coast_rp", args.config)
    product_dir = Path(cfg["boundary_conditions"]["storm_tide_product_dir"])

    with retry_transient_io(xr.open_dataset, coast_rp_path) as coast:
        n_coast = coast.sizes["stations"]
    pairs = load_station_pairs(coast_rp_path, product_dir / PRODUCT_LEVELS_FILENAME,
                               product_dir / PRODUCT_TABLE_FILENAME)
    strong = strong_surge_stations(pairs, args.surge_quantile)
    threshold_m = float((strong[f"coast_rp_rp{SELECTION_RP_YEARS}_m"] - strong.mhws_m).min())
    stats_all = comparison_stats(pairs)
    stats_strong = comparison_stats(strong, above_mhws=True)
    stats_classes = [comparison_stats(strong[strong[f"storm_class_rp{SELECTION_RP_YEARS}"] == k], above_mhws=True)
                     .assign(stations=f"strong_surge_{k.replace(' ', '_')}") for k in STORM_CLASS_STYLES]
    pd.concat([stats_all.assign(stations="all"), stats_strong.assign(stations="strong_surge"), *stats_classes]) \
        .to_csv(out_dir / "storm_tide_comparison_stats.csv", index=False)

    apply_style()
    fig_all = out_dir / "storm_tide_comparison_all.png"
    plot_all_stations(pairs, stats_all, fig_all)
    write_caption(fig_all, caption_all(stats_all, n_coast - len(pairs)))
    fig_strong = out_dir / "storm_tide_comparison_strong_surge.png"
    plot_strong_surge(strong, stats_strong, fig_strong)
    n_tc = int((strong[f"storm_class_rp{SELECTION_RP_YEARS}"] == "tropical cyclone").sum())
    write_caption(fig_strong, caption_strong_surge(stats_strong, args.surge_quantile, threshold_m, n_tc))
    print(f"Wrote {fig_all.name}, {fig_strong.name} and storm_tide_comparison_stats.csv to {out_dir}")


if __name__ == "__main__":
    main()
