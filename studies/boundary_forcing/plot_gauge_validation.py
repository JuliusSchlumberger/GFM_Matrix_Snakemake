"""Draw the gauge-validation figures of INPUT_ANALYSIS.md §8.7 from the exported tables.

Reads the tables of `export_gauge_validation.py` (--tables, default <study>/tables/gauge_validation)
and writes gauge_validation_{regions,tide_neighbours}.{png,pdf,txt} into --study-figures-dir
(default: <study>/figures).

Usage:
    python studies/boundary_forcing/plot_gauge_validation.py [--tables <dir>] [--study-figures-dir <dir>]
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs  # noqa: E402
import cartopy.feature as cfeature  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
import figure_style as fs  # noqa: E402
from study_paths import study_dir  # noqa: E402

WIDTH_IN = fs.DOUBLE_COLUMN_MM / fs.MM_PER_INCH
MM = 1 / fs.MM_PER_INCH
PRODUCT, COAST_RP = "new, tide factor left out", "COAST-RP"
LETTER_PT = 9
# tide factor through water / within 25 km: classes symmetric in log, round ratios
FACTOR_BREAKS = (0.67, 0.8, 0.9, 0.95, 1.05, 1.1, 1.25, 1.5)
TIDE_RULES = {"within 25 km": "within 25 km", "along water (GEBCO)": "through GEBCO water",
              "along water (OSM)": "through OSM water", "FES amplitude within x1.2": "similar FES amplitude"}
TIDE_GROUPS = (("TC group", "all", "all gauges"), ("region", "N.W.North-America (NWN)", "N.W. North America"),
               ("region", "W.North-America (WNA)", "W. North America"),
               ("region", "West&Central-Europe (WCE)", "W. & C. Europe"), ("region", "Mediterranean (MED)", "Mediterranean"),
               ("region", "S.Australia (SAU)", "S. Australia"), ("spring tidal range (m)", "(4, 20]", "spring range > 4 m"))
REGION_NAMES = {"E.Asia (EAS)": "E. Asia", "E.Australia (EAU)": "E. Australia",
                "E.North-America (ENA)": "E. North America", "Equatorial.Pacific-Ocean (EPO)": "Equatorial Pacific",
                "Mediterranean (MED)": "Mediterranean", "N.Europe (NEU)": "N. Europe",
                "N.Pacific-Ocean (NPO)": "N. Pacific", "N.W.North-America (NWN)": "N.W. North America",
                "New-Zealand (NZ)": "New Zealand", "S.Australia (SAU)": "S. Australia", "S.E.Asia (SEA)": "S.E. Asia",
                "S.Pacific-Ocean (SPO)": "S. Pacific", "W.North-America (WNA)": "W. North America",
                "West&Central-Europe (WCE)": "W. & C. Europe"}


def _csv(tables: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(tables / name, keep_default_na=False)


def _dot_axes(ax, n_rows: int) -> None:
    fs.style_axes_muted(ax)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(n_rows - 0.5, -0.5)


def _caption(path: Path, lines: list[str]) -> None:
    fs.write_caption(path, [" ".join(" ".join(line.split()) for line in lines)])


def regions(tables: Path, out_dir: Path) -> None:
    summary, breakdown = _csv(tables, "levels_summary.csv"), _csv(tables, "levels_breakdown.csv")
    rows = [summary[(summary.gauges == "all") & (summary.rp == 100)].assign(label="All gauges")]
    reg = breakdown[(breakdown.split == "region") & (breakdown.rp == 100) & (breakdown.gauges != "other")]
    order = reg[reg.level == PRODUCT].sort_values("mae").gauges.tolist()
    for name in order:
        rows.append(reg[reg.gauges == name].assign(label=REGION_NAMES[name]))
    data = pd.concat(rows)
    labels = [f"{lab} ({int(n)})" for lab, n in data[data.level == PRODUCT][["label", "n"]].to_numpy()]
    y = np.arange(len(labels))
    fig, (ax_mae, ax_bias) = plt.subplots(1, 2, figsize=(WIDTH_IN, 105 * MM), sharey=True,
                                          gridspec_kw={"width_ratios": (1, 1.3)})
    for k, (level, source) in enumerate(((COAST_RP, "COAST-RP"), (PRODUCT, "GFM product"))):
        color, marker = fs.STORM_TIDE_SOURCE_STYLES[source]
        d = data[data.level == level]
        ax_mae.scatter(d.mae, y, color=color, marker=marker, s=16, zorder=3, label=source)
        off = y + (0.17 if k else -0.17)
        ax_bias.hlines(off, d.p10, d.p90, color=color, linewidth=1.0)
        ax_bias.scatter(d["median"], off, color=color, marker=marker, s=16, zorder=3)
    both = data.pivot_table(index="label", columns="level", values="mae", sort=False)
    ax_mae.hlines(y, both[PRODUCT], both[COAST_RP], color=fs.GRID, linewidth=1.5, zorder=1)
    ax_mae.set(xlim=(0, 0.6), xticks=np.arange(0, 0.61, 0.1), yticks=y, yticklabels=labels,
               xlabel="RP100 mean absolute error (m)")
    ax_bias.axvline(0, color=fs.MUTED, linewidth=0.6, zorder=1)
    ax_bias.set(xlim=(-1.0, 0.8), xticks=np.arange(-1.0, 0.81, 0.2), xlabel="RP100 station - gauge (m)")
    for ax, letter in ((ax_mae, "a"), (ax_bias, "b")):
        _dot_axes(ax, len(y))
        ax.axhline(0.5, color=fs.MUTED, linewidth=0.5)
        fs.panel_letters(ax, letter, fontsize=LETTER_PT)
    fig.legend(*ax_mae.get_legend_handles_labels(), frameon=False, loc="lower center", ncol=2, handletextpad=0.2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path = out_dir / "gauge_validation_regions.png"
    fs.save_figure(fig, path)
    plt.close(fig)
    _caption(path, [
        "The GFM storm-tide product's RP100 level is closer to the tide gauges than COAST-RP's in every region.",
        f"Scored at the {int(data.n.iloc[0])} GESLA gauges that have a product station within 25 km, against the",
        "gauge's own skew-surge convolution (gauge surge on the gauge tide); each gauge's tide factor is",
        "computed without the gauge. (a) Mean absolute error of station - gauge at RP100; blue circles",
        "the GFM product, orange squares COAST-RP; regions (IPCC AR6, number of gauges in brackets) sorted by the",
        "product's error, regions with fewer than 15 gauges left out. (b) Median of station - gauge at RP100",
        "(marker) and its 10-90% range across the region's gauges (line).",
    ])


def tide_neighbours(tables: Path, out_dir: Path) -> None:
    st = _csv(tables, "tide_factor_stations.csv")
    ratio = st.tide_factor_through_water / st.tide_factor_25km
    changed = ~np.isclose(ratio, 1.0)
    order = np.argsort(np.abs(np.log(ratio[changed].to_numpy())))
    levels = _csv(tables, "tide_neighbours_level_scores.csv")
    amp = _csv(tables, "tide_neighbours_amplitude_scores.csv")
    colors = (list(plt.get_cmap("Blues_r")(np.linspace(0.05, 0.75, 4))) + ["#f4f4f4"]
              + list(plt.get_cmap("Oranges")(np.linspace(0.25, 0.95, 4))))
    cmap = ListedColormap(colors[1:-1])
    cmap.set_under(colors[0])
    cmap.set_over(colors[-1])
    norm = BoundaryNorm(FACTOR_BREAKS, cmap.N)
    fig = plt.figure(figsize=(WIDTH_IN, 150 * MM))
    grid = fig.add_gridspec(2, 2, height_ratios=(1.55, 1), width_ratios=(2.2, 1))
    ax_map = fig.add_subplot(grid[0, :], projection=ccrs.EqualEarth())
    ax_map.set_global()
    ax_map.add_feature(cfeature.LAND, facecolor=fs.LAND_COLOR, edgecolor="none", zorder=0)
    ax_map.add_feature(cfeature.COASTLINE, linewidth=0.2, edgecolor=fs.MUTED, zorder=1)
    ax_map.spines["geo"].set_linewidth(0.4)
    pts = st[changed].iloc[order]
    sc = ax_map.scatter(pts.lon, pts.lat, c=ratio[changed].iloc[order], cmap=cmap, norm=norm, s=4, linewidths=0,
                        transform=ccrs.PlateCarree(), zorder=3, rasterized=True)
    bar = fig.colorbar(sc, ax=ax_map, orientation="vertical", extend="both", shrink=0.8, pad=0.02,
                       ticks=FACTOR_BREAKS)
    bar.set_label("Tide factor, through water / within 25 km")
    bar.ax.set_yticklabels([f"{b:g}" for b in FACTOR_BREAKS])
    fs.panel_letters(ax_map, "a", fontsize=LETTER_PT)
    ax_lev, ax_amp = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    y = np.arange(len(TIDE_GROUPS))
    mae = {}
    for k, (rule, name) in enumerate(TIDE_RULES.items()):
        color, marker = fs.TIDE_NEIGHBOUR_STYLES[name]
        vals = mae[rule] = [levels[(levels.split == s) & (levels.gauges == g) & (levels.rp == 100)
                                   & (levels.level == rule)].mae.iloc[0] for s, g, _ in TIDE_GROUPS]
        ax_lev.scatter(vals, y + (k - 1.5) * 0.14, color=color, marker=marker, s=14, zorder=3, label=name)
        a = amp[(amp.tide == rule)].set_index("gauges").mae_rel
        ax_amp.scatter(100 * a[["all", "gauge amplitude > 2 m"]], [0 + (k - 1.5) * 0.14, 1 + (k - 1.5) * 0.14],
                       color=color, marker=marker, s=14, zorder=3)
    n_lev = levels[(levels.split == "TC group") & (levels.gauges == "all")].n.iloc[0]
    ax_lev.set(xlim=(0, 0.4), xticks=np.arange(0, 0.41, 0.1), xlabel="RP100 mean absolute error (m)")
    ax_lev.set_yticks(y, [lab for *_, lab in TIDE_GROUPS])
    _dot_axes(ax_lev, len(y))
    n_amp = amp.set_index("gauges").n
    ax_amp.set(xlim=(0, 20), xticks=np.arange(0, 21, 5), xlabel="Tide amplitude error (%)")
    ax_amp.set_yticks([0, 1], [f"all ({int(n_amp['all'].iloc[0])})",
                               f"amplitude > 2 m ({int(n_amp['gauge amplitude > 2 m'].iloc[0])})"])
    _dot_axes(ax_amp, 2)
    for ax, letter in ((ax_lev, "b"), (ax_amp, "c")):
        fs.panel_letters(ax, letter, fontsize=LETTER_PT)
    fig.legend(*ax_lev.get_legend_handles_labels(), frameon=False, loc="lower center", ncol=4,
               handletextpad=0.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path = out_dir / "gauge_validation_tide_neighbours.png"
    fs.save_figure(fig, path)
    plt.close(fig)
    worse_mm = 1000 * max(o - w for o, w in zip(mae["along water (OSM)"], mae["within 25 km"]))
    _caption(path, [
        "Correcting the FES tide only with tide gauges reached through water (production) improves the fjord coasts",
        ("and makes no region worse" if worse_mm <= 0 else f"and makes no region more than {worse_mm:.0f} mm worse")
        + "; through GEBCO water the gain comes with failures where its cells close inlets.",
        "(a) Ratio of each product station's tide factor with gauges reached through water outside the OSM land",
        f"polygons (production) to the factor with all gauges within 25 km; the {int(changed.sum())} of {len(st)}",
        "stations where it changes, larger changes drawn on top (blue: lowered, orange: raised); Equal Earth",
        f"projection. (b) RP100 mean absolute error at the {int(n_lev)} scored gauges (gauge site left out of the",
        "tide factor), for all gauges, the regions where the rules differ and gauges with a spring tidal range",
        "above 4 m. (c) Mean absolute relative error of the corrected FES tide amplitude (sum of M2, S2, N2, K1",
        "and O1) at the usable GESLA tide gauges, each with its own site left out. Neighbour rules: all gauges",
        "within 25 km (orange square), through GEBCO 15-arcsecond water below 0 m (vermilion triangle), through",
        "water outside the OSM land polygons on 100 m cells (blue circle, production), and gauges whose FES",
        "amplitude is within a factor 1.2 of the point's (pink diamond).",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", default=None, help="default: <study>/tables/gauge_validation")
    parser.add_argument("--config", default=str(REPO / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--study-figures-dir", default=None, help="default: <study>/figures")
    args = parser.parse_args()
    study = study_dir(args.config)
    tables = Path(args.tables) if args.tables else study / "tables" / "gauge_validation"
    study_figures = Path(args.study_figures_dir) if args.study_figures_dir else study / "figures"
    study_figures.mkdir(parents=True, exist_ok=True)
    fs.apply_style()
    for draw in (regions, tide_neighbours):
        draw(tables, study_figures)


if __name__ == "__main__":
    main()
