"""Draw the figures of the boundary-forcing methods text, each with a .txt description.

Main entry: `main`; reads the storm-tide product and its cache (--product-dir) and the gauge test
scores (--scores, default <study>/product_checks/gauge_scores.parquet; --sites and --coast-hg-scores,
default in <study>/level_sources/analysis); writes Fig. 1, 3, 4 and S1 of the methods text (fig1_workflow,
fig3_hydrograph_steps, fig4_hydrograph_test, figS1_broken_stations) into --out-dir
(default: {paths.figures_root}/input_forcing_qa).

Usage:
    python studies/boundary_forcing/plot_boundary_methods.py --product-dir <dir> [--out-dir <dir>]
        [--scores <parquet>] [--sites <csv>] [--coast-hg-scores <parquet>] [--only NAME ...]
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs  # noqa: E402
import cartopy.feature as cfeature  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
import figure_style as fs  # noqa: E402
from logs import configure_logging  # noqa: E402
import storm_tide_product as stp  # noqa: E402
from config_utils import load_config  # noqa: E402
import tide_prediction as tp  # noqa: E402
from gtsm_series import load_series, station_series  # noqa: E402
from skew_surge import SPIKE_M, despike  # noqa: E402
from tide_statistics import high_waters  # noqa: E402
from study_paths import study_dir  # noqa: E402
from storm_tide_hydrograph import (  # noqa: E402
    STEPS_PER_HR, annual_maximum_events, high_water_window, rp_event_selection, rp_hydrograph,
)

WIDTH_IN = fs.DOUBLE_COLUMN_MM / fs.MM_PER_INCH
MM = 1 / fs.MM_PER_INCH
LETTER_PT = 9
BLUE, ORANGE, GREEN, PURPLE = "#0072B2", "#D55E00", "#009E73", "#CC79A7"  # Okabe-Ito
EXAMPLE = ("Cuxhaven", 8.72, 53.87, 25)
RANGE_BINS = (0, 1, 2, 4, 20)
RANGE_STYLES = (("0–1 m", BLUE, "o", "-"), ("1–2 m", ORANGE, "s", "--"), ("2–4 m", GREEN, "^", "-."),
                ("> 4 m", PURPLE, "D", ":"))
TEST_RPS = (2, 10, 25, 50, 100)
TOLERANCE = 0.15


def _caption(path: Path, text: str) -> None:
    fs.write_caption(path, [" ".join(text.split())])


def _box(ax, x: float, y: float, w: float, h: float, title: str, body: str, face: str) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=face, ec=fs.INK, lw=0.6))
    ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=8, fontweight="bold", color=fs.INK)
    ax.text(x + w / 2, y + h - 7.0, body, ha="center", va="top", fontsize=7, color=fs.INK, linespacing=1.25)


def _arrow(ax, x0: float, y0: float, x1: float, y1: float) -> None:
    ax.annotate("", (x1, y1), (x0, y0), arrowprops={"arrowstyle": "-|>", "lw": 0.8, "color": fs.INK})


def workflow(product: Path, args, dest: Path) -> None:
    fig = plt.figure(figsize=(WIDTH_IN, 112 * MM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 182), ylim=(0, 113))
    ax.axis("off")
    data, step, out = "#eef3f8", "#f7f2e8", "#e6f2ea"
    _box(ax, 2, 92, 40, 18, "FES tide", "FES2022; FES2014 at\n66 stations", data)
    _box(ax, 92, 92, 40, 18, "GTSM-ERA5 surge", "hourly, 1950–2024,\n23,226 stations", data)
    _box(ax, 47, 92, 40, 18, "GESLA-4 gauges", "correct tide, surge\nand cyclone levels", data)
    _box(ax, 138, 92, 40, 18, "COAST-RP cyclones", "STORM synthetic\ntracks", data)
    _box(ax, 2, 64, 40, 16, "1  Tide", "atlas choice;\ntide factor", step)
    _box(ax, 92, 64, 40, 16, "2  Surge", "skew surges, GPD tail;\nsurge ratio r", step)
    _box(ax, 138, 64, 40, 16, "3  Cyclones", "raised by 0.22 m;\nexceedance rate", step)
    _box(ax, 25, 32, 130, 16, "4  Return levels at the stations",
         "tide and surge combined, cyclone rate added (RP2–1,000)", step)
    _box(ax, 2, 3, 52, 17, "5  Coastline levels", "nodes with their own tide;\nMDT, 2020 offset, SLR", out)
    _box(ax, 64, 3, 52, 17, "6  Hydrographs", "tide of extremes + surge shape,\nscaled to the return level", out)
    _box(ax, 126, 3, 52, 17, "7  Flood models", "bathtub, eikonal: levels;\nSFINCS: RP100 hydrograph", out)
    for x in (22, 112, 158):
        _arrow(ax, x, 92, x, 80)
    _arrow(ax, 56, 92, 36, 80)
    _arrow(ax, 72, 92, 98, 80)
    ax.plot([67, 67, 180, 180], [110, 111.6, 111.6, 70], color=fs.INK, lw=0.8)
    _arrow(ax, 180, 70, 177.8, 70)
    _arrow(ax, 22, 64, 40, 48)
    _arrow(ax, 112, 64, 104, 48)
    _arrow(ax, 158, 64, 140, 48)
    _arrow(ax, 40, 32, 30, 20)
    _arrow(ax, 90, 32, 90, 20)
    _arrow(ax, 116, 11.5, 126, 11.5)
    ax.plot([28, 28, 152], [3, 0.8, 0.8], color=fs.INK, lw=0.8, clip_on=False)
    _arrow(ax, 152, 0.8, 152, 3.4)
    path = dest / "fig1_workflow.png"
    fs.save_figure(fig, path)
    plt.close(fig)
    _caption(path, """The boundary forcing is built in seven steps from four data sets. Blue-grey boxes: input data;
        beige boxes: steps that give the return levels at the stations; green boxes: what the flood models use.
        Arrows show which data enter which step.""")


def _station_inputs(product: Path, station: int):
    lev = pd.read_parquet(product / "levels.parquet")
    stations = pd.read_csv(product / "stations.csv", index_col="station")
    row = lev.loc[station]
    hc = np.load(product / "cache" / "fes_constants.npz")[row.atlas][[stations.index.get_loc(station)]].copy()
    if row.atlas == "fes2022":
        hc[:, tp.seasonal_columns(tp.fes2022_model(product / "cache/fes2022"))] = 0.0
    st = {"station": station, "gtsm_index": int(row.gtsm_index), "atlas": row.atlas, "hc": hc[0] * row.tide_factor}
    stores = [str(p) for p in _stores(product)]
    bases = {row.atlas: tuple(str(product / "cache" / f"{row.atlas}_{x}.npy")
                              for x in (f"{stp.RECORD_BASIS}_re", f"{stp.RECORD_BASIS}_im", "nodal_re", "nodal_im"))}
    return row, next(stp.station_records([st], stores, bases, stp.RECORD_START))


def _stores(product: Path) -> list[Path]:
    first, last = stp.EARLY_YEARS
    return list(stp.record_stores(product / "cache" / f"gtsm_surge_stations_{first}_{last}",
                                  product / "cache" / "gtsm_surge_stations"))


def hydrograph_steps(product: Path, args, dest: Path) -> None:
    name, lon, lat, rp = EXAMPLE
    lev = pd.read_parquet(product / "levels.parquet")
    station = (((lev.lon - lon) * np.cos(np.radians(lat))) ** 2 + (lev.lat - lat) ** 2).idxmin()
    row, (_, g, th, t10, years) = _station_inputs(product, station)
    g = despike(g)
    ev = annual_maximum_events(g + th, years, stp.HALF_WINDOW_HR)
    sel = rp_event_selection(ev.rp_yr.to_numpy(), rp)
    c, z, half = ev.centre.to_numpy(), float(row[f"rp{rp}_m"]), stp.HALF_WINDOW_HR
    surge = stp.running_mean(g[c[sel][:, None] + np.arange(-half, half + 1)], stp.SMOOTH_HR)
    tide_level = float(np.median(th[c][sel]))
    tide = high_water_window(t10, high_waters(t10, 3600.0 / STEPS_PER_HR), tide_level, half)
    if tide.max() >= z:
        tide = high_water_window(t10, high_waters(t10, 3600.0 / STEPS_PER_HR), tide_level, half, ceiling_m=z)
    shape, negative_m = stp.smoothed_surge_parts(g, c[sel], half)
    h = rp_hydrograph(tide + negative_m, shape, z)
    hours = np.arange(-half * STEPS_PER_HR, half * STEPS_PER_HR + 1) / STEPS_PER_HR

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, 115 * MM))
    ax = axes[0, 0]
    chosen = np.zeros(len(ev), bool)
    chosen[sel] = True
    ax.axvspan(rp / 2, rp * 2, color=fs.GRID, lw=0, zorder=0)
    ax.scatter(ev.rp_yr[~chosen], ev.peak_m[~chosen], s=10, color="0.6", label="annual maxima")
    ax.scatter(ev.rp_yr[chosen], ev.peak_m[chosen], s=18, color=ORANGE, marker="s", label=f"used for RP{rp}")
    ax.set(xscale="log", xlabel="Empirical return period (years, log scale)", ylabel="Water level (m above MSL)")
    ax.set_xticks([1, 2, 5, 10, 25, 50], ["1", "2", "5", "10", "25", "50"])
    ax.minorticks_off()
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax = axes[0, 1]
    ax.plot(hours, tide, color=BLUE)
    ax.axhline(tide_level, color=fs.INK, ls="--", lw=0.8)
    ax.text(half - 1, tide_level + 0.06, "median tide at the event peaks", ha="right", va="bottom", fontsize=7)
    ax.set(ylabel="Tide (m above MSL)", ylim=(tide.min() - 0.2, tide_level + 0.6), xlabel="Hours from peak")
    ax = axes[1, 0]
    s_hours = np.arange(-half, half + 1)
    for i, w in enumerate(surge):
        k = half - 12 + int(np.nanargmax(w[half - 12:half + 13]))
        ax.plot(s_hours - (k - half), w / w[k], color="0.6", lw=0.8, label="events" if i == 0 else None)
    ax.plot(hours, shape, color=ORANGE, lw=1.8, label="median of the positive part")
    ax.set(ylabel="Surge relative to its maximum (-)", xlabel="Hours from peak", ylim=(-0.2, 1.6))
    ax.legend(frameon=False, fontsize=7, loc="upper left", ncol=2)
    ax = axes[1, 1]
    ax.plot(hours, tide, color=BLUE, lw=0.8, ls="--", label="tide")
    ax.plot(hours, h["amplitude_m"] * shape + negative_m, color=ORANGE, lw=0.8, ls="-.", label="surge")
    ax.plot(hours, h["level"], color=fs.INK, lw=1.6, label="hydrograph")
    ax.axhline(z, color=fs.INK, ls=":", lw=0.8)
    ax.text(half - 1, z + 0.08, f"RP{rp} level, {z:.2f} m", ha="right", va="bottom", fontsize=7)
    ax.set(ylabel="Water level (m above MSL)", xlabel="Hours from peak", ylim=(tide.min() - 0.3, z + 1.9))
    ax.legend(frameon=False, fontsize=7, loc="upper left", ncol=3)
    for a, letter in zip(axes.ravel(), "abcd"):
        fs.style_axes_muted(a)
        fs.panel_letters(a, letter, fontsize=LETTER_PT)
    for a in axes.ravel()[1:]:
        a.set_xlim(-half, half)
        a.set_xticks(np.arange(-72, 73, 24))
    fig.tight_layout()
    path = dest / "fig3_hydrograph_steps.png"
    fs.save_figure(fig, path)
    plt.close(fig)
    _caption(path, f"""A hydrograph is the tide of the station's own extremes plus the typical shape of its surges, scaled to
        the return level; example: RP{rp} at {name}. (a) Annual maxima of GTSM-ERA5 surge plus FES tide, 1950-2024,
        against their empirical return period; the grey band is half to twice the target RP and the orange squares are
        the {len(sel)} events in it. (b) FES tide around the high water closest to the median tide at the peaks of these
        events (dashed line). (c) Smoothed surge of these events (grey), each centred on and divided by its maximum, and
        the median of their positive parts (orange). (d) Hydrograph (black) = tide (blue dashed) + surge (orange
        dash-dotted: positive part scaled, negative part as observed); dotted
        line: the RP{rp} level. Levels in m above local mean sea level (MSL).""")


def hydrograph_test(product: Path, args, dest: Path) -> None:
    x = pd.read_parquet(args.scores)
    x = x[x.variant == args.variant].copy()
    sites = pd.read_csv(args.sites, index_col=0).gesla_harm__spring_range_m
    hg = pd.read_parquet(args.coast_hg_scores)
    hg = hg[(hg.variant == "coast_hg") & hg.file_name.isin(x.file_name)].copy()
    for d in (x, hg):
        d["range_class"] = pd.cut(d.file_name.map(sites), RANGE_BINS, labels=[s[0] for s in RANGE_STYLES])
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 75 * MM), sharey=True)
    pos = np.arange(len(TEST_RPS))
    passed = np.ones((len(RANGE_STYLES), len(TEST_RPS)), bool)
    for ax, letter, (col, label) in zip(axes, "abc", (("t025_hr", "Time above 75% of peak"),
                                                      ("t05_hr", "Time above 50% of peak"),
                                                      ("nb24", "Next day's high water"))):
        ax.axhspan(-100 * TOLERANCE, 100 * TOLERANCE, color=fs.GRID, lw=0, zorder=0)
        ax.axhline(0, color=fs.MUTED, lw=0.8)
        for k, (rc, color, marker, ls) in enumerate(RANGE_STYLES):
            grp = x[x.range_class == rc].groupby("rp")
            r = (grp[col].median() / grp[f"gauge_{col}"].median()).reindex(TEST_RPS).to_numpy() - 1
            passed[k] &= np.abs(r) <= TOLERANCE
            ax.plot(pos, 100 * r, color=color, marker=marker, ls=ls, ms=4, label=rc)
            c = hg[hg.range_class == rc]
            ax.plot(4.55, 100 * (c[col].median() / c[f"gauge_{col}"].median() - 1), color=color, marker=marker, ms=4.5,
                    mfc="white", ls="none", clip_on=False)
        ax.set_xticks(pos, TEST_RPS)
        ax.set(xlabel="Return period (years)", xlim=(-0.3, 4.8))
        fs.style_axes_muted(ax)
        fs.panel_letters(ax, letter, fontsize=LETTER_PT, label=label)
    axes[0].set_ylabel("Deviation from the gauges (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=fs.INK, marker="o", mfc="white", ls="none", ms=4.5))
    labels.append("COAST-HG (RP100)")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.legend(handles, labels, frameon=False, ncol=5, fontsize=7, loc="lower center", title="Spring tidal range",
               title_fontsize=7)
    path = dest / "fig4_hydrograph_test.png"
    fs.save_figure(fig, path)
    plt.close(fig)
    _caption(path, f"""The hydrographs match the gauges within 15% in {passed.sum()} of {passed.size} cases; the misses are
        on coasts with a spring tidal range below 2 m. Deviation of the median over the gauges of a class from the
        median of their own events, for {x.file_name.nunique()} GESLA-4 gauges. Colour, marker and line style: spring
        tidal range class; filled markers: generator; open markers, right of RP100: COAST-HG, RP100 only. Grey band: the
        +-15% tolerance. (a) Time above 75% of the peak; (b) time above 50% of the peak; (c) height of the next day's
        high water relative to the peak. Hydrographs regenerated at the gauges' stations with the current method and
        the product's levels.""")


def broken_stations(product: Path, args, dest: Path) -> None:
    lev = pd.read_parquet(product / "levels.parquet")
    bad = lev[lev.level_source == "coast_rp"].sort_values("lon")
    times, series = [], {s: [] for s in bad.index}
    for store in _stores(product):
        st, t, surge = load_series(store)
        position = dict(zip(st.gtsm_index, range(len(st))))
        times.append(pd.DatetimeIndex(t))
        for s in bad.index:
            series[s].append(station_series(surge, position[lev.gtsm_index[s]]))
    time = times[0].append(times[1:])
    hi = 1.05 * max(np.nanmax(np.abs(np.concatenate(v))) for v in series.values())
    fig = plt.figure(figsize=(WIDTH_IN, 190 * MM))
    grid = fig.add_gridspec(6, 3, height_ratios=(2.6, 1, 1, 1, 1, 1), hspace=0.6, wspace=0.12)
    crs = ccrs.UTM(53, southern_hemisphere=True)
    ax = fig.add_subplot(grid[0, :], projection=crs)
    ax.set_extent((132, 143, -9.5, -3.5), ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor=fs.LAND_COLOR, edgecolor="none")
    near = lev[lev.lon.between(130, 145) & lev.lat.between(-12, -1)]
    ax.scatter(near.lon, near.lat, s=4, color="0.35", transform=ccrs.PlateCarree(), label="other stations")
    ax.scatter(bad.lon, bad.lat, s=16, marker="s", color=ORANGE, transform=ccrs.PlateCarree(), label="broken series",
               zorder=3)
    x0, y0 = crs.transform_point(133.0, -9.1, ccrs.PlateCarree())
    ax.plot([x0, x0 + 200_000], [y0, y0], color=fs.INK, lw=1.5)
    ax.text(x0 + 100_000, y0 + 15_000, "200 km", ha="center", va="bottom", fontsize=7)
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
    fs.panel_letters(ax, "a", fontsize=LETTER_PT)
    for k, s in enumerate(bad.index):
        g = np.concatenate(series[s])
        dropped = np.isnan(despike(g)) & np.isfinite(g)
        a = fig.add_subplot(grid[1 + k // 3, k % 3])
        a.plot(time, g, color=BLUE, lw=0.5, rasterized=True)
        a.plot(time[dropped], g[dropped], ls="none", marker="o", ms=2, color=ORANGE, rasterized=True)
        a.set(ylim=(-hi, hi), xlim=(time[0], time[-1]))
        a.xaxis.set_major_locator(mdates.YearLocator(25))
        a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        if k % 3:
            a.set_yticklabels([])
        if k // 3 < 4:
            a.set_xticklabels([])
        if k == 6:
            a.set_ylabel("GTSM-ERA5 surge (m)")
        fs.style_axes_muted(a)
        fs.panel_letters(a, "bcdefghijklmnop"[k], fontsize=7.5,
                         label=f"{bad.lon[s]:.1f}°E, {-bad.lat[s]:.1f}°S: {int(bad.gtsm_jumps[s])} jumps")
    path = dest / "figS1_broken_stations.png"
    fs.save_figure(fig, path)
    plt.close(fig)
    _caption(path, f"""At {len(bad)} stations on the Arafura coast of New Guinea the GTSM-ERA5 surge is numerically broken, so
        COAST-RP levels replace ours there. (a) These stations (orange squares) among the other stations (grey dots);
        UTM zone 53S. (b)-(p) Hourly surge 1950-2024 at each of them; orange dots: hours more than {SPIKE_M:g} m from the
        5-hour running median, which are dropped. Each panel names the position and the number of jumps; a station counts
        as broken with at least {stp.GTSM_QA_JUMPS} of them.""")


FIGURES = {"workflow": workflow, "hydrograph_steps": hydrograph_steps, "hydrograph_test": hydrograph_test,
           "broken_stations": broken_stations}


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--product-dir", type=Path, required=True)
    parser.add_argument("--config", default=str(REPO / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--out-dir", type=Path, default=None, help="default: {paths.figures_root}/input_forcing_qa")
    parser.add_argument("--scores", type=Path, default=None, help="default: <study>/product_checks/gauge_scores.parquet")
    parser.add_argument("--variant", default="production", help="row of --scores that is the production method")
    parser.add_argument("--sites", type=Path, default=None, help="default: <study>/level_sources/analysis/levels_sites.csv")
    parser.add_argument("--coast-hg-scores", type=Path, default=None,
                        help="default: <study>/level_sources/analysis/generator_scores_1950.parquet")
    parser.add_argument("--only", nargs="*", choices=sorted(FIGURES), default=list(FIGURES))
    args = parser.parse_args()
    study = study_dir(args.config)
    args.scores = args.scores or study / "product_checks" / "gauge_scores.parquet"
    args.sites = args.sites or study / "level_sources" / "analysis" / "levels_sites.csv"
    args.coast_hg_scores = args.coast_hg_scores or study / "level_sources" / "analysis" / "generator_scores_1950.parquet"
    if args.out_dir is None:
        args.out_dir = Path(load_config(args.config)["paths"]["figures_root"]) / "input_forcing_qa"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fs.apply_style()
    for name in args.only:
        FIGURES[name](args.product_dir, args, args.out_dir)
        print(f"wrote {name}", flush=True)


if __name__ == "__main__":
    main()
