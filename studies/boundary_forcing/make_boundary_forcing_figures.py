"""Draw the figures of the boundary-forcing input analysis, each with a .txt description.

Reads the tables of the study scripts (INPUT_ANALYSIS.md §10). fig01-fig11: --sources-dir and its
analysis/ folder (default <study>/level_sources). fig12-fig31: the level product (config
boundary_conditions.storm_tide_product_dir) and the study's checks of it in --check-dir (default
<study>/product_checks); fig24 instead reads the boundary_conditions files of both
storm_tide_source runs (COAST-RP_preprocessed.nc, GFM_storm_tide_levels_preprocessed.nc,
MDT_mapped_on_coastal_points.nc) in --processed-dir (default boundary_conditions.station_inputs_dir).
Writes figNN_*.png + figNN_*.txt: the methods-text figures, named by its numbering (figS2_...),
into --out-dir (default {paths.figures_root}/input_forcing_qa), all others into --study-figures-dir
(default <study>/figures). Figures carry no titles; everything a reader needs to decode them is in
the description file.

Usage:
    python studies/boundary_forcing/make_boundary_forcing_figures.py [--only fig01 fig07]
        [--sources-dir <dir>] [--check-dir <dir>] [--processed-dir <dir>] [--out-dir <dir>]
        [--study-figures-dir <dir>]
"""

import argparse
import shutil
import sys
import textwrap
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs  # noqa: E402
import cartopy.feature as cfeature  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.colors import LogNorm, Normalize  # noqa: E402
from sklearn.neighbors import BallTree  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import (  # noqa: E402
    DOUBLE_COLUMN_MM, GRID, INK, LAND_COLOR, MM_PER_INCH, MUTED, apply_style, draw_caption_box, panel_letters,
    save_figure, style_axes_muted,
)
from config_utils import load_config  # noqa: E402
from logs import configure_logging  # noqa: E402
from tide_prediction import VERSION_DIFF_M, VERSION_RATIO, version_flag  # noqa: E402
from regions import ar6_regions  # noqa: E402
from skew_surge import SPIKE_M  # noqa: E402
from study_paths import study_dir  # noqa: E402
from earth import EARTH_RADIUS_KM  # noqa: E402

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
RP_BINS = (0, 2, 5, 10, 20, 50)
RP_SHADES = ("#c6dbef", "#9ecae1", "#6baed6", "#3182bd", "#08306b")
PROFILE_RANGES = ((0, 1), (2, 4))
MIN_REGION_SITES = 5
SURGE_SEARCH_HR = 12
MIN_SURGE_M = 0.1
WINDOW_PLOT_HR = 48
MAP_PROJ = ccrs.EqualEarth()
PC = ccrs.PlateCarree()


def describe(path: Path, text: str) -> None:
    paras = [textwrap.fill(" ".join(p.split()), 100) for p in textwrap.dedent(text).strip().split("\n\n")]
    path.with_suffix(".txt").write_text("\n\n".join(paras) + "\n", encoding="utf-8")


def _rp_label(iv) -> str:
    return f"RP {iv.left:g}-{iv.right:g} y"


def _land(ax) -> None:
    ax.add_feature(cfeature.LAND, facecolor=LAND_COLOR, edgecolor="none", zorder=0)


def _sites(out: Path) -> pd.DataFrame:
    return pd.read_csv(out / "analysis" / "levels_sites.csv", index_col=0)


def fig01_tide_scatter(out: Path, dest: Path) -> None:
    s = _sites(out)
    q = s[s.quality].copy()
    q["fes2014__mhws_m"] = pd.read_csv(out / "analysis" / "atlas_gauges.csv", index_col=0).fes2014__mhws_m
    panels = (("gtsm_harm__mhws_m", "GTSM"), ("fes_gauge__mhws_m", "FES2022"), ("fes2014__mhws_m", "FES2014"))
    hi = float(q[[c for c, _ in panels] + ["gesla_harm__mhws_m"]].max().max()) * 1.05
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    stats = {}
    for ax, letter, (col, label) in zip(axes, "abc", panels):
        ok = q[[col, "gesla_harm__mhws_m"]].dropna()
        ax.plot([0, hi], [0, hi], color=MUTED, linewidth=1)
        ax.scatter(ok.gesla_harm__mhws_m, ok[col], s=9, color=BLUE, alpha=0.6, linewidths=0)
        ratio = (ok[col] / ok.gesla_harm__mhws_m).median()
        mae = (ok[col] - ok.gesla_harm__mhws_m).abs().mean()
        stats[label] = (ratio, mae, len(ok), int((q[col].isna()).sum()))
        draw_caption_box(ax, [f"median ratio {ratio:.2f}", f"MAE {mae:.3f} m", f"n = {len(ok)}"], loc="lower right")
        ax.set(xlim=(0, hi), ylim=(0, hi), xlabel="GESLA MHWS (m)", ylabel=f"{label} MHWS (m)", aspect="equal")
        style_axes_muted(ax)
        panel_letters(ax, letter)
    fig.tight_layout()
    save_figure(fig, dest / "fig01_tide_mhws_scatter.png")
    plt.close(fig)
    missing14 = ", ".join(q.site_name[q.fes2014__mhws_m.isna()])
    missing22 = ", ".join(q.site_name[q.fes_gauge__mhws_m.isna()]) or "none"
    describe(dest / "fig01_tide_mhws_scatter.png", f"""
        Mean high water springs (MHWS, height above local mean sea level) of three tide sources
        against the GESLA tide gauges, at the {len(q)} quality sites of the tide set (harmonic fit
        over >= 3 years explaining >= 50% of the variance, GTSM station within 10 km). Each dot is
        one gauge; the grey line is 1:1. (a) GTSM v3 tide-only run at the paired GTSM station;
        (b) FES2022 atlas at the gauge position; (c) FES2014 atlas at the gauge position. The box
        gives the median of the ratio source / gauge, the mean absolute error (MAE) and the number
        of sites n.

        All sources go through the same chain, so method differences cannot explain what
        remains: GESLA and GTSM series are fitted by least squares with the 34 FES constituents
        (nodal corrections, inferred minor constituents), FES uses its atlas constants, all are
        predicted over the same 18.61-year nodal cycle at 10 min without the seasonal Sa / Ssa
        terms, and MHWS is computed by the same code (src/tide_statistics.py).

        Why n differs between the panels: every quality site has a GTSM station, so (a) has all
        {stats['GTSM'][2]}. FES values are read at the gauge itself and need a valid atlas cell
        within 20 km. FES2022 has no value at {missing22} (sites lost to a since-fixed extraction
        error, filled by rerunning levels_tides.py), FES2014 none at {missing14} (inner harbours
        outside its 1/16 deg ocean mask).

        Reading: GTSM's tide is {(stats['GTSM'][0] - 1) * 100:.0f}% too large in the median, mostly
        from S2 and M2 (fig03). FES2022 matches the gauges best; FES2014 is close but has more
        scatter, which is why FES2022 is the primary tide source and FES2014 only the fallback at
        basin heads (fig04-fig06).
        """)


def fig02_tide_ratio_maps(out: Path, dest: Path) -> None:
    s = _sites(out)
    q = s[s.quality]
    norm = LogNorm(1 / 1.5, 1.5)
    fig = plt.figure(figsize=(10, 10.2))
    sc = None
    for k, (col, letter) in enumerate((("gtsm_harm__mhws_m", "a"), ("fes_gauge__mhws_m", "b"))):
        ax = fig.add_axes([0.02, 0.54 - k * 0.465, 0.96, 0.42], projection=MAP_PROJ)
        ax.set_global()
        _land(ax)
        r = (q[col] / q.gesla_harm__mhws_m).dropna()
        r = r.iloc[np.argsort(np.abs(np.log(r.to_numpy())))]
        sc = ax.scatter(q.loc[r.index, "lon"], q.loc[r.index, "lat"], c=r, s=12, cmap="RdBu_r", norm=norm,
                        linewidths=0.2, edgecolors="white", transform=PC, zorder=2)
        ax.spines["geo"].set_edgecolor(MUTED)
        panel_letters(ax, letter)
    cax = fig.add_axes([0.25, 0.055, 0.5, 0.018])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="both")
    cb.ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    cb.set_ticks([1 / 1.5, 0.8, 1.0, 1.25, 1.5], labels=["0.67", "0.8", "1", "1.25", "1.5"])
    cb.set_label("MHWS ratio, source / GESLA")
    save_figure(fig, dest / "fig02_tide_mhws_ratio_maps.png")
    plt.close(fig)
    describe(dest / "fig02_tide_mhws_ratio_maps.png", """
        The MHWS ratios of fig01 as maps (Equal Earth projection; land in grey). Each dot is one
        quality tide gauge; its colour is the ratio of the source's MHWS to the gauge's MHWS on a
        logarithmic scale centred on 1: red = source too large, blue = too small, white = equal.
        Ratios beyond 0.67 or 1.5 take the end colours. Dots closest to 1 are drawn first so that
        departures stay visible where gauges cluster. (a) GTSM v3 tide; (b) FES2022.

        Reading: GTSM is too large almost everywhere (Africa and the Mediterranean ~20%, NW
        Europe ~10%) and too small on the North American Atlantic and Gulf coast. FES2022 is
        close to 1 nearly everywhere; its remaining departures sit in estuaries, fjords and narrow
        entrances (upper St Lawrence, Long Island Sound, the Salish Sea, Port Phillip entrance,
        Juneau). FES2022 read at the GTSM station instead of the gauge gives the same values (MAE
        0.01 m), so the GTSM pattern is a model bias, not a location effect.
        """)


def fig03_constituents(out: Path, dest: Path) -> None:
    c = pd.read_csv(out / "analysis" / "levels_constituent_ratios.csv")
    order = ["m2", "s2", "n2", "k1", "o1", "m4", "ms4"]
    series = (("gtsm_harm vs gesla_harm", "GTSM", BLUE, -0.12), ("fes_gauge vs gesla_harm", "FES2022", ORANGE, 0.12))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(order))
    for comp, label, color, dx in series:
        t = c[c.comparison == comp].set_index("constituent").reindex(order)
        ax.vlines(x + dx, t.p25, t.p75, color=color, linewidth=2.2, alpha=0.6)
        ax.scatter(x + dx, t.median_ratio, color=color, s=34, zorder=3, label=label)
    ax.axhline(1, color=MUTED, linewidth=1)
    ax.set_xticks(x, [k.upper() for k in order])
    ax.set(ylabel="amplitude ratio, source / GESLA")
    ax.legend(frameon=False, loc="upper left")
    style_axes_muted(ax)
    fig.tight_layout()
    save_figure(fig, dest / "fig03_tide_constituent_ratios.png")
    plt.close(fig)
    n = c[c.comparison == "gtsm_harm vs gesla_harm"].set_index("constituent").n
    describe(dest / "fig03_tide_constituent_ratios.png", f"""
        Amplitude of the main tidal constituents relative to the gauge, at the quality tide
        gauges. For each constituent the dot is the median over sites of source amplitude / gauge
        amplitude and the bar the interquartile range; blue = GTSM v3 tide (harmonic fit of the
        tide-only run at the paired station), orange = FES2022 at the gauge. Only sites where the
        gauge amplitude of that constituent exceeds 2 cm enter (n per constituent from
        {n.min()} to {n.max()}), because ratios of near-zero amplitudes are noise.

        M2, S2, N2: semidiurnal; K1, O1: diurnal; M4, MS4: shallow-water overtides.

        Reading: GTSM's S2 is about 20% and M2 about 6% too large, against 0.99-1.00 for FES2022.
        The spring range is roughly M2 + S2, so this is the source of GTSM's MHWS excess in fig01.
        The likely cause is GTSM v3's uncalibrated bathymetry and bottom friction (Wang et al.,
        2022).
        """)


def _profiles(out: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    ev = pd.read_parquet(out / "events.parquet").reset_index(drop=True)
    prof = np.load(out / "event_profiles.npz")
    sites = _sites(out)
    ev["spring_range_m"] = ev.file_name.map(sites.gesla_harm__spring_range_m)
    ev["rp_class"] = pd.cut(ev.rp_empirical_yr, RP_BINS)
    keep = ev.file_name.map(sites.quality).fillna(False).astype(bool).to_numpy()
    return ev[keep].reset_index(drop=True), prof["profiles"][keep], prof["surge_m"][keep], prof["offset_hr"]


def fig08_profiles_by_rp(out: Path, dest: Path) -> None:
    ev, prof, _, offset = _profiles(out)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharex=True, sharey=True)
    counts = {}
    for i, src in enumerate(("gesla", "gtsm")):
        for j, (lo, hi) in enumerate(PROFILE_RANGES):
            ax = axes[i, j]
            in_range = ev.spring_range_m.between(lo, hi, inclusive="right")
            for rp, color in zip(ev.rp_class.cat.categories, RP_SHADES):
                sel = ((ev.source == src) & in_range & (ev.rp_class == rp)).to_numpy()
                ax.plot(offset, np.nanmedian(prof[sel], axis=0), color=color, linewidth=1.6, label=_rp_label(rp))
                counts[(src, lo, rp.right)] = int(sel.sum())
            hg = ((ev.source == "coast_hg_spring") & in_range).to_numpy()
            ax.plot(offset, np.nanmedian(prof[hg], axis=0), color=GREEN, linewidth=1.4, linestyle="--",
                    label="COAST-HG spring, RP100")
            counts[("coast_hg", lo)] = int(hg.sum())
            ax.axhline(0, color=MUTED, linewidth=0.8)
            ax.set(xlim=(-WINDOW_PLOT_HR, WINDOW_PLOT_HR), ylim=(-1.0, 1.05))
            if i == 1:
                ax.set_xlabel("hours from peak")
            if j == 0:
                ax.set_ylabel("water level / peak")
            style_axes_muted(ax)
            panel_letters(ax, "abcd"[2 * i + j])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_figure(fig, dest / "fig08_profiles_by_rp.png")
    plt.close(fig)
    n_gesla = "; ".join(f"{_rp_label(rp)}: {counts[('gesla', 0, rp.right)]} / {counts[('gesla', 2, rp.right)]}"
                        for rp in ev.rp_class.cat.categories)
    describe(dest / "fig08_profiles_by_rp.png", f"""
        Median storm-tide profile of the annual maxima, by empirical return period (RP), at the
        quality tide gauges. Every event is cut out of the record with +-72 h around its peak
        (+-48 h shown), expressed relative to local mean sea level (horizontal line at 0) and
        divided by its peak, so each event starts at 1 at hour 0. Each line is the median over
        all events of a class at every hour. Rows: (a, b) GESLA gauge records, (c, d) GTSM
        (surge + harmonic tide) at the paired station, 1979-2024. Columns: gauges with a spring
        tidal range of 0-1 m (a, c) and 2-4 m (b, d). Blue shades: RP classes from light (RP 0-2
        y) to dark (RP 20-50 y). Dashed green: the COAST-HG spring-tide RP100 hydrograph at the
        paired stations ({counts[('coast_hg', 0)]} / {counts[('coast_hg', 2)]} sites), the shape
        the pipeline uses for every RP.

        Empirical RP: each event's rank among its site's annual maxima, RP = (n + 1) / rank with n
        the number of complete years. With 30-46 years of record the largest RP is about 45, so
        the top class holds RP 20-~45 events. GESLA events per class (0-1 m / 2-4 m range):
        {n_gesla}.

        Why the curves look so smooth and aligned: the peak sits at hour 0 and equals 1 by
        construction, the median over hundreds to thousands of events removes the individual
        noise, and the semidiurnal tide (period 12.42 h) puts the neighbouring high waters of
        nearly every event at the same hours. The event-to-event spread around these medians is
        considerable but not drawn.

        Reading: rarer events are more surge-dominated, so their neighbouring high waters are
        lower relative to the peak, most clearly in the microtidal class (a, c), where the
        next-day high water falls from about 0.8 to 0.55 of the peak. On microtidal coasts
        COAST-HG's next-day high water lies within the observed range, but between the high
        waters it drains to about -0.3 of the peak where observed events stay near mean sea
        level. On meso- and macrotidal coasts (b, d) COAST-HG's neighbouring high waters are
        lower than every observed class. Both mean a shorter time near the peak, i.e. a shorter T.
        Test 7 (fig09) traces the meso- and macrotidal
        deficit to COAST-HG's tide window, not to its surge.
        """)


def _recentre(s: np.ndarray, k: int) -> np.ndarray:
    """Shift s so that index k lands in the centre; vacated ends are NaN."""
    out = np.full(len(s), np.nan)
    shift = len(s) // 2 - k
    if shift >= 0:
        out[shift:] = s[:len(s) - shift]
    else:
        out[:shift] = s[-shift:]
    return out


def _dur_half(shifted: np.ndarray) -> int:
    above = np.where(np.isfinite(shifted), shifted, -np.inf) >= 0.5
    a = b = len(shifted) // 2
    while a > 0 and above[a - 1]:
        a -= 1
    while b < len(above) - 1 and above[b + 1]:
        b += 1
    return b - a + 1


def fig09_surge_by_rp(out: Path, dest: Path) -> None:
    ev, _, surge, offset = _profiles(out)
    parts_file = out / "analysis" / "coast_hg_parts.npz"
    centre = len(offset) // 2
    rows, shapes = [], []
    for i in np.flatnonzero(ev.source.isin(["gesla", "gtsm"]).to_numpy()):
        s = surge[i].astype(float)
        seg = s[centre - SURGE_SEARCH_HR:centre + SURGE_SEARCH_HR + 1]
        if not np.isfinite(seg).any():
            continue
        k = centre - SURGE_SEARCH_HR + int(np.nanargmax(seg))
        smax = s[k]
        if smax < MIN_SURGE_M:
            continue
        shifted = _recentre(s / smax, k)
        rows.append({"source": ev.source[i], "rp_class": ev.rp_class[i], "dur50": _dur_half(shifted)})
        shapes.append(shifted)
    t = pd.DataFrame(rows)
    shapes = np.vstack(shapes)
    hg = None
    if parts_file.exists():
        p = np.load(parts_file)
        q = set(_sites(out).index[_sites(out).quality])
        sel = np.array([f in q for f in p["file_name"]])
        hs = p["spring_surge"][sel].astype(float)
        hg_shapes, hg_dur = [], []
        for s in hs:
            k = int(np.argmax(s))
            shifted = _recentre(s / s[k], k)
            hg_shapes.append(shifted)
            hg_dur.append(_dur_half(shifted))
        hg = (np.nanmedian(np.vstack(hg_shapes), axis=0), float(np.median(hg_dur)), len(hs))
    fig = plt.figure(figsize=(14, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=(1, 1, 0.9))
    cats = ev.rp_class.cat.categories
    for j, src in enumerate(("gesla", "gtsm")):
        ax = fig.add_subplot(gs[0, j])
        for rp, color in zip(cats, RP_SHADES):
            sel = ((t.source == src) & (t.rp_class == rp)).to_numpy()
            ax.plot(offset, np.nanmedian(shapes[sel], axis=0), color=color, linewidth=1.6, label=_rp_label(rp))
        if hg is not None:
            ax.plot(offset, hg[0], color=GREEN, linestyle="--", linewidth=1.4, label="COAST-HG spring, RP100")
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.axhline(0.5, color=GRID, linewidth=0.8, linestyle=":")
        ax.set(xlim=(-WINDOW_PLOT_HR, WINDOW_PLOT_HR), ylim=(-0.4, 1.05), xlabel="hours from surge maximum")
        if j == 0:
            ax.set_ylabel("surge / surge maximum")
        style_axes_muted(ax)
        panel_letters(ax, "ab"[j])
    ax = fig.add_subplot(gs[0, 2])
    pos, data, colors = [], [], []
    for k, rp in enumerate(cats):
        for d, (src, color) in enumerate((("gesla", INK), ("gtsm", BLUE))):
            pos.append(k + (d - 0.5) * 0.32)
            data.append(t.dur50[(t.source == src) & (t.rp_class == rp)])
            colors.append(color)
    bp = ax.boxplot(data, positions=pos, widths=0.26, showfliers=False, patch_artist=True)
    for patch, color in zip(bp["boxes"], colors):
        patch.set(facecolor="white", edgecolor=color)
    for key in ("whiskers", "caps", "medians"):
        for line, color in zip(bp[key], np.repeat(colors, 2) if key != "medians" else colors):
            line.set_color(color)
    if hg is not None:
        ax.axhline(hg[1], color=GREEN, linestyle="--", linewidth=1.4)
    ax.set_xticks(range(len(cats)), [f"{iv.left:g}-{iv.right:g}" for iv in cats])
    ax.set(xlabel="empirical RP (y)", ylabel="surge duration above half its maximum (h)")
    style_axes_muted(ax)
    panel_letters(ax, "c")
    handles, labels = fig.axes[0].get_legend_handles_labels()
    handles += [plt.Line2D([], [], color=INK), plt.Line2D([], [], color=BLUE)]
    labels += ["GESLA (c)", "GTSM (c)"]
    fig.legend(handles, labels, loc="lower center", ncol=8, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save_figure(fig, dest / "fig09_surge_by_rp.png")
    plt.close(fig)
    med = t.groupby(["source", "rp_class"], observed=True).dur50.median().unstack()
    n = t.groupby(["source", "rp_class"], observed=True).size().unstack()
    hg_text = (f"Dashed green: the surge part of COAST-HG's spring-tide RP100 hydrograph at {hg[2]} "
               f"paired stations, separated from its tide in test 7 (coast_hg_decompose.py); "
               f"median duration {hg[1]:.0f} h." if hg is not None else "COAST-HG: not yet separated.")
    describe(dest / "fig09_surge_by_rp.png", f"""
        Surge-only hydrographs of the annual maxima by empirical return period, at the quality
        tide gauges. The surge is the water level minus the astronomical tide: for GESLA the
        record minus the site's harmonic tide prediction (the non-tidal residual), for GTSM the
        ERA5-forced surge series at the paired station. For each annual maximum the largest
        surge within +-{SURGE_SEARCH_HR} h of the water-level peak is taken (the storm that made
        the annual maximum), the series is shifted so that this surge maximum sits at hour 0 and
        divided by it. Events with a surge maximum below {MIN_SURGE_M} m are left out (pure
        spring-tide maxima). (a) GESLA and (b) GTSM: median normalised surge per RP class (blue
        shades as in fig08); the dotted line marks half the maximum. (c) The duration the surge
        stays above half its maximum, per event: boxes = interquartile range, line = median,
        whiskers = 1.5 x IQR; black GESLA, blue GTSM. {hg_text}

        Median duration above half the maximum (h), GESLA by RP class: {', '.join(f'{v:.0f}' for v in med.loc['gesla'])};
        GTSM: {', '.join(f'{v:.0f}' for v in med.loc['gtsm'])}. Events per class, GESLA:
        {', '.join(str(int(v)) for v in n.loc['gesla'])}; GTSM: {', '.join(str(int(v)) for v in n.loc['gtsm'])}.

        On macrotidal coasts the non-tidal residual carries tide-surge interaction (oscillations
        at tidal periods), which makes the GESLA surges look shorter and noisier than the GTSM
        surges; GTSM's surge comes from a tide + surge run minus a tide-only run and has the same
        effect in weaker form. The bumps at about +-12 and +-24 h in (a) and (b) are this residual
        tide, not separate surges.

        Reading: the surge itself hardly changes with return period. Its core (above half the
        maximum) lasts about the same in every class, and COAST-HG's surge core matches it. What
        differs is the tail: observed surges still hold 0.2-0.35 of their maximum 30-48 h from the
        peak (set-up that outlasts the storm, and successive storms), whereas COAST-HG's surge is
        back to zero by about +-35 h. That tail is small next to the tide on meso- and macrotidal
        coasts. Test 7 shows where COAST-HG's low neighbouring high waters (fig08) come from: on
        coasts with a spring range above 1 m the surge parts of the next-day high water agree
        (0.03-0.12 of the peak for COAST-HG and gauges), but the tide parts do not (0.59-0.70 for
        COAST-HG against 0.66-0.83 at the gauges), because observed extremes coincide with tides of
        1.18-1.28 x MHWS while COAST-HG's tide window reaches 1.03-1.07 x MHWS and the rest of the
        RP100 level is assigned to the surge. Data: coast_hg_vs_events.csv.
        """)


CONTINENT_ORDER = ("NORTH-AMERICA", "CENTRAL-AMERICA", "SOUTH-AMERICA", "EUROPE", "EUROPE-AFRICA", "AFRICA",
                   "ASIA", "OCEANIA", "POLAR", "ATLANTIC", "INDIAN", "PACIFIC", "ARCTIC", "SOUTHERN")
RP_COLORS = {10: BLUE, 100: ORANGE}
GROUP_LABELS = {"EUROPE-AFRICA": "Mediterranean", "OTHER": "", "INDIAN": "Indian Ocean",
                "PACIFIC": "Pacific Ocean", "ATLANTIC": "Atlantic Ocean", "ARCTIC": "Arctic Ocean",
                "SOUTHERN": "Southern Ocean"}


def fig07_coast_rp_regions(out: Path, dest: Path) -> None:
    e = pd.read_parquet(out / "extremes.parquet")
    e = e[e.source == "gesla"].set_index("file_name")
    sets = pd.read_csv(out / "analysis" / "site_sets.csv", index_col=0)
    keep = sets.index[sets.extremes].intersection(e.index)
    d = pd.DataFrame({rp: e.loc[keep, f"coast_rp_rp{rp}_m"] - e.loc[keep, f"rp{rp}_m"] for rp in (10, 100)}).dropna()
    reg = ar6_regions(sets.loc[d.index, "lon"].to_numpy(), sets.loc[d.index, "lat"].to_numpy())
    reg.index = d.index
    name = (reg.region_name.str.replace("Equatorial.", "Equatorial ", regex=False)
            .str.replace(".", ". ", regex=False).str.replace("-", " "))
    counts = name.value_counts()
    small = set(counts.index[counts < MIN_REGION_SITES])
    d["label"] = np.where(name.isin(small), f"other ({len(small)} regions)", name)
    d["continent"] = np.where(name.isin(small), "OTHER", reg.continent)
    pooled = ", ".join(f"{r} ({counts[r]})" for r in sorted(small))

    def stats(g: pd.DataFrame) -> dict:
        return {"n": len(g), **{f"{q}_{rp}": g[rp].quantile(v) for rp in (10, 100)
                                for q, v in (("p25", 0.25), ("med", 0.5), ("p75", 0.75))}}

    rows = [("all sites", "", stats(d))]
    for cont in (*CONTINENT_ORDER, "OTHER"):
        g = d[d.continent == cont]
        for label in sorted(g.label.unique()):
            rows.append((label, cont, stats(g[g.label == label])))
    st = pd.DataFrame([r[2] for r in rows], index=[r[0] for r in rows])
    st["continent"] = [r[1] for r in rows]
    y, ticks, labels, heads, ypos = [], [], [], [], 0.0
    for k, (label, cont) in enumerate(zip(st.index, st.continent)):
        if k > 0 and cont != st.continent.iloc[k - 1]:
            ypos += 0.3
            head = GROUP_LABELS.get(cont, cont.title().replace("-", " "))
            if head and list(st.index[st.continent == cont]) != [head]:
                ticks.append(ypos)
                labels.append(head)
                heads.append(ypos)
                ypos += 1
        y.append(ypos)
        ticks.append(ypos)
        labels.append(label)
        ypos += 1
    y = np.array(y)
    lo = float(st[["p25_10", "p25_100"]].min().min())
    hi = float(st[["p75_10", "p75_100"]].max().max())
    pad = 0.06 * (hi - lo)
    fig = plt.figure(figsize=(9.2, 0.25 * ypos + 1.4))
    gs = fig.add_gridspec(1, 2, width_ratios=(1, 0.3), wspace=0.12)
    ax = fig.add_subplot(gs[0, 0])
    for rp, dy in ((10, -0.17), (100, 0.17)):
        ax.hlines(y + dy, st[f"p25_{rp}"], st[f"p75_{rp}"], color=RP_COLORS[rp], linewidth=2, alpha=0.5)
        ax.scatter(st[f"med_{rp}"], y + dy, color=RP_COLORS[rp], s=20, zorder=3, label=f"RP{rp}")
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(ticks, labels, fontsize=8)
    for tick, label in zip(ax.get_yticklabels(), labels):
        if ticks[labels.index(label)] in heads:
            tick.set_fontweight("bold")
    ax.set(xlim=(lo - pad, hi + pad), ylim=(ypos - 0.4, -0.6), xlabel="COAST-RP - gauge GEV (m)")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    style_axes_muted(ax)
    panel_letters(ax, "a")
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax)
    ax2.barh(y, st.n, color=MUTED, height=0.6)
    ax2.set(xlabel="sites", xscale="log", xlim=(1, st.n.max() * 1.3))
    plt.setp(ax2.get_yticklabels(), visible=False)
    style_axes_muted(ax2)
    panel_letters(ax2, "b")
    fig.subplots_adjust(left=0.2, right=0.98, bottom=0.65 / (0.25 * ypos + 1.4), top=1 - 0.45 / (0.25 * ypos + 1.4))
    save_figure(fig, dest / "fig07_coast_rp_vs_gauges.png")
    plt.close(fig)
    st.drop(columns="continent").round(3).to_csv(dest / "fig07_coast_rp_vs_gauges_data.csv")
    describe(dest / "fig07_coast_rp_vs_gauges.png", f"""
        COAST-RP storm-tide return levels against the tide gauges, by IPCC AR6 reference region
        (Iturbide et al., 2020). Both sides are total still-water levels (tide plus surge) relative
        to local mean sea level: COAST-RP at the paired GTSM station, and a GEV fit to the gauge's
        annual maxima. Sites: the record-based extremes set ({len(d)} GESLA sites with >= 20
        complete years since 1979 and a GTSM station within 10 km, whatever their tide).

        (a) COAST-RP minus gauge per region: dot = median over the region's sites, bar =
        interquartile range; blue = RP10, orange = RP100. Negative = COAST-RP too low. (b) Number of
        sites per region (log scale). The top row pools all sites.

        Order: regions are grouped by their AR6 continent in a fixed geographic order (North,
        Central and South America, Europe, the Mediterranean, Africa, Asia, Oceania, the polar land
        regions, then the ocean regions of remote islands: Atlantic, Indian, Pacific, Arctic,
        Southern), alphabetically within each group; the bold rows name the groups. Each gauge
        takes the nearest AR6 land region within 200 km, otherwise the AR6 ocean region containing
        it. The {len(small)} regions with fewer than {MIN_REGION_SITES} sites are pooled in the last
        row: {pooled}. The numbers are in fig07_coast_rp_vs_gauges_data.csv.

        Reading: overall COAST-RP is {st.loc['all sites', 'med_10']:+.2f} m (RP10) and
        {st.loc['all sites', 'med_100']:+.2f} m (RP100) relative to the gauges. That near-zero
        median hides two offsetting errors: GTSM's tide is too large (fig01) and its surge too low,
        so with the tide excess removed COAST-RP is about 0.11-0.12 m too low. COAST-RP is lowest in
        tropical-cyclone regions (eastern North America, East Asia, the Caribbean, the Pacific),
        where 30-40-year gauge records also under-sample cyclones, and too high in West and Central
        Europe, where GTSM's tide excess dominates.
        """)


def _nodes(out: Path) -> pd.DataFrame:
    n = pd.read_parquet(out / "analysis" / "atlas_node_mhws.parquet")
    n = n.dropna(subset=["fes2022_mhws_m", "fes2014_mhws_m"]).reset_index(drop=True)
    n["replaced"] = version_flag(n.fes2022_mhws_m, n.fes2014_mhws_m)
    return n


def fig04_fes_versions(out: Path, dest: Path) -> None:
    n = _nodes(out)
    r = n.fes2022_mhws_m / n.fes2014_mhws_m
    order = np.argsort(np.abs(np.log(r.clip(lower=1e-3).to_numpy())))
    fig = plt.figure(figsize=(15, 6.2))
    ax = fig.add_axes([0.01, 0.2, 0.6, 0.76], projection=MAP_PROJ)
    ax.set_global()
    _land(ax)
    sc = ax.scatter(n.node_lon[order], n.node_lat[order], c=r[order], s=3, cmap="RdBu_r", norm=LogNorm(1 / 3, 3),
                    linewidths=0, transform=PC, zorder=2)
    ax.spines["geo"].set_edgecolor(MUTED)
    panel_letters(ax, "a")
    cax = fig.add_axes([0.13, 0.12, 0.36, 0.025])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="both")
    cb.ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    cb.set_ticks([1 / 3, 0.5, 1, 2, 3], labels=["0.33", "0.5", "1", "2", "3"])
    cb.set_label("MHWS ratio, FES2022 / FES2014")
    ax = fig.add_axes([0.68, 0.12, 0.3, 0.84])
    hi = float(n[["fes2022_mhws_m", "fes2014_mhws_m"]].max().max()) * 1.03
    kept = n[~n.replaced]
    ax.scatter(kept.fes2014_mhws_m, kept.fes2022_mhws_m, s=3, color=MUTED, alpha=0.5, linewidths=0, label="kept")
    rep = n[n.replaced]
    ax.scatter(rep.fes2014_mhws_m, rep.fes2022_mhws_m, s=14, marker="x", color="#e34948", linewidths=0.8,
               label="replaced by FES2014")
    x = np.linspace(0, hi, 300)
    ax.plot([0, hi], [0, hi], color=INK, linewidth=0.8)
    ax.plot(x, np.maximum(VERSION_RATIO * x, x + VERSION_DIFF_M), color=INK, linewidth=1, linestyle="--")
    ax.set(xlim=(0, hi), ylim=(0, hi), xlabel="FES2014 MHWS (m)", ylabel="FES2022 MHWS (m)", aspect="equal")
    ax.legend(frameon=False, loc="upper left", markerscale=1.5)
    style_axes_muted(ax)
    panel_letters(ax, "b")
    save_figure(fig, dest / "fig04_fes2022_vs_fes2014.png")
    plt.close(fig)
    describe(dest / "fig04_fes2022_vs_fes2014.png", f"""
        FES2022 against FES2014 at the {len(n):,} FES boundary nodes of the test tiles (the atlas
        grid nodes that seed the tiles' boundary cells). At every node both atlases are predicted
        over the same 18.61-year nodal cycle at 10 min and reduced to MHWS (mean high water springs,
        height above local mean sea level) exactly as at the tide gauges (fig01).

        (a) Map (Equal Earth; land grey) of the ratio MHWS_FES2022 / MHWS_FES2014 per node on a
        logarithmic scale centred on 1: red = FES2022 higher, blue = FES2014 higher; beyond 1/3
        and 3 the end colours. Nodes closest to 1 are drawn first. (b) The same nodes as a scatter,
        FES2014 on x, FES2022 on y; thin line 1:1. Dashed line: the boundary of the version rule.
        A node above it, i.e. with MHWS_FES2022 > {VERSION_RATIO} x MHWS_FES2014 and
        MHWS_FES2022 - MHWS_FES2014 > {VERSION_DIFF_M} m, takes FES2014 instead of FES2022 (red
        crosses, {int(n.replaced.sum()):,} nodes = {n.replaced.mean():.1%}); grey dots keep FES2022.
        How R = {VERSION_RATIO} and D = {VERSION_DIFF_M} m were chosen is shown in fig06.

        Reading: at almost all nodes the two FES versions agree (ratio within 0.9-1.1). The
        outliers where FES2022 is far higher are a few basin and fjord heads (fig05). The ratio
        alone also flags microtidal coasts where both MHWS are a few centimetres; the minimum
        difference D keeps those on FES2022.
        """)


FIG05_BASINS = {"Minas Basin / Cobequid Bay": (-65.2, -63.2, 44.9, 45.6),
                "Strait of Magellan / Bahia Lomas": (-71.5, -68.0, -53.6, -52.0),
                "Upper Gulf of California": (-115.3, -113.0, 30.3, 32.2),
                "Glacier Bay / Lynn Canal": (-137.2, -134.2, 58.2, 59.6)}
BASIN_PAD = 0.08
CLUSTER_EPS_DEG = 0.1  # about three FES2022 grid cells
RING_PAD_DEG = 0.03


def _replaced_clusters(lon: np.ndarray, lat: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    from sklearn.cluster import DBSCAN

    if not len(lon):
        return []
    labels = DBSCAN(eps=CLUSTER_EPS_DEG, min_samples=1).fit_predict(np.column_stack([lon, lat]))
    return [(lon[labels == k], lat[labels == k]) for k in np.unique(labels)]


PAGE_IN = (16.0, 10.0)
GAP_IN, PAIR_GAP_IN, ROW_GAP_IN, TOP_IN, CBAR_IN, SIDE_IN = 0.45, 0.32, 0.5, 0.35, 0.95, 0.25


def _row_height(row: list[tuple[int, bool]], aspects: list[float], width: float) -> float:
    """Box height that makes a row of basin pairs exactly `width` wide (side pairs: 2 maps across)."""
    side = [aspects[k] for k, s in row if s]
    stacked = [aspects[k] for k, s in row if not s]
    free = width - GAP_IN * (len(row) - 1) - PAIR_GAP_IN * len(side) + PAIR_GAP_IN * sum(stacked) / 2
    return free / (2 * sum(side) + sum(stacked) / 2)


def _basin_layout(aspects: list[float]) -> list[list[tuple[int, bool]]]:
    """Rows of (basin, side_by_side) that make the smallest map largest on PAGE_IN."""
    import itertools

    def score(rows):
        width = PAGE_IN[0] - 2 * SIDE_IN
        heights, maps = [], []
        for row in rows:
            h = _row_height(row, aspects, width)
            heights.append(h)
            maps += [(h if side else (h - PAIR_GAP_IN) / 2) for _, side in row]
        free = PAGE_IN[1] - TOP_IN - CBAR_IN - ROW_GAP_IN * (len(rows) - 1)
        scale = min(1.0, free / sum(heights))
        return min(m * scale * (m * scale * aspects[k]) for m, (k, _) in zip(maps, (b for r in rows for b in r)))

    best, best_rows = -1.0, None
    n = len(aspects)
    for order in itertools.permutations(range(n)):
        for sides in itertools.product((False, True), repeat=n):
            boxes = list(zip(order, sides))
            for split in range(1, n + 1):
                rows = [boxes[:split], boxes[split:]] if split < n else [boxes]
                value = score(rows)
                if value > best:
                    best, best_rows = value, rows
    return best_rows


def fig05_basin_heads(out: Path, dest: Path) -> None:
    import cartopy.io.shapereader as shpreader
    import geopandas as gpd
    from matplotlib.patches import Ellipse
    from shapely.geometry import box

    n = _nodes(out)
    g = pd.read_csv(out / "analysis" / "atlas_gauges.csv", index_col=0)
    land = gpd.read_file(shpreader.natural_earth("50m", "physical", "land"))
    basins = []
    for name, (x0, x1, y0, y1) in FIG05_BASINS.items():
        b = n[n.node_lon.between(x0, x1) & n.node_lat.between(y0, y1)]
        gb = g[g.lon.between(x0, x1) & g.lat.between(y0, y1)]
        lons, lats = np.concatenate([b.node_lon, gb.lon]), np.concatenate([b.node_lat, gb.lat])
        px, py = max(BASIN_PAD * np.ptp(lons), 0.05), max(BASIN_PAD * np.ptp(lats), 0.05)
        ext = (lons.min() - px, lons.max() + px, lats.min() - py, lats.max() + py)
        stretch = 1 / np.cos(np.radians(np.mean(ext[2:])))
        basins.append({"name": name, "b": b, "gb": gb, "ext": ext, "stretch": stretch,
                       "aspect": (ext[1] - ext[0]) / ((ext[3] - ext[2]) * stretch)})
    rows = _basin_layout([d["aspect"] for d in basins])
    width = PAGE_IN[0] - 2 * SIDE_IN
    heights = [_row_height(row, [d["aspect"] for d in basins], width) for row in rows]
    free = PAGE_IN[1] - TOP_IN - CBAR_IN - ROW_GAP_IN * (len(rows) - 1)
    scale = min(1.0, free / sum(heights))
    heights = [h * scale for h in heights]
    fig_w, fig_h = PAGE_IN[0], TOP_IN + sum(heights) + ROW_GAP_IN * (len(rows) - 1) + CBAR_IN
    vmax = float(max(np.nanmax(d["b"][["fes2022_mhws_m", "fes2014_mhws_m"]].to_numpy()) for d in basins))
    norm = Normalize(0, vmax)
    fig = plt.figure(figsize=(fig_w, fig_h))
    y_top = fig_h - TOP_IN
    summary, sc, position = [], None, 0
    for row, h in zip(rows, heights):
        row_w = sum((basins[k]["aspect"] * 2 * h + PAIR_GAP_IN if side else basins[k]["aspect"] * (h - PAIR_GAP_IN) / 2)
                    for k, side in row) + GAP_IN * (len(row) - 1)
        x = (fig_w - row_w) / 2
        for k, side in row:
            d = basins[k]
            letter = "abcd"[position]
            position += 1
            map_h = h if side else (h - PAIR_GAP_IN) / 2
            map_w = d["aspect"] * map_h
            b, gb, ext = d["b"], d["gb"], d["ext"]
            clip = land.clip(box(ext[0], ext[2], ext[1], ext[3]))
            keep, rep = b[~b.replaced], b[b.replaced]
            clusters = _replaced_clusters(rep.node_lon.to_numpy(), rep.node_lat.to_numpy())
            for i, (col, rep_marker) in enumerate((("fes2022_mhws_m", "X"), ("fes2014_mhws_m", "D"))):
                ax_x = x + (i * (map_w + PAIR_GAP_IN) if side else 0)
                ax_y = y_top - map_h - (0 if side else i * (map_h + PAIR_GAP_IN))
                ax = fig.add_axes([ax_x / fig_w, ax_y / fig_h, map_w / fig_w, map_h / fig_h])
                clip.plot(ax=ax, color=LAND_COLOR, edgecolor="none", zorder=0)
                sc = ax.scatter(keep.node_lon, keep.node_lat, c=keep[col], s=14, cmap="viridis", norm=norm,
                                linewidths=0, zorder=2)
                ax.scatter(rep.node_lon, rep.node_lat, c=rep[col], s=26, marker=rep_marker, cmap="viridis",
                           norm=norm, linewidths=0.3, edgecolors=INK, zorder=3)
                ax.scatter(gb.lon, gb.lat, c=gb.gesla_harm__mhws_m, s=120, marker="*", cmap="viridis", norm=norm,
                           edgecolors=INK, linewidths=0.7, zorder=4)
                for clon, clat in clusters:
                    # sqrt(2) makes the axis-aligned ellipse pass through the box corners, so it encloses all nodes
                    ax.add_patch(Ellipse(((clon.min() + clon.max()) / 2, (clat.min() + clat.max()) / 2),
                                         np.sqrt(2) * np.ptp(clon) + 2 * RING_PAD_DEG * d["stretch"],
                                         np.sqrt(2) * np.ptp(clat) + 2 * RING_PAD_DEG, fill=False,
                                         edgecolor="#e34948", linewidth=1.1, zorder=5))
                ax.set(xlim=ext[:2], ylim=ext[2:], xticks=[], yticks=[])
                ax.set_aspect(d["stretch"], adjustable="datalim")
                for spine in ax.spines.values():
                    spine.set_edgecolor(MUTED)
                panel_letters(ax, f"{letter}{i + 1}")
            summary.append(f"({letter}1, {letter}2) {d['name']}: {len(b)} nodes, {int(b.replaced.sum())} replaced in "
                           f"{len(clusters)} cluster(s); FES2022 MHWS max {b.fes2022_mhws_m.max():.1f} m, FES2014 max "
                           f"{b.fes2014_mhws_m.max():.1f} m"
                           + ("; gauges: " + ", ".join(f"{q.site_name} {q.gesla_harm__mhws_m:.2f} m"
                                                       for q in gb.itertuples()) if len(gb) else "; no gauge"))
            x += (2 * map_w + PAIR_GAP_IN if side else map_w) + GAP_IN
        y_top -= h + ROW_GAP_IN
    cax = fig.add_axes([0.3, 0.45 / fig_h, 0.4, 0.16 / fig_h])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_label("MHWS (m)")
    save_figure(fig, dest / "fig05_fes_basin_heads.png")
    plt.close(fig)
    names = "; ".join(s.split(":")[0] for s in summary)
    describe(dest / "fig05_fes_basin_heads.png", f"""
        MHWS (mean high water springs above local mean sea level) at the FES boundary nodes in the
        four basins where FES2022 has gross artefacts: {names}. For each basin the map marked 1
        shows FES2022 and the map marked 2 next to it (beside or below) FES2014, at the same nodes
        and over the same area. All maps share the colour scale at the bottom. The arrangement is
        the one that makes the smallest map largest on the page, so the basins are not in a fixed
        geographic order.

        Symbols: circles = nodes that keep FES2022 under the version rule (fig04, fig06). Crosses
        (maps 1) = FES2022 values the rule discards; diamonds (maps 2) = the FES2014 values that
        replace them. Red ovals enclose the replaced nodes: nodes closer than about three grid
        cells form one group, and each oval is the smallest axis-aligned ellipse around the box
        spanned by the group's westernmost, easternmost, northernmost and southernmost node.
        Stars = GESLA tide gauges, coloured by their observed MHWS. Each map is cropped to its nodes
        and gauges and drawn with the east-west scale corrected for latitude, so shapes are true.
        Land: Natural Earth 1:50m, grey.

        {chr(10).join(summary)}

        Observed references without a gauge in the map: Minas Basin mean spring range 14.5 m,
        record 16.3 m (MHWS about 7.3 m; Desplanque and Mossman, 2001); Strait of Magellan spring
        range about 9 m on the Atlantic side (Medeiros and Kjerfve, 1988); Colorado mouth spring
        range 7-10 m (Archer, 2013).

        Reading: FES2022 is plausible over most of each basin but gives MHWS as large as the whole
        observed spring range at a few head nodes; FES2014 shows none of these hot spots and stays
        within the observed ranges. The rule replaces exactly those head nodes.
        """)


def _heat(ax, grid: pd.DataFrame, col: str, text, cmap, norm, mark=None) -> object:
    ratios, diffs = sorted(grid.ratio.unique()), sorted(grid.diff_m.unique())
    m = grid.pivot(index="ratio", columns="diff_m", values=col).loc[ratios, diffs].to_numpy(dtype=float)
    im = ax.imshow(m, cmap=cmap, norm=norm, aspect="auto", origin="lower")
    for i, r in enumerate(ratios):
        for j, d in enumerate(diffs):
            row = grid[(grid.ratio == r) & (grid.diff_m == d)].iloc[0]
            rgb = im.cmap(im.norm(m[i, j]))[:3] if np.isfinite(m[i, j]) else (1.0, 1.0, 1.0)
            dark = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] < 0.5
            ax.text(j, i, text(row), ha="center", va="center", fontsize=7.5, color="white" if dark else INK)
            if mark is not None and mark(row):
                ax.add_patch(plt.Rectangle((j - 0.42, i - 0.42), 0.84, 0.84, fill=False, edgecolor=INK,
                                           linewidth=0.9, linestyle=":"))
    i0, j0 = ratios.index(VERSION_RATIO), diffs.index(VERSION_DIFF_M)
    ax.add_patch(plt.Rectangle((j0 - 0.5, i0 - 0.5), 1, 1, fill=False, edgecolor="#e34948", linewidth=2.5))
    ax.set_xticks(range(len(diffs)), [f"{d:g}" for d in diffs])
    ax.set_yticks(range(len(ratios)), [f"{r:g}" for r in ratios])
    ax.set(xlabel="D (m): FES2022 must exceed FES2014 by more than D", ylabel="R: FES2022 must exceed R x FES2014")
    return im


def fig06_rule_sensitivity(out: Path, dest: Path) -> None:
    grid = pd.read_csv(out / "analysis" / "atlas_rule_grid.csv")
    bands = pd.read_csv(out / "analysis" / "atlas_rule_bands.csv", index_col=0)
    best = int(grid.loc[grid.gauges_harmed == 0, "gauges_fixed"].max())
    known = int(grid.known_total.iloc[0])
    grid["known_share"] = grid.known_caught / known
    fig, axes = plt.subplots(1, 3, figsize=(21, 5.8))
    g = pd.read_csv(out / "analysis" / "atlas_gauges.csv", index_col=0).dropna(
        subset=["gesla_harm__mhws_m", "fes_gauge__mhws_m", "fes2014__mhws_m"])
    rmse22 = float(np.sqrt(((g.fes_gauge__mhws_m - g.gesla_harm__mhws_m) ** 2).mean()))
    rmse14 = float(np.sqrt(((g.fes2014__mhws_m - g.gesla_harm__mhws_m) ** 2).mean()))
    im = _heat(axes[0], grid, "hybrid_rmse_m", lambda r: f"{int(r.gauges_fixed)}/{int(r.gauges_harmed)}",
               plt.get_cmap("Blues_r"), Normalize(float(grid.hybrid_rmse_m.min()),
                                                  float(grid.loc[grid.ratio <= 1.75, "hybrid_rmse_m"].max())), mark=lambda r: r.gauges_harmed == 0 and r.gauges_fixed == best)
    cb = fig.colorbar(im, ax=axes[0], orientation="horizontal", pad=0.17, shrink=0.6, aspect=30, extend="max")
    cb.set_label("RMSE of MHWS against GESLA, 905 gauges (m)")
    _heat(axes[1], grid, "known_share", lambda r: f"{int(r.known_caught)}", plt.get_cmap("Blues"), Normalize(0, 1),
          mark=lambda r: r.known_caught == known)
    _heat(axes[2], grid, "nodes_replaced", lambda r: f"{int(r.nodes_replaced)}", plt.get_cmap("Oranges"),
          LogNorm(max(grid.nodes_replaced.min(), 1), grid.nodes_replaced.max()))
    for ax, letter in zip(axes, "abc"):
        panel_letters(ax, letter)
    fig.tight_layout()
    save_figure(fig, dest / "fig06_version_rule_sensitivity.png")
    plt.close(fig)
    adopted = grid[(grid.ratio == VERSION_RATIO) & (grid.diff_m == VERSION_DIFF_M)].iloc[0]
    nodes_r1 = int(grid[(grid.ratio == 1.0) & (grid.diff_m == VERSION_DIFF_M)].nodes_replaced.iloc[0])
    band_lines = "; ".join(f"{idx} m: n={int(b.n)}, FES2014 closer at {b.fes2014_closer:.0%}, median gain "
                           f"{b.median_gain_m:+.2f} m" for idx, b in bands.iterrows())
    describe(dest / "fig06_version_rule_sensitivity.png", f"""
        How the two thresholds of the FES version rule were chosen. The rule replaces FES2022 by
        FES2014 at a point only if both conditions hold: (1) FES2022's MHWS is more than R times
        FES2014's, and (2) FES2022's MHWS exceeds FES2014's by more than D metres. R is a relative
        and D an absolute margin: R alone would switch microtidal coasts where both values are a
        few centimetres, D alone would switch large-tide coasts where FES2022 is only a little
        higher. Each cell of the two panels is one candidate pair (R vertical, D horizontal). The
        red frame is the adopted pair, R = {VERSION_RATIO} and D = {VERSION_DIFF_M} m.

        (a) What the candidate rule does at the 905 GESLA tide gauges that have MHWS from GESLA,
        FES2022 and FES2014. At every gauge where the rule would switch to FES2014, the switch is
        scored against the gauge's own MHWS: an improvement if FES2014 is closer to the gauge than
        FES2022 by more than 5 cm, a worsening if it is further by more than 5 cm. Cell text:
        improvements / worsenings. Colour: the root-mean-square error (RMSE) of MHWS against GESLA
        over all 905 gauges when the candidate rule is applied, i.e. FES2014 where it fires and
        FES2022 elsewhere; darker = lower error. The scale spans the pairs with R <= 1.75
        ({grid.hybrid_rmse_m.min():.3f}-{grid.loc[grid.ratio <= 1.75, "hybrid_rmse_m"].max():.3f} m);
        worse pairs (R >= 2, up to {grid.hybrid_rmse_m.max():.3f} m) are white. RMSE squares the
        errors, so it is dominated by the few gross ones: FES2022 alone is {rmse22:.3f} m mostly
        because of Skagway (error 4.7 m), and FES2014 alone would be {rmse14:.3f} m although its mean
        absolute error is larger than FES2022's (fig01). It therefore measures exactly what the
        rule is for: removing gross errors without adding new ones. The gauges with a real FES2022 error (Skagway, Juneau, Port
        Alberni) are the improvements to be had; Trondheim, where FES2014 is wrong, is the main
        worsening to avoid. Dotted squares: pairs with no worsening and the most improvements
        ({best}).

        (b) What the candidate rule does at {known} known artefacts: boundary nodes in the four
        basins of fig05 whose FES2022 MHWS exceeds 1.25 x the largest MHWS observed in that basin
        (Minas 8.15 m, Strait of Magellan 5.5 m, Colorado mouth 5.0 m, Lynn Canal 2.8 m). These
        nodes are wrong whatever FES2014 says, so they test the rule without circularity. Cell
        text: how many of the {known} the rule replaces; colour: that share (white 0%, dark blue
        100%). Dotted squares: pairs that replace all of them. In this range of D the result does
        not depend on D, because the artefacts exceed FES2014 by several metres: only R decides.

        (c) How many of the {len(_nodes(out)):,} FES boundary nodes of the test tiles the candidate
        rule switches to FES2014 (cell text; colour on a logarithmic scale, darker = more). At the
        adopted pair this is {int(adopted.nodes_replaced):,} nodes, the red crosses of fig04. Pairs
        that switch more nodes than needed change FES2022 values on coasts where no evidence says
        it is wrong.

        Reading off the adopted values: (a) leaves the dotted pairs in the column D = 1.25 m (lowest
        RMSE, {adopted.hybrid_rmse_m:.3f} m; no worsening, all {best} improvements; at D <= 1 m Trondheim is switched wrongly, at D = 1.5 m
        Port Alberni is no longer caught). (b) leaves R <= 1.5 (higher R misses artefacts). The
        row R = 1 switches the ratio condition off, so only D decides: from R = 1 to R = 1.5 panels
        (a) and (b) are identical, i.e. the ratio changes nothing at the gauges or at the known
        artefacts. It only changes how many other nodes are switched (c: {nodes_r1:,} at R = 1,
        {int(adopted.nodes_replaced):,} at R = {VERSION_RATIO}, for D = {VERSION_DIFF_M} m). R is
        therefore a precaution for coasts without evidence, not a value the data pin down; R = 1.5
        is the largest ratio that still replaces every known artefact. At the adopted pair: {int(adopted.gauges_fixed)} improvements,
        {int(adopted.gauges_harmed)} worsenings, {int(adopted.known_caught)} of {known} artefacts
        replaced.

        Behind the D bound: comparing the two atlases at all 905 gauges, binned by how much
        FES2022 exceeds FES2014 in MHWS (gain = |FES2022 - GESLA| - |FES2014 - GESLA|, positive
        when FES2014 is better): {band_lines}. Below about 1 m FES2014 is not the better atlas, so
        switching there does harm. The gauge evidence rests on few sites (5 with a difference above
        1 m), so the known artefacts carry the ratio bound.
        """)


GEN_VARIANTS = (("generator_smooth", "Generator (smoothed surge)", BLUE, "-", "o"),
                ("generator", "Generator (raw surge)", BLUE, ":", "v"),
                ("hgrapher", "HGRAPHER port", ORANGE, "--", "s"))
GEN_RANGES = ((0, 1), (1, 2), (2, 4), (4, 20))
GEN_RANGE_LABELS = ("0–1 m range", "1–2 m range", "2–4 m range", "> 4 m range")
GEN_MEASURES = (("t025_hr", "Time above 75% of peak (h)", "T(0.25)"),
                ("t05_hr", "Time above 50% of peak (h)", "T(0.5)"),
                ("nb24", "Next-day high water / peak (-)", "next-day high water"))
GEN_TOLERANCE = 0.15
GEN_RUN = "_1950"  # generator_validation.py --tag of the run on production's 1950-2024 record


def fig10_generator_acceptance(out: Path, dest: Path) -> None:
    t = pd.read_csv(out / "analysis" / f"generator_acceptance{GEN_RUN}.csv")
    rps = sorted(t.rp.unique())
    x = np.arange(len(rps))
    fig, axes = plt.subplots(len(GEN_MEASURES), len(GEN_RANGES), figsize=(DOUBLE_COLUMN_MM / MM_PER_INCH, 6.4),
                             sharex=True, sharey="row")
    misses = []
    for j, ((lo, hi), range_label) in enumerate(zip(GEN_RANGES, GEN_RANGE_LABELS)):
        cls = t[t.range_class == f"({lo}, {hi}]"]
        by_variant = {v: g.set_index("rp").reindex(rps) for v, g in cls.groupby("variant")}
        smooth = by_variant["generator_smooth"]
        for rp, row in smooth.iterrows():
            off = [f"{name} {100 * (row[f'{col}_ratio'] - 1):+.0f}%" for col, _, name in GEN_MEASURES
                   if abs(row[f"{col}_ratio"] - 1) > GEN_TOLERANCE]
            if off:
                misses.append(f"{range_label} RP {rp:g} ({', '.join(off)})")
        for i, (col, ylab, _) in enumerate(GEN_MEASURES):
            ax = axes[i, j]
            ref = smooth[f"gauge_{col}"].to_numpy()
            ax.fill_between(x, (1 - GEN_TOLERANCE) * ref, (1 + GEN_TOLERANCE) * ref, color=GRID, linewidth=0,
                            label="Gauge ±15%")
            ax.plot(x, ref, color=INK, marker="d", markersize=3.5, linewidth=1.3, label="Gauge (GESLA)")
            for variant, label, color, style, marker in GEN_VARIANTS:
                y = by_variant[variant][col].to_numpy()
                ax.plot(x, y, color=color, linestyle=style, marker=marker, markersize=3.5, linewidth=1.1, label=label,
                        zorder=3 if variant == "generator_smooth" else 2)
            outside = ((smooth[f"{col}_ratio"] - 1).abs() > GEN_TOLERANCE).to_numpy()
            ax.plot(x[outside], smooth[col].to_numpy()[outside], linestyle="none", marker="o", markersize=5.5,
                    color=BLUE, markerfacecolor="white", markeredgewidth=1.2, zorder=4,
                    label="Smoothed surge, outside ±15%")
            ax.plot([rps.index(100)], [by_variant["coast_hg"].loc[100, col]], linestyle="none", marker="D",
                    color=GREEN, markersize=4.5, zorder=4, label="COAST-HG (RP 100)")
            ax.set_xticks(x, [f"{r:g}" for r in rps])
            style_axes_muted(ax)
            ax.tick_params(labelsize=7)
            if i == len(GEN_MEASURES) - 1:
                ax.set_xlabel("Return period (y)")
            if j == 0:
                ax.set_ylabel(ylab)
            panel_letters(ax, "abcdefghijkl"[i * len(GEN_RANGES) + j], fontsize=8, label=range_label if i == 0 else None)
    fig.align_ylabels(axes[:, 0])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.065, 1, 1))
    path = dest / "fig10_generator_acceptance.png"
    save_figure(fig, path)
    plt.close(fig)
    smooth = t[t.variant == "generator_smooth"]
    passes = t.groupby("variant").pass_shape.sum().astype(int)
    cells = t.groupby("variant").size()
    dev = [100 * (smooth[f"{col}_ratio"] - 1).abs().median() for col, _, _ in GEN_MEASURES]
    n = [int(smooth[smooth.range_class == f"({lo}, {hi}]"].n_sites.max()) for lo, hi in GEN_RANGES]
    describe(path, f"""
        The per-RP storm-tide hydrograph generator is within ±15% of the tide gauges on duration and
        next-day high water in {passes['generator_smooth']} of {cells['generator_smooth']} cases
        (tidal-range class x return period). Columns: gauges with a spring tidal range of 0-1 m
        (a, e, i), 1-2 m (b, f, j), 2-4 m (c, g, k) and more than 4 m (d, h, l); at most {n[0]},
        {n[1]}, {n[2]} and {n[3]} sites. Rows: (a-d) T(0.25), the hours of the ±72 h window in which
        the level is at least 75% of the peak; (e-h) T(0.5), the same for 50% of the peak; (i-l) the
        highest level 21-28 h from the peak, both sides averaged, as a fraction of the peak. Levels
        are relative to local mean sea level. Each point is the median over the sites of a class;
        the y-axis is shared along each row.

        Black line and thin diamonds: the gauges' own events. Grey band: the ±15% acceptance
        tolerance around them, not an uncertainty of the gauge median. Blue solid line and circles:
        the generator with smoothed surge (the adopted variant). Large open circle: that measure lies
        outside ±15%; a case passes only when none of its three measures does. Blue dotted line and
        triangles: the generator with the raw surge. Orange dashed line and squares: the HGRAPHER
        port. Green diamond: COAST-HG, RP 100 only.

        The station record is production's GTSM-ERA5 1950-2024. Events of a return period are the
        annual maxima whose empirical return period is within a factor 2 of it; where the target
        exceeds a record's largest empirical RP, they are its two largest events. Hydrographs are
        scaled to COAST-RP and normalised by their peak. The
        surge shape is the station's own GTSM events everywhere (a Gaussian where they hold no usable
        surge). The production file itself is scored by product_gauge_scores.py.

        Passing cases: smoothed generator {passes['generator_smooth']} of {cells['generator_smooth']},
        raw generator {passes['generator']} of {cells['generator']}, HGRAPHER {passes['hgrapher']} of
        {cells['hgrapher']}, COAST-HG {passes['coast_hg']} of {cells['coast_hg']}. Median absolute
        deviation of the smoothed generator from the gauges over the {cells['generator_smooth']} cases:
        T(0.25) {dev[0]:.0f}%, T(0.5) {dev[1]:.0f}%, next-day high water {dev[2]:.0f}%. Misses of the
        smoothed generator: {'; '.join(misses)}. Data: generator_acceptance{GEN_RUN}.csv.
        """)


def fig11_generator_profiles(out: Path, dest: Path) -> None:
    gp = np.load(out / "analysis" / f"generator_profiles{GEN_RUN}.npz")
    sites = _sites(out)
    rng = pd.Series(gp["file_name"]).map(sites.gesla_harm__spring_range_m).to_numpy()
    hours = np.arange(gp["profile"].shape[1]) - gp["profile"].shape[1] // 2
    shown = (((0, 1), 10), ((0, 1), 100), ((2, 4), 10), ((2, 4), 100))
    styles = (("gauge", "gauge (GESLA)", INK, "-"), ("generator_smooth", "generator (smoothed surge)", BLUE, "-"),
              ("hgrapher", "HGRAPHER port", ORANGE, "-"), ("coast_hg", "COAST-HG (RP100)", GREEN, "--"))
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), sharex=True, sharey=True)
    for ax, letter, ((lo, hi), rp) in zip(axes.ravel(), "abcd", shown):
        in_class = (rng > lo) & (rng <= hi) & (gp["rp"] == rp)
        for variant, label, color, style in styles:
            sel = in_class & (gp["variant"] == variant)
            if sel.any():
                ax.plot(hours, np.nanmedian(gp["profile"][sel], axis=0), color=color, linestyle=style, linewidth=1.6,
                        label=label)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set(xlim=(-WINDOW_PLOT_HR, WINDOW_PLOT_HR), ylim=(-1.0, 1.05))
        style_axes_muted(ax)
        panel_letters(ax, letter)
    for ax in axes[1]:
        ax.set_xlabel("hours from peak")
    for ax in axes[:, 0]:
        ax.set_ylabel("water level / peak")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_figure(fig, dest / "fig11_generator_profiles.png")
    plt.close(fig)
    describe(dest / "fig11_generator_profiles.png", """
        Median storm-tide hydrographs over the quality sites, normalised by their peak and
        centred on it (local mean sea level = 0): (a) spring range 0-1 m at RP 10, (b) 0-1 m at
        RP 100, (c) 2-4 m at RP 10, (d) 2-4 m at RP 100. Black: the gauges' own annual maxima of the
        matching empirical-RP window (median profile per site, then median over sites; where
        RP 100 exceeds the gauge's largest empirical RP, its two largest events). Blue: the generator with smoothed surge (as in fig10). Orange:
        the HGRAPHER port. Green dashed: COAST-HG (RP100 only). How each is built is described with
        fig10.

        Reading: on the 2-4 m coasts the generator's neighbouring high waters lie on the gauges'
        (c, d), where the HGRAPHER port and COAST-HG are 0.1-0.17 of the peak lower because their
        tide window is an MHWS-level spring tide (test 7). On microtidal coasts (a, b) the peaks and
        neighbouring high waters match (the generator's next-day high water up to 0.07 of the peak
        higher at RP 10), but all synthetic hydrographs drain lower between the high
        waters than the gauges, the generator to about -0.15 of the peak and COAST-HG to -0.3, where
        the observed events stay near mean sea level: the observed surge tail that holds the level up
        30-48 h from the peak (fig09) is not in their shapes.
        """)


PRODUCT_RPS = (2, 5, 10, 25, 50, 100, 250, 500, 1000)
PRODUCTION_MIN_LAT = -60.0  # prepare_boundary_conditions drops the Antarctic ice-shelf stations
EXAMPLE_SITES = (("Dunkerque (macrotidal)", 2.37, 51.05), ("Kiel (microtidal, surge)", 10.28, 54.50),
                 ("Galveston (TC)", -94.79, 29.31), ("Hiron Point, Bangladesh (TC)", 89.48, 21.78))
EXAMPLE_RPS = ((10, "#9ecae1"), (100, "#3182bd"), (1000, "#08306b"))


class ProductDirs(NamedTuple):
    """The level product (boundary_conditions.storm_tide_product_dir) and the study's checks of it."""

    dir: Path
    checks: Path


def _product(product: ProductDirs) -> pd.DataFrame:
    lev = pd.read_parquet(product.dir / "levels.parquet")
    lev["has_tc"] = np.isfinite(lev.coast_rp_tc_rp100_m)
    return lev


def fig12_level_product_maps(product: ProductDirs, dest: Path) -> None:
    lev = _product(product)
    lev = lev[lev.lat > PRODUCTION_MIN_LAT]
    d = (lev.rp100_m - lev.coast_rp_rp100_m).dropna()
    d = d.iloc[np.argsort(np.abs(d.to_numpy()))]
    r = lev.r.iloc[np.argsort(np.abs(np.log(lev.r.to_numpy())))]
    panels = ((d, "RdBu_r", Normalize(-0.5, 0.5), "RP100 level, new - COAST-RP (m)", [-0.5, -0.25, 0, 0.25, 0.5],
               ["-0.5", "-0.25", "0", "0.25", "0.5"]),
              (r, "PuOr_r", LogNorm(1 / 1.5, 1.5), "surge ratio r (gauge / GTSM skew surge at RP10)",
               [1 / 1.5, 0.8, 1, 1.25, 1.5], ["0.67", "0.8", "1", "1.25", "1.5"]))
    fig = plt.figure(figsize=(10, 10.6))
    for k, (values, cmap, norm, label, ticks, ticklabels) in enumerate(panels):
        ax = fig.add_axes([0.02, 0.56 - k * 0.48, 0.96, 0.42], projection=MAP_PROJ)
        ax.set_global()
        _land(ax)
        sc = ax.scatter(lev.loc[values.index, "lon"], lev.loc[values.index, "lat"], c=values, s=3, cmap=cmap,
                        norm=norm, linewidths=0, transform=PC, zorder=2)
        ax.spines["geo"].set_edgecolor(MUTED)
        panel_letters(ax, "ab"[k])
        cax = fig.add_axes([0.25, 0.54 - k * 0.48, 0.5, 0.014])
        cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="both")
        cb.ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        cb.set_ticks(ticks, labels=ticklabels)
        cb.set_label(label)
    save_figure(fig, dest / "fig12_level_product_maps.png")
    plt.close(fig)
    describe(dest / "fig12_level_product_maps.png", f"""
        The level product (ii) at the {d.size:,} COAST-RP stations north of 60 S, the ones production
        uses (Equal Earth projection; land in grey). (a) RP100 level of the new product minus COAST-RP's total RP100
        level: red = the new product is higher; differences beyond ±0.5 m take the end colours
        ({int((d.abs() > 0.5).sum()):,} stations). Stations closest to zero are drawn first. (b) The
        surge ratio r applied to the GTSM skew surges: the inverse-distance mean of the gauge ratios
        within 500 km (at least 3 gauges), otherwise the gauges' power law of r in the station's GTSM
        RP10 skew surge. Orange = GTSM's surge is too small (r > 1); logarithmic scale, r above 1.5 in the end colour.

        Reading: most of the coast moves by less than 0.2 m. The large departures are regional:
        lower in the southern North Sea and Dover Strait, where GTSM's tide is too large and the
        FES tide replaces it; lower in Hudson Bay, the Canadian Arctic and parts of Indonesia; higher
        in the western Baltic, in Japan and East China, where r is above 1.25, in macrotidal basins
        where GTSM's tide is too small (Ungava Bay, Amazon mouth, King Sound), and on hurricane and
        typhoon coasts (US Gulf and south-east coasts, East China), where the ERA5 cyclones stay in
        the ETC fit and add to COAST-RP's TC part. At the TC-dominated gauges this centres the
        levels on the gauge (median -0.03 m against COAST-RP's -0.25 m) but widens the spread: one in
        ten is 0.5 m or more above it (fig14, fig21). Uniform r marks coasts without 3 gauges within
        500 km.
        """)


def figS2_surge_ratio_map(product: ProductDirs, dest: Path) -> None:
    lev = _product(product)
    lev = lev[lev.lat > PRODUCTION_MIN_LAT]
    r = lev.r.iloc[np.argsort(np.abs(np.log(lev.r.to_numpy())))]
    fig = plt.figure(figsize=(10, 5.6))
    ax = fig.add_axes([0.02, 0.12, 0.96, 0.86], projection=MAP_PROJ)
    ax.set_global()
    _land(ax)
    sc = ax.scatter(lev.loc[r.index, "lon"], lev.loc[r.index, "lat"], c=r, s=3, cmap="PuOr_r",
                    norm=LogNorm(1 / 1.5, 1.5), linewidths=0, transform=PC, zorder=2)
    ax.spines["geo"].set_edgecolor(MUTED)
    cax = fig.add_axes([0.25, 0.08, 0.5, 0.025])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="both")
    cb.ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    cb.set_ticks([1 / 1.5, 0.8, 1, 1.25, 1.5], labels=["0.67", "0.8", "1", "1.25", "1.5"])
    cb.set_label("surge ratio r (gauge / GTSM skew surge at RP10)")
    save_figure(fig, dest / "figS2_surge_ratio_map.png")
    plt.close(fig)
    describe(dest / "figS2_surge_ratio_map.png", f"""
        GTSM's skew surge is raised on most coasts: r is above 1 at {(lev.r > 1).mean():.0%} of the
        {len(lev):,} stations north of 60 S that production uses (median {lev.r.median():.2f}).

        The surge ratio r applied to the GTSM skew surges (Equal Earth projection; land in grey): the
        inverse-distance mean of the gauge ratios within 500 km (at least 3 gauges), otherwise the gauges'
        power law of r in the station's GTSM RP10 skew surge. Orange = GTSM's surge is too
        small (r > 1), purple = too large; logarithmic scale, r beyond 0.67 or 1.5 in the end colours
        ({int(((lev.r < 1 / 1.5) | (lev.r > 1.5)).sum()):,} stations). Stations closest to r = 1 are drawn
        first. Uniform r marks coasts without 3 gauges within 500 km.
        """)

def fig13_level_product_by_rp(product: ProductDirs, dest: Path) -> None:
    lev = _product(product)
    comparisons = (("rp{}_m", "coast_rp_rp{}_m", "total: new - COAST-RP", INK, "-"),
                   ("etc_raw_rp{}_m", "coast_rp_etc_rp{}_m", "ETC with r = 1 (FES tide only) - COAST-RP ETC",
                    BLUE, "--"),
                   ("etc_rp{}_m", "coast_rp_etc_rp{}_m", "ETC with r - COAST-RP ETC", ORANGE, "-"))
    x = np.arange(len(PRODUCT_RPS))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, letter, (label, sel) in zip(axes, "ab", (("no TC part", ~lev.has_tc), ("TC part", lev.has_tc))):
        ax.axvspan(x[PRODUCT_RPS.index(250)] - 0.5, x[-1] + 0.3, color=GRID, alpha=0.5, linewidth=0)
        for col, ref, name, color, style in comparisons:
            q = np.stack([(lev[col.format(rp)] - lev[ref.format(rp)])[sel].dropna().quantile([0.1, 0.5, 0.9])
                          for rp in PRODUCT_RPS])
            if color == INK:
                ax.fill_between(x, q[:, 0], q[:, 2], color=INK, alpha=0.1, linewidth=0, label="total, 10-90%")
            ax.plot(x, q[:, 1], color=color, linestyle=style, linewidth=2, marker="o", markersize=4, label=name)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set(xticks=x, xticklabels=[str(rp) for rp in PRODUCT_RPS], xlabel="return period (y)",
               xlim=(x[0] - 0.3, x[-1] + 0.3))
        ax.text(0.03, 0.97, f"{label} ({int(sel.sum()):,} stations)", transform=ax.transAxes, va="top",
                fontsize=9, color=INK)
        style_axes_muted(ax)
        panel_letters(ax, letter)
    axes[0].set_ylabel("difference, median over stations (m)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save_figure(fig, dest / "fig13_level_product_by_rp.png")
    plt.close(fig)
    describe(dest / "fig13_level_product_by_rp.png", """
        The new level product against COAST-RP per return period, (a) at stations without a TC
        component in COAST-RP, (b) at stations with one. Lines are medians over stations of three
        differences. Black: the total level (grey band: 10-90% of stations). Blue dashed: the ETC
        level with r = 1 minus COAST-RP's ETC level, i.e. only the FES tide replacing GTSM's.
        Orange: the ETC level with the surge ratio r minus COAST-RP's ETC level. Shaded: RPs above
        250 y, which extrapolate ~46 years of skew surges.

        Reading: without TC (a), the FES tide lowers the levels by 0.05-0.08 m (GTSM's tide is 7-8%
        too large) and r raises them by about 0.09 m, so the total rises by 0.01-0.07 m; orange and
        black coincide because there is no TC part. With TC (b), r is applied to the ETC part only
        while the TC part is COAST-RP's, so the total rises less than the ETC part at high RPs, where
        TC dominates the combined rate.
        """)


def fig14_level_product_gauges(product: ProductDirs, dest: Path) -> None:
    g = pd.read_parquet(product.checks / "gauge_check.parquet")
    groups = (("ETC-dominated gauges", g.station_class != "tc_dominated", BLUE),
              ("TC-dominated gauges", g.station_class == "tc_dominated", ORANGE))
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    for row, rp in enumerate((10, 100)):
        ref = g[f"gauge_rp{rp}_m"]
        hi = float(np.nanmax(g[[f"gauge_rp{rp}_m", f"coast_rp_rp{rp}_m", f"new_loo_rp{rp}_m"]].to_numpy())) * 1.03
        for ax, letter, (col, label) in zip(axes[row], "abcd"[2 * row:],
                                            (("coast_rp", "COAST-RP"), ("new_loo", "new product, r left out"))):
            ax.plot([0, hi], [0, hi], color=MUTED, linewidth=1)
            lines = ["station - gauge: median / MAE"]
            for name, sel, color in groups:
                e = (g[f"{col}_rp{rp}_m"] - ref)[sel].dropna()
                ax.scatter(ref[sel], g.loc[sel, f"{col}_rp{rp}_m"], s=10, color=color, alpha=0.6, linewidths=0,
                           label=name)
                lines.append(f"{name.split()[0]}: {e.median():+.3f} / {e.abs().mean():.3f} m (n = {len(e)})")
            draw_caption_box(ax, lines, loc="lower right")
            ax.set(xlim=(0, hi), ylim=(0, hi), aspect="equal", xlabel=f"gauge RP{rp} (m)",
                   ylabel=f"{label} RP{rp} (m)")
            style_axes_muted(ax)
            panel_letters(ax, letter)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save_figure(fig, dest / "fig14_level_product_gauges.png")
    plt.close(fig)
    describe(dest / "fig14_level_product_gauges.png", f"""
        RP levels at the test 9 gauges that have a COAST-RP station within 25 km ({len(g)} gauges)
        against the gauge's own skew-surge convolution (gauge surge on the gauge tide, the reference
        of test 9). Left: COAST-RP's total level at the nearest station. Right: the new product at
        that station with r rebuilt without the gauge (leave-one-out), so that no gauge calibrates
        itself. Top RP10, bottom RP100. Blue: gauges where ETC dominates; orange: TC-dominated gauges
        (COAST-RP's TC level above its ETC level at RP100). Boxes: median and mean absolute error of
        station - gauge per group. Levels in m above local mean sea level.
        """)


def fig15_level_product_hydrographs(product: ProductDirs, dest: Path) -> None:
    lev = _product(product)
    info = pd.read_parquet(product.dir / "hydrograph_info.parquet").set_index(["station", "rp"])
    hyd = np.load(product.dir / "hydrographs.npy", mmap_mode="r")
    hours = (np.arange(hyd.shape[2]) - hyd.shape[2] // 2) / 6.0
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharex=True)
    for ax, letter, (name, lon, lat) in zip(axes.ravel(), "abcd", EXAMPLE_SITES):
        k = int(np.argmin(((lev.lon - lon) * np.cos(np.radians(lat))) ** 2 + (lev.lat - lat) ** 2))
        st = lev.index[k]
        for rp, color in EXAMPLE_RPS:
            source = info.loc[(st, rp), "shape_source"].replace("_", " ")
            ax.plot(hours, hyd[k, PRODUCT_RPS.index(rp)], color=color, linewidth=1.5, label=f"RP{rp} ({source})")
            ax.axhline(lev.loc[st, f"coast_rp_rp{rp}_m"], color=color, linestyle=":", linewidth=1.2,
                       label="COAST-RP at the same RP" if rp == EXAMPLE_RPS[-1][0] else None)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        y0, y1 = ax.get_ylim()
        ax.set(xlim=(-72, 72), ylim=(y0, y1 + 0.45 * (y1 - y0)))
        ax.text(0.02, 0.97, f"{name}\n{lev.loc[st, 'station_id']}, r = {lev.loc[st, 'r']:.2f}",
                transform=ax.transAxes, va="top", fontsize=8.5, color=INK)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        style_axes_muted(ax)
        panel_letters(ax, letter)
    for ax in axes[1]:
        ax.set_xlabel("hours from peak")
    for ax in axes[:, 0]:
        ax.set_ylabel("water level above MSL (m)")
    fig.tight_layout()
    save_figure(fig, dest / "fig15_level_product_hydrographs.png")
    plt.close(fig)
    describe(dest / "fig15_level_product_hydrographs.png", """
        Storm-tide hydrographs of the level product at four example stations (the COAST-RP station
        nearest each named place) for RP10, RP100 and RP1000, 10-min steps, ±72 h around the peak.
        Each peak is the product's RP level; dotted lines mark COAST-RP's total level at the same RP.
        The legend names the surge shape: gtsm events (median positive part of the smoothed surge of the
        station's GTSM annual maxima of matching empirical RP, scaled; negative part in metres); a Gaussian
        (8 h half width) replaces it where the events hold no usable surge.

        Reading: at Dunkerque the levels are 0.6-0.85 m below COAST-RP, which carries GTSM's too-large
        tide; at Kiel they are 0.3-0.9 m above it, where the Baltic gauges side with the new product
        (fig14). At Galveston and Hiron Point the shape comes from the station's GTSM events too, although
        cyclones dominate the RP100 and RP1000 levels.
        """)


def fig16_station_interpolation(product: ProductDirs, dest: Path) -> None:
    table = pd.read_csv(product.checks / "interpolation.csv")
    spacing = pd.read_csv(product.checks / "interpolation_spacing.csv", index_col=0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    t100 = table[table.rp == 100]
    nearest = float(t100[t100.k == 1].mae_m.iloc[0])
    for power, color in ((1, GREEN), (2, BLUE), (3, ORANGE)):
        sel = t100[(t100.power == power) & (t100.k > 1)]
        ax.plot(sel.k, sel.mae_m * 100, color=color, marker="o", markersize=4, linewidth=1.8, label=f"IDW power {power}")
    ax.axhline(nearest * 100, color=INK, linestyle="--", linewidth=1, label="nearest station")
    former = t100[(t100.k == 15) & (t100.power == 2)].mae_m.iloc[0] * 100
    prod = t100[(t100.k == 5) & (t100.power == 3)].mae_m.iloc[0] * 100
    best = float(t100.mae_m.min())
    ax.annotate("former\n(k = 15, power 2)", (15, former), xytext=(17, former + 1.2), fontsize=8, color=INK,
                arrowprops={"arrowstyle": "-", "color": MUTED})
    ax.annotate("production\n(k = 5, power 3)", (5, prod), xytext=(2.3, prod + 2.4), fontsize=8, color=INK,
                arrowprops={"arrowstyle": "-", "color": MUTED})
    ax.set(xscale="log", xticks=[2, 3, 5, 8, 15, 30], xticklabels=["2", "3", "5", "8", "15", "30"],
           xlabel="neighbours k", ylabel="RP100 leave-one-out MAE (cm)")
    ax.legend(frameon=False, fontsize=8)
    style_axes_muted(ax)
    panel_letters(ax, "a")
    ax = axes[1]
    x = np.arange(len(spacing))
    edges = [s.strip("(]").split(", ") for s in spacing.index]
    labels = [(f"{float(lo):g}-{float(hi):g}" if hi != "inf" else f"> {float(lo):g}") + f"\n(n = {n:,})"
              for (lo, hi), n in zip(edges, spacing.stations)]
    width = 0.27
    for j, (col, color) in enumerate((("nearest", INK), ("k = 15, p = 2 (former)", MUTED), ("k = 5, p = 3 (production)", BLUE))):
        ax.bar(x + (j - 1) * width, spacing[col] * 100, width * 0.92, color=color, label=col)
    ax.set(xticks=x, xticklabels=labels, xlabel="distance to the nearest other station (km)",
           ylabel="RP100 leave-one-out MAE (cm)")
    ax.legend(frameon=False, fontsize=8)
    style_axes_muted(ax)
    panel_letters(ax, "b")
    fig.tight_layout()
    save_figure(fig, dest / "fig16_station_interpolation.png")
    plt.close(fig)
    describe(dest / "fig16_station_interpolation.png", f"""
        How well the level at a coastline cell can be interpolated from the stations around it,
        tested by leaving each station out and predicting its RP100 level (new product) from the
        others ({int(spacing.stations.sum()):,} stations north of 60 S). (a) Mean absolute error of
        inverse-distance weighting over the k nearest stations (haversine distance, floored at 1 km)
        for three weighting powers, and of the nearest station alone (dashed). (b) The error by
        the distance from the left-out station to its nearest neighbour, for the nearest station,
        the former production setting (k = 15, power 2) and the current one (k = 5, power 3).
        Production also restricts the neighbours to the tile's ocean component, which this global
        test does not.

        Reading: fewer neighbours or a higher power interpolate the level field better than the
        former k = 15, power 2, by about 1.5 cm of MAE ({former:.1f} cm there, {prod:.1f} cm at
        k = 5, power 3, {best * 100:.1f} cm at best, {nearest * 100:.1f} cm for the nearest station).
        The error is set by station spacing: 2 cm where stations are within 5 km, 8-12 cm at
        10-50 km and about 20 cm beyond 50 km.
        """)


def fig17_level_product_qa(product: ProductDirs, dest: Path) -> None:
    qa = np.load(product.checks / "qa_examples.npz")
    fig, axes = plt.subplots(3, 2, figsize=(12, 9.6), gridspec_kw={"width_ratios": (1.6, 1)})
    for row, (k, label) in enumerate(zip(qa["stations"], qa["labels"])):
        ax = axes[row, 0]
        tide, residual = qa[f"{k}_tide"], qa[f"{k}_residual"]
        hours = np.arange(len(tide)) - len(tide) // 2
        ax.plot(hours, tide, color=BLUE, linewidth=1.4, label="FES tide")
        ax.plot(hours, residual, color=ORANGE, linewidth=1.4, label="GTSM surge residual")
        ax.plot(hours, tide + residual, color=INK, linewidth=1, linestyle=":", label="sum")
        ax.scatter(qa[f"{k}_hw_old"], tide[qa[f"{k}_hw_old"] + len(tide) // 2], marker="x", color=MUTED, s=30,
                   zorder=3, label="high waters, every local maximum")
        ax.scatter(qa[f"{k}_hw_new"], tide[qa[f"{k}_hw_new"] + len(tide) // 2], marker="o", facecolor="none",
                   edgecolor=GREEN, s=50, zorder=3, label="high waters, prominent only")
        ax.text(0.01, 0.97, label, transform=ax.transAxes, va="top", fontsize=9, color=INK)
        ax.set(xlim=(hours[0], hours[-1]), ylabel="m above MSL")
        style_axes_muted(ax)
        panel_letters(ax, "ace"[row])
        ax = axes[row, 1]
        for name, color, text in (("old", MUTED, "before"), ("new", GREEN, "after")):
            v = qa[f"{k}_ranked_{name}"]
            ax.plot(np.arange(1, len(v) + 1), v, color=color, marker=".", linestyle="none", markersize=4,
                    label=f"{text} QA")
        ax.set(xscale="log", ylabel="skew surge (m)")
        style_axes_muted(ax)
        panel_letters(ax, "bdf"[row])
    axes[2, 0].set_xlabel("hours from the largest skew surge (before QA)")
    axes[2, 1].set_xlabel("rank")
    axes[0, 1].legend(frameon=False, fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save_figure(fig, dest / "fig17_level_product_qa.png")
    plt.close(fig)
    describe(dest / "fig17_level_product_qa.png", """
        Two failure modes the level product's QA removes, and one it keeps, one station each. Left: the hourly
        FES tide (blue), GTSM-ERA5 surge residual (orange) and their sum (dotted) around the
        station's largest skew surge before QA; grey crosses mark every local maximum of the tide
        (the high waters before QA), green circles the high waters that remain when a maximum must
        have a prominence of at least 10% of the 25-h tidal range. Right: the 300 largest skew
        surges before (grey) and after (green) QA.

        (a, b) Ungava Bay: the shallow-water tide has a second low-water bump. Taken as a high
        water, it makes the next real high water a "surge" of several metres, and those spurious
        skew surges set the GPD tail (shape 1.1 before, -0.1 after). (c, d) Arafura coast: GTSM's
        residual jumps by up to 12 m within an hour (a numerical artefact of the model there).
        Despiking (hours more than 2 m from their 5-h median) removes the shortest spikes but not
        all; stations with 5 or more such jumps take COAST-RP's levels instead. (e, f) Mississippi
        delta: Katrina and other hurricanes are in the ERA5 record and stay in the ETC fit, although
        COAST-RP's synthetic TC part is added on top. Removing them makes TC coasts worse at the
        gauges (fig21), because both TC sources are too low.
        """)


DURATION_RANGES = ((0, 1), (1, 2), (2, 4), (4, 20))
DURATION_SERIES = (("coast_hg", "COAST-HG RP100 (every RP)", INK, "--"), ("rp2", "product RP2", "#9ecae1", "-"),
                   ("rp10", "product RP10", "#6baed6", "-"), ("rp100", "product RP100", "#3182bd", "-"),
                   ("rp1000", "product RP1000", "#08306b", "-"))


def fig18_product_durations(product: ProductDirs, dest: Path) -> None:
    d = pd.read_parquet(product.checks / "durations.parquet")
    d = d[d.lat > PRODUCTION_MIN_LAT]
    spring = 2 * d.mhws_m
    fig = plt.figure(figsize=(12, 9.4))
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.15))
    for j, (m, label) in enumerate((("t025_hr", "T(0.25) (h)"), ("t05_hr", "T(0.5) (h)"))):
        ax = fig.add_subplot(grid[0, j])
        x = np.arange(len(DURATION_RANGES))
        width = 0.16
        for s, (key, name, color, _) in enumerate(DURATION_SERIES):
            med = [d[f"{key}_{m}"][(spring > lo) & (spring <= hi)].median() for lo, hi in DURATION_RANGES]
            ax.bar(x + (s - 2) * width, med, width * 0.9, color=color if key != "coast_hg" else MUTED, label=name)
        ax.set(xticks=x, xticklabels=[f"{lo}-{hi} m" if hi < 20 else f"> {lo} m" for lo, hi in DURATION_RANGES],
               xlabel="spring tidal range (2 x MHWS, FES)", ylabel=f"median {label}")
        if j == 0:
            ax.legend(frameon=False, fontsize=8)
        style_axes_muted(ax)
        panel_letters(ax, "ab"[j])
    ratio = (d.rp100_t025_hr / d.coast_hg_t025_hr).replace([np.inf, 0], np.nan).dropna()
    ratio = ratio.iloc[np.argsort(np.abs(np.log(ratio.to_numpy())))]
    ax = fig.add_subplot(grid[1, :], projection=MAP_PROJ)
    ax.set_global()
    _land(ax)
    sc = ax.scatter(d.loc[ratio.index, "lon"], d.loc[ratio.index, "lat"], c=ratio, s=3, cmap="PuOr_r",
                    norm=LogNorm(1 / 4, 4), linewidths=0, transform=PC, zorder=2)
    ax.spines["geo"].set_edgecolor(MUTED)
    panel_letters(ax, "c")
    cb = fig.colorbar(sc, ax=ax, orientation="horizontal", extend="both", fraction=0.04, pad=0.03, shrink=0.5)
    cb.ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    cb.set_ticks([0.25, 0.5, 1, 2, 4], labels=["1/4", "1/2", "1", "2", "4"])
    cb.set_label("T(0.25) at RP100, product / COAST-HG")
    fig.tight_layout()
    save_figure(fig, dest / "fig18_product_durations.png")
    plt.close(fig)
    med = {f"{k}_{m}": d[f"{k}_{m}"].median() for k, *_ in DURATION_SERIES for m in ("t025_hr", "t05_hr")}
    describe(dest / "fig18_product_durations.png", f"""
        Peak durations of the two hydrograph products at the {len(d):,} COAST-RP stations north of
        60 S. T(f) = hours the hydrograph stays within f x peak of its peak (hourly +-72 h profile
        normalised by the peak, relative to local MSL; as in the acceptance test of fig10).
        COAST-HG has one RP100 hydrograph per station, which production uses for every RP; the
        level product has one per RP. (a, b) Median T(0.25) and T(0.5) by spring tidal range.
        (c) T(0.25) at RP100, product over COAST-HG; orange = the product's peak is wider.

        Reading: the product's peaks are wider than COAST-HG's: median T(0.25)
        {med["rp100_t025_hr"]:.0f} h against {med["coast_hg_t025_hr"]:.0f} h at RP100 and T(0.5)
        {med["rp100_t05_hr"]:.0f} h against {med["coast_hg_t05_hr"]:.0f} h. T falls with RP
        (T(0.25) {med["rp2_t025_hr"]:.0f} h at RP2, {med["rp1000_t025_hr"]:.0f} h at RP1000), as the
        gauges show (fig10), which a single COAST-HG shape cannot.
        """)


GUESS_NEAR_GAUGE_KM = 150.0


def _guesses(product: ProductDirs) -> Path:
    return product.checks / "open_guesses"


def _lonlat_label(lon: float, lat: float) -> str:
    return f"{abs(lon):.1f}° {'E' if lon >= 0 else 'W'}, {abs(lat):.1f}° {'N' if lat >= 0 else 'S'}"


def fig19_despike(product: ProductDirs, dest: Path) -> None:
    d = pd.read_parquet(_guesses(product) / "despike.parquet")
    d = d[d.lat > PRODUCTION_MIN_LAT]
    removed = pd.read_parquet(_guesses(product) / "despike_removed_hours.parquet")
    mask = pd.read_parquet(_guesses(product) / "despike_mask_hours.parquet")
    width = DOUBLE_COLUMN_MM / MM_PER_INCH
    fig = plt.figure(figsize=(width, 0.95 * width))
    grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.55), height_ratios=(1, 1.35), hspace=0.32, wspace=0.12)

    ax = fig.add_subplot(grid[0, 0])
    bins = np.logspace(np.log10(0.01), np.log10(20), 50)
    ax.hist(d.max_jump_m.clip(0.01), bins=bins, color=BLUE)
    ax.axvline(SPIKE_M, color=INK, linestyle="--", linewidth=0.8)
    ax.text(SPIKE_M * 1.1, 0.97, f"{SPIKE_M:g} m", transform=ax.get_xaxis_transform(), va="top", fontsize=7)
    ax.set(xscale="log", yscale="log", xlabel="largest hourly change of the\nGTSM surge residual (m)",
           ylabel="stations")
    style_axes_muted(ax)
    panel_letters(ax, "a", fontsize=9)

    ax = fig.add_subplot(grid[0, 1], projection=MAP_PROJ)
    ax.set_global()
    _land(ax)
    exposed = d[d.has_tc]
    ax.scatter(exposed.lon, exposed.lat, s=1, color=ORANGE, alpha=0.4, linewidths=0, transform=PC, zorder=1,
               rasterized=True)
    j = d[d.removed_hours > 0]
    broken = j.level_source == "coast_rp"
    for sel, marker, size in ((broken, "s", 14), (~broken, "^", 22)):
        ax.scatter(j.lon[sel], j.lat[sel], s=size, marker=marker, facecolor="none", edgecolor=INK, linewidths=0.7,
                   transform=PC, zorder=3)
    ax.spines["geo"].set_edgecolor(MUTED)
    ax.spines["geo"].set_linewidth(0.5)
    ax.legend(handles=[Line2D([], [], color=ORANGE, alpha=0.6, marker="o", linestyle="none", markersize=4,
                              label=f"station with a cyclone part ({len(exposed):,})"),
                       Line2D([], [], color=INK, marker="s", markerfacecolor="none", linestyle="none", markersize=5,
                              label=f"hours removed, broken station ({int(broken.sum())})"),
                       Line2D([], [], color=INK, marker="^", markerfacecolor="none", linestyle="none", markersize=5,
                              label=f"hours removed, other station ({int((~broken).sum())})")],
              frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.02), ncol=1, handletextpad=0.3)
    panel_letters(ax, "b", fontsize=9)

    ax = fig.add_subplot(grid[1, :])
    order = j.sort_values(["level_source", "lon"]).index
    row = {st: k for k, st in enumerate(order)}
    m = mask[mask.station.isin(row)]
    ax.scatter(m.time, m.station.map(row), marker="|", s=25, color=ORANGE, alpha=0.6, linewidths=0.8, rasterized=True)
    r = removed[removed.station.isin(row)]
    ax.scatter(r.time, r.station.map(row), marker="x", s=10, color=INK, linewidths=0.7, zorder=3)
    ax.set_yticks(range(len(order)), [_lonlat_label(d.lon[st], d.lat[st]) for st in order], fontsize=7)
    ax.tick_params(axis="x", labelsize=7)
    ax.set(ylim=(len(order) - 0.5, -0.5))
    ax.legend(handles=[Line2D([], [], color=ORANGE, marker="|", linestyle="none", markersize=7,
                              label="hour within 300 km and 24 h of an IBTrACS storm (cyclone mask)"),
                       Line2D([], [], color=INK, marker="x", linestyle="none", markersize=5,
                              label="hour removed by the despike")],
              frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.07), ncol=2)
    style_axes_muted(ax)
    panel_letters(ax, "c", fontsize=9)
    save_figure(fig, dest / "fig19_despike.png")
    plt.close(fig)
    n_broken = int((d.level_source == "coast_rp").sum())
    describe(dest / "fig19_despike.png", f"""
        The despike removes {int(d.removed_hours.sum())} hours in 75 years at {len(d):,} stations:
        {int(d.removed_hours[d.level_source == "coast_rp"].sum())} at the {n_broken} broken stations on the Arafura
        coast, whose levels come from COAST-RP, and single hours at {int((~broken).sum())} others; none falls
        within the cyclone mask.

        GTSM-ERA5 surge residual at the {len(d):,} stations north of 60 S, hourly, 1950-2024 (the
        production record). The despike drops an hour more than {SPIKE_M:g} m from the median of the 5 hours
        around it; a station whose residual jumps by more than {SPIKE_M:g} m from one hour to the next at
        least 5 times is broken and takes COAST-RP's levels. (a) Each station's largest change from one
        hour to the next; dashed: {SPIKE_M:g} m. (b) Stations with a cyclone part (COAST-RP_TC, orange) and
        the stations where the despike removes hours: squares, broken stations; triangles, the others
        (Severn estuary, two; Black Sea coast of Turkey; one next to the broken stations). Equal Earth
        projection. (c) At those stations, the removed hours (crosses) against the hours of the cyclone
        mask (orange ticks: within 300 km and 24 h of an IBTrACS storm of at least 34 kt). Stations
        without ticks never had a storm within 300 km.

        Reading: the median station's largest jump is {d.max_jump_m.median() * 100:.0f} cm. Above
        {SPIKE_M:g} m the jumps cluster on the Arafura coast of New Guinea, where they reach
        {d.max_jump_m.max():.0f} m, far beyond any storm, and recur in the same years at most stations
        there, as a fault of the model run would. The Arafura coast lies in a cyclone basin, but no
        removed hour falls in a cyclone's hours. The median filter spares fast surges: a surge that
        rises over several hours carries the 5-hour median with it.
        """)


def fig20_gpd_cap(product: ProductDirs, dest: Path) -> None:
    g = _guesses(product)
    sc = pd.read_parquet(g / "cap_scores.parquet")
    st = pd.read_parquet(g / "cap_stations.parquet")
    shapes = pd.read_parquet(g / "cap_gauge_shapes.parquet")
    lev = _product(product)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    bins = np.linspace(-1.0, 1.5, 51)
    ax.hist(lev.gpd_shape_mle.dropna().clip(-1, 1.5), bins=bins, density=True, color=BLUE, alpha=0.7,
            label=f"GTSM on FES, {lev.gpd_shape_mle.notna().sum():,} stations")
    ax.hist(shapes.shape_gauge.dropna().clip(-1, 1.5), bins=bins, density=True, histtype="step", color=INK,
            linewidth=1.5, label=f"gauges, {shapes.shape_gauge.notna().sum()}")
    ax.hist(lev.gpd_shape.dropna().clip(-1, 1.5), bins=bins, density=True, histtype="step", color=ORANGE, linewidth=1.5,
            label="production, pooled over 300 km")
    for c in (0.2, 0.25, 0.35, 0.5):
        ax.axvline(c, color=MUTED, linestyle="--", linewidth=1)
    ax.set(xlabel="GPD shape", ylabel="density")
    ax.legend(frameon=False, fontsize=8)
    style_axes_muted(ax)
    panel_letters(ax, "a")
    ax = axes[1]
    caps = list(dict.fromkeys(sc.level))
    x = np.arange(len(caps))
    for k, (label, color) in enumerate((("non-TC-dominated gauges", BLUE), ("TC-dominated gauges", ORANGE))):
        s = sc[(sc.gauges == label) & (sc.rp == 100)].set_index("level").reindex(caps)
        ax.plot(x, s["mae"] * 100, color=color, marker="o", label=f"{label}: MAE")
        ax.plot(x, s["median"] * 100, color=color, marker="s", linestyle="--", label=f"{label}: median")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set(xticks=x, xticklabels=[c.replace(" 300 km (production)", "\n300 km\n(production)").replace("own, ", "own,\n")
                                  for c in caps], ylabel="RP100 station - gauge (cm)")
    ax.legend(frameon=False, fontsize=7, loc="center")
    style_axes_muted(ax)
    panel_letters(ax, "b")
    ax = axes[2]
    prod = st[st["shape"] == caps[0]].set_index("station")
    for c, color in (("own, no cap", INK), ("own, cap 0.5", MUTED), ("own, cap 0.35", ORANGE), ("own, cap 0.2", BLUE)):
        s = st[st["shape"] == c].set_index("station")
        dd = (s.rp1000_m - prod.rp1000_m.reindex(s.index)).dropna()
        ax.scatter(prod.shape_mle.reindex(dd.index), dd, s=6, color=color, label=c, alpha=0.7, linewidths=0)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set(xlabel="station's own GPD shape", ylabel="RP1000 minus production (m)")
    ax.legend(frameon=False, fontsize=8, markerscale=2)
    style_axes_muted(ax)
    panel_letters(ax, "c")
    fig.tight_layout()
    save_figure(fig, dest / "fig20_gpd_cap.png")
    plt.close(fig)
    m = sc[(sc.rp == 100) & (sc.gauges == "all")].set_index("level")
    n35 = int((lev.gpd_shape_mle > 0.35).sum())
    describe(dest / "fig20_gpd_cap.png", f"""
        The GPD shape of the skew-surge tail: production pools it over 300 km. (a) Each station's own
        maximum-likelihood shape (blue), production's pooled shape (orange) and the gauges' own
        (black; test 9), with the tested caps dashed. (b) RP100 level minus the gauge's convolution at
        the ratio gauges, r and tide factor left out, for the pooled shape and for the station's own
        shape with each cap (non-TC- and TC-dominated gauges; MAE solid, median dashed). (c) RP1000 at
        the stations with an own shape above 0.2, relative to production, against that shape.

        Reading: {n35} stations have an own shape above 0.35. At all gauges the RP100 MAE is
        {m.loc[caps[0], 'mae'] * 100:.1f} cm pooled, {m.loc['own, no cap', 'mae'] * 100:.1f} cm with the own
        shape, {m.loc['own, cap 0.35', 'mae'] * 100:.1f} cm with a cap of 0.35 and
        {m.loc['own, cap 0.2', 'mae'] * 100:.1f} cm with 0.2. The choice acts on RP1000 at the heavy-tailed
        stations (c).
        """)


def fig21_tc_mask(product: ProductDirs, dest: Path) -> None:
    sc = pd.read_parquet(_guesses(product) / "tc_mask_scores.parquet")
    variants = list(dict.fromkeys(sc.level))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, letter, label in zip(axes, "ab", ("TC-dominated gauges", "stations with a TC part")):
        y = np.arange(len(variants))
        for k, (rp, color) in enumerate(((10, BLUE), (100, ORANGE))):
            s = sc[(sc.gauges == label) & (sc.rp == rp)].set_index("level").reindex(variants)
            ax.barh(y + (k - 0.5) * 0.38, s["median"] * 100, 0.36, color=color, label=f"RP{rp} median")
            ax.scatter(s["mae"] * 100, y + (k - 0.5) * 0.38, marker="|", s=120, color=INK,
                       label="MAE" if k == 0 else None)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set(yticks=y, yticklabels=variants, xlabel="station - gauge (cm)",
               title=f"{label} (n = {int(sc[(sc.gauges == label)].n.iloc[0])})")
        ax.title.set_fontsize(9)
        ax.invert_yaxis()
        ax.legend(frameon=False, fontsize=8)
        style_axes_muted(ax)
        panel_letters(ax, letter)
    fig.tight_layout()
    save_figure(fig, dest / "fig21_tc_mask.png")
    plt.close(fig)
    s = sc[(sc.gauges == "TC-dominated gauges") & (sc.rp == 100)].set_index("level")
    prod, bare = variants[0], variants[-1]
    describe(dest / "fig21_tc_mask.png", f"""
        The IBTrACS mask of production: at stations with a COAST-RP TC part, tidal cycles near a storm
        leave the ETC fit, so that a cyclone does not count in the ERA5 surge record and again in
        COAST-RP_TC. Bars: median of station minus gauge at RP10 and RP100 at the ratio gauges, r and
        tide factor left out; ticks: MAE. (a) TC-dominated gauges, (b) gauges whose station has a TC
        part. Every variant keeps production's raise of COAST-RP_TC (0.22 m, fitted with the production
        mask), except the last, which has neither mask nor raise.

        Reading: at RP100 the TC-dominated gauges' median / MAE are {s.loc[prod, 'median'] * 100:.0f} /
        {s.loc[prod, 'mae'] * 100:.0f} cm in production, {s.loc['no mask', 'median'] * 100:.0f} /
        {s.loc['no mask', 'mae'] * 100:.0f} cm without the mask and {s.loc[bare, 'median'] * 100:.0f} /
        {s.loc[bare, 'mae'] * 100:.0f} cm without mask and raise (cyclones then count twice).
        """)


def fig22_fes_rule(product: ProductDirs, dest: Path) -> None:
    g = _guesses(product)
    gauges = pd.read_parquet(g / "fes_rule_gauges.parquet").dropna()
    st = pd.read_parquet(g / "fes_rule_stations.parquet")
    f = st[st.atlas == "fes2014"].copy()
    d, i = BallTree(np.radians(gauges[["lat", "lon"]].to_numpy()), metric="haversine").query(
        np.radians(f[["lat", "lon"]].to_numpy()), k=1)
    f["gauge_km"], f["gauge_mhws_m"] = d[:, 0] * EARTH_RADIUS_KM, gauges.mhws_gauge_m.to_numpy()[i[:, 0]]
    f["gauge"] = gauges.index[i[:, 0]]
    near = f[f.gauge_km <= GUESS_NEAR_GAUGE_KM]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    ax = axes[0]
    e22 = gauges.mhws_fes2022_m - gauges.mhws_gauge_m
    e14 = gauges.mhws_fes2014_m - gauges.mhws_gauge_m
    flag = np.asarray(version_flag(gauges.mhws_fes2022_m, gauges.mhws_fes2014_m), dtype=bool)
    ax.scatter(e22[~flag], e14[~flag], s=8, color=MUTED, linewidths=0, label="rule silent")
    ax.scatter(e22[flag], e14[flag], s=40, color=ORANGE, label="rule fires")
    lim = (-1.5, 5.0)
    ax.plot(lim, lim, color=MUTED, linewidth=0.8)
    ax.set(xlim=lim, ylim=(-1.5, 1.5), xlabel="FES2022 - gauge MHWS (m)", ylabel="FES2014 - gauge MHWS (m)")
    ax.legend(frameon=False, fontsize=8)
    style_axes_muted(ax)
    panel_letters(ax, "a")
    ax = axes[1]
    for flagged, marker, label in ((True, "o", "rule"), (False, "^", "grown to neighbours")):
        s = near[near.rule_flag == flagged]
        ax.scatter(s.gauge_mhws_m, s.mhws_fes2022_m, marker=marker, s=30, color=BLUE, label=f"FES2022 ({label})")
        ax.scatter(s.gauge_mhws_m, s.mhws_fes2014_m, marker=marker, s=30, facecolor="none", edgecolor=ORANGE,
                   label=f"FES2014 ({label})")
    hi = float(near[["mhws_fes2022_m", "gauge_mhws_m"]].max().max()) * 1.05
    ax.plot([0, hi], [0, hi], color=MUTED, linewidth=0.8)
    ax.set(xlim=(0, hi), ylim=(0, hi), xlabel=f"nearest gauge MHWS (m), within {GUESS_NEAR_GAUGE_KM:.0f} km",
           ylabel="station MHWS (m)")
    for gauge, grp in near.groupby("gauge"):
        ax.annotate(gauge.split("-")[0].replace("_", " "), (grp.gauge_mhws_m.iloc[0], grp.mhws_fes2022_m.max()),
                    fontsize=7, color=INK, xytext=(3, 3), textcoords="offset points")
    ax.legend(frameon=False, fontsize=7)
    style_axes_muted(ax)
    panel_letters(ax, "b")
    ax = axes[2]
    far = f[f.gauge_km > GUESS_NEAR_GAUGE_KM]
    ax.scatter(far.mhws_fes2014_m, far.mhws_fes2022_m, s=25, color=INK)
    x = np.linspace(0, 7, 50)
    ax.plot(x, np.maximum(VERSION_RATIO * x, x + VERSION_DIFF_M), color=ORANGE, linewidth=1, label="rule boundary")
    ax.set(xlabel="FES2014 MHWS (m)", ylabel="FES2022 MHWS (m)", title=f"{len(far)} stations without a gauge")
    ax.title.set_fontsize(9)
    ax.legend(frameon=False, fontsize=8)
    style_axes_muted(ax)
    panel_letters(ax, "c")
    fig.tight_layout()
    save_figure(fig, dest / "fig22_fes_rule.png")
    plt.close(fig)
    n_rule, n_grown = int(f.rule_flag.sum()), int((~f.rule_flag).sum())
    describe(dest / "fig22_fes_rule.png", f"""
        The FES version rule (FES2014 where FES2022's MHWS exceeds it by a factor
        {VERSION_RATIO} and by {VERSION_DIFF_M} m) and its growth to neighbours on the same
        artefact. It sets FES2014 at {len(f)} stations ({n_rule} by the rule, {n_grown} by the
        growth). (a) At the {len(gauges)} GESLA gauges: FES2022 and FES2014 MHWS minus the gauge's
        own; orange where the rule would fire. (b) The FES2014 stations with a gauge within
        {GUESS_NEAR_GAUGE_KM:.0f} km: both atlases' MHWS at the station against the gauge's
        (circles: the rule, triangles: grown). (c) The FES2014 stations without such a gauge, with
        the rule's boundary.

        Reading: where the rule can be checked it is right: at the {int(flag.sum())} gauges where
        it fires (Juneau, Skagway, Port Alberni), FES2022 is 1.5-4.7 m too high and FES2014 within
        0.1 m (0.6 m at Juneau). The
        flagged stations near gauges sit with FES2014 at the gauge's level (Varangerfjord against
        Vardo 1.35 m, Le Crouesty, Karachi for Sonmiani, Kukup, Port Stanley for the Falklands).
        Sao Marcos Bay: the Ponta da Madeira gauge inside the bay reads 2.62 m, so the outer
        stations' FES2014 (2.1 m) is the plausible value, not FES2022 (3.2-3.8 m). One flag is
        wrong: at the Saguenay mouth the Tadoussac gauge (2.18 m) sides with FES2022 (2.65 m)
        over FES2014 (1.38 m). Without gauges (c), most flags are FES2022 artefacts of known
        basins (Magellan, Gulf of California, Ungava), but some sit in real macrotidal gulfs
        (Khambhat, Incheon) where neither atlas is checked.
        """)


def fig23_peak_offsets(product: ProductDirs, dest: Path) -> None:
    p = pd.read_parquet(_guesses(product) / "peaks.parquet")
    p = p[p.lat > PRODUCTION_MIN_LAT]
    off = p[p.offset_hr != 0]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    classes = pd.cut(p.form_factor, [0, 0.25, 1.5, 3, 100], labels=["semidiurnal", "mixed, mainly semid.",
                                                                     "mixed, mainly diurnal", "diurnal"])
    share = p.assign(off=p.offset_hr != 0, cls=classes).pivot_table(index="rp", columns="cls", values="off",
                                                                     aggfunc="mean", observed=True) * 100
    for (cls, color) in zip(share.columns, (BLUE, GREEN, ORANGE, INK)):
        ax.plot(np.arange(len(share)), share[cls], marker="o", color=color, label=str(cls))
    ax.set(xticks=np.arange(len(share)), xticklabels=share.index, xlabel="return period (y)",
           ylabel="hydrographs with the maximum off time 0 (%)")
    ax.legend(frameon=False, fontsize=8, title="tide (form factor)", title_fontsize=8)
    style_axes_muted(ax)
    panel_letters(ax, "a")
    ax = axes[1]
    ax.hist(off.offset_hr.clip(-60, 60), bins=np.arange(-60.5, 61, 1), color=BLUE)
    ax.set(xlabel="hours from time 0 to the maximum", ylabel="hydrographs")
    style_axes_muted(ax)
    panel_letters(ax, "b")
    ax = axes[2]
    ax.hist(off.excess_m.clip(0, 1.0), bins=50, color=BLUE)
    ax.set(xlabel="maximum minus the level at time 0 (m)", ylabel="hydrographs", yscale="log")
    style_axes_muted(ax)
    panel_letters(ax, "c")
    fig.tight_layout()
    save_figure(fig, dest / "fig23_peak_offsets.png")
    plt.close(fig)
    rp100 = p[p.rp == 100]
    hours = off.offset_hr.abs()
    day, cycle, hour = hours.between(23, 26).mean(), hours.between(11, 14).mean(), (hours <= 1).mean()
    describe(dest / "fig23_peak_offsets.png", f"""
        Hydrographs whose maximum is not at time 0, the high water the generator's surge is
        centred on. (a) Their share by return period and tidal type (form factor (K1 + O1) /
        (M2 + S2) of the FES tide). (b) Where the maximum falls instead. (c) How far it exceeds the
        level at time 0. Every maximum equals the RP level, which is what the SFINCS forcing and
        the volume cap use.

        Reading: {len(off) / len(p):.1%} of all hydrographs and {(rp100.offset_hr != 0).mean():.1%}
        at RP100 peak elsewhere, most often at RP2 in semidiurnal tides. In {day:.0%} the maximum is
        one day away (+-24.8 h), in {cycle:.0%} one tidal cycle (+-12.4 h), in {hour:.0%} within the hour around
        time 0: the window's centre high water is the median tide at the annual maxima, but a
        neighbouring high water (diurnal inequality, spring-neap cycle) is higher, and the slowly
        varying surge lifts it above the centre. Half of them exceed the time-0 level by less
        than {off.excess_m.median() * 100:.1f} cm, 99% by less than {off.excess_m.quantile(0.99) * 100:.0f} cm.
        The event stays physical: the storm's maximum lands on the highest high water within it,
        and the maximum is the RP level in every case.
        """)


TC_RAISE_M = 0.223  # tc_shifts.csv, basin "all"


def fig24_datum_terms(processed: Path, dest: Path) -> None:
    mdt = xr.open_dataset(processed / "MDT_mapped_on_coastal_points.nc")
    coast = xr.open_dataset(processed / "COAST-RP_preprocessed.nc")
    product = xr.open_dataset(processed / "GFM_storm_tide_levels_preprocessed.nc")
    # The product's coastline nodes follow the COAST-RP stations.
    stations = slice(0, coast.sizes["stations"])
    shift = mdt.MDT_convention_shift.values[stations] * mdt.MDT_convention_shift.attrs["applied_to_scenario_files"]
    if not np.array_equal(mdt.station_x_coordinate.values[stations], coast.station_x_coordinate.values):
        raise ValueError("the first stations of the MDT file are not COAST-RP's")
    t = pd.DataFrame({"lon": coast.station_x_coordinate.values, "lat": coast.station_y_coordinate.values,
                      "mdt": mdt.MDT.values[stations] + shift, "shift": shift,
                      "offset": mdt.SLR_baseline_offset.values[stations],
                      "level_change": product.storm_tide_rp_0100.values[stations] - coast.storm_tide_rp_0100.values})
    t = t[t.lat > PRODUCTION_MIN_LAT]
    t["change"] = t.level_change + t.offset
    unchanged = int((t.level_change.abs() < 1e-4).sum())
    raised = int((t.level_change - TC_RAISE_M).abs().lt(1e-3).sum())
    panels = (("mdt", Normalize(-1.5, 1.5), "MDT as added: MSL above the DEM's geoid (m)",
               [-1.5, -0.75, 0, 0.75, 1.5]),
              ("offset", Normalize(-0.12, 0.12), "2020 offset, MSL rise 1995-2014 to 2020 (m)",
               [-0.12, -0.06, 0, 0.06, 0.12]),
              ("change", Normalize(-0.5, 0.5), "RP100 level + 2020 offset, product - COAST-RP (m)",
               [-0.5, -0.25, 0, 0.25, 0.5]))
    fig = plt.figure(figsize=(10, 19))
    for k, (col, norm, label, ticks) in enumerate(panels):
        v = t[col].dropna()
        v = v.iloc[np.argsort(np.abs(v.to_numpy()))]
        ax = fig.add_axes([0.02, 0.775 - k * 0.235, 0.96, 0.2], projection=MAP_PROJ)
        ax.set_global()
        _land(ax)
        sc = ax.scatter(t.loc[v.index, "lon"], t.loc[v.index, "lat"], c=v, s=3, cmap="RdBu_r", norm=norm,
                        linewidths=0, transform=PC, zorder=2)
        ax.spines["geo"].set_edgecolor(MUTED)
        panel_letters(ax, "abc"[k])
        cax = fig.add_axes([0.25, 0.765 - k * 0.235, 0.5, 0.007])
        cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="both")
        cb.ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        cb.set_ticks(ticks, labels=[f"{x:g}" for x in ticks])
        cb.set_label(label)
    ax = fig.add_axes([0.1, 0.05, 0.85, 0.18])
    for col, color, name in (("offset", GREEN, "2020 offset"), ("level_change", BLUE, "product - COAST-RP"),
                             ("change", INK, "total change")):
        x = np.sort(t[col].dropna().to_numpy())
        ax.plot(x, np.arange(1, x.size + 1) / x.size, color=color, linewidth=2, label=name)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set(xlim=(-0.8, 0.8), xlabel="RP100 at SLR 0 (m)", ylabel="share of stations")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    style_axes_muted(ax)
    panel_letters(ax, "d")
    save_figure(fig, dest / "fig24_datum_terms.png")
    plt.close(fig)
    q = t[["mdt", "shift", "offset", "level_change", "change"]].quantile([0.05, 0.5, 0.95])
    describe(dest / "fig24_datum_terms.png", f"""
        The terms that turn a storm-tide level (above local MSL) into the total level of the
        WL_scenarios files, at the {len(t):,} stations north of 60 S: total = storm tide + MDT +
        2020 offset + SLR fingerprint (`preparation/prepare_boundary_conditions.py`). (a) The mean
        dynamic topography as added: CNES-CLS22 (1993-2012 mean), converted to the level surface and tide
        system of the DEM, which is on XGM2019e (docs/methods_01 §4; conversion {q['shift'][0.5]:.2f} m at the
        median station, {q['shift'][0.05]:.2f} to {q['shift'][0.95]:.2f} m). (b)
        The 2020 offset: AR6's global-mean rise from 1995-2014 to 2020 (0.049 m), spread regionally
        with the SLR fingerprint, so that SLR 0 means the sea level of 2020 rather than of the MDT
        epoch. (c) The RP100 level of the product plus the 2020 offset, minus COAST-RP's level; the MDT
        is not part of the difference. (d) Distribution of the change and its two parts.

        Reading: the MDT spans {q.mdt[0.05]:.2f} to {q.mdt[0.95]:.2f} m (5-95%), highest in the
        Indo-Pacific warm pool and lowest in the North Atlantic, the Arctic and the Southern Ocean;
        it is the largest datum term. The offset is {q.offset[0.5] * 100:.1f} cm at the median
        station ({q.offset[0.05] * 100:.1f} to {q.offset[0.95] * 100:.1f} cm): near zero or negative
        where land still rises after the last glaciation (Hudson Bay, the Baltic, Alaska), above the
        global 4.9 cm on the US Gulf and Atlantic coasts and in South-east Asia. The change is dominated by the
        storm-tide product (median {q.level_change[0.5] * 100:+.1f} cm, 5-95% {q.level_change[0.05]:+.2f}
        to {q.level_change[0.95]:+.2f} m, its pattern as in fig12); the offset adds a few centimetres
        almost everywhere (median total {q.change[0.5] * 100:+.1f} cm). The step at +{TC_RAISE_M:.2f} m in (d) is
        tropical stations where COAST-RP's TC part alone sets RP100: the product raises it by this much
        ({raised:,} stations within 1 mm). {unchanged:,} stations equal COAST-RP within 0.1 mm, the 15 GTSM fallbacks among them.
        """)


def fig25_long_record(product: ProductDirs, dest: Path) -> None:
    d = pd.read_parquet(_guesses(product) / "long_record" / "long_record.parquet")
    tc = d.tc_part.to_numpy()
    fig = plt.figure(figsize=(17, 5.0))
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.6])
    ax = fig.add_subplot(grid[0])
    for sel, color, label in ((~tc, MUTED, "no TC part"), (tc, ORANGE, "TC part")):
        ax.scatter(d.short_gpd_shape_mle[sel], d.gpd_shape_mle[sel], s=3, color=color, linewidths=0, alpha=0.5,
                   label=label)
    lim = (-0.8, 1.2)
    ax.plot(lim, lim, color=INK, linewidth=0.6)
    for v in (0.35,):
        ax.axvline(v, color=GRID, linewidth=0.8)
        ax.axhline(v, color=GRID, linewidth=0.8)
    ax.set(xlim=lim, ylim=lim, xlabel="GPD shape (MLE), 1979-2024", ylabel="GPD shape (MLE), 1950-2024")
    ax.legend(frameon=False, fontsize=8, markerscale=4)
    style_axes_muted(ax)
    panel_letters(ax, "a")
    ax = fig.add_subplot(grid[1])
    bins = np.linspace(-1.0, 1.0, 81)
    for sel, color, label in ((~tc, MUTED, "no TC part"), (tc, ORANGE, "TC part")):
        ax.hist((d.rp1000_m - d.short_rp1000_m)[sel].clip(-1, 1), bins=bins, color=color, alpha=0.6, label=label)
    ax.set(xlabel="RP1000 level, 1950-2024 minus 1979-2024 (m; clipped at +-1)", ylabel="stations")
    ax.legend(frameon=False, fontsize=8)
    style_axes_muted(ax)
    panel_letters(ax, "b")
    ax = fig.add_subplot(grid[2], projection=MAP_PROJ)
    ratio = d.early_skew_rp10_m / d.late_skew_rp10_m
    cell = pd.DataFrame({"lon": (d.lon // 5) * 5 + 2.5, "lat": (d.lat // 5) * 5 + 2.5, "r": ratio}).dropna()
    cell = cell.groupby(["lon", "lat"]).r.median().reset_index()
    _land(ax)
    sc = ax.scatter(cell.lon, cell.lat, c=cell.r, s=9, cmap="RdBu_r", norm=Normalize(0.8, 1.2), transform=PC)
    ax.set_global()
    fig.colorbar(sc, ax=ax, shrink=0.8, label="skew-surge RP10, 1950-1978 / 1979-2024")
    panel_letters(ax, "c")
    fig.tight_layout()
    save_figure(fig, dest / "fig25_long_record.png")
    plt.close(fig)
    a, b = d.short_gpd_shape_mle > 0.35, d.gpd_shape_mle > 0.35
    describe(dest / "fig25_long_record.png", f"""
        Every product station rebuilt on GTSM-ERA5 1979-2024 under production's rules (IBTrACS
        mask, shape pooled over 300 km from 1979-2024 fits, the same gauge ratio r), against
        production's 1950-2024. (a) Each station's own maximum-likelihood GPD shape of the declustered
        skew surges, 1979-2024 against 1950-2024 (grey lines: 0.35). Stations with a COAST-RP TC part: {int(a[tc].sum())}
        shapes above 0.35 in 46 years, {int(b[tc].sum())} in 75 years, {int((a & b)[tc].sum())} in both;
        without a TC part {int(a[~tc].sum())} and {int(b[~tc].sum())}. (b) Change of the product's RP1000
        level (median |change| {(d.rp1000_m - d.short_rp1000_m).abs().median():.3f} m). (c) Median per 5-degree cell of the ratio of the
        skew-surge RP10, outside the mask, fitted to 1950-1978 and to 1979-2024 (ERA5 before and after satellite
        assimilation; median {np.nanmedian(ratio):.3f}).
        """)


def fig26_pooled_shape(product: ProductDirs, dest: Path) -> None:
    g = _guesses(product) / "pooled_shape"
    st = pd.read_parquet(g / "stations.parquet")
    sc = pd.read_parquet(g / "scores.parquet")
    radii = [0, 100, 300, 1000]
    x = np.arange(len(radii))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1, 1, 1.3]})
    ax = axes[0]
    for sel, color, label in ((~st.tc_part, MUTED, "no TC part"), (st.tc_part, ORANGE, "TC part")):
        s = st[sel]
        dd = [np.abs(s[f"shape_{km}km_full"] - s[f"shape_{km}km_late"]) for km in radii]
        ax.plot(x, [v.median() for v in dd], "o-", color=color, label=f"{label}, median")
        ax.plot(x, [v.quantile(0.9) for v in dd], "o--", color=color, label=f"{label}, p90")
    ax.set(xlabel="pooling radius (km; 0 = station alone)", ylabel="|shape 1950-2024 - shape 1979-2024|")
    ax.set_xticks(x, [str(r) for r in radii])
    ax.legend(frameon=False, fontsize=8)
    style_axes_muted(ax)
    panel_letters(ax, "a")
    ax = axes[1]
    for sel, color, label in ((~st.tc_part, MUTED, "no TC part"), (st.tc_part, ORANGE, "TC part")):
        s = st[sel]
        ax.plot(x, [(s[f"shape_{km}km_full"] > 0.35).sum() for km in radii], "o-", color=color, label=label)
    ax.axhline(0, color=GRID, linewidth=0.8)
    ax.set(xlabel="pooling radius (km; 0 = station alone)", ylabel="stations with shape > 0.35 (1950-2024)")
    ax.set_xticks(x, [str(r) for r in radii])
    ax.legend(frameon=False, fontsize=8)
    style_axes_muted(ax)
    panel_letters(ax, "b")
    ax = axes[2]
    levels = sc.level.unique().tolist()
    y = np.arange(len(levels))
    for k, (grp, color) in enumerate((("non-TC-dominated gauges", MUTED), ("TC-dominated gauges", ORANGE))):
        s = sc[(sc.gauges == grp) & (sc.rp == 100)].set_index("level").reindex(levels)
        ax.barh(y + (k - 0.5) * 0.38, s.mae, height=0.36, color=color, label=grp)
    ax.set_yticks(y, levels, fontsize=7)
    ax.invert_yaxis()
    ax.set(xlabel="RP100 MAE against the gauges (m)", xlim=(0, 0.5))
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    style_axes_muted(ax)
    panel_letters(ax, "c")
    fig.tight_layout()
    save_figure(fig, dest / "fig26_pooled_shape.png")
    plt.close(fig)
    describe(dest / "fig26_pooled_shape.png", f"""
        GPD shape pooled over neighbouring stations, on 1950-2024 with the IBTrACS mask (cycles within
        300 km and 24 h of a tropical storm >= 34 kt, or anywhere on a track with no wind on record,
        leave the extratropical fit). A station's pooled shape maximises the summed profile
        likelihood of the stations within the radius; the scale stays per station. (a) How much a
        station's shape changes when 1950-1978 is added (stability against single storms).
        (b) Stations whose shape exceeds 0.35 ({len(st)} stations). (c) RP100 MAE at the ratio
        gauges (r and tide factor left out) for production (300 km), other radii, and each station's own
        shape with and without a cap of 0.35.
        """)


def fig27_tide_correction(product: ProductDirs, dest: Path) -> None:
    g = _guesses(product) / "tide_correction"
    gt = pd.read_parquet(g / "gauges.parquet")
    sc = pd.read_parquet(g / "scores.parquet")
    fig, axes = plt.subplots(1, 3, figsize=(16, 7.0))
    lim = (0.02, 12.0)
    for ax, col, letter, label in ((axes[0], "amp_fes_m", "a", "FES at the gauge"),
                                   (axes[1], "amp_corrected_25km_m", "b", "FES at the gauge, corrected within 25 km")):
        far = gt.near_km > 10
        ax.scatter(gt.amp_gauge_m[~far], gt[col][~far], s=5, color=MUTED, linewidths=0, label="gauge <= 10 km from a station")
        ax.scatter(gt.amp_gauge_m[far], gt[col][far], s=7, color=BLUE, linewidths=0, label="gauge > 10 km from a station")
        ax.plot(lim, lim, color=INK, linewidth=0.6)
        for f in (0.75, 1.25):
            ax.plot(lim, np.multiply(lim, f), color=GRID, linewidth=0.8)
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="gauge tide amplitude (m)",
               ylabel=f"{label} (m)")
        ax.legend(frameon=False, fontsize=8, markerscale=2, loc="upper left")
        style_axes_muted(ax)
        panel_letters(ax, letter)
    ax = axes[2]
    km = np.array([10, 25, 50, 100, 200])
    groups = (("all", INK, "all gauges"), ("gauge tide > 2 m", ORANGE, "macrotidal gauges"),
              ("> 10 km from a station", BLUE, "gauges > 10 km from a station"))
    paths = (("o", 0, "FES at the gauge", "FES at the gauge, corrected within {} km"),
             ("D", 1, "station IDW (current forcing)", "station IDW, stations corrected within {} km"))
    production_km = 25
    ax.axvline(production_km, color=GRID, linewidth=4, zorder=0)
    ax.text(production_km, 1.0, "production", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=7, color=MUTED)
    for g, (grp, color, _) in enumerate(groups):
        s = sc[sc.gauges == grp].set_index("tide").mae_m
        for marker, side, before, after in paths:
            x = km * 1.055 ** (3 * side + g - 2.5)  # circles left, diamonds right of the radius, by subset
            y0, y1 = np.full(len(km), s[before]), np.array([s[after.format(k)] for k in km])
            for xk, a0, a1 in zip(x, y0, y1):
                ax.annotate("", xy=(xk, a1), xytext=(xk, a0),
                            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 0.8, "shrinkA": 4, "shrinkB": 4,
                                        "mutation_scale": 7})
            ax.plot(x, y0, marker, color=color, markerfacecolor="white", markersize=6, linestyle="none", zorder=3)
            ax.plot(x, y1, marker, color=color, markersize=6, linestyle="none", zorder=3)
    ax.set(xscale="log", xlabel="kriging radius (km)", ylabel="tide amplitude MAE (m)")
    ax.set_xticks(km, [str(k) for k in km])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    n = sc.groupby("gauges").n.first()
    subsets = [Line2D([], [], color=color, linewidth=2.5, label=f"{label} (n = {n[grp]:,})") for grp, color, label in groups]

    def _pair(marker):
        return [Line2D([], [], color=MUTED, marker=marker, markerfacecolor=face, linestyle="none", markersize=6,
                       label=lab) for face, lab in (("white", "uncorrected"), (MUTED, "kriging-corrected"))]
    for k, (handles, title, x, y) in enumerate((
            (subsets, "gauge subset", -0.02, -0.15),
            (_pair("D"), "FES corrected at the stations,\nIDW to the gauge (production)", 0.64, -0.15),
            (_pair("o"), "FES corrected at the gauge", 0.64, -0.36))):
        leg = ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(x, y),
                        title=title, title_fontsize=8, alignment="left")
        if k < 2:
            ax.add_artist(leg)
    style_axes_muted(ax)
    panel_letters(ax, "c")
    fig.tight_layout()
    save_figure(fig, dest / "fig27_tide_correction.png")
    plt.close(fig)
    a = sc[sc.gauges == "all"].set_index("tide").mae_m
    big = sc[sc.gauges == "gauge tide > 2 m"].set_index("tide").mae_m
    describe(dest / "fig27_tide_correction.png", f"""
        Scaling the FES tide by the gauge/FES amplitude ratio kriged from nearby gauges cuts the tide
        error that reaches the coast from {a['station IDW (current forcing)']:.3f} to
        {a['station IDW, stations corrected']:.3f} m (mean absolute error at {len(gt):,} gauges, each
        left out), and from {big['station IDW (current forcing)']:.2f} to
        {big['station IDW, stations corrected']:.2f} m at macrotidal gauges (tide amplitude above 2 m).

        Gauges: usable coastal GESLA sites (first two years of each record, least-squares M2, S2, N2,
        K1, O1 and M4; records that dry at low water, are sparse, or exceed a 20 m range are left
        out). Tide amplitude = the sum of the M2, S2, N2, K1 and O1 amplitudes. (a) FES at the gauge
        (the atlas of the nearest station) against the gauge; grey lines at ±25%; blue: gauges more
        than 10 km from the nearest station. (b) The same, scaled by the gauge/FES ratio kriged from
        the other gauges within 25 km (the gauge and its site left out).

        (c) Mean absolute error of the tide amplitude. Colours are gauge subsets: all gauges;
        macrotidal gauges (tide amplitude above 2 m), where the tide dominates the storm-tide level;
        and gauges whose nearest station is more than 10 km away, where interpolation adds error.
        Diamonds: FES at the product's stations, interpolated to the gauge (inverse distance, 5
        nearest stations), the tide the flood model receives; circles: FES at the gauge itself. Open
        markers are uncorrected, filled markers kriging-corrected with the gauges within the radius on
        the x-axis; arrows show the effect of the correction. The filled diamond's distance above the
        filled circle of the same radius is the error the interpolation from the stations adds.
        Production corrects within 25 km (grey band). All gauges, 25 km: from the stations
        {a['station IDW (current forcing)']:.3f} m uncorrected, {a['station IDW, stations corrected']:.3f} m
        corrected; at the gauge {a['FES at the gauge']:.3f} m uncorrected,
        {a['FES at the gauge, corrected within 25 km']:.3f} m corrected.
        """)


def fig28_tile_interpolation(product: ProductDirs, dest: Path) -> None:
    t = pd.read_parquet(_guesses(product) / "tile_interpolation" / "gauges.parquet")
    variants = {"current": "IDW of station levels (current)", "current_tide_corrected": "same, station tides corrected",
                "decomposed": "IDW surge + local FES tide", "decomposed_tide_corrected": "same, local tide corrected"}
    groups = {"all gauges": np.ones(len(t), bool), "station > 5 km away": (t.station_km > 5).to_numpy(),
              "tide correction > 10%": ((t.tide_factor - 1).abs() > 0.1).to_numpy()}
    colors = (MUTED, INK, ORANGE, BLUE)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, rp, letter in ((axes[0], 2, "a"), (axes[1], 100, "b")):
        x = np.arange(len(groups))
        for k, (col, label) in enumerate(variants.items()):
            mae = [(t[f"{col}_rp{rp}_m"] - t[f"gauge_rp{rp}_m"])[sel].abs().mean() for sel in groups.values()]
            ax.bar(x + (k - 1.5) * 0.2, mae, width=0.19, color=colors[k], label=label)
        ax.set_xticks(x, [f"{g}\n(n = {int(s.sum())})" for g, s in groups.items()], fontsize=8)
        ax.set(ylabel=f"RP{rp} MAE against the gauges (m)")
        style_axes_muted(ax)
        panel_letters(ax, letter)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save_figure(fig, dest / "fig28_tile_interpolation.png")
    plt.close(fig)
    describe(dest / "fig28_tile_interpolation.png", f"""
        Test 4, how the coastline level between stations is formed, at the {len(t)} ratio gauges.
        Current: inverse-distance weighting (k = 5, power 3) of the nearest stations' RP levels.
        Decomposed: the same weighting of the stations' skew-surge distributions (quantiles and GPD
        parameters averaged), convolved with the FES tide at the gauge. Each with the gauge tide
        correction (median gauge/FES amplitude ratio of the gauges within 25 km, the gauge's own site
        left out) on the stations' or the local tide. The stations' r and surge models are
        production's. The gauges lie {t.station_km.median():.1f} km (median) and at most
        {t.station_km.max():.0f} km from a station, so the estuary heads far from any station are
        not tested here (fig27 tests the tide alone there). (a) RP2, (b) RP100.
        """)


PROCESSED_FIGURES = {"fig24": fig24_datum_terms}
FIGURES = {"fig01": fig01_tide_scatter, "fig02": fig02_tide_ratio_maps, "fig03": fig03_constituents,
           "fig04": fig04_fes_versions, "fig05": fig05_basin_heads, "fig06": fig06_rule_sensitivity,
           "fig07": fig07_coast_rp_regions, "fig08": fig08_profiles_by_rp, "fig09": fig09_surge_by_rp,
           "fig10": fig10_generator_acceptance, "fig11": fig11_generator_profiles}
UNCERTAINTY_COMPONENTS = {"surge_signal": ("gauge ratio r (surge signal)", BLUE), "sampling_pooled": ("GPD sampling", GREEN),
                          "tide": ("tide (FES)", "#8e5bd0"), "tc": ("TC part", ORANGE), "record": ("record length", MUTED)}
RANGE_GROUPS = ["(0.0, 1.0]", "(1.0, 2.0]", "(2.0, 4.0]", "(4.0, 20.0]"]


def _range_bars(ax, df: pd.DataFrame, col: str, offset: float, color: str, label: str) -> None:
    for k, grp in enumerate(RANGE_GROUPS):
        e = df.loc[df.range_class == grp, col].dropna()
        if len(e):
            ax.plot([k + offset] * 2, e.quantile([0.1, 0.9]), color=color, linewidth=1.2)
            ax.plot(k + offset, e.median(), "o", color=color, markersize=5, label=label if k == 0 else None)


def fig29_level_uncertainty(product: ProductDirs, dest: Path) -> None:
    st = pd.read_parquet(_guesses(product) / "uncertainty" / "stations.parquet")
    fig = plt.figure(figsize=(16, 8.4))
    norm = LogNorm(0.01, 1.0)
    panels = (("combined_m", "combined (root sum of squares)"), ("surge_signal_m", "gauge ratio r"),
              ("sampling_pooled_m", "GPD sampling, pooled shape"), ("tide_m", "tide (FES vs gauges)"),
              ("tc_m", "TC part (where it dominates RP100)"))
    for n, (col, title) in enumerate(panels):
        ax = fig.add_subplot(2, 3, n + 1, projection=MAP_PROJ)
        _land(ax)
        sc = ax.scatter(st.lon, st.lat, c=st[col].clip(lower=0.01), s=1.5, cmap="YlOrRd", norm=norm, transform=PC,
                        linewidths=0)
        ax.set_global()
        ax.set_title(f"({'abcde'[n]}) {title}: median {st[col].median():.2f} m", fontsize=9)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.14, wspace=0.04, hspace=0.12)
    cax = fig.add_axes([0.06, 0.07, 0.55, 0.018])
    fig.colorbar(sc, cax=cax, orientation="horizontal", label="RP100 level uncertainty (m)")
    ax = fig.add_subplot(2, 3, 6, projection=MAP_PROJ)
    _land(ax)
    cell = pd.DataFrame({"lon": (st.lon // 5) * 5 + 2.5, "lat": (st.lat // 5) * 5 + 2.5, "d": st.dominant})
    cell = cell.groupby(["lon", "lat"]).d.agg(lambda s: s.value_counts().index[0]).reset_index()
    for key, (label, color) in UNCERTAINTY_COMPONENTS.items():
        s = cell[cell.d == key]
        ax.scatter(s.lon, s.lat, s=14, marker="s", color=color, transform=PC, label=f"{label} ({len(s)} cells)")
    ax.set_global()
    ax.set_title("(f) largest component per 5-degree cell (most stations)", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.02), ncol=2)
    save_figure(fig, dest / "fig29_level_uncertainty.png")
    plt.close(fig)
    q = st[[f"{c}_m" for c in ("sampling_station", *UNCERTAINTY_COMPONENTS, "combined")]].quantile([0.5, 0.9]).round(3)
    share = st.dominant.value_counts(normalize=True).round(2)
    describe(dest / "fig29_level_uncertainty.png", f"""
        Uncertainty of the RP100 storm-tide level at {len(st)} product stations, by source (m; one
        standard error or a typical absolute error; boundary_uncertainty.py).
        (b) Gauge ratio r: the leave-one-out error of r at the ratio gauges around the station
        (median of the 5 nearest within 500 km; beyond, that of the gauges with fewer than 3
        neighbours), times the surge part of the level (RP100 ETC level - MHWS). (c) GPD sampling on
        1950-2024 with the IBTrACS mask and the 300 km pooled shape: delta method on the return
        level, the scale's variance given the shape plus the pooled shape's profile-likelihood
        standard error. (d) Tide: relative amplitude error of the tide gauges around the station
        (gauge-corrected where a gauge corrects the station through water, FES otherwise) times MHWS.
        (e) TC part: the |RP100 error| of the TC-dominated gauges nearby (r and tide factor left out),
        at stations where the TC part dominates RP100. (a) Root sum of squares of (b)-(e) and the record-length
        change (|RP100 1950-2024 - 1979-2024|, every station rebuilt under
        production's rules). (f) The largest component per 5-degree cell.
        Medians / p90 (m): r {q.loc[0.5, 'surge_signal_m']} / {q.loc[0.9, 'surge_signal_m']},
        sampling pooled {q.loc[0.5, 'sampling_pooled_m']} / {q.loc[0.9, 'sampling_pooled_m']}
        (per-station shape {q.loc[0.5, 'sampling_station_m']} / {q.loc[0.9, 'sampling_station_m']}),
        tide {q.loc[0.5, 'tide_m']} / {q.loc[0.9, 'tide_m']}, TC {q.loc[0.5, 'tc_m']} / {q.loc[0.9, 'tc_m']},
        record {q.loc[0.5, 'record_m']} / {q.loc[0.9, 'record_m']}, combined {q.loc[0.5, 'combined_m']} /
        {q.loc[0.9, 'combined_m']}. Largest component (share of stations): r {share.get('surge_signal', 0)},
        TC {share.get('tc', 0)}, tide {share.get('tide', 0)}, sampling {share.get('sampling_pooled', 0)},
        record {share.get('record', 0)}.
        """)


def fig30_surge_accuracy(product: ProductDirs, dest: Path) -> None:
    g = pd.read_parquet(_guesses(product) / "uncertainty" / "gauges_surge.parquet")
    fig = plt.figure(figsize=(16, 8.4))
    ax = fig.add_subplot(2, 2, 1, projection=MAP_PROJ)
    _land(ax)
    sc = ax.scatter(g.lon, g.lat, c=g.ratio_fes, s=10, cmap="RdBu_r", norm=LogNorm(0.5, 2.0), transform=PC,
                    linewidths=0.2, edgecolors=INK)
    ax.set_global()
    fig.colorbar(sc, ax=ax, shrink=0.7, label="r = gauge / GTSM-on-FES skew surge, RP10")
    panel_letters(ax, "a")
    ax = fig.add_subplot(2, 2, 2)
    classes = ["no_tc", "etc_with_tc", "tc_dominated"]
    for k, (col, color, label) in enumerate((("coast_rp", MUTED, "COAST-RP"), ("raw", ORANGE, "GTSM, r = 1, no TC"),
                                             ("product", BLUE, "product (r, tide factor left out)"))):
        for j, cls in enumerate(classes):
            e = g.loc[g.station_class == cls, f"{col}_rp100_err_m"]
            x = j + (k - 1) * 0.18
            ax.plot([x, x], e.quantile([0.1, 0.9]), color=color, linewidth=1.4)
            ax.plot(x, e.median(), "o", color=color, markersize=5, label=label if j == 0 else None)
    ax.axhline(0, color=GRID, linewidth=0.8)
    ax.set_xticks(range(3), [f"{c}\n(n = {(g.station_class == c).sum()})" for c in classes])
    ax.set(ylabel="RP100 level - gauge (m): median, p10-p90")
    ax.legend(frameon=False, fontsize=8)
    style_axes_muted(ax)
    panel_letters(ax, "b")
    ax = fig.add_subplot(2, 2, 3)
    bins = np.linspace(-0.8, 0.8, 41)
    for sel, color, label in ((g.neighbours >= 3, BLUE, "3 or more gauges near"),
                              (g.neighbours < 3, ORANGE, "fewer than 3 (covariate fallback)")):
        ax.hist(g.r_loo_err[sel].clip(-0.8, 0.8), bins=bins, color=color, alpha=0.6,
                label=f"{label}: n {int(sel.sum())}, MAE {g.r_loo_err[sel].abs().mean():.2f}")
    ax.set(xlabel="r predicted without the gauge / gauge's r - 1", ylabel="gauges")
    ax.legend(frameon=False, fontsize=8)
    style_axes_muted(ax)
    panel_letters(ax, "c")
    ax = fig.add_subplot(2, 2, 4)
    size = g.groupby("region").size()
    keep = size[size >= 10].index
    order = g[g.region.isin(keep)].groupby("region").raw_rp100_err_m.median().sort_values().index
    y = np.arange(len(order))
    for col, color, label, off in (("raw_rp100_err_m", ORANGE, "GTSM, r = 1, no TC", -0.15),
                                   ("product_rp100_err_m", BLUE, "product (r, tide factor left out)", 0.15)):
        s = g.groupby("region")[col].quantile([0.1, 0.5, 0.9]).unstack().loc[order]
        ax.hlines(y + off, s[0.1], s[0.9], color=color, linewidth=1.4)
        ax.plot(s[0.5], y + off, "o", color=color, markersize=5, label=label)
    ax.axvline(0, color=GRID, linewidth=0.8)
    ax.set_yticks(y, [f"{r} ({size[r]})" for r in order], fontsize=7)
    ax.set(xlabel="RP100 level - gauge (m): median, p10-p90")
    ax.legend(frameon=False, fontsize=8)
    style_axes_muted(ax)
    panel_letters(ax, "d")
    fig.tight_layout()
    save_figure(fig, dest / "fig30_surge_accuracy.png")
    plt.close(fig)
    r = g.ratio_fes
    describe(dest / "fig30_surge_accuracy.png", f"""
        Accuracy of the GTSM-ERA5 surge signal at the {len(g)} ratio gauges (>= 20 complete years since
        1979, <= 10 km from a GTSM station). (a) r = the gauge's skew surge at RP10 / GTSM's skew surge
        on the FES tide at RP10: median {r.median():.2f}, p10-p90 {r.quantile(0.1):.2f}-{r.quantile(0.9):.2f};
        GTSM-ERA5 underestimates the surge at {(r > 1).mean():.0%} of the gauges. (b) RP100 level minus
        the gauge's (test 9 convolution of its own skew surges on its own tide), by gauge class:
        COAST-RP, GTSM alone (r = 1, no TC part) and the product with r and the tide factor left out. (c) How well r is
        predicted where there is no gauge: r from the neighbouring gauges, or the covariate power law
        where fewer than 3 lie within 500 km (gauge left out of both), against the gauge's own. (d) GTSM alone and the product by AR6 region (>= 10 gauges).
        """)


def fig31_duration_uncertainty(product: ProductDirs, dest: Path) -> None:
    u = _guesses(product) / "uncertainty"
    d = pd.read_parquet(u / "gauges_duration.parquet")
    st = pd.read_parquet(u / "stations.parquet")
    label = {"t025": "T(0.25)", "t05": "T(0.5)"}
    fig = plt.figure(figsize=(16, 8.4))
    sites = d[d.rp == 2].drop_duplicates("file_name")
    for n, f in enumerate(("t025", "t05")):
        ax = fig.add_subplot(2, 2, n + 1)
        _range_bars(ax, d[d.rp == 2], f"{f}_err_rel", -0.24, BLUE, "product RP2 / gauge events - 1")
        _range_bars(ax, d[d.rp == 100], f"{f}_err_rel", -0.08, ORANGE, "product RP100 / gauge events - 1")
        _range_bars(ax, sites.assign(v=sites[f"gtsm_{f}_median_hr"] / sites[f"gesla_{f}_median_hr"] - 1), "v",
                    0.08, GREEN, "GTSM / gauge annual maxima - 1")
        _range_bars(ax, sites, f"gesla_{f}_iqr_rel", 0.24, MUTED, "gauge event spread (IQR / median)")
        ax.axhline(0, color=GRID, linewidth=0.8)
        ax.set_xticks(range(len(RANGE_GROUPS)), [f"MHWS {g} m" for g in RANGE_GROUPS], fontsize=8)
        ax.set(ylabel=f"{label[f]}: relative (median, p10-p90)", ylim=(-1, 1.5))
        if n == 0:
            ax.legend(frameon=False, fontsize=7)
        style_axes_muted(ax)
        panel_letters(ax, "ab"[n])
    for n, f in enumerate(("t025", "t05")):
        ax = fig.add_subplot(2, 2, n + 3, projection=MAP_PROJ)
        _land(ax)
        ratio = st[f"rp100_{f}_hr"] / st[f"coast_hg_{f}_hr"]
        sc = ax.scatter(st.lon, st.lat, c=ratio, s=1.5, cmap="RdBu_r", norm=LogNorm(0.25, 4.0), transform=PC,
                        linewidths=0)
        ax.set_global()
        fig.colorbar(sc, ax=ax, shrink=0.7, label=f"product RP100 / COAST-HG, {label[f]}")
        panel_letters(ax, "cd"[n])
    fig.tight_layout()
    save_figure(fig, dest / "fig31_duration_uncertainty.png")
    plt.close(fig)
    r2, r100 = d[d.rp == 2], d[d.rp == 100]
    describe(dest / "fig31_duration_uncertainty.png", f"""
        Uncertainty of the hydrograph durations T(0.25) and T(0.5): hours the level stays within 25% /
        50% of its peak (above MSL) of the peak. (a, b) By MHWS class at the GESLA gauges: the
        production generator (13-h smoothed GTSM surge shape of the 1950-2024 record on the FES tide) at RP2 ({r2.file_name.nunique()}
        sites) and RP100 ({r100.file_name.nunique()} sites) against the median of the gauge's own events
        in the same RP window; GTSM-ERA5's annual-maximum events against the gauge's; and the spread of
        the gauge's annual maxima (IQR / median), the natural event-to-event variability around any
        design shape. Generator RP2 median T(0.25) {r2.t025_err_rel.median():+.0%} (MAE
        {r2.t025_err_rel.abs().mean():.0%}), T(0.5) {r2.t05_err_rel.median():+.0%}; RP100 T(0.25)
        {r100.t025_err_rel.median():+.0%} (MAE {r100.t025_err_rel.abs().mean():.0%}; the gauge medians rest
        on few events). (c, d) Product RP100 against COAST-HG per station (log scale): the method choice
        alone.
        """)


PRODUCT_FIGURES = {"fig12": fig12_level_product_maps, "figS2": figS2_surge_ratio_map, "fig13": fig13_level_product_by_rp,
                   "fig14": fig14_level_product_gauges, "fig15": fig15_level_product_hydrographs,
                   "fig16": fig16_station_interpolation, "fig17": fig17_level_product_qa,
                   "fig18": fig18_product_durations,
                   "fig19": fig19_despike, "fig20": fig20_gpd_cap, "fig21": fig21_tc_mask, "fig22": fig22_fes_rule,
                   "fig23": fig23_peak_offsets, "fig25": fig25_long_record, "fig26": fig26_pooled_shape,
                   "fig27": fig27_tide_correction, "fig28": fig28_tile_interpolation,
                   "fig29": fig29_level_uncertainty, "fig30": fig30_surge_accuracy,
                   "fig31": fig31_duration_uncertainty}


# Figures of the boundary-forcing methods text, written under its numbering; all others go to --study-figures-dir.
METHODS_TEXT_FIGURES = {"fig14": "fig2_levels_vs_gauges", "figS2": "figS2_surge_ratio_map",
                        "fig29": "figS3_level_uncertainty", "fig27": "figS5_tide_correction",
                        "fig19": "figS1b_despike"}


def _rename_outputs(dest: Path, name: str, stem: str) -> None:
    # copy, not rename: a viewer holding the old file open blocks a rename on Windows shares, not a write
    for path in sorted(dest.glob(f"{name}_*.*")):
        if path.stem == stem:
            continue
        shutil.copyfile(path, dest / f"{stem}{path.suffix}")
        path.unlink()

def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(REPO / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--sources-dir", default=None,
                        help="level-source tables (fig01-fig11); default: <study>/level_sources")
    parser.add_argument("--out-dir", default=None,
                        help="methods-text figures; default: {paths.figures_root}/input_forcing_qa")
    parser.add_argument("--study-figures-dir", default=None, help="all other figures; default: <study>/figures")
    parser.add_argument("--check-dir", default=None,
                        help="checks of the level product (fig12-fig31); default: <study>/product_checks")
    parser.add_argument("--processed-dir", default=None,
                        help="the boundary_conditions station files (fig24); default: boundary_conditions.station_inputs_dir")
    parser.add_argument("--only", nargs="*", choices=sorted({**FIGURES, **PRODUCT_FIGURES, **PROCESSED_FIGURES}),
                        default=None)
    args = parser.parse_args()
    cfg, study = load_config(args.config), study_dir(args.config)
    out = Path(args.sources_dir) if args.sources_dir else study / "level_sources"
    dest = Path(args.out_dir) if args.out_dir else Path(cfg["paths"]["figures_root"]) / "input_forcing_qa"
    study_figures = Path(args.study_figures_dir) if args.study_figures_dir else study / "figures"
    product = ProductDirs(Path(cfg["boundary_conditions"]["storm_tide_product_dir"]),
                          Path(args.check_dir) if args.check_dir else study / "product_checks")
    processed = Path(args.processed_dir) if args.processed_dir else Path(cfg["boundary_conditions"]["station_inputs_dir"])
    dest.mkdir(parents=True, exist_ok=True)
    study_figures.mkdir(parents=True, exist_ok=True)
    apply_style()
    for name in args.only or {**FIGURES, **PRODUCT_FIGURES, **PROCESSED_FIGURES}:
        fig_dest = dest if name in METHODS_TEXT_FIGURES else study_figures
        if name in FIGURES:
            FIGURES[name](out, fig_dest)
        elif name in PROCESSED_FIGURES:
            PROCESSED_FIGURES[name](processed, fig_dest)
        else:
            PRODUCT_FIGURES[name](product, fig_dest)
        if name in METHODS_TEXT_FIGURES:
            _rename_outputs(dest, name, METHODS_TEXT_FIGURES[name])
        print(f"wrote {name}", flush=True)


if __name__ == "__main__":
    main()
