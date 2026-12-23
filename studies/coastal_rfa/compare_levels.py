"""Compare RFA v2 levels with COAST-RP (total, ETC, TC) and with production, in the DEM datum.

At product stations with an RFA point within 2 km (median of those points). Tests two expectations:
RFA above COAST-RP on wave-exposed coasts (wave setup), and COAST-RP's TC part above RFA where
cyclones are frequent (ERA5 under-represents them; the RFA has no synthetic TC part). The setup in
the RFA is estimated from neighbouring points (≤ 1.5 km, same record type and 1-degree region) that
differ only in setup class. Production is compared at stations and coastline nodes.
Writes <study>/tables/compare_*.csv and figures/fig03_vs_coastrp, fig04_vs_production.

Usage:
    python studies/coastal_rfa/compare_levels.py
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
RPS = (10, 100, 1000)
DIFF_BREAKS = (-1.5, -1.0, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1.0, 1.5)
DIFF_TICKS = (-1.5, -0.5, 0.0, 0.5, 1.5)
HS_BINS = np.arange(0.0, 13.0, 1.0)
TC_BINS = (0.0, 0.05, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0)
MHWS_BINS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
EXPOSED_SHARE = 0.5
SETUP_RATIO = 0.2  # setup = 0.2 Hs0 in the RFA (Dean and Walton, 2009)
BASINS = {"NA": "North Atlantic", "EP": "East Pacific", "WP": "West Pacific", "NI": "North Indian",
          "SI": "South Indian", "SP": "South Pacific", "SA": "South Atlantic"}


def quantiles(v: pd.Series, label: dict) -> dict:
    v = v.dropna()
    return {**label, "n": len(v), "mean_m": v.mean(), "p10_m": v.quantile(0.1), "p50_m": v.median(),
            "p90_m": v.quantile(0.9), "mae_m": v.abs().mean()}


def setup_steps(st: pd.DataFrame) -> pd.DataFrame:
    """Signed RP100 level of the setup point minus its no-setup neighbour, with the nearest station's Hs."""
    pts = rd.load_points(["lon", "lat", "setup", "record_type", "region_tile", "outlier", rd.col("rfa", 100)])
    pts = pts[~pts.outlier].reset_index(drop=True)
    pairs = rfa.neighbour_pairs(pts.lon.to_numpy(), pts.lat.to_numpy(), 1.5)
    s, rec, reg = pts.setup.to_numpy(), pts.record_type.to_numpy(), pts.region_tile.to_numpy()
    i, j = pairs.i.to_numpy(), pairs.j.to_numpy()
    keep = (s[i] != s[j]) & (rec[i] == rec[j]) & (reg[i] == reg[j])
    i, j = i[keep], j[keep]
    v = pts[rd.col("rfa", 100)].to_numpy()
    step = np.where(s[i] == 1, v[i] - v[j], v[j] - v[i])
    out = pd.DataFrame({"lon": pts.lon.to_numpy()[i], "lat": pts.lat.to_numpy()[i], "setup_step_m": step})
    ok = st.hs_am_mean_m.notna()
    idx, km = rfa.nearest(rfa.ball_tree(st.lon[ok], st.lat[ok]), out.lon, out.lat)
    out["hs_am_mean_m"] = np.where(km <= 50.0, st.hs_am_mean_m[ok].to_numpy()[idx], np.nan)
    return out


def vs_coastrp(st: pd.DataFrame, steps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    exposed = st.rfa_setup_share > EXPOSED_SHARE
    for v in rd.VARIANTS:
        for rp in RPS:
            d = st[rd.col(f"rfa{v}_dem", rp)] - st[rd.col("coastrp_total_dem", rp)]
            rows.append(quantiles(d, {"variant": v, "rp": rp, "group": "all stations"}))
            rows += [quantiles(d[exposed == e], {"variant": v, "rp": rp, "group": "exposed" if e else "sheltered"})
                     for e in (True, False)]
            hs = pd.cut(st.hs_am_mean_m, HS_BINS)
            for b, sub in d.groupby(hs, observed=True):
                rows.append(quantiles(sub, {"variant": v, "rp": rp, "group": f"Hs annual max {b}"}))
            tc = st[rd.col("coastrp_tc_dem", rp)]
            has_tc = tc.notna()
            dtc = tc - st[rd.col(f"rfa{v}_dem", rp)]
            rows.append(quantiles(dtc[has_tc], {"variant": v, "rp": rp, "group": "COAST-RP TC − RFA, TC stations"}))
            # Sheltered stations take no setup in the RFA, so their difference is surge + tide only.
            for tc_min in (0.5, 2.0):
                sel = has_tc & ~exposed & (st.tc_per_year >= tc_min)
                r = quantiles(dtc[sel], {"variant": v, "rp": rp,
                                         "group": f"COAST-RP TC − RFA, sheltered, ≥ {tc_min} cyclones/yr"})
                r["share_tc_above_rfa"] = float((dtc[sel] > 0).mean())
                rows.append(r)
            for basin, sub in dtc[has_tc].groupby(st.basin[has_tc]):
                r = quantiles(sub, {"variant": v, "rp": rp, "group": f"COAST-RP TC − RFA, basin {basin}"})
                r["share_tc_above_rfa"] = float((sub > 0).mean())
                rows.append(r)
    for b, sub in steps.groupby(pd.cut(steps.hs_am_mean_m, HS_BINS), observed=True):
        r = quantiles(sub.setup_step_m, {"variant": "-", "rp": 100, "group": f"setup step, Hs annual max {b}"})
        r["setup_0p2_hs_m"] = SETUP_RATIO * b.mid
        rows.append(r)
    return pd.DataFrame(rows)


def vs_production(s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for v in rd.VARIANTS:
        for rp in RPS:
            d = s[rd.col(f"rfa{v}_dem_pr", rp)] - s[rd.col("prod_dem", rp)]
            for kind, sel in (("stations", ~s.is_node), ("coastline nodes", s.is_node)):
                rows.append(quantiles(d[sel], {"variant": v, "rp": rp, "group": kind}))
            for cont, sub in d[~s.is_node].groupby(s.continent[~s.is_node]):
                rows.append(quantiles(sub, {"variant": v, "rp": rp, "group": f"stations, {cont}"}))
    terms = {"geoid offset EGM2008 − XGM2019e": s.geoid_offset_m,
             "epoch 2011.5 → 2020": pd.Series(rfa.epoch_offset_m(s.baseline_offset_m.to_numpy()), index=s.index),
             "MDT convention shift (variant B − A)": s.mdt_convention_shift_m}
    rows += [quantiles(v, {"variant": "-", "rp": "-", "group": f"datum term: {k}"}) for k, v in terms.items()]
    return pd.DataFrame(rows)


def _binned(ax, x, y, bins, style: dict, label: str) -> None:
    b = rf.binned_median(x, y, bins)
    b = b[b.n >= 20]
    ax.fill_between(b.x, b.q25, b.q75, color=style["color"], alpha=0.15, lw=0)
    ax.plot(b.x, b["median"], color=style["color"], ls=style["ls"], marker=style["marker"], ms=3, label=label)


def plot_coastrp(st: pd.DataFrame, steps: pd.DataFrame, out: Path) -> None:
    rf.apply_style()
    fig = rf.plt.figure(figsize=(rf.DOUBLE_COLUMN_MM / 25.4, 160 / 25.4))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.2, 1.0], hspace=0.4, wspace=0.55, width_ratios=[1, 1, 0.9])
    ax = fig.add_subplot(grid[0, :], projection=rf.MAP_PROJ)
    rf.global_map(ax, st.lon, st.lat, st[rd.col(f"rfa{rd.PRIMARY}_dem", 100)] - st[rd.col("coastrp_total_dem", 100)],
                  DIFF_BREAKS, rf.DIFF_CMAP, label="RFA v2 − COAST-RP, RP100 (m)", s=3, ticks=DIFF_TICKS)
    rf.panel_letters(ax, "a", fontsize=9)
    ax = fig.add_subplot(grid[1, 0])
    exposed = st.rfa_setup_share > EXPOSED_SHARE
    d = st[rd.col(f"rfa{rd.PRIMARY}_dem", 100)] - st[rd.col("coastrp_total_dem", 100)]
    _binned(ax, st.hs_am_mean_m[exposed], d[exposed], HS_BINS, rf.DATASET_STYLES["RFA v2"], "RFA − COAST-RP, exposed")
    _binned(ax, st.hs_am_mean_m[~exposed], d[~exposed], HS_BINS, {"color": "0.45", "ls": "--", "marker": "s"},
            "RFA − COAST-RP, sheltered")
    _binned(ax, steps.hs_am_mean_m, steps.setup_step_m, HS_BINS, {"color": "#E69F00", "ls": "-.", "marker": "D"},
            "setup step in the RFA")
    ax.plot(HS_BINS, SETUP_RATIO * HS_BINS, color="0.6", lw=0.6, ls=":", label="0.2 × Hs")
    ax.axhline(0, color="0.8", lw=0.5)
    ax.set(xlabel="ERA5 mean annual max Hs (m)", ylabel="RP100 difference (m)")
    ax.legend(frameon=False, fontsize=6)
    rf.panel_letters(ax, "b", fontsize=9)
    ax = fig.add_subplot(grid[1, 1])
    # Sheltered stations only: the RFA adds no setup there, so the comparison is surge + tide on both sides.
    has_tc = st[rd.col("coastrp_tc_dem", 100)].notna() & ~exposed
    for rp, style in ((100, rf.DATASET_STYLES["COAST-RP TC"]), (1000, {"color": "#7a2a5f", "ls": "--", "marker": "v"})):
        dtc = st[rd.col("coastrp_tc_dem", rp)] - st[rd.col(f"rfa{rd.PRIMARY}_dem", rp)]
        _binned(ax, st.tc_per_year[has_tc], dtc[has_tc], TC_BINS, style, f"RP{rp}")
    ax.axhline(0, color="0.8", lw=0.5)
    ax.set(xscale="log", xlim=(0.02, 10), xlabel="Cyclones per year (log)", ylabel="COAST-RP TC − RFA v2 (m)")
    ax.legend(frameon=False, fontsize=6.5, loc="lower left")
    rf.panel_letters(ax, "c", fontsize=9)
    ax = fig.add_subplot(grid[1, 2])
    basins = [b for b in BASINS if (st.basin[has_tc] == b).sum() >= 20]
    y = np.arange(len(basins))
    for k, (rp, shade) in enumerate(((10, "#e7c6dc"), (100, "#CC79A7"), (1000, "#7a2a5f"))):
        dtc = st[rd.col("coastrp_tc_dem", rp)] - st[rd.col(f"rfa{rd.PRIMARY}_dem", rp)]
        share = [float((dtc[has_tc & (st.basin == b)] > 0).mean()) for b in basins]
        ax.barh(y + (k - 1) * 0.27, share, height=0.27, color=shade, label=f"RP{rp}")
    ax.set_yticks(y, [BASINS[b] for b in basins])
    ax.set(xlim=(0, 1), xlabel="Share COAST-RP TC > RFA v2")
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=6.5)
    rf.panel_letters(ax, "d", fontsize=9)
    rf.save_figure(fig, out)
    rf.plt.close(fig)
    rf.write_caption(out, [
        "RFA v2 lies above COAST-RP on wave-exposed coasts, by about its wave setup, and COAST-RP's tropical-cyclone "
        "part exceeds it at only a minority of cyclone stations.",
        "All levels in the DEM datum at the 2020 sea level; RFA v2 with the MDT convention shift (variant B, "
        "gauge_scores.py), the median of RFA points within 2 km of each product station.",
        "(a) RFA v2 − COAST-RP total, RP100, median per 1° cell. " + rf.CRS_NOTE,
        "(b) RP100 difference against ERA5 mean annual-maximum Hs at the station's wave cell: stations whose RFA points "
        "include setup (blue, solid) and do not (grey, dashed); the setup step between neighbouring RFA points that "
        "differ only in setup class (orange, dash-dot); 0.2 Hs (grey dotted line) for reference. Lines: median per 1 m "
        "bin; bands: 25-75 %; bins with < 20 values left out.",
        "(c) COAST-RP TC part − RFA v2 at sheltered stations (no setup in the RFA) with a COAST-RP TC part, against "
        "the number of IBTrACS cyclones (≥ 34 kt, 1979-2024) passing within 300 km per year (log axis; stations with "
        "fewer than 0.02 per year left out); RP100 (pink, dash-dot) and RP1000 (dark purple, dashed); median and "
        "25-75 % band per bin (≥ 20 stations).",
        "(d) Share of those stations where COAST-RP TC exceeds RFA v2, per IBTrACS basin (basins with ≥ 20 stations), "
        "RP10, RP100 and RP1000 (light to dark).",
        f"Production build: {sp.production_stamp()}.",
    ])


def plot_production(s: pd.DataFrame, mhws: pd.Series, out: Path) -> None:
    rf.apply_style()
    fig = rf.plt.figure(figsize=(rf.DOUBLE_COLUMN_MM / 25.4, 150 / 25.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0], hspace=0.3, wspace=0.3)
    ax = fig.add_subplot(grid[0, :], projection=rf.MAP_PROJ)
    d100 = s[rd.col(f"rfa{rd.PRIMARY}_dem_pr", 100)] - s[rd.col("prod_dem", 100)]
    rf.global_map(ax, s.lon, s.lat, d100, DIFF_BREAKS, rf.DIFF_CMAP, label="RFA v2 − production, RP100 (m)",
                  ticks=DIFF_TICKS)
    rf.panel_letters(ax, "a", fontsize=9)
    ax = fig.add_subplot(grid[1, 0])
    bins = np.linspace(-2, 2, 81)
    for rp, ls in ((10, ":"), (100, "-"), (1000, "--")):
        for v, color in (("B", rf.DATASET_STYLES["RFA v2"]["color"]), ("A", "0.5")):
            d = (s[rd.col(f"rfa{v}_dem_pr", rp)] - s[rd.col("prod_dem", rp)]).dropna().clip(-2, 2)
            ax.hist(d, bins=bins, histtype="step", density=True, color=color, ls=ls,
                    label=f"RP{rp}, {rd.VARIANTS[v]} (median {d.median():+.2f})")
    ax.set(xlabel="RFA v2 − production (m)", ylabel="Density of support points")
    ax.legend(frameon=False, fontsize=6)
    rf.panel_letters(ax, "b", fontsize=9)
    ax = fig.add_subplot(grid[1, 1])
    st = s[~s.is_node]
    exposed = st.rfa_setup_share > EXPOSED_SHARE
    dd = st[rd.col(f"rfa{rd.PRIMARY}_dem_pr", 100)] - st[rd.col("prod_dem", 100)]
    m = mhws.reindex(st.station_id).to_numpy()
    _binned(ax, m[exposed.to_numpy()], dd[exposed], MHWS_BINS, rf.DATASET_STYLES["RFA v2"], "exposed")
    _binned(ax, m[~exposed.to_numpy()], dd[~exposed], MHWS_BINS, {"color": "0.45", "ls": "--", "marker": "s"},
            "sheltered")
    ax.axhline(0, color="0.8", lw=0.5)
    ax.set(xlabel="Production MHWS (m above MSL)", ylabel="RFA v2 − production, RP100 (m)")
    ax.legend(frameon=False, fontsize=6.5)
    rf.panel_letters(ax, "c", fontsize=9)
    rf.save_figure(fig, out)
    rf.plt.close(fig)
    rf.write_caption(out, [
        "Where and by how much RFA v2 differs from the production storm-tide levels the eikonal solver is seeded with.",
        "Both in the DEM datum at the 2020 sea level, at the pipeline's support (product stations and coastline nodes); "
        "RFA v2 at the product's RPs, RP25 and RP250 interpolated linearly in ln(RP).",
        "(a) RFA v2 (MDT convention shift added) − production, RP100, median per 1° cell. " + rf.CRS_NOTE,
        "(b) Distribution of the difference at RP10 (dotted), RP100 (solid) and RP1000 (dashed), RFA v2 with the "
        "pipeline's MDT convention shift added (blue) and as published (grey); values beyond ±2 m in the end bins.",
        "(c) RP100 difference at product stations against production's MHWS, for stations whose RFA points include "
        "wave setup (blue, solid) or not (grey, dashed); median and 25-75 % band per bin (≥ 20 stations).",
        f"Production build: {sp.production_stamp()}.",
    ])


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tables = sp.study_dir() / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    st = rd.load_stations()
    st = st[st.rfa_n > 0]
    steps = setup_steps(st)
    vs_coastrp(st, steps).to_csv(tables / "compare_coastrp.csv", index=False)
    s = rd.load_support()
    s = s[s.rfa_n > 0]
    tc = pd.read_parquet(sp.data_dir() / "stations_tc.parquet").set_index("support_index")
    s["continent"] = tc.continent.reindex(s.index)
    vs_production(s).to_csv(tables / "compare_production.csv", index=False)
    plot_coastrp(st, steps, sp.figures_dir() / "fig03_vs_coastrp")
    mhws = rd.unique_ids(pd.read_parquet(sp.product_dir() / "levels.parquet", columns=["station_id", "mhws_m"]))
    mhws = mhws.set_index("station_id").mhws_m
    plot_production(s, mhws, sp.figures_dir() / "fig04_vs_production")
    log.info("wrote tables, fig03 and fig04")


if __name__ == "__main__":
    main()
