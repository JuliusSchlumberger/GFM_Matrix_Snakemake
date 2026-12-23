"""Smooth RFA v2 across its setup-class steps at our support; compare with COAST-RP, production and gauges.

RFA points: outliers and points more than COAST_KM from our support (rivers, lagoons) left out, each
curve raised to its running maximum over RP (`rfa.monotone_in_rp`). Two kernels per sigma in SIGMAS_KM:
- straight-line ("S"): Gaussian mean (great circle, cut at 3 sigma) at every product station and
  coastline node; support points with no RFA point within 3 sigma take the inverse-distance mean of
  the nearest ones within FALLBACK_KM;
- along-coast ("W"): a lazy random walk over RFA points joined within EDGE_KM (`rfa.coast_walk`),
  run until its variance is sigma² at the median step, so values spread along the coast and across
  water narrower than EDGE_KM only; each support point takes its nearest RFA point within FALLBACK_KM.
Levels in the DEM datum, RFA with the MDT convention shift (rfa_data variant B).
Writes <study>/data/smoothed_support.parquet, tables/smoothed_*.csv, figures/fig07_smoothed and
fig08_coverage.

Usage:
    python studies/coastal_rfa/smoothed_levels.py
"""

import argparse
import logging
import sys
from pathlib import Path

import cartopy.crs as ccrs
import geopandas as gpd
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm
from shapely.geometry import box

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_levels as cl  # noqa: E402
import rfa  # noqa: E402
import rfa_data as rd  # noqa: E402
import rfa_figures as rf  # noqa: E402
import rfa_paths as sp  # noqa: E402

log = logging.getLogger(__name__)
SIGMAS_KM = (1.0, 2.0, 5.0)
SHOWN_SIGMA_KM = 2.0
COAST_KM = 5.0
FALLBACK_KM = 25.0
EDGE_KM = 1.5  # RFA points lie ~1 km apart along the coast
NODE_PAIR_KM = 3.0
RPS = (10, 100, 1000)
GAUGE_RPS = (2, 10, 100)
COVERAGE_BREAKS = (2.0, 5.0, 10.0, 25.0, 100.0)
SF_BAY = (-122.75, 37.35, -121.25, 38.65)  # lon/lat bounds of fig08b
UTM_EPSG = 32610
SMOOTHED_STYLE = {"color": "#56B4E9", "ls": "--", "marker": "v"}
ALONG_COAST_STYLE = {"color": "#000000", "ls": "-.", "marker": "D"}


def version_col(version: str, rp: int) -> str:
    """Level column of a version: "B" (unsmoothed, median within 2 km), "S<sigma>" or "W<sigma>" (smoothed)."""
    return rd.col(f"rfa{version}_dem", rp)


def sigma_name(sigma_km: float) -> str:
    return f"S{sigma_km:g}"


def walk_name(sigma_km: float) -> str:
    return f"W{sigma_km:g}"


def smoothed_support(s: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Smoothed RFA levels (DEM datum) at every support point per kernel and sigma; and the walk's spread."""
    cols = [rd.col("rfa", rp) for rp in rfa.RFA_RPS]
    pts = rd.load_points(["lon", "lat", "outlier", "support_km", *cols])
    pts = pts[~pts.outlier & (pts.support_km <= COAST_KM)]
    levels = pts[cols].to_numpy()
    rising = rfa.monotone_in_rp(levels)
    log.info("%d RFA points used; %d curves raised to their running maximum", len(pts),
             int((rising > levels + 1e-6).any(axis=1).sum()))
    tree = rfa.ball_tree(pts.lon.to_numpy(), pts.lat.to_numpy())
    lon, lat = s.lon.to_numpy(), s.lat.to_numpy()
    nearest_idx, nearest_km = rfa.nearest(tree, lon, lat)
    fallback = rfa.idw(tree, rising, lon, lat)
    shift = (s.geoid_offset_m + rfa.epoch_offset_m(s.baseline_offset_m.to_numpy()) + s.mdt_convention_shift_m)
    out = {"used_rfa_nearest_km": nearest_km}
    for sigma in SIGMAS_KM:
        sm = rfa.gaussian_smooth(tree, rising, lon, lat, sigma)
        gap = np.isnan(sm[:, 0]) & (nearest_km <= FALLBACK_KM)
        sm[gap] = fallback[gap]
        out[f"fallback_{sigma_name(sigma)}"] = gap
        for k, rp in enumerate(rfa.RFA_RPS):
            out[version_col(sigma_name(sigma), rp)] = sm[:, k] + shift.to_numpy()
        log.info("smoothed at sigma %.0f km; %d support points on the fallback", sigma, int(gap.sum()))
    walk, step_var = rfa.coast_walk(pts.lon.to_numpy(), pts.lat.to_numpy(), EDGE_KM)
    reach = (nearest_km <= FALLBACK_KM)[:, None]
    spread = []
    for sigma in SIGMAS_KM:
        steps = rfa.walk_steps(step_var, sigma)
        along = rfa.walk_smooth(walk, rising, steps)
        sm = np.where(reach, along[nearest_idx], np.nan)
        for k, rp in enumerate(rfa.RFA_RPS):
            out[version_col(walk_name(sigma), rp)] = sm[:, k] + shift.to_numpy()
        eff = np.sqrt(steps * step_var[step_var > 0])
        spread.append({"sigma_km": sigma, "steps": steps, "share_points_unlinked": float((step_var == 0).mean()),
                       "effective_sigma_p10_km": np.quantile(eff, 0.1), "effective_sigma_p50_km": np.median(eff),
                       "effective_sigma_p90_km": np.quantile(eff, 0.9)})
        log.info("along-coast smoothing at sigma %.0f km: %d steps", sigma, steps)
    return pd.DataFrame(out, index=s.index), pd.DataFrame(spread)


def versions() -> dict[str, str]:
    return {"B": "unsmoothed", **{sigma_name(x): f"straight-line, sigma {x:g} km" for x in SIGMAS_KM},
            **{walk_name(x): f"along-coast, sigma {x:g} km" for x in SIGMAS_KM}}


def vs_coastrp(st: pd.DataFrame) -> pd.DataFrame:
    rows = []
    exposed = st.rfa_setup_share > cl.EXPOSED_SHARE
    for v, name in versions().items():
        for rp in RPS:
            d = st[version_col(v, rp)] - st[rd.col("coastrp_total_dem", rp)]
            label = {"version": name, "rp": rp}
            rows.append(cl.quantiles(d, {**label, "group": "all stations"}))
            rows += [cl.quantiles(d[exposed == e], {**label, "group": "exposed" if e else "sheltered"})
                     for e in (True, False)]
            for b, sub in d.groupby(pd.cut(st.hs_am_mean_m, cl.HS_BINS), observed=True):
                rows.append(cl.quantiles(sub, {**label, "group": f"Hs annual max {b}"}))
            dtc = st[rd.col("coastrp_tc_dem", rp)] - st[version_col(v, rp)]
            sel = dtc.notna() & ~exposed & (st.tc_per_year >= 0.5)
            r = cl.quantiles(dtc[sel], {**label, "group": "COAST-RP TC − RFA, sheltered, ≥ 0.5 cyclones/yr"})
            r["share_tc_above_rfa"] = float((dtc[sel] > 0).mean())
            rows.append(r)
    return pd.DataFrame(rows)


def node_jumps(s: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Differences between neighbouring coastline nodes at RP100 per version; table and the values for (c)."""
    nodes = s[s.is_node].reset_index(drop=True)
    pairs = rfa.neighbour_pairs(nodes.lon.to_numpy(), nodes.lat.to_numpy(), NODE_PAIR_KM)
    i, j = pairs.i.to_numpy(), pairs.j.to_numpy()
    series = {name: nodes[version_col(v, 100)].to_numpy() for v, name in versions().items()}
    series["production"] = nodes[rd.col("prod_dem", 100)].to_numpy()
    raw = series["unsmoothed"]
    rows, jumps = [], {}
    for name, v in series.items():
        jump = np.abs(v[i] - v[j])
        jump = jump[np.isfinite(jump)]
        change = np.abs(v - raw)
        change = change[np.isfinite(change)]
        jumps[name] = jump
        rows.append({"version": name, "pairs": len(jump), "jump_p50_m": np.median(jump),
                     "jump_p90_m": np.quantile(jump, 0.9), "jump_p99_m": np.quantile(jump, 0.99),
                     "share_gt_0.25m": float((jump > 0.25).mean()),
                     "change_from_unsmoothed_p50_m": np.median(change) if name != "production" else np.nan,
                     "change_from_unsmoothed_p99_m": np.quantile(change, 0.99) if name != "production" else np.nan})
    return pd.DataFrame(rows), jumps


def vs_gauges(s: pd.DataFrame) -> pd.DataFrame:
    """Error against the gauges' own levels by setup at the gauge, unsmoothed and smoothed RFA v2."""
    gc = pd.read_parquet(sp.gauge_check_path()).reset_index()
    ids = pd.read_parquet(sp.product_dir() / "levels.parquet", columns=["station_id"]).station_id
    gc["station_id"] = ids.to_numpy()[gc.station.to_numpy()]
    u = rd.unique_ids(s).set_index("station_id")
    shown, along = sigma_name(SHOWN_SIGMA_KM), walk_name(SHOWN_SIGMA_KM)
    cols = [version_col(v, rp) for v in ("B", "A", shown, along) for rp in GAUGE_RPS]
    gc = gc.join(u[[*cols, "msl2020_m", "rfa_n", "rfa_setup_share"]], on="station_id")
    gc = gc[gc.rfa_n > 0]
    gc["setup_at_gauge"] = np.select([gc.rfa_setup_share == 0, gc.rfa_setup_share == 1],
                                     ["no setup", "setup"], "mixed")
    rows = []
    for rp in GAUGE_RPS:
        obs = gc[f"gauge_rp{rp}_m"]
        candidates = {"RFA v2 as published": gc[version_col("A", rp)] - gc.msl2020_m,
                      "RFA v2": gc[version_col("B", rp)] - gc.msl2020_m,
                      f"RFA v2 straight-line, sigma {SHOWN_SIGMA_KM:g} km": gc[version_col(shown, rp)] - gc.msl2020_m,
                      f"RFA v2 along-coast, sigma {SHOWN_SIGMA_KM:g} km": gc[version_col(along, rp)] - gc.msl2020_m,
                      "Production": gc[f"new_loo_rp{rp}_m"]}
        for name, pred in candidates.items():
            e = pred - obs
            for (tc, setup), sub in e.groupby([gc.has_tc, gc.setup_at_gauge]):
                sub = sub.dropna()
                rows.append({"rp": rp, "dataset": name, "has_tc": tc, "setup_at_gauge": setup, "n": len(sub),
                             "bias_m": sub.median(), "mae_m": sub.abs().mean()})
    return pd.DataFrame(rows)


def coverage(s: pd.DataFrame, sm: pd.DataFrame) -> pd.DataFrame:
    nodes = s.is_node.to_numpy()
    km = s.rfa_nearest_km.to_numpy()[nodes]
    shown = walk_name(SHOWN_SIGMA_KM)
    filled = np.isfinite(sm[version_col(shown, 100)].to_numpy()[nodes])
    rows = []
    for lo, hi in zip((0.0, *COVERAGE_BREAKS), (*COVERAGE_BREAKS, np.inf)):
        sel = (km > lo) & (km <= hi)
        rows.append({"nearest_rfa_km": f"{lo:g}-{hi:g}", "nodes": int(sel.sum()), "share": float(sel.mean()),
                     f"with_level_{shown}": int((sel & filled).sum())})
    return pd.DataFrame(rows)


def plot_smoothed(st: pd.DataFrame, jumps: dict, out: Path) -> None:
    shown, along = sigma_name(SHOWN_SIGMA_KM), walk_name(SHOWN_SIGMA_KM)
    kernels = (("B", rf.DATASET_STYLES["RFA v2"], "unsmoothed"), (shown, SMOOTHED_STYLE, "straight-line"),
               (along, ALONG_COAST_STYLE, "along-coast"))
    rf.apply_style()
    fig = rf.plt.figure(figsize=(rf.DOUBLE_COLUMN_MM / 25.4, 150 / 25.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0], hspace=0.35, wspace=0.3)
    ax = fig.add_subplot(grid[0, :], projection=rf.MAP_PROJ)
    rf.global_map(ax, st.lon, st.lat, st[version_col(along, 100)] - st[rd.col("coastrp_total_dem", 100)],
                  cl.DIFF_BREAKS, rf.DIFF_CMAP,
                  label=f"RFA v2 along-coast smoothed ({SHOWN_SIGMA_KM:g} km) − COAST-RP, RP100 (m)",
                  s=3, ticks=cl.DIFF_TICKS)
    rf.panel_letters(ax, "a", fontsize=9)
    ax = fig.add_subplot(grid[1, 0])
    exposed = st.rfa_setup_share > cl.EXPOSED_SHARE
    for sel, where, marker in ((exposed, "exposed", "o"), (~exposed, "sheltered", "s")):
        for v, style, name in kernels:
            d = st[version_col(v, 100)] - st[rd.col("coastrp_total_dem", 100)]
            cl._binned(ax, st.hs_am_mean_m[sel], d[sel], cl.HS_BINS, {**style, "marker": marker},
                       f"{name}, {where}")
    ax.plot(cl.HS_BINS, cl.SETUP_RATIO * cl.HS_BINS, color="0.6", lw=0.6, ls=":", label="0.2 × Hs")
    ax.axhline(0, color="0.8", lw=0.5)
    ax.set(xlabel="ERA5 mean annual max Hs (m)", ylabel="RFA v2 − COAST-RP, RP100 (m)")
    ax.legend(frameon=False, fontsize=5.5, ncol=1)
    rf.panel_letters(ax, "b", fontsize=9)
    ax = fig.add_subplot(grid[1, 1])
    names = {"unsmoothed": "unsmoothed", f"straight-line, sigma {SHOWN_SIGMA_KM:g} km": "straight-line",
             f"along-coast, sigma {SHOWN_SIGMA_KM:g} km": "along-coast", "production": "production"}
    styles = [rf.DATASET_STYLES["RFA v2"], SMOOTHED_STYLE, ALONG_COAST_STYLE, rf.DATASET_STYLES["Production"]]
    for (key, label), style in zip(names.items(), styles):
        jump = np.sort(np.maximum(jumps[key], 1e-3))
        ax.plot(jump, 1.0 - np.arange(1, len(jump) + 1) / len(jump), color=style["color"], ls=style["ls"],
                label=label)
    ax.set(xscale="log", yscale="log", xlim=(1e-2, 10), ylim=(1e-4, 1),
           xlabel="Neighbour difference, RP100 (m, log)", ylabel="Share of node pairs above (log)")
    ax.legend(frameon=False, fontsize=6.5)
    rf.panel_letters(ax, "c", fontsize=9)
    rf.save_figure(fig, out)
    rf.plt.close(fig)
    rf.write_caption(out, [
        f"Smoothed at {SHOWN_SIGMA_KM:g} km, RFA v2 loses its metre-scale steps between neighbouring coastline nodes "
        "and keeps most of its excess over COAST-RP on wave-exposed coasts; along the coast or in a straight line, the "
        "setup spreads alike onto sheltered points, as the two setup classes alternate within a few km of shore.",
        "All levels in the DEM datum at the 2020 sea level; RFA v2 with the MDT convention shift. Smoothed: RFA points "
        f"within {COAST_KM:g} km of our coastline, outliers left out, each curve raised to its running maximum over RP. "
        f"Straight-line: Gaussian mean (sigma {SHOWN_SIGMA_KM:g} km, cut at 3 sigma, great circle) at every product "
        "station and coastline node. Along-coast: a random walk between RFA points less than "
        f"{EDGE_KM:g} km apart, run to a spread of sigma {SHOWN_SIGMA_KM:g} km at the median spacing, taken at the "
        "nearest RFA point. Unsmoothed: median of RFA points within 2 km.",
        "(a) Along-coast smoothed RFA v2 − COAST-RP total, RP100, median per 1° cell. " + rf.CRS_NOTE,
        "(b) RP100 difference to COAST-RP against ERA5 mean annual-maximum Hs: unsmoothed (dark blue, solid), "
        "straight-line (light blue, dashed) and along-coast (black, dash-dot), at stations whose RFA points mostly "
        "include setup (circles) or not (squares); 0.2 Hs (grey dotted) for reference. Lines: median per 1 m bin; "
        "bands: 25-75 %; bins with < 20 stations left out.",
        f"(c) Share of neighbouring coastline-node pairs (≤ {NODE_PAIR_KM:g} km) whose RP100 levels differ by more than "
        "the value on the x axis (both axes log), line styles as in (b), production orange dashed; differences below "
        "1 cm drawn at 1 cm.",
        f"Production build: {sp.production_stamp()}.",
    ])


def _scale_bar(ax, length_km: float) -> None:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x, y = x0 + 0.05 * (x1 - x0), y0 + 0.05 * (y1 - y0)
    ax.plot([x, x + length_km * 1e3], [y, y], color="k", lw=1.0)
    ax.text(x + length_km * 5e2, y + 0.015 * (y1 - y0), f"{length_km:g} km", ha="center", va="bottom", fontsize=6.5)


def plot_coverage(s: pd.DataFrame, out: Path) -> None:
    rf.apply_style()
    fig = rf.plt.figure(figsize=(rf.DOUBLE_COLUMN_MM / 25.4, 95 / 25.4))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.7, 1.0], wspace=0.08)
    ax = fig.add_subplot(grid[0, 0], projection=rf.MAP_PROJ)
    nodes = s[s.is_node & (s.rfa_nearest_km > COVERAGE_BREAKS[0])].sort_values("rfa_nearest_km")
    ax.set_global()
    ax.add_feature(rf.cfeature.LAND, facecolor=rf.LAND_COLOR, edgecolor="none", zorder=0)
    ax.coastlines(linewidth=0.2, color="0.45")
    norm = BoundaryNorm(COVERAGE_BREAKS, rf.plt.get_cmap("YlGnBu").N, extend="max")
    sc = ax.scatter(nodes.lon, nodes.lat, c=nodes.rfa_nearest_km, s=2.5, cmap="YlGnBu", norm=norm,
                    transform=rf.PC, linewidths=0, rasterized=True, zorder=2)
    ax.set_ylim(*ax.get_ylim())
    cb = rf.plt.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.05, pad=0.03, extend="max", shrink=0.7)
    cb.set_label("Distance from coastline node to nearest RFA point (km)")
    rf.panel_letters(ax, "a", fontsize=9)

    utm = ccrs.epsg(UTM_EPSG)
    ax = fig.add_subplot(grid[0, 1], projection=utm)
    ax.set_extent([SF_BAY[0], SF_BAY[2], SF_BAY[1], SF_BAY[3]], crs=rf.PC)
    land = gpd.read_file(sp.land_polygons_path(), bbox=SF_BAY).clip(box(*SF_BAY)).to_crs(UTM_EPSG)
    ax.add_geometries(land.geometry, crs=utm, facecolor=rf.LAND_COLOR, edgecolor="none", zorder=0)
    pts = rd.load_points(["lon", "lat", "support_km"])
    pts = pts[pts.lon.between(SF_BAY[0], SF_BAY[2]) & pts.lat.between(SF_BAY[1], SF_BAY[3])]
    used = pts.support_km <= COAST_KM
    ax.scatter(pts.lon[~used], pts.lat[~used], s=1.5, marker="x", color=SMOOTHED_STYLE["color"], linewidths=0.4,
               transform=rf.PC, rasterized=True, zorder=2, label=f"RFA point > {COAST_KM:g} km from our coastline")
    ax.scatter(pts.lon[used], pts.lat[used], s=1.0, color=rf.DATASET_STYLES["RFA v2"]["color"], linewidths=0,
               transform=rf.PC, rasterized=True, zorder=3, label="RFA point used")
    bay = s[s.is_node & s.lon.between(SF_BAY[0], SF_BAY[2]) & s.lat.between(SF_BAY[1], SF_BAY[3])]
    ax.scatter(bay.lon, bay.lat, s=6, marker="s", facecolor="none", edgecolor=rf.DATASET_STYLES["Production"]["color"],
               linewidths=0.6, transform=rf.PC, zorder=4, label="our coastline node")
    _scale_bar(ax, 20.0)
    ax.legend(frameon=False, fontsize=6, loc="upper right", markerscale=2.5)
    rf.panel_letters(ax, "b", fontsize=9)
    rf.save_figure(fig, out)
    rf.plt.close(fig)
    km = s.rfa_nearest_km[s.is_node]
    rf.write_caption(out, [
        "Our coastline nodes without an RFA v2 point nearby are few and lie on small islands, atolls and reefs; RFA "
        "points beyond our coastline (rivers, deltas) are not used.",
        f"(a) Coastline nodes whose nearest RFA point is more than {COVERAGE_BREAKS[0]:g} km away ({int((km > 2).sum())} "
        f"of {len(km)}), coloured by that distance; farther nodes drawn on top. Equal Earth projection (EPSG:8857).",
        "(b) San Francisco Bay and the Sacramento-San Joaquin Delta: our coastline nodes (orange squares), RFA points "
        f"within {COAST_KM:g} km of our coastline (dark blue dots, used) and beyond it (light blue crosses, left out). "
        "Land: OSM land polygons. UTM zone 10N (EPSG:32610).",
    ])


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tables = sp.study_dir() / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    s = rd.load_support()
    sm, spread = smoothed_support(s)
    sm.to_parquet(sp.data_dir() / "smoothed_support.parquet")
    spread.to_csv(tables / "smoothed_walk_spread.csv", index=False)
    s = s.join(sm)
    st = rd.load_stations().join(sm)
    st = st[st.rfa_n > 0]
    vs_coastrp(st).to_csv(tables / "smoothed_vs_coastrp.csv", index=False)
    jumps_table, jumps = node_jumps(s)
    jumps_table.to_csv(tables / "smoothed_node_jumps.csv", index=False)
    vs_gauges(s).to_csv(tables / "smoothed_gauges.csv", index=False)
    coverage(s, sm).to_csv(tables / "smoothed_coverage.csv", index=False)
    plot_smoothed(st, jumps, sp.figures_dir() / "fig07_smoothed")
    plot_coverage(s, sp.figures_dir() / "fig08_coverage")
    log.info("wrote smoothed levels, tables, fig07 and fig08")


if __name__ == "__main__":
    main()
