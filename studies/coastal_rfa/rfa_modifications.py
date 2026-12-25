"""What the coastal_rfa source's repairs change in the published Collings et al. levels at the tile nodes (fig03).

The source's steps, applied cumulatively in its own order (coastal_rfa.support_levels): outliers left
out, falling tails repaired, then the Gaussian smoothing across the wave-setup classes. Before the
smoothing a node takes the nearest remaining RFA point within node_comparison.COAST_KM, as the published
levels in fig04-08 do; the last stage is the source itself. Differences between stages are free of the
datum term, which is the same for every stage. Points as node_comparison (--points stations: the
product's stations).
Writes <study>/tables/rfa_modifications*.csv, rfa_modifications_levels*.csv, rfa_modifications_extremes*.csv and
<study>/figures/fig03_rfa_modifications*.

Usage:
    python studies/coastal_rfa/rfa_modifications.py [--points nodes|stations] [--out-dir DIR]
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import node_comparison as nc  # noqa: E402
import rfa_figures as rf  # noqa: E402
import rfa_paths as sp  # noqa: E402

sys.path.insert(0, str(sp.REPO / "src"))
import coastal_rfa as cr  # noqa: E402

log = logging.getLogger(__name__)
RPS = nc.TABLE_RPS
MAP_RPS = (100, 1000)
CHANGED_M = 0.1
CHANGE_TOL_M = 1e-3  # a node a step moves by less than this counts as unchanged by it
EXTREME_RP, EXTREME_M = 1000, 15.0
STAGES = ("published", "outliers left out", "falling tails repaired", "smoothed")
# a step's change: its stage minus the one before it; "all steps": smoothed minus published
STEPS = (*STAGES[1:], "all steps")
# version: Okabe-Ito colour, marker
VERSION_STYLES = {"Published": ("#0072B2", "o"), "Modified": ("#E69F00", "s")}
MAP_BREAKS = [-0.5, -0.25, -0.1, -0.05, 0.05, 0.1, 0.25, 0.5]
MAP_TICKS = [-0.5, -0.1, 0.1, 0.5]
CELL_DEG = 2.0


def _nearest_within(points: pd.DataFrame, levels: np.ndarray, lon, lat, km: float) -> np.ndarray:
    idx, dist = cr.nearest(cr.ball_tree(points.lon, points.lat), lon, lat)
    return np.where((dist <= km)[:, None], levels[idx], np.nan)


def source_settings() -> dict:
    """The coastal_rfa source's settings from config.yml, as keyword arguments of `stage_levels`."""
    rcfg = sp.config()["boundary_conditions"]["coastal_rfa"]
    return {"sigma_km": float(rcfg["smoothing_sigma_km"]), "coast_km": float(rcfg["coast_km"]),
            "donor_km": float(rcfg["tail_donor_km"]), "outlier_km": float(rcfg["outlier_km"]),
            "outlier_m": float(rcfg["outlier_m"]), "outlier_neighbours": int(rcfg["outlier_neighbours"])}


def support_points() -> tuple[np.ndarray, np.ndarray]:
    """Lon, lat of every product point (stations, then nodes): the support the source is built on."""
    with xr.open_dataset(sp.production_levels_path()) as ds:
        return (ds.station_x_coordinate.values.astype(np.float64), ds.station_y_coordinate.values.astype(np.float64))


def source_points(points: pd.DataFrame, levels: np.ndarray, support_lon, support_lat, *, coast_km: float,
                  outlier_km: float, outlier_m: float, outlier_neighbours: int
                  ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """The RFA points the source keeps, as cr.support_levels; (points, levels, within coast_km, outlier)."""
    _, to_support_km = cr.nearest(cr.ball_tree(support_lon, support_lat), points.lon, points.lat)
    keep = to_support_km <= coast_km
    pts, lev = points[keep].reset_index(drop=True), levels[keep]
    bad = cr.outliers(pts, lev[:, cr.RFA_RPS.index(100)], outlier_km, outlier_m, outlier_neighbours)
    return pts[~bad].reset_index(drop=True), lev[~bad], keep, bad


def stage_levels(points: pd.DataFrame, levels: np.ndarray, support_lon, support_lat, lon, lat, *, sigma_km: float,
                 coast_km: float, donor_km: float, outlier_km: float, outlier_m: float,
                 outlier_neighbours: int) -> tuple[dict[str, np.ndarray], dict]:
    """RFA levels (m above EGM2008, at cr.RFA_RPS) at `lon`, `lat` after each of the source's steps; (stages, counts).

    `support_lon`, `support_lat`: every point the source is built on, which decides the coast_km filter as in
    cr.support_levels; "smoothed" equals cr.support_levels at `lon`, `lat`.
    """
    stages = {"published": _nearest_within(points, levels, lon, lat, nc.COAST_KM)}
    pts, lev, keep, bad = source_points(points, levels, support_lon, support_lat, coast_km=coast_km,
                                        outlier_km=outlier_km, outlier_m=outlier_m,
                                        outlier_neighbours=outlier_neighbours)
    stages["outliers left out"] = _nearest_within(pts, lev, lon, lat, nc.COAST_KM)
    lev, counts = cr.repair_falling_tails(pts, lev, donor_km)
    stages["falling tails repaired"] = _nearest_within(pts, lev, lon, lat, nc.COAST_KM)
    stages["smoothed"] = cr.gaussian_mean(cr.ball_tree(pts.lon, pts.lat), lev, lon, lat, sigma_km)
    counts.update({"points": len(points), "beyond_coast": int((~keep).sum()), "outliers": int(bad.sum())})
    return stages, counts


def step_changes(stages: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Each step's change (m, at cr.RFA_RPS), and "all steps"; NaN wherever a stage has no level."""
    out = {b: stages[b] - stages[a] for a, b in zip(STAGES[:-1], STAGES[1:])}
    out["all steps"] = stages[STAGES[-1]] - stages[STAGES[0]]
    valid = np.all([np.isfinite(s).all(axis=1) for s in stages.values()], axis=0)
    return {k: np.where(valid[:, None], v, np.nan) for k, v in out.items()}


def change_table(changes: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for step, d in changes.items():
        for rp in RPS:
            col = d[:, cr.RFA_RPS.index(rp)]
            finite = col[np.isfinite(col)]
            moved = finite[np.abs(finite) >= CHANGE_TOL_M]
            changed = {f"changed_{k}": v for k, v in nc.summarise(moved).items() if k != "share_within_agree"}
            rows.append({"step": step, "return_period": f"RP{rp}", **nc.summarise(col), **changed,
                         "share_changed": float(np.mean(np.abs(finite) >= CHANGE_TOL_M)),
                         f"share_changed_over_{CHANGED_M:g}m": float(np.mean(np.abs(finite) > CHANGED_M)),
                         "max_abs_m": float(np.abs(finite).max()) if len(finite) else np.nan})
    return pd.DataFrame(rows)


def extremes_table(published_m: np.ndarray, changes: dict[str, np.ndarray]) -> pd.DataFrame:
    """Per stage, the RP EXTREME_RP levels (m, local MSL): count above EXTREME_M, 99th percentile and maximum."""
    k = cr.RFA_RPS.index(EXTREME_RP)
    level = np.where(np.isfinite(changes["all steps"][:, k]), published_m, np.nan)
    rows = []
    for stage in STAGES:
        if stage != "published":
            level = level + changes[stage][:, k]
        finite = level[np.isfinite(level)]
        rows.append({"stage": stage, "return_period": f"RP{EXTREME_RP}", "n": len(finite),
                     f"n_above_{EXTREME_M:g}m": int((finite > EXTREME_M).sum()),
                     "p99_m": float(np.quantile(finite, 0.99)), "max_m": float(finite.max())})
    return pd.DataFrame(rows)


def level_versions(published_m: np.ndarray, changes: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Published and modified levels (m, local MSL) at RPS; `published_m` columns follow RPS. NaN off every stage."""
    total = changes["all steps"][:, [cr.RFA_RPS.index(rp) for rp in RPS]]
    published = np.where(np.isfinite(total), published_m, np.nan)
    return {"Published": published, "Modified": published + total}


def level_table(versions: dict[str, np.ndarray]) -> pd.DataFrame:
    """Quantiles of each version's levels per RP, and the fit of modified on published (rfa_figures.fit_stats)."""
    rows = []
    for k, rp in enumerate(RPS):
        fit = rf.fit_stats(versions["Published"][:, k], versions["Modified"][:, k])
        for name, lev in versions.items():
            q = {key: v for key, v in nc.summarise(lev[:, k]).items() if key != "share_within_agree"}
            rows.append({"version": name, "return_period": f"RP{rp}", **q,
                         **{f"fit_{key}": v for key, v in fit.items() if key != "n"}})
    return pd.DataFrame(rows)


def figure_modifications(lon, lat, changes: dict[str, np.ndarray], versions: dict[str, np.ndarray],
                         levels: pd.DataFrame, path: Path) -> None:
    fig = rf.plt.figure(figsize=(rf.DOUBLE_COLUMN_MM / 25.4, 140 / 25.4))
    rows = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.85], hspace=0.4)
    top = rows[0].subgridspec(1, 2, wspace=0.05)
    bottom = rows[1].subgridspec(1, 3, wspace=0.45)
    maps = [fig.add_subplot(top[i], projection=rf.MAP_PROJ) for i in range(2)]
    for ax, rp, letter in zip(maps, MAP_RPS, "ab"):
        sc = rf.global_map(ax, lon, lat, changes["all steps"][:, cr.RFA_RPS.index(rp)], MAP_BREAKS, rf.DIFF_CMAP,
                           cbar=False, s=4, stat="mean", cell_deg=CELL_DEG)
        rf.panel_letters(ax, letter, fontsize=9, label=f"RP{rp}")
    cb = fig.colorbar(sc, ax=maps, orientation="horizontal", fraction=0.05, pad=0.04, extend="both", shrink=0.5,
                      ticks=MAP_TICKS)
    cb.set_ticklabels([f"{v:g}".replace("-", "−") for v in MAP_TICKS])
    cb.set_label("Modified − published Collings et al. (m)")

    lims = rf.level_limits(*[versions[v][:, RPS.index(rp)] for v in versions for rp in MAP_RPS])
    lv = levels.set_index(["version", "return_period"])
    for i, (rp, letter) in enumerate(zip(MAP_RPS, "cd")):
        ax = fig.add_subplot(bottom[i])
        k = RPS.index(rp)
        fit = lv.loc[("Published", f"RP{rp}")]
        rf.density_panel(ax, versions["Published"][:, k], versions["Modified"][:, k], lims, lims,
                         {"pearson_r": fit.fit_pearson_r, "spearman_rho": fit.fit_spearman_rho,
                          "slope": fit.fit_slope, "intercept_m": fit.fit_intercept_m})
        ax.set_xlabel("Published Collings et al. (m)")
        ax.set_ylabel("Modified Collings et al. (m)")
        rf.panel_letters(ax, letter, fontsize=9, label=f"RP{rp}")

    ex = fig.add_subplot(bottom[2])
    x0 = np.arange(len(RPS))
    for (name, (color, marker)), off in zip(VERSION_STYLES.items(), (-0.12, 0.12)):
        r = lv.xs(name, level="version").loc[[f"RP{rp}" for rp in RPS]]
        ex.vlines(x0 + off, r.p05_m, r.p95_m, color=color, linewidth=0.6)
        ex.errorbar(x0 + off, r.median_m, yerr=[r.median_m - r.p25_m, r.p75_m - r.median_m], ls="none",
                    color=color, marker=marker, ms=3.5, elinewidth=2.0, capsize=0, label=name)
    ex.set_xticks(x0, [f"{rp}" for rp in RPS])
    ex.set_xlabel("Return period (years)")
    ex.set_ylabel("Water level (m +MSL)")
    ex.set_ylim(0, None)
    ex.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2,
              handlelength=1.5, columnspacing=1.2)
    rf.panel_letters(ex, "e", fontsize=9)
    rf.save_figure(fig, path)
    rf.plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--points", choices=sorted(nc.POINT_FILES), default="nodes",
                        help="at the coastline nodes or the COAST-RP/GTSM stations (outputs suffixed _stations)")
    parser.add_argument("--out-dir", default=None, help="tables/ and figures/ go here (default: <study>)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = Path(args.out_dir) if args.out_dir else sp.study_dir()
    tables, figures = out / "tables", out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    points = args.points
    sfx = "" if points == "nodes" else "_stations"

    nodes, n_all = nc.tile_nodes(sp.product_dir(), None, points)
    settings = source_settings()
    rfa_points, rfa_levels = cr.read_rfa(sp.rfa_path())
    stages, counts = stage_levels(rfa_points, rfa_levels, *support_points(), nodes.lon.to_numpy(),
                                  nodes.lat.to_numpy(), **settings)
    log.info("Collings et al., modified steps: %s", counts)
    changes = step_changes(stages)
    n_valid = int(np.isfinite(changes["all steps"][:, 0]).sum())
    lost = {s: int((np.isfinite(stages["published"][:, 0]) & ~np.isfinite(v[:, 0])).sum())
            for s, v in stages.items() if s != "published"}
    table = change_table(changes)
    extremes = extremes_table(nodes[f"rfa_rp{EXTREME_RP}_m"].to_numpy(), changes)
    table.to_csv(tables / f"rfa_modifications{sfx}.csv", index=False)
    extremes.to_csv(tables / f"rfa_modifications_extremes{sfx}.csv", index=False)
    versions = level_versions(nodes[[f"rfa_rp{rp}_m" for rp in RPS]].to_numpy(), changes)
    levels = level_table(versions)
    levels.to_csv(tables / f"rfa_modifications_levels{sfx}.csv", index=False)

    rf.apply_style()
    path = figures / f"fig03_rfa_modifications{sfx}"
    figure_modifications(nodes.lon, nodes.lat, changes, versions, levels, path)
    fit = levels[levels.version == "Published"].set_index("return_period")
    t = table.set_index(["step", "return_period"])
    share = f"share_changed_over_{CHANGED_M:g}m"
    ex = extremes.set_index("stage")
    above = f"n_above_{EXTREME_M:g}m"
    unit = points[:-1]
    rf.write_caption(path, [
        f"The coastal_rfa source's repairs move {100 * t.at[('all steps', 'RP100'), share]:.0f} % of the {points} "
        f"by more than {CHANGED_M:g} m at RP100 and {100 * t.at[('all steps', f'RP{EXTREME_RP}'), share]:.0f} % at "
        f"RP{EXTREME_RP}, mostly through the smoothing; the implausible extreme levels stay "
        f"({ex.at['published', above]} {points} above {EXTREME_M:g} m at RP{EXTREME_RP} published, "
        f"{ex.at['smoothed', above]} after all steps).",
        f"Published: the nearest Collings et al. point's level within {nc.COAST_KM:g} km (as fig04-08). The source's steps, "
        f"applied one after the other in its own order: outliers left out (RP100 more than "
        f"{settings['outlier_m']:g} m from the median of the {settings['outlier_neighbours']} nearest "
        f"same-setup-class points within {settings['outlier_km']:g} km; {counts['outliers']} of "
        f"{counts['points']} RFA points), falling tails repaired (a curve falling with return period continues with "
        f"the growth of the nearest rising curve within {settings['donor_km']:g} km, else its running "
        f"maximum; {counts['falling']} RFA points, {counts['donor']} with a donor), then smoothed (Gaussian, "
        f"sigma {settings['sigma_km']:g} km, cut at 3 sigma; the source itself). Before the smoothing "
        f"a {unit} takes the nearest remaining point within {nc.COAST_KM:g} km. Each step's change is the stage "
        "minus the one before it, so the steps add up to all steps. The datum term is the same for every stage and "
        f"drops out. Not changed by any step: the regional tails (TODO #192).",
        nc.nodes_note(len(nodes), n_all, points) + f" Shown: the {n_valid} {points} with a level at every stage; "
        + ", ".join(f"{n} lose theirs at '{s}'" for s, n in lost.items()) + ".",
        f"(a, b) Modified − published Collings et al. at RP{MAP_RPS[0]} and RP{MAP_RPS[1]}, mean per {CELL_DEG:g}° x "
        f"{CELL_DEG:g}° cell; diverging scale centred on 0, the same in both maps. Equal Earth projection "
        "(EPSG:8857).",
        f"(c, d) Modified against published Collings et al. at the same {points}, RP{MAP_RPS[0]} and RP{MAP_RPS[1]} (r = "
        + ", ".join(f"{fit.at[f'RP{rp}', 'fit_pearson_r']:.2f}" for rp in MAP_RPS) + "; ρ = "
        + ", ".join(f"{fit.at[f'RP{rp}', 'fit_spearman_rho']:.2f}" for rp in MAP_RPS) + "): "
        + rf.count_classes_note(points) + "; the same axes in both panels, from 0 m to the highest level of either "
        "version at either return period; dashed grey: 1:1; black: least-squares line of modified on published "
        "(r: Pearson correlation, ρ: Spearman rank correlation).",
        f"(e) Published (blue circles) and modified (orange squares) Collings et al. levels over the {points} per return "
        "period: median (marker), 25–75 % (thick bar) and 5–95 % (thin line); the bars show spread between "
        f"{points}, not uncertainty.",
        f"Each step's change per return period (quantiles, share of {points} moved, maxima) in "
        f"tables/rfa_modifications{sfx}.csv; level quantiles and fits in tables/rfa_modifications_levels{sfx}.csv; "
        f"RP{EXTREME_RP} levels above {EXTREME_M:g} m, 99th percentile and maximum per stage in "
        f"tables/rfa_modifications_extremes{sfx}.csv.",
        sp.production_stamp(),
    ])
    log.info("tables in %s, figures in %s", tables, figures)


if __name__ == "__main__":
    main()
