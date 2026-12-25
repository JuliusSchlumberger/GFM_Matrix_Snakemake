"""How the coastal_rfa source turns Collings et al. into boundary forcing: coverage (fig01), smoothing and hydrographs (fig02).

Coverage: the tile nodes (node_comparison.tile_nodes) against the RFA points the source keeps
(rfa_modifications.source_points: within coast_km of the product's points, outliers left out); a node
with no kept point within 3 sigma gets no level from the source, and the tile seeds' inverse-distance
mean over the nearest points with a level covers it. Smoothing: RP100 at the tile nodes for a range of
Gaussian sigmas (0: the nearest kept point within node_comparison.COAST_KM), each node against its
nearest other node. Hydrographs: the built source's hydrographs (the product's rebuild with the surge
scaled to the Collings et al. peak, under boundary_conditions.coastal_rfa.product_dir) against GFM-ST's at the
product points inside a tile's search box.
Writes <study>/tables/coverage.csv, forcing_smoothing.csv, forcing_hydrographs.csv and
<study>/figures/fig01_coverage, fig02_forcing.

Usage:
    python studies/coastal_rfa/rfa_handling.py [--out-dir DIR]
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
import rfa_modifications as rm  # noqa: E402
import rfa_paths as sp  # noqa: E402

sys.path.insert(0, str(sp.REPO / "src"))
import coastal_rfa as cr  # noqa: E402
from boundaries import PRODUCT_HYDROGRAPHS_FILENAME  # noqa: E402
from event_volume import GENERATOR_VARIABLE  # noqa: E402

log = logging.getLogger(__name__)
SIGMAS_KM = (0.0, 1.0, 2.0, 5.0, 10.0)
PAIR_KM = 3.0  # a tile node's nearest other node within this is its neighbour (median spacing ~2.3 km)
SMOOTH_RP = 100
HYDROGRAPH_RP = 100
EXAMPLE_QUANTILE = 0.9  # the example station: RP100 peak difference closest to this quantile over the stations
PEAK_BINS = np.arange(-1.5, 1.51, 0.25)
MIN_BIN = 20
BLOCK = 50_000
COVERAGE_TOP_KM = (10.0, 25.0, 50.0, 100.0)
SF_BAY = (-122.75, 37.35, -121.25, 38.65)  # lon/lat bounds of fig01b
UTM_EPSG = 32610
# line: label, Okabe-Ito colour, line style, marker
SMOOTH_STYLES = {"jump_p99_m": ("Step between neighbouring nodes", "#0072B2", "-", "o"),
                 "change_p99_m": ("Change made to the levels", "#E69F00", "--", "D")}
HYDROGRAPH_STYLES = {"GFM-ST": ("#D55E00", "--"), "Collings et al., modified": ("#0072B2", "-")}


def nearest_km(points: pd.DataFrame, lon, lat) -> np.ndarray:
    """Great-circle distance (km) from each `lon`, `lat` to the nearest of `points`."""
    return cr.nearest(cr.ball_tree(points.lon, points.lat), lon, lat)[1]


def coverage_table(km: np.ndarray, no_level_km: float) -> pd.DataFrame:
    edges = [0.0, nc.COAST_KM, no_level_km, *COVERAGE_TOP_KM, np.inf]
    edges = sorted(set(edges))
    counts = pd.cut(pd.Series(km), edges, right=True, include_lowest=True).value_counts(sort=False)
    return pd.DataFrame({"from_km": edges[:-1], "to_km": edges[1:], "n_nodes": counts.to_numpy(),
                         "share": counts.to_numpy() / len(km)})


def neighbour_pairs(lon, lat, max_km: float) -> tuple[np.ndarray, np.ndarray]:
    """Each point and its nearest other point within max_km; (i, j) index arrays."""
    dist, idx = cr.ball_tree(lon, lat).query(cr._radians(lon, lat), k=2)
    ok = dist[:, 1] * cr.EARTH_RADIUS_KM <= max_km
    return np.flatnonzero(ok), idx[ok, 1]


def smoothing_table(points: pd.DataFrame, level_m: np.ndarray, lon, lat, sigmas_km=SIGMAS_KM,
                    pair_km: float = PAIR_KM) -> pd.DataFrame:
    """99th percentiles of the step between neighbouring query points and of the change, per sigma.

    `level_m`: one level per RFA point; sigma 0 takes the nearest point within node_comparison.COAST_KM, the
    reference of "change". Steps and changes over the query points with a level at every sigma.
    """
    i, j = neighbour_pairs(lon, lat, pair_km)
    values = level_m[:, None]
    smoothed = {}
    for sigma in sigmas_km:
        if sigma == 0:
            smoothed[sigma] = rm._nearest_within(points, values, lon, lat, nc.COAST_KM)[:, 0]
        else:
            smoothed[sigma] = cr.gaussian_mean(cr.ball_tree(points.lon, points.lat), values, lon, lat, sigma)[:, 0]
    valid = np.all([np.isfinite(v) for v in smoothed.values()], axis=0)
    pair_ok = valid[i] & valid[j]
    rows = []
    for sigma, v in smoothed.items():
        jump = np.abs(v[i[pair_ok]] - v[j[pair_ok]])
        change = np.abs(v[valid] - smoothed[sigmas_km[0]][valid])
        rows.append({"sigma_km": sigma, "n_nodes": int(valid.sum()), "n_pairs": int(pair_ok.sum()),
                     "jump_p99_m": float(np.quantile(jump, 0.99)), "jump_median_m": float(np.median(jump)),
                     "change_p99_m": float(np.quantile(change, 0.99)),
                     "change_median_m": float(np.median(change))})
    return pd.DataFrame(rows)


def window_stats(hyd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Peak and mean of each hydrograph (points, time); NaN where a point has none."""
    finite = np.isfinite(hyd).any(axis=1)
    peak, mean = np.full(len(hyd), np.nan), np.full(len(hyd), np.nan)
    peak[finite] = np.nanmax(hyd[finite], axis=1)
    mean[finite] = np.nanmean(hyd[finite], axis=1)
    return peak, mean


def hydrograph_stats(path: Path, rp: int, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Peak and window mean of the RP `rp` hydrographs of the points `rows` (sorted indices)."""
    peaks, means = [], []
    with xr.open_dataset(path) as ds:
        var = ds[GENERATOR_VARIABLE].sel(return_period=rp)
        for start in range(0, ds.sizes["stations"], BLOCK):
            sel = rows[(rows >= start) & (rows < start + BLOCK)] - start
            if len(sel):
                p, m = window_stats(var.isel(stations=slice(start, start + BLOCK)).values[sel].astype(np.float64))
                peaks.append(p)
                means.append(m)
    return np.concatenate(peaks), np.concatenate(means)


def mean_level_ratio(peak_diff: np.ndarray, mean_diff: np.ndarray, min_peak_m: float = 0.25) -> float:
    """Median ratio of the window-mean change to the peak change where the peak moves by more than min_peak_m."""
    ok = np.isfinite(peak_diff) & np.isfinite(mean_diff) & (np.abs(peak_diff) > min_peak_m)
    return float(np.median(mean_diff[ok] / peak_diff[ok]))


def example_row(peak_diff: np.ndarray, is_station: np.ndarray) -> int:
    """Index of the station whose peak difference is closest to EXAMPLE_QUANTILE over the stations."""
    d = np.where(is_station & np.isfinite(peak_diff), peak_diff, np.nan)
    target = np.nanquantile(d, EXAMPLE_QUANTILE)
    return int(np.nanargmin(np.abs(d - target)))


def _scale_bar(ax, length_km: float) -> None:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x, y = x0 + 0.05 * (x1 - x0), y0 + 0.05 * (y1 - y0)
    ax.plot([x, x + length_km * 1e3], [y, y], color="k", lw=1.0)
    ax.text(x + length_km * 5e2, y + 0.015 * (y1 - y0), f"{length_km:g} km", ha="center", va="bottom", fontsize=6.5)


def figure_coverage(nodes: pd.DataFrame, km: np.ndarray, no_level_km: float, all_points: pd.DataFrame,
                    used: np.ndarray, path: Path) -> None:
    import cartopy.crs as ccrs
    import geopandas as gpd
    from matplotlib.colors import BoundaryNorm
    from shapely.geometry import box

    fig = rf.plt.figure(figsize=(rf.DOUBLE_COLUMN_MM / 25.4, 95 / 25.4))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.7, 1.0], wspace=0.08)
    ax = fig.add_subplot(grid[0, 0], projection=rf.MAP_PROJ)
    gap = km > no_level_km
    order = np.argsort(km[gap])  # farther nodes drawn on top
    breaks = [no_level_km, *COVERAGE_TOP_KM]
    ax.set_global()
    ax.add_feature(rf.cfeature.LAND, facecolor=rf.LAND_COLOR, edgecolor="none", zorder=0)
    ax.coastlines(linewidth=0.2, color="0.45")
    norm = BoundaryNorm(breaks, rf.plt.get_cmap("YlGnBu").N, extend="max")
    sc = ax.scatter(nodes.lon.to_numpy()[gap][order], nodes.lat.to_numpy()[gap][order], c=km[gap][order], s=2.5,
                    cmap="YlGnBu", norm=norm, transform=rf.PC, linewidths=0, rasterized=True, zorder=2)
    ax.set_ylim(*ax.get_ylim())
    cb = rf.plt.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.05, pad=0.03, extend="max", shrink=0.7)
    cb.set_ticks(breaks)
    cb.set_label("Distance to the nearest RFA point used (km)")
    rf.panel_letters(ax, "a", fontsize=9)

    utm = ccrs.epsg(UTM_EPSG)
    ax = fig.add_subplot(grid[0, 1], projection=utm)
    ax.set_extent([SF_BAY[0], SF_BAY[2], SF_BAY[1], SF_BAY[3]], crs=rf.PC)
    land = gpd.read_file(sp.land_polygons_path(), bbox=SF_BAY).clip(box(*SF_BAY)).to_crs(UTM_EPSG)
    ax.add_geometries(land.geometry, crs=utm, facecolor=rf.LAND_COLOR, edgecolor="none", zorder=0)
    inside = all_points.lon.between(SF_BAY[0], SF_BAY[2]) & all_points.lat.between(SF_BAY[1], SF_BAY[3])
    pts, ok = all_points[inside], used[inside.to_numpy()]
    ax.scatter(pts.lon[~ok], pts.lat[~ok], s=1.5, marker="x", color="#56B4E9", linewidths=0.4, transform=rf.PC,
               rasterized=True, zorder=2, label="RFA point left out")
    ax.scatter(pts.lon[ok], pts.lat[ok], s=1.0, color=rf.DATASET_STYLES["Collings et al."]["color"], linewidths=0,
               transform=rf.PC, rasterized=True, zorder=3, label="RFA point used")
    bay = nodes[nodes.lon.between(SF_BAY[0], SF_BAY[2]) & nodes.lat.between(SF_BAY[1], SF_BAY[3])]
    ax.scatter(bay.lon, bay.lat, s=6, marker="s", facecolor="none", edgecolor=rf.DATASET_STYLES["GFM-ST"]["color"],
               linewidths=0.6, transform=rf.PC, zorder=4, label="Tile node")
    _scale_bar(ax, 20.0)
    ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, markerscale=2.5,
              handlelength=1.2, columnspacing=1.0)
    rf.panel_letters(ax, "b", fontsize=9)
    rf.save_figure(fig, path)
    rf.plt.close(fig)


def figure_forcing(smooth: pd.DataFrame, sigma_km: float, hydro: dict | None, path: Path) -> None:
    """Draw fig02; `hydro` (peak_diff, mean_diff, example) None: panel (a) only, at the same size."""
    fig, axes = rf.plt.subplots(1, 3, figsize=(rf.DOUBLE_COLUMN_MM / 25.4, 78 / 25.4),
                                gridspec_kw={"wspace": 0.5})
    ax = axes[0]
    for col, (label, color, ls, marker) in SMOOTH_STYLES.items():
        ax.plot(smooth.sigma_km, smooth[col], color=color, ls=ls, marker=marker, ms=3.5, lw=1.0, label=label)
    ax.axvline(sigma_km, color="0.6", lw=0.6, ls=":", zorder=0)
    ax.text(sigma_km, 1.0, f" used: {sigma_km:g} km", transform=ax.get_xaxis_transform(), ha="left", va="top",
            fontsize=6.5, color="0.3")
    ax.set_xlabel("Smoothing σ (km)")
    ax.set_ylabel(f"99th percentile at RP{SMOOTH_RP} (m)")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, handlelength=2.0)
    rf.panel_letters(ax, "a", fontsize=9)

    if hydro is None:
        for ax in axes[1:]:
            fig.delaxes(ax)
        rf.save_figure(fig, path)
        rf.plt.close(fig)
        return
    example = hydro["example"]
    ax = axes[1]
    b = rf.binned_median(hydro["peak_diff"], hydro["mean_diff"], PEAK_BINS)
    b = b[b["n"] >= MIN_BIN]
    lim = (PEAK_BINS[0], PEAK_BINS[-1])
    ax.plot(lim, lim, color="#E69F00", ls="--", lw=1.0, label="Whole series shifted")
    ax.fill_between(b.x, b.q25, b.q75, color=HYDROGRAPH_STYLES["Collings et al., modified"][0], alpha=0.2, linewidth=0)
    ax.plot(b.x, b["median"], color=HYDROGRAPH_STYLES["Collings et al., modified"][0], lw=1.2, label="Surge rescaled (source)")
    ax.axhline(0, color="0.6", lw=0.5)
    ax.axvline(0, color="0.6", lw=0.5)
    ax.set_xlim(*lim)
    ax.set_xlabel(f"Peak difference at RP{HYDROGRAPH_RP} (m)")
    ax.set_ylabel("±72 h mean level difference (m)")
    ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, handlelength=2.0)
    rf.panel_letters(ax, "b", fontsize=9)

    ax = axes[2]
    for name, (color, ls) in HYDROGRAPH_STYLES.items():
        ax.plot(example["hours"], example[name], color=color, ls=ls, lw=1.0, label=name)
    ax.set_xlim(-36, 36)
    ax.set_xticks([-24, 0, 24])
    ax.set_xlabel("Hours from peak")
    ax.set_ylabel("Water level (m +MSL)")
    ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, handlelength=2.0)
    rf.panel_letters(ax, "c", fontsize=9)
    rf.save_figure(fig, path)
    rf.plt.close(fig)


def hydrograph_comparison(cfg: dict, support_lon: np.ndarray, support_lat: np.ndarray) -> dict:
    """The built source's RP HYDROGRAPH_RP hydrographs against GFM-ST's at the points tiles can use."""
    import geopandas as gpd

    bc = cfg["boundary_conditions"]
    with xr.open_dataset(sp.production_levels_path()) as ds:
        point_ids = ds.station_id.values.astype(str)
    allp = pd.DataFrame({"lon": support_lon, "lat": support_lat})
    rows = np.flatnonzero(nc.in_tile_search(allp, gpd.read_file(cfg["tile_grid"]["path"]),
                                            bc["station_search_buffer_deg"], bc["station_search_min_size_deg"]))
    rfa_hyd = Path(bc["coastal_rfa"]["product_dir"]) / PRODUCT_HYDROGRAPHS_FILENAME
    prod_hyd = sp.production_hydrographs_path()
    p_peak, p_mean = hydrograph_stats(prod_hyd, HYDROGRAPH_RP, rows)
    r_peak, r_mean = hydrograph_stats(rfa_hyd, HYDROGRAPH_RP, rows)
    peak_diff, mean_diff = r_peak - p_peak, r_mean - p_mean
    is_station = ~pd.Series(point_ids[rows]).str.startswith("node_").to_numpy()
    k = example_row(peak_diff, is_station)
    example = {"station_id": point_ids[rows[k]]}
    for name, hyd_path in (("GFM-ST", prod_hyd), ("Collings et al., modified", rfa_hyd)):
        with xr.open_dataset(hyd_path) as ds:
            series = ds[GENERATOR_VARIABLE].sel(return_period=HYDROGRAPH_RP).isel(stations=int(rows[k]))
            example[name] = series.values.astype(np.float64)
            example["hours"] = series.time.values / np.timedelta64(1, "h")
    bins = rf.binned_median(peak_diff, mean_diff, PEAK_BINS).assign(return_period=f"RP{HYDROGRAPH_RP}")
    return {"peak_diff": peak_diff, "mean_diff": mean_diff, "example": example, "bins": bins, "n_points": len(rows),
            "ratio": mean_level_ratio(peak_diff, mean_diff), "paths": (prod_hyd, rfa_hyd)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default=None, help="tables/ and figures/ go here (default: <study>)")
    parser.add_argument("--without-hydrographs", action="store_true",
                        help="leave out fig02 (b, c), which need the coastal_rfa source built on the current product")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = Path(args.out_dir) if args.out_dir else sp.study_dir()
    tables, figures = out / "tables", out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    cfg = sp.config()
    settings = rm.source_settings()
    no_level_km = 3.0 * settings["sigma_km"]
    nodes, n_all = nc.tile_nodes(sp.product_dir(), None, "nodes")
    support_lon, support_lat = rm.support_points()
    rfa_points, rfa_levels = cr.read_rfa(sp.rfa_path())
    pts, lev, keep, bad = rm.source_points(
        rfa_points, rfa_levels, support_lon, support_lat, coast_km=settings["coast_km"],
        outlier_km=settings["outlier_km"], outlier_m=settings["outlier_m"],
        outlier_neighbours=settings["outlier_neighbours"])
    used = keep.copy()
    used[np.flatnonzero(keep)[bad]] = False
    lev, counts = cr.repair_falling_tails(pts, lev, settings["donor_km"])

    lon, lat = nodes.lon.to_numpy(), nodes.lat.to_numpy()
    km = nearest_km(pts, lon, lat)
    cov = coverage_table(km, no_level_km)
    cov.to_csv(tables / "coverage.csv", index=False)
    n_gap = int((km > no_level_km).sum())

    smooth = smoothing_table(pts, lev[:, cr.RFA_RPS.index(SMOOTH_RP)], lon, lat)
    smooth.to_csv(tables / "forcing_smoothing.csv", index=False)

    hydro = None if args.without_hydrographs else hydrograph_comparison(cfg, support_lon, support_lat)
    if hydro is not None:
        hydro["bins"].to_csv(tables / "forcing_hydrographs.csv", index=False)

    rf.apply_style()
    path = figures / "fig01_coverage"
    figure_coverage(nodes, km, no_level_km, rfa_points, used, path)
    rf.write_caption(path, [
        f"The coastal_rfa source gives a level to all but {n_gap} of the {len(nodes)} tile nodes "
        f"({100 * n_gap / len(nodes):.2f} %); RFA points beyond our coastline (rivers, deltas, lagoons) are left "
        "out.",
        f"How the source handles coverage: it keeps the RFA points within {settings['coast_km']:g} km of a product "
        f"point ({int(keep.sum())} of {len(rfa_points)}; {int((~keep).sum())} left out) minus {int(bad.sum())} "
        f"outliers, and gives each node the Gaussian mean of the kept points within 3 sigma ({no_level_km:g} km); a "
        "node without one gets no level from the source, and the tile seeds' inverse-distance mean over the nearest "
        "points with a level covers it. " + nc.nodes_note(len(nodes), n_all, "nodes"),
        f"(a) Tile nodes with no kept RFA point within {no_level_km:g} km, coloured by the distance to the nearest "
        "one; farther nodes drawn on top. Equal Earth projection (EPSG:8857). Distances per class in "
        "tables/coverage.csv.",
        "(b) San Francisco Bay and the Sacramento-San Joaquin Delta: tile nodes (orange squares), RFA points the "
        "source uses (dark blue dots) and leaves out (light blue crosses: beyond "
        f"{settings['coast_km']:g} km of the product's points, or outliers). Land: OSM land polygons. UTM zone 10N "
        "(EPSG:32610).",
        sp.production_stamp(),
    ])

    path = figures / "fig02_forcing"
    figure_forcing(smooth, settings["sigma_km"], hydro, path)
    s = smooth.set_index("sigma_km")
    lead = (f"The source smooths Collings et al. with a {settings['sigma_km']:g} km Gaussian, which cuts the 99th-percentile "
            f"step between neighbouring tile nodes from {s.at[0.0, 'jump_p99_m']:.2f} m to "
            f"{s.at[settings['sigma_km'], 'jump_p99_m']:.2f} m at RP{SMOOTH_RP} for a 99th-percentile change of "
            f"{s.at[settings['sigma_km'], 'change_p99_m']:.2f} m")
    if hydro is None:
        lead += "."
    else:
        lead += (f", and rescales GFM-ST's surge to the Collings et al. peak, so the ±72 h mean level moves by a median "
                 f"{100 * hydro['ratio']:.0f} % of the peak difference (where the peak moves by more than 0.25 m) "
                 "instead of all of it.")
    rf.write_caption(path, [
        lead,
        f"(a) RP{SMOOTH_RP} at the tile nodes for Gaussian sigmas {', '.join(f'{v:g}' for v in SIGMAS_KM)} km (great "
        f"circle, cut at 3 sigma; 0: the nearest kept RFA point within {nc.COAST_KM:g} km), on the kept points with "
        f"falling tails repaired ({counts['falling']} curves): 99th percentile of the step between each node and its "
        f"nearest other node within {PAIR_KM:g} km (blue, solid, circles) and of the change against sigma 0 "
        "(orange, dashed, diamonds); dotted line: the sigma the source uses. Values in tables/forcing_smoothing.csv.",
        *([] if hydro is None else hydrograph_caption(hydro)),
        sp.production_stamp(),
    ])
    log.info("tables in %s, figures in %s", tables, figures)


def hydrograph_caption(hydro: dict) -> list[str]:
    example = hydro["example"]
    prod_hyd, rfa_hyd = hydro["paths"]
    return [
        f"(b) The built source's RP{HYDROGRAPH_RP} hydrographs against GFM-ST's at the {hydro['n_points']} product "
        "points inside a tile's search box: change of the ±72 h mean level against the change of the peak, "
        f"median (blue line) and 25–75 % (band) per {PEAK_BINS[1] - PEAK_BINS[0]:g} m bin with {MIN_BIN} points or "
        "more; the band shows spread between points, not uncertainty; dashed orange: what "
        "shifting the whole series would give (1:1). The source's hydrographs are the storm-tide product's, rebuilt "
        "with the surge scaled so the peak meets the RFA level; tide and negative surge stay. Bins in "
        "tables/forcing_hydrographs.csv.",
        f"(c) RP{HYDROGRAPH_RP} hydrograph at station {example['station_id']}, whose peak difference is the "
        f"{100 * EXAMPLE_QUANTILE:.0f}th percentile over the stations: GFM-ST (vermilion, dashed) and the Collings et al. "
        "source (blue, solid).",
        f"GFM-ST: {prod_hyd}; Collings et al., modified: {rfa_hyd}.",
    ]


if __name__ == "__main__":
    main()
