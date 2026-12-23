"""Compare the pipeline's coastal_rfa boundary forcing with production's (gfm_product), as both are built.

Compares at the return periods both have, and checks the RFA hydrographs at all of its own. Reads
both product-layout level files (local MSL), the scenario NetCDFs at SLR_0 (DEM datum) and the
hydrograph files, of config.yml and of the coastal_rfa scenario (snakemake_workflow/config/coastal_rfa.yml,
materialized). The RFA source must be built on the production build compared against (same points).
Writes <study>/tables/sources_levels.csv, sources_level_source.csv, sources_scenarios.csv,
sources_hydrographs.csv and <study>/figures/fig09_sources.

Usage:
    python studies/coastal_rfa/compare_sources.py [--rfa-config <coastal_rfa_materialized.yml>]
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfa_figures as rf  # noqa: E402
import rfa_paths as sp  # noqa: E402

sys.path.insert(0, str(sp.REPO / "src"))
import boundaries  # noqa: E402
import coastal_rfa as cr  # noqa: E402
import storm_tide_product as stp  # noqa: E402
from event_volume import GENERATOR_VARIABLE  # noqa: E402

log = logging.getLogger(__name__)
RFA_CONFIG = sp.REPO / "snakemake_workflow" / "config" / "coastal_rfa_materialized.yml"
RPS = [rp for rp in stp.RPS if rp in cr.RFA_RPS]
FIGURE_RP = 100
BLOCK = 50_000
DIFF_BREAKS = [-1.0, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1.0]
DIFF_TICKS = [-1.0, -0.5, -0.1, 0.1, 0.5, 1.0]
KIND_STYLES = {"station": {"color": "#E69F00", "ls": "-"}, "node": {"color": "#56B4E9", "ls": "--"}}
PEAK_BINS = np.arange(-1.0, 1.01, 0.1)


def point_kind(station_id: np.ndarray) -> np.ndarray:
    return np.where(pd.Series(station_id).astype(str).str.startswith("node_"), "node", "station")


def check_same_points(prod: xr.Dataset, rfa: xr.Dataset, what: str) -> None:
    if prod.sizes["stations"] != rfa.sizes["stations"] or not (
            np.allclose(prod.station_x_coordinate.values, rfa.station_x_coordinate.values)
            and np.allclose(prod.station_y_coordinate.values, rfa.station_y_coordinate.values)):
        raise ValueError(f"{what}: the RFA source holds other points than production: rebuild it on this product")


def difference_summary(diff: np.ndarray, kind: np.ndarray, rps: list[int]) -> pd.DataFrame:
    """Quantiles of `diff` (points, rps) per RP, for all points and per kind; NaN left out."""
    rows = []
    for j, rp in enumerate(rps):
        for group in ("all", *sorted(set(kind))):
            d = diff[:, j] if group == "all" else diff[kind == group, j]
            n_total = len(d)
            d = d[np.isfinite(d)]
            row = {"return_period": f"RP{rp}", "points": group, "n": len(d), "n_without": n_total - len(d)}
            if len(d):
                row |= {"median_m": np.median(d), "p05_m": np.quantile(d, 0.05), "p95_m": np.quantile(d, 0.95),
                        "mean_abs_m": np.abs(d).mean()}
            rows.append(row)
    return pd.DataFrame(rows)


def window_stats(hyd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Peak and mean of each hydrograph (points, time); NaN where a point has none."""
    finite = np.isfinite(hyd).any(axis=1)
    peak, mean = np.full(len(hyd), np.nan), np.full(len(hyd), np.nan)
    peak[finite] = np.nanmax(hyd[finite], axis=1)
    mean[finite] = np.nanmean(hyd[finite], axis=1)
    return peak, mean


def read_levels(path: Path, rps: list[int]) -> tuple[xr.Dataset, np.ndarray]:
    ds = xr.open_dataset(path)
    return ds, np.column_stack([ds[f"storm_tide_rp_{rp:04d}"].values.astype(np.float64) for rp in rps])


def hydrograph_stats(path: Path, rp: int) -> tuple[np.ndarray, np.ndarray]:
    with xr.open_dataset(path) as ds:
        var = ds[GENERATOR_VARIABLE].sel(return_period=rp)
        parts = [window_stats(var.isel(stations=slice(i, i + BLOCK)).values.astype(np.float64))
                 for i in range(0, ds.sizes["stations"], BLOCK)]
    return np.concatenate([p for p, _ in parts]), np.concatenate([m for _, m in parts])


def scenario_values(config: dict, rp: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bc = config["boundary_conditions"]
    fmt = {"return_period": f"RP{rp}", "waterlevel_name": "SLR_0"}
    with xr.open_dataset(Path(bc["waterlevel_nc_dir"]) / bc["nc_filename_template"].format(**fmt)) as ds:
        return (ds.station_x_coordinate.values, ds.station_y_coordinate.values,
                ds[bc["nc_variable_template"].format(**fmt)].values.astype(np.float64))


def stamp(path: Path) -> str:
    return f"{path} (modified {os.path.getmtime(path):.0f})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rfa-config", default=str(RFA_CONFIG))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    prod_cfg, rfa_cfg = sp.config(), sp.config(args.rfa_config)
    if boundaries.storm_tide_source(prod_cfg) != "gfm_product" or boundaries.storm_tide_source(rfa_cfg) != "coastal_rfa":
        raise SystemExit("compare config.yml (gfm_product) with the coastal_rfa scenario (coastal_rfa)")
    coast_rp = sp.coast_rp_paths()["total"]
    prod_levels_path = boundaries.storm_tide_levels_path(prod_cfg, coast_rp)
    rfa_levels_path = boundaries.storm_tide_levels_path(rfa_cfg, coast_rp)
    tables, figures = sp.study_dir() / "tables", sp.figures_dir()
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    prod_ds, prod = read_levels(prod_levels_path, RPS)
    rfa_ds, rfa_all = read_levels(rfa_levels_path, list(cr.RFA_RPS))
    rfa = rfa_all[:, [cr.RFA_RPS.index(rp) for rp in RPS]]
    check_same_points(prod_ds, rfa_ds, str(rfa_levels_path))
    lon, lat = prod_ds.station_x_coordinate.values, prod_ds.station_y_coordinate.values
    kind = point_kind(prod_ds.station_id.values)
    level_source = rfa_ds["level_source"].values.astype(str)
    prod_ds.close()
    rfa_ds.close()
    diff = rfa - prod
    difference_summary(diff, kind, RPS).to_csv(tables / "sources_levels.csv", index=False)
    pd.crosstab(level_source, kind).rename_axis(index="level_source", columns="points").to_csv(
        tables / "sources_level_source.csv")

    scen_rps = [rp for rp in RPS if rp in prod_cfg["boundary_conditions"]["return_periods"]
                and rp in rfa_cfg["boundary_conditions"]["return_periods"]]
    north = lat > float(prod_cfg["boundary_conditions"]["coastrp_min_lat"])
    scen_diff = np.full((int(north.sum()), len(scen_rps)), np.nan)
    for j, rp in enumerate(scen_rps):
        x, y, p = scenario_values(prod_cfg, rp)
        rx, ry, r = scenario_values(rfa_cfg, rp)
        if not (np.allclose(x, rx) and np.allclose(y, ry) and np.allclose(x, lon[north])):
            raise ValueError(f"RP{rp}: the scenario NetCDFs hold other stations than the product's points north "
                             "of coastrp_min_lat")
        scen_diff[:, j] = r - p
    scen = difference_summary(scen_diff, kind[north], scen_rps)
    # Both scenario builds add the same MDT and 2020 offset, so their difference is the level difference.
    consistency = np.abs(scen_diff - diff[north][:, [RPS.index(rp) for rp in scen_rps]])
    scen["max_abs_minus_level_difference_m"] = [
        np.nanmax(consistency[:, scen_rps.index(int(r[2:]))]) if np.isfinite(consistency).any() else np.nan
        for r in scen.return_period]
    scen.to_csv(tables / "sources_scenarios.csv", index=False)

    hyd_rows, figure_hyd = [], None
    for k, rp in enumerate(cr.RFA_RPS):  # RP1, RP20, RP200: the RFA source's own hydrographs only
        r_peak, r_mean = hydrograph_stats(boundaries.storm_tide_hydrograph_path(rfa_cfg), rp)
        checks = [("rfa", r_peak, rfa_all[:, k])]
        if rp in RPS:
            p_peak, p_mean = hydrograph_stats(boundaries.storm_tide_hydrograph_path(prod_cfg), rp)
            checks.insert(0, ("production", p_peak, prod[:, RPS.index(rp)]))
        for name, peak, level in checks:
            off = np.abs(peak - level)
            off = off[np.isfinite(off)]
            hyd_rows.append({"return_period": f"RP{rp}", "quantity": f"|peak - level| {name}", "n": len(off),
                             "median_m": np.median(off) if len(off) else np.nan,
                             "max_m": off.max() if len(off) else np.nan})
        if rp not in RPS:
            continue
        for name, d in (("peak rfa - production", r_peak - p_peak), ("+-72 h mean rfa - production", r_mean - p_mean)):
            d = d[np.isfinite(d)]
            hyd_rows.append({"return_period": f"RP{rp}", "quantity": name, "n": len(d),
                             "median_m": np.median(d) if len(d) else np.nan,
                             "p05_m": np.quantile(d, 0.05) if len(d) else np.nan,
                             "p95_m": np.quantile(d, 0.95) if len(d) else np.nan})
        if rp == FIGURE_RP:
            figure_hyd = (r_peak - p_peak, r_mean - p_mean)
    pd.DataFrame(hyd_rows).to_csv(tables / "sources_hydrographs.csv", index=False)

    rf.apply_style()
    fig = rf.plt.figure(figsize=(rf.DOUBLE_COLUMN_MM / 25.4, 150 / 25.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0], hspace=0.3, wspace=0.3)
    ax = fig.add_subplot(grid[0, :], projection=rf.MAP_PROJ)
    j100 = RPS.index(FIGURE_RP)
    sc = rf.global_map(ax, lon, lat, diff[:, j100], DIFF_BREAKS, rf.DIFF_CMAP,
                       label=f"RFA v2 − production, RP{FIGURE_RP} (m)", ticks=DIFF_TICKS)
    sc.colorbar.set_ticklabels([f"{v:g}".replace("-", "−") for v in DIFF_TICKS])
    rf.panel_letters(ax, "a", fontsize=9)

    ax = fig.add_subplot(grid[1, 0])
    for name, style in KIND_STYLES.items():
        sel = kind == name
        q = np.nanquantile(diff[sel], [0.05, 0.5, 0.95], axis=0)
        ax.fill_between(RPS, q[0], q[2], color=style["color"], alpha=0.2, linewidth=0)
        ax.plot(RPS, q[1], color=style["color"], ls=style["ls"], label="Stations" if name == "station" else "Coastline nodes")
    ax.axhline(0, color="0.6", linewidth=0.5)
    ax.set_xscale("log")
    ax.set_xticks(RPS, ["" if rp == 500 else str(rp) for rp in RPS])  # 500 and 1000 collide at this width
    ax.minorticks_off()
    ax.set_xlabel("Return period (years, log scale)")
    ax.set_ylabel("RFA v2 − production (m)")
    ax.legend(frameon=False, loc="upper left")
    rf.panel_letters(ax, "b", fontsize=9)

    ax = fig.add_subplot(grid[1, 1])
    b = rf.binned_median(figure_hyd[0], figure_hyd[1], PEAK_BINS)
    ax.fill_between(b.x, b.q25, b.q75, color="0.3", alpha=0.2, linewidth=0)
    ax.plot(b.x, b["median"], color="0.1")
    ax.axhline(0, color="0.6", linewidth=0.5)
    ax.axvline(0, color="0.6", linewidth=0.5)
    ax.set_xlabel(f"Peak difference, RP{FIGURE_RP} (m)")
    ax.set_ylabel("±72 h mean level difference (m)")
    rf.panel_letters(ax, "c", fontsize=9)
    out = figures / "fig09_sources"
    rf.save_figure(fig, out)
    rf.plt.close(fig)

    d100 = diff[:, j100][np.isfinite(diff[:, j100])]
    peak_d, mean_d = figure_hyd
    big = np.isfinite(peak_d) & np.isfinite(mean_d) & (np.abs(peak_d) > 0.1)
    response = (f"its hydrographs' ±72 h mean level moves by a median {np.median(mean_d[big] / peak_d[big]):.2f} m "
                "per metre of peak difference" if big.any() else "no hydrograph peak differs by more than 0.1 m")
    rf.write_caption(out, [
        f"At RP{FIGURE_RP} the RFA v2 boundary forcing lies a median {np.median(d100):+.2f} m from production's "
        f"(5–95 %: {np.quantile(d100, 0.05):+.2f} to {np.quantile(d100, 0.95):+.2f} m), and {response}.",
        "Both as the pipeline builds them: production = storm_tide_source gfm_product (config.yml); RFA v2 = "
        "storm_tide_source coastal_rfa (coastal_rfa scenario: smoothed, falling tails repaired, datum converted, "
        "hydrographs rebuilt on its levels). Levels in local mean sea level; at the same MDT and 2020 offset the "
        "difference is the same in the DEM datum.",
        f"(a) RFA v2 − production at RP{FIGURE_RP}, median per 1° cell over stations and coastline nodes; diverging "
        "scale centred on 0, arrows: beyond ±1 m.",
        "(b) Median (line) and 5–95 % range (band) of RFA v2 − production per return period; orange solid: "
        "stations, blue dashed: coastline nodes.",
        f"(c) RP{FIGURE_RP} hydrographs: difference of the ±72 h mean level against the peak difference, median (line) "
        "and 25–75 % range (band) in 0.1 m bins.",
        rf.CRS_NOTE,
        f"Production: {stamp(prod_levels_path)}; RFA v2 source: {stamp(rfa_levels_path)}.",
    ])
    log.info("tables in %s, figure %s", tables, out)


if __name__ == "__main__":
    main()
