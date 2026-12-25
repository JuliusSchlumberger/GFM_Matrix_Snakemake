"""Zoom on the Caribbean, the Chinese/Japanese coast and Indonesia: GFM-ST and Collings et al. peak levels.

Per area, maps of GFM-ST's and Collings et al.'s levels at RP100 and RP1000 at the tile nodes (or stations)
and their joint density with a least-squares line,
and tables of the levels per area and per country (median, 95th percentile, maximum and where it lies).
Inputs as node_comparison (Collings et al.: the published levels, datum converted, unless --rfa-levels is given).
Writes <study>/tables/regional_*.csv and <study>/figures/fig07_zoom_<area>.

Usage:
    python studies/coastal_rfa/regional_zoom.py [--rfa-levels <coastal_rfa product_dir>/GFM_storm_tide_levels.nc]
        [--points nodes|stations] [--out-dir DIR]
"""

import argparse
import logging
import sys
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import node_comparison as nc  # noqa: E402
import rfa_figures as rf  # noqa: E402
import rfa_paths as sp  # noqa: E402

log = logging.getLogger(__name__)
ZOOM_RPS = (100, 1000)
# (lon_min, lon_max, lat_min, lat_max), scale bar length (km)
AREAS = {
    "caribbean": ("Caribbean", (-89.0, -59.0, 9.0, 27.5), 500),
    "china_japan": ("Chinese and Japanese coast", (105.0, 146.0, 18.0, 46.0), 500),
    "indonesia": ("Indonesia", (94.0, 142.0, -11.5, 7.0), 500),
}
DATASETS = {"GFM-ST": "prod", "Collings et al.": "rfa", "Dullaart et al.": "coast_rp"}
MAPPED = ("GFM-ST", "Collings et al.")
LEVEL_BREAKS = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
MIN_COUNTRY_POINTS = 50
MAP_WIDTH_MM = 62  # one map column at 180 mm with the density column beside it
FRAME_MM = 34  # panel labels, axis labels and the colour bar


def in_area(nodes: pd.DataFrame, bounds: tuple[float, float, float, float]) -> np.ndarray:
    lon0, lon1, lat0, lat1 = bounds
    return ((nodes.lon >= lon0) & (nodes.lon <= lon1) & (nodes.lat >= lat0) & (nodes.lat <= lat1)).to_numpy()


def level_rows(sub: pd.DataFrame, keys: dict) -> list[dict]:
    """Median, 95th percentile and maximum (with its place) of each dataset's ZOOM_RPS levels in `sub`."""
    rows = []
    for rp in ZOOM_RPS:
        for name, prefix in DATASETS.items():
            v = sub[f"{prefix}_rp{rp}_m"].to_numpy()
            ok = np.isfinite(v)
            if not ok.any():
                continue
            top = sub[ok].iloc[int(np.argmax(v[ok]))]
            rows.append({**keys, "return_period": f"RP{rp}", "dataset": name, "n": int(ok.sum()),
                         "median_m": np.median(v[ok]), "p95_m": np.quantile(v[ok], 0.95), "max_m": v[ok].max(),
                         "max_lon": top.lon, "max_lat": top.lat, "max_region": top.region})
    return rows


def area_tables(nodes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Levels per area and per country (MIN_COUNTRY_POINTS points or more) of each area."""
    areas, countries = [], []
    for key, (label, bounds, _) in AREAS.items():
        sub = nodes[in_area(nodes, bounds)]
        areas += level_rows(sub, {"area": label})
        country = sub.region.str.rsplit(", ", n=1).str[-1]
        for code in sorted(country.unique()):
            part = sub[country == code]
            if len(part) >= MIN_COUNTRY_POINTS:
                countries += level_rows(part, {"area": label, "country": code})
    return pd.DataFrame(areas), pd.DataFrame(countries)


def _scale_bar(ax, km: float) -> None:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x, y = x0 + 0.05 * (x1 - x0), y0 + 0.06 * (y1 - y0)
    ax.plot([x, x + km * 1000], [y, y], color="k", linewidth=1.2, solid_capstyle="butt", zorder=5)
    ax.text(x + km * 500, y + 0.015 * (y1 - y0), f"{km:g} km", ha="center", va="bottom", fontsize=6.5, zorder=5)


def area_correlation(nodes: pd.DataFrame) -> pd.DataFrame:
    """Fit of Collings et al. on GFM-ST levels per area and ZOOM_RPS (rfa_figures.fit_stats)."""
    rows = []
    for key, (label, bounds, _) in AREAS.items():
        sub = nodes[in_area(nodes, bounds)]
        for rp in ZOOM_RPS:
            rows.append({"area": label, "return_period": f"RP{rp}",
                         **rf.fit_stats(sub[f"prod_rp{rp}_m"], sub[f"rfa_rp{rp}_m"])})
    return pd.DataFrame(rows)


def figure_area(nodes: pd.DataFrame, key: str, fits: pd.DataFrame, points: str, path: Path) -> None:
    label, bounds, bar_km = AREAS[key]
    lon0, lon1, lat0, lat1 = bounds
    proj = ccrs.LambertAzimuthalEqualArea(central_longitude=(lon0 + lon1) / 2, central_latitude=(lat0 + lat1) / 2)
    sub = nodes[in_area(nodes, bounds)]
    norm = BoundaryNorm(LEVEL_BREAKS, rf.plt.get_cmap(rf.SEQ_CMAP).N, extend="both")
    aspect = (lat1 - lat0) / ((lon1 - lon0) * np.cos(np.radians((lat0 + lat1) / 2)))
    height_mm = 2 * MAP_WIDTH_MM * aspect + FRAME_MM
    fig = rf.plt.figure(figsize=(rf.DOUBLE_COLUMN_MM / 25.4, height_mm / 25.4))
    outer = fig.add_gridspec(1, 2, width_ratios=[2, 0.78], wspace=0.2)
    map_gs = outer[0].subgridspec(2, 2, hspace=0.16, wspace=0.04)
    dens_gs = outer[1].subgridspec(2, 1, hspace=0.45)
    xlim = rf.level_limits(*[sub[f"prod_rp{rp}_m"] for rp in ZOOM_RPS])
    ylim = rf.level_limits(*[sub[f"rfa_rp{rp}_m"] for rp in ZOOM_RPS])
    maps, dens = [], []
    for i, rp in enumerate(ZOOM_RPS):
        for j, name in enumerate(MAPPED):
            ax = fig.add_subplot(map_gs[i, j], projection=proj)
            maps.append(ax)
            ax.set_extent([lon0, lon1, lat0, lat1], crs=rf.PC)
            ax.add_feature(cfeature.LAND, facecolor=rf.LAND_COLOR, edgecolor="none", zorder=0)
            ax.coastlines(resolution="50m", linewidth=0.25, color="0.45")
            v = sub[f"{DATASETS[name]}_rp{rp}_m"].to_numpy()
            order = np.argsort(np.nan_to_num(v, nan=-np.inf))  # high levels drawn last
            sc = ax.scatter(sub.lon.to_numpy()[order], sub.lat.to_numpy()[order], c=v[order], s=1.2,
                            cmap=rf.SEQ_CMAP, norm=norm, transform=rf.PC, linewidths=0, rasterized=True, zorder=2)
            _scale_bar(ax, bar_km)
            rf.panel_letters(ax, "abcdef"[3 * i + j], fontsize=8, label=f"{name}, RP{rp}")
        ax = fig.add_subplot(dens_gs[i])
        dens.append(ax)
        fit = fits[(fits.area == label) & (fits.return_period == f"RP{rp}")].iloc[0]
        rf.density_panel(ax, sub[f"prod_rp{rp}_m"], sub[f"rfa_rp{rp}_m"], xlim, ylim, fit)
        ax.set_xlabel("GFM-ST (m)")
        ax.set_ylabel("Collings et al. (m)")
        rf.panel_letters(ax, "abcdef"[3 * i + 2], fontsize=8, label=f"RP{rp}")
    cb = fig.colorbar(sc, ax=maps, orientation="horizontal", fraction=0.04, pad=0.04, extend="both", shrink=0.7,
                      ticks=LEVEL_BREAKS)
    cb.set_ticklabels([f"{v:g}" for v in LEVEL_BREAKS])
    cb.set_label("Storm-tide level (m above local MSL)")
    for i, ax in enumerate(dens):  # same height as the map row, whose aspect cartopy fixes at draw time
        row = maps[2 * i + 1]
        row.apply_aspect()
        m, d = row.get_position(), ax.get_position()
        ax.set_position([d.x0, m.y0, d.width, m.height])
    rf.save_figure(fig, path)
    rf.plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rfa-levels", default=None,
                        help="map the built coastal_rfa source's levels file instead of the published RFA levels")
    parser.add_argument("--points", choices=sorted(nc.POINT_FILES), default="nodes",
                        help="map the coastline nodes or the COAST-RP/GTSM stations (outputs suffixed _stations)")
    parser.add_argument("--out-dir", default=None, help="tables/ and figures/ go here (default: <study>)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rfa_levels = Path(args.rfa_levels) if args.rfa_levels else None
    out = Path(args.out_dir) if args.out_dir else sp.study_dir()
    tables, figures = out / "tables", out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    points = args.points
    sfx = "" if points == "nodes" else "_stations"

    nodes, n_all = nc.tile_nodes(sp.product_dir(), rfa_levels, points)
    nc.add_regions(nodes)
    areas, countries = area_tables(nodes)
    areas.to_csv(tables / f"regional_levels{sfx}.csv", index=False)
    countries.to_csv(tables / f"regional_levels_by_country{sfx}.csv", index=False)
    fits = area_correlation(nodes)
    fits.to_csv(tables / f"regional_correlation{sfx}.csv", index=False)

    rf.apply_style()
    for key, (label, bounds, bar_km) in AREAS.items():
        path = figures / f"fig07_zoom_{key}{sfx}"
        figure_area(nodes, key, fits, points, path)
        a = areas[areas.area == label].set_index(["return_period", "dataset"])
        lead = "; ".join(
            f"RP{rp}: GFM-ST median {a.at[(f'RP{rp}', 'GFM-ST'), 'median_m']:.2f} m (max "
            f"{a.at[(f'RP{rp}', 'GFM-ST'), 'max_m']:.2f} m), Collings et al. median {a.at[(f'RP{rp}', 'Collings et al.'), 'median_m']:.2f} m "
            f"(max {a.at[(f'RP{rp}', 'Collings et al.'), 'max_m']:.2f} m)" for rp in ZOOM_RPS)
        f = fits[fits.area == label].set_index("return_period")
        fit_lead = "; ".join(f"RP{rp} r = {f.at[f'RP{rp}', 'pearson_r']:.2f}, ρ = {f.at[f'RP{rp}', 'spearman_rho']:.2f}"
                             for rp in ZOOM_RPS)
        lon0, lon1, lat0, lat1 = bounds
        rf.write_caption(path, [
            f"Storm-tide levels in the {label} area — {lead}.",
            nc.datasets_note(rfa_levels, points) + " " + nc.nodes_note(len(nodes), n_all, points),
            f"(a, b) GFM-ST and Collings et al. at RP100; (d, e) at RP1000. Each dot is one {points[:-1]}, higher levels "
            f"drawn on top; one sequential scale for all maps, arrows beyond {LEVEL_BREAKS[0]:g} and "
            f"{LEVEL_BREAKS[-1]:g} m. Area {lon0:g}° to {lon1:g}° E, {lat0:g}° to {lat1:g}° N; Lambert azimuthal "
            f"equal-area projection centred on the area; scale bar {bar_km:g} km.",
            f"(c, f) Collings et al. against GFM-ST at the same {points}, RP100 and RP1000 ({fit_lead}): "
            + rf.count_classes_note(points) + "; axes from 0 m to the highest level of each "
            "dataset at either return period; dashed grey: 1:1; black: least-squares line of Collings et al. on GFM-ST "
            "over all finite pairs (r: Pearson correlation, ρ: Spearman rank correlation). Fits and counts in "
            f"tables/regional_correlation{sfx}.csv.",
            f"Levels per area and per country ({MIN_COUNTRY_POINTS} {points} or more; median, 95th percentile, "
            f"maximum and where it lies, Dullaart et al. for reference): tables/regional_levels{sfx}.csv and "
            f"tables/regional_levels_by_country{sfx}.csv.",
        ])
    log.info("tables in %s, figures in %s", tables, figures)


if __name__ == "__main__":
    main()
