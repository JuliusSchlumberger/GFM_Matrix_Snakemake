"""Split the MDT's reference geoid minus the DEM's geoid into level, tide-system and shape terms.

The MDT (CNES-CLS22) counts from GOCO06s on the TOPEX/Poseidon level surface in the mean-tide
system; the corrected DEM counts from XGM2019e's shape on EGM2008's level surface, tide free
(src/vertical_datum.py, src/mdt_conventions.py). Their difference is
  level (constant) + permanent tide (P2(sin lat)) + GOCO06s - XGM2019e to degree 300
  - XGM2019e above degree 300,
each written as a 0.05 deg GeoTIFF, sampled at the COAST-RP stations and drawn in one figure.
Entry point `main()`: ``python studies/vertical_reference/compare_geoids.py --out-dir <dir>``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs  # noqa: E402
import cartopy.feature as cfeature  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
import xarray as xr  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import BoundaryNorm  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
from config_utils import load_config  # noqa: E402
from figure_style import (  # noqa: E402
    DOUBLE_COLUMN_MM, GRID, INK, LAND_COLOR, MM_PER_INCH, MUTED, apply_style, panel_letters, save_figure,
    write_caption,
)
from mdt_conventions import (  # noqa: E402
    GM_M3_S2, ellipsoid_potential, mdt_convention_shift,
)
from vertical_datum import (  # noqa: E402
    EGM2008_RADIUS_M, GEOID_OFFSET_STEP_DEG, geoid_height_grid, sample_geoid_offset_at_points,
    tide_free_coefficients, write_grid_raster,
)

log = logging.getLogger(__name__)

TP_SEMI_MAJOR_AXIS_M = 6378136.3  # TOPEX/Poseidon ellipsoid, the MDT file's crs variable
TP_INVERSE_FLATTENING = 298.257
SPLIT_DEGREE = 300  # GOCO06s' maximum degree
MIN_STATION_LAT = -60.0  # prepare_boundary_conditions drops the Antarctic ice-shelf stations
PLOT_BLOCK = 20  # 0.05 deg cells per side of a 1 deg map cell
TIDE_SYSTEMS = (("mean_tide", "Mean tide (the MDT's)", "-"), ("zero_tide", "Zero tide (GOCO06s file)", "--"),
                ("tide_free", "Tide free (the DEM's)", ":"))
SHAPE_TERMS = ("shape_to_300", "shape_above_300")
TERM_LABELS = {"level": "Level surface", "tide": "Permanent tide", "shape_to_300": "Shape, degree 2-300",
               "shape_above_300": "Shape, degree > 300", "total": "Total"}
BREAKS_M = (-0.8, -0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4, 0.8)
DIVERGING_CMAP = "RdBu_r"
RMS_BREAKS_M = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)
RMS_CMAP = "Purples"


def degree_band_coefficients(coeffs: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Return `coeffs` (2, L+1, L+1) truncated to degree `hi` with degrees below `lo` zeroed."""
    band = coeffs[:, : hi + 1, : hi + 1].copy()
    band[:, :lo, :] = 0.0
    return band


def shape_terms(goco_gfc: Path, xgm_gfc: Path, step_deg: float) -> dict[str, np.ndarray]:
    """Return N_GOCO06s - N_XGM2019e (m) to degree 300 and above it, both tide free, degree 2 up."""
    xgm = tide_free_coefficients(xgm_gfc, _max_degree(xgm_gfc), GM_M3_S2, EGM2008_RADIUS_M)
    goco = tide_free_coefficients(goco_gfc, SPLIT_DEGREE, GM_M3_S2, EGM2008_RADIUS_M)
    low = degree_band_coefficients(goco, 2, SPLIT_DEGREE) - degree_band_coefficients(xgm, 2, SPLIT_DEGREE)
    high = -degree_band_coefficients(xgm, SPLIT_DEGREE + 1, xgm.shape[1] - 1)
    log.info("degree 2-%d", SPLIT_DEGREE)
    to_300 = geoid_height_grid(low, GM_M3_S2, EGM2008_RADIUS_M, step_deg)
    log.info("degree %d-%d", SPLIT_DEGREE + 1, xgm.shape[1] - 1)
    above_300 = geoid_height_grid(high, GM_M3_S2, EGM2008_RADIUS_M, step_deg)
    return {"shape_to_300": to_300, "shape_above_300": above_300}


def convention_terms(lat_deg: np.ndarray, tide_system: str = "mean_tide") -> tuple[float, np.ndarray]:
    """Return (level, tide) in m: the reference geoid's height above the DEM's from its conventions."""
    tp_potential = ellipsoid_potential(TP_SEMI_MAJOR_AXIS_M, TP_INVERSE_FLATTENING)
    level = float(mdt_convention_shift(0.0, reference_potential_m2_s2=tp_potential, tide_system="tide_free"))
    total = mdt_convention_shift(lat_deg, reference_potential_m2_s2=tp_potential, tide_system=tide_system)
    return level, np.asarray(total) - level


def _max_degree(gfc: Path) -> int:
    with open(gfc, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("max_degree"):
                return int(line.split()[1])
    raise ValueError(f"{gfc} states no max_degree")


def _catalog_path(config: dict, key: str) -> Path:
    with open(_REPO / config["paths"]["hydromt_data_catalog"], encoding="utf-8") as f:
        return Path(config["paths"]["root"]) / yaml.safe_load(f)[key]["path"]


def build_rasters(config: dict, out_dir: Path, step_deg: float) -> dict[str, Path]:
    paths = {name: out_dir / f"{name}.tif" for name in (*SHAPE_TERMS, "total")}
    if all(p.exists() for p in paths.values()):
        return paths
    shapes = shape_terms(_catalog_path(config, "goco06s"), _catalog_path(config, "xgm2019e"), step_deg)
    n_lat, n_lon = shapes["shape_to_300"].shape
    lat = 90.0 - step_deg * (np.arange(n_lat) + 0.5)
    level, tide = convention_terms(lat)
    total = shapes["shape_to_300"] + shapes["shape_above_300"] + (level + tide)[:, None].astype(np.float32)
    transform = from_origin(-180.0, 90.0, step_deg, step_deg)
    for name, values in (*shapes.items(), ("total", total)):
        write_grid_raster(values.astype(np.float32), transform, "EPSG:4326", paths[name])
    return paths


def station_terms(config: dict, rasters: dict[str, Path]) -> pd.DataFrame:
    with xr.open_dataset(_catalog_path(config, "coast_rp")) as ds:
        lon = ds["station_x_coordinate"].values.astype(float)
        lat = ds["station_y_coordinate"].values.astype(float)
        ids = ds["station_id"].values.astype(str)
    keep = lat >= MIN_STATION_LAT
    lon, lat, ids = lon[keep], lat[keep], ids[keep]
    level, tide = convention_terms(lat)
    table = pd.DataFrame({"station_id": ids, "lon": lon, "lat": lat, "level": level, "tide": tide})
    for name in (*SHAPE_TERMS, "total"):
        table[name] = sample_geoid_offset_at_points(rasters[name], lon, lat)
    return table


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for term in TERM_LABELS:
        x = table[term].dropna().to_numpy()
        rows.append({"term": term, "n": x.size, "median_m": np.median(x), "p05_m": np.percentile(x, 5),
                     "p95_m": np.percentile(x, 95), "robust_sd_m": 1.4826 * np.median(np.abs(x - np.median(x))),
                     "share_abs_gt_0.1m": np.mean(np.abs(x) > 0.1), "share_abs_gt_0.2m": np.mean(np.abs(x) > 0.2)})
    return pd.DataFrame(rows)


def _block_stat(path: Path, stat: str) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    with rasterio.open(path) as src:
        values = src.read(1).astype(np.float64)
        bounds = src.bounds
    n_lat, n_lon = (s // PLOT_BLOCK for s in values.shape)
    blocks = values[: n_lat * PLOT_BLOCK, : n_lon * PLOT_BLOCK].reshape(n_lat, PLOT_BLOCK, n_lon, PLOT_BLOCK)
    coarse = blocks.mean(axis=(1, 3)) if stat == "mean" else np.sqrt((blocks**2).mean(axis=(1, 3)))
    return coarse, (bounds.left, bounds.right, bounds.bottom, bounds.top)


def _draw_map(ax, path: Path, stat: str, cmap: str, norm: BoundaryNorm):
    values, extent = _block_stat(path, stat)
    image = ax.imshow(values, extent=extent, transform=ccrs.PlateCarree(), cmap=cmap, norm=norm,
                      origin="upper", regrid_shape=800, interpolation="nearest", rasterized=True)
    ax.add_feature(cfeature.LAND, facecolor=LAND_COLOR, edgecolor="none", zorder=2)
    ax.add_feature(cfeature.COASTLINE, edgecolor=MUTED, linewidth=0.3, zorder=3)
    ax.set_global()
    ax.spines["geo"].set_edgecolor(MUTED)
    ax.spines["geo"].set_linewidth(0.5)
    return image


def draw_figure(rasters: dict[str, Path], table: pd.DataFrame, figure_path: Path) -> None:
    apply_style()
    width_in = DOUBLE_COLUMN_MM / MM_PER_INCH
    fig = plt.figure(figsize=(width_in, width_in * 1.0))
    grid = fig.add_gridspec(3, 2, height_ratios=(1.0, 1.0, 0.75), hspace=0.55, wspace=0.25)
    proj = ccrs.EqualEarth()

    ax_total = fig.add_subplot(grid[0, 0], projection=proj)
    norm = BoundaryNorm(BREAKS_M, plt.get_cmap(DIVERGING_CMAP).N, extend="both")
    image = _draw_map(ax_total, rasters["total"], "mean", DIVERGING_CMAP, norm)
    cbar = fig.colorbar(image, ax=ax_total, orientation="horizontal", shrink=0.9, pad=0.04, aspect=35,
                        ticks=(-0.8, -0.4, -0.1, 0.1, 0.4, 0.8))
    cbar.set_label("Mean per 1 degree cell (m)")
    panel_letters(ax_total, "a", fontsize=9, label="Total")

    ax_conv = fig.add_subplot(grid[0, 1])
    lat = np.linspace(-80.0, 80.0, 321)
    for system, label, style in TIDE_SYSTEMS:
        level, tide = convention_terms(lat, system)
        ax_conv.plot(level + tide, lat, color=INK, linestyle=style, label=label)
    ax_conv.axvline(level, color=MUTED, linewidth=0.8, linestyle="-.", label="Level surface alone")
    ax_conv.axvline(0.0, color=GRID, linewidth=0.6, zorder=0)
    ax_conv.set_xlabel("Level surface + permanent tide (m)")
    ax_conv.set_ylabel("Latitude (degrees)")
    ax_conv.set_yticks(range(-80, 81, 40))
    ax_conv.set_xlim(-0.6, 0.4)
    ax_conv.legend(frameon=False, loc="center right", fontsize=7)
    panel_letters(ax_conv, "b", fontsize=9, label="Level surface and tide system")

    rms_norm = BoundaryNorm(RMS_BREAKS_M, plt.get_cmap(RMS_CMAP).N, extend="max")
    shape_axes = []
    for col, term in enumerate(SHAPE_TERMS):
        ax = fig.add_subplot(grid[1, col], projection=proj)
        rms_image = _draw_map(ax, rasters[term], "rms", RMS_CMAP, rms_norm)
        panel_letters(ax, "cd"[col], fontsize=9, label=TERM_LABELS[term])
        shape_axes.append(ax)
    cbar = fig.colorbar(rms_image, ax=shape_axes, orientation="horizontal", shrink=0.45, pad=0.04, aspect=35,
                        ticks=RMS_BREAKS_M)
    cbar.set_label("Root mean square per 1 degree cell (m)")

    ax_box = fig.add_subplot(grid[2, :])
    terms = list(TERM_LABELS)
    data = [table[t].dropna().to_numpy() for t in terms]
    ax_box.boxplot(data[::-1], vert=False, whis=(5, 95), showfliers=False, widths=0.5,
                   medianprops={"color": INK}, boxprops={"color": INK}, whiskerprops={"color": INK},
                   capprops={"color": INK})
    ax_box.set_yticks(range(1, len(terms) + 1), [TERM_LABELS[t] for t in terms[::-1]])
    ax_box.axvline(0.0, color=MUTED, linewidth=0.6)
    ax_box.set_xlabel(f"Reference geoid of the MDT minus geoid of the DEM at the {len(table):,} COAST-RP stations (m)")
    panel_letters(ax_box, "e", fontsize=9, label="Coast")
    save_figure(fig, figure_path)
    plt.close(fig)


def caption_lines(summary: pd.DataFrame, n_stations: int) -> list[str]:
    s = summary.set_index("term")
    level = s.loc["level", "median_m"]
    _, tide_eq = convention_terms(np.array([0.0, 60.0]))
    return [
        f"The MDT's reference geoid lies {-s.loc['total', 'median_m']:.2f} m below the DEM's at the median "
        f"coastal station: the level surface ({level:+.3f} m) and the permanent tide ({tide_eq[0]:+.3f} m at the "
        f"equator, {tide_eq[1]:+.3f} m at 60 degrees) set the large-scale offset; around it the two models' shapes "
        f"scatter by {s.loc['shape_to_300', 'robust_sd_m']:.2f} m up to degree 300 and "
        f"{s.loc['shape_above_300', 'robust_sd_m']:.2f} m above it (robust sd).",
        "",
        "Reference geoid of the MDT (CNES-CLS22): GOCO06s (degree 300) on the level surface of the TOPEX/Poseidon "
        "ellipsoid, mean-tide system. Geoid of the DEM: XGM2019e (degree 2190) on the level surface of the "
        "EGM2008 grid of DeltaDTM, tide free. All terms are the MDT's reference minus the DEM's geoid; "
        "negative: the MDT's reference is lower, so the MDT reads that much too high in the DEM's datum.",
        "(a) Total, mean per 1 degree cell of a 0.05 degree grid (blue: reference lower); arrows on the colour "
        "bar: values beyond it. (b) The conventions against latitude, GOCO06s in each tide system on the T/P "
        "level surface: mean tide (solid, the MDT's), zero tide (dashed, the GOCO06s file's), tide free "
        "(dotted, the DEM's, on the dash-dot level-surface line). "
        "(c) GOCO06s minus XGM2019e, degrees 2-300, both tide free: where the two models disagree at the same "
        "wavelengths (GOCO06s noise between degrees 200 and 300, surface gravity in XGM2019e). (d) Minus "
        "XGM2019e above degree 300 (half wavelength < 67 km): geoid detail GOCO06s does not resolve. "
        "(c), (d): root mean square per 1 degree cell, one colour scale.",
        f"(e) Each term at the {n_stations:,} COAST-RP stations north of 60 S: median (line), quartiles (box), "
        "5-95 % (whiskers).",
        "Maps: Equal Earth projection; land in grey (the field continues under it).",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=_REPO / "snakemake_workflow/config/config.yml")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="default: <investigations_root>/vertical_reference/geoid_comparison")
    parser.add_argument("--step-deg", type=float, default=GEOID_OFFSET_STEP_DEG)
    args = parser.parse_args()
    logging.basicConfig(format="%(asctime)s %(message)s")
    log.setLevel(logging.INFO)

    config = load_config(args.config)
    out_dir = args.out_dir or Path(config["paths"]["investigations_root"]) / "vertical_reference" / "geoid_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    rasters = build_rasters(config, out_dir, args.step_deg)
    table = station_terms(config, rasters)
    table.to_csv(out_dir / "coast_stations.csv", index=False)
    summary = summarize(table)
    summary.to_csv(out_dir / "coast_summary.csv", index=False)
    print(summary.to_string(index=False, float_format="%.3f"))
    figure_path = out_dir / "figures" / "geoid_comparison.png"
    figure_path.parent.mkdir(exist_ok=True)
    draw_figure(rasters, table, figure_path)
    write_caption(figure_path, caption_lines(summary, len(table)))


if __name__ == "__main__":
    main()
