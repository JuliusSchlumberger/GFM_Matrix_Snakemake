"""Map how SF Bay's hit/miss/false-alarm cells change from the global-input to the local-input run.

Entry point: main(). Reads the model-grid agreement rasters validate_sf_bay.py --out-dir writes for
each run, takes the global categories onto the local grid (nearest), and writes the change map with
its caption to --out and the global x local cross-table of areas (km2) to --local-dir.

Usage:
    python validation/plot_sf_bay_change.py --config <local config> \\
        --global-dir <global run's validate_sf_bay.py out dir> \\
        --local-dir <local run's validate_sf_bay.py out dir> --out <png>
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import FuncFormatter, MaxNLocator
from rasterio.warp import Resampling, reproject

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_utils import load_config, load_data_catalog, retry_transient_io  # noqa: E402
from figure_style import apply_style, panel_letters, save_figure, write_caption  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _scoring import _CAT_AGREE, _CAT_DRY, _CAT_NODATA, _CAT_OVER, _CAT_UNDER  # noqa: E402
from plot_agreement_map import _draw_background  # noqa: E402
from validate_sf_bay import OUTPUT_TAG  # noqa: E402

FIGURE_WIDTH_IN = 180 / 25.4
MAX_DISPLAY_PX = 2000

BOTH_DRY, HIT_BOTH, MISS_FIXED, FALSE_ALARM_REMOVED, NEW_MISS, NEW_FALSE_ALARM, ERROR_BOTH, BENCHMARK_DIFFERS = range(8)
# Drawn classes, in legend order; blue = local better, orange = local worse (Okabe-Ito).
CHANGE_CLASSES = {
    HIT_BOTH: ("Hit in both", "#CC79A7"),
    MISS_FIXED: ("Miss fixed", "#0072B2"),
    FALSE_ALARM_REMOVED: ("False alarm removed", "#56B4E9"),
    NEW_MISS: ("New miss", "#D55E00"),
    NEW_FALSE_ALARM: ("New false alarm", "#E69F00"),
    ERROR_BOTH: ("Miss or false alarm in both", "#000000"),
}
_CATEGORY_NAMES = {_CAT_DRY: "dry", _CAT_AGREE: "hit", _CAT_UNDER: "miss", _CAT_OVER: "false_alarm"}


def change_classes(global_cat: np.ndarray, local_cat: np.ndarray) -> np.ndarray:
    """Return the change class of each cell; _CAT_NODATA where either run is outside its domain.

    BENCHMARK_DIFFERS marks cells where CoSMoS, averaged onto each run's own grid, is wet on one
    grid and dry on the other (e.g. global hit, local false alarm): no model change shows there.
    """
    out = np.full(local_cat.shape, BENCHMARK_DIFFERS, dtype="uint8")
    pairs = {
        (_CAT_DRY, _CAT_DRY): BOTH_DRY, (_CAT_AGREE, _CAT_AGREE): HIT_BOTH,
        (_CAT_UNDER, _CAT_AGREE): MISS_FIXED, (_CAT_OVER, _CAT_DRY): FALSE_ALARM_REMOVED,
        (_CAT_AGREE, _CAT_UNDER): NEW_MISS, (_CAT_DRY, _CAT_OVER): NEW_FALSE_ALARM,
        (_CAT_UNDER, _CAT_UNDER): ERROR_BOTH, (_CAT_OVER, _CAT_OVER): ERROR_BOTH,
    }
    for (g, loc), cls in pairs.items():
        out[(global_cat == g) & (local_cat == loc)] = cls
    out[(global_cat == _CAT_NODATA) | (local_cat == _CAT_NODATA)] = _CAT_NODATA
    return out


def crosstab_km2(global_cat: np.ndarray, local_cat: np.ndarray, cell_km2: float) -> pd.DataFrame:
    """Return the area (km2) of each global x local category pair over cells both runs score."""
    both = (global_cat != _CAT_NODATA) & (local_cat != _CAT_NODATA)
    table = pd.DataFrame(0.0, index=[f"global_{n}" for n in _CATEGORY_NAMES.values()],
                         columns=[f"local_{n}" for n in _CATEGORY_NAMES.values()])
    for g, gname in _CATEGORY_NAMES.items():
        for loc, lname in _CATEGORY_NAMES.items():
            table.loc[f"global_{gname}", f"local_{lname}"] = float(
                ((global_cat == g) & (local_cat == loc) & both).sum()) * cell_km2
    return table


def global_on_local_grid(global_path: Path, local_path: Path):
    """Return (global categories on the local grid, local categories, local transform, local crs)."""
    with retry_transient_io(rasterio.open, local_path) as src:
        local_cat = src.read(1)
        transform, crs = src.transform, src.crs
    global_on_local = np.full(local_cat.shape, _CAT_NODATA, dtype="uint8")
    with retry_transient_io(rasterio.open, global_path) as src:
        reproject(
            source=src.read(1), destination=global_on_local,
            src_transform=src.transform, src_crs=src.crs, dst_transform=transform, dst_crs=crs,
            src_nodata=_CAT_NODATA, dst_nodata=_CAT_NODATA, resampling=Resampling.nearest,
        )
    return global_on_local, local_cat, transform, crs


def _valid_window(change: np.ndarray) -> tuple[slice, slice]:
    rows = np.flatnonzero((change != _CAT_NODATA).any(axis=1))
    cols = np.flatnonzero((change != _CAT_NODATA).any(axis=0))
    if not rows.size:
        raise ValueError("the global and local agreement rasters do not overlap")
    return slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)


def class_areas_km2(change: np.ndarray, cell_km2: float) -> dict[int, float]:
    return {cls: float((change == cls).sum()) * cell_km2 for cls in (*CHANGE_CLASSES, BENCHMARK_DIFFERS)}


def plot_change(change: np.ndarray, transform, crs, areas: dict[int, float], out_png: Path,
                gfm_catalog, permanent_water_source, permanent_water_codes) -> None:
    """Draw (a) the change map and (b) the area of each change class."""
    rows, cols = _valid_window(change)
    change = change[rows, cols]
    transform = transform * transform.translation(cols.start, rows.start)
    step = max(1, int(np.ceil(max(change.shape) / MAX_DISPLAY_PX)))
    shown = change[::step, ::step]
    shown_transform = transform * transform.scale(step)
    left, top = shown_transform.c, shown_transform.f
    right = left + shown.shape[1] * shown_transform.a
    bottom = top + shown.shape[0] * shown_transform.e

    apply_style()
    fig, (ax_map, ax_bar) = plt.subplots(
        1, 2, figsize=(FIGURE_WIDTH_IN, FIGURE_WIDTH_IN * 0.62), gridspec_kw={"width_ratios": [1.1, 1]},
    )
    _draw_background(ax_map, [left, bottom, right, top], shown_transform, shown.shape,
                     gfm_catalog, permanent_water_source, permanent_water_codes, crs)
    codes = list(CHANGE_CLASSES)
    cmap = ListedColormap([CHANGE_CLASSES[c][1] for c in codes])
    norm = BoundaryNorm(np.arange(min(codes) - 0.5, max(codes) + 1.5), cmap.N)
    ax_map.imshow(np.ma.masked_where(~np.isin(shown, codes), shown), extent=(left, right, bottom, top),
                  cmap=cmap, norm=norm, origin="upper", interpolation="nearest", zorder=1)
    ax_map.set_xlim(left, right)
    ax_map.set_ylim(bottom, top)
    km = FuncFormatter(lambda x, _: f"{x / 1000:.0f}")
    ax_map.xaxis.set_major_formatter(km)
    ax_map.yaxis.set_major_formatter(km)
    ax_map.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax_map.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_map.set_xlabel("Easting (km)")
    ax_map.set_ylabel("Northing (km)")
    panel_letters(ax_map, "a")

    y = np.arange(len(codes))[::-1]
    ax_bar.barh(y, [areas[c] for c in codes], color=[CHANGE_CLASSES[c][1] for c in codes], height=0.7)
    ax_bar.set_yticks(y, [CHANGE_CLASSES[c][0] for c in codes])
    ax_bar.set_xlim(0, None)
    ax_bar.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax_bar.set_xlabel("Area (km²)")
    ax_bar.tick_params(axis="y", length=0)
    panel_letters(ax_bar, "b")
    fig.tight_layout()
    save_figure(fig, out_png)
    plt.close(fig)


def caption_lines(areas: dict[int, float], crs) -> list[str]:
    better = areas[MISS_FIXED] + areas[FALSE_ALARM_REMOVED]
    worse = areas[NEW_MISS] + areas[NEW_FALSE_ALARM]
    return [
        f"Local inputs (USGS 10 m DEM, CoSMoS water levels) correct {better:.1f} km² of the global-input run's "
        f"misses and false alarms against the CoSMoS 100-year flood map of San Francisco Bay and introduce "
        f"{worse:.1f} km² of new ones.",
        "(a) Per cell, the global-input run's agreement with CoSMoS (RP100, no SLR) against the local-input "
        "run's: dark blue a miss the local run turns into a hit, light blue a false alarm it turns dry, "
        "vermilion a hit it turns into a miss, orange a dry cell it floods falsely, purple a hit in both, "
        "black the same miss or false alarm in both; uncoloured where both are dry. Grey land and pale blue "
        "permanent water (DeltaDTM mask) beneath.",
        "(b) Area of each class.",
        "Each run is compared with CoSMoS averaged onto its own grid (global ~30 m, local 10 m); the global "
        "categories are taken onto the local grid by nearest neighbour. Cells where the averaged CoSMoS is wet "
        f"on one grid and dry on the other ({areas[BENCHMARK_DIFFERS]:.1f} km²) are left uncoloured.",
        f"CRS: {crs} (UTM zone 10N), axes in km.",
    ]


def plot_sf_bay_change(cfg: dict, global_dir: Path, local_dir: Path, out_png: Path) -> pd.DataFrame:
    """Write the change map and caption to `out_png`, the area cross-table to `local_dir`; return the table."""
    val_cfg = cfg["validation"]
    name = f"agreement_{OUTPUT_TAG}.tif"
    global_on_local, local_cat, transform, crs = global_on_local_grid(global_dir / name, local_dir / name)
    if crs.is_geographic:
        raise ValueError(f"{local_dir / name} is in {crs}; the change map needs the local run's projected grid")
    cell_km2 = abs(transform.a * transform.e) / 1e6
    table = crosstab_km2(global_on_local, local_cat, cell_km2)
    change = change_classes(global_on_local, local_cat)
    del global_on_local, local_cat
    areas = class_areas_km2(change, cell_km2)

    table.to_csv(local_dir / f"agreement_change_areas_{OUTPUT_TAG}.csv", float_format="%.4f")
    retry_transient_io(out_png.parent.mkdir, parents=True, exist_ok=True)
    plot_change(change, transform, crs, areas, out_png, load_data_catalog(cfg),
                val_cfg["permanent_water_source"], val_cfg["permanent_water_codes"])
    write_caption(out_png, caption_lines(areas, crs))
    print(f"Written: {out_png}")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="the local run's config (data catalog, water mask)")
    parser.add_argument("--global-dir", required=True)
    parser.add_argument("--local-dir", required=True)
    parser.add_argument("--out", required=True, help="PNG path; a PDF and the caption .txt go next to it")
    args = parser.parse_args()
    table = plot_sf_bay_change(load_config(Path(args.config)), Path(args.global_dir), Path(args.local_dir),
                               Path(args.out))
    print(table.round(2).to_string())


if __name__ == "__main__":
    main()
