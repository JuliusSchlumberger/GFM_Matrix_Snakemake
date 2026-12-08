"""Select the SFINCS calibration's tiles; entry point `select_tiles()`.

The calibration runs every hop_distance == 0 tile of the tile grid but those crossing the
antimeridian, whose SFINCS domain reprojected to EPSG:4326 spans the globe (`selectable_tiles`); a
return-period test runs a sample of them (rp_test_sample.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from calibration_paths import ANALYSIS_DIR, FIGURES_DIR  # noqa: E402
from gfm_config import read_figures_root, read_root, tile_grid_path  # noqa: E402

ANTIMERIDIAN_WIDTH_DEG = 60.0  # wider than any real tile's bbox
ANTIMERIDIAN_TOL_DEG = 1e-3
TILE_COLOR = "#2a78d6"


def touches_antimeridian(bounds: pd.DataFrame) -> pd.Series:
    """Flag tiles whose lon/lat bounds reach +-180 deg or wrap across it.

    A tile stored past 180 (maxx > 180) is not caught by the width test, and its SFINCS domain
    reprojected to EPSG:4326 spans the globe.
    """
    return (((bounds["maxx"] - bounds["minx"]) > ANTIMERIDIAN_WIDTH_DEG)
            | (bounds["maxx"] >= 180.0 - ANTIMERIDIAN_TOL_DEG) | (bounds["minx"] <= -180.0 + ANTIMERIDIAN_TOL_DEG))


def selectable_tiles(config_path: Path) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, int]:
    """Return (the tile grid, its hop-0 tiles not crossing the antimeridian, its hop-0 count), EPSG:4326."""
    all_tiles = gpd.read_file(tile_grid_path(config_path)).to_crs("EPSG:4326")
    all_tiles["tile_id"] = all_tiles["tile_id"].astype(int)
    hop0 = all_tiles[all_tiles["hop_distance"] == 0]
    tiles = hop0[~touches_antimeridian(hop0.geometry.bounds)].sort_values("tile_id")[["tile_id", "geometry"]]
    return all_tiles, tiles, len(hop0)


def select_tiles(config_path: Path, base: Path, tile_ids: list[str] | None = None) -> list[str]:
    """Write the calibration's tile list, footprints, centres and map; return the tile ids.

    Every selectable hop-0 tile, or those of `tile_ids` (each must be one). Writes {base}/tile_ids.txt,
    {base}/_analysis/tile_selection.gpkg (layer tiles: tile_id and footprint),
    {base}/_analysis/tile_selection_metadata.csv (tile_id and the lon/lat of the bbox centre, degrees)
    and {figures_root}/sfincs_runs/<base dir name>/tile_selection_map.png.
    """
    all_tiles, tiles, n_hop0 = selectable_tiles(config_path)
    if tile_ids is not None:
        wanted = {int(t) for t in tile_ids}
        unknown = sorted(wanted - set(tiles["tile_id"]))
        if unknown:
            raise ValueError(f"not selectable hop-0 tiles of the grid: {unknown[:20]}")
        tiles = tiles[tiles["tile_id"].isin(wanted)]
    bounds = tiles.geometry.bounds
    analysis = base / ANALYSIS_DIR
    analysis.mkdir(parents=True, exist_ok=True)
    tiles.to_file(analysis / "tile_selection.gpkg", layer="tiles", driver="GPKG")
    pd.DataFrame({"tile_id": tiles["tile_id"].to_numpy(), "lon": ((bounds["minx"] + bounds["maxx"]) / 2).to_numpy(),
                  "lat": ((bounds["miny"] + bounds["maxy"]) / 2).to_numpy()}).to_csv(
        analysis / "tile_selection_metadata.csv", index=False)
    ids = [str(t) for t in tiles["tile_id"]]
    (base / "tile_ids.txt").write_text("".join(f"{t}\n" for t in ids), newline="\n")
    fig_dir = read_figures_root(config_path) / FIGURES_DIR / base.relative_to(read_root(config_path))
    fig_dir.mkdir(parents=True, exist_ok=True)
    _plot_map(tiles, all_tiles, fig_dir / "tile_selection_map.png", sampled=tile_ids is not None)
    print(f"{len(all_tiles)} tiles -> {n_hop0} hop-0 -> {len(ids)} selected (not crossing the antimeridian): "
          f"{base / 'tile_ids.txt'}, {ANALYSIS_DIR}/tile_selection.gpkg, {ANALYSIS_DIR}/tile_selection_metadata.csv")
    return ids


def _plot_map(tiles: gpd.GeoDataFrame, all_tiles: gpd.GeoDataFrame, out: Path, sampled: bool) -> None:
    import cartopy.crs as ccrs
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figure_style import DOUBLE_COLUMN_MM, LAND_COLOR, MM_PER_INCH, apply_style, save_figure, write_caption

    apply_style()
    width_in = DOUBLE_COLUMN_MM / MM_PER_INCH
    fig = plt.figure(figsize=(width_in, width_in * 0.5), facecolor="white")
    ax = plt.axes(projection=ccrs.EqualEarth())
    ax.set_global()
    ax.set_anchor("N")  # pull the map up against the legend row, no gap below
    # The tile grid's footprint (not literal land) as orientation context, light grey per convention.
    all_tiles.plot(ax=ax, color=LAND_COLOR, edgecolor="none", transform=ccrs.PlateCarree(), zorder=0)
    tiles.plot(ax=ax, color=TILE_COLOR, edgecolor="none", transform=ccrs.PlateCarree(), zorder=1)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=TILE_COLOR)], [f"calibration tile ({len(tiles)})"],
               loc="lower center", fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    save_figure(fig, out)
    plt.close(fig)
    which = ("a stratified sample of the hop-0 tiles of the tile grid" if sampled
             else "every hop-0 tile of the tile grid")
    write_caption(out, [
        f"The SFINCS calibration runs {which}: {len(tiles)} tiles. Equal Earth "
        "projection; the tile grid shown for orientation (not source data).",
        "Blue: calibration tiles (hop distance 0, not crossing the antimeridian). Grey: the other tiles.",
    ])
