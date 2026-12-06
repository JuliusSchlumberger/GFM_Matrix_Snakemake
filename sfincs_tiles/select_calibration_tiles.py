"""Select the SFINCS calibration's tiles; entry points `select_tiles()` and `sample_tiles()`.

The calibration runs every hop_distance == 0 tile of the tile grid but those crossing the
antimeridian, whose SFINCS domain reprojected to EPSG:4326 spans the globe; a return-period test
runs a stratified sample of them (`sample_tiles`).
"""

from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from calibration_paths import ANALYSIS_DIR, FIGURES_DIR  # noqa: E402
from gfm_config import read_figures_root, read_root, tile_grid_path  # noqa: E402

ANTIMERIDIAN_WIDTH_DEG = 60.0  # wider than any real tile's bbox
ANTIMERIDIAN_TOL_DEG = 1e-3
TILE_COLOR = "#2a78d6"
# Strata of a sample: |latitude| band (edges in degrees: tropics, mid-latitudes, high latitudes) x
# each STRATA_DRIVERS column of compute_tile_drivers' table above or below its median (flood-prone
# area, storm-peak duration).
LATITUDE_BAND_EDGES_DEG = (23.5, 50.0)
LATITUDE_BANDS = ("tropics", "mid", "high")
STRATA_DRIVERS = ("bathtub_zone_km2", "peak_hold_h")


def touches_antimeridian(bounds: pd.DataFrame) -> pd.Series:
    """Flag tiles whose lon/lat bounds reach +-180 deg or wrap across it.

    A tile stored past 180 (maxx > 180) is not caught by the width test, and its SFINCS domain
    reprojected to EPSG:4326 spans the globe.
    """
    return (((bounds["maxx"] - bounds["minx"]) > ANTIMERIDIAN_WIDTH_DEG)
            | (bounds["maxx"] >= 180.0 - ANTIMERIDIAN_TOL_DEG) | (bounds["minx"] <= -180.0 + ANTIMERIDIAN_TOL_DEG))


def _selectable(config_path: Path) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, int]:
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
    all_tiles, tiles, n_hop0 = _selectable(config_path)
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


def strata(drivers: pd.DataFrame, lat_deg: pd.Series) -> pd.Series:
    """Return each tile's stratum, e.g. "mid/bathtub_zone_km2_hi/peak_hold_h_lo".

    `drivers` (compute_tile_drivers' columns) and `lat_deg` (tile centre latitude) share the tile
    index; the STRATA_DRIVERS split at their medians over these tiles.
    """
    band = pd.cut(lat_deg.abs(), [-np.inf, *LATITUDE_BAND_EDGES_DEG, np.inf], labels=list(LATITUDE_BANDS),
                  right=False).astype(str)
    label = band
    for column in STRATA_DRIVERS:
        values = drivers[column]
        label = label + "/" + np.where(values > values.median(), f"{column}_hi", f"{column}_lo")
    return label


def stratified_sample(stratum: pd.Series, n: int, seed: int) -> list[str]:
    """Draw `n` tiles of `stratum`'s index, each stratum by its share of the tiles; return them sorted.

    A stratum's count is its share of `n` rounded down, the remainder going to the largest fractions;
    within a stratum the draw is uniform, seeded, over the sorted ids.
    """
    if not 0 < n <= len(stratum):
        raise ValueError(f"cannot draw {n} of {len(stratum)} tiles")
    sizes = stratum.value_counts().sort_index()
    quota = sizes / sizes.sum() * n
    take = np.floor(quota).astype(int)
    extra = (quota - take).sort_values(ascending=False, kind="stable").index[: n - int(take.sum())]
    take[extra] += 1
    rng = np.random.default_rng(seed)
    picked: list[int] = []
    for label, k in take.items():
        members = np.sort(stratum.index[stratum == label].to_numpy())
        picked += rng.choice(members, size=int(k), replace=False).tolist()
    return [str(t) for t in sorted(picked)]


def sample_tiles(config_path: Path, drivers_csv: Path, n: int, seed: int, out_csv: Path) -> list[str]:
    """Draw a stratified, seeded sample of `n` selectable hop-0 tiles described by `drivers_csv`.

    `drivers_csv`: an earlier calibration's tile_drivers.csv (compute_tile_drivers.py) on this tile
    grid; tiles without both STRATA_DRIVERS are left out. Writes `out_csv` (tile_id, lat, stratum,
    sampled) and returns the sampled ids, sorted.
    """
    _, tiles, _ = _selectable(config_path)
    bounds = tiles.geometry.bounds
    lat = pd.Series(((bounds["miny"] + bounds["maxy"]) / 2).to_numpy(), index=tiles["tile_id"].to_numpy())
    drivers = pd.read_csv(drivers_csv).set_index("tile_id").dropna(subset=list(STRATA_DRIVERS))
    common = drivers.index.intersection(lat.index).sort_values()
    if not len(common):
        raise ValueError(f"{drivers_csv}: no tile of it is a selectable hop-0 tile of the grid")
    stratum = strata(drivers.loc[common], lat.loc[common])
    ids = stratified_sample(stratum, n, seed)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"tile_id": common, "lat": lat.loc[common].to_numpy(), "stratum": stratum.to_numpy(),
                  "sampled": common.isin([int(t) for t in ids])}).to_csv(out_csv, index=False)
    counts = stratum.loc[[int(t) for t in ids]].value_counts().sort_index()
    print(f"{len(ids)} of {len(common)} tiles drawn (seed {seed}) over {len(counts)} strata: "
          + ", ".join(f"{k} {v}" for k, v in counts.items()))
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
