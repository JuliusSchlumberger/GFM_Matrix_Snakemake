"""Load the tile grid and mosaic DeltaDTM mask coverage onto a bbox window."""

import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from shapely.geometry import box as shapely_box

from config_utils import retry_transient_io
from lake_river_surface import MASK_NODATA_CODE
from rasters import grid_spacing_m


def _open_mask_tile(path: Path, **open_kwargs):
    return retry_transient_io(rasterio.open, path, **open_kwargs)


def load_tile_grid(tile_grid_path: str | Path) -> gpd.GeoDataFrame:
    """Load the tile grid (``tile_grid.path``, built by preparation/build_tile_manifest.py) in its own CRS.

    In an HPC job that staged it (hpc_common.stage_tile_grid_lines), the node-local copy is read.
    """
    copy = os.environ.get("GFM_TILE_GRID_COPY")
    if copy and os.path.normpath(str(tile_grid_path)) == os.path.normpath(os.environ["GFM_TILE_GRID_SOURCE"]):
        tile_grid_path = copy
    tile_grid = retry_transient_io(gpd.read_file, tile_grid_path)
    if tile_grid.crs is None:
        raise ValueError(f"tile grid {tile_grid_path} has no CRS")
    return tile_grid


def tiling_build_dir(tile_grid_path: str | Path) -> Path:
    """Return the folder of the grid's build files: per-phase GeoPackages, checkpoint, maps."""
    return Path(tile_grid_path).parent / "build"


def tiling_subsets_dir(tile_grid_path: str | Path) -> Path:
    """Return the folder of the grid's tile subsets, one `<name>.gpkg` per case study."""
    return Path(tile_grid_path).parent / "subsets"


def fine_tiling_paths(processed_inputs_dir: str | Path, case: str, domain: str) -> tuple[Path, Path]:
    """Return the tile grid and DEM-source manifest of the local-input fine tiling `<case>_<domain>`."""
    tiling = Path(processed_inputs_dir) / "tilings_fine" / f"{case}_{domain}"
    return tiling / "tile_grid.gpkg", tiling / "dem_source_manifest.csv"


def lower_hop_neighbours(tile_grid: gpd.GeoDataFrame) -> dict[int, list[int]]:
    """Map every tile_id to the sorted ids of the tiles of lower hop_distance intersecting it.

    A hop>=1 tile is seeded from their water depths and roots its channels on their lake/river surface.
    """
    tiles = tile_grid[["tile_id", "hop_distance", "geometry"]].copy()
    tiles["tile_id"] = tiles["tile_id"].astype(int)
    pairs = gpd.sjoin(tiles, tiles, predicate="intersects", lsuffix="tile", rsuffix="neighbour")
    pairs = pairs[pairs["hop_distance_neighbour"] < pairs["hop_distance_tile"]]
    neighbours = {int(t): [] for t in tiles["tile_id"]}
    for tile_id, neighbour_id in sorted(zip(pairs["tile_id_tile"].astype(int), pairs["tile_id_neighbour"].astype(int))):
        neighbours[tile_id].append(neighbour_id)
    return neighbours


def edge_partners(tile_grid: gpd.GeoDataFrame, tol_deg: float = 1e-9) -> dict[int, list[int]]:
    """Map every tile_id to the sorted ids of the tiles of its component sharing a side with it.

    Water passes between tiles only there: a corner carries none, and different components are
    never hydraulically connected. Tiles overlapping in area count as partners too.
    """
    if "component_id" not in tile_grid.columns:
        raise KeyError("tile grid has no component_id: water is exchanged only within a component")
    tiles = tile_grid[["tile_id", "component_id", "geometry"]].copy()
    tiles["tile_id"] = tiles["tile_id"].astype(int)
    pairs = gpd.sjoin(tiles, tiles, predicate="intersects", lsuffix="a", rsuffix="b")
    pairs = pairs[(pairs["tile_id_a"] != pairs["tile_id_b"]) & (pairs["component_id_a"] == pairs["component_id_b"])]
    bounds = tiles.set_index("tile_id").geometry.bounds
    a, b = bounds.loc[pairs["tile_id_a"]].to_numpy(), bounds.loc[pairs["tile_id_b"]].to_numpy()
    ix = np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0])
    iy = np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1])
    side = ((ix > tol_deg) & (iy > -tol_deg)) | ((iy > tol_deg) & (ix > -tol_deg))
    partners = {int(t): [] for t in tiles["tile_id"]}
    for tile_id, partner_id in sorted(zip(pairs["tile_id_a"].to_numpy()[side], pairs["tile_id_b"].to_numpy()[side])):
        partners[int(tile_id)].append(int(partner_id))
    return partners


def hop_partners(tile_grid: gpd.GeoDataFrame) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """Split every tile's `edge_partners` into (one hop lower, same hop).

    A hop-h tile is first solved from its hop h-1 partners, then updated once from its hop-h
    partners' first solves. A partner sharing a side is at most one hop away.
    """
    hop = dict(zip(tile_grid["tile_id"].astype(int), tile_grid["hop_distance"].astype(int)))
    partners = edge_partners(tile_grid)
    lower = {t: [p for p in ps if hop[p] < hop[t]] for t, ps in partners.items()}
    same = {t: [p for p in ps if hop[p] == hop[t]] for t, ps in partners.items()}
    return lower, same


def exchange_closure(tile_grid: gpd.GeoDataFrame, core_ids: set[int]) -> tuple[set[int], set[int]]:
    """Return the tiles a subset needs for its `core_ids`: (with their final water depths, first solve only).

    A final depth takes the tile's first solve and its same-hop partners'; a hop>=1 first solve
    takes its lower-hop partners' final depths (`hop_partners`). The first-solve-only tiles' own
    final depths miss the partners left out of the subset.
    """
    lower, same = hop_partners(tile_grid)
    final = set(core_ids)
    while True:
        solved = final | {p for t in final for p in same[t]}
        grown = final | {q for t in solved for q in lower[t]}
        if grown == final:
            return final, solved - final
        final = grown


def get_tile_geometry(tile_grid: gpd.GeoDataFrame, tile_id: int) -> gpd.GeoDataFrame:
    """Select a single tile by tile_id; raise ValueError if absent."""
    tile = tile_grid[tile_grid["tile_id"] == tile_id]
    if tile.empty:
        raise ValueError(f"tile_id {tile_id} not found in tile grid")
    return tile.reset_index(drop=True)


def save_tile_geometry(tile: gpd.GeoDataFrame, output_path: str | Path) -> None:
    """Save a single tile geometry to a GeoPackage file.

    Written to a temp file and renamed, so a rewrite replaces the file instead of changing it in
    place (the SFINCS calibration hardlinks it).
    """
    output_path = Path(output_path)
    tmp_path = output_path.with_name(f"{output_path.stem}.tmp{os.getpid()}{output_path.suffix}")
    try:
        retry_transient_io(tile.to_file, tmp_path, driver="GPKG")
        retry_transient_io(os.replace, tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def chunk_id_from_corner(lon_deg: int, lat_deg: int) -> str:
    """Format a chunk ID from its SW corner in whole degrees, e.g. "S10E030"."""
    lat = f"N{lat_deg:02d}" if lat_deg >= 0 else f"S{-lat_deg:02d}"
    lon = f"E{lon_deg:03d}" if lon_deg >= 0 else f"W{-lon_deg:03d}"
    return f"{lat}{lon}"


def build_chunk_grid(tile_gdf: gpd.GeoDataFrame, chunk_size_deg: float) -> gpd.GeoDataFrame:
    """Build the postprocessing chunk grid covering the tile grid.

    Single definition shared by the Snakefile, HPC job generator and progress
    monitor. Cells are degree squares aligned to multiples of `chunk_size_deg`,
    kept only if they intersect a tile; ordered by x, then y.
    """
    minx, miny, maxx, maxy = tile_gdf.total_bounds
    sz = chunk_size_deg
    xs = np.arange(np.floor(minx / sz) * sz, np.ceil(maxx / sz) * sz, sz)
    ys = np.arange(np.floor(miny / sz) * sz, np.ceil(maxy / sz) * sz, sz)
    rows = []
    for x in xs:
        for y in ys:
            cell = shapely_box(x, y, x + sz, y + sz)
            if not tile_gdf.geometry.intersects(cell).any():
                continue
            rows.append({
                "chunk_id": chunk_id_from_corner(int(round(x)), int(round(y))),
                "bounds": [x, y, x + sz, y + sz],
                "geometry": cell,
            })
    return gpd.GeoDataFrame(rows, crs=tile_gdf.crs)


def _coord_str(lat: int, lon: int) -> str:
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return f"{ns}{abs(lat):02d}{ew}{abs(lon):03d}"


def _scan_mask_dir(mask_dir: Path) -> dict[str, Path]:
    import re
    coord_re = re.compile(r"([NS])(\d{2})([EW])(\d{3})")
    index: dict[str, Path] = {}
    for p in mask_dir.glob("*.tif"):
        m = coord_re.search(p.name)
        if m:
            index[m.group(0)] = p
    return index


def _degree_tiles_for_bbox(bbox: tuple[float, float, float, float]):
    import math
    minx, miny, maxx, maxy = bbox
    for lat in range(math.floor(miny), math.ceil(maxy)):
        for lon in range(math.floor(minx), math.ceil(maxx)):
            yield lat, lon


def _clamp_window(r0: int, c0: int, h: int, w: int, out_height: int, out_width: int) -> tuple[int, int]:
    # Per-window rounding can overshoot the array's own rounding by a pixel on
    # bboxes not aligned to whole pixels.
    return min(h, out_height - r0), min(w, out_width - c0)


def _mosaic_mask_for_trim(
    bbox: tuple[float, float, float, float],
    mask_index: dict[str, Path],
) -> tuple[np.ndarray, Affine] | None:
    # Native-resolution mosaic; safe at single-tile scale (~180M px worst case),
    # not globally. Uncovered = 255. Source windows are pre-rounded, so content
    # can shift by sub-pixel amounts. DeltaDTM y-res is 1 arcsec but x-res
    # coarsens with latitude (3 arcsec at 76-77N, 5 at 80-81N), so the finest
    # resolution is used, nearest-resampled (mask is categorical 0/1/2/3/255).
    minx, miny, maxx, maxy = bbox
    windows = []  # (path, ix0, iy0, ix1, iy1)
    resolutions = []  # (px_size_x, px_size_y) per overlapping file
    for lat, lon in _degree_tiles_for_bbox(bbox):
        coord = _coord_str(lat, lon)
        path = mask_index.get(coord)
        if path is None:
            continue
        ix0 = max(minx, lon)
        iy0 = max(miny, lat)
        ix1 = min(maxx, lon + 1)
        iy1 = min(maxy, lat + 1)
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        windows.append((path, ix0, iy0, ix1, iy1))
        with _open_mask_tile(path) as src:
            resolutions.append((abs(src.transform.a), abs(src.transform.e)))

    if not windows:
        return None

    px_size_x = min(r[0] for r in resolutions)
    px_size_y = min(r[1] for r in resolutions)

    transform = Affine.translation(minx, maxy) * Affine.scale(px_size_x, -px_size_y)
    out_width = max(1, round((maxx - minx) / px_size_x))
    out_height = max(1, round((maxy - miny) / px_size_y))
    out = np.full((out_height, out_width), MASK_NODATA_CODE, dtype=np.uint8)

    for path, ix0, iy0, ix1, iy1 in windows:
        dst_window = from_bounds(ix0, iy0, ix1, iy1, transform).round_lengths().round_offsets()
        r0, c0 = int(dst_window.row_off), int(dst_window.col_off)
        h, w = int(dst_window.height), int(dst_window.width)
        h, w = _clamp_window(r0, c0, h, w, out_height, out_width)
        if h <= 0 or w <= 0:
            continue
        with _open_mask_tile(path) as src:
            src_window = from_bounds(ix0, iy0, ix1, iy1, src.transform)
            data = retry_transient_io(
                src.read, 1, window=src_window, boundless=True, fill_value=MASK_NODATA_CODE,
                out_shape=(h, w), resampling=Resampling.nearest,
            )
        out[r0:r0 + h, c0:c0 + w] = data

    return out, transform


def mosaic_water_fraction_downsampled(
    bbox: tuple[float, float, float, float],
    mask_index: dict[str, Path],
    target_resolution_m: float,
    ocean_code: int,
) -> tuple[np.ndarray, Affine] | None:
    """Mosaic DeltaDTM mask for ``bbox`` and downsample to a coarse ocean fraction.

    For long-range station connectivity checks. Each coarse cell holds the
    fraction [0, 1] of native pixels equal to ``ocean_code``; nodata, land,
    lake and river all count against it (conservative). A coarse cell spans about
    ``target_resolution_m`` along each axis at the bbox's centre latitude
    (geodesic, `rasters.grid_spacing_m`), so away from the equator it spans more
    degrees of longitude than of latitude. Materializes the native mosaic first,
    so only tractable at single-tile scale. Returns None if no mask file overlaps.
    """
    mosaic = _mosaic_mask_for_trim(bbox, mask_index)
    if mosaic is None:
        return None
    band, transform = mosaic

    dx_m, dy_m = grid_spacing_m(transform, "EPSG:4326", band.shape[0])  # mask tiles are lon/lat
    factor_x = max(1, round(target_resolution_m / dx_m))
    factor_y = max(1, round(target_resolution_m / dy_m))

    is_ocean = band == ocean_code
    h, w = is_ocean.shape
    # Padded cells count as non-ocean, diluting far-edge cells instead of dropping them.
    pad_h = (-h) % factor_y
    pad_w = (-w) % factor_x
    if pad_h or pad_w:
        is_ocean = np.pad(is_ocean, ((0, pad_h), (0, pad_w)), constant_values=False)

    out_h, out_w = is_ocean.shape[0] // factor_y, is_ocean.shape[1] // factor_x
    water_fraction = is_ocean.reshape(out_h, factor_y, out_w, factor_x).mean(axis=(1, 3), dtype=np.float32)
    coarse_transform = transform * Affine.scale(factor_x, factor_y)
    return water_fraction, coarse_transform
