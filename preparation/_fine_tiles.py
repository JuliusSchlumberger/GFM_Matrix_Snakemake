"""Fine tile grids of the local-input validations, shared by build_{england,wales,sf_bay}_fine_tiles.py.

A fine tiling is a set of touching squares in the local DEM's projected CRS; extract_dem cuts the
DEM to each square, so neighbouring tiles share the DEM's lattice and exchange water across their
sides as production tiles do (`tiles.hop_partners`).
"""

import math
import sys
from collections import deque
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from osgeo import gdal
from pyproj import Transformer
from rasterio.warp import transform_bounds
from shapely.geometry import box as shapely_box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_utils import atomic_write, retry_transient_io  # noqa: E402
from connectivity_tiling import ConnectivityConfig, coastline_cells_lonlat  # noqa: E402
from tiles import _scan_mask_dir, edge_partners  # noqa: E402

_BNG = "EPSG:27700"
# England's EA cores are 5 km squares; Wales and SF Bay grid their candidate cells to match.
_CELL_SIZE_M = 5000.0


def lattice_origin(dem_path: Path) -> tuple[float, float]:
    """Return the offset (m) of the DEM's pixel edges from multiples of its pixel size, per axis."""
    with rasterio.open(dem_path) as src:
        transform = src.transform
    return transform.c % abs(transform.a), transform.f % abs(transform.e)


def _candidate_grid_cells(
    minx: float, miny: float, maxx: float, maxy: float, cell_size_m: float, origin: tuple[float, float] = (0.0, 0.0),
) -> list[tuple[float, float, float, float]]:
    """Uniform cell_size_m grid covering a bbox, its edges at `origin` plus multiples of cell_size_m."""
    x0 = origin[0] + math.floor((minx - origin[0]) / cell_size_m) * cell_size_m
    y0 = origin[1] + math.floor((miny - origin[1]) / cell_size_m) * cell_size_m
    cells = []
    x = x0
    while x < maxx:
        y = y0
        while y < maxy:
            cells.append((x, y, x + cell_size_m, y + cell_size_m))
            y += cell_size_m
        x += cell_size_m
    return cells


def _floodable_cells(
    dem_path: Path, bbox: tuple[float, float, float, float], max_waterlevel_m: float,
    origin: tuple[float, float] = (0.0, 0.0),
) -> list[tuple[float, float, float, float]]:
    """Return the `_CELL_SIZE_M` cells over `bbox` that have valid DEM pixels and could flood.

    A cell is kept when the minimum of the pixels read is at most `max_waterlevel_m`: the exact
    numpy minimum, never GDAL's approximate statistics, whose subsampling can miss a small low
    point and drop a cell that floods. `bbox` is in the DEM's projected CRS (metres); a cell
    reaching past the DEM's extent counts as uncovered. Cell edges lie at `origin` plus multiples
    of `_CELL_SIZE_M` (`lattice_origin` of the DEM the tiles are cut from).
    """
    minx, miny, maxx, maxy = bbox
    candidates = _candidate_grid_cells(minx, miny, maxx, maxy, _CELL_SIZE_M, origin)
    ds = gdal.Open(str(dem_path))
    gt = ds.GetGeoTransform()
    band = ds.GetRasterBand(1)
    nodata = band.GetNoDataValue()
    px_size = gt[1]
    kept = []
    n_no_coverage = n_above_max_waterlevel = 0
    for cminx, cminy, cmaxx, cmaxy in candidates:
        xoff = round((cminx - gt[0]) / px_size)
        yoff = round((gt[3] - cmaxy) / px_size)
        xsize = round((cmaxx - cminx) / px_size)
        ysize = round((cmaxy - cminy) / px_size)
        if xoff < 0 or yoff < 0 or xoff + xsize > ds.RasterXSize or yoff + ysize > ds.RasterYSize:
            n_no_coverage += 1
            continue
        arr = band.ReadAsArray(xoff, yoff, xsize, ysize)
        valid = arr != nodata
        if not valid.any():
            n_no_coverage += 1
            continue
        min_elevation_m = float(arr[valid].min())
        if min_elevation_m > max_waterlevel_m:
            n_above_max_waterlevel += 1
            continue
        kept.append((cminx, cminy, cmaxx, cmaxy))
    print(f"  {Path(dem_path).name}: {len(candidates)} candidate 5km cell(s), {n_no_coverage} dropped "
          f"(no valid DEM coverage), {n_above_max_waterlevel} dropped (min elevation > "
          f"{max_waterlevel_m} m - can never flood), {len(kept)} kept")
    return kept


ANCHORS = ("sw", "se", "nw", "ne")


def group_cells_for_config(cells: list[tuple[float, float, float, float]], config: dict,
                           dem_path: Path) -> list[tuple[float, float, float, float]]:
    """Group `cells` into tiles of at most the scenario's `fine_tiling.max_cells_m` M pixels of `dem_path`."""
    max_cells_m = (config.get("fine_tiling") or {}).get("max_cells_m")
    if max_cells_m is None:
        raise ValueError("fine_tiling.max_cells_m is not set: a local scenario config sets it")
    with rasterio.open(dem_path) as src:
        return group_cells(cells, float(max_cells_m), abs(src.transform.a))


def group_cells(cells: list[tuple[float, float, float, float]], max_cells_m: float, pixel_size_m: float,
                anchor: str = "sw") -> list[tuple[float, float, float, float]]:
    """Group `_CELL_SIZE_M` cells into tiles of at most `max_cells_m` million pixels.

    Blocks of k x k cells (the largest k whose block holds at most `max_cells_m` million pixels)
    are laid from the `anchor` corner of the cells' bounding box; each tile is the bounding box of
    the cells in its block, so its sides stay on the cells' (and the DEM's) lattice and it never
    covers a block's empty rim. Neighbouring tiles touch where both reach their shared block edge.
    """
    if anchor not in ANCHORS:
        raise ValueError(f"anchor {anchor!r} not in {ANCHORS}")
    k = int(math.sqrt(max_cells_m * 1e6) * pixel_size_m // _CELL_SIZE_M)
    if k < 1:
        raise ValueError(f"one {_CELL_SIZE_M:.0f} m cell at {pixel_size_m} m exceeds {max_cells_m} M pixels")
    edges = np.array(cells, dtype=np.float64).reshape(-1, 4)
    ix = np.round((edges[:, 0] - edges[:, 0].min()) / _CELL_SIZE_M).astype(int)
    iy = np.round((edges[:, 1] - edges[:, 1].min()) / _CELL_SIZE_M).astype(int)
    if anchor[1] == "e":
        ix = ix.max() - ix
    if anchor[0] == "n":
        iy = iy.max() - iy
    blocks: dict[tuple[int, int], list[int]] = {}
    for i, key in enumerate(zip(ix // k, iy // k)):
        blocks.setdefault(key, []).append(i)
    tiles = [(edges[m, 0].min(), edges[m, 1].min(), edges[m, 2].max(), edges[m, 3].max())
             for _, m in sorted(blocks.items())]
    print(f"  {len(cells)} cell(s) of {_CELL_SIZE_M:.0f} m grouped {k} x {k} from the {anchor} corner "
          f"into {len(tiles)} tile(s) of at most {(k * _CELL_SIZE_M / pixel_size_m) ** 2 / 1e6:.1f} M pixels")
    return [tuple(float(v) for v in t) for t in tiles]


def _square_has_coastline(bounds: tuple[float, float, float, float], crs: str, mask_index: dict, gebco_path: Path,
                          cfg: ConnectivityConfig, open_cache: dict) -> bool:
    # The coastline cells of the coarse mask over the square's lon/lat box that lie inside the square.
    lon, lat = coastline_cells_lonlat(transform_bounds(crs, "EPSG:4326", *bounds, densify_pts=21), mask_index,
                                      gebco_path, cfg, open_cache)
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
    minx, miny, maxx, maxy = bounds
    return bool(np.any((x >= minx) & (x < maxx) & (y >= miny) & (y < maxy)))


def off_pixel_lattice(squares: list[tuple[float, float, float, float]], transform) -> list[int]:
    """Return the indices of the squares whose sides do not lie on `transform`'s pixel edges."""
    edges = np.array(squares, dtype=np.float64).reshape(-1, 4)
    cols = (edges[:, [0, 2]] - transform.c) / transform.a
    rows = (edges[:, [1, 3]] - transform.f) / transform.e
    steps = np.hstack([cols, rows])
    return np.flatnonzero(~np.isclose(steps, np.round(steps), rtol=0, atol=1e-6).all(axis=1)).tolist()


def hops_over_shared_sides(squares: gpd.GeoDataFrame, coastal: list[bool]) -> list[int | None]:
    """Return each square's hop distance: 0 if `coastal`, else one more than its nearest neighbour's.

    Neighbours share a side (`tiles.edge_partners`); None where no chain of them reaches a coastal square.
    """
    grid = gpd.GeoDataFrame({"tile_id": range(len(squares)), "component_id": 0}, geometry=squares.geometry.values,
                            crs=squares.crs)
    partners = edge_partners(grid)
    hop: list[int | None] = [0 if c else None for c in coastal]
    queue = deque(i for i, c in enumerate(coastal) if c)
    while queue:
        i = queue.popleft()
        for j in partners[i]:
            if hop[j] is None:
                hop[j] = hop[i] + 1
                queue.append(j)
    return hop


def _write_fine_tiling(
    config: dict, catalog, squares: list[tuple[float, float, float, float]], crs: str, labels: list[str],
    tiles_out: Path, manifest_path: Path, dem_source: str,
) -> None:
    """Write the tile grid of `squares` (bounds in `crs`) and its manifest putting every tile on `dem_source`.

    A square holding the solver's coastline (`coastline_cells_lonlat` on the DeltaDTM mask) is hop 0;
    all squares form one component. Squares with no path to the sea are dropped and logged by their
    `labels`. `approx_cells_M` counts `dem_source`'s pixels per square. Raises ValueError if a square's
    sides do not lie on `dem_source`'s pixel edges: neighbouring tiles would not share its lattice.
    """
    mask_index = _scan_mask_dir(Path(catalog["deltadtm_mask"].path).parent)
    tg_cfg = config["tile_generation"]
    conn_cfg = ConnectivityConfig(elev_threshold_m=tg_cfg["elev_threshold_m"], ocean_code=tg_cfg["ocean_code"])
    gebco_path = Path(catalog["gebco"].path)
    with rasterio.open(catalog[dem_source].path) as src:
        transform = src.transform
    pixel_area_m2 = abs(transform.a * transform.e)
    off_lattice = off_pixel_lattice(squares, transform)
    if off_lattice:
        raise ValueError(f"{len(off_lattice)} square(s) off {dem_source}'s pixel lattice, e.g. "
                         f"{[labels[i] for i in off_lattice[:5]]}")

    open_cache: dict = {}
    coastal = [_square_has_coastline(b, crs, mask_index, gebco_path, conn_cfg, open_cache) for b in squares]
    grid = gpd.GeoDataFrame({"label": labels}, geometry=[shapely_box(*b) for b in squares], crs=crs)
    grid["hop_distance"] = hops_over_shared_sides(grid, coastal)
    unreachable = grid["hop_distance"].isna()
    print(f"hop distances: hop=0 {sum(coastal)}/{len(grid)}, unreachable (dropped) {int(unreachable.sum())}")
    for label in grid.loc[unreachable, "label"]:
        print(f"  dropped (no path to the sea): {label}")

    final_gdf = grid[~unreachable].sort_values("hop_distance", kind="stable").reset_index(drop=True)
    final_gdf["hop_distance"] = final_gdf["hop_distance"].astype(int)
    final_gdf["tile_id"] = final_gdf.index
    final_gdf["split_reason"] = "local_square"
    final_gdf["component_id"] = 0
    final_gdf["approx_cells_M"] = (final_gdf.geometry.area / pixel_area_m2 / 1e6).round(2)
    final_gdf = final_gdf[["tile_id", "hop_distance", "split_reason", "component_id", "approx_cells_M", "geometry"]]

    retry_transient_io(tiles_out.parent.mkdir, parents=True, exist_ok=True)
    retry_transient_io(final_gdf.to_file, tiles_out, driver="GPKG")
    print(f"wrote {tiles_out} ({len(final_gdf)} tiles)")

    def _write_manifest(f) -> None:
        f.write("tile_id,dem_source\n")
        for tid in sorted(final_gdf["tile_id"]):
            f.write(f"{tid},{dem_source}\n")

    atomic_write(manifest_path, _write_manifest, encoding="utf-8", newline="")
    print(f"wrote {manifest_path} ({len(final_gdf)} {dem_source})")
