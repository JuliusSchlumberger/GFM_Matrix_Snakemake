"""Fine tile grids of the local-input validations, shared by build_{england,wales,sf_bay}_fine_tiles.py."""

import math
import sys
from pathlib import Path

import geopandas as gpd
from osgeo import gdal
from shapely.geometry import box as shapely_box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_utils import atomic_write, retry_transient_io  # noqa: E402
from connectivity_tiling import ConnectivityConfig, Domain, assign_tile_id, compute_hop_distances  # noqa: E402
from tiles import _scan_mask_dir  # noqa: E402

_BNG = "EPSG:27700"
# England's EA cores are 5 km squares; Wales and SF Bay grid their candidate cells to match.
_CELL_SIZE_M = 5000.0
_OVERLAP_M = 1000.0  # padding on every side of a 5 km core: ~7 km domains, ~49M cells at 1 m


def _candidate_grid_cells(
    minx: float, miny: float, maxx: float, maxy: float, cell_size_m: float,
) -> list[tuple[float, float, float, float]]:
    """Uniform cell_size_m grid covering a bbox, snapped to a multiple of cell_size_m."""
    x0 = math.floor(minx / cell_size_m) * cell_size_m
    y0 = math.floor(miny / cell_size_m) * cell_size_m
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
) -> list[tuple[float, float, float, float]]:
    """Return the `_CELL_SIZE_M` cells over `bbox` that have valid DEM pixels and could flood.

    A cell is kept when the minimum of the pixels read is at most `max_waterlevel_m`: the exact
    numpy minimum, never GDAL's approximate statistics, whose subsampling can miss a small low
    point and drop a cell that floods. `bbox` is in the DEM's projected CRS (metres); a cell
    reaching past the DEM's extent counts as uncovered.
    """
    minx, miny, maxx, maxy = bbox
    candidates = _candidate_grid_cells(minx, miny, maxx, maxy, _CELL_SIZE_M)
    ds = gdal.Open(str(dem_path))
    gt = ds.GetGeoTransform()
    band = ds.GetRasterBand(1)
    nodata = band.GetNoDataValue()
    px_size = gt[1]
    kept = []
    n_no_coverage = n_above_max_waterlevel = 0
    for cminx, cminy, cmaxx, cmaxy in candidates:
        xoff = int((cminx - gt[0]) / px_size)
        yoff = int((gt[3] - cmaxy) / px_size)
        xsize = int((cmaxx - cminx) / px_size)
        ysize = int((cmaxy - cminy) / px_size)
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


def _padded_domain(core_bounds: tuple[float, float, float, float], crs: str, split_reason: str) -> Domain:
    """Return the tile domain of a core cell padded by `_OVERLAP_M`, its bbox in EPSG:4326."""
    minx, miny, maxx, maxy = core_bounds
    padded = shapely_box(minx - _OVERLAP_M, miny - _OVERLAP_M, maxx + _OVERLAP_M, maxy + _OVERLAP_M)
    padded_bounds_deg = gpd.GeoSeries([padded], crs=crs).to_crs("EPSG:4326").total_bounds
    return Domain(
        bbox=tuple(padded_bounds_deg), split_reason=split_reason,
        approx_native_cells=(maxx - minx + 2 * _OVERLAP_M) * (maxy - miny + 2 * _OVERLAP_M),
        component_id=0,
    )


def _write_fine_tiling(
    config: dict, catalog, domains: list[Domain], domain_labels: list[str],
    tiles_out: Path, manifest_path: Path, dem_source: str,
) -> None:
    """Write the tile grid of `domains` and its manifest putting every tile on `dem_source`.

    Hop distances come from the DeltaDTM mask (connectivity_tiling.compute_hop_distances);
    domains with no path to the ocean are dropped and logged by their `domain_labels`.
    """
    mask_index = _scan_mask_dir(Path(catalog["deltadtm_mask"].path).parent)
    tg_cfg = config["tile_generation"]
    conn_cfg = ConnectivityConfig(elev_threshold_m=tg_cfg["elev_threshold_m"], ocean_code=tg_cfg["ocean_code"])

    hop, unreachable = compute_hop_distances(domains, mask_index, conn_cfg, Path(catalog["gebco"].path))
    n_hop0 = sum(1 for h in hop if h == 0)
    print(f"hop distances: hop=0 {n_hop0}/{len(domains)}, unreachable (dropped) {len(unreachable)}")
    for i in unreachable:
        print(f"  dropped (no path to ocean): {domain_labels[i]}")

    unreachable_set = set(unreachable)
    final_domains = [d for i, d in enumerate(domains) if i not in unreachable_set]
    final_hop = [h for i, h in enumerate(hop) if i not in unreachable_set]
    final_gdf = assign_tile_id(final_domains, final_hop)

    retry_transient_io(tiles_out.parent.mkdir, parents=True, exist_ok=True)
    retry_transient_io(final_gdf.to_file, tiles_out, driver="GPKG")
    print(f"wrote {tiles_out} ({len(final_gdf)} tiles)")

    def _write_manifest(f) -> None:
        f.write("tile_id,dem_source\n")
        for tid in sorted(final_gdf["tile_id"]):
            f.write(f"{tid},{dem_source}\n")

    atomic_write(manifest_path, _write_manifest, encoding="utf-8", newline="")
    print(f"wrote {manifest_path} ({len(final_gdf)} {dem_source})")
