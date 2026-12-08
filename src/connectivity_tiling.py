"""Build connectivity-first flood-simulation domains from the DeltaDTM tile index.

Method: docs/methods_01_tile_processing_and_waterlevels.md section 3; orchestrated by
preparation/build_tile_manifest.py. Domains do not overlap; their boundaries fall where no
floodable land connectivity crosses, at a forced cut, or at another component's tiles. Phases:
0 tile index, 1 floodable-land adjacency graph (ocean is never a connector: coastal
exposure is handled by each domain's own boundary forcing), 2 connected components,
3 budget-aware splitting, 4 tiered merging, 5 hop-distance BFS, 6 hop=0 coastal pad.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import as_completed
from dataclasses import dataclass, field
from pathlib import Path

import geopandas as gpd
import numpy as np
from affine import Affine
from rasterio.enums import Resampling
from rasterio.windows import Window, from_bounds
from rasterio.windows import bounds as window_bounds
from scipy.ndimage import binary_dilation
from shapely.geometry import box

from config_utils import retry_transient_io
from flood_model import coastline_mask
from lake_river_surface import LAND_CODE, MASK_NODATA_CODE
from process_pool import process_pool
from rasters import resolve_offshore_mask_gaps_via_gebco
from tiles import _clamp_window, _coord_str, _degree_tiles_for_bbox, _open_mask_tile
from earth import KM_PER_DEG, M_PER_DEG

logger = logging.getLogger(__name__)

_DEG_TO_NATIVE_PX = 3600.0  # DeltaDTM 1 arcsec; fallback when no indexed tile covers a latitude row

_WORKER_INPUTS: dict = {}


def _keep_worker_inputs(inputs: dict) -> None:
    _WORKER_INPUTS.update(inputs)


def _call_with_worker_inputs(job: tuple[Callable, object]):
    fn, task = job
    return fn(task, **_WORKER_INPUTS)


def _imap(fn: Callable, tasks: list, workers: int, inputs: dict, ordered: bool = True) -> Iterator:
    # fn(task, **inputs) per task: in this process at one worker, else in a pool whose workers get
    # `inputs` once; results in task order, or as they finish with ordered=False.
    if workers <= 1 or len(tasks) <= 1:
        for task in tasks:
            yield fn(task, **inputs)
        return
    with process_pool(min(workers, len(tasks)), initializer=_keep_worker_inputs, initargs=(inputs,)) as pool:
        jobs = [(fn, task) for task in tasks]
        if ordered:
            yield from pool.map(_call_with_worker_inputs, jobs)
        else:
            for future in as_completed([pool.submit(_call_with_worker_inputs, job) for job in jobs]):
                yield future.result()


def _contiguous_chunks(items: list, n_chunks: int) -> list[list]:
    size = max(1, math.ceil(len(items) / max(1, n_chunks)))
    return [items[k:k + size] for k in range(0, len(items), size)]


@dataclass
class ConnectivityConfig:
    """Tunable parameters shared by all phases (from `tile_generation.*` config).

    Cell counts are native ~30 m (1 arcsec) cells. `water_codes` defaults to
    `(ocean_code,)`.
    """

    elev_threshold_m: float
    ocean_code: int
    coarse_resolution_m: float = 500.0          # Phase 3's own gap-finding/trim resolution
    strip_resolution_m: float = 500.0           # Phase 1's edge-connectivity check resolution
    strip_width_deg: float = 0.02               # ~2km - cheap, bounded-cost edge check
    budget_cells: float = 37_500_000.0          # split target, native (~30m) cells per domain
    min_split_gap_coarse_cells: int = 10        # min width of a natural gap to split on (coarse cells)
    max_cut_aspect: float = 4.0                 # length:width (km) a cut across the shorter side may leave
    merge_trigger_cells: float = 30_000_000.0   # below this, a domain is a merge candidate
    preferred_ceiling_cells: float = 45_000_000.0  # tier-1 merge target
    hard_ceiling_cells: float = 100_000_000.0   # tier-2 merge cap (a Phase 6 pad may exceed it)
    coastal_buffer_km: float = 1.0              # Phase 6 pad width for hop=0 domains only
    water_codes: tuple[int, ...] = field(default_factory=lambda: ())  # populated from ocean_code in __post_init__

    def __post_init__(self):
        if not self.water_codes:
            self.water_codes = (self.ocean_code,)


# Phase 0 - tile index (filenames only, no raster data read)

_COORD_RE = re.compile(r"([NS])(\d{2})([EW])(\d{3})")


def _parse_coord_from_filename(name: str) -> tuple[int, int] | None:
    m = _COORD_RE.search(name)
    if not m:
        return None
    ns, lat, ew, lon = m.groups()
    return int(lat) * (1 if ns == "N" else -1), int(lon) * (1 if ew == "E" else -1)


def build_tile_index(mask_dir: Path) -> gpd.GeoDataFrame:
    """Build one 1x1deg EPSG:4326 box per DeltaDTM mask tile file in `mask_dir`.

    Parsed from the {NS}{lat:02d}{EW}{lon:03d} SW-corner filename token only.
    """
    rows = []
    for path in mask_dir.glob("*.tif"):
        coord = _parse_coord_from_filename(path.name)
        if coord is None:
            continue
        lat, lon = coord
        rows.append({
            "coord": _coord_str(lat, lon),
            "lat": lat,
            "lon": lon,
            "geometry": box(lon, lat, lon + 1, lat + 1),
        })
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")


def _cached_open(path: Path, open_cache: dict | None):
    """Open `path` (OVERVIEW_LEVEL="NONE"), reusing an already-open handle from `open_cache`.

    `open_cache=None` preserves the original open-read-close-per-call behaviour exactly
    (every existing caller that doesn't pass a cache). With a cache dict, the handle is
    kept open across many calls (e.g. many nearby domains sharing one 1deg mask tile) -
    the read+resample call itself is unchanged, so output is bit-identical either way;
    this only avoids re-opening the same file repeatedly (real cost on a networked
    data_root - retry_transient_io's own docstring flags SMB blips on it).
    """
    if open_cache is None:
        return _open_mask_tile(path, OVERVIEW_LEVEL="NONE")
    key = str(path)
    src = open_cache.get(key)
    if src is None:
        src = _open_mask_tile(path, OVERVIEW_LEVEL="NONE")
        open_cache[key] = src
    return src


def close_open_cache(open_cache: dict) -> None:
    """Close every handle `_cached_open` opened into `open_cache` (call once, when done)."""
    for src in open_cache.values():
        src.close()
    open_cache.clear()


def _mosaic_nearest_coarse(
    bbox: tuple[float, float, float, float], mask_index: dict, dem_index: dict | None, resolution_m: float,
    allowed_coords: set[str] | None = None, open_cache: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, Affine] | None:
    # Nearest (not a MIN pool) for elevation too, giving
    # unbiased samples for fraction estimates. `allowed_coords` restricts reads to a
    # component's member tiles so land from another, unconnected component inside the
    # same bbox is never swept in. OVERVIEW_LEVEL="NONE" is required: DeltaDTM mask
    # overviews were built with an averaging resampler over categorical codes
    # (land 0 / lake 2 -> ocean 1), and GDAL silently reads them for large decimation.
    minx, miny, maxx, maxy = bbox
    px_deg = resolution_m / M_PER_DEG
    out_width = max(1, round((maxx - minx) / px_deg))
    out_height = max(1, round((maxy - miny) / px_deg))
    transform = Affine.translation(minx, maxy) * Affine.scale(px_deg, -px_deg)

    mask_out = np.full((out_height, out_width), MASK_NODATA_CODE, dtype=np.uint8)
    dem_out = np.full((out_height, out_width), -9999.0, dtype=np.float32)
    any_coverage = False

    for lat, lon in _degree_tiles_for_bbox(bbox):
        coord = _coord_str(lat, lon)
        if allowed_coords is not None and coord not in allowed_coords:
            continue
        mask_path = mask_index.get(coord)
        if mask_path is None:
            continue
        ix0, iy0 = max(minx, lon), max(miny, lat)
        ix1, iy1 = min(maxx, lon + 1), min(maxy, lat + 1)
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        dst_window = from_bounds(ix0, iy0, ix1, iy1, transform).round_lengths().round_offsets()
        r0, c0 = int(dst_window.row_off), int(dst_window.col_off)
        h, w = int(dst_window.height), int(dst_window.width)
        h, w = _clamp_window(r0, c0, h, w, out_height, out_width)
        if h <= 0 or w <= 0:
            continue
        any_coverage = True

        src = _cached_open(mask_path, open_cache)
        try:
            src_window = from_bounds(ix0, iy0, ix1, iy1, src.transform)
            mask_out[r0:r0 + h, c0:c0 + w] = retry_transient_io(
                src.read, 1, window=src_window, boundless=True, fill_value=MASK_NODATA_CODE,
                out_shape=(h, w), resampling=Resampling.nearest,
            )
        finally:
            if open_cache is None:
                src.close()

        dem_path = dem_index.get(coord) if dem_index is not None else None
        if dem_path is not None:
            src = _cached_open(dem_path, open_cache)
            try:
                src_window = from_bounds(ix0, iy0, ix1, iy1, src.transform)
                dem_out[r0:r0 + h, c0:c0 + w] = retry_transient_io(
                    src.read, 1, window=src_window, boundless=True, fill_value=-9999.0,
                    out_shape=(h, w), resampling=Resampling.nearest,
                )
            finally:
                if open_cache is None:
                    src.close()

    if not any_coverage:
        return None
    return mask_out, dem_out, transform


def _contiguous_true_runs(arr_1d: np.ndarray, max_extent: int | None = None) -> list[tuple[int, int]]:
    runs = []
    start = None
    for i, v in enumerate(arr_1d):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(arr_1d) - 1))

    if not max_extent:
        return runs
    capped = []
    for start, end in runs:
        pos = start
        while pos <= end:
            capped.append((pos, min(pos + max_extent - 1, end)))
            pos += max_extent
    return capped


def _first_interior_gap(mask_1d: np.ndarray, min_len: int) -> tuple[int, int] | None:
    # Runs touching either edge are trimmable margin, not interior gaps.
    n = len(mask_1d)
    for start, end in _contiguous_true_runs(mask_1d):
        if start > 0 and end < n - 1 and (end - start + 1) >= min_len:
            return start, end
    return None


def load_raw_tile_index(mask_dir: Path, lat_min_deg: int, lat_max_deg: int) -> gpd.GeoDataFrame:
    """Load the Phase 0 tile index within the latitude limits, with a 0..n-1 index.

    Limits are whole degrees: base tiles are kept or dropped whole. Dropped before the
    connectivity graph, so no kept domain depends on a dropped one.
    """
    if lat_min_deg != int(lat_min_deg) or lat_max_deg != int(lat_max_deg) or lat_min_deg >= lat_max_deg:
        raise ValueError(f"tile latitude limits must be increasing whole degrees, got {lat_min_deg}, {lat_max_deg}")
    tiles = build_tile_index(mask_dir)
    in_range = (tiles["lat"] >= lat_min_deg) & (tiles["lat"] + 1 <= lat_max_deg)
    return tiles[in_range].reset_index(drop=True)


def build_connectivity_graph(
    sub: gpd.GeoDataFrame, mask_index: dict, dem_index: dict, cfg: ConnectivityConfig, workers: int = 1,
) -> list[tuple[int, int]]:
    """Return `(i, j)` row pairs of adjacent tiles with floodable land across the border.

    Floodable = mask land with valid elevation < `cfg.elev_threshold_m`, required in a
    `cfg.strip_width_deg` strip on BOTH sides. Ocean is never a connector. `workers` processes
    check runs of consecutive tiles; the pairs come out in the same order for any number.
    """
    lat_lon_to_idx = {(row.lat, row.lon): i for i, row in sub.iterrows()}
    tiles = [(i, row.lat, row.lon, row.geometry.bounds) for i, row in sub.iterrows()]
    inputs = {"mask_index": mask_index, "dem_index": dem_index, "cfg": cfg, "lat_lon_to_idx": lat_lon_to_idx}
    edges = []
    for chunk_edges in _imap(_border_edges, _contiguous_chunks(tiles, 4 * workers), workers, inputs):
        edges.extend(chunk_edges)
    return edges


def _has_floodable(bbox, mask_index: dict, dem_index: dict, cfg: ConnectivityConfig) -> bool:
    result = _mosaic_nearest_coarse(bbox, mask_index, dem_index, cfg.strip_resolution_m)
    if result is None:
        return False
    mask_samples, dem_samples, _ = result
    floodable = (mask_samples == LAND_CODE) & (dem_samples != -9999.0) & (dem_samples < cfg.elev_threshold_m)
    return bool(floodable.any())


def _border_edges(tiles: list, mask_index: dict, dem_index: dict, cfg: ConnectivityConfig,
                  lat_lon_to_idx: dict) -> list[tuple[int, int]]:
    edges = []
    w = cfg.strip_width_deg
    for i, lat, lon, (minx, miny, maxx, maxy) in tiles:
        for dlat, dlon, side in [(0, 1, "east"), (1, 0, "north")]:
            j = lat_lon_to_idx.get((lat + dlat, lon + dlon))
            if j is None:
                continue
            if side == "east":
                strip_a = (maxx - w, miny, maxx, maxy)
                strip_b = (maxx, miny, maxx + w, maxy)
            else:
                strip_a = (minx, maxy - w, maxx, maxy)
                strip_b = (minx, maxy, maxx, maxy + w)
            if (_has_floodable(strip_a, mask_index, dem_index, cfg)
                    and _has_floodable(strip_b, mask_index, dem_index, cfg)):
                edges.append((i, j))
    return edges


def connected_components(n: int, edges: list[tuple[int, int]]) -> dict[int, list[int]]:
    """Group tile indices into connected components as ``{root: [members]}``."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i, j in edges:
        union(i, j)

    clusters: dict[int, list[int]] = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(i)
    return clusters


@dataclass
class Domain:
    """One rectangular flood-simulation domain.

    `component_id` -1 means unassigned. Components are never hydraulically connected,
    so hop ordering and merging stay within one component_id.
    """

    bbox: tuple[float, float, float, float]  # (minx, miny, maxx, maxy), degrees
    # "no_split_needed" | "natural_gap" | "forced" | "component_cut" | "merged"
    split_reason: str
    approx_native_cells: float
    component_id: int = -1
    has_coast: bool = False  # floodable coarse cells beside the ocean (Phase 3); a merge's if either part's


def _native_pixel_size_deg(lat_row: int, mask_index: dict, cache: dict[int, tuple[float, float]]) -> tuple[float, float]:
    """Native (x, y) pixel size in degrees at `lat_row`, read from an indexed DeltaDTM tile.

    DeltaDTM's longitude resolution coarsens with latitude while the latitude resolution
    stays 1 arcsec (`tiles.py` `_mosaic_mask_for_trim`: 1.5 arcsec at 50-60 deg, up to 5 at
    80-85 deg); falls back to the equatorial 1 arcsec size if no tile is indexed at that row.
    """
    if lat_row in cache:
        return cache[lat_row]
    px = None
    for lon in range(-180, 180):
        path = mask_index.get(_coord_str(lat_row, lon))
        if path is None:
            continue
        with _open_mask_tile(path) as src:
            px = (abs(src.transform.a), abs(src.transform.e))
        break
    if px is None:
        px = (1.0 / _DEG_TO_NATIVE_PX, 1.0 / _DEG_TO_NATIVE_PX)
    cache[lat_row] = px
    return px


def _native_cells(
    bbox: tuple[float, float, float, float], mask_index: dict, native_px_cache: dict[int, tuple[float, float]],
) -> float:
    """Estimate the bbox's native (~30 m) cell count from each latitude row's real pixel size."""
    minx, miny, maxx, maxy = bbox
    total = 0.0
    for lat_row in range(math.floor(miny), math.ceil(maxy)):
        row_miny, row_maxy = max(miny, lat_row), min(maxy, lat_row + 1)
        px_x_deg, px_y_deg = _native_pixel_size_deg(lat_row, mask_index, native_px_cache)
        total += (maxx - minx) / px_x_deg * (row_maxy - row_miny) / px_y_deg
    return total


def bbox_to_polygon(bbox: tuple[float, float, float, float]):
    """Convert a ``(minx, miny, maxx, maxy)`` bbox to a shapely box."""
    return box(*bbox)


def split_component_to_budget(
    cluster_bbox: tuple[float, float, float, float],
    mask_index: dict, dem_index: dict, cfg: ConnectivityConfig,
    depth: int = 0, max_depth: int = 25, member_coords: set[str] | None = None,
    native_px_cache: dict[int, tuple[float, float]] | None = None,
    other_coords: set[str] | None = None,
) -> list[Domain]:
    """Recursively split one component's bbox into domains under `cfg.budget_cells`.

    Trims to content (a coarse cell is dropped only if all samples are nodata or
    `cfg.water_codes`, never for elevation alone), then prefers an interior gap of
    >= `cfg.min_split_gap_coarse_cells` over a forced cut (`_forced_cut_between_rows`). Always
    pass `member_coords` in production (see `_mosaic_nearest_coarse`). A domain is also cut until
    it covers none of `other_coords`, the 1 deg tiles of other components.
    """
    if native_px_cache is None:
        native_px_cache = {}
    # A cell across a tile edge would take one tile's land and the other tile's ownership; whole
    # cells per degree, from the component's whole-degree bbox, put every component on one grid.
    resolution_m = M_PER_DEG / max(1, round(M_PER_DEG / cfg.coarse_resolution_m))
    result = _mosaic_nearest_coarse(
        cluster_bbox, mask_index, dem_index, resolution_m, allowed_coords=member_coords,
    )
    if result is None:
        return []
    mask_samples, dem_samples, transform = result
    dem_valid = dem_samples != -9999.0
    is_water = np.isin(mask_samples, cfg.water_codes)
    is_nodata_or_water = is_water | ~dem_valid
    keep = ~is_nodata_or_water
    coast = keep & binary_dilation(mask_samples == cfg.ocean_code, structure=np.ones((3, 3), dtype=bool))
    forbidden = _tiles_mask(other_coords, transform, keep.shape) if other_coords else None

    return _split_window(
        keep, transform, 0, keep.shape[0] - 1, 0, keep.shape[1] - 1, cfg, depth, max_depth,
        mask_index, native_px_cache, forbidden=forbidden, coast=coast,
    )


def split_components(
    components: list[tuple[int, tuple[float, float, float, float], set[str]]], mask_index: dict, dem_index: dict,
    cfg: ConnectivityConfig, all_coords: set[str], native_px_cache: dict[int, tuple[float, float]] | None = None,
    workers: int = 1,
) -> Iterator[tuple[int, list[Domain]]]:
    """Yield `(component_id, domains)` for each `(component_id, bbox, member coords)` once it is split.

    Each component goes through `split_component_to_budget`, the 1 deg tiles of all others
    forbidden. With `workers` > 1 they run in a pool in the order given and come out as they finish.
    """
    inputs = {"mask_index": mask_index, "dem_index": dem_index, "cfg": cfg, "all_coords": all_coords,
              "native_px_cache": {} if native_px_cache is None else native_px_cache}
    yield from _imap(_split_component, components, workers, inputs, ordered=False)


def _split_component(component: tuple, mask_index: dict, dem_index: dict, cfg: ConnectivityConfig,
                     all_coords: set[str], native_px_cache: dict) -> tuple[int, list[Domain]]:
    component_id, bbox, member_coords = component
    pieces = split_component_to_budget(bbox, mask_index, dem_index, cfg, member_coords=member_coords,
                                       native_px_cache=native_px_cache, other_coords=all_coords - member_coords)
    for d in pieces:
        d.component_id = component_id
    return component_id, pieces


def _tiles_mask(coords: set[str], transform, shape: tuple[int, int]) -> np.ndarray:
    """Return the cells of a coarse grid whose centres lie in the 1 deg tiles `coords`."""
    out = np.zeros(shape, dtype=bool)
    height, width = shape
    lon = transform.c + transform.a * (np.arange(width) + 0.5)
    lat = transform.f + transform.e * (np.arange(height) + 0.5)
    for coord in coords:
        parsed = _parse_coord_from_filename(coord)
        if parsed is None:
            continue
        tile_lat, tile_lon = parsed
        cols = np.flatnonzero((lon >= tile_lon) & (lon < tile_lon + 1))
        rows = np.flatnonzero((lat >= tile_lat) & (lat < tile_lat + 1))
        if len(cols) and len(rows):
            out[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1] = True
    return out


def _component_cut(forbidden: np.ndarray) -> tuple[int, int]:
    """Return (axis, k): cut before row (axis 0) or column (axis 1) k to part a window from `forbidden`.

    The change between rows or columns with and without forbidden cells nearest the middle of the
    longer axis, else of the other; with none (forbidden cells in every row and column), the middle.
    """
    order = (0, 1) if forbidden.shape[0] >= forbidden.shape[1] else (1, 0)
    for axis in order:
        profile = forbidden.any(axis=1 - axis)
        changes = np.flatnonzero(profile[1:] != profile[:-1]) + 1
        if len(changes):
            return axis, int(changes[np.argmin(np.abs(changes - len(profile) / 2))])
    return order[0], max(1, forbidden.shape[order[0]] // 2)


def _forced_cut_between_rows(coast: np.ndarray, transform, lat_deg: float, max_aspect: float) -> bool:
    """Return whether a forced cut through a window's middle runs between rows, else between columns.

    Across the longer side, unless that leaves a half without coast while a cut across the shorter
    side leaves coast in both, with halves no longer than `max_aspect` times their width (km): a
    tile then reaches inland from its own coast. Halves as `_split_window` cuts: [0, n // 2], the rest.
    """
    height, width = coast.shape
    longer = height >= width

    def both_halves_have_coast(between_rows: bool) -> bool:
        profile = coast.any(axis=1) if between_rows else coast.any(axis=0)
        mid = len(profile) // 2
        return bool(profile[:mid + 1].any() and profile[mid + 1:].any())

    if min(height, width) < 2 or both_halves_have_coast(longer):
        return longer
    rows_km = (height / 2 if not longer else height) * abs(transform.e) * KM_PER_DEG
    cols_km = (width if not longer else width / 2) * transform.a * KM_PER_DEG * math.cos(math.radians(lat_deg))
    if both_halves_have_coast(not longer) and max(rows_km, cols_km) <= max_aspect * min(rows_km, cols_km):
        return not longer
    return longer


def _split_window(
    keep: np.ndarray, transform, row0: int, row1: int, col0: int, col1: int,
    cfg: ConnectivityConfig, depth: int, max_depth: int,
    mask_index: dict, native_px_cache: dict[int, tuple[float, float]], forbidden: np.ndarray | None = None,
    coast: np.ndarray | None = None,
) -> list[Domain]:
    sub = keep[row0:row1 + 1, col0:col1 + 1]
    if not sub.any():
        return []

    rows = np.where(sub.any(axis=1))[0]
    cols = np.where(sub.any(axis=0))[0]
    r0, r1 = row0 + int(rows.min()), row0 + int(rows.max())
    c0, c1 = col0 + int(cols.min()), col0 + int(cols.max())

    bbox = window_bounds(Window(c0, r0, c1 - c0 + 1, r1 - r0 + 1), transform)
    native_cells = _native_cells(bbox, mask_index, native_px_cache)
    blocked = forbidden is not None and bool(forbidden[r0:r1 + 1, c0:c1 + 1].any())

    if (native_cells <= cfg.budget_cells and not blocked) or depth >= max_depth:
        leaf_reason = "no_split_needed" if depth == 0 else "n/a_leaf"  # overwritten by the parent call below
        has_coast = coast is not None and bool(coast[r0:r1 + 1, c0:c1 + 1].any())
        return [Domain(bbox=bbox, split_reason=leaf_reason, approx_native_cells=native_cells, has_coast=has_coast)]

    if blocked:
        axis, k = _component_cut(forbidden[r0:r1 + 1, c0:c1 + 1])
        if axis == 0:
            parts = [(r0, r0 + k - 1, c0, c1), (r0 + k, r1, c0, c1)]
        else:
            parts = [(r0, r1, c0, c0 + k - 1), (r0, r1, c0 + k, c1)]
        pieces = [d for a0, a1, b0, b1 in parts for d in _split_window(
            keep, transform, a0, a1, b0, b1, cfg, depth + 1, max_depth, mask_index, native_px_cache,
            forbidden=forbidden, coast=coast)]
        for d in pieces:
            if d.split_reason == "n/a_leaf":
                d.split_reason = "component_cut"
        return pieces

    not_kept = ~keep[r0:r1 + 1, c0:c1 + 1]
    row_gap = _first_interior_gap(not_kept.all(axis=1), cfg.min_split_gap_coarse_cells)
    if row_gap is not None:
        mid = r0 + (row_gap[0] + row_gap[1]) // 2
        top = _split_window(keep, transform, r0, mid, c0, c1, cfg, depth + 1, max_depth, mask_index, native_px_cache,
                            forbidden=forbidden, coast=coast)
        bottom = _split_window(
            keep, transform, mid + 1, r1, c0, c1, cfg, depth + 1, max_depth, mask_index, native_px_cache,
            forbidden=forbidden, coast=coast,
        )
        for d in top + bottom:
            if d.split_reason == "n/a_leaf":
                d.split_reason = "natural_gap"
        return top + bottom

    col_gap = _first_interior_gap(not_kept.all(axis=0), cfg.min_split_gap_coarse_cells)
    if col_gap is not None:
        mid = c0 + (col_gap[0] + col_gap[1]) // 2
        left = _split_window(keep, transform, r0, r1, c0, mid, cfg, depth + 1, max_depth, mask_index, native_px_cache,
                             forbidden=forbidden, coast=coast)
        right = _split_window(
            keep, transform, r0, r1, mid + 1, c1, cfg, depth + 1, max_depth, mask_index, native_px_cache,
            forbidden=forbidden, coast=coast,
        )
        for d in left + right:
            if d.split_reason == "n/a_leaf":
                d.split_reason = "natural_gap"
        return left + right

    height, width = r1 - r0 + 1, c1 - c0 + 1
    if coast is None:
        between_rows = height >= width
    else:
        lat_deg = transform.f + transform.e * (r0 + r1 + 1) / 2
        between_rows = _forced_cut_between_rows(coast[r0:r1 + 1, c0:c1 + 1], transform, lat_deg, cfg.max_cut_aspect)
    if between_rows:
        mid = r0 + height // 2
        top = _split_window(
            keep, transform, r0, mid, c0, c1, cfg, depth + 1, max_depth,
            mask_index, native_px_cache, forbidden=forbidden, coast=coast,
        )
        bottom = _split_window(
            keep, transform, mid + 1, r1, c0, c1, cfg, depth + 1, max_depth,
            mask_index, native_px_cache, forbidden=forbidden, coast=coast,
        )
        pieces = top + bottom
    else:
        mid = c0 + width // 2
        left = _split_window(
            keep, transform, r0, r1, c0, mid, cfg, depth + 1, max_depth,
            mask_index, native_px_cache, forbidden=forbidden, coast=coast,
        )
        right = _split_window(
            keep, transform, r0, r1, mid + 1, c1, cfg, depth + 1, max_depth,
            mask_index, native_px_cache, forbidden=forbidden, coast=coast,
        )
        pieces = left + right
    for d in pieces:
        if d.split_reason == "n/a_leaf":
            d.split_reason = "forced"
    return pieces


# Phase 4 - post-hoc size-based merging

def _union_bbox(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _overlapping(box: tuple[float, float, float, float], boxes: np.ndarray, tol_deg: float = 1e-9) -> np.ndarray:
    # Shared area, not a shared edge or corner.
    if not len(boxes):
        return np.zeros(0, dtype=bool)
    width = np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0])
    height = np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1])
    return (width > tol_deg) & (height > tol_deg)


def _bbox_distance(a, b):
    dx = max(b[0] - a[2], a[0] - b[2], 0)
    dy = max(b[1] - a[3], a[1] - b[3], 0)
    return (dx ** 2 + dy ** 2) ** 0.5


def _merge_small_domains_tiered_one_component(
    working: list[Domain], min_size_cells: float, preferred_ceiling: float, hard_ceiling: float,
    mask_index: dict, native_px_cache: dict[int, tuple[float, float]], outside: np.ndarray,
) -> list[Domain]:
    # `outside` (n, 4): other components' domains a merged bbox must not overlap, nor this component's
    # others. A merge only adds constraints on the pairs it leaves, so a domain left without a partner
    # is tried again only if the merged domain can be its partner.
    def union_cells(a: Domain, b: Domain) -> float:
        return _native_cells(_union_bbox(a.bbox, b.bbox), mask_index, native_px_cache)

    def overlap_free(i: int, j: int, inside: np.ndarray) -> bool:
        union = _union_bbox(working[i].bbox, working[j].bbox)
        hit = _overlapping(union, inside)
        hit[[i, j]] = False
        return not hit.any() and not _overlapping(union, outside).any()

    excluded: set[int] = set()  # id() of the domains without a partner
    while True:
        candidates_idx = [i for i, d in enumerate(working)
                          if d.approx_native_cells < min_size_cells and id(d) not in excluded]
        if not candidates_idx:
            break
        i = min(candidates_idx, key=lambda k: working[k].approx_native_cells)
        inside = np.array([d.bbox for d in working], dtype=float).reshape(-1, 4)
        others = [j for j in range(len(working)) if j != i]
        cells: dict[int, float] = {}

        def cells_with(k: int) -> float:
            if k not in cells:
                cells[k] = union_cells(working[i], working[k])
            return cells[k]

        # Tier 1: the nearest partner under the preferred ceiling; tier 2: the smallest union under the
        # hard one. Stable sorts keep the lowest index among ties.
        by_distance = sorted(others, key=lambda k: _bbox_distance(working[i].bbox, working[k].bbox))
        # A touching piece of the other kind first, with coast for a piece without and the reverse: the
        # tile then reaches inland from its coast, and no inland piece is left to join another inland one.
        by_distance.sort(key=lambda k: not (working[k].has_coast != working[i].has_coast
                                            and _bbox_distance(working[i].bbox, working[k].bbox) == 0))
        j = next((k for k in by_distance if cells_with(k) <= preferred_ceiling and overlap_free(i, k, inside)), None)
        if j is None:
            j = next((k for k in sorted(others, key=cells_with)
                      if cells[k] <= hard_ceiling and overlap_free(i, k, inside)), None)
        if j is None:
            excluded.add(id(working[i]))
            continue

        merged_bbox = _union_bbox(working[i].bbox, working[j].bbox)
        new_domain = Domain(
            bbox=merged_bbox, split_reason="merged",
            approx_native_cells=_native_cells(merged_bbox, mask_index, native_px_cache),
            component_id=working[i].component_id, has_coast=working[i].has_coast or working[j].has_coast,
        )
        keep_idx = [k for k in range(len(working)) if k not in (i, j)]
        working = [working[k] for k in keep_idx] + [new_domain]
        if excluded:
            inside = np.array([d.bbox for d in working], dtype=float).reshape(-1, 4)
            ceiling, new = max(preferred_ceiling, hard_ceiling), len(working) - 1
            excluded = {id(d) for k, d in enumerate(working[:-1]) if id(d) in excluded
                        and not (union_cells(d, new_domain) <= ceiling and overlap_free(k, new, inside))}
    return working


def merge_small_domains_tiered(
    domains: list[Domain], min_size_cells: float, preferred_ceiling: float, hard_ceiling: float,
    mask_index: dict, native_px_cache: dict[int, tuple[float, float]] | None = None,
) -> list[Domain]:
    """Merge domains below `min_size_cells` within each component, two-tier by size.

    Tier 1: nearest neighbour whose union stays <= `preferred_ceiling`; tier 2: the
    neighbour giving the smallest union <= `hard_ceiling`. Merging per component
    avoids an O(n^2) loop over all domains worldwide. Only partners whose union overlaps
    no other domain, of any component, qualify.
    """
    if native_px_cache is None:
        native_px_cache = {}
    by_component: dict[int, list[Domain]] = {}
    for d in domains:
        by_component.setdefault(d.component_id, []).append(d)

    logger.info("  merge: %d domain(s) across %d component(s)", len(domains), len(by_component))
    t0 = time.time()
    result: list[Domain] = []
    current = {component_id: [d.bbox for d in group] for component_id, group in by_component.items()}
    for progress_i, (component_id, group) in enumerate(sorted(by_component.items(), key=lambda kv: -len(kv[1]))):
        n_before = len(group)
        outside = np.array([b for c, boxes in current.items() if c != component_id for b in boxes],
                           dtype=float).reshape(-1, 4)
        merged_group = _merge_small_domains_tiered_one_component(
            group, min_size_cells, preferred_ceiling, hard_ceiling, mask_index, native_px_cache, outside=outside,
        )
        current[component_id] = [d.bbox for d in merged_group]
        result.extend(merged_group)
        if n_before >= 10 or (progress_i + 1) % 100 == 0 or (progress_i + 1) == len(by_component):
            logger.info("  [merge %d/%d] component_id=%s: %d -> %d domain(s), t=%.0fs total", progress_i + 1,
                        len(by_component), component_id, n_before, len(merged_group), time.time() - t0)
    return result


def split_off_north_of(domains: list[Domain], lat_deg: float) -> tuple[list[Domain], list[Domain]]:
    """Return (domains reaching south of `lat_deg`, domains wholly north of it); none is cut.

    Run before the hop distances, so a domain whose only way to the sea crossed a dropped one has none.
    """
    return [d for d in domains if d.bbox[1] < lat_deg], [d for d in domains if d.bbox[1] >= lat_deg]


# Phase 5 - hop-distance BFS within one component_id

def _read_coarse(path: Path, transform: Affine, shape: tuple[int, int], open_cache: dict | None) -> tuple[np.ndarray, float]:
    # A raster sampled onto the coarse grid (nearest); (values, nodata).
    src = _cached_open(path, open_cache)
    try:
        bounds = window_bounds(Window(0, 0, shape[1], shape[0]), transform)
        values = retry_transient_io(src.read, 1, window=from_bounds(*bounds, src.transform), boundless=True,
                                    fill_value=src.nodata, out_shape=shape, resampling=Resampling.nearest)
        return values, src.nodata
    finally:
        if open_cache is None:
            src.close()


def coastline_cells_lonlat(
    bbox: tuple[float, float, float, float], mask_index: dict, gebco_path: Path, cfg: ConnectivityConfig,
    open_cache: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the centres (lon, lat degrees) of the solver's coastline cells on the coarse mask over `bbox`.

    The mask as extract_dem_mask builds a tile's: a cell outside DeltaDTM is sea only where GEBCO
    at `gebco_path` puts it below zero, connected to mapped sea (resolve_offshore_mask_gaps_via_gebco);
    a coastline cell is sea reaching the box edge next to land, lake or river (`coastline_mask`),
    so a water body coded as sea but enclosed by land has none.
    """
    result = _mosaic_nearest_coarse(bbox, mask_index, None, cfg.coarse_resolution_m, open_cache=open_cache)
    if result is None:
        return np.zeros(0), np.zeros(0)
    mask, _dem, transform = result
    gebco, gebco_nodata = _read_coarse(gebco_path, transform, mask.shape, open_cache)
    mask, _ = resolve_offshore_mask_gaps_via_gebco(mask, MASK_NODATA_CODE, gebco, gebco_nodata, cfg.ocean_code,
                                                   LAND_CODE)
    rows, cols = np.nonzero(coastline_mask(mask, cfg.ocean_code))
    return transform * (cols + 0.5, rows + 0.5)


def _domain_has_coastline(
    bbox: tuple[float, float, float, float], mask_index: dict, gebco_path: Path, cfg: ConnectivityConfig,
    open_cache: dict | None = None,
) -> bool:
    return coastline_cells_lonlat(bbox, mask_index, gebco_path, cfg, open_cache)[0].size > 0


def _coastline_flags(bboxes: list, mask_index: dict, cfg: ConnectivityConfig, gebco_path: Path) -> list[bool]:
    # Nearby domains share their 1 deg mask tiles: the handles stay open over a run of domains, as
    # re-opening them is a real cost on a networked data_root; the reads are the same.
    open_cache: dict = {}
    try:
        return [_domain_has_coastline(bbox, mask_index, gebco_path, cfg, open_cache) for bbox in bboxes]
    finally:
        close_open_cache(open_cache)


def _bbox_shares_edge(a: tuple[float, float, float, float], b: tuple[float, float, float, float],
                      tol_deg: float = 1e-6) -> bool:
    # Contact along a side, not at a corner only: water crosses no corner point. tol_deg absorbs
    # float error from coarse-cell boundary arithmetic.
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    return (ix > tol_deg and iy > -tol_deg) or (iy > tol_deg and ix > -tol_deg)


def compute_hop_distances(
    domains: list[Domain], mask_index: dict, cfg: ConnectivityConfig, gebco_path: Path, workers: int = 1,
) -> tuple[list[int | None], list[int]]:
    """Compute each domain's BFS hop distance to the nearest domain with a coastline.

    Domains holding the solver's coastline (open sea next to land, on the coarse mask with
    cells outside DeltaDTM resolved from GEBCO at `gebco_path`) are hop=0; domains sharing a
    side link within one component_id. Returns ``(hop, unreachable)``: `hop` is None for
    domains with no path to the sea, which must be dropped before simulation. `workers`
    processes check runs of consecutive domains for a coastline.
    """
    n = len(domains)
    logger.info("  compute_hop_distances: checking ocean adjacency for %d domain(s)...", n)
    t0 = time.time()
    has_coastline: list[bool] = []
    inputs = {"mask_index": mask_index, "cfg": cfg, "gebco_path": gebco_path}
    runs = _contiguous_chunks([d.bbox for d in domains], max(math.ceil(n / 50), 4 * workers))
    for flags in _imap(_coastline_flags, runs, workers, inputs):
        logged = len(has_coastline) // 250
        has_coastline.extend(flags)
        done = len(has_coastline)
        if done // 250 > logged or done == n:
            elapsed = time.time() - t0
            rate = done / elapsed if elapsed > 0 else 0
            eta_s = (n - done) / rate if rate > 0 else float("nan")
            logger.info("  PROGRESS: %d/%d domain(s) checked (%.1f%%) elapsed=%.0fs ETA=%.1f min",
                        done, n, 100 * done / n, elapsed, eta_s / 60)
    logger.info("  ocean-adjacency check done, t=%.0fs - building domain-adjacency graph...", time.time() - t0)

    t1 = time.time()
    adjacency: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if domains[i].component_id != domains[j].component_id:
                continue
            if _bbox_shares_edge(domains[i].bbox, domains[j].bbox):
                adjacency[i].append(j)
                adjacency[j].append(i)
    logger.info("  domain-adjacency graph done, t=%.0fs", time.time() - t1)

    hop: list[int | None] = [None] * n
    dq: deque[int] = deque()
    for i in range(n):
        if has_coastline[i]:
            hop[i] = 0
            dq.append(i)
    while dq:
        i = dq.popleft()
        for j in adjacency[i]:
            if hop[j] is None:
                hop[j] = hop[i] + 1
                dq.append(j)

    unreachable = [i for i in range(n) if hop[i] is None]
    return hop, unreachable


# Phase 6 - coastal buffer pad, hop=0 domains only

def pad_hop0_domains_bbox(
    domains: list[Domain], hop: list[int | None], buffer_km: float,
    mask_index: dict, native_px_cache: dict[int, tuple[float, float]] | None = None,
) -> list[Domain]:
    """Pad hop=0 domains by `buffer_km` per side, within -180..180 deg longitude.

    Run after `compute_hop_distances`: only domains forced from the open coast need
    an ocean margin, and padding cannot change hop distance. A padded domain may exceed the
    merge's hard ceiling. East-west the pad in degrees is widened by 1/cos of the padded box's
    most poleward latitude, so that it is at least `buffer_km` along the whole side. The tiles
    are not linked across +-180 deg and hold no data beyond it, so a pad stops there. A pad
    also stops where it would reach into another domain (`_clip_pads`).
    """
    if native_px_cache is None:
        native_px_cache = {}
    buffer_deg = buffer_km / KM_PER_DEG
    padded: list[Domain] = []
    for d, h in zip(domains, hop):
        if h != 0:
            padded.append(d)
            continue
        minx, miny, maxx, maxy = d.bbox
        poleward_deg = min(max(abs(miny), abs(maxy)) + buffer_deg, 89.0)  # 89: short of the pole
        buffer_x_deg = buffer_deg / math.cos(math.radians(poleward_deg))
        bbox = (max(minx - buffer_x_deg, -180.0), miny - buffer_deg, min(maxx + buffer_x_deg, 180.0), maxy + buffer_deg)
        padded.append(Domain(bbox=bbox, split_reason=d.split_reason, component_id=d.component_id,
                             approx_native_cells=_native_cells(bbox, mask_index, native_px_cache),
                             has_coast=d.has_coast))
    return _clip_pads(domains, padded, mask_index, native_px_cache)


def _clip_pads(domains: list[Domain], padded: list[Domain], mask_index: dict,
               native_px_cache: dict[int, tuple[float, float]]) -> list[Domain]:
    """Shrink pads so that no two domains overlap where their unpadded boxes did not.

    Two overlapping boxes part along the axis on which their unpadded boxes lie furthest apart:
    two pads meet in the middle of the gap, a pad stops at an unpadded box.
    """
    from shapely import STRtree

    core = [d.bbox for d in domains]
    boxes = [list(p.bbox) for p in padded]
    grown = [p.bbox != d.bbox for p, d in zip(padded, domains)]
    geoms = [box(*b) for b in boxes]
    left, right = STRtree(geoms).query(geoms, predicate="intersects")
    for i, j in zip(left, right):
        i, j = int(i), int(j)
        if i >= j or not (grown[i] or grown[j]) or not _overlapping(tuple(boxes[i]), np.array([boxes[j]])).any():
            continue
        a, b = core[i], core[j]
        gap_x, gap_y = max(b[0] - a[2], a[0] - b[2]), max(b[1] - a[3], a[1] - b[3])
        if max(gap_x, gap_y) < 0:
            continue  # the unpadded boxes overlap: no pad cut parts them
        lo, hi = (0, 2) if gap_x >= gap_y else (1, 3)
        first, second = (i, j) if core[i][hi] <= core[j][lo] else (j, i)
        if grown[first] and grown[second]:
            cut = (core[first][hi] + core[second][lo]) / 2
        else:
            cut = core[second][lo] if grown[first] else core[first][hi]
        boxes[first][hi] = min(boxes[first][hi], cut)
        boxes[second][lo] = max(boxes[second][lo], cut)
    return [Domain(bbox=tuple(b), split_reason=p.split_reason, component_id=p.component_id,
                   approx_native_cells=_native_cells(tuple(b), mask_index, native_px_cache), has_coast=p.has_coast)
            if tuple(b) != p.bbox else p for b, p in zip(boxes, padded)]


def overlapping_pairs(domains: list[Domain]) -> list[tuple[int, int]]:
    """Return the index pairs of domains whose boxes share area (not just an edge)."""
    from shapely import STRtree

    geoms = [box(*d.bbox) for d in domains]
    left, right = STRtree(geoms).query(geoms, predicate="intersects")
    boxes = np.array([d.bbox for d in domains], dtype=float)
    return [(int(i), int(j)) for i, j in zip(left, right)
            if i < j and _overlapping(tuple(boxes[i]), boxes[[j]]).any()]


def assign_tile_id(domains: list[Domain], hop: list[int]) -> gpd.GeoDataFrame:
    """Number domains by (hop_distance, component_id) and build the tile-grid GeoDataFrame."""
    gdf = gpd.GeoDataFrame(
        {
            "hop_distance": hop,
            "split_reason": [d.split_reason for d in domains],
            "component_id": [d.component_id for d in domains],
            "approx_cells_M": [round(d.approx_native_cells / 1e6, 2) for d in domains],
        },
        geometry=[bbox_to_polygon(d.bbox) for d in domains],
        crs="EPSG:4326",
    )
    gdf = gdf.sort_values(["hop_distance", "component_id"], kind="stable").reset_index(drop=True)
    gdf["tile_id"] = gdf.index
    return gdf[["tile_id", "hop_distance", "split_reason", "component_id", "approx_cells_M", "geometry"]]
