"""Coastal flood depth on one tile: seeding, level fields and the eikonal solve.

`flood_depth_dense` is the production entry point.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import rasterio.crs
from pyproj import Transformer
from affine import Affine
from scipy import ndimage
from scipy.spatial import cKDTree
from sklearn.neighbors import BallTree

from eikonal import solve_eikonal
from event_volume import VolumeCap
from lake_river_surface import LAND_CODE, lake_river_cells
from earth import EARTH_RADIUS_M


def effective_dem(dem: np.ndarray, mask: np.ndarray, water_surface_m: np.ndarray | float) -> np.ndarray:
    """Set elevation (m) on non-land cells to the water surface (`lake_river_surface.water_surface`).

    Mask codes: 0=land, 1=ocean, 2=lake, 3=river. Needed because
    rasters.extract_dem only fills source nodata, so water cells can keep a
    real DeltaDTM elevation.
    """
    return np.where(mask == LAND_CODE, dem, water_surface_m).astype(dem.dtype, copy=False)

_STRUCTURE_8 = np.ones((3, 3), dtype=bool)

# Level tolerance (m) of the straight_line model's seed binning: a level comes out at most this
# much low. Config: simulation.flooding.waterlevel_epsilon_m.
WATERLEVEL_EPSILON_M = 0.03

# Prohibitive even in float32 for any path crossing a blocked cell (m/m).
BLOCKED_FRICTION = 9999.0

# Floor for zero-friction cells (water classes): 1 mm per 30 m, negligible next to any land rate.
MIN_FRICTION_M_PER_M = 0.001 / 30.0

# Grid step (cells) of the coarse grid the static level is interpolated on before bilinear
# upsampling; the level (MDT + SLR fingerprint) varies over tens of km.
STATIC_LEVEL_COARSEN = 32
# Rows per block of that upsampling: bounds its temporaries to one block.
STATIC_LEVEL_BLOCK_ROWS = 512

# Cells per nearest-seed query: a low-lying 1 m tile has tens of millions of static-wet cells.
STATIC_SEED_CHUNK = 1_000_000

# Flood models of flood_depth_dense: a flat-in-time level against the DEM (bathtub), the same
# kept where connected to the sea (bathtub_connected), a uniform attenuation along straight lines
# from the seeds (straight_line), and the attenuation along the cheapest path (eikonal).
FLOOD_MODELS = ("bathtub", "bathtub_connected", "straight_line", "eikonal")


def require_lonlat(lonlat: np.ndarray, what: str) -> np.ndarray:
    """Return `lonlat` (n, 2) if it can be (lon, lat) degrees; raise ValueError for projected metres."""
    lonlat = np.asarray(lonlat, dtype=np.float64)
    if lonlat.size and not (np.isfinite(lonlat).all() and np.abs(lonlat[:, 0]).max() <= 360.0
                            and np.abs(lonlat[:, 1]).max() <= 90.0):
        raise ValueError(f"{what}: not (lon, lat) degrees (x {lonlat[:, 0].min():.6g}..{lonlat[:, 0].max():.6g}, "
                         f"y {lonlat[:, 1].min():.6g}..{lonlat[:, 1].max():.6g}); pass the grid's crs")
    return lonlat


def cell_lonlat(transform: Affine, rows: np.ndarray, cols: np.ndarray, crs=None) -> np.ndarray:
    """Return the (lon, lat) degrees of grid cells; `crs` is the grid's (None: EPSG:4326)."""
    # Affine and pyproj, not rasterio.transform.xy / rasterio.warp.transform: those crash the
    # hydromt-sfincs-dev env on Windows (DLL delay-load 0xc06d007f), which imports this module.
    xs, ys = transform * (np.asarray(cols, dtype=np.float64) + 0.5, np.asarray(rows, dtype=np.float64) + 0.5)
    xs, ys = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    if crs is not None and rasterio.crs.CRS.from_user_input(crs).to_epsg() != 4326:
        to_lonlat = Transformer.from_crs(rasterio.crs.CRS.from_user_input(crs).to_wkt(), "EPSG:4326", always_xy=True)
        xs, ys = to_lonlat.transform(xs, ys)
    return require_lonlat(np.column_stack([xs, ys]), "grid cells")


def static_level_grid(
    shape: tuple[int, int],
    transform: Affine,
    stations_lonlat: np.ndarray,
    station_values: np.ndarray,
    k: int,
    idw_power: float,
    crs=None,
) -> np.ndarray:
    """Interpolate the static sea level (m, DEM datum) onto the tile grid.

    Inverse-distance k-NN (weights distance^-idw_power) of the station values on a
    STATIC_LEVEL_COARSEN grid, bilinearly upsampled. Station values are MDT + 2020 offset + SLR
    fingerprint (`boundaries.static_station_levels`); `crs` is the grid's (None: EPSG:4326).
    """
    coarse, rows, cols = _coarse_station_idw(shape, transform, stations_lonlat, station_values, k, idw_power, crs)
    # Bilinear in index space between the coarse sample rows/cols. Order-1 interpolation is
    # pointwise, so row blocks give the same values with temporaries of one block only.
    r_pos = np.interp(np.arange(shape[0]), rows, np.arange(len(rows)))
    c_pos = np.interp(np.arange(shape[1]), cols, np.arange(len(cols)))
    out = np.empty(shape, dtype=np.float64)
    for r0 in range(0, shape[0], STATIC_LEVEL_BLOCK_ROWS):
        r1 = min(r0 + STATIC_LEVEL_BLOCK_ROWS, shape[0])
        out[r0:r1] = ndimage.map_coordinates(coarse, np.meshgrid(r_pos[r0:r1], c_pos, indexing="ij"),
                                             order=1, mode="nearest")
    return out


def _coarse_station_idw(shape, transform, stations_lonlat, station_values, k, idw_power, crs):
    rows = np.arange(0, shape[0] + STATIC_LEVEL_COARSEN, STATIC_LEVEL_COARSEN).clip(max=shape[0] - 1)
    cols = np.arange(0, shape[1] + STATIC_LEVEL_COARSEN, STATIC_LEVEL_COARSEN).clip(max=shape[1] - 1)
    rows, cols = np.unique(rows), np.unique(cols)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    cell_latlon_rad = np.radians(cell_lonlat(transform, rr.ravel(), cc.ravel(), crs)[:, ::-1])
    coarse = _idw_nearest_k(
        cell_latlon_rad, np.radians(require_lonlat(stations_lonlat, "static-level stations")[:, ::-1]), station_values,
        min(k, len(station_values)), idw_power,
    ).reshape(rr.shape)
    return coarse, rows, cols


def local_msl_grid(
    shape: tuple[int, int],
    transform: Affine,
    stations_lonlat: np.ndarray,
    msl_m: np.ndarray,
    k: int,
    idw_power: float,
    crs=None,
    window: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Interpolate the 2020 local mean sea level (m, DEM datum) onto the tile grid, float32.

    The same coarse IDW as `static_level_grid` (station values `boundaries.msl_stations`),
    upsampled bilinearly one axis at a time so memory stays at the float32 output.
    `window` (row_off, col_off, height, width) returns only that part of the tile's grid.
    """
    coarse, rows, cols = _coarse_station_idw(shape, transform, stations_lonlat, msl_m, k, idw_power, crs)
    row_off, col_off, height, width = window or (0, 0, *shape)
    r_pos = np.interp(np.arange(row_off, row_off + height), rows, np.arange(len(rows)))
    c_pos = np.interp(np.arange(col_off, col_off + width), cols, np.arange(len(cols)))
    along_rows = np.stack([np.interp(r_pos, np.arange(len(rows)), coarse[:, j]) for j in range(len(cols))], axis=1)
    out = np.empty((height, width), dtype=np.float32)
    for i in range(height):
        out[i] = np.interp(c_pos, np.arange(len(cols)), along_rows[i])
    return out


def seed_level_idw(
    shape: tuple[int, int],
    rows: np.ndarray,
    cols: np.ndarray,
    values: np.ndarray,
    k: int,
    idw_power: float,
    cell_dx_m: float,
    cell_dy_m: float,
) -> np.ndarray:
    """Interpolate seed water levels (m) over the tile: inverse-distance k-NN in metres.

    Evaluated on a STATIC_LEVEL_COARSEN grid and bilinearly upsampled; the seeds are already
    station IDW values, so the field varies over kilometres.
    """
    r_s = np.unique(np.arange(0, shape[0] + STATIC_LEVEL_COARSEN, STATIC_LEVEL_COARSEN).clip(max=shape[0] - 1))
    c_s = np.unique(np.arange(0, shape[1] + STATIC_LEVEL_COARSEN, STATIC_LEVEL_COARSEN).clip(max=shape[1] - 1))
    rr, cc = np.meshgrid(r_s, c_s, indexing="ij")
    k = min(k, len(values))
    scale = np.array([cell_dy_m, cell_dx_m])
    dist, idx = cKDTree(np.column_stack([rows, cols]) * scale).query(
        np.column_stack([rr.ravel(), cc.ravel()]) * scale, k=k)
    dist, idx = dist.reshape(len(dist), -1), idx.reshape(len(idx), -1)
    weights = np.maximum(dist, 1e-6) ** -idw_power
    coarse = ((np.asarray(values, dtype=np.float64)[idx] * weights).sum(axis=1) / weights.sum(axis=1)).reshape(rr.shape)
    r_pos = np.interp(np.arange(shape[0]), r_s, np.arange(len(r_s)))
    c_pos = np.interp(np.arange(shape[1]), c_s, np.arange(len(c_s)))
    return ndimage.map_coordinates(coarse, np.meshgrid(r_pos, c_pos, indexing="ij"), order=1, mode="nearest")


def straight_line_level(
    rows: np.ndarray,
    cols: np.ndarray,
    values: np.ndarray,
    attenuation_m_per_m: float,
    cell_dx_m: float,
    cell_dy_m: float,
    at_rows: np.ndarray,
    at_cols: np.ndarray,
    bin_m: float = WATERLEVEL_EPSILON_M,
) -> np.ndarray:
    """Return max over seeds of (seed level - attenuation x straight-line distance) at the cells, m.

    Seeds are binned by level, and each bin's nearest seed to a cell (cells of cell_dx_m by
    cell_dy_m) counts at that seed's exact level: a cell comes out at most `bin_m` low, where a
    farther seed of the same bin is higher.
    """
    values = np.asarray(values, dtype=np.float64)
    points = np.column_stack([at_rows * cell_dy_m, at_cols * cell_dx_m])
    level = np.full(len(points), -np.inf)
    bins = np.floor((values - values.min()) / bin_m).astype(np.int64)
    for b in np.unique(bins):
        sel = bins == b
        dist, nearest = cKDTree(np.column_stack([rows[sel] * cell_dy_m, cols[sel] * cell_dx_m])).query(points)
        np.maximum(level, values[sel][nearest] - attenuation_m_per_m * dist, out=level)
    return level


def straight_line_reach(
    dem: np.ndarray, mask: np.ndarray, coastline: np.ndarray, rows: np.ndarray, cols: np.ndarray, top_m: float,
    attenuation_m_per_m: float, cell_dx_m: float, cell_dy_m: float, ocean_code: int,
) -> np.ndarray:
    """Mark the cells a straight-line level from these seeds (highest `top_m`) can flood.

    No seed reaches a cell higher than `top_m` less the attenuation over the distance to its nearest
    seed, and a flooded cell must connect to the coast through flooded cells: cells outside stay dry.
    """
    free = np.ones(dem.shape, dtype=bool)
    free[rows, cols] = False
    nearest_m = ndimage.distance_transform_edt(free, sampling=(cell_dy_m, cell_dx_m))
    return prune_to_coast_connected((top_m - attenuation_m_per_m * nearest_m > dem) & (mask != ocean_code),
                                    coastline)


def static_inundation(
    dem: np.ndarray,
    mask: np.ndarray,
    static_level: np.ndarray,
    sources: np.ndarray,
    ocean_code: int = 1,
) -> np.ndarray:
    """Mark land, lake and river cells below the static level connected to `sources` through such cells.

    `dem` is the effective DEM (m): lakes and rivers stand on their surface, which rises upstream from
    the local MSL at a sea mouth (`lake_river_surface`), so the static level spreads up a channel only
    as far as that surface stays below it. `sources` are the coastline or hop>=1 seed cells.
    These cells are permanently inundated: a static sea level does not attenuate. Lake/river
    surfaces are compared in float32, the precision of the local MSL they never fall below: at
    SLR_0 the static level is that MSL, and rounding must not flood a channel.
    """
    below = (dem < static_level) & (mask == LAND_CODE)
    water = lake_river_cells(mask)
    below[water] = dem[water] < static_level[water].astype(np.float32)
    return prune_to_coast_connected(below, sources)


def _with_static_seeds(
    static_wet: np.ndarray, static_level: np.ndarray, rows: np.ndarray, cols: np.ndarray, initial: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Append the static-wet cells to the seeds, each at max(static level, its nearest seed's level).
    # int32 and chunks: the seeds live through the whole solve.
    s_rows, s_cols = (a.astype(np.int32) for a in np.nonzero(static_wet))
    tree = cKDTree(np.column_stack([rows, cols]))
    initial = np.asarray(initial, dtype=np.float64)
    values = np.empty(s_rows.size)
    for start in range(0, s_rows.size, STATIC_SEED_CHUNK):
        part = slice(start, start + STATIC_SEED_CHUNK)
        nearest = tree.query(np.column_stack([s_rows[part], s_cols[part]]))[1]
        values[part] = np.maximum(static_level[s_rows[part], s_cols[part]], initial[nearest])
    return (np.concatenate([np.asarray(rows, dtype=np.int32), s_rows]),
            np.concatenate([np.asarray(cols, dtype=np.int32), s_cols]),
            np.concatenate([initial, values]))


def coastline_mask(mask: np.ndarray, ocean_code: int = 1, river_code: int | None = None) -> np.ndarray:
    """Mark ocean cells of the tile's edge-connected ocean adjacent to land/river.

    Keeps only 8-connected ocean components touching the array edge, so DeltaDTM
    inland "ocean" speckle (ponds, aquaculture, thermokarst) is never seeded.
    `river_code=None` restricts adjacency to land only.
    """
    landlike = mask == 0
    if river_code is not None:
        landlike = landlike | (mask == river_code)
    dilated_landlike = ndimage.binary_dilation(landlike, structure=_STRUCTURE_8)
    return dilated_landlike & open_sea_mask(mask, ocean_code)


def open_sea_mask(mask: np.ndarray, ocean_code: int = 1, seeds: np.ndarray | None = None) -> np.ndarray:
    """Mark ocean cells in 8-connected ocean components touching the array edge or a `seeds` cell."""
    components, _n = ndimage.label(mask == ocean_code, structure=_STRUCTURE_8)
    open_labels = [components[0, :], components[-1, :], components[:, 0], components[:, -1]]
    if seeds is not None:
        open_labels.append(components[seeds])
    open_labels = np.unique(np.concatenate(open_labels))
    return np.isin(components, open_labels[open_labels != 0])


def prune_to_coast_connected(region: np.ndarray, coastline: np.ndarray) -> np.ndarray:
    """Keep only the 8-connected components of `region` touching dilated `coastline`."""
    labels, _ = ndimage.label(region, structure=_STRUCTURE_8)
    if not coastline.any():
        return np.zeros_like(region)
    dilated_coast = ndimage.binary_dilation(coastline, structure=_STRUCTURE_8)
    touching = set(np.unique(labels[dilated_coast])) - {0}
    if not touching:
        return np.zeros_like(region)
    return np.isin(labels, list(touching))


def _idw_seed_values(
    rows: np.ndarray,
    cols: np.ndarray,
    transform: Affine,
    stations_lonlat: np.ndarray,
    station_values: np.ndarray,
    k: int,
    mask: np.ndarray,
    ocean_code: int,
    idw_power: float,
    crs=None,
) -> np.ndarray:
    return idw_seed_values_at(cell_lonlat(transform, rows, cols, crs), rows, cols, stations_lonlat, station_values,
                              k, mask, ocean_code, idw_power)


def idw_seed_values_at(
    cell_lonlat: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    stations_lonlat: np.ndarray,
    station_values: np.ndarray,
    k: int,
    mask: np.ndarray,
    ocean_code: int,
    idw_power: float,
) -> np.ndarray:
    """Inverse-distance k-NN (haversine, weights distance^-idw_power) seed values at (lon, lat) cells.

    Positions are (lon, lat) degrees (EPSG:4326; transform projected grids
    first). Each cell uses only stations in its own 8-connected ocean
    component of `mask` (rows/cols locate it), so forcing is not drawn across
    a thin isthmus; a station joins the component of its nearest cell. This is
    tile-local: land barriers mostly outside the tile are invisible. A
    component with no stations falls back to all stations.
    """
    k = min(k, len(station_values))
    cell_latlon_rad = np.radians(require_lonlat(cell_lonlat, "seed cells")[:, ::-1])  # (lon,lat) -> (lat,lon)
    station_latlon_rad = np.radians(require_lonlat(stations_lonlat, "stations")[:, ::-1])

    ocean = mask == ocean_code
    components, n_components = ndimage.label(ocean, structure=_STRUCTURE_8)
    cell_components = components[rows, cols]

    if n_components <= 1:
        return _idw_nearest_k(cell_latlon_rad, station_latlon_rad, station_values, k, idw_power)

    seed_tree = BallTree(cell_latlon_rad, metric="haversine")
    _, nearest_seed = seed_tree.query(station_latlon_rad, k=1)
    station_components = cell_components[nearest_seed[:, 0]]

    result = np.empty(len(rows), dtype=np.float64)
    for comp_id in np.unique(cell_components):
        cell_sel = cell_components == comp_id
        station_sel = station_components == comp_id
        if station_sel.any():
            sub_values, sub_latlon = station_values[station_sel], station_latlon_rad[station_sel]
        else:
            sub_values, sub_latlon = station_values, station_latlon_rad
        k_eff = min(k, len(sub_values))
        result[cell_sel] = _idw_nearest_k(cell_latlon_rad[cell_sel], sub_latlon, sub_values, k_eff, idw_power)
    return result


def _idw_nearest_k(
    cell_latlon_rad: np.ndarray,
    station_latlon_rad: np.ndarray,
    station_values: np.ndarray,
    k: int,
    idw_power: float,
) -> np.ndarray:
    tree = BallTree(station_latlon_rad, metric="haversine")
    dist, idx = tree.query(cell_latlon_rad, k=k)
    dist_m = dist * EARTH_RADIUS_M
    # A coincident station would give weight inf; it dominates either way.
    dist_m = np.where(dist_m == 0.0, np.finfo(np.float64).tiny, dist_m)

    weights = dist_m**-idw_power
    values = station_values[idx]
    return (values * weights).sum(axis=1) / weights.sum(axis=1)


def apply_volume_cap(
    depth: np.ndarray, dem: np.ndarray, mask: np.ndarray, source_rows: np.ndarray, source_cols: np.ndarray,
    source_levels: np.ndarray, volume_cap: VolumeCap, transform: Affine, cell_dx_m: float, cell_dy_m: float,
    model: str, *, water_surface_m: np.ndarray | float,
) -> tuple[np.ndarray, dict]:
    """Apply correction C to a finished `model` depth (m), as `flood_depth_dense` does last.

    `dem` is the real ground (m) the depth was solved on, before `effective_dem`, and
    `water_surface_m` the water surface it was solved with; the sources are the seed cells and
    their levels (m). Returns the capped depth and its diagnostics.
    """
    if model == "bathtub":
        raise ValueError("apply_volume_cap: the volume cap needs coast-connected patches, not 'bathtub'")
    sources = np.zeros(dem.shape, dtype=bool)
    sources[source_rows, source_cols] = True
    seed_level = np.full(dem.shape, -np.inf)
    np.maximum.at(seed_level, (source_rows, source_cols), np.asarray(source_levels, dtype=np.float64))
    level = effective_dem(dem, mask.astype(np.int8), water_surface_m) + depth
    depth, patches = volume_cap.apply(depth, level, dem, sources, seed_level, transform, cell_dx_m, cell_dy_m,
                                      fill_order="distance" if model == "bathtub_connected" else "level")
    capped = [p for p in patches if p["capped"]]
    return depth, {"n_volume_capped_patches": len(capped),
                   "volume_cap_removed_m3": float(sum(p["model_m3"] - p["kept_m3"] for p in capped))}


def flood_depth_dense(
    dem: np.ndarray,
    mask: np.ndarray,
    friction: np.ndarray,
    transform: Affine,
    *,
    cell_dx_m: float,
    cell_dy_m: float,
    boundaries: gpd.GeoDataFrame | None = None,
    seed_rows: np.ndarray | None = None,
    seed_cols: np.ndarray | None = None,
    seed_values: np.ndarray | None = None,
    k: int = 5,
    idw_power: float | None = None,
    variable: str = "waterlevel",
    ocean_code: int = 1,
    river_code: int | None = None,
    waterlevel_epsilon_m: float = WATERLEVEL_EPSILON_M,
    static_level: np.ndarray | None = None,
    volume_cap: VolumeCap | None = None,
    model: str = "eikonal",
    attenuation_m_per_m: float | None = None,
    crs=None,
    water_surface_m: np.ndarray | float = 0.0,
) -> tuple[np.ndarray, dict]:
    """Solve flood depth (m) on the full dense tile; 0.0 where not flooded.

    `crs` is the grid's (None: EPSG:4326); `boundaries` are stations in EPSG:4326.
    `water_surface_m` is the ground of ocean, lake and river cells: for real tiles the local MSL
    grid (`local_msl_grid`) with lakes and rivers on their surface (`lake_river_surface.water_surface`);
    the 0.0 default (DEM datum zero) suits synthetic inputs.

    Every cell participates; only the post-solve coast-connectivity filter is applied.
    `dem` (m) must be nodata free. `friction` is the attenuation in m of water level per m
    of path; cells are cell_dx_m (along a row) by cell_dy_m (along a column), the tile
    means from `rasters.grid_spacing_m`.

    Forcing: either `boundaries` (wave-0: stations IDW-seeded onto
    `coastline_mask` over the k nearest, weights distance^-idw_power) or seed_rows/seed_cols/seed_values (hop>=1: absolute
    water levels from a neighbour's wet cells, bypassing coastline/IDW).
    The eikonal model (`eikonal.solve_eikonal`) stops the water at the first dry cell of every
    path, so friction-cheap routes through terrain above the attenuated level carry no water
    (Kasmalkar et al. 2024 "Flow-Tub").

    `static_level` (m, tile grid, `static_level_grid`) switches on two-component
    propagation: land, lake and river cells below it and connected to the coastline/seeds are
    permanently inundated (`static_inundation`) and become seeds, moving the shoreline inland. Each
    gets max(static level, level of its nearest original seed), so the static part does
    not attenuate, the storm tide stays local to its own coast (a zero-friction new sea
    would carry the highest coastal level everywhere), and only the storm tide on top
    attenuates inland of the new shore. For the eikonal they are sea, whatever their land use:
    like the open sea they pass no water between seeds, and those on the new shore cost as their
    roughest neighbour inland. Their depth is still reported, over the original land use.

    `volume_cap` (event_volume.VolumeCap) then keeps, in each coast-connected patch holding more
    water above the real ground (`dem` before `effective_dem`) than it can store at any time of the
    storm-tide hydrograph, only the cells that volume reaches first: highest level first, or for
    "bathtub_connected" (flat level) fewest steps from the coast.

    `model` (FLOOD_MODELS) other than "eikonal" replaces the solve by a level field from the same
    seeds (static seeds included): "bathtub" and "bathtub_connected" take `seed_level_idw`
    (k, idw_power), the latter kept where connected to the coastline; "straight_line" takes
    `straight_line_level` at `attenuation_m_per_m` (seed levels binned to `waterlevel_epsilon_m`) on
    the cells of `straight_line_reach`, connected. `friction` is unused there; the volume cap is refused for the unconnected "bathtub".
    """
    if model not in FLOOD_MODELS:
        raise ValueError(f"flood_depth_dense: model {model!r} not in {FLOOD_MODELS}")
    if model == "bathtub" and volume_cap is not None:
        raise ValueError("flood_depth_dense: the volume cap needs coast-connected patches, not 'bathtub'")
    if model == "straight_line" and attenuation_m_per_m is None:
        raise ValueError("flood_depth_dense: straight_line needs attenuation_m_per_m")
    using_seeds = seed_rows is not None or seed_cols is not None or seed_values is not None
    if using_seeds and boundaries is not None:
        raise ValueError("flood_depth_dense: pass either boundaries or seed_rows/seed_cols/seed_values, not both")
    if not using_seeds and boundaries is None:
        raise ValueError("flood_depth_dense: pass either boundaries or seed_rows/seed_cols/seed_values")
    if using_seeds and (seed_rows is None or seed_cols is None or seed_values is None):
        raise ValueError("flood_depth_dense: seed_rows/seed_cols/seed_values must all be given together")
    # No default for the config's idw_power: required where used.
    if idw_power is None and (boundaries is not None or model in ("bathtub", "bathtub_connected")):
        raise ValueError("flood_depth_dense: station IDW and the bathtub models need idw_power")

    mask = mask.astype(np.int8)
    ground = dem
    dem = effective_dem(dem, mask, water_surface_m)
    friction = np.where(friction > 0, friction, friction.dtype.type(MIN_FRICTION_M_PER_M))

    if using_seeds:
        coastline = np.zeros(dem.shape, dtype=bool)
        coastline[seed_rows, seed_cols] = True
        coastline_rows, coastline_cols = seed_rows, seed_cols
        station_values = seed_values
        initial = np.asarray(seed_values, dtype=np.float64)
    else:
        coastline = coastline_mask(mask, ocean_code=ocean_code, river_code=river_code)
        coastline_rows, coastline_cols = np.nonzero(coastline)
        if not coastline.any():
            return np.zeros_like(dem), {"n_wet_cells": 0}

        stations_lonlat = np.column_stack(
            [boundaries.geometry.x.to_numpy(), boundaries.geometry.y.to_numpy()]
        )
        station_values = boundaries[variable].to_numpy()
        initial = _idw_seed_values(
            coastline_rows, coastline_cols, transform, stations_lonlat, station_values,
            min(k, len(station_values)), mask, ocean_code, idw_power, crs,
        )

    static_wet = None
    if static_level is not None:
        static_wet = static_inundation(dem, mask, static_level, coastline, ocean_code)
        if static_wet.any():
            coastline_rows, coastline_cols, initial = _with_static_seeds(static_wet, static_level, coastline_rows,
                                                                         coastline_cols, initial)

    def capped(depth: np.ndarray, diagnostics: dict) -> np.ndarray:
        depth, cap_diagnostics = apply_volume_cap(depth, ground, mask, coastline_rows, coastline_cols, initial,
                                                  volume_cap, transform, cell_dx_m, cell_dy_m, model,
                                                  water_surface_m=water_surface_m)
        diagnostics.update(cap_diagnostics)
        return depth

    if model != "eikonal":
        rows, cols = np.asarray(coastline_rows), np.asarray(coastline_cols)
        if model == "straight_line":
            # Only the cells it can flood; the rest stay below their ground (-inf).
            reach_r, reach_c = np.nonzero(straight_line_reach(
                dem, mask, coastline, rows, cols, float(np.max(initial)), attenuation_m_per_m, cell_dx_m, cell_dy_m,
                ocean_code))
            level = np.full(dem.shape, -np.inf)
            level[reach_r, reach_c] = straight_line_level(rows, cols, initial, attenuation_m_per_m, cell_dx_m,
                                                          cell_dy_m, reach_r, reach_c, waterlevel_epsilon_m)
        else:
            level = seed_level_idw(dem.shape, rows, cols, initial, k, idw_power, cell_dx_m, cell_dy_m)
        wet = (level > dem) & (mask != ocean_code)
        if model != "bathtub":
            wet = prune_to_coast_connected(wet, coastline)
        depth = np.zeros_like(dem)
        depth[wet] = level[wet] - dem[wet]
        diagnostics = {"model": model}
        if static_wet is not None:
            diagnostics["n_static_wet_cells"] = int(static_wet.sum())
        if volume_cap is not None:
            depth = capped(depth, diagnostics)
        return depth, diagnostics

    # Seeded components too: a frame of no-data turned land (calibration subgrid) cuts the sea off the edge.
    sea = open_sea_mask(mask, ocean_code, seeds=coastline)
    sea_coast = sea & coastline
    if static_wet is not None and static_wet.any():
        friction[static_wet] = MIN_FRICTION_M_PER_M  # their land use is water; `friction` is this function's copy
        sea |= static_wet
        sea_coast = sea & (coastline | static_wet) & ndimage.binary_dilation(~sea, structure=_STRUCTURE_8)

    def keep_seeds_local(friction: np.ndarray) -> np.ndarray:
        # At the water class's low friction a basin's highest seed would cross the sea, or
        # run along the chain of coastline cells, and raise the lower seeds (they are not frozen)
        # and the land behind them. So the sea beyond the coastline is blocked, and a
        # coastline cell costs as its roughest land/river neighbour.
        land_max = ndimage.maximum_filter(np.where(sea, friction.dtype.type(0), friction), size=3)
        out = np.where(sea, friction.dtype.type(BLOCKED_FRICTION), friction)
        out[sea_coast] = np.maximum(friction, land_max)[sea_coast]
        return out

    waterlevel, n_wet = solve_eikonal(keep_seeds_local(friction), dem, coastline_rows, coastline_cols, initial,
                                      cell_dx_m=cell_dx_m, cell_dy_m=cell_dy_m)
    diagnostics = {"n_wet_cells": n_wet}
    if static_wet is not None:
        diagnostics["n_static_wet_cells"] = int(static_wet.sum())

    flood = prune_to_coast_connected((waterlevel > dem) & (mask != ocean_code), coastline)
    depth = np.zeros_like(dem)
    depth[flood] = waterlevel[flood] - dem[flood]
    if volume_cap is not None:
        depth = capped(depth, diagnostics)
    return depth, diagnostics
