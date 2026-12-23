"""Shortest-path distance through connected water, and IDW over the k nearest stations by it.

Used to carry station values up estuaries along the water instead of across land, on the
coarse ocean-connectivity raster (`tiles.mosaic_water_fraction_downsampled`), or on water
outside land polygons (`land_water_window`). Main entries: `along_water_idw`, `along_water_distances`,
`nearest_through_water`.
"""

import geopandas as gpd
import numpy as np
import shapely
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from earth import KM_PER_DEG

_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
# Water outside the OSM land polygons, as the coastline nodes and the eikonal seeds find their stations:
# 500 m cells whose 125 m sub-cells keep channels open; land simplified below the sub-cell
COAST_WATER_CELL_M, COAST_WATER_SUPERSAMPLE = 500.0, 4
LAND_SIMPLIFY_DEG = 0.001


def water_graph(water: np.ndarray, cell_m: float) -> coo_matrix:
    """8-connected graph over water cells, edge weight = centre distance (m)."""
    rows, cols = water.shape
    index = np.full(water.shape, -1, dtype=np.int64)
    index[water] = np.arange(int(water.sum()))
    src, dst, w = [], [], []
    for dr, dc in _OFFSETS:
        r0, r1 = max(0, -dr), rows - max(0, dr)
        c0, c1 = max(0, -dc), cols - max(0, dc)
        a = index[r0:r1, c0:c1]
        b = index[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
        ok = (a >= 0) & (b >= 0)
        src.append(a[ok])
        dst.append(b[ok])
        w.append(np.full(int(ok.sum()), cell_m * np.hypot(dr, dc)))
    n = int(water.sum())
    return coo_matrix((np.concatenate(w), (np.concatenate(src), np.concatenate(dst))), shape=(n, n)).tocsr()


def _snap_to_water(water: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Index (into water cells) of the nearest water cell to each (row, col)."""
    wr, wc = np.nonzero(water)
    return cKDTree(np.column_stack([wr, wc])).query(np.column_stack([rows, cols]))[1]


def along_water_distances(water: np.ndarray, cell_m: float, station_rc: np.ndarray,
                          target_rc: np.ndarray, limit_m: float = np.inf, chunk: int = 16) -> np.ndarray:
    """Return (n_stations, n_targets) shortest water-path distances (m); inf if unconnected.

    Stations and targets are snapped to their nearest water cell first, so a point on land
    next to the water (a seed cell, a coastal station) still gets a distance. The search runs
    `chunk` stations at a time, so memory stays at chunk x water cells.
    """
    if not water.any():
        return np.full((len(station_rc), len(target_rc)), np.inf)
    graph = water_graph(water, cell_m)
    s = _snap_to_water(water, station_rc[:, 0], station_rc[:, 1])
    t = _snap_to_water(water, target_rc[:, 0], target_rc[:, 1])
    unique_s, inverse = np.unique(s, return_inverse=True)
    dist = np.vstack([dijkstra(graph, directed=False, indices=unique_s[a:a + chunk], limit=limit_m)[:, t]
                      for a in range(0, len(unique_s), chunk)])
    return dist[inverse.ravel()]


def along_water_idw(distances: np.ndarray, values: np.ndarray, k: int,
                    fallback_distances: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """IDW (power 2) of station values over the k nearest stations by water-path distance.

    `distances`: (n_stations, n_targets). Targets with no finite water distance use
    `fallback_distances` (e.g. haversine) when given, else NaN. Returns (values, used_fallback).
    """
    d = distances.astype(np.float64).copy()
    used_fallback = ~np.isfinite(d).any(axis=0)
    if fallback_distances is not None:
        d[:, used_fallback] = fallback_distances[:, used_fallback]
    k = min(k, d.shape[0])
    order = np.argsort(d, axis=0)[:k]
    dk = np.take_along_axis(d, order, axis=0)
    vk = values[order]
    exact = dk < 1e-6
    w = np.where(np.isfinite(dk), 1.0 / np.maximum(dk, 1e-6) ** 2, 0.0)
    w = np.where(exact.any(axis=0), exact.astype(float), w)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (w * vk).sum(axis=0) / w.sum(axis=0)
    return out, used_fallback


def land_water_window(land, lon: float, lat: float, half_km: float, cell_m: float, supersample: int):
    """Water outside the `land` polygons (lon/lat) in a square window around a point.

    Land is rasterised on cells of cell_m / supersample; a cell_m cell is water where any of its
    sub-cells is, so channels down to the sub-cell width stay open. Columns beyond +-180 are land:
    no connection across the antimeridian. Returns the water mask and a (lon, lat) -> (row, col)
    function.
    """
    cell_deg = cell_m / 1000.0 / KM_PER_DEG
    n = int(np.ceil(2 * half_km / KM_PER_DEG / cell_deg))
    col_deg = cell_deg / max(np.cos(np.radians(lat)), 0.05)
    west, north = lon - n * col_deg / 2, lat + n * cell_deg / 2
    k = supersample
    shape = (n * k, n * k)
    land = list(land)
    sub = rasterize(((g, 1) for g in land), out_shape=shape, transform=from_origin(west, north, col_deg / k, cell_deg / k),
                    fill=0, dtype="uint8") if land else np.zeros(shape, "uint8")
    water = (sub == 0).reshape(n, k, n, k).any(axis=(1, 3))
    col_lon = west + (np.arange(n) + 0.5) * col_deg
    water[:, (col_lon < -180) | (col_lon > 180)] = False

    def rc(lonlat: np.ndarray) -> np.ndarray:
        return np.column_stack([np.clip(((north - lonlat[:, 1]) / cell_deg).astype(int), 0, n - 1),
                                np.clip(((lonlat[:, 0] - west) / col_deg).astype(int), 0, n - 1)])
    return water, rc


def window_bounds(lon: float, lat: float, half_km: float) -> tuple[float, float, float, float]:
    """(west, south, east, north) of the `land_water_window` around a point."""
    dlat = half_km / KM_PER_DEG
    dlon = dlat / max(np.cos(np.radians(lat)), 0.05)
    return lon - dlon, lat - dlat, lon + dlon, lat + dlat


def k_nearest_through_water(water: np.ndarray, cell_m: float, source_rc: np.ndarray, target_rc: np.ndarray, k: int,
                            limit_m: float, chunk: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Each target's k nearest sources by water-path distance: (targets, k) source indices and distances (m).

    Distances beyond `limit_m` or unconnected are inf (their index is any source). The shortest-path
    search runs `chunk` sources at a time, so memory stays at chunk x water cells.
    """
    n_t = len(target_rc)
    best_d = np.full((n_t, k), np.inf)
    best_i = np.zeros((n_t, k), dtype=np.int64)
    if not water.any() or not len(source_rc):
        return best_i, best_d
    graph = water_graph(water, cell_m)
    s = _snap_to_water(water, source_rc[:, 0], source_rc[:, 1])
    t = _snap_to_water(water, target_rc[:, 0], target_rc[:, 1])
    for start in range(0, len(s), chunk):
        idx = np.arange(start, min(start + chunk, len(s)))
        d = dijkstra(graph, directed=False, indices=s[idx], limit=limit_m)[:, t]  # (chunk, targets)
        all_d = np.concatenate([best_d, d.T], axis=1)
        all_i = np.concatenate([best_i, np.broadcast_to(idx, (n_t, len(idx)))], axis=1)
        keep = np.argsort(all_d, axis=1, kind="stable")[:, :k]
        best_d, best_i = np.take_along_axis(all_d, keep, axis=1), np.take_along_axis(all_i, keep, axis=1)
    return best_i, best_d


def covering_window(lonlat: np.ndarray, cell_m: float = COAST_WATER_CELL_M) -> tuple[float, float, float]:
    """(lon, lat, half_km) of the `land_water_window` covering every (lon, lat) row, plus two cells."""
    west, south = lonlat.min(axis=0)
    east, north = lonlat.max(axis=0)
    lon, lat = (west + east) / 2.0, (south + north) / 2.0
    half_km = max((north - south) / 2.0, (east - west) / 2.0 * max(np.cos(np.radians(lat)), 0.05)) * KM_PER_DEG
    return lon, lat, half_km + 2 * cell_m / 1000.0


def read_land_polygons(path, bounds: tuple[float, float, float, float]) -> np.ndarray:
    """OSM land polygons of `path` meeting (west, south, east, north) degrees, simplified to LAND_SIMPLIFY_DEG."""
    return shapely.simplify(gpd.read_file(path, bbox=bounds).geometry.to_numpy(), LAND_SIMPLIFY_DEG)


def nearest_through_water(points_lonlat: np.ndarray, source_lonlat: np.ndarray, land, k: int, limit_km: float,
                          cell_m: float = COAST_WATER_CELL_M, supersample: int = COAST_WATER_SUPERSAMPLE
                          ) -> tuple[np.ndarray, np.ndarray]:
    """Each point's k nearest sources through the water outside `land`: (point, k) source rows and distances (m).

    One `land_water_window` covers all points and sources; points sharing a water cell share the search.
    Distances beyond limit_km, or with no water path, are inf (their row is any source).
    """
    water, rc = land_water_window(land, *covering_window(np.vstack([points_lonlat, source_lonlat]), cell_m),
                                  cell_m, supersample)
    cells, inverse = np.unique(rc(points_lonlat), axis=0, return_inverse=True)
    i, d = k_nearest_through_water(water, cell_m, rc(source_lonlat), cells, k, limit_km * 1000.0)
    inverse = inverse.ravel()
    return i[inverse], d[inverse]
