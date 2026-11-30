"""Event-volume corrections to the eikonal flood depth (candidates A, B and C).

A, `basin_volume_cap`: the volume entering each enclosed basin over its sill (broad-crested
weir, storm-tide hydrograph) caps the basin's fill, as RFSM (Gouldby et al. 2008).
B, `duration_friction_multiplier`: friction is raised where the water stands above the
controlling elevation (`spill_level`) only briefly during the hydrograph peak.
C, `VolumeCap`: the most water each coast-connected flood patch can store during the
hydrograph, with in- and outflow at a constant velocity, caps the patch; cells are kept in
access order.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio.transform
import xarray as xr
from numba import njit
from pyproj import Transformer
from scipy import ndimage
from sklearn.neighbors import BallTree

_STRUCTURE_8 = np.ones((3, 3), dtype=bool)

# Broad-crested weir discharge per metre of crest: q = C * h^1.5 (m^0.5/s, SI).
WEIR_COEFFICIENT = 1.7

# Cells whose spill level exceeds the ground by more than this lie in an enclosed basin (m).
BASIN_MIN_DEPTH_M = 0.05

# Crest cells: ring cells within this height of the sill level (m).
CREST_TOLERANCE_M = 0.10


@njit(cache=True)
def _priority_flood(dem: np.ndarray, sources: np.ndarray) -> np.ndarray:
    n_rows, n_cols = dem.shape
    fill = np.full(dem.shape, np.inf)
    heap = [(0.0, 0)]
    heap.pop()
    for r in range(n_rows):
        for c in range(n_cols):
            if sources[r, c]:
                fill[r, c] = dem[r, c]
                heapq.heappush(heap, (float(dem[r, c]), r * n_cols + c))
    while heap:
        level, idx = heapq.heappop(heap)
        r, c = idx // n_cols, idx % n_cols
        if level > fill[r, c]:
            continue
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                if (dr == 0 and dc == 0) or rr < 0 or cc < 0 or rr >= n_rows or cc >= n_cols:
                    continue
                new = max(level, float(dem[rr, cc]))
                if new < fill[rr, cc]:
                    fill[rr, cc] = new
                    heapq.heappush(heap, (new, rr * n_cols + cc))
    return fill


def spill_level(dem: np.ndarray, sources: np.ndarray) -> np.ndarray:
    """Return the lowest water level (m) at which each cell connects to `sources` (8-connected).

    Priority flood (Barnes et al. 2014): the minimax of ground elevation over all paths
    from a source. Equals the ground on terrain rising from the coast and the sill
    crest inside an enclosed basin. Unreachable cells are +inf.
    """
    return _priority_flood(np.asarray(dem, dtype=np.float64), np.asarray(sources, dtype=np.bool_))


def time_within_peak(hydrograph: np.ndarray, dt_s: float, head_m: np.ndarray) -> np.ndarray:
    """Return how long (s) the hydrograph stays within `head_m` of its peak, per head value."""
    sorted_h = np.sort(np.asarray(hydrograph, dtype=np.float64))
    threshold = sorted_h[-1] - np.asarray(head_m, dtype=np.float64)
    n_above = len(sorted_h) - np.searchsorted(sorted_h, threshold, side="right")
    return n_above * dt_s


def weir_inflow_volume(sill_hydrograph: np.ndarray, sill_level: float, crest_width_m: float, dt_s: float,
                       coefficient: float = WEIR_COEFFICIENT) -> float:
    """Return the volume (m³) crossing a sill: sum of C * W * (h - z_sill)^1.5 * dt over h > z_sill."""
    head = np.clip(np.asarray(sill_hydrograph, dtype=np.float64) - sill_level, 0.0, None)
    return float(coefficient * crest_width_m * np.sum(head**1.5) * dt_s)


def level_pool_level(dem_cells: np.ndarray, cell_area_m2: float, volume_m3: float) -> float:
    """Return the level L (m) with sum(max(0, L - dem) * area) = volume over the given cells."""
    z = np.sort(np.asarray(dem_cells, dtype=np.float64))
    if volume_m3 <= 0 or z.size == 0:
        return float(z[0]) if z.size else float("nan")
    # Storage below each sorted ground level, then linear in L within each interval.
    storage = (np.arange(1, z.size + 1) * z - np.cumsum(z)) * cell_area_m2
    i = int(np.searchsorted(storage, volume_m3, side="right"))
    base = z[i - 1] if i > 0 else z[0]
    stored = storage[i - 1] if i > 0 else 0.0
    return float(base + (volume_m3 - stored) / (max(i, 1) * cell_area_m2))


def label_basins(dem: np.ndarray, fill: np.ndarray, wet: np.ndarray) -> tuple[np.ndarray, int]:
    """Label 8-connected wet cells lying more than BASIN_MIN_DEPTH_M below their spill level."""
    return ndimage.label(wet & np.isfinite(fill) & (fill - dem > BASIN_MIN_DEPTH_M), structure=_STRUCTURE_8)


def basin_volume_cap(
    depth: np.ndarray,
    dem: np.ndarray,
    fill: np.ndarray,
    hydrograph_for_cell,
    dt_s: float,
    cell_area_m2: float,
    cell_size_m: float,
    coefficient: float = WEIR_COEFFICIENT,
) -> tuple[np.ndarray, list[dict]]:
    """Cap each enclosed basin's eikonal fill at the volume that crosses its sill.

    `hydrograph_for_cell(row, col)` returns the coastal storm-tide series (m) forcing that
    location; at the sill it is shifted down by the eikonal attenuation loss, i.e. so its
    peak equals the eikonal water level on the basin rim. One level pool per basin
    (nested basins are filled as one). Returns the corrected depth and per-basin records.
    """
    out = depth.copy()
    wet = depth > 0
    labels, n = label_basins(dem, fill, wet)
    records = []
    if n == 0:
        return out, records
    level = np.where(wet, dem + depth, -np.inf)
    objects = ndimage.find_objects(labels)
    for lab, slc in enumerate(objects, start=1):
        if slc is None:
            continue
        pad = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in slc)
        comp = labels[pad] == lab
        ring = ndimage.binary_dilation(comp, structure=_STRUCTURE_8) & ~comp
        z_sill = float(np.median(fill[pad][comp]))
        ring_level = level[pad][ring]
        rim_level = float(ring_level.max()) if np.isfinite(ring_level).any() else float(level[pad][comp].max())
        crest = ring & (dem[pad] <= z_sill + CREST_TOLERANCE_M)
        width_m = max(1, int(crest.sum())) * cell_size_m
        rows, cols = np.nonzero(comp)
        centre = (int(rows.mean()) + pad[0].start, int(cols.mean()) + pad[1].start)
        h = np.asarray(hydrograph_for_cell(*centre), dtype=np.float64)
        h_sill = h - (h.max() - rim_level)
        v_in = weir_inflow_volume(h_sill, z_sill, width_m, dt_s, coefficient)
        v_eik = float(depth[pad][comp].sum() * cell_area_m2)
        capped = v_in < v_eik
        if capped:
            pool = level_pool_level(dem[pad][comp], cell_area_m2, v_in)
            new = np.clip(pool - dem[pad], 0.0, None)
            out[pad][comp] = new[comp]
        touches_edge = (slc[0].start == 0 or slc[1].start == 0
                        or slc[0].stop == depth.shape[0] or slc[1].stop == depth.shape[1])
        records.append({"basin": lab, "n_cells": int(comp.sum()), "sill_m": z_sill, "rim_level_m": rim_level,
                        "crest_width_m": width_m, "inflow_m3": v_in, "eikonal_m3": v_eik,
                        "capped": bool(capped), "touches_edge": bool(touches_edge)})
    return out, records


def duration_friction_multiplier(
    depth: np.ndarray,
    dem: np.ndarray,
    fill: np.ndarray,
    hydrograph_for_cells,
    dt_s: float,
    t_ref_s: float,
    alpha: float,
    max_multiplier: float = 10.0,
) -> np.ndarray:
    """Return a per-cell friction multiplier clip((T_ref / T)^alpha, 1, max_multiplier).

    The correction only raises the attenuation, where the water stands near its peak for less
    than T_ref (a short peak cannot push the full level inland); longer events keep the
    calibrated rate.

    T is how long the water level stands above the controlling elevation (the spill
    level: local ground on rising terrain, the sill crest behind one), from a first
    eikonal solve: the time the forcing hydrograph is within (level - spill) of its peak.
    `hydrograph_for_cells(rows, cols)` returns (series_by_group, group_index_per_cell).
    Dry cells get 1.
    """
    mult = np.ones(depth.shape, dtype=np.float32)
    wet = depth > 0
    rows, cols = np.nonzero(wet)
    if rows.size == 0:
        return mult
    head = (dem[rows, cols] + depth[rows, cols]) - np.minimum(fill[rows, cols], dem[rows, cols] + depth[rows, cols])
    series, group = hydrograph_for_cells(rows, cols)
    duration = np.empty(rows.size)
    for g, h in enumerate(series):
        sel = group == g
        if sel.any():
            duration[sel] = time_within_peak(h, dt_s, head[sel])
    duration = np.maximum(duration, dt_s)
    mult[rows, cols] = np.clip((t_ref_s / duration) ** alpha, 1.0, max_multiplier)
    return mult


# COAST-HG RP100 storm-tide hydrographs; only the shape around the peak is used, so the
# tide phase variant and the vertical datum do not matter.
COAST_HG_VARIABLE = "hydrograph_average_tide_signal"
# Per-RP product hydrographs (storm_tide_product.export_hydrographs): (stations, return_period, time).
GENERATOR_VARIABLE = "storm_tide_hydrograph"

# Stations within this distance (deg) of the tile bounds are loaded.
COAST_HG_BUFFER_DEG = 1.0

# Grid step (cells) on which each cell's nearest COAST-HG station is resolved; stations are
# ~10-50 km apart.
HYDROGRAPH_LOOKUP_COARSEN = 32


def nearest_station_grid(station_lonlat: np.ndarray, shape: tuple[int, int], transform, crs=None) -> np.ndarray:
    """Return the nearest station per cell on a HYDROGRAPH_LOOKUP_COARSEN grid (coarse array).

    `crs` is the grid's CRS when it is not EPSG:4326.
    """
    k = HYDROGRAPH_LOOKUP_COARSEN
    rr, cc = np.meshgrid(np.arange(0, shape[0], k) + k // 2, np.arange(0, shape[1], k) + k // 2, indexing="ij")
    xs, ys = rasterio.transform.xy(transform, rr.ravel(), cc.ravel())
    xs, ys = np.asarray(xs), np.asarray(ys)
    if crs is not None:
        xs, ys = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(xs, ys)
    tree = BallTree(np.radians(station_lonlat[:, ::-1]), metric="haversine")
    nearest = tree.query(np.radians(np.column_stack([ys, xs])), k=1)[1][:, 0]
    return nearest.reshape(rr.shape)


@njit(cache=True)
def _filled(u: float, x: np.ndarray, csum: np.ndarray) -> float:
    # sum(max(0, u - x)) for ascending x with cumulative sums csum.
    i = np.searchsorted(x, u)
    return i * u - csum[i - 1] if i > 0 else 0.0


@njit(cache=True)
def _fill_level(v: float, x: np.ndarray, csum: np.ndarray, held: np.ndarray) -> float:
    # Inverse of _filled; held[i] = _filled(x[i]).
    i = max(np.searchsorted(held, v, side="right"), 1)
    return (v + csum[i - 1]) / i


@njit(cache=True)
def _net_inflow(e: float, sea: np.ndarray, bed: np.ndarray, bed_csum: np.ndarray, start: np.ndarray) -> float:
    q = 0.0
    for g in range(sea.size):
        if sea[g] == -np.inf or sea[g] == e:  # no data: no flow
            continue
        a, b = start[g], start[g + 1]
        if sea[g] > e:
            q += _filled(sea[g], bed[a:b], bed_csum[a:b])
        else:
            q -= _filled(e, bed[a:b], bed_csum[a:b])
    return q


@njit(cache=True)
def _peak_storage(shape: np.ndarray, bed: np.ndarray, bed_csum: np.ndarray, start: np.ndarray, x: np.ndarray,
                  csum: np.ndarray, rate: float) -> float:
    # The largest storage (sum of water columns, m) over the hydrographs `shape` (stations, t).
    # Levels are relative to the storm peak: the sea at shape[g, t], the inside surface at e <= 0.
    # `bed` (station g: bed[start[g]:start[g + 1]]) and `x` are the negative water columns at the
    # resting peak level of the crossed cells and of the patch, ascending; `rate` turns a depth sum into a
    # step's storage.
    n = x.size
    held = np.empty(n)
    for i in range(n):
        held[i] = (i + 1) * x[i] - csum[i]
    full = _filled(0.0, x, csum)
    v = 0.0
    peak = 0.0
    for t in range(shape.shape[1]):
        sea = shape[:, t]
        e = min(_fill_level(v, x, csum, held), 0.0)
        q = _net_inflow(e, sea, bed, bed_csum, start)
        new = min(max(v + rate * q, 0.0), full)
        e_new = min(_fill_level(new, x, csum, held), 0.0)
        if q * _net_inflow(e_new, sea, bed, bed_csum, start) < 0.0:
            # The step stops at the level where in- and outflow balance (q falls with e).
            lo, hi = min(e, e_new), max(e, e_new)
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if _net_inflow(mid, sea, bed, bed_csum, start) > 0.0:
                    lo = mid
                else:
                    hi = mid
            new = min(_filled(hi, x, csum), full)
        v = new
        peak = max(peak, v)
        if peak >= full * (1.0 - 1e-9):
            return full
    return peak


@njit(cache=True)
def _steps_from(region: np.ndarray, starts: np.ndarray) -> np.ndarray:
    n_rows, n_cols = region.shape
    steps = np.full(region.shape, -1, dtype=np.int32)
    queue = np.empty(region.size, dtype=np.int64)
    head = 0
    tail = 0
    for r in range(n_rows):
        for c in range(n_cols):
            if starts[r, c] and region[r, c]:
                steps[r, c] = 0
                queue[tail] = r * n_cols + c
                tail += 1
    while head < tail:
        idx = queue[head]
        head += 1
        r, c = idx // n_cols, idx % n_cols
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                if rr < 0 or cc < 0 or rr >= n_rows or cc >= n_cols:
                    continue
                if region[rr, cc] and steps[rr, cc] < 0:
                    steps[rr, cc] = steps[r, c] + 1
                    queue[tail] = rr * n_cols + cc
                    tail += 1
    return steps


FILL_ORDERS = ("level", "distance")


@dataclass
class VolumeCap:
    """Correction C: cap each coast-connected flood patch at the most it can store in the storm.

    `station_lonlat` (n, 2), `series` (n, t) and `dt_s` are the hydrographs near the tile, as
    DurationCorrection's (only their shape relative to the peak is used; -inf: no data, no flow).
    `crs` is the solver grid's CRS when it is not EPSG:4326.
    """

    station_lonlat: np.ndarray
    series: np.ndarray
    dt_s: float
    velocity_m_s: float
    n_rings: int
    crs: object = None

    def budgets(self, level: np.ndarray, labels: np.ndarray, n: int, ground: np.ndarray, sources: np.ndarray,
                seed_level: np.ndarray, transform, cell_dx_m: float, cell_dy_m: float,
                ) -> tuple[np.ndarray, np.ndarray]:
        """Return each patch's storage budget (m³) and the ring that sets it (0: no entry cell).

        Water balance per patch, from dry at the hydrograph's start. The water inside is at rest:
        its surface is each cell's nearest source level (at least the model's `level`), lowered by
        one common amount, which for a given volume keeps it lowest at the coast and so lets
        most water in. Through each cell of a ring water
        enters where the sea is above that surface and leaves where it is below, at the constant
        velocity over the higher one's depth on the cell's own `ground` (land, lake or river) and a
        width of sqrt(dx dy) (flow direction unknown); the two levels never cross within a step.
        The budget is the largest storage reached. Ring k holds the patch
        cells k cells (chessboard) from a source; ring 1 are the entry cells. The sea at a ring
        cell has the hydrograph of its nearest station, peaking at its nearest source's level.
        Water has to cross every ring, so the budget is the smallest ring's.
        """
        area = cell_dx_m * cell_dy_m
        rate = self.velocity_m_s * float(np.sqrt(area)) * self.dt_s / area
        ring = ndimage.distance_transform_cdt(~sources, metric="chessboard")
        ir, ic = ndimage.distance_transform_edt(~sources, return_distances=False, return_indices=True)
        coarse = nearest_station_grid(self.station_lonlat, labels.shape, transform, self.crs)
        k = HYDROGRAPH_LOOKUP_COARSEN
        shapes = self.series - self.series.max(axis=1, keepdims=True)

        cells = np.flatnonzero(labels)
        cells = cells[np.argsort(labels.ravel()[cells], kind="stable")]
        cell_start = np.searchsorted(labels.ravel()[cells], np.arange(n + 2))
        rest_bed = (ground - np.maximum(level, seed_level[ir, ic])).ravel().astype(np.float64)
        rings = []
        for j in range(1, self.n_rings + 1):
            r, c = np.nonzero((labels > 0) & (ring == j))
            group = coarse[np.minimum(r // k, coarse.shape[0] - 1), np.minimum(c // k, coarse.shape[1] - 1)]
            bed = (ground[r, c] - seed_level[ir[r, c], ic[r, c]]).astype(np.float64)
            order = np.lexsort((bed, group, labels[r, c]))
            rings.append((group[order], bed[order], np.searchsorted(labels[r, c][order], np.arange(n + 2))))

        budget = np.zeros(n + 1)
        limiting = np.zeros(n + 1, dtype=np.int64)
        for lab in range(1, n + 1):
            if rings[0][2][lab] == rings[0][2][lab + 1]:
                continue
            x = np.sort(rest_bed[cells[cell_start[lab]:cell_start[lab + 1]]])
            csum = np.cumsum(x)
            budget[lab] = np.inf
            for j, (group, bed, start) in enumerate(rings, start=1):
                lo, hi = start[lab], start[lab + 1]
                if lo == hi:
                    continue
                stations, first = np.unique(group[lo:hi], return_index=True)
                bed_csum = np.concatenate([np.cumsum(part) for part in np.split(bed[lo:hi], first[1:])])
                stored = _peak_storage(shapes[stations], bed[lo:hi], bed_csum, np.append(first, hi - lo), x, csum,
                                       rate) * area
                if stored < budget[lab]:
                    budget[lab], limiting[lab] = stored, j
        return budget, limiting

    def apply(self, depth: np.ndarray, level: np.ndarray, ground: np.ndarray, sources: np.ndarray,
              seed_level: np.ndarray, transform, cell_dx_m: float, cell_dy_m: float,
              fill_order: str = "level") -> tuple[np.ndarray, list[dict]]:
        """Return the capped `depth` and one record per patch with entry cells.

        A patch is an 8-connected set of wet non-source cells; `level` is the model's water
        level and `ground` the real ground (m) of land, lake and river cells. A patch's storm
        volume is sum(max(0, level - ground)) * cell area. Where it exceeds the budget
        (`budgets`), cells are kept in fill order until the budget is spent: "level" (highest
        model level first, i.e. least attenuated) or "distance" (fewest 8-connected steps from an
        entry cell through the patch, for level fields without attenuation). Kept cells no longer
        connected to an entry cell dry too.
        """
        if fill_order not in FILL_ORDERS:
            raise ValueError(f"VolumeCap.apply: fill_order {fill_order!r} not in {FILL_ORDERS}")
        out = depth.copy()
        cell_area = cell_dx_m * cell_dy_m
        patch = (depth > 0) & ~sources
        labels, n = ndimage.label(patch, structure=_STRUCTURE_8)
        if n == 0:
            return out, []
        budget, limiting = self.budgets(level, labels, n, ground, sources, seed_level, transform, cell_dx_m,
                                        cell_dy_m)
        storm = np.where(patch, np.clip(level - ground, 0.0, None), 0.0) * cell_area
        entry = patch & ndimage.binary_dilation(sources, structure=_STRUCTURE_8)
        steps = _steps_from(patch, entry) if fill_order == "distance" else None
        records = []
        for lab, slc in enumerate(ndimage.find_objects(labels), start=1):
            if slc is None or limiting[lab] == 0:
                continue
            comp = labels[slc] == lab
            v_model = float(storm[slc][comp].sum())
            rec = {"patch": lab, "n_cells": int(comp.sum()), "budget_m3": float(budget[lab]), "model_m3": v_model,
                   "limiting_ring": int(limiting[lab]), "capped": False, "kept_m3": v_model}
            if budget[lab] < v_model * (1.0 - 1e-6):  # the two volume sums round differently
                idx = np.flatnonzero(comp)
                lv = level[slc].ravel()[idx]
                if steps is None:
                    order = idx[np.argsort(-lv, kind="stable")]
                else:
                    order = idx[np.lexsort((-lv, steps[slc].ravel()[idx]))]
                n_keep = int(np.searchsorted(np.cumsum(storm[slc].ravel()[order]), budget[lab], side="right"))
                kept = np.zeros(comp.shape, dtype=bool)
                kept.ravel()[order[:n_keep]] = True
                kept_labels, _ = ndimage.label(kept, structure=_STRUCTURE_8)
                connected = np.unique(kept_labels[kept & entry[slc]])
                kept &= np.isin(kept_labels, connected[connected > 0])
                out[slc][comp & ~kept] = 0.0
                rec.update(capped=True, kept_m3=float(storm[slc][kept].sum()), n_cells_kept=int(kept.sum()))
            records.append(rec)
        return out, records


@dataclass
class DurationCorrection:
    """Correction B: friction x (t_ref / T)^alpha, T from the local storm-tide hydrograph.

    `station_lonlat` (n, 2) and `series` (n, t) are the hydrographs near the tile (m, any
    datum), `dt_s` their time step. `crs` is the solver grid's CRS when it is not EPSG:4326.
    """

    station_lonlat: np.ndarray
    series: np.ndarray
    dt_s: float
    t_ref_s: float
    alpha: float
    max_multiplier: float = 10.0
    crs: object = None

    def station_index(self, shape: tuple[int, int], transform) -> np.ndarray:
        """Return the nearest station per cell on a HYDROGRAPH_LOOKUP_COARSEN grid (coarse array)."""
        return nearest_station_grid(self.station_lonlat, shape, transform, self.crs)

    def multiplier(self, depth: np.ndarray, dem: np.ndarray, sources: np.ndarray, transform) -> np.ndarray:
        """Return the friction multiplier for a first-solve `depth` (`dem` effective, m)."""
        wet = depth > 0
        mult = np.ones(depth.shape, dtype=np.float32)
        if not wet.any():
            return mult
        # Spill levels only matter on the wet cells; crop to their bounding box (plus sources
        # inside it) to keep the priority flood small on large tiles.
        rows, cols = np.nonzero(wet)
        win = (slice(max(rows.min() - 1, 0), rows.max() + 2), slice(max(cols.min() - 1, 0), cols.max() + 2))
        fill = np.full(depth.shape, np.inf)
        fill[win] = spill_level(dem[win], sources[win])
        coarse = self.station_index(depth.shape, transform)

        def hydrograph_for_cells(r, c):
            k = HYDROGRAPH_LOOKUP_COARSEN
            return self.series, coarse[np.minimum(r // k, coarse.shape[0] - 1), np.minimum(c // k, coarse.shape[1] - 1)]

        return duration_friction_multiplier(depth, dem, fill, hydrograph_for_cells, self.dt_s, self.t_ref_s,
                                            self.alpha, self.max_multiplier)


def load_coast_hg(
    nc_path: str | Path,
    bounds_lonlat: tuple[float, float, float, float],
    buffer_deg: float = COAST_HG_BUFFER_DEG,
    return_period: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (station lonlat, series (n, t) m, dt s) of hydrograph stations near `bounds_lonlat`.

    `bounds_lonlat` = (lon_min, lat_min, lon_max, lat_max). Falls back to the nearest station
    when none lies within the buffer (tiles far from any GTSM output point). Reads COAST-HG, or
    a generator file (GENERATOR_VARIABLE) sliced at `return_period`; its samples outside a
    station's window are NaN and become -inf, which time_within_peak never counts.
    """
    with xr.open_dataset(nc_path) as ds:
        lon = ds["station_x_coordinate"].values.astype(np.float64)
        lat = ds["station_y_coordinate"].values.astype(np.float64)
        lon_min, lat_min, lon_max, lat_max = bounds_lonlat
        sel = np.nonzero((lon >= lon_min - buffer_deg) & (lon <= lon_max + buffer_deg)
                         & (lat >= lat_min - buffer_deg) & (lat <= lat_max + buffer_deg))[0]
        if sel.size == 0:
            centre = np.radians([[(lat_min + lat_max) / 2, (lon_min + lon_max) / 2]])
            sel = BallTree(np.radians(np.column_stack([lat, lon])), metric="haversine").query(centre, k=1)[1][0]
        if GENERATOR_VARIABLE in ds:
            if return_period is None:
                raise ValueError(f"{nc_path} holds per-RP hydrographs; a return period is required")
            series = ds[GENERATOR_VARIABLE].sel(return_period=return_period).isel(stations=sel).values
            series = np.where(np.isnan(series), -np.inf, series.astype(np.float64))
        else:
            series = ds[COAST_HG_VARIABLE].isel(stations=sel).values.astype(np.float64)
        dt_s = float(np.median(np.diff(ds["time"].values)) / np.timedelta64(1, "s"))
    keep = np.isfinite(series).any(axis=1) & ~np.isnan(series).any(axis=1)
    return np.column_stack([lon[sel], lat[sel]])[keep], series[keep], dt_s
