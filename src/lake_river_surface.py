"""Ground of lake and river cells for the flood models; entry point `lake_river_surface`.

The eikonal's water surface (rule compute_lake_river_surface, `eikonal_runner.compute_tile_lake_river_surface`)
and SFINCS's bed (sfincs_tiles/build_elevation.py) take it. No project imports: the
hydromt-sfincs-dev env imports this module too.
"""

from __future__ import annotations

import heapq
import math

import numpy as np
from numba import njit
from rasterio.fill import fillnodata
from scipy.ndimage import binary_dilation, label, maximum_filter, minimum_filter
from scipy.ndimage import minimum as ndimage_minimum

# DeltaDTM mask codes: a tile's mask.tif and inputs/DeltaDTM_masks/deltadtm_mask.vrt.
LAND_CODE = 0
OCEAN_CODE = 1
LAKE_CODE = 2
RIVER_CODE = 3
MASK_NODATA_CODE = 255  # outside DeltaDTM coverage

LAKE_RIVER_SURFACES = ("msl", "filled", "carved", "monotone")
# simulation.flooding.lake_river_surface: these keys are `lake_river_surface`'s keyword arguments.
SURFACE_SETTINGS = ("method", "bank_search_px", "smooth_window_m", "mouth_efold_m")
SURFACE_TAG_PREFIX = "LAKE_RIVER_SURFACE_"

_STRUCTURE_8 = np.ones((3, 3), dtype=bool)


def lake_river_cells(mask: np.ndarray) -> np.ndarray:
    """Mark the lake and river cells of a mask (codes 2 and 3)."""
    return (mask == LAKE_CODE) | (mask == RIVER_CODE)


def surface_tags(settings: dict) -> dict[str, str]:
    """Return the raster tags recording `settings` (simulation.flooding.lake_river_surface)."""
    unknown = sorted(set(settings) - set(SURFACE_SETTINGS))
    if unknown:
        raise ValueError(f"simulation.flooding.lake_river_surface: unknown key(s) {unknown}, expected {SURFACE_SETTINGS}")
    return {f"{SURFACE_TAG_PREFIX}{key.upper()}": (str(settings[key]) if key == "method" else repr(float(settings[key])))
            for key in SURFACE_SETTINGS}


def lake_river_surface(
    dem_m: np.ndarray, mask: np.ndarray, msl_m: np.ndarray, cell_dx_m: float, cell_dy_m: float, *,
    method: str, bank_search_px: int, smooth_window_m: float, mouth_efold_m: float,
    entry_m: np.ndarray | None = None, entry_sea_distance_m: np.ndarray | None = None,
    same_hop_entry_m: np.ndarray | None = None, same_hop_entry_sea_distance_m: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return the ground (m, DEM datum) of lake and river cells, their distance from the sea (m), diagnostics.

    Both NaN off lakes/rivers, the distance also where they do not connect to the sea.
    Never below the local MSL `msl_m`; `dem_m` is read on land cells only (NaN = no data).
    msl: flat at the local MSL.
    filled: land elevation interpolated into the water up to `bank_search_px` cells (water beyond
    it flat at the lowest interpolated level on its lake/river rim), then the minimum over a
    `smooth_window_m` square, so no bank peak blocks propagation.
    carved and monotone change the filled surface of lakes and rivers connected to the sea: 8-connected
    to a cell touching ocean, or to an entry, an outermost cell of the grid where `entry_m` (the
    sea-connected surface of the lower partner tiles across that side, `entry_sea_distance_m` its
    distance from the sea; `rasters.read_lake_river_entry`) is finite: there a channel crosses into
    the tile from theirs. `same_hop_entry_m` and `same_hop_entry_sea_distance_m` are the same from
    partner tiles of equal hop; they are entries only of lakes and rivers that neither the sea nor
    `entry_m` reaches.
    Upstream is farther from those cells along the channel (shortest path in metres).
    carved: the minimum over everything upstream. monotone: the least-squares fit that never falls
    going upstream (isotonic regression on the shortest-path tree). Both then pull each channel's
    root, a mouth or an entry, to its anchor, the local MSL or the partner's surface, by an offset
    decaying upstream with e-folding length `mouth_efold_m`; a channel never falls below its entry's
    anchor, so an entry equals the partner's surface. Other lakes and rivers keep the filled surface.
    """
    if method not in LAKE_RIVER_SURFACES:
        raise ValueError(f"lake/river surface method {method!r} not in {LAKE_RIVER_SURFACES}")
    if (entry_m is None) != (entry_sea_distance_m is None):
        raise ValueError("lake_river_surface: pass entry_m and entry_sea_distance_m together")
    if (same_hop_entry_m is None) != (same_hop_entry_sea_distance_m is None):
        raise ValueError("lake_river_surface: pass same_hop_entry_m and same_hop_entry_sea_distance_m together")
    lake_river = lake_river_cells(mask)
    info = {"n_lake_river_cells": int(lake_river.sum())}
    sea_distance = np.full(mask.shape, np.nan, dtype=np.float32)
    if method == "msl" or not lake_river.any():
        surface = np.where(lake_river, msl_m, np.nan)
        return surface, sea_distance, {**info, "n_lake_river_at_msl": info["n_lake_river_cells"]}

    filled = _bank_filled(dem_m, mask == LAND_CODE, lake_river, cell_dx_m, cell_dy_m, bank_search_px,
                          smooth_window_m)
    surface = np.fmax(np.where(lake_river, filled, np.nan), msl_m)  # fmax: water with no rim -> MSL
    if method in ("carved", "monotone"):
        entry = None if entry_m is None else (entry_m, entry_sea_distance_m)
        same_hop_entry = None if same_hop_entry_m is None else (same_hop_entry_m, same_hop_entry_sea_distance_m)
        surface, sea_distance, channel_info = _from_sea(surface, msl_m, lake_river, mask == OCEAN_CODE, entry,
                                                        same_hop_entry, cell_dx_m, cell_dy_m, mouth_efold_m, method)
        info.update(channel_info)
    surface[~lake_river] = np.nan
    info["n_lake_river_at_msl"] = int((surface[lake_river] <= msl_m[lake_river]).sum())
    return surface, sea_distance, info


def water_surface(msl_m: np.ndarray, mask: np.ndarray, lake_river_m: np.ndarray) -> np.ndarray:
    """Return the ground (m) of non-land cells, float32: `lake_river_m` on lakes/rivers, else `msl_m`.

    Raises ValueError where a lake/river cell has no surface: it was computed on another mask.
    """
    if lake_river_m.shape != mask.shape or msl_m.shape != mask.shape:
        raise ValueError(f"water_surface: grids differ (mask {mask.shape}, lake/river surface "
                         f"{lake_river_m.shape}, local MSL {msl_m.shape})")
    lake_river = lake_river_cells(mask)
    n_missing = int((lake_river & ~np.isfinite(lake_river_m)).sum())
    if n_missing:
        raise ValueError(f"water_surface: {n_missing} lake/river cell(s) without a surface - it was computed on "
                         "another mask; recompute lake_river_surface.tif")
    return np.where(lake_river, lake_river_m, msl_m).astype(np.float32)


def _bank_filled(dem_m, land, lake_river, cell_dx_m, cell_dy_m, bank_search_px, smooth_window_m) -> np.ndarray:
    # extract_dem.py flat-fills lake/river to 0.0 m: no real DeltaDTM data there
    fill_source = np.where(land, dem_m, np.nan).astype(np.float32)
    valid_mask = (~np.isnan(fill_source)).astype(np.uint8)
    interpolated = fillnodata(fill_source, mask=valid_mask, max_search_distance=bank_search_px)
    _level_unreached_water(interpolated, lake_river)
    win_px = max(1, round(smooth_window_m / max(min(cell_dx_m, cell_dy_m), 1e-6)))
    return minimum_filter(interpolated, size=win_px)


def _level_unreached_water(interpolated: np.ndarray, lake_river: np.ndarray) -> None:
    # Wide lakes/estuaries beyond the interpolation's reach: each unreached area flat at the lowest
    # interpolated value on its lake/river rim (a lake is flat at about its lowest shore), not at the
    # MSL fallback and not raised into a mound. In place; areas without such a rim stay NaN.
    unreached = lake_river & np.isnan(interpolated)
    if not unreached.any():
        return
    labels, n = label(unreached, structure=_STRUCTURE_8)
    rim = lake_river & ~unreached & binary_dilation(unreached, structure=_STRUCTURE_8)
    rim_labels = np.where(rim, maximum_filter(labels, size=3), 0)
    has_rim = np.bincount(rim_labels.ravel(), minlength=n + 1)[1:] > 0
    level = np.asarray(ndimage_minimum(interpolated, labels=rim_labels, index=np.arange(1, n + 1)), dtype=np.float64)
    level[~has_rim] = np.nan
    interpolated[unreached] = level[labels[unreached] - 1]


def _from_sea(surface, msl_m, lake_river, ocean, entry, same_hop_entry, cell_dx_m, cell_dy_m, efold_m,
              method) -> tuple[np.ndarray, np.ndarray, dict]:
    if lake_river.size >= np.iinfo(np.int32).max:
        raise ValueError(f"lake/river surface: {lake_river.size} cells exceed the int32 channel tree")
    seeds = lake_river & binary_dilation(ocean, structure=_STRUCTURE_8)
    edge = np.ones(lake_river.shape, dtype=bool)
    edge[1:-1, 1:-1] = False
    edge &= lake_river
    entered = None
    if entry is not None:
        entered = edge & np.isfinite(entry[0]) & np.isfinite(entry[1])
        seeds |= entered
    info = {"n_lake_river_entry_cells": 0 if entered is None else int(entered.sum())}
    if same_hop_entry is not None:
        side = edge & np.isfinite(same_hop_entry[0]) & np.isfinite(same_hop_entry[1])
        if side.any():
            # A channel already linked to the sea keeps its own root: rooting it at a same-hop partner
            # too would floor it at that partner's level.
            side &= ~_seeded_pieces(lake_river, seeds)
        info["n_lake_river_same_hop_entry_cells"] = int(side.sum())
        if side.any():
            lower = (np.nan, np.nan) if entry is None else entry
            entry = (np.where(side, same_hop_entry[0], lower[0]), np.where(side, same_hop_entry[1], lower[1]))
            entered = side if entered is None else entered | side
            seeds |= side
    rows, cols = np.nonzero(seeds)
    dist, parent = _sea_tree(lake_river, rows.astype(np.int64), cols.astype(np.int64),
                             np.float32(cell_dx_m), np.float32(cell_dy_m))
    reached = np.flatnonzero(np.isfinite(dist))
    sea_distance = np.full(surface.shape, np.nan, dtype=np.float32)
    if reached.size == 0:
        return surface, sea_distance, {**info, "n_lake_river_sea_connected": 0, "n_lake_river_lowered": 0,
                                       "lake_river_lowered_max_m": 0.0}
    dist_m = dist.ravel()[reached].astype(np.float64)
    upstream_first = np.argsort(-dist_m, kind="stable")
    before = surface.ravel()[reached].astype(np.float64)
    if method == "carved":
        z = _carve_upstream(surface, dist, reached[upstream_first]).ravel()[reached].astype(np.float64)
    del dist
    parent_flat = parent.ravel()[reached]
    del parent
    # Tree in the reached cells' own index; parents are strictly nearer the sea.
    tree_parent = np.where(parent_flat >= 0, np.searchsorted(reached, parent_flat), -1).astype(np.int64)
    del parent_flat
    if method == "monotone":
        z = _tree_isotonic(before, upstream_first, tree_parent)
    root = _roots(upstream_first[::-1].copy(), tree_parent)
    msl = np.asarray(msl_m).ravel()[reached].astype(np.float64)
    anchor = msl.copy()
    distance_at_root = np.zeros(reached.size)
    # Local MSL varies: a fitted value can sit below the local MSL here, which would make the mouth
    # offset negative and raise the channel.
    np.fmax(z, msl, out=z)
    if entered is not None:
        is_entry = entered.ravel()[reached]
        anchor[is_entry] = entry[0].ravel()[reached][is_entry]
        distance_at_root[is_entry] = entry[1].ravel()[reached][is_entry]
        # Floored at the entry's anchor too, so its offset only ever lowers the channel.
        from_entry = is_entry[root]
        z[from_entry] = np.fmax(z[from_entry], anchor[root][from_entry])
    z = np.fmax(z - (z[root] - anchor[root]) * np.exp(-dist_m / efold_m), msl)
    out = surface.copy()
    out.ravel()[reached] = z
    sea_distance.ravel()[reached] = dist_m + distance_at_root[root]
    change = z - before
    info.update({"n_lake_river_sea_connected": int(reached.size),
                 "n_lake_river_lowered": int((change < -0.01).sum()),
                 "lake_river_lowered_max_m": float(max(0.0, -change.min()))})
    if method == "monotone":
        info.update({"n_lake_river_raised": int((change > 0.01).sum()),
                     "lake_river_raised_max_m": float(max(0.0, change.max()))})
    return out, sea_distance, info


def _seeded_pieces(lake_river, seeds) -> np.ndarray:
    # The lake/river cells 8-connected (as in the channel tree) to a seed.
    labels, n = label(lake_river, structure=_STRUCTURE_8)
    seeded = np.zeros(n + 1, dtype=bool)
    seeded[labels[seeds]] = True
    return seeded[labels]


@njit(cache=True)
def _sea_tree(channel, seed_rows, seed_cols, px_w, px_h):
    # Dijkstra over 8-connected channel cells from the seeds: (distance m, parent flat index; -1 at
    # seeds and unreached cells). Ties keep the first path found.
    h, w = channel.shape
    dist = np.full((h, w), np.inf, dtype=np.float32)
    parent = np.full((h, w), -1, dtype=np.int32)
    diag = np.float32(math.sqrt(px_w * px_w + px_h * px_h))
    heap = [(np.float32(0.0), np.int64(0))]
    heap.pop()
    for k in range(seed_rows.size):
        r, c = seed_rows[k], seed_cols[k]
        dist[r, c] = 0.0
        heapq.heappush(heap, (np.float32(0.0), np.int64(r * w + c)))
    while len(heap) > 0:
        d, flat = heapq.heappop(heap)
        r = flat // w
        c = flat - r * w
        if d > dist[r, c]:
            continue
        for dr in range(-1, 2):
            for dc in range(-1, 2):
                rr, cc = r + dr, c + dc
                if (dr == 0 and dc == 0) or rr < 0 or rr >= h or cc < 0 or cc >= w or not channel[rr, cc]:
                    continue
                step = diag if (dr != 0 and dc != 0) else (px_h if dr != 0 else px_w)
                nd = np.float32(d + step)
                if nd < dist[rr, cc]:
                    dist[rr, cc] = nd
                    parent[rr, cc] = flat
                    heapq.heappush(heap, (nd, np.int64(rr * w + cc)))
    return dist, parent


@njit(cache=True)
def _roots(downstream_first, parent):
    root = np.arange(parent.size)
    for k in range(downstream_first.size):
        i = downstream_first[k]
        if parent[i] >= 0:
            root[i] = root[parent[i]]
    return root


@njit(cache=True)
def _carve_upstream(surface, dist, order):
    # `order`: reached cells (flat) by descending distance, so every upstream neighbour (any
    # 8-neighbour farther from the sea, not only tree children) is final when read.
    h, w = surface.shape
    out = surface.copy()
    for k in range(order.size):
        flat = order[k]
        r = flat // w
        c = flat - r * w
        d0 = dist[r, c]
        v = out[r, c]
        for dr in range(-1, 2):
            for dc in range(-1, 2):
                rr, cc = r + dr, c + dc
                if (dr == 0 and dc == 0) or rr < 0 or rr >= h or cc < 0 or cc >= w:
                    continue
                du = dist[rr, cc]
                if np.isfinite(du) and du > d0 and out[rr, cc] < v:
                    v = out[rr, cc]
        out[r, c] = v
    return out


@njit(cache=True)
def _meld(a, b, key, left, right, rank, stack):
    # Leftist min-heaps of blocks keyed by block mean; returns the merged heap's root.
    top = 0
    while a != -1 and b != -1:
        if key[b] < key[a]:
            a, b = b, a
        stack[top] = a
        top += 1
        a = right[a]
    rest = a if a != -1 else b
    while top > 0:
        top -= 1
        node = stack[top]
        right[node] = rest
        rank_left = rank[left[node]] if left[node] != -1 else 0
        rank_right = rank[right[node]] if right[node] != -1 else 0
        if rank_left < rank_right:
            left[node], right[node] = right[node], left[node]
            rank_right = rank_left
        rank[node] = rank_right + 1
        rest = node
    return rest


@njit(cache=True)
def _tree_isotonic(f, upstream_first, parent):
    # Least squares z >= z[parent], equal weights: blocks form from the heads towards the sea; a
    # cell's block absorbs its lowest-mean child block while that mean is below its own.
    n = f.size
    total = f.copy()
    count = np.ones(n, dtype=np.int64)
    key = np.zeros(n)
    left = np.full(n, -1, dtype=np.int64)
    right = np.full(n, -1, dtype=np.int64)
    rank = np.zeros(n, dtype=np.int64)
    children = np.full(n, -1, dtype=np.int64)
    owner = np.arange(n)
    stack = np.empty(128, dtype=np.int64)  # leftist right spines: <= 2 log2(n) nodes
    for k in range(upstream_first.size):
        v = upstream_first[k]
        block_sum = total[v]
        block_count = count[v]
        h = children[v]
        while h != -1 and key[h] < block_sum / block_count:
            rest = _meld(left[h], right[h], key, left, right, rank, stack)
            block_sum += total[h]
            block_count += count[h]
            owner[h] = v
            h = _meld(rest, children[h], key, left, right, rank, stack)
        children[v] = h
        total[v] = block_sum
        count[v] = block_count
        key[v] = block_sum / block_count
        left[v] = -1
        right[v] = -1
        rank[v] = 1
        p = parent[v]
        if p >= 0:
            children[p] = _meld(children[p], v, key, left, right, rank, stack)
    z = np.empty(n)
    for i in range(n):
        r = i
        while owner[r] != r:
            r = owner[r]
        j = i
        while owner[j] != r:
            nxt = owner[j]
            owner[j] = r
            j = nxt
        z[i] = total[r] / count[r]
    return z
