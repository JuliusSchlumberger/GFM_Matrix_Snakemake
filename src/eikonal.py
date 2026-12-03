"""Eikonal flood propagation by fast marching in which dry cells do not pass water on.

`solve_eikonal` solves |grad t| = f, t = -water level (m) and f the friction (attenuation, m of
water level per m of path), on cell centres, like ground and friction. Cells are accepted in
order of increasing t (highest level first; Sethian 1996 fast marching with a binary heap); an
accepted cell is wet when its level exceeds its ground (seed cells always are) and only wet
cells feed their four neighbours, through a first-order Godunov update with the destination
cell's friction. Water therefore stops at the first dry cell of every path: the wet-only
propagation of Kasmalkar et al. (2024) "Flow-Tub" with least-cost (eikonal) instead of
step-count ordering, in one pass over the grid.
"""

from __future__ import annotations

import numpy as np
from numba import njit

# t of a cell no water reaches (water level -99 m): below any real ground, so never flooded.
UNREACHED_T = 99.0

_FAR, _QUEUED, _WET, _DRY = 0, 1, 2, 3


@njit(cache=True)
def _update(t_a: float, t_b: float, v: float, r2: float, one_plus_r2: float, inv_r: float) -> float:
    # Godunov update of (t - t_a)^2 + r^2 (t - t_b)^2 = v^2 with t_a the row (dy) neighbour,
    # t_b the column (dx) neighbour, v = f dy and r = dy / dx; the one-sided fallback when
    # the two-sided root is not causal. The discriminant is written as (1 + r^2) v^2 -
    # r^2 (t_a - t_b)^2 to avoid float32 cancellation between large squares.
    fallback = min(t_a + v, t_b + v * inv_r)
    d = t_a - t_b
    disc = one_plus_r2 * v * v - r2 * d * d
    if disc >= 0:
        cand = (t_a + r2 * t_b + np.sqrt(disc)) / one_plus_r2
        if cand > max(t_a, t_b):
            return min(cand, fallback)
    return fallback


def _anisotropy(cell_dx_m: float, cell_dy_m: float, dtype) -> tuple[float, float, float]:
    # (r^2, 1 + r^2, 1/r) for r = dy/dx, in `dtype`.
    r = cell_dy_m / cell_dx_m
    return dtype.type(r * r), dtype.type(1.0 + r * r), dtype.type(1.0 / r)


@njit(cache=True)
def _push(keys, idx, size, key, item):
    if size == keys.size:
        grown_keys = np.empty(2 * keys.size, keys.dtype)
        grown_keys[:size] = keys
        grown_idx = np.empty(2 * keys.size, idx.dtype)
        grown_idx[:size] = idx
        keys, idx = grown_keys, grown_idx
    p = size
    while p > 0:
        q = (p - 1) >> 1
        if keys[q] <= key:
            break
        keys[p], idx[p] = keys[q], idx[q]
        p = q
    keys[p], idx[p] = key, item
    return keys, idx, size + 1


@njit(cache=True)
def _pop(keys, idx, size):
    top_key, top_item = keys[0], idx[0]
    size -= 1
    key, item = keys[size], idx[size]
    p = 0
    while True:
        c = 2 * p + 1
        if c >= size:
            break
        if c + 1 < size and keys[c + 1] < keys[c]:
            c += 1
        if keys[c] >= key:
            break
        keys[p], idx[p] = keys[c], idx[c]
        p = c
    keys[p], idx[p] = key, item
    return top_key, top_item, size


@njit(cache=True)
def _march(t, state, step, ground, seed, rows, cols, r2, one_plus_r2, inv_r):
    m, n = t.shape
    inf = np.float32(np.inf)
    keys = np.empty(max(1024, 2 * rows.size), np.float32)
    idx = np.empty(keys.size, np.int64)
    size = 0
    for q in range(rows.size):
        keys, idx, size = _push(keys, idx, size, t[rows[q], cols[q]], rows[q] * n + cols[q])
        state[rows[q], cols[q]] = _QUEUED
    n_wet = 0
    while size:
        key, item, size = _pop(keys, idx, size)
        i, j = item // n, item % n
        # Lazy deletion: a cell is pushed again on every improvement; only its best entry counts.
        if state[i, j] >= _WET or key > t[i, j]:
            continue
        if seed[i, j] or -key > ground[i, j]:
            state[i, j] = _WET
            n_wet += 1
        else:
            state[i, j] = _DRY
            continue
        for s in range(4):
            a = i + (1 if s == 0 else -1 if s == 1 else 0)
            b = j + (1 if s == 2 else -1 if s == 3 else 0)
            if a < 0 or a >= m or b < 0 or b >= n or state[a, b] >= _WET:
                continue
            t_row = inf  # neighbours along the column, dy apart
            if a > 0 and state[a - 1, b] == _WET:
                t_row = t[a - 1, b]
            if a < m - 1 and state[a + 1, b] == _WET and t[a + 1, b] < t_row:
                t_row = t[a + 1, b]
            t_col = inf  # neighbours along the row, dx apart
            if b > 0 and state[a, b - 1] == _WET:
                t_col = t[a, b - 1]
            if b < n - 1 and state[a, b + 1] == _WET and t[a, b + 1] < t_col:
                t_col = t[a, b + 1]
            candidate = np.float32(_update(t_row, t_col, step[a, b], r2, one_plus_r2, inv_r))
            if candidate < t[a, b]:
                t[a, b] = candidate
                state[a, b] = _QUEUED
                keys, idx, size = _push(keys, idx, size, candidate, a * n + b)
    return n_wet


def solve_eikonal(
    friction: np.ndarray, ground_m: np.ndarray, seed_rows: np.ndarray, seed_cols: np.ndarray,
    seed_levels_m: np.ndarray, *, cell_dx_m: float, cell_dy_m: float,
) -> tuple[np.ndarray, int]:
    """Return the water level (m; -UNREACHED_T where not reached) and the number of wet cells.

    `friction` is the attenuation (m of water level per m of path) on cells of cell_dx_m (along
    a row) by cell_dy_m (along a column). Water stops at a cell whose level does not exceed
    `ground_m`; the level of a dry cell is the one water arrives with, it does not spread on.
    Where several seeds share a cell the highest level counts.
    """
    m, n = friction.shape
    t = np.full((m, n), np.float32(UNREACHED_T), np.float32)
    np.minimum.at(t, (seed_rows, seed_cols), (-np.asarray(seed_levels_m)).astype(np.float32))
    seed = np.zeros((m, n), np.bool_)
    seed[seed_rows, seed_cols] = True
    step = (friction * np.float32(cell_dy_m)).astype(np.float32)
    n_wet = _march(t, np.zeros((m, n), np.int8), step, ground_m.astype(np.float32, copy=False), seed,
                   np.asarray(seed_rows, np.int64), np.asarray(seed_cols, np.int64),
                   *_anisotropy(cell_dx_m, cell_dy_m, step.dtype))
    np.negative(t, out=t)
    return t, int(n_wet)
