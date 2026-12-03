"""Test eikonal.py: metric distance on rectangular cells, the update, dry cells stopping water."""

import sys
from pathlib import Path

import numpy as np
from affine import Affine

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from eikonal import UNREACHED_T, _anisotropy, _update, solve_eikonal  # noqa: E402
from flood_model import flood_depth_dense  # noqa: E402

ALWAYS_WET = -1e6  # ground (m) no water level falls to


def _point_source_level(cell_dx_m: float, cell_dy_m: float, m: int = 81, n: int = 81) -> np.ndarray:
    friction = np.full((m, n), 0.001, np.float32)
    level, _ = solve_eikonal(friction, np.full((m, n), ALWAYS_WET), np.array([m // 2]), np.array([n // 2]),
                             np.array([0.0]), cell_dx_m=cell_dx_m, cell_dy_m=cell_dy_m)
    return level


def test_uniform_cost_follows_metric_distance_on_narrow_cells() -> None:
    dx, dy = 15.0, 30.0  # cells at 60 deg latitude: half as wide as tall
    drop = -_point_source_level(dx, dy)
    c = 40
    assert np.isclose(drop[c, c + 20], 0.001 * 20 * dx, rtol=1e-5)
    assert np.isclose(drop[c + 20, c], 0.001 * 20 * dy, rtol=1e-5)
    # off-axis: the first-order scheme overestimates the Euclidean distance by a few %
    for di, dj in ((20, 20), (10, 30), (30, 10)):
        exact = 0.001 * np.hypot(di * dy, dj * dx)
        assert exact * (1 - 1e-5) <= drop[c + di, c + dj] <= 1.08 * exact, (di, dj, drop[c + di, c + dj], exact)


def test_level_drops_by_friction_times_distance_on_anisotropic_cells():
    friction = np.full((60, 80), 0.001, np.float32)
    level, _ = solve_eikonal(friction, np.full(friction.shape, -10.0), np.array([30]), np.array([0]),
                             np.array([2.0]), cell_dx_m=15.0, cell_dy_m=30.0)
    assert np.isclose(level[30, 40], 2.0 - 0.001 * 40 * 15.0, atol=1e-4)
    assert np.isclose(level[50, 0], 2.0 - 0.001 * 20 * 30.0, atol=1e-4)


def test_square_cells_give_the_classic_two_sided_update() -> None:
    r2, one_plus_r2, inv_r = _anisotropy(30.0, 30.0, np.dtype(np.float64))
    t_a, t_b, v = 1.0, 1.2, 0.5
    classic = (t_a + t_b + np.sqrt(2 * v * v - (t_a - t_b) ** 2)) / 2
    assert np.isclose(_update(t_a, t_b, v, r2, one_plus_r2, inv_r), classic, rtol=1e-12)
    assert _update(1.0, 5.0, 0.5, r2, one_plus_r2, inv_r) == 1.5  # one-sided when the other is far


def test_update_is_accurate_in_float32_near_cancellation() -> None:
    args32 = (np.float32(-3.5), np.float32(-3.5), np.float32(0.001), *_anisotropy(15.0, 30.0, np.dtype(np.float32)))
    args64 = (-3.5, -3.5, 0.001, *_anisotropy(15.0, 30.0, np.dtype(np.float64)))
    r32, r64 = float(_update(*args32)), float(_update(*args64))
    assert abs(r32 - r64) / abs(r64) < 1e-6


def test_unreached_cells_get_the_never_flooded_sentinel_not_sea_level() -> None:
    """Unreached cells keep water level -99 m; 0 m would flood any cell below sea level."""
    ground = np.full((5, 12), -5.0, np.float32)
    ground[:, 6] = 5.0
    level, _ = solve_eikonal(np.full(ground.shape, 0.01, np.float32), ground, np.array([0]), np.array([0]),
                             np.array([1.0]), cell_dx_m=1.0, cell_dy_m=1.0)
    assert np.all(level[:, 7:] == -UNREACHED_T)


def test_ridge_above_the_level_stops_water_and_a_gap_lets_it_through():
    ground = np.zeros((40, 40), np.float32)
    ground[:, 20] = 5.0
    friction = np.full(ground.shape, 0.0001, np.float32)
    rows, cols, levels = np.arange(40), np.zeros(40, int), np.full(40, 1.0)
    level, n_wet = solve_eikonal(friction, ground, rows, cols, levels, cell_dx_m=30.0, cell_dy_m=30.0)
    assert (level[:, 21:] < -90).all() and (level[:, :20] > 0.9).all()
    assert n_wet == 40 * 20
    ground[10, 20] = 0.0
    level, _ = solve_eikonal(friction, ground, rows, cols, levels, cell_dx_m=30.0, cell_dy_m=30.0)
    assert (level[:, 21:] > 0.5).all()


def test_cells_touching_only_at_corners_do_not_pass_water():
    ground = np.zeros((40, 40), np.float32)
    ground[np.arange(40), 39 - np.arange(40)] = 5.0
    level, _ = solve_eikonal(np.full(ground.shape, 0.0001, np.float32), ground, np.array([0]),
                             np.array([0]), np.array([1.0]), cell_dx_m=30.0, cell_dy_m=30.0)
    assert level[39, 39] < -90 and level[0, 1] > 0.9


def test_cheap_path_over_a_dry_hill_carries_no_water():
    """A zero-cost route through terrain above the level must not flood the basin behind it."""
    ground = np.full((20, 30), 0.0, np.float32)
    ground[:, 10] = 3.0
    friction = np.full(ground.shape, 0.01, np.float32)
    friction[:, 10] = 1e-6
    level, _ = solve_eikonal(friction, ground, np.arange(20), np.zeros(20, int), np.full(20, 1.0),
                             cell_dx_m=1.0, cell_dy_m=1.0)
    assert (level[:, 11:] == -UNREACHED_T).all()


def test_flood_depth_dense_keeps_a_basin_behind_a_ridge_above_the_level_dry():
    dem = np.full((30, 30), 0.2, np.float32)
    dem[:, 12] = 3.0
    dem[:, 13:] = -1.0
    mask = np.zeros(dem.shape, np.int8)
    mask[:, 0] = 1
    rows = np.arange(30)
    depth, diag = flood_depth_dense(dem, mask, np.full(dem.shape, 1e-5, np.float32), Affine(30, 0, 0, 0, -30, 0),
                                    seed_rows=rows, seed_cols=np.ones(30, int), seed_values=np.full(30, 1.0),
                                    cell_dx_m=30.0, cell_dy_m=30.0)
    assert diag["n_wet_cells"] > 0
    assert (depth[:, 1:12] > 0.7).all() and (depth[:, 12:] == 0).all()
