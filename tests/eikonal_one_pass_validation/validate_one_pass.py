import sys
from pathlib import Path

import numpy as np
from affine import Affine

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from eikonal_one_pass import solve_eikonal_one_pass  # noqa: E402
from flood_model import flood_depth_dense  # noqa: E402


def test_level_drops_by_friction_times_distance_on_anisotropic_cells():
    friction = np.full((60, 80), 0.001, np.float32)
    level, _ = solve_eikonal_one_pass(friction, np.full(friction.shape, -10.0), np.array([30]), np.array([0]),
                                      np.array([2.0]), cell_dx_m=15.0, cell_dy_m=30.0)
    assert np.isclose(level[30, 40], 2.0 - 0.001 * 40 * 15.0, atol=1e-4)
    assert np.isclose(level[50, 0], 2.0 - 0.001 * 20 * 30.0, atol=1e-4)


def test_ridge_above_the_level_stops_water_and_a_gap_lets_it_through():
    ground = np.zeros((40, 40), np.float32)
    ground[:, 20] = 5.0
    friction = np.full(ground.shape, 0.0001, np.float32)
    rows, cols, levels = np.arange(40), np.zeros(40, int), np.full(40, 1.0)
    level, n_wet = solve_eikonal_one_pass(friction, ground, rows, cols, levels, cell_dx_m=30.0, cell_dy_m=30.0)
    assert (level[:, 21:] < -90).all() and (level[:, :20] > 0.9).all()
    assert n_wet == 40 * 20
    ground[10, 20] = 0.0
    level, _ = solve_eikonal_one_pass(friction, ground, rows, cols, levels, cell_dx_m=30.0, cell_dy_m=30.0)
    assert (level[:, 21:] > 0.5).all()


def test_cells_touching_only_at_corners_do_not_pass_water():
    ground = np.zeros((40, 40), np.float32)
    ground[np.arange(40), 39 - np.arange(40)] = 5.0
    level, _ = solve_eikonal_one_pass(np.full(ground.shape, 0.0001, np.float32), ground, np.array([0]),
                                      np.array([0]), np.array([1.0]), cell_dx_m=30.0, cell_dy_m=30.0)
    assert level[39, 39] < -90 and level[0, 1] > 0.9


def test_flood_depth_dense_one_pass_keeps_a_basin_behind_a_ridge_above_the_level_dry():
    dem = np.full((30, 30), 0.2, np.float32)
    dem[:, 12] = 3.0
    dem[:, 13:] = -1.0
    mask = np.zeros(dem.shape, np.int8)
    mask[:, 0] = 1
    rows = np.arange(30)
    depth, diag = flood_depth_dense(dem, mask, np.full(dem.shape, 1e-5, np.float32), Affine(30, 0, 0, 0, -30, 0),
                                    seed_rows=rows, seed_cols=np.ones(30, int), seed_values=np.full(30, 1.0),
                                    cell_dx_m=30.0, cell_dy_m=30.0, eikonal_solver="one_pass")
    assert diag["eikonal_solver"] == "one_pass"
    assert (depth[:, 1:12] > 0.7).all() and (depth[:, 12:] == 0).all()
