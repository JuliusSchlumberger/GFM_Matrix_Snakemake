"""Test two-component SLR propagation (storm tide from the coast at the water rate across the land
below the static level, which keeps at least that level).

Synthetic 24 km transect: ocean in the first two columns, forcing seeded there.
Friction 0.005 m per 30 m step (~0.17 m/km, inside the 0.08-0.48 m/km range).
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from affine import Affine

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import flood_model  # noqa: E402
from flood_model import flood_depth_dense, static_inundation, static_level_grid  # noqa: E402

N_ROWS, N_COLS = 40, 800
FRICTION = 0.005  # per 1 m cell (CELLS)
WATER = FRICTION / 50  # the water rate across the land below the static level
CELLS = {"cell_dx_m": 1.0, "cell_dy_m": 1.0}
TRANSFORM = Affine(0.00027, 0.0, 100.0, 0.0, -0.00027, 10.0)
LAND_COLS = np.arange(2, N_COLS)


def _transect(dem_land: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = np.zeros((N_ROWS, N_COLS), dtype=np.int8)
    mask[:, :2] = 1
    dem = np.broadcast_to(dem_land, (N_ROWS, N_COLS)).astype(np.float32).copy()
    return dem, mask


def _solve(dem, mask, total_level: float, static: float | None, seed_cols=(0, 1), water: float = WATER):
    rows, cols = np.meshgrid(np.arange(N_ROWS), np.array(seed_cols), indexing="ij")
    rows, cols = rows.ravel(), cols.ravel()
    friction = np.full(dem.shape, FRICTION, dtype=np.float32)
    static_level = None if static is None else np.full(dem.shape, static, dtype=np.float64)
    depth, diag = flood_depth_dense(
        dem, mask, friction, TRANSFORM,
        seed_rows=rows, seed_cols=cols, seed_values=np.full(rows.size, total_level),
        **CELLS, static_level=static_level, water_friction_m_per_m=water,
    )
    return depth, diag


def test_plain_below_new_sea_level_floods_beyond_attenuation_reach() -> None:
    dem, mask = _transect(np.full(N_COLS, 0.3))
    attenuated, _ = _solve(dem, mask, total_level=2.0, static=None)
    two_comp, diag = _solve(dem, mask, total_level=2.0, static=1.0)
    reach_attenuated = int((attenuated[N_ROWS // 2] > 0).sum())
    assert reach_attenuated < 400, reach_attenuated          # ~10 km of 24 km
    assert (two_comp[:, 2:] > 0).all()                       # whole plain flooded
    assert diag["n_static_wet_cells"] == N_ROWS * (N_COLS - 2)


def test_the_storm_tide_crosses_the_new_sea_at_the_water_rate() -> None:
    dem, mask = _transect(np.full(N_COLS, 0.3))
    depth, _ = _solve(dem, mask, total_level=2.0, static=1.0)
    level = depth + dem
    assert np.allclose(level[:, 2:], 2.0 - WATER * (LAND_COLS - 1), atol=1e-3)


def test_the_new_sea_keeps_the_static_level_where_the_storm_tide_falls_below_it() -> None:
    land = np.full(N_COLS, 0.3)
    land[700:] = 1.05                                        # above the static level
    dem, mask = _transect(land)
    steep = 0.002                                            # the storm tide reaches 1.0 m 100 cells in
    depth, _ = _solve(dem, mask, total_level=1.2, static=1.0, water=steep)
    level = depth + dem
    storm = 1.2 - steep * (LAND_COLS - 1)
    assert np.allclose(level[:, 2:700], np.maximum(storm[:698], 1.0), atol=1e-3)
    assert not (depth[:, 700:] > 0).any()                    # a flat static level floods no land above it


def test_the_permanent_water_flows_on_where_the_static_level_stands_above_the_land_beside_it() -> None:
    # Low land under a 1.0 m and then a 2.0 m static level (uneven fingerprints), then land at 1.5 m:
    # above its own 1.0 m static level and the 1.2 m storm tide, below the 2.0 m water beside it.
    land = np.full(N_COLS, 0.3)
    land[400:] = 1.5
    dem, mask = _transect(land)
    static = np.full(dem.shape, 1.0)
    static[:, 300:400] = 2.0
    depth, _ = _solve(dem, mask, total_level=1.2, static=static)
    reach = round(0.5 / FRICTION)                            # cells the 2.0 m water stays above 1.5 m
    assert (depth[:, 400:400 + reach - 2] > 0).all()
    assert not (depth[:, 400 + reach + 2:] > 0).any()


def test_identical_when_no_land_is_below_static_level() -> None:
    dem, mask = _transect(np.linspace(1.2, 3.0, N_COLS))
    attenuated, _ = _solve(dem, mask, total_level=2.0, static=None)
    two_comp, diag = _solve(dem, mask, total_level=2.0, static=1.0)
    assert diag["n_static_wet_cells"] == 0
    assert np.array_equal(attenuated, two_comp)


def test_the_eikonal_refuses_two_component_propagation_without_a_water_rate() -> None:
    dem, mask = _transect(np.full(N_COLS, 0.3))
    with pytest.raises(ValueError, match="water_friction"):
        _solve(dem, mask, total_level=2.0, static=1.0, water=None)


def test_enclosed_depression_behind_ridge_is_not_statically_inundated() -> None:
    land = np.full(N_COLS, 0.5)
    land[100:110] = 3.0                                       # ridge above the total level
    dem, mask = _transect(land)
    coast = np.zeros(dem.shape, dtype=bool)
    coast[:, :2] = True
    wet = static_inundation(np.where(mask == 0, dem, 0.0), mask, np.full(dem.shape, 1.0), coast)
    assert wet[:, 2:100].all()
    assert not wet[:, 110:].any()
    two_comp, _ = _solve(dem, mask, total_level=2.0, static=1.0)
    assert not (two_comp[:, 110:] > 0).any()


def _river_to_basin(river_surface_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # A river (mask 3) on `river_surface_m` through high ground leads to a low inland basin.
    land = np.full(N_COLS, 3.0)
    land[600:700] = 0.2
    dem, mask = _transect(land)
    mask[N_ROWS // 2, 2:600] = 3
    coast = np.zeros(dem.shape, dtype=bool)
    coast[:, :2] = True
    effective = dem.copy()
    effective[N_ROWS // 2, 2:600] = river_surface_m
    return effective, mask, coast


def test_a_channel_below_the_static_level_carries_the_static_sea_to_the_land_beside_it() -> None:
    effective, mask, coast = _river_to_basin(np.full(598, 0.5, dtype=np.float32))
    wet = static_inundation(effective, mask, np.full(effective.shape, 1.0), coast)
    assert wet[N_ROWS // 2, 2:600].all()
    assert wet[:, 600:700].all() and not wet[:, 700:].any()


def test_a_channel_rising_above_the_static_level_stops_it() -> None:
    surface = np.linspace(0.0, 3.0, 598, dtype=np.float32)
    effective, mask, coast = _river_to_basin(surface)
    wet = static_inundation(effective, mask, np.full(effective.shape, 1.0), coast)
    assert (wet[N_ROWS // 2, 2:600] == (surface < 1.0)).all()
    assert not wet[:, 600:].any()


def test_at_slr_0_no_lake_on_the_local_msl_is_statically_inundated() -> None:
    # SLR_0: the static level is the local MSL, the floor of every lake/river surface. Compared in
    # float64, rounding puts about half the lake below it, connected to the coast.
    stations = np.array([[100.0, 10.0], [100.2, 10.0], [100.0, 9.9], [100.2, 9.9], [100.1, 9.95]])
    levels = np.array([0.31, 0.72, 0.55, 0.93, 0.47])
    msl = flood_model.local_msl_grid((N_ROWS, N_COLS), TRANSFORM, stations, levels, k=5, idw_power=2.0)
    static = static_level_grid((N_ROWS, N_COLS), TRANSFORM, stations, levels, k=5, idw_power=2.0)
    dem, mask = _transect(np.full(N_COLS, 3.0))
    mask[:, 2:600] = 2
    effective = np.where(mask == 2, msl, dem)
    coast = np.zeros(dem.shape, dtype=bool)
    coast[:, :2] = True
    naive = flood_model.prune_to_coast_connected((effective < static) & (mask == 2), coast)
    assert naive.sum() > 1000
    assert not static_inundation(effective, mask, static, coast).any()


def test_flooded_area_never_decreases_with_slr() -> None:
    dem, mask = _transect(np.linspace(0.0, 2.5, N_COLS))
    areas = []
    for slr in (0.0, 0.5, 1.0, 1.5, 2.0):
        depth, _ = _solve(dem, mask, total_level=1.0 + slr, static=slr)
        areas.append(int((depth > 0).sum()))
    assert areas == sorted(areas), areas


@pytest.mark.parametrize("uneven", [False, True])
def test_split_tile_seeded_from_neighbour_matches_single_solve(uneven: bool) -> None:
    land = np.full(N_COLS, 0.3)
    static = np.full((N_ROWS, N_COLS), 1.0)
    total = 2.0
    if uneven:  # a 2.0 m static level up to the split and land at 1.5 m past it, above the storm tide
        land[405:] = 1.5
        static[:, 300:405] = 2.0
        total = 1.2
    dem, mask = _transect(land)
    full, _ = _solve(dem, mask, total_level=total, static=static)
    # Right half seeded from the left half's wet cells in a 10-column overlap, as hop>=1 tiles.
    left = slice(0, 410)
    left_depth, _ = _solve(dem[:, left], mask[:, left], total_level=total, static=static[:, left])
    level_left = left_depth + dem[:, left]
    r0 = 400
    rows, cols = np.nonzero(left_depth[:, r0:410] > 0)
    friction = np.full((N_ROWS, N_COLS - r0), FRICTION, dtype=np.float32)
    right, _ = flood_depth_dense(
        dem[:, r0:], np.zeros((N_ROWS, N_COLS - r0), dtype=np.int8), friction, TRANSFORM,
        seed_rows=rows, seed_cols=cols, seed_values=level_left[rows, cols + r0].astype(np.float64),
        **CELLS,
        static_level=static[:, r0:], water_friction_m_per_m=WATER,
    )
    assert (full[:, 405:] > 0).any() and np.allclose(right, full[:, r0:], atol=0.01)


def _two_coasts(plain_friction: float) -> tuple[np.ndarray, np.ndarray]:
    # Two coasts (2.0 m and 4.0 m total level) joined by a plain below the 1.0 m static level.
    dem, mask = _transect(np.full(N_COLS, 0.3))
    mask[:, -2:] = 1
    rows = np.repeat(np.arange(N_ROWS), 4)
    cols = np.tile(np.array([0, 1, N_COLS - 2, N_COLS - 1]), N_ROWS)
    friction = np.full(dem.shape, FRICTION, dtype=np.float32)
    friction[:, 2:-2] = plain_friction
    depth, _ = flood_depth_dense(
        dem, mask, friction, TRANSFORM, seed_rows=rows, seed_cols=cols, seed_values=np.where(cols < 2, 2.0, 4.0),
        **CELLS, static_level=np.full(dem.shape, 1.0), water_friction_m_per_m=WATER,
    )
    return depth, dem


def test_the_higher_coasts_storm_tide_crosses_the_new_sea_at_the_water_rate() -> None:
    # The new sea passes water like any water body: the 4.0 m coast stays above the 2.0 m one across it.
    depth, dem = _two_coasts(FRICTION)
    level = depth + dem
    plain = np.arange(2, N_COLS - 2)
    assert np.allclose(level[:, 2:-2], 4.0 - WATER * (N_COLS - 2 - plain), atol=1e-3)


def test_the_new_seas_land_cover_does_not_change_the_flood_and_its_depth_is_reported() -> None:
    depth, dem = _two_coasts(FRICTION)
    rough, _ = _two_coasts(50 * FRICTION)
    np.testing.assert_array_equal(depth, rough)
    assert (depth[:, 2:-2] > 1.6).all()


def test_static_level_grid_reproduces_station_field() -> None:
    lonlat = np.array([[100.0, 10.0], [100.2, 10.0], [100.0, 9.9], [100.2, 9.9]])
    values = np.array([1.0, 1.0, 1.0, 1.0])
    grid = static_level_grid((N_ROWS, N_COLS), TRANSFORM, lonlat, values, k=5, idw_power=2.0)
    assert grid.shape == (N_ROWS, N_COLS)
    assert np.allclose(grid, 1.0)
