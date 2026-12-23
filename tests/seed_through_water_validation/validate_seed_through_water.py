"""Synthetic checks of the eikonal seeds' stations through water (along_water, flood_model)."""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import flood_model  # noqa: E402
from along_water import covering_window, nearest_through_water, window_bounds  # noqa: E402
from flood_model import idw_seed_values_at, seed_water_neighbours  # noqa: E402

# A land wall east of the cell at (0, 0), open to the north beyond 0.05 deg.
WALL = box(0.01, -0.3, 0.02, 0.05)
CELL = np.array([[0.0, 0.0]])
ACROSS, OPEN = [0.03, 0.0], [-0.05, 0.0]  # 3.3 km over the wall, 5.6 km over open water


def test_nearest_station_through_water_is_the_one_not_behind_the_wall() -> None:
    i, d = nearest_through_water(CELL, np.array([ACROSS, OPEN]), np.array([WALL]), k=2, limit_km=50.0)
    assert i[0, 0] == 1
    assert d[0, 1] > 2 * 3_300.0  # round the wall's end, not through it


def test_seed_water_neighbours_reads_the_land_from_file(tmp_path) -> None:
    path = tmp_path / "land.gpkg"
    gpd.GeoDataFrame(geometry=[WALL], crs="EPSG:4326").to_file(path, driver="GPKG")
    i, _ = seed_water_neighbours(CELL, np.array([ACROSS, OPEN]), path, k=1)
    assert i[0, 0] == 1


def test_seed_water_neighbours_reads_land_for_the_square_window_not_the_bbox(monkeypatch) -> None:
    read = {}
    monkeypatch.setattr(flood_model, "read_land_polygons", lambda path, bounds: read.setdefault("b", bounds) and [])
    cells, stations = np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([[0.5, 0.0]])
    seed_water_neighbours(cells, stations, "land.shp", k=1)
    west, south, east, north = read["b"]
    assert west <= 0.0 and east >= 1.0
    assert north - south >= 0.9 * (east - west)  # a flat row of points still reads land north and south
    assert read["b"] == pytest.approx(window_bounds(*covering_window(np.vstack([cells, stations]))))


def test_seeds_through_water_take_the_open_water_station_and_fall_back_without_a_path() -> None:
    mask = np.ones((1, 2), dtype=np.int8)
    rows, cols = np.array([0, 0]), np.array([0, 1])
    cells = np.array([[0.0, 0.0], [0.0, 0.001]])
    stations, values = np.array([ACROSS, OPEN]), np.array([5.0, 1.0])
    reached = (np.array([[1, 0], [1, 0]]), np.array([[5_600.0, 12_000.0], [np.inf, np.inf]]))
    level = idw_seed_values_at(cells, rows, cols, stations, values, 2, mask, 1, 3.0, neighbours=reached)
    straight = idw_seed_values_at(cells, rows, cols, stations, values, 2, mask, 1, 3.0)
    assert level[0] < straight[0]  # the station behind the wall weighs less through water
    assert level[1] == pytest.approx(straight[1])  # no water path: the straight-line rule


def test_seed_neighbours_never_count_a_path_shorter_than_the_great_circle() -> None:
    mask = np.ones((1, 1), dtype=np.int8)
    stations, values = np.array([ACROSS, OPEN]), np.array([5.0, 1.0])
    short = (np.array([[0, 1]]), np.array([[1.0, 1.0]]))
    level = idw_seed_values_at(CELL, np.array([0]), np.array([0]), stations, values, 2, mask, 1, 3.0, neighbours=short)
    assert level[0] == pytest.approx(idw_seed_values_at(CELL, np.array([0]), np.array([0]), stations, values, 2,
                                                        mask, 1, 3.0))


def test_seed_neighbours_for_other_cells_raise() -> None:
    with pytest.raises(ValueError, match="seed neighbours"):
        idw_seed_values_at(CELL, np.array([0]), np.array([0]), np.array([OPEN]), np.array([1.0]), 1,
                           np.ones((1, 1), np.int8), 1, 3.0, neighbours=(np.zeros((2, 1), int), np.ones((2, 1))))
