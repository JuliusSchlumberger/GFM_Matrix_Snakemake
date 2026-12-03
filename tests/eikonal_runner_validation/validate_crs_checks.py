"""Coordinates whose reference system is wrong or unknown raise instead of giving a level from elsewhere."""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.warp import transform as warp_transform
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from boundaries import collect_neighbor_wave_seeds, select_stations_for_tile, station_search_bounds  # noqa: E402
from flood_model import cell_lonlat, idw_seed_values_at, static_level_grid  # noqa: E402
from rasters import check_vertical_datum, tag_vertical_datum  # noqa: E402
from tile_split import count_land_pixels  # noqa: E402
from tiles import load_tile_grid  # noqa: E402

BNG = Affine(10.0, 0, 330000.0, 0, -10.0, 180000.0)


def _raster(path, crs, transform=BNG, value=0):
    with rasterio.open(path, "w", driver="GTiff", dtype="int16", count=1, height=20, width=20, crs=crs,
                       transform=transform) as dst:
        dst.write(np.full((20, 20), value, np.int16), 1)
    return path


def test_projected_cells_without_a_crs_raise() -> None:
    rows, cols = np.arange(5), np.arange(5)
    with pytest.raises(ValueError, match="not .lon, lat. degrees"):
        cell_lonlat(BNG, rows, cols)
    with pytest.raises(ValueError, match="not .lon, lat. degrees"):
        static_level_grid((20, 20), BNG, np.array([[-3.0, 51.5]]), np.array([1.0]), 1, 2)
    assert np.allclose(cell_lonlat(BNG, rows, cols, "EPSG:27700")[0], [-3.0085, 51.514], atol=0.01)


def test_projected_seed_cells_and_stations_raise() -> None:
    mask = np.ones((20, 20), np.int8)
    metres, degrees = np.array([[330000.0, 180000.0]]), np.array([[-3.0, 51.5]])
    for cells, stations in ((metres, degrees), (degrees, metres)):
        with pytest.raises(ValueError, match="not .lon, lat. degrees"):
            idw_seed_values_at(cells, np.array([0]), np.array([0]), stations, np.array([1.0]), 1, mask, 1, 2)


def test_tile_grid_keeps_its_metric_crs_and_needs_one(tmp_path) -> None:
    grid = gpd.GeoDataFrame({"tile_id": [1]}, geometry=[box(330000, 180000, 335000, 185000)], crs="EPSG:27700")
    grid.to_file(tmp_path / "bng.gpkg", driver="GPKG")
    assert load_tile_grid(tmp_path / "bng.gpkg").crs.to_epsg() == 27700
    gpd.GeoDataFrame({"tile_id": [1]}, geometry=[box(0, 0, 1, 1)]).to_file(tmp_path / "none.shp")
    with pytest.raises(ValueError, match="no CRS"):
        load_tile_grid(tmp_path / "none.shp")


def test_metric_tile_searches_stations_in_degrees() -> None:
    tile = gpd.GeoDataFrame({"tile_id": [1]}, geometry=[box(330000, 180000, 335000, 185000)], crs="EPSG:27700")
    stations = gpd.GeoDataFrame({"v": [1, 2]}, geometry=gpd.points_from_xy([-3.0, 2.0], [51.5, 55.0]), crs="EPSG:4326")
    assert station_search_bounds(tile, 1.0, 2.0)[0] == pytest.approx(-4.0, abs=0.1)
    assert select_stations_for_tile(stations, tile, 1.0, 2.0)["v"].tolist() == [1]


def test_neighbour_in_another_crs_raises(tmp_path) -> None:
    target = _raster(tmp_path / "t.tif", "EPSG:27700")
    other = _raster(tmp_path / "n.tif", "EPSG:26910")
    with pytest.raises(ValueError, match="EPSG:26910"):
        collect_neighbor_wave_seeds(target, [(other, other, other, other)], (np.zeros((1, 2)), np.zeros(1)), 1, 3.0,
                                    {"method": "msl", "bank_search_px": 200, "smooth_window_m": 500.0,
                                     "mouth_efold_m": 2000.0})


def test_land_pixels_are_counted_on_a_projected_mask(tmp_path) -> None:
    mask = _raster(tmp_path / "m.tif", "EPSG:27700", value=0)
    lon, lat = warp_transform("EPSG:27700", "EPSG:4326", [330020.0, 330180.0], [179820.0, 179980.0])
    assert count_land_pixels(mask, (lon[0], lat[0], lon[1], lat[1])) > 200


def test_land_pixels_take_bounds_in_the_grids_own_crs(tmp_path) -> None:
    mask = _raster(tmp_path / "m.tif", "EPSG:27700", value=0)
    assert count_land_pixels(mask, (330000.0, 179800.0, 330200.0, 180000.0), "EPSG:27700") == 400


def test_datum_tag_contradicting_the_levels_raises(tmp_path) -> None:
    dem = _raster(tmp_path / "d.tif", "EPSG:27700")
    check_vertical_datum(dem, "ODN")  # no tag: not checked
    tag_vertical_datum(dem, "native")
    check_vertical_datum(dem, "ODN")
    with pytest.raises(ValueError, match="vertical_datum"):
        check_vertical_datum(dem, "XGM2019e")
    tag_vertical_datum(dem, "egm2008")
    check_vertical_datum(dem, "XGM2019e")
    with pytest.raises(ValueError, match="vertical_datum"):
        check_vertical_datum(dem, "ODN")


def test_untagged_or_hybrid_bridged_dem_is_refused_with_global_levels(tmp_path) -> None:
    dem = _raster(tmp_path / "d.tif", "EPSG:4326")
    with pytest.raises(ValueError, match="rerun the preprocessing"):
        check_vertical_datum(dem, "XGM2019e")
    tag_vertical_datum(dem, "odn_osgm15")
    for levels in ("XGM2019e", "ODN"):
        with pytest.raises(ValueError, match="GOCO06s"):
            check_vertical_datum(dem, levels)
