"""Lon/lat cell areas (population_grid.cell_area_km2, pipeline_plots.pixel_area_km2_grid) are exact on WGS84."""

import sys
from pathlib import Path

import numpy as np
import pytest
from pyproj import Geod
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from pipeline_plots import pixel_area_km2_grid  # noqa: E402
from earth import WGS84_A_M, WGS84_F  # noqa: E402
from population_grid import cell_area_km2  # noqa: E402

WGS84_A_KM = WGS84_A_M / 1000.0


def _ellipsoid_area_km2() -> float:
    e2 = WGS84_F * (2 - WGS84_F)
    e = np.sqrt(e2)
    return 2 * np.pi * WGS84_A_KM ** 2 * (1 + (1 - e2) / e * np.arctanh(e))


def test_the_global_one_degree_grid_sums_to_the_wgs84_area() -> None:
    tops = np.arange(90.0, -90.0, -1.0)
    assert 360 * cell_area_km2(tops, tops - 1.0, 1.0).sum() == pytest.approx(_ellipsoid_area_km2(), rel=1e-6)
    assert _ellipsoid_area_km2() == pytest.approx(510_065_621.724, rel=1e-9)


@pytest.mark.parametrize("lat", [0.0, 45.0, 70.0, -60.0])
@pytest.mark.parametrize("size_deg", [1 / 120, 1.0])
def test_a_cell_matches_the_geodesic_area_between_its_parallels(lat: float, size_deg: float) -> None:
    lon = np.linspace(0.0, size_deg, 2000)  # dense vertices: the edges follow the parallels
    area_m2, _ = Geod(ellps="WGS84").polygon_area_perimeter(
        np.r_[lon, lon[::-1]], np.r_[np.full(lon.size, lat), np.full(lon.size, lat + size_deg)])
    assert cell_area_km2(lat + size_deg, lat, size_deg) == pytest.approx(abs(area_m2) / 1e6, rel=1e-6)


def test_the_pixel_area_grid_holds_each_row_cell_area_at_its_true_latitude() -> None:
    res = 1 / 3600
    transform = from_origin(10.0, 60.0, res, res)
    full = pixel_area_km2_grid(transform, 5, 40)
    assert full[0, 0] == pytest.approx(cell_area_km2(60.0, 60.0 - res, res), rel=1e-12)
    assert (full == full[:, :1]).all() and (np.diff(full[:, 0]) > 0).all()  # equatorward rows are larger
    np.testing.assert_array_equal(pixel_area_km2_grid(transform, 5, 10, row_offset=30), full[30:40])
