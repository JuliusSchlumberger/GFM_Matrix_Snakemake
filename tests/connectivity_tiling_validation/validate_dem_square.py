"""A fine tiling's DEM is cut exactly to its square, so touching squares share the DEM's lattice."""

import sys
from pathlib import Path

import geopandas as gpd
import hydromt
import numpy as np
import pytest
import rasterio
import yaml
from affine import Affine
from shapely.geometry import box

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from rasters import read_dem_square  # noqa: E402

BNG = "EPSG:27700"
X0, Y1, PX = 400_000.0, 101_000.0, 10.0  # a 100 x 100 DEM at 10 m


@pytest.fixture
def catalog(tmp_path: Path) -> hydromt.DataCatalog:
    dem = np.arange(100 * 100, dtype="float32").reshape(100, 100)
    with rasterio.open(tmp_path / "dem.tif", "w", driver="GTiff", height=100, width=100, count=1, dtype="float32",
                       nodata=-9999.0, crs=BNG, transform=Affine(PX, 0, X0, 0, -PX, Y1)) as dst:
        dst.write(dem, 1)
    (tmp_path / "catalog.yml").write_text(yaml.safe_dump(
        {"local_dem": {"data_type": "RasterDataset", "driver": "raster", "path": "dem.tif", "crs": 27700}}),
        encoding="utf-8")
    data_catalog = hydromt.DataCatalog(fallback_lib=None)
    data_catalog.from_yml(str(tmp_path / "catalog.yml"), root=str(tmp_path))
    return data_catalog


def _square(minx: float, miny: float, size: float = 500.0, crs: str = BNG) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(geometry=[box(minx, miny, minx + size, miny + size)], crs=crs)


def test_touching_squares_are_cut_exactly_and_share_the_dem_lattice(catalog) -> None:
    west = read_dem_square(catalog, "local_dem", _square(X0, Y1 - 500.0))
    east = read_dem_square(catalog, "local_dem", _square(X0 + 500.0, Y1 - 500.0))
    assert west.raster.shape == east.raster.shape == (50, 50)
    assert west.raster.bounds[2] == east.raster.bounds[0] == X0 + 500.0
    # East's first column is the DEM's column 50, right after west's last.
    np.testing.assert_array_equal(east.values.squeeze()[:, 0] - west.values.squeeze()[:, -1], 1.0)


@pytest.mark.parametrize("minx, miny", [(X0 + 5.0, Y1 - 500.0), (X0 + 800.0, Y1 - 500.0)])
def test_a_square_off_the_lattice_or_past_the_dem_is_refused(catalog, minx: float, miny: float) -> None:
    with pytest.raises(ValueError, match="pixel lattice"):
        read_dem_square(catalog, "local_dem", _square(minx, miny))
