"""Production's tile-input writers replace a file instead of editing it, so hardlinks to it keep their content."""

import os
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from affine import Affine
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from rasters import VERTICAL_DATUM_TAG, tag_vertical_datum  # noqa: E402
from tiles import save_tile_geometry  # noqa: E402


def test_datum_tag_leaves_a_hardlink_to_the_untagged_dem_alone(tmp_path) -> None:
    dem, link = tmp_path / "dem.tif", tmp_path / "linked_dem.tif"
    with rasterio.open(dem, "w", driver="GTiff", dtype="int16", count=1, height=4, width=4, crs="EPSG:4326",
                       transform=Affine(0.01, 0, 0, 0, -0.01, 0)) as dst:
        dst.write(np.arange(16, dtype=np.int16).reshape(4, 4), 1)
    os.link(dem, link)
    tag_vertical_datum(dem, "egm2008")
    assert not os.path.samefile(dem, link)
    with rasterio.open(dem) as tagged, rasterio.open(link) as untouched:
        assert VERTICAL_DATUM_TAG in tagged.tags() and VERTICAL_DATUM_TAG not in untouched.tags()
        assert np.array_equal(tagged.read(1), untouched.read(1))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dem.tif", "linked_dem.tif"]


def test_tile_geometry_rewrite_leaves_a_hardlink_to_the_old_file_alone(tmp_path) -> None:
    path, link = tmp_path / "tile_geometry.gpkg", tmp_path / "linked.gpkg"
    save_tile_geometry(gpd.GeoDataFrame({"tile_id": [1]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326"), path)
    os.link(path, link)
    save_tile_geometry(gpd.GeoDataFrame({"tile_id": [2]}, geometry=[box(1, 1, 2, 2)], crs="EPSG:4326"), path)
    assert gpd.read_file(path).tile_id.tolist() == [2] and gpd.read_file(link).tile_id.tolist() == [1]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["linked.gpkg", "tile_geometry.gpkg"]
