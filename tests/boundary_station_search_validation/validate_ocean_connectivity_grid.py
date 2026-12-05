"""The ocean-connectivity station filter downsamples the mask to cells of its target size in metres."""

import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from rasters import grid_spacing_m  # noqa: E402
from tiles import mosaic_water_fraction_downsampled  # noqa: E402

OCEAN = 1
TARGET_M = 1000.0


def _ocean_mask_tile(tmp_path: Path, lat: int, x_arcsec: float, y_arcsec: float = 10.0) -> dict[str, Path]:
    # A 1-degree all-ocean tile at 10 E; like DeltaDTM's, its x step coarsens with latitude.
    width, height = round(3600 / x_arcsec), round(3600 / y_arcsec)
    path = tmp_path / f"DeltaDTM_v1_1_N{lat:02d}E010.tif"
    transform = Affine(x_arcsec / 3600, 0, 10.0, 0, -y_arcsec / 3600, lat + 1)
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height, count=1, dtype="uint8",
                       crs="EPSG:4326", transform=transform, nodata=255) as dst:
        dst.write(np.full((1, height, width), OCEAN, dtype=np.uint8))
    return {f"N{lat:02d}E010": path}


@pytest.mark.parametrize("lat, x_arcsec", [(0, 10.0), (60, 20.0), (70, 30.0)])
def test_coarse_cells_are_the_target_size_east_west_and_north_south(tmp_path: Path, lat: int, x_arcsec: float) -> None:
    mask_index = _ocean_mask_tile(tmp_path, lat, x_arcsec)
    fraction, transform = mosaic_water_fraction_downsampled((10.0, lat, 11.0, lat + 1.0), mask_index, TARGET_M, OCEAN)
    dx_m, dy_m = grid_spacing_m(transform, "EPSG:4326", fraction.shape[0])
    assert abs(dx_m / TARGET_M - 1) < 0.15 and abs(dy_m / TARGET_M - 1) < 0.15, (dx_m, dy_m)
    assert np.all(fraction[:-1, :-1] == 1.0)  # the last row and column hold the non-ocean padding
