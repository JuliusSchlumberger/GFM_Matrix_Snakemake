"""SFINCS forcing points take production's seed levels."""

import sys
import tempfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))

from build_coast_forcing import level_at_nearest_seed, production_seed_levels  # noqa: E402
from calibration_paths import BOUNDARIES_FILENAME  # noqa: E402
from rasters import WATERLEVEL_NODATA_INT16  # noqa: E402

RULE = {"knn": 2, "idw_power": 3.0}


def _tile(root: Path) -> Path:
    # 1 x 1 deg at 0.01 deg: ocean west of lon 10.5, land east of it.
    inputs = root / "inputs"
    inputs.mkdir(parents=True)
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[:, :50] = 1
    with rasterio.open(inputs / "mask.tif", "w", driver="GTiff", height=100, width=100, count=1, dtype="uint8",
                       crs="EPSG:4326", transform=rasterio.Affine(0.01, 0, 10.0, 0, -0.01, 51.0)) as dst:
        dst.write(mask, 1)
    # boundaries.gpkg: one int16-cm column per scenario; the middle station has no RP100_SLR_0 level.
    gpd.GeoDataFrame({"station_index": np.array([0, 1, 2], dtype=np.int32),
                      "RP10_SLR_0": np.array([200, WATERLEVEL_NODATA_INT16, 50], dtype=np.int16),
                      "RP100_SLR_0": np.array([300, WATERLEVEL_NODATA_INT16, 100], dtype=np.int16),
                      "RP100_SLR_500": np.array([350, 900, 150], dtype=np.int16)},
                     geometry=gpd.points_from_xy([10.2, 10.6, 10.2], [50.9, 50.5, 50.1]), crs="EPSG:4326",
                     ).to_file(inputs / BOUNDARIES_FILENAME)
    return root


def test_forcing_point_takes_the_seed_level_of_the_coast_behind_it() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cells, levels = production_seed_levels(_tile(Path(tmp)), RULE, 100)
        assert np.allclose(cells[:, 0], 10.495)  # the ocean column next to land
        offshore = np.array([[10.3, 50.9], [10.3, 50.5], [10.3, 50.1]])
        north, middle, south = level_at_nearest_seed(offshore, cells, levels)
        assert north > 2.8 and south < 1.2
        assert south < middle < north


def test_forcing_points_take_the_seed_levels_of_the_calibrations_return_period() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tile = _tile(Path(tmp))
        offshore = np.array([[10.3, 50.9], [10.3, 50.1]])
        rp10 = level_at_nearest_seed(offshore, *production_seed_levels(tile, RULE, 10))
        rp100 = level_at_nearest_seed(offshore, *production_seed_levels(tile, RULE, 100))
        assert (rp10 < rp100 - 0.4).all()  # stations 1 m (north) and 0.5 m (south) lower at RP10
        with pytest.raises(ValueError, match="RP500_SLR_0"):
            production_seed_levels(tile, RULE, 500)
