"""Test that the SFINCS analysis reads the calibration's own SLR scenario."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))
import compute_tile_drivers  # noqa: E402


def test_drivers_read_the_peak_levels_of_the_calibrations_slr_scenario(tmp_path: Path) -> None:
    import geopandas as gpd
    import rasterio
    from calibration_paths import HYDROGRAPHS_NAME, write_hydrograph_table
    from rasterio.transform import from_origin

    tile = tmp_path / "7"
    (tile / "inputs").mkdir(parents=True)
    (tile / "sfincs_model").mkdir()
    for name, data in (("dem.tif", np.full((4, 4), 150, np.int16)), ("mask.tif", np.ones((4, 4), np.int16)),
                       ("friction.tif", np.full((4, 4), 300, np.int16))):
        with rasterio.open(tile / "inputs" / name, "w", driver="GTiff", height=4, width=4, count=1, dtype="int16",
                           crs="EPSG:4326", transform=from_origin(3.0, 51.0, 0.001, 0.001), nodata=-32768) as dst:
            dst.write(data, 1)
    gpd.GeoDataFrame({"RP100_SLR_0": np.array([210, 230], np.int16), "RP100_SLR_1000": np.array([310, 340], np.int16)},
                     geometry=gpd.points_from_xy([2.99, 2.99], [50.999, 50.998]), crs="EPSG:4326").to_file(
        tile / "inputs" / "boundaries.gpkg")
    write_hydrograph_table(tile / "sfincs_model" / HYDROGRAPHS_NAME,
                           pd.DataFrame({"elapsed_hr": [0.0, 1.0, 2.0], 0: [1.0, 2.0, 1.0]}))
    at_0 = compute_tile_drivers._read_tile(tile, 100, "SLR_0")["peak_levels_m"]
    at_1000 = compute_tile_drivers._read_tile(tile, 100, "SLR_1000")["peak_levels_m"]
    np.testing.assert_allclose(at_0, [2.1, 2.3])
    np.testing.assert_allclose(at_1000, [3.1, 3.4])
