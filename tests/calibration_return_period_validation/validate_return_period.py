"""A calibration's return period names its run rasters and selects its station levels."""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))

from calibration_paths import (  # noqa: E402
    RETURN_PERIOD_KEY, calibration_return_period, read_calibration_boundaries, run_path,
)


def test_a_calibration_without_the_setting_runs_at_rp100_with_the_existing_file_names() -> None:
    assert calibration_return_period({}) == 100
    assert run_path(Path("out"), "bathtub", 100).name == "bathtub_waterdepth_RP100_SLR_0.tif"


def test_the_return_period_names_the_runs_and_selects_the_station_levels(tmp_path) -> None:
    assert calibration_return_period({RETURN_PERIOD_KEY: 10}) == 10
    assert run_path(tmp_path, "eikonal_landcover_fsf0.3", 10).name == (
        "eikonal_landcover_fsf0.3_waterdepth_RP10_SLR_0.tif")
    gpkg = tmp_path / "boundaries.gpkg"
    gpd.GeoDataFrame({"station_index": np.array([0, 1], dtype=np.int32),
                      "RP10_SLR_0": np.array([120, 80], dtype=np.int16),
                      "RP100_SLR_0": np.array([210, 160], dtype=np.int16)},
                     geometry=gpd.points_from_xy([10.0, 10.1], [50.0, 50.1]), crs="EPSG:4326").to_file(gpkg)
    assert read_calibration_boundaries(gpkg, 10)["SLR_0"].tolist() == [120, 80]
    assert read_calibration_boundaries(gpkg, 100)["SLR_0"].tolist() == [210, 160]
