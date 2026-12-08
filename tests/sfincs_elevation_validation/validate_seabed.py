"""SFINCS seabed: no pixel below the ocean floor, the seabed no steeper than MAX_SEABED_SLOPE from the shore."""

import sys
from pathlib import Path

import numpy as np
import rasterio

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))

from build_elevation import MAX_SEABED_SLOPE, build_combined_elevation  # noqa: E402
from rasters import grid_spacing_m  # noqa: E402

OCEAN = 1
MSL_M = 0.55
MSL_STATIONS = (np.array([[9.9, 49.9], [10.1, 50.1]]), np.full(2, MSL_M))
TRANSFORM = rasterio.Affine(0.0003, 0, 10.0, 0, -0.0003, 50.0)
SHAPE = (6, 40)
SURFACE = {"method": "filled", "bank_search_px": 200, "smooth_window_m": 500.0, "mouth_efold_m": 2000.0}


def _write(path: Path, arr: np.ndarray, dtype: str, nodata) -> Path:
    with rasterio.open(path, "w", driver="GTiff", dtype=dtype, count=1, height=arr.shape[0], width=arr.shape[1],
                       transform=TRANSFORM, crs="EPSG:4326", nodata=nodata) as dst:
        dst.write(arr.astype(dtype), 1)
    return path


def _build(tmp_path: Path, dem_m: np.ndarray) -> tuple[np.ndarray, dict]:
    mask = np.zeros(SHAPE, dtype=np.float32)
    mask[:, :24] = OCEAN
    return build_combined_elevation(
        _write(tmp_path / "dem.tif", dem_m * 100, "int16", -9999), _write(tmp_path / "mask.tif", mask, "float32", None),
        _write(tmp_path / "gebco.tif", np.full(SHAPE, -30.0), "float32", np.nan), MSL_STATIONS, 2, 3.0, SURFACE,
        min_bathymetry_m=-10.0)


def test_seabed_rises_to_the_shore_at_most_1_in_50_and_no_pixel_lies_below_the_floor(tmp_path: Path) -> None:
    dem_m = np.full(SHAPE, 3.0)
    dem_m[:, 24:26] = -14.0  # land the DEM puts below the ocean floor, open to the sea: a reef slope
    combined, info = _build(tmp_path, dem_m)
    floor_m = MSL_M - 10.0
    assert np.nanmin(combined) >= floor_m - 1e-6
    assert info["n_land_floored"] == 12 and info["n_submerged_land"] == 12
    px_w_m = grid_spacing_m(TRANSFORM, "EPSG:4326", SHAPE[0])[0]
    distance_m = (26 - np.arange(26)) * px_w_m  # to the first dry land column
    expected = np.maximum(floor_m, MSL_M - MAX_SEABED_SLOPE * distance_m)
    assert np.allclose(combined[:, :26], expected, atol=1e-3)
    assert np.allclose(combined[:, 26:], 3.0)


def test_land_below_msl_behind_a_dike_keeps_its_elevation(tmp_path: Path) -> None:
    dem_m = np.full(SHAPE, 3.0)
    dem_m[:, 24] = 5.0     # dike
    dem_m[:, 25:31] = -3.0  # polder
    combined, info = _build(tmp_path, dem_m)
    assert info["n_submerged_land"] == 0
    assert np.allclose(combined[:, 25:31], -3.0)
    assert combined[0, 23] > MSL_M - 1.0  # the sea next to the dike is shallow
