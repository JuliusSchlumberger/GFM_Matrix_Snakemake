"""Pin the MDT (Mean Dynamic Topography) sign in the SFINCS elevation.

H_geoid = H_MSL (GEBCO) + MDT. A flipped sign doubles the error yet still looks plausible.
"""

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import rasterio

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))

from build_elevation import build_combined_elevation  # noqa: E402


def _write_raster(path: Path, arr: np.ndarray, dtype: str, nodata, transform, crs="EPSG:4326") -> None:
    profile = {
        "driver": "GTiff", "dtype": dtype, "count": 1,
        "height": arr.shape[0], "width": arr.shape[1],
        "transform": transform, "crs": crs, "nodata": nodata,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr.astype(dtype), 1)


def test_elevation_mdt_is_added_not_subtracted() -> None:
    print("=== build_combined_elevation: MDT is ADDED to GEBCO, not subtracted ===")
    tmpdir = Path(tempfile.mkdtemp(prefix="mdt_sign_elevation_test_"))
    try:
        transform = rasterio.Affine(0.0003, 0, 10.0, 0, -0.0003, 50.0)
        # Column 0 must lie beyond the GEBCO_COAST_CLIP_M (200 m) band, where GEBCO is
        # replaced by interpolation from land: ~21.5 m cells at 50N -> ~430 m from land.
        shape = (4, 24)

        dem_cm = np.full(shape, 500, dtype=np.int16)
        dem_path = tmpdir / "dem.tif"
        _write_raster(dem_path, dem_cm, "int16", -9999, transform)

        mask = np.zeros(shape, dtype=np.float32)
        mask[:, :20] = 1.0
        mask_path = tmpdir / "mask.tif"
        _write_raster(mask_path, mask, "float32", None, transform)

        gebco_bathy_m = -20.0  # local MSL
        gebco_arr = np.full(shape, gebco_bathy_m, dtype=np.float32)
        gebco_path = tmpdir / "gebco.tif"
        _write_raster(gebco_path, gebco_arr, "float32", np.nan, transform)

        known_mdt_m = 0.4336  # magnitude seen on tile 691; local MSL = MDT here (no offset)
        msl_stations = (np.array([[9.9, 49.9], [10.1, 50.1]]), np.full(2, known_mdt_m))

        combined, info = build_combined_elevation(
            dem_path, mask_path, gebco_path, msl_stations, knn=2, idw_power=3.0,
            surface_settings={"method": "filled", "bank_search_px": 200, "smooth_window_m": 500.0,
                              "mouth_efold_m": 2000.0},
            min_bathymetry_m=-50.0,
        )

        assert np.isclose(info["msl_m_min"], known_mdt_m, atol=1e-6), info["msl_m_min"]
        ocean_value = combined[0, 0]
        expected_added = gebco_bathy_m + known_mdt_m
        expected_subtracted = gebco_bathy_m - known_mdt_m
        assert np.isclose(ocean_value, expected_added, atol=1e-3), (
            f"ocean elevation {ocean_value:.4f} doesn't match ADD convention "
            f"(expected {expected_added:.4f}) - got closer to SUBTRACT ({expected_subtracted:.4f})? "
            f"sign may be flipped."
        )
        assert not np.isclose(ocean_value, expected_subtracted, atol=1e-3), (
            "ocean elevation matches the SUBTRACTED value - MDT sign is flipped!"
        )
        print(f"PASS: GEBCO {gebco_bathy_m} m + MDT {known_mdt_m:+.4f} m = {ocean_value:.4f} m (ADD confirmed)")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    print()


def main() -> None:
    test_elevation_mdt_is_added_not_subtracted()
    print("All MDT sign-convention validation checks passed.")


if __name__ == "__main__":
    main()
