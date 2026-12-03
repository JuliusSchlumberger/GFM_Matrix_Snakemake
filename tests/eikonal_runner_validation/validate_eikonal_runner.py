"""Smoke-test eikonal_runner.run_eikonal_python on a synthetic int16-encoded tile."""

import shutil
import sys
import tempfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from affine import Affine
from shapely.geometry import Point

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from eikonal_runner import compute_tile_lake_river_surface, run_eikonal_python  # noqa: E402
from rasters import (  # noqa: E402
    decode_waterdepth_cm, encode_dem_cm, encode_friction_int16, encode_waterlevel_cm, save_lake_river_surface,
)


# Local MSL at the DEM datum zero, as these synthetic tiles assume.
ZERO_MSL = (np.zeros((1, 2)), np.zeros(1))
SURFACE_SETTINGS = {"method": "monotone", "bank_search_px": 200, "smooth_window_m": 500.0, "mouth_efold_m": 2000.0}


def _surface_kwargs(dem_path: Path, mask_path: Path) -> dict:
    # The tile's lake_river_surface.tif, as rule compute_lake_river_surface writes it.
    path = dem_path.with_name("lake_river_surface.tif")
    surface, sea_distance, _ = compute_tile_lake_river_surface(dem_path, mask_path, ZERO_MSL, k=1, idw_power=2.0,
                                                               settings=SURFACE_SETTINGS)
    save_lake_river_surface(dem_path, surface, sea_distance, path, {"driver": "GTiff", "compression": "zstd", "predictor": 3},
                            SURFACE_SETTINGS)
    return {"lake_river_surface_path": path, "lake_river_surface_settings": SURFACE_SETTINGS}

def _write_int16_raster(path: Path, encoded: np.ndarray, transform: Affine, nodata=None) -> None:
    profile = {
        "driver": "GTiff", "dtype": "int16", "count": 1,
        "height": encoded.shape[0], "width": encoded.shape[1],
        "transform": transform, "crs": "EPSG:4326", "nodata": nodata,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(encoded.astype(np.int16), 1)


def test_run_eikonal_python_end_to_end_on_synthetic_tile() -> None:
    print("=== run_eikonal_python: full synthetic tile, real on-disk encoding conventions ===")
    tmpdir = Path(tempfile.mkdtemp(prefix="eikonal_runner_test_"))
    try:
        m, n = 10, 12
        transform = Affine(0.0003, 0, 10.0, 0, -0.0003, 50.0)

        dem_m = np.full((m, n), 3.0, dtype=np.float64)
        mask = np.zeros((m, n), dtype=np.uint8)
        mask[:, :3] = 1
        dem_m = np.where(mask == 1, 0.0, dem_m)  # ocean at 0 m, as extract_dem writes it
        friction = np.full((m, n), 0.0005, dtype=np.float64)  # Manning's n/100

        dem_path = tmpdir / "dem.tif"
        mask_path = tmpdir / "mask.tif"
        friction_path = tmpdir / "friction.tif"
        _write_int16_raster(dem_path, encode_dem_cm(dem_m), transform)
        _write_int16_raster(mask_path, mask.astype(np.int16), transform)
        _write_int16_raster(friction_path, encode_friction_int16(friction), transform)

        boundaries_gdf = gpd.GeoDataFrame(
            {"SLR_0": encode_waterlevel_cm(np.array([1.2]))},
            geometry=[Point(10.0002, 49.9985)],
            crs="EPSG:4326",
        )
        boundaries_path = tmpdir / "boundaries_RP100_SLR_0.gpkg"
        boundaries_gdf.to_file(boundaries_path, driver="GPKG")

        output_path = tmpdir / "waterdepth_RP100_SLR_0.tif"

        diagnostics = run_eikonal_python(
            dem_path, mask_path, friction_path, output_path,
            k=5, variable="SLR_0", idw_power=2.0,
            friction_scale_factor=1.0, boundaries_path=boundaries_path,
            ocean_code=1, river_code=None, msl_stations=ZERO_MSL, **_surface_kwargs(dem_path, mask_path),
        )

        assert output_path.exists(), "run_eikonal_python did not write an output raster"
        assert diagnostics["n_wet_cells"] > 0

        with rasterio.open(output_path) as src:
            encoded = src.read(1)
        waterdepth = decode_waterdepth_cm(encoded)
        finite = waterdepth[np.isfinite(waterdepth)]
        assert finite.size > 0, "output raster is entirely nodata"
        assert finite.min() >= 0.0, f"negative water depth: {finite.min()}"
        assert finite.max() < 50.0, f"implausible max water depth {finite.max()}m - likely a units/decode bug"

        print(f"  wrote {output_path}: {int((waterdepth > 0).sum())} flooded cell(s) of {waterdepth.size}, "
              f"max depth {finite.max():.3f} m")
        print("PASS: run_eikonal_python completed end to end with a decodable, bounded, plausible result")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    print()


def test_run_eikonal_python_friction_scale_factor_is_applied() -> None:
    """A higher friction_scale_factor must flood fewer cells (eikonal monotonicity)."""
    print("=== run_eikonal_python: friction_scale_factor actually changes the result ===")
    tmpdir = Path(tempfile.mkdtemp(prefix="eikonal_runner_scale_test_"))
    try:
        # Long, gently rising domain: on a small flat one everything floods regardless.
        m, n = 15, 60
        transform = Affine(0.0003, 0, 10.0, 0, -0.0003, 50.0)
        dem_m = np.tile(np.linspace(0.5, 3.0, n), (m, 1)).astype(np.float64)
        mask = np.zeros((m, n), dtype=np.uint8)
        mask[:, :3] = 1
        dem_m = np.where(mask == 1, 0.0, dem_m)
        friction = np.full((m, n), 0.02, dtype=np.float64)

        dem_path = tmpdir / "dem.tif"
        mask_path = tmpdir / "mask.tif"
        friction_path = tmpdir / "friction.tif"
        _write_int16_raster(dem_path, encode_dem_cm(dem_m), transform)
        _write_int16_raster(mask_path, mask.astype(np.int16), transform)
        _write_int16_raster(friction_path, encode_friction_int16(friction), transform)

        boundaries_gdf = gpd.GeoDataFrame(
            {"SLR_0": encode_waterlevel_cm(np.array([2.0]))},
            geometry=[Point(10.0002, 49.9985)],
            crs="EPSG:4326",
        )
        boundaries_path = tmpdir / "boundaries_RP100_SLR_0.gpkg"
        boundaries_gdf.to_file(boundaries_path, driver="GPKG")

        surface_kwargs = _surface_kwargs(dem_path, mask_path)

        def run(scale_factor: float) -> np.ndarray:
            out_path = tmpdir / f"waterdepth_scale_{scale_factor}.tif"
            run_eikonal_python(
                dem_path, mask_path, friction_path, out_path,
                k=5, variable="SLR_0", idw_power=2.0,
                boundaries_path=boundaries_path, ocean_code=1,
                friction_scale_factor=scale_factor, msl_stations=ZERO_MSL, **surface_kwargs,
            )
            with rasterio.open(out_path) as src:
                return decode_waterdepth_cm(src.read(1))

        wd_normal = run(1.0)
        wd_expensive = run(200.0)

        n_flooded_normal = int((wd_normal > 0).sum())
        n_flooded_expensive = int((wd_expensive > 0).sum())
        print(f"  scale=1.0: {n_flooded_normal} flooded cell(s); scale=200.0: {n_flooded_expensive} flooded cell(s)")
        assert n_flooded_expensive < n_flooded_normal, (
            f"higher friction_scale_factor did not flood STRICTLY fewer cells "
            f"({n_flooded_expensive} vs {n_flooded_normal}) - the multiplier may not be reaching the "
            f"actual solve (monotonicity: raising friction anywhere can only lower or hold eikonal "
            f"solution values, never raise them, so a real 200x increase should visibly shrink the extent)."
        )
        print("PASS: a 200x higher friction_scale_factor floods strictly fewer cells than the baseline "
              "(confirms the multiplier genuinely reaches the actual solve)")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    print()


def main() -> None:
    test_run_eikonal_python_end_to_end_on_synthetic_tile()
    test_run_eikonal_python_friction_scale_factor_is_applied()
    print("All eikonal_runner.py validation checks passed.")


if __name__ == "__main__":
    main()
