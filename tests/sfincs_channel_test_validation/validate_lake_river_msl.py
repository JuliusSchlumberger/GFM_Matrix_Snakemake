"""SFINCS elevation on the 2020 local MSL: GEBCO lifted onto it, lakes/rivers floored at or flat on it."""

import sys
from pathlib import Path

import numpy as np
import rasterio

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))

from build_elevation import build_combined_elevation  # noqa: E402

LAND, OCEAN, LAKE, RIVER = 0, 1, 2, 3
MSL_M = 0.55
MSL_STATIONS = (np.array([[9.9, 49.9], [10.1, 50.1]]), np.full(2, MSL_M))


def _write_raster(path: Path, arr: np.ndarray, dtype: str, nodata) -> None:
    transform = rasterio.Affine(0.0003, 0, 10.0, 0, -0.0003, 50.0)
    with rasterio.open(path, "w", driver="GTiff", dtype=dtype, count=1, height=arr.shape[0], width=arr.shape[1],
                       transform=transform, crs="EPSG:4326", nodata=nodata) as dst:
        dst.write(arr.astype(dtype), 1)


def _tile(tmp_path: Path, land_m: float = 3.0) -> tuple[Path, Path, Path, np.ndarray]:
    shape = (6, 40)
    mask = np.zeros(shape, dtype=np.float32)
    mask[:, :24] = OCEAN
    mask[2, 24:36] = RIVER
    mask[4:6, 36:40] = LAKE
    _write_raster(tmp_path / "dem.tif", np.full(shape, land_m * 100), "int16", -9999)
    _write_raster(tmp_path / "mask.tif", mask, "float32", None)
    _write_raster(tmp_path / "gebco.tif", np.full(shape, -5.0, dtype=np.float32), "float32", np.nan)
    return tmp_path / "dem.tif", tmp_path / "mask.tif", tmp_path / "gebco.tif", mask


def test_gebco_is_clamped_relative_to_msl_then_lifted_onto_it(tmp_path: Path) -> None:
    dem, mask_path, gebco, mask = _tile(tmp_path)
    combined, info = build_combined_elevation(dem, mask_path, gebco, MSL_STATIONS, 2, 3.0, min_bathymetry_m=-4.0)
    assert np.allclose(combined[:, 0], -4.0 + MSL_M)       # far from land: clamp, then + MSL
    assert info["n_floored"] == int((mask == OCEAN).sum())


def test_msl_surface_puts_every_lake_and_river_pixel_at_local_msl(tmp_path: Path) -> None:
    dem, mask_path, gebco, mask = _tile(tmp_path)
    flat, _ = build_combined_elevation(dem, mask_path, gebco, MSL_STATIONS, 2, 3.0, lake_river_surface="msl")
    filled, _ = build_combined_elevation(dem, mask_path, gebco, MSL_STATIONS, 2, 3.0)
    water = np.isin(mask, (LAKE, RIVER))
    assert np.allclose(flat[water], MSL_M)
    assert (filled[water] >= MSL_M - 1e-6).all()            # bank-derived surface floored at MSL
    land = mask == LAND
    assert np.allclose(flat[land], filled[land])


def _ridge_tile(tmp_path: Path) -> tuple[Path, Path, Path, np.ndarray]:
    # Land rising inland, a ridge wider than the 500 m window across the tile (a sill in the filled
    # surface), a river from the sea through it, and a lake not connected to the sea.
    shape = (40, 140)
    mask = np.zeros(shape, dtype=np.float32)
    mask[:, :10] = OCEAN
    mask[20, 10:130] = RIVER
    mask[5:8, 132:138] = LAKE
    land = np.broadcast_to(0.8 + 0.03 * np.arange(shape[1]), shape).copy()
    land[:, 60:90] += 4.0
    _write_raster(tmp_path / "dem.tif", np.round(land * 100), "int16", -9999)
    _write_raster(tmp_path / "mask.tif", mask, "float32", None)
    _write_raster(tmp_path / "gebco.tif", np.full(shape, -5.0, dtype=np.float32), "float32", np.nan)
    return tmp_path / "dem.tif", tmp_path / "mask.tif", tmp_path / "gebco.tif", mask


def test_carved_channel_never_falls_going_upstream_and_stays_below_filled(tmp_path: Path) -> None:
    dem, mask_path, gebco, mask = _ridge_tile(tmp_path)
    filled, _ = build_combined_elevation(dem, mask_path, gebco, MSL_STATIONS, 2, 3.0)
    carved, info = build_combined_elevation(dem, mask_path, gebco, MSL_STATIONS, 2, 3.0, lake_river_surface="carved")
    assert np.diff(filled[20, 10:130]).min() < -1.0            # the ridge is a sill in the filled surface
    assert np.diff(carved[20, 10:130]).min() >= -1e-6
    water = np.isin(mask, (LAKE, RIVER))
    assert (carved[water] <= filled[water] + 1e-6).all() and (carved[water] >= MSL_M - 1e-6).all()
    assert info["n_lake_river_sea_connected"] == 120 and info["n_lake_river_lowered"] > 0


def test_carved_mouth_sits_at_local_msl_and_unconnected_lakes_stay_filled(tmp_path: Path) -> None:
    dem, mask_path, gebco, mask = _ridge_tile(tmp_path)
    filled, _ = build_combined_elevation(dem, mask_path, gebco, MSL_STATIONS, 2, 3.0)
    carved, _ = build_combined_elevation(dem, mask_path, gebco, MSL_STATIONS, 2, 3.0, lake_river_surface="carved")
    assert np.isclose(carved[20, 10], MSL_M, atol=1e-4)
    lake = mask == LAKE
    assert np.allclose(carved[lake], filled[lake])
    land = mask == LAND
    assert np.allclose(carved[land], filled[land])


def test_carved_never_rises_above_filled_where_local_msl_falls_inland(tmp_path: Path) -> None:
    dem, mask_path, gebco, mask = _tile(tmp_path, land_m=-1.0)  # banks below sea level: filled = local MSL
    stations = (np.array([[9.9, 49.9], [10.1, 50.1]]), np.array([0.9, 0.2]))
    filled, _ = build_combined_elevation(dem, mask_path, gebco, stations, 2, 3.0)
    carved, _ = build_combined_elevation(dem, mask_path, gebco, stations, 2, 3.0, lake_river_surface="carved")
    river = mask == RIVER
    assert np.ptp(filled[river]) > 0.005                        # local MSL does vary along the river
    assert (carved[river] <= filled[river] + 1e-9).all()


def test_filled_surface_below_msl_banks_sits_at_msl(tmp_path: Path) -> None:
    dem, mask_path, gebco, mask = _tile(tmp_path, land_m=-1.0)  # subsided banks below sea level
    filled, info = build_combined_elevation(dem, mask_path, gebco, MSL_STATIONS, 2, 3.0)
    water = np.isin(mask, (LAKE, RIVER))
    assert np.allclose(filled[water], MSL_M) and info["n_lake_river_at_msl"] == int(water.sum())
