"""Test connectivity_tiling._native_cells against DeltaDTM's real latitude-dependent resolution.

DeltaDTM's longitude pixel size coarsens with latitude (1 arcsec below ~50 deg, 1.5 at
50-60, up to 5 at 80-85; see tiles.py `_mosaic_mask_for_trim`), while the old fixed
_DEG_TO_NATIVE_PX=3600 assumption applied the equatorial pixel count everywhere,
overestimating high-latitude cell counts by 1.5-2x (measured against real DeltaDTM
tiles at 55-60 deg N during the GFM session that logged this TODO). _native_cells now
reads each latitude row's real pixel size from an indexed tile instead.
"""

import sys
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from connectivity_tiling import _DEG_TO_NATIVE_PX, _native_cells, _native_pixel_size_deg  # noqa: E402


def _write_tile(path: Path, px_x_deg: float, px_y_deg: float, origin=(0.0, 1.0)) -> None:
    transform = Affine.translation(*origin) * Affine.scale(px_x_deg, -px_y_deg)
    with rasterio.open(
        path, "w", driver="GTiff", height=2, width=2, count=1, dtype="uint8",
        crs="EPSG:4326", transform=transform,
    ) as dst:
        dst.write_band(1, np.zeros((2, 2), dtype="uint8"))


def _mask_index(tmp_path: Path) -> dict[str, Path]:
    equator = tmp_path / "N00E000.tif"
    high_lat = tmp_path / "N56E000.tif"
    _write_tile(equator, 1.0 / 3600.0, 1.0 / 3600.0, origin=(0.0, 1.0))
    _write_tile(high_lat, 1.0 / 2400.0, 1.0 / 3600.0, origin=(0.0, 57.0))  # 1.5 arcsec in x, like real N56*
    return {"N00E000": equator, "N56E000": high_lat}


def test_native_pixel_size_deg_reads_the_real_coarsened_x_resolution(tmp_path: Path) -> None:
    print("=== _native_pixel_size_deg: reads real per-tile resolution instead of a fixed constant ===")
    mask_index = _mask_index(tmp_path)
    cache: dict[int, tuple[float, float]] = {}
    px_x, px_y = _native_pixel_size_deg(56, mask_index, cache)
    assert abs(px_x - 1.0 / 2400.0) < 1e-12, px_x
    assert abs(px_y - 1.0 / 3600.0) < 1e-12, px_y
    assert 56 in cache, "result must be cached by latitude row"
    print(f"PASS: lat row 56 resolves to (dx={px_x:.6f}, dy={px_y:.6f}) deg/px, matching the indexed tile")
    print()


def test_native_pixel_size_deg_falls_back_when_no_tile_is_indexed(tmp_path: Path) -> None:
    print("=== _native_pixel_size_deg: falls back to the equatorial default with no coverage ===")
    mask_index = _mask_index(tmp_path)
    cache: dict[int, tuple[float, float]] = {}
    px_x, px_y = _native_pixel_size_deg(85, mask_index, cache)
    assert px_x == px_y == 1.0 / _DEG_TO_NATIVE_PX, (px_x, px_y)
    print("PASS: an unindexed latitude row falls back to the 1 arcsec equatorial default")
    print()


def test_native_cells_matches_the_old_constant_at_the_equator(tmp_path: Path) -> None:
    print("=== _native_cells: unchanged at the equator (1 arcsec both axes) ===")
    mask_index = _mask_index(tmp_path)
    cache: dict[int, tuple[float, float]] = {}
    cells = _native_cells((0.0, 0.0, 1.0, 1.0), mask_index, cache)
    assert abs(cells - 3600.0 * 3600.0) < 1e-6, cells
    print(f"PASS: a 1x1 deg bbox at the equator still estimates {cells:,.0f} native cells")
    print()


def test_native_cells_drops_with_the_real_high_latitude_resolution(tmp_path: Path) -> None:
    print("=== _native_cells: the latitude fix lowers the high-latitude estimate (was overcounted 1.5x) ===")
    mask_index = _mask_index(tmp_path)
    cache: dict[int, tuple[float, float]] = {}
    cells = _native_cells((0.0, 56.0, 1.0, 57.0), mask_index, cache)
    old_estimate = 1.0 * _DEG_TO_NATIVE_PX * 1.0 * _DEG_TO_NATIVE_PX
    assert abs(cells - 2400.0 * 3600.0) < 1e-6, cells
    assert cells < old_estimate, (cells, old_estimate)
    print(f"PASS: a 1x1 deg bbox at 56-57N estimates {cells:,.0f} cells, "
          f"{old_estimate / cells:.2f}x lower than the old fixed-constant estimate ({old_estimate:,.0f})")
    print()


def main() -> None:
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        test_native_pixel_size_deg_reads_the_real_coarsened_x_resolution(tmp)
        test_native_pixel_size_deg_falls_back_when_no_tile_is_indexed(tmp)
        test_native_cells_matches_the_old_constant_at_the_equator(tmp)
        test_native_cells_drops_with_the_real_high_latitude_resolution(tmp)
    print("All _native_cells validation checks passed.")


if __name__ == "__main__":
    main()
