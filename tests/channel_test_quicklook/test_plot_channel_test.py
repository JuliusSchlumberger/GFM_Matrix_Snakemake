import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))

from plot_channel_test import depth_difference, plot_tile  # noqa: E402


def _write_depth(path: Path, depth: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", dtype="float32", count=1, height=depth.shape[0],
                       width=depth.shape[1], transform=rasterio.Affine(30, 0, 500000, 0, -30, 6000000),
                       crs="EPSG:32631", nodata=np.nan) as dst:
        dst.write(depth.astype(np.float32), 1)


def test_difference_counts_dry_as_zero_and_both_dry_as_nodata() -> None:
    control = np.array([[np.nan, 1.0, np.nan]])
    test = np.array([[0.5, 1.5, np.nan]])
    diff = depth_difference(control, test)
    assert np.allclose(diff[0, :2], [0.5, 0.5])
    assert np.isnan(diff[0, 2])


def test_quicklook_writes_one_png_per_tile(tmp_path: Path) -> None:
    depth = np.full((40, 50), np.nan, dtype=np.float32)
    depth[:, :20] = 1.0
    _write_depth(tmp_path / "control" / "7" / "sfincs_model" / "hmax_subgrid.tif", depth)
    depth[10, 20:40] = 0.8
    _write_depth(tmp_path / "msl_wet" / "7" / "sfincs_model" / "hmax_subgrid.tif", depth)
    out = plot_tile("7", tmp_path, tmp_path / "quicklook", "abc1234")
    assert out.exists() and out.stat().st_size > 0


def test_quicklook_compares_every_arm_with_control_and_needs_control_first(tmp_path: Path) -> None:
    depth = np.full((40, 50), np.nan, dtype=np.float32)
    depth[:, :20] = 1.0
    for arm in ("control", "msl_wet", "carved"):
        _write_depth(tmp_path / arm / "7" / "sfincs_model" / "hmax_subgrid.tif", depth)
    out = plot_tile("7", tmp_path, tmp_path / "quicklook", "abc1234", ("control", "msl_wet", "carved"))
    assert out.exists() and out.stat().st_size > 0
    with pytest.raises(ValueError):
        plot_tile("7", tmp_path, tmp_path / "quicklook", "abc1234", ("carved", "control"))
