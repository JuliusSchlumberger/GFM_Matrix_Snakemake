"""Test the latitude limits of connectivity_tiling.load_raw_tile_index."""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from connectivity_tiling import load_raw_tile_index  # noqa: E402


@pytest.fixture
def mask_dir(tmp_path: Path) -> Path:
    for coord in ("S61W045", "S60W028", "N00E000", "N79E010", "N80E010", "N83W030"):
        (tmp_path / f"mask_{coord}.tif").touch()
    return tmp_path


def test_tiles_inside_the_limits_are_kept_and_beyond_dropped(mask_dir: Path) -> None:
    tiles = load_raw_tile_index(mask_dir, -60, 80)
    assert sorted(tiles["lat"]) == [-60, 0, 79]
    assert list(tiles.index) == [0, 1, 2]
    assert tiles.total_bounds[1] >= -60 and tiles.total_bounds[3] <= 80


def test_global_limits_keep_every_tile(mask_dir: Path) -> None:
    assert len(load_raw_tile_index(mask_dir, -90, 90)) == 6


@pytest.mark.parametrize("limits", [(-60.5, 80), (80, -60)])
def test_fractional_or_reversed_limits_raise(mask_dir: Path, limits: tuple) -> None:
    with pytest.raises(ValueError, match="latitude limits"):
        load_raw_tile_index(mask_dir, *limits)
