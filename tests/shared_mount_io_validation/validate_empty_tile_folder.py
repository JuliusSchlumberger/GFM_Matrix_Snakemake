"""build_deltadtm_vrt raises on a missing or empty tile folder instead of skipping the VRT."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "preparation"))
import build_deltadtm_vrt  # noqa: E402


def test_a_missing_or_empty_tile_folder_raises(tmp_path: Path) -> None:
    vrt = tmp_path / "deltadtm.vrt"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        build_deltadtm_vrt._build_vrt(tmp_path / "missing", vrt, resample_alg="bilinear")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="no \\*.tif tiles"):
        build_deltadtm_vrt._build_vrt(tmp_path / "empty", vrt, resample_alg="bilinear")
    assert not vrt.exists()
