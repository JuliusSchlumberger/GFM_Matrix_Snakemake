"""compute_delta_flood_extent refuses to score a delta whose tile lacks one SLR's result."""

import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "case_studies" / "global_deltas"))
import compute_delta_flood_extent as cdfe  # noqa: E402


def _depth_tile(model_outputs: Path, tile_id: int, slr: str) -> None:
    results = model_outputs / str(tile_id) / "results"
    results.mkdir(parents=True, exist_ok=True)
    west = 10.0 + 0.04 * (tile_id - 1)  # tiles side by side on one 0.01 deg grid
    with rasterio.open(results / f"waterdepth_{cdfe.RETURN_PERIOD}_{slr}.tif", "w", driver="GTiff", dtype="float32",
                       count=1, height=4, width=4, crs="EPSG:4326",
                       transform=Affine(0.01, 0, west, 0, -0.01, 50.0)) as dst:
        dst.write(np.full((4, 4), 0.5, dtype=np.float32), 1)


def test_a_tile_without_one_slr_result_raises_instead_of_dropping_out(tmp_path: Path) -> None:
    for tile_id, slr in ((1, "SLR_0"), (1, "SLR_500"), (2, "SLR_0")):
        _depth_tile(tmp_path, tile_id, slr)
    # (tile_id, row_off, col_off, n_rows, n_cols, src_r0, src_c0) on an 8 x 4 merge grid
    geometry = [(1, 0, 0, 4, 4, 0, 0), (2, 0, 4, 4, 4, 0, 0)]
    assert np.allclose(cdfe.merge_in_memory(tmp_path, "SLR_0", 8, 4, geometry), 0.5)
    with pytest.raises(FileNotFoundError, match="tile 2"):
        cdfe.merge_in_memory(tmp_path, "SLR_500", 8, 4, geometry)
