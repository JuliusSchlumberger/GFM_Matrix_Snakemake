"""Delta flood extent: a tile without one SLR result is refused; the SLR year carries land motion."""

import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "case_studies" / "global_deltas"))
import add_slr_year_column  # noqa: E402
import compute_delta_flood_extent as cdfe  # noqa: E402
import pandas as pd  # noqa: E402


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


def test_slr_year_adds_each_deltas_land_motion_and_needs_the_column() -> None:
    traj = pd.DataFrame({"SSP2_p50": [0.0, 150.0, 500.0]}, index=pd.Index([2020, 2050, 2100], name="year"))
    rows = pd.DataFrame({"delta_id": [1, 2], "ssp_scenario": ["ssp245", "ssp245"],
                         "waterlevel_name": ["SLR_300", "SLR_300"], "land_motion_mm_per_yr": [0.0, 2.0]})
    years = add_slr_year_column.add_year_column(rows, traj, {"SSP2": 245})["year_slr_reached_median"]
    assert years.tolist() == pytest.approx([2050.0 + 150.0 / 350.0 * 50.0, 2060.0])  # sinking: 11 years earlier
    with pytest.raises(ValueError, match="rerun compute_delta_flood_extent"):
        add_slr_year_column.add_year_column(rows.drop(columns="land_motion_mm_per_yr"), traj, {"SSP2": 245})
