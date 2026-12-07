"""Pin the chunk ID, alignment and empty-cell rules of tiles.build_chunk_grid.

Chunk IDs are shared by the Snakefile, the HPC postprocess jobs and the progress
checks; a change silently renames every merged chunk on disk.
"""

import sys
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from tiles import build_chunk_grid  # noqa: E402


def _tiles(*boxes):
    return gpd.GeoDataFrame({"tile_id": list(range(len(boxes)))}, geometry=[box(*b) for b in boxes], crs="EPSG:4326")


def test_ids_name_south_west_corner_in_all_hemispheres():
    grid = build_chunk_grid(_tiles((1, 1, 2, 2), (-4, 1, -3, 2), (1, -4, 2, -3), (-4, -4, -3, -3)), 5)
    assert sorted(grid["chunk_id"]) == ["N00E000", "N00W005", "S05E000", "S05W005"], grid["chunk_id"].tolist()
    print("PASS: chunk IDs name the south-west corner (N/S lat 2 digits, E/W lon 3 digits)")


def test_cells_align_to_chunk_size_and_bounds_match_geometry():
    grid = build_chunk_grid(_tiles((31.2, -9.7, 33.9, -8.1)), 5)
    assert grid["chunk_id"].tolist() == ["S10E030"]
    assert [float(v) for v in grid["bounds"].iloc[0]] == [30.0, -10.0, 35.0, -5.0]
    assert grid.geometry.iloc[0].equals(box(30, -10, 35, -5))
    assert grid.crs == "EPSG:4326"
    print("PASS: cells snap to multiples of chunk_size_deg; bounds == geometry box")


def test_a_projected_tile_grid_gets_the_degree_chunks_of_its_lonlat_footprint():
    # Two touching 5 km squares in British National Grid either side of its central meridian, 2 W.
    bng = gpd.GeoDataFrame({"tile_id": [0, 1]}, geometry=[box(395000, 400000, 400000, 405000),
                                                         box(400000, 400000, 405000, 405000)], crs="EPSG:27700")
    grid = build_chunk_grid(bng, 1)
    assert grid.crs.to_epsg() == 4326
    assert grid["chunk_id"].tolist() == build_chunk_grid(bng.to_crs("EPSG:4326"), 1)["chunk_id"].tolist()
    assert grid["chunk_id"].tolist() == ["N53W003", "N53W002"]


def test_cells_without_tiles_are_skipped():
    grid = build_chunk_grid(_tiles((0.5, 0.5, 1.0, 1.0), (20.5, 0.5, 21.0, 1.0)), 5)
    assert grid["chunk_id"].tolist() == ["N00E000", "N00E020"], grid["chunk_id"].tolist()
    print("PASS: cells that intersect no tile are dropped")


def test_tile_spanning_cells_yields_every_cell_in_x_then_y_order():
    grid = build_chunk_grid(_tiles((4, 4, 6, 6)), 5)
    assert grid["chunk_id"].tolist() == ["N00E000", "N05E000", "N00E005", "N05E005"], grid["chunk_id"].tolist()
    print("PASS: a tile crossing cell edges appears in every touched cell, ordered x then y")


def test_point_lookup_matches_grid_ids():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "validation"))
    import numpy as np
    from _chunks import _postprocess_chunk_id
    rng = np.random.default_rng(1)
    for lon, lat in rng.uniform([-179.9, -79.9], [179.9, 79.9], size=(500, 2)):
        grid = build_chunk_grid(_tiles((lon - 0.01, lat - 0.01, lon + 0.01, lat + 0.01)), 5)
        cell = grid[grid.geometry.contains(box(lon - 0.001, lat - 0.001, lon + 0.001, lat + 0.001))]
        if len(cell) == 1:  # points near a cell edge span 2 cells
            assert _postprocess_chunk_id(lon, lat, 5) == cell["chunk_id"].iloc[0], (lon, lat)
    print("PASS: point-to-chunk lookup (validation/_chunks) agrees with build_chunk_grid IDs")


def _run(tmp_path: Path, merged: list[str]) -> dict:
    # Tiles in N50E000 and N50E005; the scored bbox also covers N50W005, which has none.
    _tiles((1, 51, 2, 52), (6, 51, 7, 52)).to_file(tmp_path / "tiles.gpkg")
    chunks = tmp_path / "merged" / "chunks"
    chunks.mkdir(parents=True)
    for chunk_id in merged:
        (chunks / f"waterdepth_{chunk_id}_RP100_SLR_0.tif").touch()
    return {"tile_grid": {"path": str(tmp_path / "tiles.gpkg")},
            "postprocessing": {"chunk_size_deg": 5, "merged_outputs": str(tmp_path / "merged")},
            "boundary_conditions": {"return_periods": [100], "waterlevel_names": ["SLR_0"]},
            "adaptation": {"slr_intensities": []}}


def test_scored_chunks_are_the_tile_grid_chunks_and_a_missing_merge_raises(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "validation"))
    from _chunks import _chunks_overlapping_bbox
    bbox = [-4.0, 50.5, 9.0, 54.0]
    cfg = _run(tmp_path, ["N50E000", "N50E005"])
    assert [p.name for p in _chunks_overlapping_bbox(cfg, bbox, "RP100", "SLR_0")] == [
        "waterdepth_N50E000_RP100_SLR_0.tif", "waterdepth_N50E005_RP100_SLR_0.tif"]
    (tmp_path / "merged" / "chunks" / "waterdepth_N50E005_RP100_SLR_0.tif").unlink()
    with pytest.raises(FileNotFoundError, match="1 merged chunk.*waterdepth_N50E005_RP100_SLR_0.tif"):
        _chunks_overlapping_bbox(cfg, bbox, "RP100", "SLR_0")
    with pytest.raises(ValueError, match="RP1000 SLR_0 is not modelled"):
        _chunks_overlapping_bbox(cfg, bbox, "RP1000", "SLR_0")


def main():
    test_ids_name_south_west_corner_in_all_hemispheres()
    test_cells_align_to_chunk_size_and_bounds_match_geometry()
    test_cells_without_tiles_are_skipped()
    test_tile_spanning_cells_yields_every_cell_in_x_then_y_order()
    test_point_lookup_matches_grid_ids()
    print("\nAll chunk grid checks passed.")


if __name__ == "__main__":
    main()
