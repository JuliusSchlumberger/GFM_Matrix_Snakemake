"""Tiles exchange water with the tiles of their component that share a side with them."""

import sys
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import box

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tiles import edge_partners, hop_partners  # noqa: E402


@pytest.fixture
def grid() -> gpd.GeoDataFrame:
    # 0 and 1 share a side; 2 sits on 0 and touches 1 at a corner; 3 is another component next to 1
    # and 2; 4 shares part of 1's east side.
    rows = [(0, 0, 1, (0, 0, 1, 1)), (1, 0, 1, (1, 0, 2, 1)), (2, 1, 1, (0, 1, 1, 2)), (3, 1, 2, (1, 1, 2, 2)),
            (4, 1, 1, (2, 0, 3, 0.5))]
    return gpd.GeoDataFrame({"tile_id": [r[0] for r in rows], "hop_distance": [r[1] for r in rows],
                             "component_id": [r[2] for r in rows]},
                            geometry=[box(*r[3]) for r in rows], crs="EPSG:4326")


def test_partners_share_a_side_within_their_component(grid: gpd.GeoDataFrame) -> None:
    assert edge_partners(grid) == {0: [1, 2], 1: [0, 4], 2: [0], 3: [], 4: [1]}


def test_hop_partners_split_into_one_hop_lower_and_the_same_hop(grid: gpd.GeoDataFrame) -> None:
    lower, same = hop_partners(grid)
    assert lower == {0: [], 1: [], 2: [0], 3: [], 4: [1]}
    assert same == {0: [1], 1: [0], 2: [], 3: [], 4: []}


def test_overlapping_tiles_are_partners(grid: gpd.GeoDataFrame) -> None:
    grid.loc[grid.tile_id == 2, "geometry"] = box(0, 0.9, 0.9, 2)
    assert edge_partners(grid)[2] == [0]


def test_a_grid_without_components_is_refused(grid: gpd.GeoDataFrame) -> None:
    with pytest.raises(KeyError, match="component_id"):
        edge_partners(grid.drop(columns="component_id"))
