"""The partition mock cuts overlaps at their middle, keeps sea margins off owned cells and finds the cuts."""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "studies" / "tile_partition"))
import build_partition_mock as mock  # noqa: E402

RES = 0.01


def _window(bounds: np.ndarray, owners: list[int], x0: float = -0.05, y1: float = 1.05,
            nx: int = 210, ny: int = 110) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    owner = mock.owner_raster(bounds, np.array(owners), x0, y1, nx, ny, RES)
    lon = x0 + (np.arange(nx) + 0.5) * RES
    lat = y1 - (np.arange(ny) + 0.5) * RES
    return owner, lon, lat


def test_a_forced_overlap_splits_at_its_middle_along_its_whole_length() -> None:
    owner, lon, lat = _window(np.array([[0.0, 0.0, 1.2, 1.0], [0.8, 0.0, 2.0, 1.0]]), [1, 2])
    inside = (lat > 0) & (lat < 1)
    for rows in (np.flatnonzero(inside)[[0, -1]], np.flatnonzero(inside)):  # the outer rows bend nowhere
        assert (owner[np.ix_(rows, np.flatnonzero((lon > 0.8) & (lon < 0.99)))] == 1).all()
        assert (owner[np.ix_(rows, np.flatnonzero((lon > 1.01) & (lon < 1.2)))] == 2).all()
    assert (owner[np.ix_(np.flatnonzero(inside), np.flatnonzero(lon > 2.0))] == -1).all()


def test_a_box_inside_another_cedes_its_cells_to_it() -> None:
    owner, _, _ = _window(np.array([[0.0, 0.0, 2.0, 1.0], [0.5, 0.2, 1.0, 0.6]]), [1, 2])
    assert 2 not in np.unique(owner) and (owner == 1).sum() > 0


def test_the_sea_margin_takes_only_unowned_cells_within_its_radius() -> None:
    owner = np.full((20, 20), -1, dtype=np.int32)
    owner[5:15, 5:10] = 1
    owner[5:15, 10:15] = 2
    margin = mock.sea_margin(owner, 1, radius_cols=2, radius_rows=2)
    assert not (margin & (owner >= 0)).any()
    rows, cols = np.nonzero(margin)
    assert rows.min() == 3 and rows.max() == 16 and cols.min() == 3 and cols.max() <= 11


def test_shared_faces_measure_the_cut_between_two_tiles() -> None:
    owner, _, _ = _window(np.array([[0.0, 0.0, 1.2, 1.0], [0.8, 0.0, 2.0, 1.0]]), [1, 2])
    faces = mock.shared_faces(owner, 1.05, RES)
    assert faces[["a", "b"]].values.tolist() == [[1, 2]]
    assert abs(faces["length_km"].iloc[0] - mock.KM_PER_DEG) < 2 * RES * mock.KM_PER_DEG


def test_tiles_match_their_domains_by_centre_with_or_without_the_sea_pad() -> None:
    domains = gpd.GeoDataFrame({"component_id": [7, 7, 8]},
                               geometry=[box(0, 0, 1, 1), box(2, 0, 3, 1), box(5, 5, 6, 6)], crs="EPSG:4326")
    pad = 20 / mock.KM_PER_DEG
    tiles = gpd.GeoDataFrame({"tile_id": [10, 11], "component_id": [7, 7], "hop_distance": [0, 1]},
                             geometry=[box(-pad, -pad, 1 + pad, 1 + pad), box(2, 0, 3, 1)], crs="EPSG:4326")
    assert mock.match_tiles(domains, tiles).tolist() == [10, 11, -1]


def test_the_partition_owns_every_cell_once_and_finds_one_exchange_edge() -> None:
    pieces = gpd.GeoDataFrame({"component_id": [3, 3]},
                              geometry=[box(0.0, 0.0, 1.2, 1.0), box(0.8, 0.0, 2.0, 1.0)], crs="EPSG:4326")
    part = mock.build_partition(pieces, np.array([10, 11]), margin_km=2.0, res_deg=RES)
    assert sorted(part["cells"]) == [10, 11]
    owned_10, owned_11 = part["cells"][10][0], part["cells"][11][0]
    assert abs(owned_10 - owned_11) <= 2 * 100  # the 0.4 deg band split in two equal halves (+- a column)
    assert part["cells"][10][1] > 0 and part["cells"][11][1] > 0
    assert part["edges"][["a", "b"]].values.tolist() == [[10, 11]]
    x0, _, x1, _ = part["bounds"][10]
    # The margin widens it seaward; the cut bounds it at 1.0 but for the margin's corner cells beyond.
    assert x0 < 0.0 and 1.0 - 1e-9 <= x1 <= 1.0 + 2 * RES + 1e-9


def test_exchange_layers_count_steps_from_the_hop0_tiles() -> None:
    tiles = pd.DataFrame({"hop_distance": [0, 0, 1, 2]}, index=[1, 2, 3, 4])
    edges = pd.DataFrame({"a": [1, 2], "b": [2, 3]})
    layers = mock.exchange_layers(tiles, edges)
    assert layers.loc[[1, 2, 3]].tolist() == [0.0, 0.0, 1.0] and np.isnan(layers.loc[4])
