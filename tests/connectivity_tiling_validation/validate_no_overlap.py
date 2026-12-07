"""Connectivity tiling on DeltaDTM-like tiles: domains only touch, they never overlap.

Tiles are 1/200 deg (native cells) on a 1/50 deg coarse grid, as in validate_split_merge.py.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from connectivity_tiling import (  # noqa: E402
    ConnectivityConfig, Domain, build_connectivity_graph, connected_components, load_raw_tile_index,
    merge_small_domains_tiered, overlapping_pairs, pad_hop0_domains_bbox, split_component_to_budget, split_components,
)
from earth import KM_PER_DEG, M_PER_DEG  # noqa: E402
from tiles import _scan_mask_dir  # noqa: E402

NATIVE_PER_DEG, COARSE_PER_DEG = 200, 50
COARSE_DEG = 1 / COARSE_PER_DEG
LAND, OCEAN, MASK_NODATA, DEM_NODATA = 0, 1, 255, -9999.0


def _cfg(budget_cells: float, coarse_per_deg: float = COARSE_PER_DEG) -> ConnectivityConfig:
    return ConnectivityConfig(
        elev_threshold_m=30.0, ocean_code=OCEAN, coarse_resolution_m=M_PER_DEG / coarse_per_deg,
        strip_resolution_m=M_PER_DEG / COARSE_PER_DEG, strip_width_deg=COARSE_DEG, budget_cells=budget_cells,
        min_split_gap_coarse_cells=10)


def _write_tiles(root: Path) -> tuple[dict, dict, dict[str, np.ndarray]]:
    # An L of three land tiles (one component) around a tile holding another component's island, a
    # land tile alone that only a forced cut can bring under a small budget, and two land tiles that
    # meet without a floodable connection (a ridge above the threshold along the first one's east edge).
    full = np.ones((COARSE_PER_DEG, COARSE_PER_DEG), dtype=bool)
    island = np.zeros_like(full)
    island[20:30, 20:30] = True
    ridge = np.zeros_like(full)
    ridge[:, -2:] = True
    layouts = {"N20E020": full, "N20E021": full, "N21E021": full, "N21E020": island, "N30E030": full,
               "N40E040": full, "N40E041": full}
    ridges = {"N40E040": ridge}
    mask_dir, dem_dir = root / "mask", root / "dem"
    mask_dir.mkdir()
    dem_dir.mkdir()
    factor = NATIVE_PER_DEG // COARSE_PER_DEG
    floodable = {}
    for coord, land in layouts.items():
        lat, lon = int(coord[1:3]), int(coord[4:7])
        transform = Affine(1 / NATIVE_PER_DEG, 0, lon, 0, -1 / NATIVE_PER_DEG, lat + 1)
        land_n = np.kron(land, np.ones((factor, factor), dtype=bool)).astype(bool)
        high_n = np.kron(ridges.get(coord, np.zeros_like(land)), np.ones((factor, factor), dtype=bool)).astype(bool)
        mask = np.where(land_n, LAND, OCEAN).astype(np.uint8)
        dem = np.where(land_n, np.where(high_n, 50.0, 5.0), DEM_NODATA).astype(np.float32)
        profile = {"driver": "GTiff", "height": NATIVE_PER_DEG, "width": NATIVE_PER_DEG, "count": 1,
                   "crs": "EPSG:4326", "transform": transform}
        with rasterio.open(mask_dir / f"DeltaDTM_mask_{coord}.tif", "w", dtype="uint8", nodata=MASK_NODATA,
                           **profile) as dst:
            dst.write(mask, 1)
        with rasterio.open(dem_dir / f"DeltaDTM_{coord}.tif", "w", dtype="float32", nodata=DEM_NODATA,
                           **profile) as dst:
            dst.write(dem, 1)
        rows, cols = np.nonzero(land_n)
        floodable[coord] = np.column_stack(transform * (cols + 0.5, rows + 0.5))
    return _scan_mask_dir(mask_dir), _scan_mask_dir(dem_dir), floodable


@pytest.fixture(scope="module")
def tiles(tmp_path_factory: pytest.TempPathFactory) -> dict:
    mask_index, dem_index, floodable = _write_tiles(tmp_path_factory.mktemp("deltadtm"))
    sub = load_raw_tile_index(mask_index["N20E020"].parent, -60, 80)
    return {"sub": sub, "mask_index": mask_index, "dem_index": dem_index, "floodable": floodable}


def _split(tiles: dict, cfg: ConnectivityConfig) -> list[Domain]:
    sub, mask_index, dem_index = tiles["sub"], tiles["mask_index"], tiles["dem_index"]
    clusters = connected_components(len(sub), build_connectivity_graph(sub, mask_index, dem_index, cfg))
    all_coords, domains = set(sub["coord"]), []
    for component_id, members in enumerate(sorted(clusters.values(), key=len, reverse=True)):
        coords = set(sub.loc[members, "coord"])
        pieces = split_component_to_budget(tuple(sub.loc[members, "geometry"].total_bounds), mask_index, dem_index,
                                           cfg, member_coords=coords, native_px_cache={},
                                           other_coords=all_coords - coords)
        for d in pieces:
            d.component_id = component_id
        domains.extend(pieces)
    return domains


def test_two_workers_build_the_same_graph_and_pieces_as_one(tiles: dict) -> None:
    sub, mask_index, dem_index = tiles["sub"], tiles["mask_index"], tiles["dem_index"]
    cfg = _cfg(25_000)
    edges = build_connectivity_graph(sub, mask_index, dem_index, cfg)
    assert build_connectivity_graph(sub, mask_index, dem_index, cfg, workers=2) == edges
    clusters = sorted(connected_components(len(sub), edges).values(), key=len, reverse=True)
    todo = [(component_id, tuple(sub.loc[members, "geometry"].total_bounds), set(sub.loc[members, "coord"]))
            for component_id, members in enumerate(clusters)]

    def pieces(workers: int) -> list:
        return sorted((component_id, [(d.bbox, d.split_reason, d.approx_native_cells, d.has_coast, d.component_id)
                                      for d in domains])
                      for component_id, domains in split_components(todo, mask_index, dem_index, cfg,
                                                                    set(sub["coord"]), workers=workers))

    assert len(todo) > 1 and pieces(2) == pieces(1)


def _covered(points: np.ndarray, domains: list[Domain]) -> np.ndarray:
    covered = np.zeros(len(points), dtype=bool)
    for minx, miny, maxx, maxy in (d.bbox for d in domains):
        covered |= (points[:, 0] >= minx) & (points[:, 0] <= maxx) & (points[:, 1] >= miny) & (points[:, 1] <= maxy)
    return covered


def test_a_domain_is_cut_off_another_components_tiles_and_keeps_its_land(tiles: dict) -> None:
    budget = 200_000  # the L (160,000 native cells) needs no budget split
    domains = _split(tiles, _cfg(budget))  # the L's box would cover the island
    assert overlapping_pairs(domains) == []
    assert "component_cut" in {d.split_reason for d in domains}
    for coord, points in tiles["floodable"].items():
        assert _covered(points, domains).all(), coord


def test_a_forced_cut_leaves_two_touching_pieces(tiles: dict) -> None:
    budget = 25_000  # every 40,000-cell land tile needs a forced cut
    domains = _split(tiles, _cfg(budget))
    assert overlapping_pairs(domains) == []
    assert all(d.approx_native_cells <= budget for d in domains)
    for coord, points in tiles["floodable"].items():
        assert _covered(points, domains).all(), coord
    lone = [d.bbox for d in domains if 30.0 - 1e-9 <= d.bbox[0] < 31.0]  # the N30E030 tile's pieces
    assert len(lone) >= 2 and sum((b[2] - b[0]) * (b[3] - b[1]) for b in lone) == pytest.approx(1.0, abs=1e-6)


def test_components_meeting_at_a_tile_edge_do_not_overlap_on_a_grid_off_the_degrees(tiles: dict) -> None:
    # 47.7 coarse cells per degree: a cell across the N40E040/N40E041 edge would hold N40E040's land.
    domains = _split(tiles, _cfg(200_000, coarse_per_deg=47.7))
    assert overlapping_pairs(domains) == []
    for coord, points in tiles["floodable"].items():
        assert _covered(points, domains).all(), coord


def test_a_merge_that_would_cover_another_domain_is_refused() -> None:
    # Two small parts of component 1 with component 2's domain between them.
    domains = [Domain((0.0, 0.0, 0.1, 0.1), "natural_gap", 0.0, 1), Domain((0.3, 0.0, 0.4, 0.1), "natural_gap", 0.0, 1),
               Domain((0.15, 0.02, 0.25, 0.08), "no_split_needed", 0.0, 2)]
    for d in domains:
        d.approx_native_cells = (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]) * 3600 ** 2
    kept = merge_small_domains_tiered(list(domains), 1e9, 1e12, 1e12, {})
    assert sorted(d.bbox for d in kept) == sorted(d.bbox for d in domains) and overlapping_pairs(kept) == []


def test_a_domain_left_without_a_partner_joins_the_merge_that_frees_it() -> None:
    # X's union with A covers B and its union with B covers A; once A and B are one domain, X can join it.
    x = Domain((0.0, 1.0, 1.0, 2.0), "natural_gap", 1.0, 1)
    a = Domain((2.0, 0.0, 3.0, 1.5), "natural_gap", 2.0, 1)
    b = Domain((2.0, 1.5, 3.0, 3.0), "natural_gap", 3.0, 1)
    merged = merge_small_domains_tiered([x, a, b], 10.0, 1e12, 1e12, {})
    assert [d.bbox for d in merged] == [(0.0, 0.0, 3.0, 3.0)]
    blocker = Domain((1.2, 2.5, 1.8, 3.5), "no_split_needed", 50.0, 2)  # another component, above the gap
    kept = merge_small_domains_tiered([x, a, b, blocker], 10.0, 1e12, 1e12, {})
    assert sorted(d.bbox for d in kept if d.component_id == 1) == [(0.0, 1.0, 1.0, 2.0), (2.0, 0.0, 3.0, 3.0)]


def test_coastal_pads_stop_at_their_neighbours() -> None:
    buffer_km = 1.0
    pad = buffer_km / KM_PER_DEG
    # Two hop-0 domains touching at x = 1 (a forced cut), a hop-1 domain 0.005 deg above the first.
    domains = [Domain((0.0, 0.0, 1.0, 1.0), "forced", 1.0, 1), Domain((1.0, 0.0, 2.0, 1.0), "forced", 1.0, 1),
               Domain((0.0, 1.005, 1.0, 2.0), "no_split_needed", 1.0, 1)]
    padded = pad_hop0_domains_bbox(domains, [0, 0, 1], buffer_km, {})
    assert overlapping_pairs(padded) == []
    a, b, c = (d.bbox for d in padded)
    pad_x = pad / np.cos(np.deg2rad(1.0 + pad))
    assert a[0] == pytest.approx(-pad_x) and a[1] == pytest.approx(-pad)  # open sides padded in full
    assert a[2] == pytest.approx(1.0) and b[0] == pytest.approx(1.0)  # the two pads meet at the cut
    assert a[3] == pytest.approx(1.005)  # the pad stops at the unpadded neighbour
    assert b[2] == pytest.approx(2.0 + pad_x) and c == (0.0, 1.005, 1.0, 2.0)
