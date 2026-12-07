"""Connectivity tiling phases 0-4 (budget split, then merge of small domains) on DeltaDTM-like tiles.

The synthetic tiles are 1/200 deg (native cells below) and the coarse grid 1/50 deg, so every
feature fills whole coarse cells and coverage can be checked pixel by pixel.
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
    ConnectivityConfig, Domain, _forced_cut_between_rows, _native_cells, build_connectivity_graph,
    connected_components, load_raw_tile_index, merge_small_domains_tiered, pad_hop0_domains_bbox,
    split_component_to_budget,
)
from earth import KM_PER_DEG, M_PER_DEG  # noqa: E402
from tiles import _scan_mask_dir  # noqa: E402

NATIVE_PER_DEG, COARSE_PER_DEG = 200, 50
COARSE_DEG = 1 / COARSE_PER_DEG
LAND, OCEAN, MASK_NODATA, DEM_NODATA = 0, 1, 255, -9999.0
CFG = ConnectivityConfig(
    elev_threshold_m=30.0, ocean_code=OCEAN,
    coarse_resolution_m=M_PER_DEG / COARSE_PER_DEG, strip_resolution_m=M_PER_DEG / COARSE_PER_DEG,
    strip_width_deg=COARSE_DEG, budget_cells=25_000, min_split_gap_coarse_cells=10,
    merge_trigger_cells=15_000, preferred_ceiling_cells=30_000, hard_ceiling_cells=60_000,
)


def _tile_layouts() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    # (land, elevation m) per tile on the 50 x 50 coarse grid, row 0 north; NaN elevation: no DEM.
    def empty():
        return np.zeros((COARSE_PER_DEG, COARSE_PER_DEG), dtype=bool), np.full((COARSE_PER_DEG,) * 2, 5.0)

    # Mainland over two tiles, rows 0-99 north to south: a block too large for one domain with no
    # gap inside (rows 0-59, crossing the tile border), a 15-row strait, a small southern part.
    land, elev = np.zeros((100, 50), dtype=bool), np.full((100, 50), 5.0)
    land[0:60, 5:45] = True
    elev[10:20, 10:20] = 60.0  # high ground: kept, not floodable
    elev[30:34, 30:34] = np.nan  # land without DEM: neither
    land[75:90, 5:45] = True
    layouts = {"N11E020": (land[:50], elev[:50]), "N10E020": (land[50:], elev[50:])}
    layouts["N11E021"] = empty()  # all ocean: no domain
    island, island_elev = empty()
    island[20:30, 20:30] = True  # a small island alone in its component: never merged
    layouts["N10E023"] = (island, island_elev)
    twin, twin_elev = empty()
    twin[0:20, 0:40] = True  # two parts split on a 12-row gap, small enough to merge back
    twin[32:40, 0:40] = True
    layouts["N10E025"] = (twin, twin_elev)
    return layouts


def _write_tiles(root: Path) -> tuple[dict, dict, dict[str, np.ndarray]]:
    mask_dir, dem_dir = root / "mask", root / "dem"
    mask_dir.mkdir()
    dem_dir.mkdir()
    factor = NATIVE_PER_DEG // COARSE_PER_DEG
    floodable = {}
    for coord, (land, elev) in _tile_layouts().items():
        lat = int(coord[1:3]) * (1 if coord[0] == "N" else -1)
        lon = int(coord[4:7]) * (1 if coord[3] == "E" else -1)
        transform = Affine(1 / NATIVE_PER_DEG, 0, lon, 0, -1 / NATIVE_PER_DEG, lat + 1)
        land_n = np.kron(land, np.ones((factor, factor), dtype=bool)).astype(bool)
        elev_n = np.kron(elev, np.ones((factor, factor)))
        mask = np.where(land_n, LAND, OCEAN).astype(np.uint8)
        dem = np.where(land_n & np.isfinite(elev_n), elev_n, DEM_NODATA).astype(np.float32)
        profile = {"driver": "GTiff", "height": NATIVE_PER_DEG, "width": NATIVE_PER_DEG, "count": 1,
                   "crs": "EPSG:4326", "transform": transform}
        with rasterio.open(mask_dir / f"DeltaDTM_mask_{coord}.tif", "w", dtype="uint8", nodata=MASK_NODATA,
                           **profile) as dst:
            dst.write(mask, 1)
        with rasterio.open(dem_dir / f"DeltaDTM_{coord}.tif", "w", dtype="float32", nodata=DEM_NODATA,
                           **profile) as dst:
            dst.write(dem, 1)
        rows, cols = np.nonzero((mask == LAND) & (dem != DEM_NODATA) & (dem < CFG.elev_threshold_m))
        floodable[coord] = np.column_stack(transform * (cols + 0.5, rows + 0.5))  # pixel centres (lon, lat)
    return _scan_mask_dir(mask_dir), _scan_mask_dir(dem_dir), floodable


@pytest.fixture(scope="module")
def tiling(tmp_path_factory: pytest.TempPathFactory) -> dict:
    # Phases 0-4 as preparation/build_tile_manifest.py runs them.
    mask_index, dem_index, floodable = _write_tiles(tmp_path_factory.mktemp("deltadtm"))
    sub = load_raw_tile_index(mask_index["N10E020"].parent, -60, 80)
    clusters = connected_components(len(sub), build_connectivity_graph(sub, mask_index, dem_index, CFG))
    cache: dict = {}
    split, members = [], {}
    for component_id, root_idx in enumerate(sorted(clusters, key=lambda r: -len(clusters[r]))):
        coords = set(sub.loc[clusters[root_idx], "coord"])
        pieces = split_component_to_budget(tuple(sub.loc[clusters[root_idx], "geometry"].total_bounds), mask_index,
                                           dem_index, CFG, member_coords=coords, native_px_cache=cache)
        for d in pieces:
            d.component_id = component_id
        split.extend(pieces)
        members[component_id] = coords
    merged = merge_small_domains_tiered(split, CFG.merge_trigger_cells, CFG.preferred_ceiling_cells,
                                        CFG.hard_ceiling_cells, mask_index, native_px_cache=cache)
    component_of = {coord: cid for cid, coords in members.items() for coord in coords}
    return {"split": split, "merged": merged, "members": members, "component_of": component_of,
            "floodable": floodable, "mask_index": mask_index}


def _in(points: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray:
    return (points[:, 0] >= bbox[0]) & (points[:, 0] <= bbox[2]) & (points[:, 1] >= bbox[1]) & (points[:, 1] <= bbox[3])


def _by_component(tiling: dict, stage: str, coord: str) -> list[Domain]:
    return [d for d in tiling[stage] if d.component_id == tiling["component_of"][coord]]


def test_tiles_connect_only_through_floodable_land_across_their_border(tiling: dict) -> None:
    components = sorted(sorted(coords) for coords in tiling["members"].values())
    assert components == [["N10E020", "N11E020"], ["N10E023"], ["N10E025"], ["N11E021"]]
    assert _by_component(tiling, "split", "N11E021") == []  # an all-ocean tile yields no domain


@pytest.mark.parametrize("stage", ["split", "merged"])
def test_every_floodable_cell_lies_in_a_domain_of_its_own_component(tiling: dict, stage: str) -> None:
    for coord, points in tiling["floodable"].items():
        covered = np.zeros(len(points), dtype=bool)
        for d in _by_component(tiling, stage, coord):
            covered |= _in(points, d.bbox)
        assert covered.all(), (stage, coord, int((~covered).sum()))


def test_split_domains_fit_the_budget_and_count_their_native_cells(tiling: dict) -> None:
    for d in tiling["split"]:
        minx, miny, maxx, maxy = d.bbox
        assert d.approx_native_cells <= CFG.budget_cells, d
        assert d.approx_native_cells == pytest.approx((maxx - minx) * (maxy - miny) * NATIVE_PER_DEG ** 2), d


def test_a_forced_cut_parts_the_pieces_where_they_touch(tiling: dict) -> None:
    mainland = _by_component(tiling, "split", "N10E020")
    assert sorted(d.split_reason for d in mainland) == ["forced", "forced", "natural_gap"]
    north, south = sorted((d.bbox for d in mainland if d.split_reason == "forced"), key=lambda b: -b[3])
    assert (north[0], north[2]) == pytest.approx((south[0], south[2]))  # cut across the longer (north-south) axis
    assert north[1] == pytest.approx(south[3])  # they share the cut line, no overlap


def test_natural_gap_pieces_are_apart_by_at_least_the_minimum_gap(tiling: dict) -> None:
    mainland = _by_component(tiling, "split", "N10E020")
    [gap_piece] = [d.bbox for d in mainland if d.split_reason == "natural_gap"]
    nearest_forced = min(d.bbox[1] for d in mainland if d.split_reason == "forced")
    assert nearest_forced - gap_piece[3] >= CFG.min_split_gap_coarse_cells * COARSE_DEG - 1e-9


def test_merge_joins_small_domains_within_their_component_under_the_ceilings(tiling: dict) -> None:
    merged, mask_index, cache = tiling["merged"], tiling["mask_index"], {}
    assert len(merged) < len(tiling["split"])
    for d in merged:
        assert d.approx_native_cells <= CFG.hard_ceiling_cells, d
        component_bbox = _union([_tile_bbox(c) for c in tiling["members"][d.component_id]])
        assert _within(d.bbox, component_bbox), d  # no merge across a component
        if d.approx_native_cells < CFG.merge_trigger_cells:  # left small: no partner fits under the hard ceiling
            for other in merged:
                if other is not d and other.component_id == d.component_id:
                    assert _native_cells(_union([d.bbox, other.bbox]), mask_index, cache) > CFG.hard_ceiling_cells
    # tier 1: the twin's two parts merge back under the preferred ceiling
    [twin] = _by_component(tiling, "merged", "N10E025")
    assert twin.split_reason == "merged" and twin.approx_native_cells <= CFG.preferred_ceiling_cells
    # tier 2: no mainland union fits the preferred ceiling; the small southern part joins its nearer neighbour
    mainland = _by_component(tiling, "merged", "N10E020")
    assert sorted(d.split_reason for d in mainland) == ["forced", "merged"]
    [joined] = [d for d in mainland if d.split_reason == "merged"]
    assert CFG.preferred_ceiling_cells < joined.approx_native_cells <= CFG.hard_ceiling_cells
    [island] = _by_component(tiling, "merged", "N10E023")
    assert island.split_reason == "no_split_needed" and island.approx_native_cells < CFG.merge_trigger_cells


def _tile_bbox(coord: str) -> tuple[float, float, float, float]:
    lat = int(coord[1:3]) * (1 if coord[0] == "N" else -1)
    lon = int(coord[4:7]) * (1 if coord[3] == "E" else -1)
    return lon, lat, lon + 1, lat + 1


def _union(bboxes: list) -> tuple[float, float, float, float]:
    return (min(b[0] for b in bboxes), min(b[1] for b in bboxes), max(b[2] for b in bboxes), max(b[3] for b in bboxes))


def _within(inner, outer, tol: float = 1e-9) -> bool:
    return (inner[0] >= outer[0] - tol and inner[1] >= outer[1] - tol
            and inner[2] <= outer[2] + tol and inner[3] <= outer[3] + tol)


def test_the_coastal_pad_is_as_wide_east_west_as_north_south_at_high_latitude() -> None:
    buffer_km = 20.0
    domains = [Domain((10.0, 60.0, 11.0, 61.0), "no_split_needed", 1.0, 1),
               Domain((10.0, -1.0, 11.0, 0.5), "no_split_needed", 1.0, 2)]
    padded = pad_hop0_domains_bbox(domains, [0, 0], buffer_km, {})
    for (x0, y0, x1, y1), core in zip((d.bbox for d in padded), domains):
        poleward = max(abs(y0), abs(y1))  # the narrowest point of the east and west pads
        ew_km = np.array([core.bbox[0] - x0, x1 - core.bbox[2]]) * KM_PER_DEG * np.cos(np.deg2rad(poleward))
        assert ew_km == pytest.approx([buffer_km, buffer_km])
        assert (core.bbox[1] - y0) * KM_PER_DEG == pytest.approx(buffer_km)
        assert (y1 - core.bbox[3]) * KM_PER_DEG == pytest.approx(buffer_km)


def test_coastal_pads_stop_at_the_date_line() -> None:
    pad = 1.0 / KM_PER_DEG
    domains = [Domain((179.5, -1.0, 180.0, 0.0), "no_split_needed", 1.0, 1),
               Domain((-180.0, 0.0, -179.5, 1.0), "no_split_needed", 1.0, 2)]
    east, west = (d.bbox for d in pad_hop0_domains_bbox(domains, [0, 0], 1.0, {}))
    assert east[2] == 180.0 and west[0] == -180.0
    assert east[0] < 179.5 - pad + 1e-9 and west[2] > -179.5 + pad - 1e-9  # the other sides padded in full


def test_a_hop0_domain_is_padded_however_large() -> None:
    domain = Domain((0.0, 0.0, 3.0, 3.0), "no_split_needed", 117e6, 1)  # ~117 M native cells, over any ceiling
    [padded] = pad_hop0_domains_bbox([domain], [0], 20.0, {})
    assert padded.bbox[0] < 0.0 and padded.bbox[1] < 0.0 and padded.bbox[2] > 3.0 and padded.bbox[3] > 3.0
    assert padded.approx_native_cells > domain.approx_native_cells


def _coast_window(height: int, width: int, side: str) -> np.ndarray:
    coast = np.zeros((height, width), dtype=bool)
    {"bottom": lambda: coast.__setitem__((-1, slice(None)), True),
     "left": lambda: coast.__setitem__((slice(None), 0), True),
     "top_and_bottom": lambda: coast.__setitem__(([0, -1], slice(None)), True)}[side]()
    return coast


@pytest.mark.parametrize("height, width, side, lat, between_rows", [
    (40, 20, "bottom", 0.0, False),  # across the longer side the north half has no coast: cut north-south
    (60, 20, "bottom", 0.0, True),  # north-south halves would be 6:1, over max_cut_aspect: the longer side
    (40, 20, "top_and_bottom", 0.0, True),  # coast on both halves either way: the longer side
    (20, 40, "left", 0.0, True),  # a coast running north-south is cut east-west
    (20, 60, "left", 60.0, True),  # 10 x 60 cells halves: 6:1 in degrees, 3:1 in km at 60 deg
])
def test_a_forced_cut_runs_inland_from_the_coast_within_the_aspect_limit(
        height: int, width: int, side: str, lat: float, between_rows: bool) -> None:
    transform = Affine(COARSE_DEG, 0, 0.0, 0, -COARSE_DEG, lat + height * COARSE_DEG / 2)
    assert _forced_cut_between_rows(_coast_window(height, width, side), transform, lat, 4.0) is between_rows


@pytest.mark.parametrize("a_has_coast", [False, True])
def test_a_piece_merges_first_into_a_touching_piece_of_the_other_kind(tiling: dict, a_has_coast: bool) -> None:
    # In a row c, smaller a, b; b has coast where a has none and the reverse, c is like a. a merges first and
    # takes b, not the lower-index c: the merged tile reaches inland from its coast, and no inland piece is
    # left to merge with another.
    c = Domain((25.0, 10.0, 25.2, 10.2), "forced", 0.04 * NATIVE_PER_DEG ** 2, 0, has_coast=a_has_coast)
    a = Domain((25.2, 10.0, 25.3, 10.2), "forced", 0.02 * NATIVE_PER_DEG ** 2, 0, has_coast=a_has_coast)
    b = Domain((25.3, 10.0, 25.5, 10.2), "forced", 0.04 * NATIVE_PER_DEG ** 2, 0, has_coast=not a_has_coast)
    merged = merge_small_domains_tiered([c, a, b], 0.03 * NATIVE_PER_DEG ** 2, CFG.preferred_ceiling_cells,
                                        CFG.hard_ceiling_cells, tiling["mask_index"], native_px_cache={})
    assert [d.bbox for d in merged] == [c.bbox, (25.2, 10.0, 25.5, 10.2)] and merged[1].has_coast
