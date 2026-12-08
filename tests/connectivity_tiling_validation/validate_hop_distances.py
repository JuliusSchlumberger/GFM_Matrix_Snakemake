"""Hop 0 is the solver's coastline: open sea next to land on the mask the tiles are solved on."""

import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from connectivity_tiling import ConnectivityConfig, Domain, compute_hop_distances, split_off_north_of  # noqa: E402
from earth import M_PER_DEG  # noqa: E402
from tiles import _scan_mask_dir  # noqa: E402

PER_DEG = 100
LAND, OCEAN, MASK_NODATA, GEBCO_NODATA = 0, 1, 255, -32767


def _write_mask(mask_dir: Path, coord: str, mask: np.ndarray) -> None:
    lat, lon = int(coord[1:3]), int(coord[4:7])
    with rasterio.open(mask_dir / f"DeltaDTM_mask_{coord}.tif", "w", driver="GTiff", height=PER_DEG, width=PER_DEG,
                       count=1, dtype="uint8", nodata=MASK_NODATA, crs="EPSG:4326",
                       transform=Affine(1 / PER_DEG, 0, lon, 0, -1 / PER_DEG, lat + 1)) as dst:
        dst.write(mask, 1)


@pytest.fixture(scope="module")
def inputs(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, Path]:
    # N50E000: land around a pond coded as sea. N50E001: land. N50E002: land west, sea east.
    # N50E006 and N50E008: land with a bay at their east edge, and no mask tile east of them (DeltaDTM
    # leaves out tiles without coastal land); GEBCO puts the gap east of E006 below the sea, east of
    # E008 above it.
    root = tmp_path_factory.mktemp("inputs")
    land = np.full((PER_DEG, PER_DEG), LAND, dtype=np.uint8)
    pond = land.copy()
    pond[40:60, 40:60] = OCEAN
    half = land.copy()
    half[:, 50:] = OCEAN
    bay = land.copy()
    bay[40:60, 90:] = OCEAN
    for coord, mask in {"N50E000": pond, "N50E001": land, "N50E002": half, "N50E006": bay, "N50E008": bay}.items():
        _write_mask(root, coord, mask)
    gebco = np.full((PER_DEG, 10 * PER_DEG), 20, dtype=np.int16)
    gebco[:, 7 * PER_DEG:8 * PER_DEG] = -20
    gebco[:, 9 * PER_DEG:] = 200
    gebco_path = root / "gebco.tif"
    with rasterio.open(gebco_path, "w", driver="GTiff", height=PER_DEG, width=10 * PER_DEG, count=1, dtype="int16",
                       nodata=GEBCO_NODATA, crs="EPSG:4326", transform=Affine(1 / PER_DEG, 0, 0, 0, -1 / PER_DEG, 51)) as dst:
        dst.write(gebco, 1)
    return _scan_mask_dir(root), gebco_path


def _hops(inputs: tuple[dict, Path], boxes: list[tuple[float, float, float, float]], components: list[int],
          workers: int = 1) -> list:
    cfg = ConnectivityConfig(elev_threshold_m=30.0, ocean_code=OCEAN, coarse_resolution_m=M_PER_DEG / 50)
    domains = [Domain(bbox=b, split_reason="no_split_needed", approx_native_cells=0.0, component_id=c)
               for b, c in zip(boxes, components)]
    return compute_hop_distances(domains, inputs[0], cfg, inputs[1], workers=workers)[0]


def test_an_enclosed_pond_coded_as_sea_is_no_coastline(inputs: tuple[dict, Path]) -> None:
    assert _hops(inputs, [(0.0, 50.0, 1.0, 51.0)], [0]) == [None]


def test_sea_reaching_the_box_edge_next_to_land_is_hop0(inputs: tuple[dict, Path]) -> None:
    assert _hops(inputs, [(2.0, 50.0, 3.0, 51.0)], [0]) == [0]


def test_a_gap_outside_deltadtm_is_sea_where_gebco_is_below_zero(inputs: tuple[dict, Path]) -> None:
    assert _hops(inputs, [(6.0, 50.0, 7.5, 51.0), (8.0, 50.0, 9.5, 51.0)], [0, 1]) == [0, None]


def test_a_domain_sharing_a_side_with_a_hop0_domain_of_its_component_is_hop1(inputs: tuple[dict, Path]) -> None:
    inland, coast, corner = (1.0, 50.0, 2.0, 51.0), (2.0, 50.0, 3.0, 51.0), (1.0, 51.0, 2.0, 52.0)
    assert _hops(inputs, [inland], [0]) == [None]
    assert _hops(inputs, [inland, coast], [0, 0]) == [1, 0]
    assert _hops(inputs, [inland, coast], [0, 1]) == [None, 0]
    assert _hops(inputs, [corner, coast], [0, 0])[0] is None  # a corner passes no water


def test_only_domains_wholly_north_of_the_limit_are_dropped_and_none_is_cut() -> None:
    south, across, north = (1.0, 50.0, 2.0, 50.4), (1.0, 50.4, 2.0, 50.8), (1.0, 50.8, 2.0, 51.0)
    domains = [Domain(bbox=b, split_reason="forced", approx_native_cells=0.0) for b in (south, across, north)]
    kept, dropped = split_off_north_of(domains, 50.6)
    assert [d.bbox for d in kept] == [south, across] and [d.bbox for d in dropped] == [north]


def test_two_workers_find_the_same_hops_as_one(inputs: tuple[dict, Path]) -> None:
    boxes = [(0.0, 50.0, 1.0, 51.0), (1.0, 50.0, 2.0, 51.0), (2.0, 50.0, 3.0, 51.0), (6.0, 50.0, 7.5, 51.0),
             (8.0, 50.0, 9.5, 51.0)]
    components = [0, 0, 0, 1, 2]
    assert _hops(inputs, boxes, components, workers=2) == _hops(inputs, boxes, components) == [2, 1, 0, 0, None]
