"""Fine tilings: touching squares in the local DEM's CRS, hop 0 where the coastline lies inside a square."""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from affine import Affine
from pyproj import Transformer
from shapely.geometry import box

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "preparation"))

import _fine_tiles  # noqa: E402
from connectivity_tiling import ConnectivityConfig  # noqa: E402
from earth import M_PER_DEG  # noqa: E402
from tiles import _scan_mask_dir  # noqa: E402

BNG, UTM31N = "EPSG:27700", "EPSG:32631"
PER_DEG = 100
LAND, OCEAN, MASK_NODATA, GEBCO_NODATA = 0, 1, 255, -32767
CFG = ConnectivityConfig(elev_threshold_m=30.0, ocean_code=OCEAN, coarse_resolution_m=M_PER_DEG / 50)


def _squares(*corners: tuple[int, int], size: float = 5000.0) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(geometry=[box(x, y, x + size, y + size) for x, y in corners], crs=BNG)


def test_hops_pass_across_shared_sides_and_not_across_a_corner() -> None:
    # coast, east of it, east of that, a corner neighbour of the coast square, and one far away.
    squares = _squares((0, 0), (5000, 0), (10000, 0), (-5000, 5000), (50000, 0))
    assert _fine_tiles.hops_over_shared_sides(squares, [True, False, False, False, False]) == [0, 1, 2, None, None]


def test_squares_off_the_dem_pixel_lattice_are_reported() -> None:
    transform = Affine(2.0, 0, 100000.0, 0, -2.0, 600000.0)
    squares = [(100000.0, 500000.0, 105000.0, 505000.0), (100001.0, 500000.0, 105001.0, 505000.0),
               (100000.0, 500000.0, 105000.0, 505003.0)]
    assert _fine_tiles.off_pixel_lattice(squares, transform) == [1, 2]


def test_candidate_cells_start_on_the_pixel_edges_of_a_dem_with_a_fractional_origin(tmp_path) -> None:
    # USGS's 10 m SF Bay DEM starts at x 521851.91: 5 km multiples miss its pixel edges.
    transform = Affine(10.0, 0, 521851.9078730274, 0, -10.0, 4239910.688751053)
    with rasterio.open(tmp_path / "dem.tif", "w", driver="GTiff", height=2, width=2, count=1, dtype="float32",
                       crs="EPSG:26910", transform=transform) as dst:
        dst.write(np.zeros((1, 2, 2), dtype="float32"))
    bbox = (555066.5, 4145801.0, 575000.0, 4160000.0)
    assert _fine_tiles.off_pixel_lattice(_fine_tiles._candidate_grid_cells(*bbox, 5000.0), transform)
    cells = _fine_tiles._candidate_grid_cells(*bbox, 5000.0, _fine_tiles.lattice_origin(tmp_path / "dem.tif"))
    assert len(cells) == 12 and _fine_tiles.off_pixel_lattice(cells, transform) == []


def test_a_coastline_cell_outside_the_square_but_inside_its_lonlat_box_does_not_count(monkeypatch) -> None:
    # A coastline cell just east of the square: inside the square's lon/lat box, not the square.
    square = (400000.0, 100000.0, 405000.0, 105000.0)
    to_lonlat = Transformer.from_crs(BNG, "EPSG:4326", always_xy=True)
    outside, inside = to_lonlat.transform(405010.0, 100010.0), to_lonlat.transform(404990.0, 100010.0)
    for cells, expected in ((outside, False), (inside, True)):
        monkeypatch.setattr(_fine_tiles, "coastline_cells_lonlat",
                            lambda *args, cells=cells: (np.array([cells[0]]), np.array([cells[1]])))
        assert _fine_tiles._square_has_coastline(square, BNG, {}, Path("unused"), CFG, {}) is expected


@pytest.fixture(scope="module")
def mask_inputs(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, Path]:
    # N50E001: land. N50E002: land west of 2.5 E, sea east of it.
    root = tmp_path_factory.mktemp("inputs")
    land = np.full((PER_DEG, PER_DEG), LAND, dtype=np.uint8)
    half = land.copy()
    half[:, 50:] = OCEAN
    for lon, mask in ((1, land), (2, half)):
        with rasterio.open(root / f"DeltaDTM_mask_N50E00{lon}.tif", "w", driver="GTiff", height=PER_DEG,
                           width=PER_DEG, count=1, dtype="uint8", nodata=MASK_NODATA, crs="EPSG:4326",
                           transform=Affine(1 / PER_DEG, 0, lon, 0, -1 / PER_DEG, 51)) as dst:
            dst.write(mask, 1)
    gebco_path = root / "gebco.tif"
    with rasterio.open(gebco_path, "w", driver="GTiff", height=PER_DEG, width=4 * PER_DEG, count=1, dtype="int16",
                       nodata=GEBCO_NODATA, crs="EPSG:4326", transform=Affine(1 / PER_DEG, 0, 0, 0, -1 / PER_DEG, 51)) as dst:
        dst.write(np.full((PER_DEG, 4 * PER_DEG), 20, dtype=np.int16), 1)
    return _scan_mask_dir(root), gebco_path


@pytest.mark.parametrize("lon, coastal", [(2.5, True), (1.5, False)])
def test_a_utm_square_over_the_coast_is_coastal_and_one_inland_is_not(mask_inputs, lon: float, coastal: bool) -> None:
    x, y = Transformer.from_crs("EPSG:4326", UTM31N, always_xy=True).transform(lon, 50.5)
    square = (x - 2500.0, y - 2500.0, x + 2500.0, y + 2500.0)
    assert _fine_tiles._square_has_coastline(square, UTM31N, *mask_inputs, CFG, {}) is coastal


def test_grouped_cells_stay_within_the_cell_limit_and_touch_their_neighbours() -> None:
    cells = [(x * 5000.0, y * 5000.0, x * 5000.0 + 5000.0, y * 5000.0 + 5000.0) for x in range(7) for y in range(3)]
    cells.remove((0.0, 0.0, 5000.0, 5000.0))
    tiles = _fine_tiles.group_cells(cells, max_cells_m=100, pixel_size_m=2.0)  # 4 x 4 cells of 2,500 px
    assert len(tiles) == 2
    assert all((t[2] - t[0]) * (t[3] - t[1]) / 4.0 <= 100e6 for t in tiles)
    assert tiles[0] == (0.0, 0.0, 20000.0, 15000.0)  # the block's missing corner cell does not shrink it
    assert tiles[1] == (20000.0, 0.0, 35000.0, 15000.0)
    assert _fine_tiles.hops_over_shared_sides(gpd.GeoDataFrame(geometry=[box(*t) for t in tiles], crs=BNG),
                                              [True, False]) == [0, 1]


def test_a_scenario_groups_by_its_fine_tiling_limit_at_its_dems_pixel_size(tmp_path) -> None:
    dem = tmp_path / "dem.tif"
    with rasterio.open(dem, "w", driver="GTiff", width=4, height=4, count=1, dtype="float32", crs=BNG,
                       transform=Affine(2.0, 0, 0, 0, -2.0, 8.0)) as dst:
        dst.write(np.zeros((1, 4, 4), dtype="float32"))
    cells = [(x * 5000.0, 0.0, x * 5000.0 + 5000.0, 5000.0) for x in range(6)]
    assert _fine_tiles.group_cells_for_config(cells, {"fine_tiling": {"max_cells_m": 100}}, dem) == \
        _fine_tiles.group_cells(cells, max_cells_m=100, pixel_size_m=2.0)
    with pytest.raises(ValueError, match="fine_tiling.max_cells_m"):
        _fine_tiles.group_cells_for_config(cells, {}, dem)


def test_the_anchor_corner_decides_where_the_partial_blocks_fall() -> None:
    cells = [(x * 5000.0, 0.0, x * 5000.0 + 5000.0, 5000.0) for x in range(6)]
    sw = _fine_tiles.group_cells(cells, max_cells_m=100, pixel_size_m=2.0, anchor="sw")
    se = _fine_tiles.group_cells(cells, max_cells_m=100, pixel_size_m=2.0, anchor="se")
    assert sw == [(0.0, 0.0, 20000.0, 5000.0), (20000.0, 0.0, 30000.0, 5000.0)]
    assert sorted(se) == [(0.0, 0.0, 10000.0, 5000.0), (10000.0, 0.0, 30000.0, 5000.0)]
