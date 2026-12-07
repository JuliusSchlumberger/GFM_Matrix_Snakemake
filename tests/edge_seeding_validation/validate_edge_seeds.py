"""Test boundaries.collect_edge_seeds: partners' wet cells along the shared sides seed the tile's ring.

Partners sit on the target's lattice, so snapping is exact and the tests isolate windowing,
decoding, wet filtering and the side/corner selection.
"""

import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import boundaries as bnd  # noqa: E402
from merge import WATERDEPTH_NODATA_INT16  # noqa: E402
from rasters import encode_dem_cm, encode_waterdepth_cm, save_lake_river_surface  # noqa: E402

RES = 0.1
ORIGIN = (0.0, 1.0)  # west, north
SHAPE = (4, 4)  # height, width
SURFACE_SETTINGS = {"method": "monotone", "bank_search_px": 200, "smooth_window_m": 500.0, "mouth_efold_m": 2000.0}


def _write_dem(path: Path, dem_m: np.ndarray, origin: tuple[float, float] = ORIGIN) -> None:
    transform = from_origin(origin[0], origin[1], RES, RES)
    encoded = encode_dem_cm(dem_m)
    profile = dict(
        driver="GTiff", dtype="int16", count=1, nodata=None,
        crs="EPSG:4326", transform=transform,
        width=dem_m.shape[1], height=dem_m.shape[0],
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(encoded, indexes=1)


def _write_mask(path: Path, mask_vals: np.ndarray, origin: tuple[float, float] = ORIGIN) -> None:
    transform = from_origin(origin[0], origin[1], RES, RES)
    profile = dict(
        driver="GTiff", dtype="uint8", count=1, nodata=255,
        crs="EPSG:4326", transform=transform,
        width=mask_vals.shape[1], height=mask_vals.shape[0],
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(mask_vals.astype("uint8"), indexes=1)


def _write_waterdepth(
    path: Path, depth_m: np.ndarray,
    nodata_cells: list[tuple[int, int]] | None = None,
    origin: tuple[float, float] = ORIGIN,
) -> None:
    transform = from_origin(origin[0], origin[1], RES, RES)
    encoded = encode_waterdepth_cm(depth_m)
    for r, c in nodata_cells or []:
        encoded[r, c] = WATERDEPTH_NODATA_INT16
    profile = dict(
        driver="GTiff", dtype="int16", count=1, nodata=WATERDEPTH_NODATA_INT16,
        crs="EPSG:4326", transform=transform,
        width=depth_m.shape[1], height=depth_m.shape[0],
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(encoded, indexes=1)


def _write_surface(path: Path, dem_path: Path, surface_m: np.ndarray | None = None) -> None:
    # The neighbour's lake_river_surface.tif on its DEM grid; NaN off lakes and rivers.
    surface = np.full(SHAPE, np.nan, dtype=np.float32) if surface_m is None else surface_m
    save_lake_river_surface(dem_path, surface, np.full(SHAPE, np.nan, dtype=np.float32), path,
                            {"driver": "GTiff", "compression": "zstd", "predictor": 3}, SURFACE_SETTINGS)


def _source(tmp_dir: Path, name: str, dem_m: np.ndarray, mask_vals: np.ndarray, depth_m: np.ndarray,
            origin: tuple[float, float] = ORIGIN, nodata_cells=None, surface_m=None) -> tuple[Path, ...]:
    paths = tuple(tmp_dir / f"{name}_{kind}.tif" for kind in ("dem", "mask", "surface", "wd"))
    _write_dem(paths[0], dem_m, origin=origin)
    _write_mask(paths[1], mask_vals, origin=origin)
    _write_surface(paths[2], paths[0], surface_m)
    _write_waterdepth(paths[3], depth_m, nodata_cells=nodata_cells, origin=origin)
    return paths


def _flat_msl(level_m: float) -> tuple[np.ndarray, np.ndarray]:
    return np.array([[0.0, 0.0]]), np.array([level_m])


def _seeds(target_dem: Path, sources, msl_m: float = 0.0) -> dict[tuple[int, int], float]:
    rows, cols, values = bnd.collect_edge_seeds(target_dem, sources, _flat_msl(msl_m), 1, 3.0, SURFACE_SETTINGS)
    return {(int(r), int(c)): float(v) for r, c, v in zip(rows, cols, values)}


def test_only_partner_cells_beside_a_side_seed_the_ring(tmp_dir: Path) -> None:
    # Target x 0-0.4, y 0.6-1.0; padded grid rows/cols 0..5, ring at 0 and 5.
    target_dem = tmp_dir / "target_dem.tif"
    _write_dem(target_dem, np.full(SHAPE, 5.0))  # target DEM values are never read
    land = np.zeros(SHAPE, dtype="uint8")
    # East partner, all wet at level 3.0: only its west column borders the target.
    east = _source(tmp_dir, "e", np.full(SHAPE, 2.0), land, np.ones(SHAPE), origin=(0.4, 1.0))
    # North partner: its south row borders the target; one cell dry, one nodata.
    north_depth = np.full(SHAPE, 0.5)
    north_depth[3, 1] = 0.0
    north = _source(tmp_dir, "n", np.full(SHAPE, 1.0), land, north_depth, origin=(0.0, 1.4), nodata_cells=[(3, 2)])
    # Touching only at the north-east corner: a corner passes no water.
    corner = _source(tmp_dir, "c", np.full(SHAPE, 2.0), land, np.ones(SHAPE), origin=(0.4, 1.4))
    # Far away: outside the ring altogether.
    far = _source(tmp_dir, "f", np.full(SHAPE, 3.0), land, np.full(SHAPE, 9.0), origin=(100.0, 1.0))
    seeds = _seeds(target_dem, [east, north, corner, far])
    expected = {**{(r, 5): 3.0 for r in range(1, 5)}, (0, 1): 1.5, (0, 4): 1.5}
    assert seeds.keys() == expected.keys(), seeds
    assert all(abs(seeds[key] - level) < 0.01 for key, level in expected.items()), seeds


def test_no_partners_give_no_seeds(tmp_dir: Path) -> None:
    target_dem = tmp_dir / "target_dem.tif"
    _write_dem(target_dem, np.full(SHAPE, 5.0))
    assert _seeds(target_dem, []) == {}


def test_non_land_partner_cell_stands_on_the_partners_water_surface(tmp_dir: Path) -> None:
    # depth = waterlevel - effective_dem: the river cell stands on the partner's lake/river surface
    # (1.2 m), the ocean cell on the local MSL (0.4 m); the raw dem would double-count terrain.
    target_dem = tmp_dir / "target_dem.tif"
    _write_dem(target_dem, np.full(SHAPE, 5.0))
    dem_vals = np.full(SHAPE, 2.0)
    dem_vals[1, 0] = 29.89
    mask_vals = np.zeros(SHAPE, dtype="uint8")
    mask_vals[1, 0] = 3  # river
    mask_vals[2, 0] = 1  # ocean
    surface = np.full(SHAPE, np.nan, dtype=np.float32)
    surface[1, 0] = 1.2
    depth_vals = np.zeros(SHAPE)
    depth_vals[0, 0] = 1.0  # ground 2.0 + 1.0
    depth_vals[1, 0] = 5.74  # surface 1.2 + 5.74
    depth_vals[2, 0] = 0.5  # MSL 0.4 + 0.5
    east = _source(tmp_dir, "e", dem_vals, mask_vals, depth_vals, origin=(0.4, 1.0), surface_m=surface)
    seeds = _seeds(target_dem, [east], msl_m=0.4)
    assert abs(seeds[(1, 5)] - 3.0) < 0.01, seeds
    assert abs(seeds[(2, 5)] - 6.94) < 0.01, f"river seed {seeds[(2, 5)]}: 6.14 on the MSL, 35.63 on the raw dem"
    assert abs(seeds[(3, 5)] - 0.9) < 0.01, seeds
