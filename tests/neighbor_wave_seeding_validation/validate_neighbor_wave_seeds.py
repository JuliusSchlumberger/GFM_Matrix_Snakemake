"""Test boundaries.collect_neighbor_wave_seeds (hop>=1 seeds, max where sources disagree).

Sources share the target grid exactly (except one disjoint tile), so snapping is
exact and the test isolates windowing, decoding, wet filtering and max-conflict.
"""

import sys
import tempfile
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


def test_max_conflict_dry_nodata_and_disjoint_source(tmp_dir: Path) -> None:
    print("=== multi-source aggregation: max-wins both directions, dry/nodata/no-wet-cells/disjoint sources excluded ===")
    target_dem = tmp_dir / "target_dem.tif"
    _write_dem(target_dem, np.full(SHAPE, 5.0))  # target DEM values are never read

    # All land, so effective_dem == dem here.
    all_land = np.zeros(SHAPE, dtype="uint8")

    s1_depth = np.zeros(SHAPE)
    s1_depth[0, 0] = 0.5  # level 2.5, wins
    s1_depth[3, 3] = 0.5  # level 2.5, loses
    source1 = _source(tmp_dir, "s1", np.full(SHAPE, 2.0), all_land, s1_depth, nodata_cells=[(1, 1)])

    s2_depth = np.zeros(SHAPE)
    s2_depth[0, 0] = 0.3  # level 1.3, loses
    s2_depth[3, 3] = 1.8  # level 2.8, wins
    source2 = _source(tmp_dir, "s2", np.full(SHAPE, 1.0), all_land, s2_depth)

    # All dry: contributes nothing.
    source3 = _source(tmp_dir, "s3", np.full(SHAPE, 9.0), all_land, np.zeros(SHAPE))

    # Disjoint from the target: skipped, though its values would win every conflict.
    source4 = _source(tmp_dir, "s4", np.full(SHAPE, 3.0), all_land, np.full(SHAPE, 9.0), origin=(100.0, 1.0))

    seed_rows, seed_cols, seed_values = bnd.collect_neighbor_wave_seeds(
        target_dem, [source1, source2, source3, source4], _flat_msl(0.0), 1, 3.0, SURFACE_SETTINGS,
    )
    seeds = {(int(r), int(c)): float(v) for r, c, v in zip(seed_rows, seed_cols, seed_values)}
    expected = {(0, 0): 2.5, (3, 3): 2.8}
    assert seeds.keys() == expected.keys(), seeds
    for key, exp_val in expected.items():
        assert abs(seeds[key] - exp_val) < 0.01, (key, seeds[key], exp_val)
    print("PASS: exactly the two expected seed cells, both conflict directions resolved by max, "
          "dry/nodata/no-wet-cells/disjoint sources correctly excluded")
    print()


def test_empty_source_paths() -> None:
    print("=== empty source_paths -> empty result ===")
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        target_dem = tmp_dir / "target_dem.tif"
        _write_dem(target_dem, np.full(SHAPE, 5.0))
        seed_rows, seed_cols, seed_values = bnd.collect_neighbor_wave_seeds(target_dem, [], _flat_msl(0.0), 1, 3.0,
                                                                            SURFACE_SETTINGS)
    assert len(seed_rows) == 0 and len(seed_cols) == 0 and len(seed_values) == 0
    print("PASS: empty source_paths produces empty seed arrays")
    print()


def test_non_land_source_cell_stands_on_the_neighbours_water_surface(tmp_dir: Path) -> None:
    print("=== non-land source cell: seed value uses the water surface it was solved on, not raw dem ===")
    # depth = waterlevel - effective_dem: the river cell stands on the neighbour's lake/river surface
    # (1.2 m), the ocean cell on the local MSL (0.4 m); the raw dem would double-count terrain.
    target_dem = tmp_dir / "target_dem.tif"
    _write_dem(target_dem, np.full(SHAPE, 5.0))

    dem_vals = np.full(SHAPE, 2.0)
    dem_vals[1, 1] = 29.89
    mask_vals = np.zeros(SHAPE, dtype="uint8")
    mask_vals[1, 1] = 3  # river
    mask_vals[2, 2] = 1  # ocean
    surface = np.full(SHAPE, np.nan, dtype=np.float32)
    surface[1, 1] = 1.2
    depth_vals = np.zeros(SHAPE)
    depth_vals[0, 0] = 1.0  # level 2.0 + 1.0
    depth_vals[1, 1] = 5.74  # level surface 1.2 + 5.74
    depth_vals[2, 2] = 0.5  # level MSL 0.4 + 0.5
    source = _source(tmp_dir, "sr", dem_vals, mask_vals, depth_vals, surface_m=surface)

    seed_rows, seed_cols, seed_values = bnd.collect_neighbor_wave_seeds(
        target_dem, [source], _flat_msl(0.4), 1, 3.0, SURFACE_SETTINGS,
    )
    seeds = {(int(r), int(c)): float(v) for r, c, v in zip(seed_rows, seed_cols, seed_values)}
    assert abs(seeds[(0, 0)] - 3.0) < 0.01, seeds
    assert abs(seeds[(1, 1)] - 6.94) < 0.01, (
        f"expected the river cell's seed on its surface 1.2 m, got {seeds[(1, 1)]} "
        f"(6.14 on the local MSL, 35.63 on the raw dem)"
    )
    assert abs(seeds[(2, 2)] - 0.9) < 0.01, seeds
    print("PASS: river and ocean seed values use the water surface the neighbour was solved on")
    print()


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        test_max_conflict_dry_nodata_and_disjoint_source(Path(td))
    test_empty_source_paths()
    with tempfile.TemporaryDirectory() as td:
        test_non_land_source_cell_stands_on_the_neighbours_water_surface(Path(td))
    print("All neighbour-wave-seeding validation checks passed.")


if __name__ == "__main__":
    main()
