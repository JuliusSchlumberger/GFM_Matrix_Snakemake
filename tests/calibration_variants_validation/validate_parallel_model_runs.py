"""The calibration's model runs give the same rasters solved in a worker pool as one after another."""

import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))
sys.path.insert(0, str(REPO_ROOT / "src"))
import run_calibration_models as rcm  # noqa: E402
from calibration_paths import DEFAULT_RETURN_PERIOD, WATERLEVEL_NAME, read_waterdepth, run_path  # noqa: E402
from subgrid_coast import native_mask_on_grid  # noqa: E402
from config_utils import materialize_config  # noqa: E402
from lake_river_surface import LAKE_CODE  # noqa: E402
from process_pool import process_pool  # noqa: E402

RUNS = [("eikonal_landcover", 0.35), ("eikonal_uniform", 0.125), ("bathtub", None)]


def _tile(out_dir: Path) -> dict:
    dem = np.tile(np.linspace(0.0, 4.0, 30, dtype=np.float32), (20, 1))
    dem[:, 12:14] = 6.0  # a ridge the coupled solve has to block
    mask = np.full(dem.shape, rcm.LAND_CODE, dtype=np.int8)
    mask[:, 0] = rcm.OCEAN_CODE
    rows = np.arange(20, dtype=np.int64)
    flooding = materialize_config(REPO_ROOT / "snakemake_workflow" / "config" / "config.yml", [])["simulation"]["flooding"]
    return {"dem": dem, "mask": mask, "base_friction": np.full(dem.shape, 0.0005, dtype=np.float32),
            "transform": from_origin(500000.0, 4000000.0, 30.0, 30.0), "crs": "EPSG:32631",
            "seed_rows": rows, "seed_cols": np.ones(20, dtype=np.int64), "seed_values": np.full(20, 3.0, np.float32),
            "cell_dx_m": 30.0, "cell_dy_m": 30.0, "flooding": flooding,
            "sfincs_dir": out_dir, "out_dir": out_dir, "water_surface_m": np.full(dem.shape, 0.2, np.float32),
            "return_period": DEFAULT_RETURN_PERIOD, "waterlevel_name": WATERLEVEL_NAME, "static_level": None}


def test_tile_water_surface_puts_ocean_on_local_msl_and_every_lake_river_cell_on_a_surface(tmp_path) -> None:
    # Native lon/lat tile: sea in the west, a river through land rising eastwards; SFINCS subgrid in UTM.
    from rasterio.warp import calculate_default_transform

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    shape, native_tr = (200, 300), from_origin(3.0, 51.0, 0.0003, 0.0003)
    mask = np.zeros(shape, dtype=np.uint8)
    mask[:, :60] = rcm.OCEAN_CODE
    mask[100:104, 60:290] = 3
    dem = np.broadcast_to(0.5 + 0.02 * np.arange(shape[1]), shape).copy()
    dem[mask != rcm.LAND_CODE] = 0.0
    for name, arr, dtype in (("dem.tif", np.round(dem * 100), "int16"), ("mask.tif", mask, "uint8")):
        with rasterio.open(inputs / name, "w", driver="GTiff", dtype=dtype, count=1, height=shape[0], width=shape[1],
                           transform=native_tr, crs="EPSG:4326") as dst:
            dst.write(arr.astype(dtype), 1)
    sub_tr, width, height = calculate_default_transform("EPSG:4326", "EPSG:32631", shape[1], shape[0],
                                                        3.0, 51.0 - 0.06, 3.09, 51.0, resolution=20.0)
    sub_mask = native_mask_on_grid(inputs / "mask.tif", sub_tr, "EPSG:32631", (height, width))
    settings = {"method": "monotone", "bank_search_px": 200, "smooth_window_m": 500.0, "mouth_efold_m": 2000.0}
    stations = (np.array([[2.9, 50.9], [3.2, 51.1]]), np.full(2, 0.3))
    ground = rcm.tile_water_surface(inputs, sub_tr, "EPSG:32631", sub_mask, stations, 2, 3.0, settings)
    ocean, river = sub_mask == rcm.OCEAN_CODE, sub_mask == 3
    np.testing.assert_allclose(ground[ocean], 0.3, atol=1e-5)
    assert np.isfinite(ground[river]).all() and (ground[river] >= 0.3 - 1e-5).all()
    rows, cols = np.nonzero(river)
    assert ground[river][cols > np.percentile(cols, 90)].min() > ground[river][cols < np.percentile(cols, 10)].max()


def test_a_lake_cell_without_a_surface_on_the_grid_takes_the_nearest_native_surface_within_one_pixel() -> None:
    # Grid and native pixels coincide, so grid cell (r, c) centres on native pixel (r, c).
    tr, crs = from_origin(500000.0, 4000000.0, 30.0, 30.0), "EPSG:32631"
    mask = np.full((9, 9), rcm.OCEAN_CODE, dtype=np.int8)
    mask[[1, 4, 7], [1, 4, 7]] = LAKE_CODE
    native = np.full(mask.shape, np.nan, dtype=np.float32)
    native[1, 1], native[0, 0] = 1.0, 9.0  # its own pixel and a diagonal neighbour
    native[3, 5] = 2.0  # a diagonal neighbour only
    native[7, 5] = 3.0  # two pixels away
    on_grid = np.full(mask.shape, np.nan, dtype=np.float32)
    rcm._fill_from_native(on_grid, mask, tr, crs, native, tr, crs)
    assert on_grid[1, 1] == 1.0 and on_grid[4, 4] == 2.0 and np.isnan(on_grid[7, 7])
    assert np.isnan(on_grid[mask == rcm.OCEAN_CODE]).all()
    with pytest.raises(ValueError, match="1 lake/river cell"):
        rcm.water_surface(np.zeros(mask.shape, dtype=np.float32), mask, on_grid)


def _depths(out_dir: Path) -> dict[str, np.ndarray]:
    out = {}
    for name, parameter in RUNS:
        key = rcm.run_key(name, parameter)
        with rasterio.open(run_path(out_dir, key, DEFAULT_RETURN_PERIOD)) as src:
            out[key] = src.read(1)
    return out


def test_pool_and_sequential_runs_write_the_same_rasters(tmp_path) -> None:
    seq, par = tmp_path / "seq", tmp_path / "par"
    tile_seq, tile_par = _tile(seq), _tile(par)
    rcm._set_tile(tile_seq)
    seq_records = {key: rec for run in RUNS for key, rec, _ in rcm._solve(*run, [run[0]])}
    with process_pool(2, initializer=rcm._set_tile, initargs=(tile_par,)) as pool:
        par_records = {key: rec for f in [pool.submit(rcm._solve, *run, [run[0]]) for run in RUNS]
                       for key, rec, _ in f.result()}
    a, b = _depths(seq), _depths(par)
    assert a.keys() == b.keys()
    for key in a:
        assert np.array_equal(a[key], b[key]), key
    assert any((d > 0).any() for d in a.values())  # something floods
    eik = seq_records[rcm.run_key("eikonal_landcover", 0.35)]
    assert eik["solver"] == par_records[rcm.run_key("eikonal_landcover", 0.35)]["solver"]
    assert eik["solver"]["n_wet_cells"] > 0 and eik["solve_s"] >= 0


def test_a_static_level_floods_the_land_below_it_and_lets_the_storm_tide_reach_further(tmp_path) -> None:
    run = ("eikonal_landcover", 0.35)
    depths = {}
    for name, static_m in (("plain", None), ("slr", 1.0)):
        tile = _tile(tmp_path / name)
        tile["out_dir"].mkdir()
        tile["waterlevel_name"] = "SLR_1000"
        tile["static_level"] = None if static_m is None else np.full(tile["dem"].shape, static_m, np.float32)
        rcm._set_tile(tile)
        rcm._solve(*run, [run[0]])
        depths[name] = read_waterdepth(run_path(tile["out_dir"], rcm.run_key(*run), DEFAULT_RETURN_PERIOD, "SLR_1000"))[0]
    dem = _tile(tmp_path)["dem"]
    below = (dem < 1.0) & (np.arange(dem.shape[1]) > 0)  # land below the static level, west of the ridge
    assert (depths["slr"][below] >= 1.0 - dem[below] - 0.01).all()
    assert (depths["slr"] > 0).sum() >= (depths["plain"] > 0).sum()
