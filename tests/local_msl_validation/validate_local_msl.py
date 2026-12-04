"""Water cells sit at the 2020 local mean sea level (MDT + conversion + B), not at 0 m."""

import sys
from pathlib import Path

import numpy as np
import xarray as xr
from affine import Affine

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from flood_model import flood_depth_dense, local_msl_grid, static_level_grid  # noqa: E402
from local_msl import msl_station_levels  # noqa: E402

TRANSFORM = Affine(0.0003, 0, 10.0, 0, -0.0003, 50.0)
STATIONS = np.array([[9.9, 49.9], [10.2, 50.1], [10.05, 49.95]])


def _mdt_file(mdt, shift, offset) -> xr.Dataset:
    return xr.Dataset({"MDT": ("stations", mdt), "MDT_convention_shift": ("stations", shift),
                       "SLR_baseline_offset": ("stations", offset)},
                      coords={"station_x_coordinate": ("stations", STATIONS[:, 0]),
                              "station_y_coordinate": ("stations", STATIONS[:, 1])})


def test_msl_is_mdt_plus_conversion_plus_2020_offset() -> None:
    ds = _mdt_file([0.4, np.nan, -0.2], [-0.3, -0.3, -0.3], [0.05, 0.1, -0.1])
    _, plain = msl_station_levels(ds, convert_mdt=False)
    _, converted = msl_station_levels(ds, convert_mdt=True)
    np.testing.assert_allclose(plain, [0.45, 0.1, -0.3])
    np.testing.assert_allclose(converted, [0.15, 0.1, -0.6])  # NaN MDT: offset only, no shift


def test_scenario_static_level_replaces_the_msl() -> None:
    ds = _mdt_file([0.4, 0.4, 0.4], [0.0] * 3, [0.05] * 3)
    np.testing.assert_allclose(msl_station_levels(ds, convert_mdt=True, static_level_m=0.12)[1], 0.12)


def test_msl_grid_matches_the_static_level_interpolation_and_its_windows() -> None:
    values = np.array([0.3, -0.1, 0.2])
    shape = (70, 90)
    full = local_msl_grid(shape, TRANSFORM, STATIONS, values, k=3, idw_power=3.0)
    assert full.dtype == np.float32 and full.shape == shape
    np.testing.assert_allclose(full, static_level_grid(shape, TRANSFORM, STATIONS, values, k=3, idw_power=3.0),
                               atol=1e-6)
    window = local_msl_grid(shape, TRANSFORM, STATIONS, values, k=3, idw_power=3.0, window=(10, 33, 40, 50))
    np.testing.assert_array_equal(window, full[10:50, 33:83])


def test_river_depth_is_counted_from_local_msl() -> None:
    mask = np.zeros((5, 8), dtype=np.int8)
    mask[:, 0] = 1          # sea
    mask[2, 1:] = 3         # river
    dem = np.full(mask.shape, 0.8, dtype=np.float32)
    dem[mask != 0] = -3.0   # raw values in water cells are ignored
    rows, cols = np.nonzero(mask == 1)
    common = dict(seed_rows=rows, seed_cols=cols, seed_values=np.full(rows.size, 1.0), cell_dx_m=30.0,
                  cell_dy_m=30.0, k=3, idw_power=2.0, model="bathtub")
    at_zero, _ = flood_depth_dense(dem, mask, np.full(mask.shape, 1e-6, np.float32), TRANSFORM, **common)
    at_msl, _ = flood_depth_dense(dem, mask, np.full(mask.shape, 1e-6, np.float32), TRANSFORM,
                                  water_surface_m=0.4, **common)
    river = mask == 3
    np.testing.assert_allclose(at_zero[river], 1.0, atol=1e-6)
    np.testing.assert_allclose(at_msl[river], 0.6, atol=1e-6)
    land = mask == 0
    np.testing.assert_allclose(at_msl[land], at_zero[land])  # land depth does not depend on it


def test_each_slr_projection_reads_its_own_mdt_file() -> None:
    # The MDT file carries the SLR offset of one slr_projection; production's is shared by its
    # twins, every other projection builds and reads its own.
    from boundaries import static_level_inputs
    from config_utils import _expand_paths, materialize_config, path_substitutions

    config_dir = Path(__file__).resolve().parents[2] / "snakemake_workflow" / "config"

    def scenario(layers: list) -> dict:
        config = materialize_config(config_dir / "config.yml", layers)
        config["paths"]["root"] = "/r"
        return _expand_paths(config, path_substitutions(config["paths"]))

    production = scenario([])
    assert production["boundary_conditions"]["station_inputs_dir"] == production["paths"]["processed_inputs_dir"]
    mdt_files = {static_level_inputs(production)["mdt_path"]}
    for name in ("deltas_ssp126", "deltas_ssp245"):
        config = scenario([config_dir / f"{name}.yml"])
        bc, run_root = config["boundary_conditions"], config["paths"]["run_root"]
        for key in ("station_inputs_dir", "waterlevel_nc_dir", "stations_cache_dir"):
            assert bc[key].startswith(run_root + "/"), (name, key)
        mdt_files.add(static_level_inputs(config)["mdt_path"])
    assert len(mdt_files) == 3
