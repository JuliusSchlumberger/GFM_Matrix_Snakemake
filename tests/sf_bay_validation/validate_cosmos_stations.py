"""Stations of the SF Bay local-input scenario (cache_sf_bay_cosmos_stations.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from affine import Affine

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "preparation")]
import boundaries  # noqa: E402
from cache_sf_bay_cosmos_stations import shoreline_levels  # noqa: E402
from config_utils import materialize_config  # noqa: E402

CONFIG_DIR = REPO / "snakemake_workflow" / "config"


def test_shoreline_levels_are_the_water_elevation_beside_land() -> None:
    # Bay (0 m) on the left; the level rises 1 m per 100 rows; far from land it is wrong on purpose.
    n = 400
    dem = np.tile(np.linspace(0.0, 4.0, n, dtype=np.float32), (n, 1))
    dem[:, :100] = 0.0
    level = np.tile(np.arange(n, dtype=np.float32)[:, None] / 100.0 + 2.0, (1, n))
    level[:, :60] = 99.0
    out = shoreline_levels(level, dem, 0.0, Affine(10.0, 0, 560000.0, 0, -10.0, 4160000.0))
    assert len(out) == 2
    assert np.allclose(np.sort(out[:, 2]), [3.0, 5.0], atol=0.02), out[:, 2]
    assert (out[:, 0] < 560000.0 + 100 * 10).all() and (out[:, 0] > 560000.0 + 60 * 10).all()


def test_every_large_water_body_gives_levels_and_a_flooded_pond_none() -> None:
    # Two bays (0 m) split by a causeway, and a 0.25 km2 pond at 0 m inside the flooded land.
    dem = np.full((400, 400), 1.0, np.float32)
    dem[:150, :100] = dem[160:, :100] = 0.0
    dem[200:250, 250:300] = 0.0
    level = np.full(dem.shape, 2.5, np.float32)
    level[:155] = 2.0
    level[200:250, 250:300] = 9.0
    out = shoreline_levels(level, dem, 0.0, Affine(10.0, 0, 560000.0, 0, -10.0, 4160000.0))
    assert set(np.round(out[:, 2], 2)) == {2.0, 2.5}


def test_shoreline_levels_refuse_a_map_without_levels() -> None:
    dem = np.ones((50, 50), np.float32)
    dem[:, :5] = 0.0
    with pytest.raises(ValueError, match="no shoreline level"):
        shoreline_levels(np.full((50, 50), np.nan, np.float32), dem, 0.0, Affine(10, 0, 0, 0, -10, 500))


def test_scenario_is_native_and_sets_the_static_level() -> None:
    name = "sf_bay_local_cosmos"
    cfg = materialize_config(CONFIG_DIR / "config.yml", [CONFIG_DIR / f"{name}.yml"])
    assert boundaries.static_level_inputs(cfg)["static_level_m"] == 1.0
    assert cfg["boundary_conditions"]["stations_cache_prebuilt"] and cfg["vertical_datum"] == "NAVD88"
    local = materialize_config(CONFIG_DIR / "config.yml", [CONFIG_DIR / "sf_bay_local_input.yml"])
    assert cfg["paths"]["run"] != local["paths"]["run"]
    for path in (cfg["simulation"]["model_outputs"], cfg["postprocessing"]["merged_outputs"],
                 cfg["boundary_conditions"]["stations_cache_dir"], cfg["hpc"]["jobs_dir"]):
        assert path.startswith("{run_root}/")


def test_static_level_is_the_scenario_value_when_set(tmp_path) -> None:
    coords = {"station_x_coordinate": ("stations", [0.0, 1.0]), "station_y_coordinate": ("stations", [0.0, 0.0])}
    for wl, v in (("SLR_0", 2.0), ("SLR_500", 2.5)):
        xr.Dataset({f"v_RP100_{wl}": ("stations", [v, v])}, coords=coords).to_netcdf(tmp_path / f"RP100_{wl}.nc")
    xr.Dataset({"MDT": ("stations", [0.3, 0.3]), "SLR_baseline_offset": ("stations", [0.05, 0.05])},
               coords=coords).to_netcdf(tmp_path / "mdt.nc")
    args = (tmp_path, "{return_period}_{waterlevel_name}.nc", "v_{return_period}_{waterlevel_name}",
            tmp_path / "mdt.nc", "RP100", "SLR_500")
    assert np.allclose(boundaries.static_station_levels(*args)[1], 0.85)
    assert np.allclose(boundaries.static_station_levels(*args, static_level_m=1.0)[1], 1.5)


def test_configs_without_the_key_keep_the_mdt_static_level() -> None:
    cfg = materialize_config(CONFIG_DIR / "config.yml", [])
    assert "static_level_m" not in boundaries.static_level_inputs(cfg)
