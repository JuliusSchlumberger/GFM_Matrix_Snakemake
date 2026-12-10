"""Test that a return-period test's tile takes the sweep's SFINCS steps only where they match."""

import json
import os
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))
import tile_steps as ts  # noqa: E402
from adopt_sfincs_run import ADOPTED_STEPS, adopt  # noqa: E402

RUN_SETTINGS = {"sfincs_image": "sfincs:1"}
MODEL_FILES = (*ts.KEPT_BUILD_FILES, "sfincs_map.nc", "sfincs.log", ts.HMAX_NAME)


def _config(tmp_path: Path, name: str, return_period: int = 100, knn: int = 15,
            waterlevel_name: str = "SLR_0") -> Path:
    cfg = {"paths": {"root": str(tmp_path / "root"), "processed_inputs_dir": "{root}/processed_inputs",
                     "figures_root": "{root}/figures", "investigations_root": "{root}/investigations",
                     "run": "{production_run}", "run_root": "{root}/{run}", "production_run": "main_production",
                     "production_run_root": "{root}/{production_run}",
                     "hydromt_data_catalog": "snakemake_workflow/config/data_catalog_gfm.yml"},
           "tile_grid": {"path": "{processed_inputs_dir}/tiling/tile_grid.gpkg"},
           "simulation": {"model_outputs": "{root}/model_outputs", "preprocessing_inputs_dir": None,
                          "flooding": {"knn": knn, "idw_power": 2.0, "lake_river_surface": {"method": "msl"}}},
           "sfincs": {"coast_offset_cells": 3, "start_ramp_hr": 12, "advection": 0},
           "boundary_conditions": {"storm_tide_source": "gfm_product",
                                   "storm_tide_product_dir": "{processed_inputs_dir}/storm_tide_product",
                                   "station_inputs_dir": "{processed_inputs_dir}",
                                   "waterlevel_nc_dir": "{processed_inputs_dir}/levels",
                                   "nc_filename_template": "levels.nc", "nc_variable_template": "level",
                                   "mdt_correction": {"convert_conventions": False}, "static_level_m": None},
           "calibration_return_period": return_period, "calibration_waterlevel_name": waterlevel_name}
    path = tmp_path / f"{name}.yml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def _tile(tmp_path: Path, base: str, production: Path) -> Path:
    tile = tmp_path / "root" / base / "7"
    (tile / "inputs").mkdir(parents=True)
    for name in ts.INPUT_NAMES:
        os.link(production / name, tile / "inputs" / name)
    return tile


@pytest.fixture
def sweep(tmp_path):
    production = tmp_path / "production"
    production.mkdir()
    for name in ts.INPUT_NAMES:
        (production / name).write_bytes(f"production {name}".encode())
    config = _config(tmp_path, "sweep")
    tile = _tile(tmp_path, "sfincs_comparison", production)
    for name in MODEL_FILES:
        path = tile / ts.MODEL_DIR / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"sweep {name}".encode())
    for step in ADOPTED_STEPS:
        ts.record(step, tile, config, RUN_SETTINGS if step == "sfincs_run" else {})
    return production, config, tile


def test_a_matching_tile_links_the_sweeps_model_and_its_steps_are_current(tmp_path, sweep) -> None:
    production, from_config, from_tile = sweep
    config = _config(tmp_path, "test")
    tile = _tile(tmp_path, "rp_test/RP100", production)
    assert adopt(tile, config, from_tile, from_config, RUN_SETTINGS) is None
    for name in MODEL_FILES:
        assert os.path.samefile(tile / ts.MODEL_DIR / name, from_tile / ts.MODEL_DIR / name)
    for step in ADOPTED_STEPS:
        assert ts.is_current(step, tile, config, RUN_SETTINGS if step == "sfincs_run" else {})


@pytest.mark.parametrize("change, reason", [
    ("return_period", "return periods"),
    ("slr", "SLR scenarios"),
    ("setting", "sfincs_run step was made from other"),
    ("input", "build step was made from other"),
    ("config", "build step was made from other"),
    ("stale", "not current"),
])
def test_a_tile_runs_sfincs_itself_when_anything_differs(tmp_path, sweep, change, reason) -> None:
    production, from_config, from_tile = sweep
    config = _config(tmp_path, "test", return_period=500 if change == "return_period" else 100,
                     knn=10 if change == "config" else 15, waterlevel_name="SLR_1000" if change == "slr" else "SLR_0")
    tile = _tile(tmp_path, "rp_test/RP100", production)
    settings = {"sfincs_image": "sfincs:2"} if change == "setting" else RUN_SETTINGS
    if change == "input":
        dem = tile / "inputs" / "dem.tif"
        dem.unlink()
        dem.write_bytes(b"another dem")
    if change == "stale":
        (from_tile / ts.MODEL_DIR / "sfincs_map.nc").write_bytes(b"a newer run")
    blocker = adopt(tile, config, from_tile, from_config, settings)
    assert blocker is not None and reason in blocker
    assert not (tile / ts.MODEL_DIR).exists()


def test_a_tile_runs_sfincs_itself_when_the_sweep_predates_a_build_key(tmp_path, sweep) -> None:
    # A sweep made before sfincs.advection existed: neither its resolved_config.yml nor its stamps hold it.
    production, from_config, from_tile = sweep
    old = yaml.safe_load(from_config.read_text())
    del old["sfincs"]["advection"]
    from_config.write_text(yaml.safe_dump(old))
    for step in ADOPTED_STEPS:
        stamp = ts.stamp_path(from_tile, step)
        made = json.loads(stamp.read_text(encoding="utf-8"))
        made["config"].pop("sfincs.advection", None)
        stamp.write_text(json.dumps(made), encoding="utf-8")
    tile = _tile(tmp_path, "rp_test/RP100", production)
    blocker = adopt(tile, _config(tmp_path, "test"), from_tile, from_config, RUN_SETTINGS)
    assert blocker is not None and "not current" in blocker
    assert not (tile / ts.MODEL_DIR).exists()
