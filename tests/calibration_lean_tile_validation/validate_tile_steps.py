"""A calibration tile's kept files, input links, overview-free GeoTIFFs, hydrograph npz and step stamps."""

import gzip
import os
import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import yaml
from affine import Affine

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))

import tile_steps as ts  # noqa: E402
from calibration_paths import (  # noqa: E402
    HYDROGRAPHS_NAME, read_hydrograph_table, same_hop_surfaces, write_hydrograph_table,
)
from gfm_config import tile_grid_path, tile_inputs_root  # noqa: E402
from shapely.geometry import box  # noqa: E402

UTM = Affine(30.0, 0, 500000.0, 0, -30.0, 6000000.0)


def _config(tmp_path: Path, coast_offset_cells: int = 3, advection: int = 0, **flooding) -> Path:
    cfg = {"paths": {"root": str(tmp_path / "root"), "processed_inputs_dir": "{root}/processed_inputs",
                     "figures_root": "{root}/figures", "investigations_root": "{root}/investigations",
                     "run": "{production_run}", "run_root": "{root}/{run}", "production_run": "main_production",
                     "production_run_root": "{root}/{production_run}",
                     "hydromt_data_catalog": "snakemake_workflow/config/data_catalog_gfm.yml"},
           "tile_grid": {"path": "{processed_inputs_dir}/tiling/tile_grid.gpkg"},
           "simulation": {"model_outputs": "{root}/model_outputs", "preprocessing_inputs_dir": None,
                          "flooding": {"knn": 15, "idw_power": 2.0, "waterlevel_epsilon_m": 0.03,
                                       "lake_river_surface": {"method": "msl"}, **flooding}},
           "sfincs": {"coast_offset_cells": coast_offset_cells, "start_ramp_hr": 12, "advection": advection},
           "boundary_conditions": {"storm_tide_source": "gfm_product",
                                   "storm_tide_product_dir": "{processed_inputs_dir}/storm_tide_product",
                                   "station_inputs_dir": "{processed_inputs_dir}",
                                   "waterlevel_nc_dir": "{processed_inputs_dir}/levels",
                                   "nc_filename_template": "levels.nc", "nc_variable_template": "level",
                                   "mdt_correction": {"convert_conventions": False}, "static_level_m": None}}
    path = tmp_path / "config.yml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def _cog(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", dtype="float32", count=1, height=data.shape[0], width=data.shape[1],
                       crs="EPSG:32631", transform=UTM, nodata=np.nan, tiled=True, blockxsize=256, blockysize=256,
                       compress="deflate", predictor=2) as dst:
        dst.write(data, 1)
        dst.build_overviews([2, 4])


def _build_dir(path: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    path.mkdir(parents=True)
    for name in ("sfincs.inp", "sfincs.bnd", "sfincs.msk", "sfincs.ind"):
        (path / name).write_bytes(f"{name} {seed}".encode())
    (path / "sfincs.bzs").write_text("0 1.0 2.0\n3600 1.5 2.5\n")
    gpd.GeoDataFrame({"kind": ["coast", "coast"]}, geometry=gpd.points_from_xy([3.0, 3.1], [51.0, 51.1]),
                     crs="EPSG:4326").to_file(path / "matched_boundary_points.gpkg")
    write_hydrograph_table(path / HYDROGRAPHS_NAME, pd.DataFrame({"elapsed_hr": [0.0, 1.0], 0: [1.0, 1.5],
                                                                   1: [2.0, 2.5]}))
    for name in ("dep_subgrid.tif", "manning_subgrid.tif"):
        data = rng.normal(size=(600, 700)).astype(np.float32)
        data[:3, :5] = np.nan
        _cog(path / "subgrid" / name, data)
    for name in ("sfincs_subgrid.nc", "sfincs.ini", "data_catalog_local.yml", "elevation_combined.tif"):
        (path / name).write_bytes(b"scratch only")
    return path


def test_the_tile_keeps_what_later_steps_read_and_not_the_subgrid_tables(tmp_path) -> None:
    assert set(ts.KEPT_BUILD_FILES) == {
        "sfincs.inp", "sfincs.bnd", "sfincs.bzs.gz", "sfincs.msk", "sfincs.ind", "matched_boundary_points.gpkg",
        HYDROGRAPHS_NAME, "subgrid/dep_subgrid.tif", "subgrid/manning_subgrid.tif"}
    # The SFINCS run's files run_final_tile.sh copies from scratch into the tile's model folder.
    run_files = set(re.findall(r'cp -f "\$WORK/([\w.]+)" "\$SM/',
                               (REPO_ROOT / "sfincs_tiles" / "run_final_tile.sh").read_text()))
    assert run_files == {"sfincs_map.nc", "sfincs.log", "sfincs_hpc_run.log"}
    kept = {*ts.KEPT_BUILD_FILES, *run_files, ts.HMAX_NAME}
    tile = tmp_path / "root" / "sfincs_comparison" / "7"
    config = _config(tmp_path)
    for step in ("models", "downscale", "result"):
        inputs, _, _ = ts.step_spec(step, tile, config)
        model_files = {p.relative_to(tile / ts.MODEL_DIR).as_posix() for p in inputs if ts.MODEL_DIR in p.parts}
        assert model_files <= kept, (step, model_files - kept)
    assert not kept & {"sfincs_subgrid.nc", "sfincs.ini", "sfincs.bzs", "elevation_combined.tif", "manning_n.tif"}


def test_install_writes_the_kept_files_and_keeps_unchanged_ones(tmp_path) -> None:
    build, model = _build_dir(tmp_path / "scratch"), tmp_path / "tile" / "sfincs_model"
    assert ts.install_model(build, model) == list(ts.KEPT_BUILD_FILES)
    assert sorted(p.relative_to(model).as_posix() for p in model.rglob("*") if p.is_file()) == sorted(
        ts.KEPT_BUILD_FILES)
    assert gzip.decompress((model / "sfincs.bzs.gz").read_bytes()) == (build / "sfincs.bzs").read_bytes()
    for name in ("subgrid/dep_subgrid.tif", "subgrid/manning_subgrid.tif"):
        with rasterio.open(build / name) as src, rasterio.open(model / name) as dst:
            assert src.overviews(1) and not dst.overviews(1)
            assert dst.profile["compress"] == "zstd" and dst.profile["blockxsize"] == 512
            assert np.array_equal(src.read().view(np.uint32), dst.read().view(np.uint32))
            assert (dst.crs, dst.transform, np.isnan(dst.nodata)) == (src.crs, src.transform, True)

    mtimes = {n: (model / n).stat().st_mtime_ns for n in ts.KEPT_BUILD_FILES}
    rebuilt = _build_dir(tmp_path / "scratch2")  # same data, files written anew (gpkg/npz record their time)
    assert ts.install_model(rebuilt, model) == []
    assert mtimes == {n: (model / n).stat().st_mtime_ns for n in ts.KEPT_BUILD_FILES}
    (rebuilt / "sfincs.bnd").write_bytes(b"moved boundary")
    assert ts.install_model(rebuilt, model) == ["sfincs.bnd"]
    assert (model / "sfincs.bnd").read_bytes() == b"moved boundary"
    assert not list(model.rglob(".*tmp*"))


def test_link_or_copy_follows_a_replaced_source_and_copies_where_links_fail(tmp_path, monkeypatch) -> None:
    src, dst = tmp_path / "production" / "dem.tif", tmp_path / "tile" / "dem.tif"
    src.parent.mkdir()
    dst.parent.mkdir()
    src.write_bytes(b"first")
    assert ts.link_or_copy(src, dst) == "linked" and os.path.samefile(src, dst)
    new = src.with_name("dem.tif.tmp")
    new.write_bytes(b"second")
    os.replace(new, src)  # production rewrites an input: a new file
    assert dst.read_bytes() == b"first"
    assert ts.link_or_copy(src, dst) == "linked" and dst.read_bytes() == b"second"

    def no_links(*_):
        raise OSError("hardlinks not supported")

    monkeypatch.setattr(ts.os, "link", no_links)
    copy = tmp_path / "tile" / "copy.tif"
    assert ts.link_or_copy(src, copy) == "copied" and copy.read_bytes() == b"second"
    assert copy.stat().st_mtime_ns == src.stat().st_mtime_ns and not os.path.samefile(src, copy)
    inode = copy.stat().st_ino
    assert ts.link_or_copy(src, copy) == "copied" and copy.stat().st_ino == inode


def test_hydrograph_table_round_trips_losslessly_like_the_csv_it_replaces(tmp_path) -> None:
    rng = np.random.default_rng(1)
    hydro = pd.DataFrame(rng.normal(size=(145, 3)) * 1.23456789)
    hydro.insert(0, "elapsed_hr", np.arange(145) * 1.0)
    write_hydrograph_table(tmp_path / HYDROGRAPHS_NAME, hydro)
    back = read_hydrograph_table(tmp_path / HYDROGRAPHS_NAME)
    assert list(back.columns) == ["elapsed_hr", "0", "1", "2"]
    assert (back.dtypes == np.float64).all()
    assert np.array_equal(back.to_numpy(), hydro.to_numpy())
    hydro.to_csv(tmp_path / "h.csv", index=False)
    csv = pd.read_csv(tmp_path / "h.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(back, csv)


def test_a_step_is_redone_when_its_inputs_or_settings_change(tmp_path) -> None:
    config = _config(tmp_path)
    tile = tmp_path / "root" / "sfincs_comparison" / "7"
    (tile / "inputs").mkdir(parents=True)
    for name in ts.INPUT_NAMES:
        (tile / "inputs" / name).write_bytes(b"input")
    ts.install_model(_build_dir(tmp_path / "scratch"), tile / ts.MODEL_DIR)
    settings = {"sfincs_image": "sfincs:1"}
    assert not ts.is_current("build", tile, config, settings)  # no stamp yet
    ts.record("build", tile, config, settings)
    assert ts.is_current("build", tile, config, settings)
    assert not ts.is_current("build", tile, config, {**settings, "sfincs_image": "sfincs:2"})

    dem = tile / "inputs" / "dem.tif"
    os.utime(dem, ns=(dem.stat().st_atime_ns, dem.stat().st_mtime_ns + 10**9))
    assert not ts.is_current("build", tile, config, settings)
    ts.record("build", tile, config, settings)
    ts.record("models", tile, config, {})
    (tile / "outputs" / "model_runs.json").write_text("{}")
    assert ts.is_current("models", tile, config, {})

    # A solver setting: the flood-model runs redo, the SFINCS build stays.
    solver = _config(tmp_path, waterlevel_epsilon_m=0.05)
    assert ts.is_current("build", tile, solver, settings) and not ts.is_current("models", tile, solver, {})
    # A seeding setting: both.
    seeding = _config(tmp_path, knn=10)
    assert not ts.is_current("build", tile, seeding, settings) and not ts.is_current("models", tile, seeding, {})
    # The coast offset: the SFINCS build redoes, the flood-model runs stay.
    offset = _config(tmp_path, coast_offset_cells=2)
    assert not ts.is_current("build", tile, offset, settings) and ts.is_current("models", tile, offset, {})
    # SFINCS's advection switch: likewise.
    advection = _config(tmp_path, advection=1)
    assert not ts.is_current("build", tile, advection, settings) and ts.is_current("models", tile, advection, {})
    # A config without a build key (a calibration made before it existed): stale, not an error.
    without = yaml.safe_load(config.read_text())
    del without["sfincs"]["advection"]
    config.write_text(yaml.safe_dump(without))
    assert not ts.is_current("build", tile, config, settings) and ts.is_current("models", tile, config, {})

    _config(tmp_path)
    (tile / ts.MODEL_DIR / "subgrid" / "manning_subgrid.tif").unlink()
    assert not ts.is_current("build", tile, config, settings)  # an output is missing


def test_cli_prints_the_state_and_the_production_inputs_dir(tmp_path, capsys) -> None:
    config = _config(tmp_path)
    tile = tmp_path / "root" / "sfincs_comparison" / "7"
    ts.main(["state", "downscale", "--tile-dir", str(tile), "--config", str(config)])
    assert capsys.readouterr().out.strip() == "stale"
    ts.main(["inputs-dir", "--config", str(config), "--tile-id", "7"])
    assert Path(capsys.readouterr().out.strip()) == tmp_path / "root" / "model_outputs" / "7" / "inputs"
    with pytest.raises(SystemExit):
        ts.main(["record", "build", "--tile-dir", str(tile), "--config", str(config), "--setting", "no_value"])


def test_production_inputs_dir_follows_preprocessing_inputs_dir(tmp_path) -> None:
    config = _config(tmp_path)
    assert tile_inputs_root(config) == tmp_path / "root" / "model_outputs"
    cfg = yaml.safe_load(config.read_text())
    cfg["simulation"]["preprocessing_inputs_dir"] = "{root}/main_production/inputs"
    config.write_text(yaml.safe_dump(cfg))
    assert tile_inputs_root(config) == tmp_path / "root" / "main_production" / "inputs"


def test_the_result_step_stamps_only_the_runs_of_its_return_period(tmp_path) -> None:
    config = _config(tmp_path)
    cfg = yaml.safe_load(config.read_text())
    cfg["calibration_return_period"] = 10
    config.write_text(yaml.safe_dump(cfg))
    tile = tmp_path / "root" / "cal_RP10" / "7"
    outputs = tile / "outputs"
    outputs.mkdir(parents=True)
    for name in ("bathtub_waterdepth_RP10_SLR_0.tif", "bathtub_waterdepth_RP100_SLR_0.tif"):
        (outputs / name).write_bytes(b"x")
    inputs, _, _ = ts.step_spec("result", tile, config)
    assert [p.name for p in inputs if p.parent == outputs and p.suffix == ".tif"] == [
        "bathtub_waterdepth_RP10_SLR_0.tif"]


def _partner_grid(config: Path) -> Path:
    # Tile 1 (hop 0) with tiles 2 (hop 0) and 3 (hop 1) across its sides, 4 (hop 0) across one but in
    # another component, 5 (hop 0) at a corner only; each with production's first, second and final surfaces.
    grid = gpd.GeoDataFrame({"tile_id": [1, 2, 3, 4, 5], "hop_distance": [0, 0, 1, 0, 0],
                             "component_id": [0, 0, 0, 1, 0]},
                            geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1), box(0, 1, 1, 2), box(-1, 0, 0, 1),
                                      box(1, 1, 2, 2)], crs="EPSG:4326")
    tile_grid_path(config).parent.mkdir(parents=True)
    grid.to_file(tile_grid_path(config))
    production = tile_inputs_root(config)
    for tile_id in grid["tile_id"]:
        inputs = production / str(tile_id) / "inputs"
        (inputs / "lake_river_surface.tif").parent.mkdir(parents=True)
        (inputs / "lake_river_surface.tif").write_bytes(b"final %d" % tile_id)
        for stage in ("first", "second"):
            (inputs / stage).mkdir()
            (inputs / stage / "lake_river_surface.tif").write_bytes(b"%s %d" % (stage.encode(), tile_id))
    return production


def test_only_the_same_hop_partners_second_surfaces_are_linked_and_stamped_and_other_links_removed(
        tmp_path, capsys) -> None:
    config = _config(tmp_path)
    production = _partner_grid(config)
    tile = tmp_path / "root" / "sfincs_comparison" / "1"
    stale = tile / "inputs" / "same_hop" / "9_lake_river_surface.tif"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old partner")
    ts.main(["link-same-hop", "--config", str(config), "--tile-id", "1", "--inputs-dir", str(tile / "inputs")])
    assert capsys.readouterr().out.splitlines() == ["  9_lake_river_surface.tif: removed",
                                                    "  2_lake_river_surface.tif: linked"]
    link = tile / "inputs" / "same_hop" / "2_lake_river_surface.tif"
    assert same_hop_surfaces(tile / "inputs") == [link]
    assert os.path.samefile(link, production / "2" / "inputs" / "second" / "lake_river_surface.tif")
    for step in ("build", "models", "sfincs_run"):
        assert link in ts.step_spec(step, tile, config)[0]


def test_a_partner_second_surface_missing_fails_and_a_production_run_without_them_links_none(tmp_path) -> None:
    config = _config(tmp_path)
    production = _partner_grid(config)
    inputs = tmp_path / "root" / "sfincs_comparison" / "1" / "inputs"
    ts.link_same_hop_surfaces(config, 1, inputs)
    (production / "2" / "inputs" / "second" / "lake_river_surface.tif").unlink()
    with pytest.raises(FileNotFoundError, match="same-hop partners"):
        ts.link_same_hop_surfaces(config, 1, inputs)
    (production / "1" / "inputs" / "second" / "lake_river_surface.tif").unlink()
    lines = ts.link_same_hop_surfaces(config, 1, inputs)
    assert "no same-hop partner surfaces" in lines[0] and same_hop_surfaces(inputs) == []
