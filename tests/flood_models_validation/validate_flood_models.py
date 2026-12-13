"""Synthetic checks of the bathtub, straight-line and variant models of flood_depth_dense."""

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from affine import Affine

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / d) for d in ("src", "snakemake_workflow/scripts")]
from flood_model import flood_depth_dense, seed_level_idw, straight_line_level  # noqa: E402
from flood_variants import VARIANTS, base_variant, run_key, variant_flooding  # noqa: E402

TRANSFORM = Affine(30.0, 0, 0, 0, -30.0, 0)
CELLS = {"cell_dx_m": 30.0, "cell_dy_m": 30.0}


def _strip_tile(n_rows: int = 20, n_cols: int = 30):
    # Ocean in the first column, land rising 0.1 m per cell inland, a closed pit at (10, 20).
    mask = np.zeros((n_rows, n_cols), dtype=np.int8)
    mask[:, 0] = 1
    dem = np.tile(np.arange(n_cols, dtype=np.float32) * 0.1, (n_rows, 1))
    dem[8:13, 18:23] = 5.0
    dem[10, 20] = -1.0
    rows = np.arange(n_rows)
    cols = np.zeros(n_rows, dtype=int)
    return dem, mask, rows, cols


def test_straight_line_level_matches_brute_force_within_a_bin() -> None:
    rng = np.random.default_rng(1)
    shape = (25, 35)
    rows, cols = rng.integers(0, shape[0], 12), rng.integers(0, shape[1], 12)
    values = rng.uniform(1.0, 2.0, 12)
    rr, cc = np.indices(shape)
    level = straight_line_level(rows, cols, values, 2e-3, 30.0, 30.0, rr.ravel(), cc.ravel(), bin_m=0.01).reshape(shape)
    d = np.hypot(rr[..., None] - rows, cc[..., None] - cols) * 30.0
    exact = (values - 2e-3 * d).max(axis=-1)
    assert np.all(level <= exact + 1e-9)
    assert np.all(exact - level < 0.01 + 1e-9)


def test_straight_line_distance_uses_the_cell_width_and_height() -> None:
    east, south = straight_line_level(np.array([10]), np.array([10]), np.array([1.0]), 1e-3, 15.0, 30.0,
                                      np.array([10, 20]), np.array([20, 10]), bin_m=0.01)
    assert east == pytest.approx(1.0 - 1e-3 * 10 * 15.0)
    assert south == pytest.approx(1.0 - 1e-3 * 10 * 30.0)


def test_seed_level_idw_is_the_seed_value_on_a_flat_coast() -> None:
    level = seed_level_idw((40, 40), np.arange(40), np.zeros(40, dtype=int), np.full(40, 1.5), k=5, idw_power=2,
                           **CELLS)
    assert np.allclose(level, 1.5)


def test_bathtub_floods_the_closed_pit_and_the_connected_one_does_not() -> None:
    dem, mask, rows, cols = _strip_tile()
    common = dict(seed_rows=rows, seed_cols=cols, seed_values=np.full(len(rows), 1.0), ocean_code=1, idw_power=2.0,
                  **CELLS)
    bath, _ = flood_depth_dense(dem, mask, np.ones_like(dem), TRANSFORM, model="bathtub", **common)
    conn, _ = flood_depth_dense(dem, mask, np.ones_like(dem), TRANSFORM, model="bathtub_connected", **common)
    assert bath[10, 20] == pytest.approx(2.0)
    assert conn[10, 20] == 0.0
    # Land below 1.0 m along the open strip is wet in both, at level - ground.
    assert conn[0, 5] == pytest.approx(0.5) and bath[0, 5] == pytest.approx(0.5)
    assert conn[0, 10] == 0.0


def test_eikonal_high_seed_does_not_cross_the_sea_to_the_opposite_shore() -> None:
    # Two shores of a strait across the whole tile: north seeded at 5 m, south at 1 m.
    mask = np.zeros((40, 30), dtype=np.int8)
    mask[15:25, :] = 1
    dem = np.where(mask == 1, 0.0, 2.0).astype(np.float32)
    friction = np.where(mask == 1, 0.0002, 0.0012).astype(np.float32)  # water vs land class, per m
    cols = np.arange(30)
    rows = np.concatenate([np.full(30, 15), np.full(30, 24)])
    values = np.concatenate([np.full(30, 5.0), np.full(30, 1.0)])
    depth, _ = flood_depth_dense(dem, mask, friction, TRANSFORM, seed_rows=rows, seed_cols=np.tile(cols, 2),
                                 seed_values=values, ocean_code=1, idw_power=2.0, **CELLS)
    assert (depth[:15] > 0).any()          # the north shore floods from its own seeds
    assert (depth[25:] == 0).all()         # 1 m seeds, 2 m ground: the 5 m seeds must not reach it


def test_straight_line_attenuates_with_distance() -> None:
    dem, mask, rows, cols = _strip_tile()
    depth, diag = flood_depth_dense(dem, mask, np.ones_like(dem), TRANSFORM, seed_rows=rows, seed_cols=cols,
                                    seed_values=np.full(len(rows), 1.0), ocean_code=1, **CELLS,
                                    model="straight_line", attenuation_m_per_m=1e-3)
    # Level 1.0 - 0.03 m per cell: wet while 1.0 - 0.03 c > 0.1 c, i.e. c < 7.7.
    assert depth[0, 7] > 0 and depth[0, 8] == 0.0
    assert depth[0, 5] == pytest.approx(1.0 - 0.15 - 0.5, abs=0.03)
    assert diag["model"] == "straight_line"


def test_straight_line_needs_a_rate() -> None:
    dem, mask, rows, cols = _strip_tile()
    with pytest.raises(ValueError):
        flood_depth_dense(dem, mask, np.ones_like(dem), TRANSFORM, seed_rows=rows, seed_cols=cols,
                          seed_values=np.ones(len(rows)), model="straight_line", **CELLS)


def test_variant_flooding_sets_model_parameter_and_cap() -> None:
    flooding = {"model": "eikonal", "friction_source": "landcover", "friction_scale_factor": 0.25,
                "uniform_attenuation_m_per_km": 0.2,
                "volume_cap": {"enabled": False}}
    v = variant_flooding(flooding, "eikonal_uniform_cap", 0.15)
    assert (v["model"], v["friction_source"], v["uniform_attenuation_m_per_km"]) == ("eikonal", "uniform", 0.15)
    assert v["volume_cap"]["enabled"] and not flooding["volume_cap"]["enabled"]
    b = variant_flooding(flooding, "bathtub", 0.4)
    assert b["model"] == "bathtub" and b["friction_scale_factor"] == 0.25
    assert run_key("eikonal_landcover_cap", 0.25) == "eikonal_landcover_cap_fsf0.25"
    assert run_key("straight_line", 0.2) == "straight_line_rate0.2"
    assert len(VARIANTS) == 9
    for name, spec in VARIANTS.items():  # a capped variant differs from its base only in the cap
        assert {**VARIANTS[base_variant(name)], "cap": spec["cap"]} == spec
    assert variant_flooding(flooding, "bathtub_connected_cap")["volume_cap"]["enabled"]


def _run_config(model_outputs: str, preprocessing_inputs_dir: str | None) -> dict:
    return {"paths": {"root": "/r", "figures_root": "{root}/figures", "run": "case/local_input",
                      "run_root": "{root}/{run}", "processed_inputs_dir": "{root}/processed_inputs",
                      "investigations_root": "{root}/investigations", "production_run": "main_production",
                      "production_run_root": "{root}/{production_run}"},
            "simulation": {"model_outputs": model_outputs, "preprocessing_inputs_dir": preprocessing_inputs_dir,
                           "flooding": {"model": "eikonal", "friction_source": "landcover",
                                        "friction_scale_factor": 0.25, "uniform_attenuation_m_per_km": 0.2,
                                        "volume_cap": {"enabled": False}}},
            "boundary_conditions": {"stations_cache_dir": "{run_root}/processed_inputs/WL_scenarios_cache"},
            "postprocessing": {"merged_outputs": "{run_root}/merged_results"},
            "visualization": {"output_dir": "{figures_root}/{run}"},
            "validation": {"output_dir": "{run_root}/validation", "runs": {}},
            "hpc": {"jobs_dir": "{run_root}/hpc_jobs"}}


def _expanded(config: dict) -> dict:
    from config_utils import _expand_paths, path_substitutions

    return _expand_paths(config, path_substitutions(config["paths"]))


def test_variant_config_moves_the_run_root_and_keeps_the_inputs() -> None:
    from flood_variants import variant_config

    config = _run_config("{run_root}/model_outputs", None)
    v = _expanded(variant_config(config, "straight_line", 0.15))
    run_root = "/r/case/local_input__straight_line"
    assert (v["simulation"]["model_outputs"], v["postprocessing"]["merged_outputs"], v["hpc"]["jobs_dir"]) == (
        f"{run_root}/model_outputs", f"{run_root}/merged_results", f"{run_root}/hpc_jobs")
    assert v["validation"]["output_dir"] == f"{run_root}/validation"
    assert v["visualization"]["output_dir"] == "/r/figures/case/local_input__straight_line"
    # The base run's per-tile inputs and station caches.
    assert v["simulation"]["preprocessing_inputs_dir"] == "/r/case/local_input/model_outputs"
    assert v["boundary_conditions"]["stations_cache_dir"] == "/r/case/local_input/processed_inputs/WL_scenarios_cache"
    assert v["simulation"]["flooding"]["model"] == "straight_line"
    assert v["simulation"]["flooding"]["uniform_attenuation_m_per_km"] == 0.15
    assert config["paths"]["run"] == "case/local_input"


def test_variant_of_a_run_on_production_tiles_writes_production_variant_results() -> None:
    from flood_variants import variant_config

    config = _run_config("{root}/main_production{variant}/model_outputs", "{root}/tiles")
    assert _expanded(config)["simulation"]["model_outputs"] == "/r/main_production/model_outputs"
    v = _expanded(variant_config(config, "bathtub"))
    assert v["simulation"]["model_outputs"] == "/r/main_production__bathtub/model_outputs"
    assert v["simulation"]["preprocessing_inputs_dir"] == "/r/tiles"
    assert v["hpc"]["jobs_dir"] == "/r/case/local_input__bathtub/hpc_jobs"


def test_best_per_tile_run_reads_each_tiles_parameter(tmp_path) -> None:
    from flood_variants import TILE_PARAMETERS_KEY, split_run_name, tile_flooding, variant_config

    assert split_run_name("eikonal_landcover_cap_best_per_tile") == ("eikonal_landcover_cap", True)
    assert split_run_name("eikonal_uniform") == ("eikonal_uniform", False)
    with pytest.raises(ValueError, match="unknown flood-model run"):
        split_run_name("bathtub_best_per_tile")

    config = _run_config("{run_root}/model_outputs", "{root}/tiles")
    single = _expanded(variant_config(config, "eikonal_uniform", 0.1))["simulation"]["flooding"]
    assert TILE_PARAMETERS_KEY not in single and tile_flooding(single, 1) is single
    flooding = _expanded(variant_config(config, "eikonal_uniform_best_per_tile", 0.1))["simulation"]["flooding"]
    assert flooding[TILE_PARAMETERS_KEY] == "/r/case/local_input__eikonal_uniform_best_per_tile/tile_parameters.csv"

    table = tmp_path / "tile_parameters.csv"
    table.write_text("tile_id,parameter,source\n1,0.45,best_per_tile\n2,0.1,global_value\n")
    flooding[TILE_PARAMETERS_KEY] = str(table)
    assert tile_flooding(flooding, "1")["uniform_attenuation_m_per_km"] == 0.45
    assert tile_flooding(flooding, 2)["uniform_attenuation_m_per_km"] == 0.1
    assert tile_flooding({**flooding, "friction_source": "landcover"}, 1)["friction_scale_factor"] == 0.45
    with pytest.raises(ValueError, match="no parameter for tile 3"):
        tile_flooding(flooding, 3)


def test_tile_parameters_take_the_best_value_and_fall_back_to_the_calibrated_one() -> None:
    import pandas as pd
    from write_tile_parameters import tile_parameters

    # Tile 1 is best at 0.2, tile 2 ties, tile 3 floods nowhere, tile 9 is not calibrated.
    matched = {1: (5.0, 8.0), 2: (6.0, 6.0), 3: (0.0, 0.0)}
    rows = [{"tile_id": t, "variant": "eikonal_uniform", "parameter": p, "run_key": f"eikonal_uniform_rate{p}",
             "matched_km2": m, "model_only_km2": 10.0 - m if m else 0.0, "sfincs_only_km2": 0.0,
             "CSI": m / 10.0 if m else float("nan")}
            for t, ms in matched.items() for p, m in zip((0.1, 0.2), ms)]
    per_tile = pd.DataFrame(rows)
    out = tile_parameters(per_tile, "eikonal_uniform", 0.1, [1, 2, 3], [1, 2, 3, 9]).set_index("tile_id")
    assert out["parameter"].to_dict() == {1: 0.2, 2: 0.1, 3: 0.1, 9: 0.1}
    assert out["source"].to_dict() == {1: "best_per_tile", 2: "best_per_tile", 3: "best_per_tile", 9: "global_value"}
    with pytest.raises(ValueError, match="1 of 3 calibrated"):  # a half-scored sweep
        tile_parameters(per_tile.iloc[1:], "eikonal_uniform", 0.1, [1, 2, 3], [1, 2, 3, 9])


def _tiles(boxes: dict, crs: str = "EPSG:4326"):
    import geopandas as gpd
    from shapely.geometry import box

    return gpd.GeoDataFrame({"tile_id": list(boxes)}, geometry=[box(*b) for b in boxes.values()], crs=crs)


def test_another_scenarios_tiles_take_the_factor_of_the_production_tile_they_lie_on() -> None:
    import pandas as pd
    from write_tile_parameters import tile_parameters_by_location

    production = _tiles({0: (0, 50, 1, 51), 1: (1, 50, 2, 51), 2: (2, 50, 3, 51)})
    table = pd.DataFrame({"tile_id": [0, 1, 2], "parameter": [0.05, 0.4, 0.25],
                          "source": ["best_per_tile", "best_per_tile", "global_value"]})
    # A fine tiling reuses ids 0 and 1 elsewhere; 2 straddles a side, 3 only touches the grid.
    fine = _tiles({0: (1.2, 50.2, 1.3, 50.3), 1: (2.2, 50.2, 2.3, 50.3), 2: (0.9, 50.2, 1.3, 50.3), 3: (3, 50, 3.1, 50.1)})
    for crs in ("EPSG:4326", "EPSG:32631"):
        out = tile_parameters_by_location(fine.to_crs(crs), production, table, 0.3).set_index("tile_id")
        assert out["parameter"].to_dict() == {0: 0.4, 1: 0.25, 2: 0.4, 3: 0.3}, crs
        assert out["source"].tolist() == ["best_per_tile", "global_value", "best_per_tile", "global_value"]
        assert out["production_tile_id"].dropna().to_dict() == {0: 1, 1: 2, 2: 1}
    # A subset of production's tiles, touching each other, keeps every tile's own value.
    subset = tile_parameters_by_location(production.iloc[[2, 0]], production, table, 0.3)
    assert subset["production_tile_id"].tolist() == subset["tile_id"].tolist() == [0, 2]
    assert subset["parameter"].tolist() == [0.05, 0.25]
    with pytest.raises(ValueError, match="no parameter for 1 of its"):
        tile_parameters_by_location(fine, production, table.iloc[:2], 0.3)


def test_the_tile_parameter_table_of_a_scenario_needs_productions(tmp_path, monkeypatch) -> None:
    import pandas as pd
    import write_tile_parameters as wtp

    def config(run: str, grid: str, name: str = "eikonal_landcover_best_per_tile") -> str:
        root = tmp_path.as_posix()
        path = tmp_path / f"{run.replace('/', '_')}__{name}.yml"
        path.write_text(yaml.safe_dump({
            "paths": {"root": root, "run": f"{run}__{name}", "production_run": "main_production"},
            "tile_grid": {"path": f"{root}/{grid}"},
            "simulation": {"model_outputs": f"{root}/{run}__{name}/model_outputs",
                           "flooding": {"model": "eikonal", "friction_source": "landcover", "volume_cap": {"enabled": False},
                                        "friction_scale_factor": 0.3,
                                        "tile_parameters": f"{root}/{run}__{name}/tile_parameters.csv"}}}))
        return str(path)

    def write(*argv: str) -> None:
        monkeypatch.setattr("sys.argv", ["write_tile_parameters.py", *argv])
        wtp.main()

    monkeypatch.setattr(wtp, "load_config", lambda p: yaml.safe_load(Path(p).read_text()))
    _tiles({0: (0, 50, 1, 51), 1: (1, 50, 2, 51)}).to_file(tmp_path / "grid.gpkg")
    _tiles({0: (1.2, 50.2, 1.3, 50.3)}).to_file(tmp_path / "fine.gpkg")
    production, case = config("main_production", "grid.gpkg"), config("case/local_input__cosmos", "fine.gpkg")
    with pytest.raises(SystemExit, match="production-config is for every scenario but production"):
        write("--config", case)
    with pytest.raises(SystemExit, match="production-config is for every scenario but production"):
        write("--config", production, "--production-config", production)
    with pytest.raises(SystemExit, match="must be production's"):
        write("--config", case, "--production-config",
              config("main_production", "grid.gpkg", "eikonal_uniform_best_per_tile"))
    with pytest.raises(SystemExit, match="writes it first"):
        write("--config", case, "--production-config", production)
    table = tmp_path / "main_production__eikonal_landcover_best_per_tile" / "tile_parameters.csv"
    table.parent.mkdir()
    table.write_text("tile_id,parameter,source\n0,0.05,best_per_tile\n1,0.4,best_per_tile\n")
    write("--config", case, "--production-config", production)
    run = tmp_path / "case" / "local_input__cosmos__eikonal_landcover_best_per_tile"
    assert pd.read_csv(run / "tile_parameters.csv")["parameter"].tolist() == [0.4]
    # A changed factor: refused on top of results, taken once they are cleared.
    table.write_text("tile_id,parameter,source\n0,0.05,best_per_tile\n1,0.6,best_per_tile\n")
    (run / "model_outputs" / "0" / "results").mkdir(parents=True)
    with pytest.raises(SystemExit, match="clear those first"):
        write("--config", case, "--production-config", production)
    (run / "model_outputs" / "0" / "results").rmdir()
    write("--config", case, "--production-config", production)
    assert pd.read_csv(run / "tile_parameters.csv")["parameter"].tolist() == [0.6]
