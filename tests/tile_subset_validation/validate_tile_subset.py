"""Production tiles under a local-input footprint, closed over the edge exchange; where the subsets go."""

import sys
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "preparation"), str(REPO / "src")]
from select_country_tiles import core_tile_ids_under_footprint  # noqa: E402
from tiles import exchange_closure  # noqa: E402


def _grid() -> gpd.GeoDataFrame:
    # Three 1-degree tiles in a row, one component; tile 3 (hop 1) is seeded by tile 2 (hop 0), which is
    # updated from tile 1.
    return gpd.GeoDataFrame({"tile_id": [1, 2, 3], "hop_distance": [0, 0, 1], "component_id": [0, 0, 0]},
                            geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1), box(2, 0, 3, 1)], crs="EPSG:4326")


def test_footprint_core_excludes_tiles_that_only_touch() -> None:
    fine = gpd.GeoDataFrame(geometry=[box(2.2, 0.2, 2.4, 0.4), box(2.4, 0.2, 2.6, 0.4)], crs="EPSG:4326")
    assert core_tile_ids_under_footprint(_grid(), fine) == {3}
    edge = gpd.GeoDataFrame(geometry=[box(0.5, 0, 1, 1)], crs="EPSG:4326")
    assert core_tile_ids_under_footprint(_grid(), edge) == {1}


def test_footprint_in_another_crs_selects_the_same_tiles() -> None:
    fine = gpd.GeoDataFrame(geometry=[box(2.2, 0.2, 2.4, 0.4)], crs="EPSG:4326").to_crs("EPSG:3857")
    assert core_tile_ids_under_footprint(_grid(), fine) == {3}


def test_closure_adds_the_seeding_tile_and_its_same_hop_partner_for_its_first_solve() -> None:
    assert exchange_closure(_grid(), {3}) == ({2, 3}, {1})
    assert exchange_closure(_grid(), {1}) == ({1}, {2})


def test_closure_adds_the_tiles_whose_surfaces_its_first_solves_stand_on() -> None:
    # Hop 0 tiles 1-3 in a row, hop 1 tiles 4-6 on top of them. Tile 4's update takes tile 5's first
    # solve, which stands on tile 5's surface, which takes tile 6's second surface.
    grid = gpd.GeoDataFrame({"tile_id": [1, 2, 3, 4, 5, 6], "hop_distance": [0, 0, 0, 1, 1, 1],
                             "component_id": [0] * 6},
                            geometry=[box(x, y, x + 1, y + 1) for y in (0, 1) for x in (0, 1, 2)], crs="EPSG:4326")
    assert exchange_closure(grid, {4}) == ({1, 2, 4}, {3, 5, 6})


def test_closure_reaches_two_same_hop_steps_for_the_surfaces() -> None:
    # Hop 0 tiles 1-4 in a row. Tile 1's update takes tile 2's first solve; tile 2's surface takes tile 3's
    # second surface, which takes tile 4's first surface.
    grid = gpd.GeoDataFrame({"tile_id": [1, 2, 3, 4], "hop_distance": [0] * 4, "component_id": [0] * 4},
                            geometry=[box(x, 0, x + 1, 1) for x in range(4)], crs="EPSG:4326")
    assert exchange_closure(grid, {1}) == ({1}, {2, 3, 4})


def test_a_footprint_subset_is_written_to_out(tmp_path, monkeypatch) -> None:
    import pytest
    import select_country_tiles
    import yaml

    grid, fine, out = tmp_path / "tile_grid.gpkg", tmp_path / "fine.gpkg", tmp_path / "subsets" / "case.gpkg"
    _grid().to_file(grid)
    gpd.GeoDataFrame(geometry=[box(2.2, 0.2, 2.4, 0.4)], crs="EPSG:4326").to_file(fine)
    config = tmp_path / "config.yml"
    paths = {"root": tmp_path.as_posix(), "processed_inputs_dir": "{root}/processed_inputs",
             "figures_root": "{root}/figures", "investigations_root": "{root}/investigations",
             "run": "{production_run}", "run_root": "{root}/{run}", "production_run": "main_production",
             "production_run_root": "{root}/{production_run}"}
    config.write_text(yaml.safe_dump({"paths": paths, "tile_grid": {"path": grid.as_posix()},
                                      "validation": {}}))
    argv = ["select_country_tiles.py", "--config", str(config), "--footprint", str(fine)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):  # --out is required
        select_country_tiles.main()
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(out)])
    select_country_tiles.main()
    written = gpd.read_file(out)
    assert sorted(written["tile_id"]) == [1, 2, 3] and set(written["component_id"]) == {0}


def test_the_delta_subset_holds_the_partners_its_tiles_take(tmp_path) -> None:
    import build_delta_tile_subset
    import yaml

    grid, deltas = tmp_path / "tile_grid.gpkg", tmp_path / "deltas.shp"
    _grid().to_file(grid)
    gpd.GeoDataFrame({"Id": [7]}, geometry=[box(2.4, 0.4, 2.6, 0.6)], crs="EPSG:4326").to_file(deltas)
    paths = {"root": tmp_path.as_posix(), "processed_inputs_dir": "{root}/processed_inputs",
             "figures_root": "{root}/figures", "investigations_root": "{root}/investigations",
             "run": "{production_run}", "run_root": "{root}/{run}", "production_run": "main_production",
             "production_run_root": "{root}/{production_run}", "deltas_shapefile": deltas.as_posix()}
    config = tmp_path / "config.yml"
    config.write_text(yaml.safe_dump({"paths": paths, "tile_grid": {"path": grid.as_posix()}}))
    selected = build_delta_tile_subset.build_delta_tile_subset(config, buffer_deg=0.1)
    assert sorted(selected["tile_id"]) == [1, 2, 3]  # tile 3, its seeding tile 2, and 2's partner 1


def test_a_benchmark_without_regions_is_an_error(monkeypatch) -> None:
    from types import SimpleNamespace

    import pytest
    import select_country_tiles

    monkeypatch.setattr(select_country_tiles, "find_benchmark_keys", lambda catalog, isos: ["bench"])
    catalog = SimpleNamespace(get_source=lambda key: SimpleNamespace(meta={}))
    with pytest.raises(ValueError, match="bench has no meta.regions"):
        select_country_tiles._core_tile_ids(_grid(), catalog, ["GBR"])


def _scenario(name: str) -> dict:
    # A scenario's config (production: config.yml) on a stand-in data root, expanded.
    from config_utils import _expand_paths, materialize_config, path_substitutions

    config_dir = REPO / "snakemake_workflow" / "config"
    config = materialize_config(config_dir / "config.yml", [] if name == "production" else [config_dir / f"{name}.yml"])
    config["paths"]["root"] = "/r"
    return _expand_paths(config, path_substitutions(config["paths"]))


def test_case_study_tile_grids_lie_where_their_builders_write_them() -> None:
    import build_delta_tile_subset
    import build_england_fine_tiles
    import build_sf_bay_fine_tiles
    import build_wales_fine_tiles
    from tiles import tiling_subsets_dir

    production = _scenario("production")
    subsets = tiling_subsets_dir(production["tile_grid"]["path"])
    for name in ("deltas_ssp126", "deltas_ssp245"):
        assert Path(_scenario(name)["tile_grid"]["path"]) == subsets / f"{build_delta_tile_subset.SUBSET_NAME}.gpkg"
    # select_country_tiles.py --benchmark-key scotland_sepa_coastal_m --region firth_of_forth
    assert Path(_scenario("scotland_local_input")["tile_grid"]["path"]) == (
        subsets / "calibration" / "scotland_sepa_coastal_m_firth_of_forth.gpkg")
    # select_country_tiles.py --footprint, named after the scenario's own tile_grid.path
    for name in ("bangkok_chao_phraya", "england_global_input", "wales_global_input"):
        assert Path(_scenario(name)["tile_grid"]["path"]).parent == subsets
    for name, paths in (("england_local_input", build_england_fine_tiles.output_paths(production)),
                        ("wales_local_input", build_wales_fine_tiles.output_paths(production, "wales"))):
        config = _scenario(name)
        assert (Path(config["tile_grid"]["path"]), Path(config["simulation"]["dem_source_manifest"])) == paths
    # SF Bay keeps its DEM-source manifest under its own run root.
    sf_bay_tiles, _ = build_sf_bay_fine_tiles.output_paths(production)
    assert Path(_scenario("sf_bay_local_cosmos")["tile_grid"]["path"]) == sf_bay_tiles
