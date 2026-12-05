"""Pin sfincs_tiles/ copies of src/ and preparation/ helpers to their originals (run in `gfm`).

sfincs_tiles/ (hydromt 1.x) cannot import src/ (needs hydromt 0.9). Known
differences: hit rate `HR` vs `HR`, no tn/EB; nodata NaN vs EIKONAL_NODATA;
retry catches plain OSError vs a tuple including it.
"""

import sys
import tempfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import yaml
from affine import Affine

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "sfincs_tiles"))
sys.path.insert(0, str(REPO / "preparation"))
import boundaries as src_boundaries  # noqa: E402
import build_roughness as sf_roughness  # noqa: E402
import calibration_paths as sf_paths  # noqa: E402
import config_utils  # noqa: E402
import flood_agreement as sf_agree  # noqa: E402
import gfm_config as sf_config  # noqa: E402
import lake_river_surface  # noqa: E402
import rasters  # noqa: E402
import retry_io as sf_retry  # noqa: E402
import subgrid_coast as sf_coast  # noqa: E402
import validation as src_val  # noqa: E402
from merge import EIKONAL_NODATA  # noqa: E402


def _same(a: float, b: float) -> bool:
    return (np.isnan(a) and np.isnan(b)) or a == b


def test_confusion_counts_and_metrics_match() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        shape = (40, 50)
        model, bench, dom = (rng.random(shape) < p for p in (0.3, 0.4, 0.8))
        w = rng.random(shape)
        tp, fp, fn, _tn = src_val.confusion_counts(model, bench, dom, w)
        assert sf_agree.confusion_counts(model, bench, dom, w) == (tp, fp, fn)
        s, f = src_val.metrics_from_counts(tp, fp, fn), sf_agree.metrics_from_counts(tp, fp, fn)
        for src_key, sf_key in (("HR", "HR"), ("FAR", "FAR"), ("CSI", "CSI"), ("bias", "bias")):
            assert _same(s[src_key], f[sf_key]), (src_key, s[src_key], f[sf_key])
    for counts in ((0.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 0.0, 3.0)):
        s, f = src_val.metrics_from_counts(*counts), sf_agree.metrics_from_counts(*counts)
        assert all(_same(s[a], f[b]) for a, b in (("HR", "HR"), ("FAR", "FAR"), ("CSI", "CSI"), ("bias", "bias")))
    print("PASS: confusion counts and HR/FAR/CSI/bias identical, incl. zero-denominator NaNs")


def test_waterdepth_decoding_matches() -> None:
    assert sf_paths.WATERDEPTH_NODATA_INT16 == rasters.WATERDEPTH_NODATA_INT16
    assert sf_paths.WATERDEPTH_SCALE == rasters.WATERDEPTH_SCALE
    depth_m = np.array([[0.0, 0.01, 1.23], [2.5, 0.5, 0.0]])
    enc = rasters.encode_waterdepth_cm(depth_m)
    enc[1, 2] = rasters.WATERDEPTH_NODATA_INT16
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "wd.tif"
        with rasterio.open(p, "w", driver="GTiff", dtype="int16", count=1, height=2, width=3,
                           transform=Affine(0.001, 0, 0, 0, -0.001, 0), crs="EPSG:4326",
                           nodata=rasters.WATERDEPTH_NODATA_INT16) as dst:
            dst.write(enc, 1)
        sf_depth = sf_paths.decode_waterdepth_cm(p)[0]
    src_depth = rasters.decode_waterdepth_cm(enc)
    nodata = enc == rasters.WATERDEPTH_NODATA_INT16
    assert np.isnan(sf_depth[nodata]).all() and (src_depth[nodata] == EIKONAL_NODATA).all()
    assert np.array_equal(sf_depth[~nodata], src_depth[~nodata])
    print("PASS: waterdepth decoding identical (nodata: NaN vs EIKONAL_NODATA, both non-wet)")


def test_calibration_boundaries_read_the_rp100_slr0_scenario_as_src_does(tmp_path: Path) -> None:
    assert sf_paths.BOUNDARIES_FILENAME == src_boundaries.BOUNDARIES_FILENAME
    assert sf_paths.WATERLEVEL_NODATA_INT16 == rasters.WATERLEVEL_NODATA_INT16
    stations = gpd.GeoDataFrame(
        {src_boundaries.STATION_INDEX: np.array([3, 5, 8, 9], dtype=np.int32),
         "RP100_SLR_0": [1.234, np.nan, -0.5, 2.0], "RP100_SLR_500": [1.7, 2.0, np.nan, 2.5]},
        geometry=gpd.points_from_xy([0.0, 1.0, 2.0, 3.0], [50.0, 50.5, 51.0, 51.5]), crs="EPSG:4326")
    path = tmp_path / src_boundaries.BOUNDARIES_FILENAME
    src_boundaries.save_tile_boundaries(stations, path)
    want = src_boundaries.read_scenario_boundaries(path, sf_paths.RETURN_PERIOD, sf_paths.WATERLEVEL_NAME)
    got = sf_paths.read_calibration_boundaries(path)
    gpd.testing.assert_geodataframe_equal(got, want)
    assert got[sf_paths.WATERLEVEL_NAME].tolist() == [123, -50, 200]
    print("PASS: the RP100_SLR_0 stations of boundaries.gpkg read alike (rows with a level, int16 cm)")


def test_sfincs_config_paths_expand_as_src_does(tmp_path: Path) -> None:
    paths = {"root": "/data", "code_root": "/code", "run": "case_studies/x/y/global", "processed_inputs_dir":
             "{root}/processed_inputs", "figures_root": "{root}/figures", "investigations_root": "{root}/inv",
             "run_root": "{root}/{run}{variant}", "production_run": "prod",
             "production_run_root": "{root}/{production_run}"}
    assert sf_config.path_substitutions(paths) == config_utils.path_substitutions(paths)
    production = {**paths, "run": "{production_run}"}
    assert sf_config.path_substitutions(production) == config_utils.path_substitutions(production)
    assert config_utils.path_substitutions(production)["run_root"] == "/data/prod"
    cfg = {"paths": paths, "tile_grid": {"path": "{processed_inputs_dir}/tiling/tile_grid.gpkg"},
           "simulation": {"model_outputs": "{run_root}/model_outputs",
                          "preprocessing_inputs_dir": "{processed_inputs_dir}/tiling/tile_inputs"},
           "boundary_conditions": {"storm_tide_source": "gfm_product",
                                   "storm_tide_product_dir": "{processed_inputs_dir}/storm_tide_product"}}
    for preprocessing_inputs_dir in ("{processed_inputs_dir}/tiling/tile_inputs", None):
        cfg["simulation"]["preprocessing_inputs_dir"] = preprocessing_inputs_dir
        path = tmp_path / "config.yml"
        path.write_text(yaml.safe_dump(cfg))
        src = config_utils.load_config(path)
        assert sf_config.tile_inputs_root(path) == Path(src["simulation"]["preprocessing_inputs_dir"]
                                                        or src["simulation"]["model_outputs"])
        assert sf_config.tile_grid_path(path) == Path(src["tile_grid"]["path"])
        assert sf_config.read_figures_root(path) == Path(src["paths"]["figures_root"])
    print("PASS: sfincs_tiles expands the config's path placeholders as config_utils.load_config")


def test_sfincs_boundary_inputs_of_the_config_are_src_boundaries(tmp_path: Path) -> None:
    paths = {"root": "/data", "processed_inputs_dir": "{root}/processed_inputs",
             "hydromt_data_catalog": "snakemake_workflow/config/data_catalog_gfm.yml",
             "figures_root": "{root}/figures", "investigations_root": "{root}/investigations",
             "run": "{production_run}", "run_root": "{root}/{run}", "production_run": "prod",
             "production_run_root": "{root}/{production_run}"}
    for source, convert_mdt, static_level_m in (("gfm_product", True, None), ("coast_rp", False, 0.42)):
        bc = {"storm_tide_source": source, "storm_tide_product_dir": "{processed_inputs_dir}/storm_tide_product",
              "waterlevel_nc_dir": "{processed_inputs_dir}/levels",
              "station_inputs_dir": "{processed_inputs_dir}/stations",
              "nc_filename_template": "levels.nc", "nc_variable_template": "level",
              "mdt_correction": {"convert_conventions": convert_mdt}, "static_level_m": static_level_m}
        path = tmp_path / "config.yml"
        path.write_text(yaml.safe_dump({"paths": paths, "boundary_conditions": bc}))
        src = config_utils.load_config(path)
        assert sf_config.mdt_converted(path) is src_boundaries.mdt_converted(src) is convert_mdt
        assert sf_config.storm_tide_hydrograph_path(path) == src_boundaries.storm_tide_hydrograph_path(src)
        msl = src_boundaries.static_level_inputs(src)
        assert sf_config.msl_inputs(path) == (Path(msl["mdt_path"]), msl["convert_mdt"], msl.get("static_level_m"))
    print("PASS: MDT convention, hydrograph file and MSL inputs read from the config as src/boundaries does")


def test_sfincs_mask_codes_and_friction_scale_are_src_ones() -> None:
    codes = ("LAND_CODE", "OCEAN_CODE", "LAKE_CODE", "RIVER_CODE")
    assert [getattr(sf_coast, c) for c in codes] == [getattr(lake_river_surface, c) for c in codes]
    assert sf_coast.NODATA_CODE not in [getattr(lake_river_surface, c) for c in codes]
    assert sf_roughness.FRICTION_SCALE == rasters.FRICTION_SCALE
    print("PASS: DeltaDTM mask codes and the friction.tif scale identical")


def test_retry_semantics_match() -> None:
    for impl in (sf_retry.retry_transient_io, config_utils.retry_transient_io):
        calls = []
        def flaky():
            calls.append(1)
            if len(calls) < 3:
                raise OSError("transient")
            return "ok"
        assert impl(flaky, retries=4, delay_s=0) == "ok" and len(calls) == 3
        def always():
            raise FileNotFoundError("gone")
        try:
            impl(always, retries=2, delay_s=0)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("must re-raise after the last retry")
    assert OSError in config_utils._TRANSIENT_IO_EXCEPTIONS or any(
        issubclass(OSError, e) for e in config_utils._TRANSIENT_IO_EXCEPTIONS)
    print("PASS: both retry transient OSErrors and re-raise after the last attempt")


def main() -> None:
    test_confusion_counts_and_metrics_match()
    test_waterdepth_decoding_matches()
    with tempfile.TemporaryDirectory() as td:
        test_calibration_boundaries_read_the_rp100_slr0_scenario_as_src_does(Path(td))
    with tempfile.TemporaryDirectory() as td:
        test_sfincs_config_paths_expand_as_src_does(Path(td))
    with tempfile.TemporaryDirectory() as td:
        test_sfincs_boundary_inputs_of_the_config_are_src_boundaries(Path(td))
    test_sfincs_mask_codes_and_friction_scale_are_src_ones()
    test_retry_semantics_match()
    print("\nAll sfincs_tiles/src parity checks passed.")


if __name__ == "__main__":
    main()
