"""Check preparation/make_population_scenario_maps.py against the pipeline modules on synthetic inputs."""

import importlib.util
import sys
from pathlib import Path

import hydromt
import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
import yaml
from rasterio.transform import from_origin

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import population_extension  # noqa: E402
import population_growth  # noqa: E402
from exposure_analysis import _build_iso_index, scatter_country_values  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "make_population_scenario_maps", REPO_ROOT / "preparation" / "make_population_scenario_maps.py")
maps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(maps)

RES = 1 / 120  # 30 arcsec, the WorldPop and geogunit grid
YEARS = list(range(2020, 2101, 5))
# Viet Nam maps via the overrides, Germany via Natural Earth, Atlantis not at all.
BASE_POP = {"Viet Nam": 97.0, "Germany": 83.0, "Atlantis": 1.0}
ANNUAL_CHANGE = {
    "SSP2": {"Viet Nam": 0.004, "Germany": -0.002, "Atlantis": 0.0},
    "SSP5": {"Viet Nam": 0.002, "Germany": 0.003, "Atlantis": 0.0},
}
ISO_BY_GEOGUNIT = {1: "VNM", 2: "DEU", 3: "XXX"}
CONFIG_DIR = REPO_ROOT / "snakemake_workflow" / "config"
VARIANTS = yaml.safe_load((CONFIG_DIR / "config.yml").read_text(encoding="utf-8"))[
    "visualization"]["extended_pathways"]["variants"]


def _iamc_sheet(rows: list[list]) -> pd.DataFrame:
    header = ["unit", "model", "scenario", "type", "region", "variable", "version", *YEARS]
    # The real sheets carry an Excel-table header row above the IAMC header.
    return pd.DataFrame([header, *rows], columns=[f"Column{i}" for i in range(1, len(header) + 1)])


def _write_workbook(path: Path, extra_names: dict[str, str] | None = None) -> Path:
    # extra_names: another spelling of a country in BASE_POP, as a second row in both sheets.
    names = {name: name for name in BASE_POP} | (extra_names or {})
    projections = [
        ["million", "IIASA-WiC POP 2025", ssp, "projection", name, "Population", 1,
         *[BASE_POP[base] * (1 + rates[base]) ** (yr - 2020) for yr in YEARS]]
        for ssp, rates in ANNUAL_CHANGE.items() for name, base in names.items()
    ]
    history = [
        ["million", "Historical", "Historical Reference", "history", name, "Population", 1,
         *[BASE_POP[base] if yr == 2020 else None for yr in YEARS]]
        for name, base in names.items()
    ]
    with pd.ExcelWriter(path) as writer:
        _iamc_sheet(projections).to_excel(writer, sheet_name="SSP_scenarios", index=False)
        _iamc_sheet(history).to_excel(writer, sheet_name="historical_data_SSP", index=False)
    return path


def _write_inputs(root: Path) -> tuple[np.ndarray, np.ndarray]:
    pop = np.arange(1, 25, dtype="float32").reshape(4, 6) * 10
    pop[0, 0] = pop[3, 5] = maps.NODATA
    with rasterio.open(root / "pop.tif", "w", driver="GTiff", width=6, height=4, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(100.0, 14.0, RES, RES), nodata=maps.NODATA) as dst:
        dst.write(pop, 1)

    # One-cell margin around the population grid; north-up here, lat ascending on disk like the WRI file.
    geo = np.full((6, 8), 1.0, dtype="float32")
    geo[:, 4:] = 2.0
    geo[2, 2] = 3.0       # FLOPROS ISO without a projection
    geo[3, 3] = 99.0      # geogunit missing from FLOPROS
    geo[4, 6] = -9999.0   # fill: no geogunit
    lon = 100.0 - RES + (np.arange(8) + 0.5) * RES
    lat = 14.0 + RES - (np.arange(6) + 0.5) * RES
    xr.Dataset({"Geogunits": (("lat", "lon"), geo[::-1])},
               coords={"lat": lat[::-1], "lon": lon}).to_netcdf(root / "geo.nc")

    pd.DataFrame({"ISO": list(ISO_BY_GEOGUNIT.values()), "Riverine": [10, 100, 2], "Coastal": [10, 100, 2]},
                 index=pd.Index(list(ISO_BY_GEOGUNIT), name="FID_Aque")).to_excel(root / "flopros.xlsx")
    _write_workbook(root / "ssp.xlsx")

    # The pipeline catalog's entries, pointed at the synthetic files.
    master = yaml.safe_load((CONFIG_DIR / "data_catalog_gfm.yml").read_text(encoding="utf-8"))
    files = {maps.POPULATION: "pop.tif", maps.GEOGUNITS: "geo.nc", maps.ISO_TABLE: "flopros.xlsx",
             maps.GROWTH_TABLE: "ssp.xlsx"}
    catalog = {key: {**master[key], "path": name} for key, name in files.items()}
    (root / "catalog.yml").write_text(yaml.safe_dump(catalog), encoding="utf-8")
    return pop, np.where(geo >= 0, geo, -1).astype("int32")[1:5, 1:7]


def _catalog(root: Path) -> hydromt.DataCatalog:
    catalog = hydromt.DataCatalog(fallback_lib=None)
    catalog.from_yml(str(root / "catalog.yml"), root=str(root))
    return catalog


def test_two_names_of_one_country_raise(tmp_path: Path) -> None:
    growth = population_growth.load_ssp_growth_factors(_write_workbook(tmp_path / "ssp.xlsx"))
    assert set(growth.index.get_level_values("ISO")) == {"VNM", "DEU"}
    with pytest.raises(ValueError, match="same \\(scenario, ISO\\)"):
        population_growth.load_ssp_growth_factors(_write_workbook(tmp_path / "dup.xlsx", {"Vietnam": "Viet Nam"}))


def test_interpolated_and_continued_factors_match_pipeline(tmp_path: Path) -> None:
    growth = population_growth.load_ssp_growth_factors(_write_workbook(tmp_path / "ssp.xlsx"))
    for spec in VARIANTS.values():
        extended = population_extension.extend_growth_factors(growth, spec, to_year=2150)
        for year in (2020, 2037, 2100, 2123, 2150):
            got = maps.growth_factors_at(extended, "SSP5", year)
            assert got == {iso: population_growth.interpolate_growth_factor(extended, "SSP5", iso, year) for iso in got}


@pytest.mark.parametrize("band_rows", [2, 3])  # 4 rows: a seam after row 2; a 1-row remainder merged
def test_maps_equal_pipeline_scaling_across_bands(tmp_path: Path, monkeypatch, band_rows: int) -> None:
    pop, geo_ids = _write_inputs(tmp_path)
    monkeypatch.setattr(maps, "BAND_ROWS", band_rows)
    paths = maps.make_maps(_catalog(tmp_path), tmp_path / "out", ["SSP2"], [2050, 2150], VARIANTS,
                           [99.0, 13.0, 101.0, 15.0])
    assert [p.stem for p in paths] == ["population_SSP2_2050"] + [f"population_SSP2_2150_{v}" for v in VARIANTS]

    growth = population_growth.load_ssp_growth_factors(tmp_path / "ssp.xlsx")
    tables = {"population_SSP2_2050": (growth, 2050)}
    for name, spec in VARIANTS.items():
        tables[f"population_SSP2_2150_{name}"] = (population_extension.extend_growth_factors(growth, spec), 2150)
    iso_index = _build_iso_index(geo_ids, ISO_BY_GEOGUNIT)
    valid = pop != maps.NODATA
    for path in paths:
        table, year = tables[path.stem]
        by_iso = {iso: population_growth.interpolate_growth_factor(table, "SSP2", iso, year)
                  for iso in ISO_BY_GEOGUNIT.values()}
        factor = scatter_country_values(by_iso, *iso_index, geo_ids.shape, default=1.0)
        with rasterio.open(path) as src:
            assert src.transform.almost_equals(from_origin(100.0, 14.0, RES, RES))
            out = src.read(1)
        assert np.array_equal(out == maps.NODATA, ~valid)
        np.testing.assert_array_equal(out[valid], (pop[valid].astype("float64") * factor[valid]).astype("float32"))
        assert not np.allclose(out[valid], pop[valid])


def test_main_takes_scenarios_variants_and_catalog_from_the_config(tmp_path: Path, monkeypatch) -> None:
    _write_inputs(tmp_path)
    variants = {"stabilise": {"mode": "constant", "label": "stabilized"},
                "decline": {"mode": "rate", "annual": -0.01, "label": "decline"}}
    config = {"paths": {"root": tmp_path.as_posix(), "hydromt_data_catalog": (tmp_path / "catalog.yml").as_posix(),
                        "processed_inputs_dir": "{root}/processed_inputs", "figures_root": "{root}/figures", "investigations_root": "{root}/investigations", "run": "{production_run}", "run_root": "{root}/{run}", "production_run": "main_production", "production_run_root": "{root}/{production_run}"},
              "population_growth": {"ssps": ["SSP5"], "output_years": [2150, 2040]},
              "visualization": {"extended_pathways": {"variants": variants}}}
    (tmp_path / "config.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["make_population_scenario_maps", "--config", str(tmp_path / "config.yml"),
                                      "--out-dir", str(out), "--bbox", "99.0", "13.0", "101.0", "15.0"])
    maps.main()
    assert sorted(p.stem for p in out.glob("*.tif")) == [
        "population_SSP5_2040", "population_SSP5_2150_decline", "population_SSP5_2150_stabilise"]
