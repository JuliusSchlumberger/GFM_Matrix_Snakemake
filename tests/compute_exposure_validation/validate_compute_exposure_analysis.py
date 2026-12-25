"""compute_exposure_analysis.py end to end on a synthetic run: two populated chunks and an ocean chunk.

Fine depths (4 x 4 pixels per exposure cell) run through the postprocess writers of
src/exposure_fractions.py. The static flood (p = 1) is the depth curve at RP 1, below every event.

The HPC exposure jobs (run_exposure_pass1/2, reduce_exposure_shares/write) must write the same CSVs.
AR6 land motion (synthetic, linear in longitude) lifts the chunk at 20 E and sinks the one at 21 E.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
import yaml
from affine import Affine

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "analysis"))
sys.path.insert(0, str(REPO / "snakemake_workflow" / "scripts"))
import compute_exposure_analysis  # noqa: E402
import compute_flood_totals  # noqa: E402
from local_msl import MDT_STATIONS_FILENAME  # noqa: E402
import reduce_exposure_shares  # noqa: E402
from _common import discover_chunk_ids  # noqa: E402
import reduce_exposure_write  # noqa: E402
import run_exposure_pass1  # noqa: E402
import run_exposure_pass2  # noqa: E402
import output_paths as op  # noqa: E402
from config_utils import return_period_label  # noqa: E402
from exposure_fractions import write_design_depth_chunk, write_exposure_fractions, write_land_chunk  # noqa: E402
from lake_river_surface import LAND_CODE, OCEAN_CODE  # noqa: E402
from merge import WATERDEPTH_NODATA_INT16  # noqa: E402
from protection import design_return_periods  # noqa: E402

RPS = [2, 10, 100]
SLRS = ["SLR_0", "SLR_500", "SLR_1000"]
DESIGNS = ["SLR_500", "SLR_1000"]
GROWTH_PCT = [-50, 0, 50]  # visualization.growth_rates below
SLR_AXIS = [f"SLR_{mm}" for mm in (0, 250, 500, 750, 1000)]  # visualization.slr_interp below
CHUNK_ORIGINS = {"N10E020": (20.0, 11.0), "N10E021": (21.0, 11.0)}  # (lon, lat) of the top-left corner
OCEAN_CHUNK = "N11E020"  # zero-byte placeholders, as prepare_exposure_grid_chunk writes them
STATIONS = np.array([[20.02, 10.98], [21.03, 10.97]])  # (lon, lat), one near each chunk
SHAPE = (5, 6)
SUB = 4  # 30 m pixels per exposure cell side
THRESHOLD_CM = 10
POP_NODATA, GEO_NODATA = -99999.0, -1
# geogunit: (ISO, coastal standard, riverine standard), years; 3 falls back to protection.default_rp,
# 4 has no country and counts for none.
FLOPROS = {1: ("VNM", 10.0, None), 2: ("VNM", None, 50.0), 3: ("SGP", None, None), 4: (None, 5.0, None)}
DEFAULT_RP = 2
COUNTRY_NAMES = {"VNM": "Viet Nam", "SGP": "Singapore"}  # population_growth's name -> ISO overrides
GEOGUNITS = np.array([[-1, 1, 1, 2, 3, 4],
                      [-1, 1, 1, 2, 3, 4],
                      [-1, 1, 2, 2, 3, 3],
                      [-1, 1, 2, 2, 3, 3],
                      [-1, 2, 2, 3, 3, 4]], dtype=np.int32)
WATERLEVEL_TEMPLATE = "COAST-RP_EWL_{return_period}_{waterlevel_name}"
# AR6 land motion (mm/yr, + = sinking) = (lon - 20.5) x 8 on a 10-degree grid: the stations' climate
# fingerprint is 1 (their levels rise 1 m per metre), so their binned land motion is -3.75 and +4.25;
# p17 / p83 lie half the median's size below / above it; the grid's half-width 0.5 |rate| interpolates to
# 2.07 and 5.71 at the stations, binned 2.0 and 5.75.
LAND_MOTION_MM_PER_YR = {"N10E020": -3.75, "N10E021": 4.25}
LAND_MOTION_FILES = sorted(f"exposure_{s}_growth_matrix_land_motion.csv" for s in (
    "baseline", *(f"{kind}_{d}" for kind in ("protect", "retreat", "avoid", "protect_avoid") for d in ("SLR_500", "SLR_1000"))))


def _slr_m(slr: str) -> float:
    return int(slr.split("_")[1]) / 1000.0


def _depth_cm(elevation_m: np.ndarray, rp: int, slr: str) -> np.ndarray:
    # Monotone in return period and sea level by construction.
    level_m = 0.5 * np.log10(rp) + _slr_m(slr)
    return np.clip(np.round((level_m - elevation_m) * 100.0), 0, None).astype(np.int16)


def _write(path: Path, values: np.ndarray, nodata: float | None, origin: tuple[float, float], res: float = 1 / 120) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    transform = Affine(res, 0, origin[0], 0, -res, origin[1])
    with rasterio.open(path, "w", driver="GTiff", height=values.shape[0], width=values.shape[1], count=1,
                       dtype=values.dtype, crs="EPSG:4326", transform=transform, nodata=nodata) as dst:
        dst.write(values, 1)
    return path


def _fine(values: np.ndarray) -> np.ndarray:
    return np.kron(values, np.ones((SUB, SUB), dtype=values.dtype))


def _postprocess(merged: Path, cid: str, mask: Path) -> None:
    """Run the postprocess writers on one chunk's merged depths, as postprocessing.smk chains them."""
    events = {(rp, slr): op.merged_waterdepth(merged, cid, return_period_label(rp), slr) for rp in RPS for slr in SLRS}
    population, geogunit = op.exposure_population_grid(merged, cid), op.exposure_geogunit_grid(merged, cid)
    land_mask, land_grid = op.land_mask(merged, cid), op.exposure_land_grid(merged, cid)
    for path in (land_mask, op.design_waterdepth(merged, cid, "SLR_0"), op.exposure_fractions(merged, cid, "RP2", "SLR_0")):
        path.parent.mkdir(parents=True, exist_ok=True)
    write_land_chunk(events[(RPS[0], SLRS[0])], mask, population, land_mask, land_grid, block_size=7)
    flopros = pd.DataFrame({"Coastal": {g: c for g, (_, c, _) in FLOPROS.items()},
                            "Riverine": {g: r for g, (_, _, r) in FLOPROS.items()}})
    design_rp = design_return_periods(flopros, RPS, DEFAULT_RP)
    designs = {}
    for design in ["SLR_0", *DESIGNS]:
        designs[design] = op.design_waterdepth(merged, cid, design)
        write_design_depth_chunk({rp: events[(rp, design)] for rp in RPS}, geogunit, land_mask, population, design_rp,
                                 DEFAULT_RP, THRESHOLD_CM, designs[design], op.design_floodplain(merged, cid, design), 7)
    for (rp, slr), path in events.items():
        write_exposure_fractions(path, designs, land_mask, population, THRESHOLD_CM,
                                 op.exposure_fractions(merged, cid, return_period_label(rp), slr), 7)
    for slr in SLRS:
        write_exposure_fractions(op.merged_static_waterdepth(merged, cid, slr), designs, land_mask, population,
                                 THRESHOLD_CM, op.static_exposure_fractions(merged, cid, slr), 7)


def _write_chunks(merged: Path) -> dict[str, dict]:
    rng = np.random.default_rng(0)
    ocean = GEOGUNITS == GEO_NODATA
    fine_ocean = _fine(ocean)
    mask = np.where(fine_ocean, OCEAN_CODE, LAND_CODE).astype(np.uint8)
    truth = {}
    for cid, origin in CHUNK_ORIGINS.items():
        population = rng.uniform(50.0, 500.0, SHAPE)
        elevation_m = rng.uniform(0.0, 2.2, (SHAPE[0] * SUB, SHAPE[1] * SUB))
        elevation_m[SUB:2 * SUB, :] = 5.0  # a dry row of cells
        _write(op.exposure_population_grid(merged, cid),
               np.where(ocean, POP_NODATA, population).astype(np.float32), POP_NODATA, origin)
        _write(op.exposure_geogunit_grid(merged, cid), GEOGUNITS, GEO_NODATA, origin)
        mask_path = _write(merged / "deltadtm_mask" / f"{cid}.tif", mask, None, origin, 1 / (120 * SUB))
        flooded = {}
        for rp in [1, *RPS]:
            for slr in SLRS:
                depth = np.where(fine_ocean, 0, _depth_cm(elevation_m, rp, slr)).astype(np.int16)
                path = (op.merged_static_waterdepth(merged, cid, slr) if rp == 1
                        else op.merged_waterdepth(merged, cid, return_period_label(rp), slr))
                _write(path, depth, WATERDEPTH_NODATA_INT16, origin, 1 / (120 * SUB))
                wet = (depth > THRESHOLD_CM) & ~fine_ocean
                flooded[(rp, slr)] = wet.reshape(SHAPE[0], SUB, SHAPE[1], SUB).mean(axis=(1, 3))
        _postprocess(merged, cid, mask_path)
        truth[cid] = {"population": np.where(ocean, 0.0, population), "flood": flooded}
    for path in (op.exposure_population_grid(merged, OCEAN_CHUNK), op.exposure_geogunit_grid(merged, OCEAN_CHUNK)):
        path.touch()
    origin = (20.0, 12.0)
    for rp in [1, *RPS]:
        for slr in SLRS:
            path = (op.merged_static_waterdepth(merged, OCEAN_CHUNK, slr) if rp == 1
                    else op.merged_waterdepth(merged, OCEAN_CHUNK, return_period_label(rp), slr))
            _write(path, np.zeros(fine_ocean.shape, np.int16), WATERDEPTH_NODATA_INT16, origin, 1 / (120 * SUB))
    _postprocess(merged, OCEAN_CHUNK, _write(merged / "deltadtm_mask" / f"{OCEAN_CHUNK}.tif",
                                             np.full(fine_ocean.shape, OCEAN_CODE, np.uint8), None, origin,
                                             1 / (120 * SUB)))
    return truth


def _write_station_levels(wl_dir: Path) -> None:
    # Total water level (m) per station, rising with return period and sea level; MSL 0, so the
    # static level is the SLR.
    wl_dir.mkdir()
    xr.Dataset({"MDT": ("stations", [0.0, 0.0]), "SLR_baseline_offset": ("stations", [0.0, 0.0])},
               coords={"station_x_coordinate": ("stations", STATIONS[:, 0]),
                       "station_y_coordinate": ("stations", STATIONS[:, 1])}).to_netcdf(wl_dir / MDT_STATIONS_FILENAME)
    for rp in RPS:
        for slr in SLRS:
            name = WATERLEVEL_TEMPLATE.format(return_period=f"RP{rp}", waterlevel_name=slr)
            levels = np.array([1.0, 1.3]) + 0.5 * np.log10(rp) + _slr_m(slr)
            xr.Dataset({name: ("stations", levels)},
                       coords={"station_x_coordinate": ("stations", STATIONS[:, 0]),
                               "station_y_coordinate": ("stations", STATIONS[:, 1])}).to_netcdf(wl_dir / f"{name}.nc")


def _write_ar6_land_motion(root: Path) -> None:
    lon, lat = np.meshgrid(np.arange(0.0, 360.0, 10.0), np.arange(-90.0, 91.0, 10.0))
    rate = (lon.ravel() - 20.5) * 8.0
    gauges = np.array([1e3, -1e3])  # tide gauges, not read
    change = np.concatenate([gauges, rate])
    quantiles = [change + f * np.abs(change) for f in (-0.5, 0.0, 0.5)]
    values = np.stack([np.stack([q * 15.0, q * 95.0]) for q in quantiles])  # since 2005: in 2020, 2100
    locations = np.concatenate([[1, 2], 1_000_000_000 + np.arange(rate.size)])
    path = root / "ar6" / "medium_confidence" / "ssp245" / "verticallandmotion_ssp245_medium_confidence_values.nc"
    path.parent.mkdir(parents=True)
    xr.Dataset({"sea_level_change": (("quantiles", "years", "locations"), values),
                "lat": ("locations", np.concatenate([[10.0, 10.0], lat.ravel()])),
                "lon": ("locations", np.concatenate([[20.0, 21.0], lon.ravel()]))},
               coords={"quantiles": [0.17, 0.5, 0.83], "years": [2020, 2100], "locations": locations}).to_netcdf(path)


def _write_ssp_inputs(root: Path) -> None:
    years = list(range(2025, 2101, 5))
    growth = {"VNM": np.interp(years, [2020, 2050, 2100], [1.0, 1.2, 1.1]),   # grows, then shrinks
              "SGP": np.interp(years, [2020, 2050, 2100], [1.0, 0.9, 0.8])}   # shrinks
    base_pop = {"VNM": 100.0, "SGP": 6.0}
    projections = pd.DataFrame([{"scenario": "SSP2", "region": COUNTRY_NAMES[iso],
                                 **dict(zip(years, base_pop[iso] * growth[iso]))} for iso in growth])
    history = pd.DataFrame([{"region": COUNTRY_NAMES[iso], 2020: base_pop[iso]} for iso in growth])
    # Row 0 of both sheets is an Excel-table header in the real workbook; the header is row 1.
    with pd.ExcelWriter(root / "ssp_growth.xlsx") as xlsx:
        projections.to_excel(xlsx, sheet_name="SSP_scenarios", startrow=1, index=False)
        history.to_excel(xlsx, sheet_name="historical_data_SSP", startrow=1, index=False)
    pd.DataFrame({"year": [2020, 2050, 2100], "SSP2_p50": [0.0, 250.0, 800.0]}).to_csv(
        root / "slr_trajectories.csv", index=False)


def _write_config(root: Path) -> Path:
    pd.DataFrame([{"FID_Aque": gid, "ISO": iso, "Riverine": riverine, "Coastal": coastal}
                  for gid, (iso, coastal, riverine) in FLOPROS.items()]).to_csv(root / "flopros.csv", index=False)
    catalog = {
        "flopros_protection_standards": {"data_type": "DataFrame", "driver": "csv", "path": "flopros.csv",
                                         "driver_kwargs": {"index_col": 0}},
        "ssp_population_growth_factors": {"data_type": "DataFrame", "driver": "xlsx", "path": "ssp_growth.xlsx"},
        "ipcc_ar6_slr_projections": {"data_type": "GeoDataset", "driver": "netcdf", "path": "ar6", "crs": 4326},
    }
    (root / "data_catalog.yml").write_text(yaml.safe_dump(catalog), encoding="utf-8")
    if not (root / "ar6").exists():
        _write_ar6_land_motion(root)
    config = {
        "paths": {"root": str(root), "hydromt_data_catalog": str(root / "data_catalog.yml"),
                  "processed_inputs_dir": "{root}/processed_inputs", "figures_root": "{root}/figures",
                  "investigations_root": "{root}/investigations", "run": "{production_run}",
                  "run_root": "{root}/{run}", "production_run": "main_production",
                  "production_run_root": "{root}/{production_run}"},
        "boundary_conditions": {"return_periods": RPS, "waterlevel_names": SLRS,
                                "waterlevel_nc_dir": str(root / "wl"),
                                "nc_filename_template": WATERLEVEL_TEMPLATE + ".nc",
                                "nc_variable_template": WATERLEVEL_TEMPLATE, "station_inputs_dir": str(root / "wl"),
                                "static_level_m": None, "mdt_correction": {"convert_conventions": False},
                                "slr_projection": "ssp245", "confidence_level": "medium"},
        "land_motion": {"ar6_quantile": 0.5, "class_width_mm_per_yr": 0.25},
        "adaptation": {"slr_intensities": DESIGNS},
        "protection": {"baseline_waterlevel_name": "SLR_0", "default_rp": DEFAULT_RP,
                       "extra_design_waterlevel_names": []},
        "population_growth": {"ssps": ["SSP2"], "output_years": [2100]},
        "visualization": {"growth_rates": {"min": -0.5, "max": 0.5, "step": 0.5},
                          "slr_interp": {"min_mm": 0, "max_mm": 1000, "n_points": len(SLR_AXIS)},
                          "slr_trajectories_csv": str(root / "slr_trajectories.csv")},
        "postprocessing": {"merged_outputs": str(root / "merged")},
    }
    path = root / "config.yml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def _main(monkeypatch: pytest.MonkeyPatch, module, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", [module.__name__, *args])
    module.main()


@pytest.fixture(scope="module", )
def run(tmp_path_factory: pytest.TempPathFactory) -> dict:
    root = tmp_path_factory.mktemp("exposure_run")
    truth = _write_chunks(root / "merged")
    _write_station_levels(root / "wl")
    _write_ssp_inputs(root)
    config = str(_write_config(root))
    out, hpc = root / "exposure", root / "exposure_hpc"
    hpc.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("GFM_CPUS", "1")  # avoid tasks in this process: spawning a worker pool costs seconds
        _main(mp, compute_exposure_analysis, "--config", config, "--out-dir", str(out))
        # Two batches (the ocean chunk in the first), reduced as on the HPC.
        batches = [hpc / "batch_0.txt", hpc / "batch_1.txt"]
        batches[0].write_text(f"N10E020\n{OCEAN_CHUNK}\n", encoding="utf-8")
        batches[1].write_text("N10E021\n", encoding="utf-8")
        shares = str(hpc / "shares.json")
        for i, batch in enumerate(batches):
            _main(mp, run_exposure_pass1, "--config", config, "--chunks-file", str(batch),
                  "--out", str(hpc / f"pass1_{i}.json"))
        _main(mp, reduce_exposure_shares, "--parts", *(str(hpc / f"pass1_{i}.json") for i in range(2)), "--out", shares)
        for i, batch in enumerate(batches):
            _main(mp, run_exposure_pass2, "--config", config, "--chunks-file", str(batch), "--shares", shares,
                  "--out", str(hpc / f"pass2_{i}.pkl"))
        _main(mp, reduce_exposure_write, "--config", config, "--parts", *(str(hpc / f"pass2_{i}.pkl") for i in range(2)),
              "--shares", shares, "--out-dir", str(hpc / "csv"))
    return {"out": out, "hpc": hpc / "csv", "truth": truth}


def _csv(directory: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(directory / f"exposure_{name}.csv", index_col=0)


def _unprotected_eai(truth: dict) -> pd.DataFrame:
    # Population x flooded share of land summed per country, integrated as compute_country_eai documents:
    # trapezoid over exceedance probability 1/RP plus the tail beyond the largest RP.
    iso_of = {gid: iso for gid, (iso, _, _) in FLOPROS.items() if iso}
    rps = [1, *RPS]  # the static flood at p = 1 first
    p = 1.0 / np.array(rps, dtype=float)
    eai = {}
    for iso in sorted(set(iso_of.values())):
        cells = np.isin(GEOGUNITS, [gid for gid, i in iso_of.items() if i == iso])
        for slr in SLRS:
            exposure = np.array([sum((c["population"] * c["flood"][(rp, slr)])[cells].sum() for c in truth.values())
                                 for rp in rps])
            eai[(iso, slr)] = (0.5 * (exposure[:-1] + exposure[1:]) * (p[:-1] - p[1:])).sum() + exposure[-1] * p[-1]
    return pd.Series(eai).unstack()[SLRS]


BASE_SCENARIOS = ["baseline", *(f"{kind}_{d}" for kind in ("protect", "retreat") for d in DESIGNS)]
AVOID_SCENARIOS = [f"{variant}_{d}" for variant in ("avoid", "protect_avoid") for d in DESIGNS]
EXPECTED_FILES = sorted(
    [f"exposure_{s}_{part}.csv" for s in BASE_SCENARIOS for part in ("base", "growth_matrix", "ssp", "static")]
    + [f"exposure_{s}_{part}.csv" for s in AVOID_SCENARIOS for part in ("growth_matrix", "ssp")]
    + LAND_MOTION_FILES)
COVERAGE = compute_exposure_analysis.GROWTH_COVERAGE_NAME


def _read(path: Path) -> pd.DataFrame:
    index = [0, 1, 2] if path.name.endswith("_land_motion.csv") else 0
    return pd.read_csv(path, index_col=index)


def test_every_scenario_file_is_written_for_the_populated_countries_only(run: dict) -> None:
    assert sorted(p.name for p in run["out"].glob("*.csv")) == sorted([*EXPECTED_FILES, COVERAGE])
    for name in EXPECTED_FILES:
        assert sorted(set(_read(run["out"] / name).index.get_level_values(0))) == ["SGP", "VNM"], name


def test_eai_is_finite_and_never_negative(run: dict) -> None:
    for name in EXPECTED_FILES:
        values = _read(run["out"] / name).to_numpy()
        assert np.isfinite(values).all() and (values >= 0.0).all(), name


def test_eai_grows_with_sea_level_rise(run: dict) -> None:
    for scenario in BASE_SCENARIOS:
        eai = _csv(run["out"], f"{scenario}_base")[SLRS].to_numpy()
        assert (np.diff(eai, axis=1) >= -1e-9).all(), scenario
    baseline = _csv(run["out"], "baseline_base")
    assert (baseline["SLR_1000"] > baseline["SLR_0"]).all()


def test_static_exposure_grows_with_sea_level_and_the_baseline_defences_hold_it_today(run: dict) -> None:
    for scenario in BASE_SCENARIOS:
        static = _csv(run["out"], f"{scenario}_static")[SLRS].to_numpy()
        assert (np.diff(static, axis=1) >= -1e-9).all(), scenario
    assert (_csv(run["out"], "baseline_static")["SLR_0"] == 0).all()
    # Retreat to the SLR_500 design leaves SGP (design RP 2) below the SLR_1000 static flood.
    assert _csv(run["out"], "retreat_SLR_500_static").loc["SGP", "SLR_1000"] > 0


def test_protection_never_raises_exposure_and_a_higher_design_protects_more(run: dict) -> None:
    unprotected = _unprotected_eai(run["truth"])
    baseline = _csv(run["out"], "baseline_base")[SLRS]
    protect_500, protect_1000 = (_csv(run["out"], f"protect_{d}_base")[SLRS] for d in DESIGNS)
    assert (baseline <= unprotected.loc[baseline.index] * (1 + 1e-6)).all().all()  # bands are float32
    assert (protect_500 <= baseline + 1e-9).all().all()
    assert (protect_1000 <= protect_500 + 1e-9).all().all()
    assert baseline.to_numpy().sum() < unprotected.to_numpy().sum()
    assert protect_1000.to_numpy().sum() < baseline.to_numpy().sum()


def test_growth_matrix_scales_with_population_and_avoid_matches_its_reference_without_growth(run: dict) -> None:
    for scenario in BASE_SCENARIOS:
        matrix, base = _csv(run["out"], f"{scenario}_growth_matrix"), _csv(run["out"], f"{scenario}_base")
        for slr in SLRS:
            for pct in GROWTH_PCT:
                assert np.allclose(matrix[f"EAI_{slr}_g{pct}"], base[slr] * (1 + pct / 100)), (scenario, slr, pct)
    # AVOID_VARIANTS: avoid keeps the baseline protection, protect + avoid takes the design one; without
    # growth there is nothing to avoid. SGP's SSP2 population only shrinks.
    for design in DESIGNS:
        for variant, reference in (("avoid", "baseline"), ("protect_avoid", f"protect_{design}")):
            avoid, ref = _csv(run["out"], f"{variant}_{design}_growth_matrix"), _csv(run["out"], f"{reference}_growth_matrix")
            for slr in SLR_AXIS:
                for pct in (-50, 0):
                    column = f"EAI_{slr}_g{pct}"
                    assert np.allclose(avoid[column], ref.loc[avoid.index, column]), (variant, design, column)
                growth_axis = avoid[[f"EAI_{slr}_g{pct}" for pct in GROWTH_PCT]].to_numpy()
                assert (np.diff(growth_axis, axis=1) >= -1e-9).all(), (variant, design, slr)
            avoid_ssp, ref_ssp = _csv(run["out"], f"{variant}_{design}_ssp"), _csv(run["out"], f"{reference}_ssp")
            assert np.allclose(avoid_ssp.loc["SGP"], ref_ssp.loc["SGP", avoid_ssp.columns]), (variant, design)


def test_hpc_passes_write_the_same_csvs_as_the_single_machine_run(run: dict) -> None:
    assert sorted(p.name for p in run["hpc"].glob("*.csv")) == sorted([*EXPECTED_FILES, COVERAGE])
    assert (run["hpc"] / COVERAGE).read_text() == (run["out"] / COVERAGE).read_text()
    for name in EXPECTED_FILES:
        single, hpc = (_read(d / name) for d in (run["out"], run["hpc"]))
        pd.testing.assert_frame_equal(hpc, single, check_like=True, check_exact=False, rtol=1e-9, atol=1e-12, obj=name)


def test_a_zero_byte_population_grid_is_unpopulated_and_a_missing_one_raises(tmp_path: Path) -> None:
    _write_chunks(tmp_path / "merged")
    chunks = tmp_path / "merged" / "chunks"
    populated, every = discover_chunk_ids(tmp_path / "merged")
    assert populated == sorted(CHUNK_ORIGINS) and every == sorted([*CHUNK_ORIGINS, OCEAN_CHUNK])
    (chunks / f"exposure_population_grid_{OCEAN_CHUNK}.tif").unlink()
    (chunks / "exposure_population_grid_N10E021.tif").unlink()
    with pytest.raises(FileNotFoundError, match=f"2 chunk.*exposure_population_grid_N10E021.tif, "
                                                f"exposure_population_grid_{OCEAN_CHUNK}.tif"):
        discover_chunk_ids(tmp_path / "merged")


def test_a_missing_exposure_fraction_stops_the_exposure_and_flood_totals_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    _write_chunks(tmp_path / "merged")
    _write_station_levels(tmp_path / "wl")
    _write_ssp_inputs(tmp_path)
    config = str(_write_config(tmp_path))
    missing = op.exposure_fractions(tmp_path / "merged", "N10E021", "RP10", "SLR_500")
    missing.unlink()
    with pytest.raises(FileNotFoundError, match=missing.name):
        _main(monkeypatch, compute_exposure_analysis, "--config", config, "--out-dir", str(tmp_path / "exposure"))
    with pytest.raises(SystemExit) as stop:
        _main(monkeypatch, compute_flood_totals, "--config", config, "--exposure-dir", str(tmp_path / "exposure"))
    assert stop.value.code == 1 and missing.name in capsys.readouterr().out


def test_a_configured_slr_trajectory_file_that_is_missing_stops_the_exposure_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_chunks(tmp_path / "merged")
    _write_station_levels(tmp_path / "wl")
    _write_ssp_inputs(tmp_path)
    config = str(_write_config(tmp_path))
    (tmp_path / "slr_trajectories.csv").unlink()
    with pytest.raises(FileNotFoundError, match="slr_trajectories_csv"):
        _main(monkeypatch, compute_exposure_analysis, "--config", config, "--out-dir", str(tmp_path / "exposure"))


def test_every_country_without_a_growth_factor_is_named_in_one_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture,
) -> None:
    from config_utils import load_config

    _write_ssp_inputs(tmp_path)
    _write_station_levels(tmp_path / "wl")
    config = _write_config(tmp_path)
    flopros = pd.read_csv(tmp_path / "flopros.csv")
    extra = pd.DataFrame([{"FID_Aque": 5, "ISO": "XKO", "Coastal": 10.0}, {"FID_Aque": 6, "ISO": "ATA", "Coastal": 10.0}])
    pd.concat([flopros, extra]).to_csv(tmp_path / "flopros.csv", index=False)
    ctx = compute_exposure_analysis.load_analysis_context(load_config(config))
    out = capsys.readouterr().out
    assert out.count("WARNING") == 1 and "2 FLOPROS ISO(s) have no SSP2 growth factor" in out
    assert out.rstrip().endswith(": ATA XKO")
    compute_exposure_analysis._write_growth_coverage(ctx, tmp_path)
    coverage = pd.read_csv(tmp_path / COVERAGE).set_index("ISO")["population_growth"].to_dict()
    assert {iso for iso, basis in coverage.items() if basis == "constant_2020"} == {"ATA", "XKO"}
    assert {coverage["SGP"], coverage["VNM"]} == {"ssp"}


def test_tasks_need_every_design_share_and_the_outputs_every_task(tmp_path: Path) -> None:
    from config_utils import load_config

    _write_ssp_inputs(tmp_path)
    _write_station_levels(tmp_path / "wl")
    ctx = compute_exposure_analysis.load_analysis_context(load_config(_write_config(tmp_path)))
    with pytest.raises(KeyError, match="SLR_1000"):
        compute_exposure_analysis.build_exposure_tasks(ctx, {"SLR_500": {}})
    tasks = compute_exposure_analysis.build_exposure_tasks(ctx, {design: {} for design in DESIGNS})
    out = tmp_path / "exposure"
    results = {key: pd.DataFrame() for t in tasks[1:]
               for key in (t.key, compute_exposure_analysis.static_result_key(t.key),
                           compute_exposure_analysis.land_motion_result_key(t.key))}
    for key in (compute_exposure_analysis.static_result_key("baseline"),
                compute_exposure_analysis.land_motion_result_key("baseline")):
        results[key] = pd.DataFrame()
    with pytest.raises(ValueError, match=r"^1 pass-2 result\(s\) of \d+ exposure task\(s\) missing .*: baseline$"):
        compute_exposure_analysis.write_exposure_outputs(ctx, tasks, results, out)
    assert not out.exists()


def test_an_extra_design_level_gets_a_protect_task_only(tmp_path: Path) -> None:
    import dataclasses

    from config_utils import load_config

    _write_ssp_inputs(tmp_path)
    _write_station_levels(tmp_path / "wl")
    ctx = compute_exposure_analysis.load_analysis_context(load_config(_write_config(tmp_path)))
    ctx = dataclasses.replace(ctx, designs=["SLR_-1000", *ctx.designs])
    tasks = compute_exposure_analysis.build_exposure_tasks(ctx, {design: {} for design in DESIGNS})
    extra = [t for t in tasks if t.design == "SLR_-1000"]
    assert [(t.key, t.kind) for t in extra] == [("protect_SLR_-1000", "protect")]


def test_a_configured_ssp_without_a_trajectory_raises(tmp_path: Path) -> None:
    from config_utils import load_config

    _write_ssp_inputs(tmp_path)
    cfg = load_config(_write_config(tmp_path))
    cfg["population_growth"]["ssps"] = ["SSP2", "SSP5"]
    with pytest.raises(ValueError, match=r"population_growth.ssps \['SSP5'\]"):
        compute_exposure_analysis.load_analysis_context(cfg)


def test_land_motion_matrix_splits_the_country_eai_by_each_chunks_land_motion(run: dict) -> None:
    for scenario in BASE_SCENARIOS:
        by_class, base = _read(run["out"] / f"exposure_{scenario}_growth_matrix_land_motion.csv"), _csv(run["out"], f"{scenario}_base")
        assert set(by_class.index.get_level_values(1)) <= set(LAND_MOTION_MM_PER_YR.values()), scenario
        assert set(by_class.index.get_level_values(2)) <= {2.0, 5.75}, scenario
        for slr in SLRS:
            for pct in GROWTH_PCT:
                summed = by_class[f"EAI_{slr}_g{pct}"].groupby(level=0).sum()
                assert np.allclose(summed, base.loc[summed.index, slr] * (1 + pct / 100)), (scenario, slr, pct)


def test_ssp_file_reads_rising_land_lower_and_sinking_land_higher(run: dict) -> None:
    # SSP2 2100: 0.8 m global; land rising 3.75 mm/yr reads 0.5 m, land sinking 4.25 mm/yr 1.14 m (held at 1.0).
    by_class = _read(run["out"] / "exposure_baseline_growth_matrix_land_motion.csv")
    base, ssp = _csv(run["out"], "baseline_base"), _csv(run["out"], "baseline_ssp")
    levels = [_slr_m(s) * 1000 for s in SLRS]
    growth = {"VNM": 1.1, "SGP": 0.8}
    for iso in ("VNM", "SGP"):
        rows = by_class.loc[iso]
        expected = sum(np.interp(800.0 + rate * 80.0, levels, row[[f"EAI_{s}_g0" for s in SLRS]])
                       for (rate, _), row in rows.iterrows()) * growth[iso]
        assert ssp.loc[iso, "EAI_SSP2_2100"] == pytest.approx(expected, rel=1e-9), iso
        without_land_motion = np.interp(800.0, levels, base.loc[iso, SLRS]) * growth[iso]
        assert ssp.loc[iso, "EAI_SSP2_2100"] != pytest.approx(without_land_motion, rel=1e-3), iso
