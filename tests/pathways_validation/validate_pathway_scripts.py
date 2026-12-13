"""The adaptation-pathway scripts run end to end on synthetic exposure matrices and growth factors."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "analysis"))
import compute_adaptation_pathways  # noqa: E402
import compute_custom_pathways  # noqa: E402
import compute_tipping_points_summary  # noqa: E402
import plot_custom_pathways  # noqa: E402
import plot_slr_vs_population  # noqa: E402
from _common import _growth_matrix_path  # noqa: E402
from land_motion import LAND_MOTION_BAND_COLUMN, LAND_MOTION_COLUMN  # noqa: E402

# Natural Earth names (population_growth._build_name_to_iso): NGA and EGY make Africa, THA Asia.
POP_2020_M = {"Nigeria": 200.0, "Egypt": 100.0, "Thailand": 70.0}
ANNUAL_GROWTH = {"SSP2": {"Nigeria": 0.012, "Egypt": 0.006, "Thailand": -0.004},
                 "SSP5": {"Nigeria": 0.008, "Egypt": 0.004, "Thailand": -0.002}}
YEARS = list(range(2020, 2101, 5))
# Baseline EAI (people/year) at 1 m SLR and today's population; config.yml's thresholds are 500k (EGY 250k).
EAI_AT_1M = {"NGA": 900_000.0, "EGY": 500_000.0, "THA": 700_000.0}
# Share of the baseline EAI each measure leaves, small (SLR_500) and large (SLR_1000) design.
RESIDUAL = {"avoid": (0.7, 0.5), "protect": (0.4, 0.15), "retreat": (0.6, 0.3), "protect_avoid": (0.3, 0.1)}
SLR_MM = list(range(0, 3001, 250))
GROWTH_PCT = list(range(-80, 401, 20))
COUNTRIES = ["NGA", "EGY", "THA", "VNM"]  # VNM has no exposure
SSPS = ("SSP2", "SSP5")


def _iamc_sheet(rows: list[list]) -> pd.DataFrame:
    header = ["unit", "model", "scenario", "type", "region", "variable", "version", *YEARS]
    # The real sheets carry an Excel-table header row above the IAMC header.
    return pd.DataFrame([header, *rows], columns=[f"Column{i}" for i in range(1, len(header) + 1)])


def _write_inputs(root: Path, no_projection: tuple[str, ...] = ()) -> tuple[Path, Path]:
    projections = [["million", "IIASA-WiC POP 2025", ssp, "projection", name, "Population", 1,
                    *[POP_2020_M[name] * (1 + rate) ** (yr - 2020) for yr in YEARS]]
                   for ssp, rates in ANNUAL_GROWTH.items() for name, rate in rates.items()
                   if name not in no_projection]
    history = [["million", "Historical", "Historical Reference", "history", name, "Population", 1,
                *[pop if yr == 2020 else None for yr in YEARS]] for name, pop in POP_2020_M.items()]
    with pd.ExcelWriter(root / "ssp_growth.xlsx") as writer:
        _iamc_sheet(projections).to_excel(writer, sheet_name="SSP_scenarios", index=False)
        _iamc_sheet(history).to_excel(writer, sheet_name="historical_data_SSP", index=False)

    config_dir = REPO / "snakemake_workflow" / "config"
    entry = yaml.safe_load((config_dir / "data_catalog_gfm.yml").read_text(encoding="utf-8"))["ssp_population_growth_factors"]
    (root / "catalog.yml").write_text(yaml.safe_dump({"ssp_population_growth_factors": {**entry, "path": "ssp_growth.xlsx"}}),
                                      encoding="utf-8")

    years = np.arange(2020, 2151, 5)
    rise = ((years - 2020) / 130) ** 1.5
    slr = {f"{ssp}_{p}": end_mm * f * rise for ssp, end_mm in (("SSP2", 900.0), ("SSP5", 1500.0))
           for p, f in (("p17", 0.7), ("p50", 1.0), ("p83", 1.4))}
    pd.DataFrame(slr, index=pd.Index(years, name="year")).to_csv(root / "slr.csv")

    config = yaml.safe_load((config_dir / "config.yml").read_text(encoding="utf-8"))
    config["paths"]["root"] = root.as_posix()
    config["paths"]["hydromt_data_catalog"] = (root / "catalog.yml").as_posix()
    config["visualization"]["slr_trajectories_csv"] = (root / "slr.csv").as_posix()
    (root / "config.yml").write_text(yaml.safe_dump(config), encoding="utf-8")

    exp_dir = root / "exposure"
    exp_dir.mkdir()
    columns = [f"EAI_SLR_{mm}_g{pct}" for mm in SLR_MM for pct in GROWTH_PCT]

    def matrix(residual: float) -> pd.DataFrame:
        # One land-motion class per country, without land motion: the pathways read the global levels.
        m = pd.DataFrame.from_dict(
            {iso: [eai * residual * (mm / 1000) ** 2 * (1 + pct / 100) for mm in SLR_MM for pct in GROWTH_PCT]
             for iso, eai in EAI_AT_1M.items()}, orient="index", columns=columns)
        m.insert(0, LAND_MOTION_COLUMN, 0.0)
        m.insert(1, LAND_MOTION_BAND_COLUMN, 0.0)
        return m.rename_axis("ISO")

    matrix(1.0).to_csv(_growth_matrix_path(exp_dir, "baseline", None))
    for measure, residuals in RESIDUAL.items():
        for design, residual in zip(config["adaptation"]["slr_intensities"], residuals):
            matrix(residual).to_csv(_growth_matrix_path(exp_dir, measure, design))
    return root / "config.yml", exp_dir


def _main(module, *argv: str) -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", [module.__name__, *argv])
        module.main()


@pytest.fixture(scope="module")
def fig_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("pathways")
    config, exp_dir = _write_inputs(root)
    out = root / "figures"
    io = ["--config", str(config), "--exposure-dir", str(exp_dir), "--out-dir", str(out), "--countries", *COUNTRIES,
          "--continent-eai-threshold", "1000000"]
    _main(compute_tipping_points_summary, *io)
    _main(compute_adaptation_pathways, *io)
    for ssp in SSPS:
        _main(compute_custom_pathways, *io, "--ssp", ssp)
    _main(plot_custom_pathways, "--config", str(config), "--out-dir", str(out),
          *[arg for ssp in SSPS for arg in (f"--csv-{ssp.lower()}", str(out / f"custom_pathways_{ssp}.csv"))])
    return out


def _tip_year(label: str) -> float:
    return np.inf if label.startswith(">") else float(label)


def test_adaptation_never_tips_before_the_baseline(fig_dir: Path) -> None:
    df = pd.read_csv(fig_dir / "tipping_points_countries_median.csv", dtype={"median_tip_year": str})
    assert set(df["entity"]) == {"NGA", "EGY", "THA"}
    baselines = []
    for (_iso, _ssp), g in df.groupby(["entity", "ssp"]):
        baselines.append(_tip_year(g.loc[g["strategy"] == "baseline", "median_tip_year"].item()))
        assert all(_tip_year(y) >= baselines[-1] for y in g.loc[g["strategy"] != "baseline", "median_tip_year"])
        assert len(g) == 1 + len(RESIDUAL) * 2
    assert np.isfinite(baselines).any()


def test_chains_switch_after_the_baseline_tips_in_year_order(fig_dir: Path) -> None:
    for name in ("pathways_countries.csv", "pathways_continents.csv"):
        df = pd.read_csv(fig_dir / name, dtype={"stage_years": str}, keep_default_na=False)
        tipped = df[df["outcome"] != "no_adaptation_needed"]
        assert not tipped.empty and set(df["ssp"]) == set(SSPS)
        for row in tipped.itertuples():
            stages = [float(y) for y in row.stage_years.split(";") if y]
            assert stages == sorted(stages) and all(y >= float(row.baseline_tip_year) for y in stages)
            n_measures = row.chain.count(">") + 1
            if row.outcome == "fails":
                assert len(stages) == n_measures
            else:
                assert row.outcome.startswith("success_by_stage_")
                assert len(stages) == int(row.outcome.rsplit("_", 1)[1]) - 1 <= n_measures - 1
    assert set(pd.read_csv(fig_dir / "pathways_countries.csv")["entity"]) == {"NGA", "EGY", "THA"}


def test_a_country_without_a_population_projection_is_marked_in_every_table(fig_dir: Path, tmp_path: Path) -> None:
    config, exp_dir = _write_inputs(tmp_path, no_projection=("Egypt",))
    out = tmp_path / "figures"
    io = ["--config", str(config), "--exposure-dir", str(exp_dir), "--out-dir", str(out), "--countries", *COUNTRIES]
    _main(compute_tipping_points_summary, *io)
    _main(compute_adaptation_pathways, *io)
    _main(compute_custom_pathways, *io, "--ssp", "SSP2")
    for names in (("tipping_points_countries_median.csv", "tipping_points_continents_median.csv"),
                  ("pathways_countries.csv", "pathways_continents.csv"), ("custom_pathways_SSP2.csv",)):
        basis, complete = (pd.concat([pd.read_csv(d / name) for name in names]).groupby("entity")["population_growth"]
                           .unique().map(list).to_dict() for d in (out, fig_dir))
        assert basis == {"NGA": ["ssp"], "THA": ["ssp"], "Asia": ["ssp"], "EGY": ["constant_2020"],
                         "Africa": ["ssp, constant_2020 for 1 of 2"]}, names
        assert set(map(tuple, complete.values())) == {("ssp",)}, names

    # Its envelope lies on the zero line of the population axis: a figure without a hull, not a crash.
    _main(plot_slr_vs_population, "--config", str(config), "--exposure-dir", str(exp_dir), "--out-dir", str(out))
    assert "its 2020 value: Egypt." in (out / "slr_vs_population_scatter_envelope_2100.txt").read_text(encoding="utf-8")


def test_every_custom_sequence_is_scored_per_entity(fig_dir: Path) -> None:
    for ssp in SSPS:
        df = pd.read_csv(fig_dir / f"custom_pathways_{ssp}.csv")
        assert set(df["entity"]) == {"NGA", "EGY", "THA", "Africa", "Asia"}
        assert all(sorted(g) == sorted(compute_custom_pathways.CUSTOM_SEQUENCES) for _, g in df.groupby("entity")["sequence_id"])


def test_metro_maps_come_with_their_captions(fig_dir: Path) -> None:
    names = ["custom_pathways_map_countries_combined", *[f"custom_pathways_map_continents_{ssp}" for ssp in SSPS]]
    assert all((fig_dir / f"{name}{ext}").is_file() for name in names for ext in (".png", ".pdf", ".txt"))
