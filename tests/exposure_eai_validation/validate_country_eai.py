"""Expected annual impact per country (exposure_analysis) and EAI along SLR/population pathways (pathways)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from exposure_analysis import (  # noqa: E402
    STATIC_RETURN_PERIOD,
    _build_iso_index,
    compute_country_eai,
    compute_country_eai_from_cells,
    compute_country_static_exposure,
    eai_return_periods,
    interpolate_eai_linear,
)
from land_motion import LAND_MOTION_BAND_COLUMN, LAND_MOTION_COLUMN  # noqa: E402
from pathways import CountryEAI, slr_pathway  # noqa: E402

GEO_IDS = np.array([[1, 2], [3, 0]])  # 0: no geogunit
ISO = {1: "AAA", 2: "AAA", 3: "BBB"}
EXPOSURE = {
    (10, "SLR_0"): np.array([[1.0, 1.0], [5.0, 9.0]]),
    (100, "SLR_0"): np.array([[3.0, 1.0], [5.0, 9.0]]),
    (10, "SLR_500"): np.array([[2.0, 2.0], [5.0, 9.0]]),
}


def test_eai_is_the_trapezoid_over_exceedance_probability_plus_the_tail() -> None:
    eai = compute_country_eai(EXPOSURE, [10, 100], ["SLR_0", "SLR_500"], GEO_IDS, ISO)
    # AAA: RP10 2, RP100 4 -> 0.5 x (2 + 4) x (0.1 - 0.01) + 4 x 0.01; the unassigned cell counts nowhere
    assert eai.loc["AAA", "SLR_0"] == pytest.approx(0.31)
    assert eai.loc["BBB", "SLR_0"] == pytest.approx(0.5 * (5 + 5) * 0.09 + 5 * 0.01)
    # SLR_500 has no RP100 grid: zero exposure there
    assert eai.loc["AAA", "SLR_500"] == pytest.approx(0.5 * (4 + 0) * 0.09)


def test_cell_form_equals_grid_form_and_more_exposure_means_more_eai() -> None:
    iso_list, iso_idx, cell_idx = _build_iso_index(GEO_IDS, ISO)
    cells = {key: grid.ravel()[cell_idx] for key, grid in EXPOSURE.items()}
    grid_form = compute_country_eai(EXPOSURE, [10, 100], ["SLR_0"], GEO_IDS, ISO)
    pd.testing.assert_frame_equal(grid_form, compute_country_eai_from_cells(cells, [10, 100], ["SLR_0"], iso_list, iso_idx))
    doubled = compute_country_eai({k: 2 * v for k, v in EXPOSURE.items()}, [10, 100], ["SLR_0"], GEO_IDS, ISO)
    pd.testing.assert_frame_equal(doubled, 2 * grid_form)


def test_the_static_flood_adds_the_trapezoid_from_p_1_to_the_first_event() -> None:
    static = {(STATIC_RETURN_PERIOD, "SLR_0"): np.array([[0.5, 0.5], [1.0, 9.0]])}
    plain = compute_country_eai(EXPOSURE, [10, 100], ["SLR_0"], GEO_IDS, ISO)
    anchored = compute_country_eai({**EXPOSURE, **static}, eai_return_periods([10, 100]), ["SLR_0"], GEO_IDS, ISO)
    # AAA: static 1, RP10 2 -> 0.5 x (1 + 2) x (1 - 0.1) more; BBB: static 1, RP10 5
    assert anchored.loc["AAA", "SLR_0"] - plain.loc["AAA", "SLR_0"] == pytest.approx(1.35)
    assert anchored.loc["BBB", "SLR_0"] - plain.loc["BBB", "SLR_0"] == pytest.approx(2.7)
    exposure = compute_country_static_exposure({**EXPOSURE, **static}, ["SLR_0", "SLR_500"], GEO_IDS, ISO)
    assert exposure.loc["AAA"].tolist() == [1.0, 0.0] and exposure.loc["BBB"].tolist() == [1.0, 0.0]
    with pytest.raises(ValueError, match="static flood"):
        eai_return_periods([STATIC_RETURN_PERIOD, 10])


def test_eai_between_slr_levels_is_linear_and_never_negative() -> None:
    eai = pd.DataFrame({"SLR_0": [1.0, 2.0], "SLR_1000": [3.0, -2.0]}, index=["AAA", "BBB"])
    out = interpolate_eai_linear(eai, [0.0, 1000.0], np.array([0.0, 500.0, 1000.0]))
    assert out.columns.tolist() == ["SLR_0", "SLR_500", "SLR_1000"]
    assert out.loc["AAA"].tolist() == pytest.approx([1.0, 2.0, 3.0])
    assert out.loc["BBB"].tolist() == pytest.approx([2.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        interpolate_eai_linear(eai, [1000.0, 0.0], np.array([500.0]))


def _land_motion_grid(rows: dict[tuple[str, float, float], list[float]]) -> tuple[pd.DataFrame, list[float], list[float]]:
    # Rows (ISO, land motion, likely-range half-width); columns (SLR mm, growth): SLR 0 and 1000 mm,
    # population change 0 and +1.
    slr, growth = [0.0, 1000.0], [0.0, 1.0]
    columns = pd.MultiIndex.from_product([slr, growth], names=["slr_mm", "growth_frac"])
    index = pd.MultiIndex.from_tuples(rows, names=["ISO", LAND_MOTION_COLUMN, LAND_MOTION_BAND_COLUMN])
    return pd.DataFrame(list(rows.values()), index=index, columns=columns), slr, growth


def test_pathway_eai_interpolates_the_matrix_and_extrapolates_linearly_in_population() -> None:
    grid = _land_motion_grid({("AAA", 0.0, 0.0): [1.0, 2.0, 3.0, 6.0]})
    out = CountryEAI(grid, "AAA").along([0.0, 1000.0, 500.0, 0.0, 0.0], [0.0, 1.0, 0.5, 2.0, -5.0], [2050] * 5)
    assert out.tolist() == pytest.approx([1.0, 6.0, 3.0, 3.0, 0.0])  # nodes, centre, +200 %, clipped at 0
    assert CountryEAI(grid, "BBB").along([500.0], [0.0], [2050]).tolist() == [0.0]


def test_pathway_eai_reads_each_land_motion_class_at_its_shifted_level() -> None:
    # Sinking 5 mm/yr and rising 5 mm/yr: in 2100 at 0.5 m global they stand at 0.9 m and 0.1 m.
    grid = _land_motion_grid({("AAA", 5.0, 0.0): [1.0, 1.0, 3.0, 3.0], ("AAA", -5.0, 0.0): [1.0, 1.0, 3.0, 3.0]})
    evaluator = CountryEAI(grid, "AAA")
    assert evaluator.along([500.0], [0.0], [2100]).tolist() == pytest.approx([2.8 + 1.2])
    assert evaluator.along([500.0], [0.0], [2020]).tolist() == pytest.approx([2 * 2.0])
    assert evaluator.along([900.0], [0.0], [2100]).tolist() == pytest.approx([3.0 + 2.0])  # 1.3 m held at 1.0 m


def test_likely_range_adds_climate_and_land_motion_deviations_in_quadrature() -> None:
    # Median 0.5 m in 2100; p83 0.8 m (+0.3 m) and a land-motion half-width of 5 mm/yr (+0.4 m by 2100)
    # give +0.5 m; p17 0.2 m gives -0.5 m. EAI rises 1 -> 3 from 0 to 1 m.
    evaluator = CountryEAI(_land_motion_grid({("AAA", 0.0, 5.0): [1.0, 1.0, 3.0, 3.0]}), "AAA")
    assert evaluator.along([800.0], [0.0], [2100], 1, [500.0]).tolist() == pytest.approx([3.0])
    assert evaluator.along([200.0], [0.0], [2100], -1, [500.0]).tolist() == pytest.approx([1.0])
    assert evaluator.along([500.0], [0.0], [2100], 0, [500.0]).tolist() == pytest.approx([2.0])


def test_equivalent_level_adds_the_eai_weighted_mean_land_motion_shift() -> None:
    # Sinking 5 mm/yr carries 3x the EAI of rising 5 mm/yr: in 2100 the mean shift is
    # (3 x 400 - 1 x 400) / 4 = +200 mm. One class alone gives its own shift; no EAI gives the global level.
    grid = _land_motion_grid({("AAA", 5.0, 0.0): [3.0, 3.0, 3.0, 3.0], ("AAA", -5.0, 0.0): [1.0, 1.0, 1.0, 1.0],
                              ("BBB", 5.0, 0.0): [2.0, 2.0, 2.0, 2.0], ("CCC", 5.0, 0.0): [0.0, 0.0, 0.0, 0.0]})
    assert CountryEAI(grid, "AAA").equivalent_level([500.0, 500.0], [0.0, 0.0], [2020, 2100]).tolist() == \
        pytest.approx([500.0, 700.0])
    assert CountryEAI(grid, "BBB").equivalent_level([500.0], [0.0], [2100]).tolist() == pytest.approx([900.0])
    assert CountryEAI(grid, "CCC").equivalent_level([500.0], [0.0], [2100]).tolist() == pytest.approx([500.0])
    # Several countries, or every row: their EAI summed. AAA + BBB: (3 + 2 - 1) x 400 / 6 = +266.7 mm.
    both = CountryEAI(grid, ["AAA", "BBB"])
    assert both.equivalent_level([500.0], [0.0], [2100]).tolist() == pytest.approx([500.0 + 1600.0 / 6.0])
    assert both.along([500.0], [0.0], [2100]).tolist() == pytest.approx([6.0])
    assert CountryEAI(grid, None).along([500.0], [0.0], [2100]).tolist() == pytest.approx([6.0])


def test_slr_pathway_interpolates_the_trajectory_between_years() -> None:
    traj = pd.DataFrame({"ssp245": [0.0, 100.0, 300.0]}, index=[2020, 2050, 2100])
    assert slr_pathway(traj, "ssp245", [2020, 2035, 2075]).tolist() == pytest.approx([0.0, 50.0, 200.0])
