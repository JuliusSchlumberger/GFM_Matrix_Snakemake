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
from pathways import eai_along_pathway, slr_pathway  # noqa: E402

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


def test_pathway_eai_interpolates_the_matrix_and_extrapolates_linearly_in_population() -> None:
    matrix = np.array([[1.0, 3.0], [2.0, 6.0]])  # rows: population change 0, +1; columns: SLR 0, 1000 mm
    growth, slr = [0.0, 1.0], [0.0, 1000.0]
    out = eai_along_pathway(matrix, slr, growth, slr_path_mm=[0.0, 1000.0, 500.0, 0.0, 0.0],
                            growth_path=[0.0, 1.0, 0.5, 2.0, -5.0])
    assert out.tolist() == pytest.approx([1.0, 6.0, 3.0, 3.0, 0.0])  # nodes, centre, +200 %, clipped at 0


def test_slr_pathway_interpolates_the_trajectory_between_years() -> None:
    traj = pd.DataFrame({"ssp245": [0.0, 100.0, 300.0]}, index=[2020, 2050, 2100])
    assert slr_pathway(traj, "ssp245", [2020, 2035, 2075]).tolist() == pytest.approx([0.0, 50.0, 200.0])
