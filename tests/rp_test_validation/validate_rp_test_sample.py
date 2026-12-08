"""Test the return-period test's draw: eligibility, cells, allocation, spread, nesting, weights."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))
sys.path.insert(0, str(REPO_ROOT / "src"))
import rp_test_sample as rs  # noqa: E402
from calibration_paths import SweepGrid, calibration_variants  # noqa: E402
from generate_calibration_jobs import RP_TEST_VARIANTS, solves_per_family  # noqa: E402
from run_calibration_models import calibration_runs  # noqa: E402


def characteristics(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    table = pd.DataFrame({"tile_id": np.arange(100, 100 + n), "lon_deg": rng.uniform(-180, 180, n),
                          "lat_deg": rng.uniform(-60, 70, n), "zone_rp10_km2": rng.uniform(2, 50, n),
                          "level_rise_m": rng.uniform(0.1, 2.0, n),
                          "zone_growth_km2_per_m_per_km": rng.lognormal(0, 1, n),
                          "enclosed_rp500_pct": rng.uniform(0, 60, n)})
    for column in rs.SPREAD_COLUMNS:
        table[column] = rng.normal(size=n)
    return table


def test_allocation_shares_equally_and_passes_on_what_short_cells_cannot_take() -> None:
    sizes = pd.Series({"a": 2, "b": 10, "c": 10})
    assert rs.allocate(sizes, 12).to_dict() == {"a": 2, "b": 5, "c": 5}
    assert rs.allocate(sizes, 13).to_dict() == {"a": 2, "b": 6, "c": 5}  # the remainder: most room, then label
    assert rs.allocate(sizes, 22).to_dict() == sizes.to_dict()
    with pytest.raises(ValueError):
        rs.allocate(sizes, 23)


def test_local_pivotal_draws_one_tile_of_each_of_two_tight_clusters() -> None:
    x = np.vstack([np.random.default_rng(1).normal(0, 0.01, (20, 2)), np.random.default_rng(2).normal(10, 0.01, (20, 2))])
    for seed in range(10):
        drawn = rs.local_pivotal(x, 2, np.random.default_rng(seed))
        assert drawn[:20].sum() == 1 and drawn[20:].sum() == 1


def test_local_pivotal_keeps_equal_inclusion_probabilities() -> None:
    x = np.linspace(0, 1, 10)[:, None]
    rng = np.random.default_rng(0)
    share = np.mean([rs.local_pivotal(x, 3, rng) for _ in range(1000)], axis=0)
    assert np.allclose(share, 0.3, atol=0.06)


def test_the_draw_is_balanced_over_the_cells_nested_and_reproducible() -> None:
    chars = characteristics(240)
    sample = rs.draw_sample(chars, 60, 12, seed=5)
    assert sample.equals(rs.draw_sample(chars, 60, 12, seed=5))
    assert not sample["sampled"].equals(rs.draw_sample(chars, 60, 12, seed=6)["sampled"])
    per_cell = sample.groupby("cell").agg(size=("tile_id", "size"), drawn=("sampled", "sum"),
                                          a=("phase", lambda p: (p == "A").sum()))
    assert len(per_cell) == 12 and (per_cell["drawn"] == 5).all() and (per_cell["a"] == 1).all()
    assert set(sample.loc[sample["phase"] != "", "tile_id"]) == set(sample.loc[sample["sampled"], "tile_id"])
    rows = sample.merge(per_cell, left_on="cell", right_index=True)
    assert np.allclose(rows["pi_sample"], 5 / rows["size"]) and np.allclose(rows["pi_phase_a"], rows["pi_sample"] / 5)
    assert rs.phase_tiles(sample, "A") == sorted(rs.phase_tiles(sample, "A"), key=int)
    assert len(rs.phase_tiles(sample, "A")) == 12 and len(rs.phase_tiles(sample, "B")) == 60


def test_ineligible_tiles_stay_out_of_the_draw_with_their_reason() -> None:
    chars = characteristics(60)
    chars.loc[0, "zone_rp10_km2"] = 0.5
    chars.loc[1, "level_rise_m"] = 0.0
    chars.loc[2, "enclosed_rp500_pct"] = np.nan
    sample = rs.draw_sample(chars, 30, 6, seed=1, exclude=[103])
    reasons = sample.set_index("tile_id")["reason"]
    assert reasons.loc[[100, 101, 102, 103]].tolist() == ["small_zone", "no_rise", "missing", "excluded"]
    assert not sample.loc[sample["reason"] != "", "sampled"].any()
    assert sample.loc[sample["reason"] != "", "pi_sample"].isna().all()


def test_design_weights_use_phase_a_probabilities_only_for_phase_a_tiles(tmp_path) -> None:
    sample = rs.draw_sample(characteristics(120), 36, 12, seed=2)
    rs.write_sample(sample, tmp_path / rs.SAMPLE_NAME)
    sample = rs.read_sample(tmp_path / rs.SAMPLE_NAME)
    assert sample["sampled"].dtype == bool and set(sample["phase"]) <= {"", "A", "B"}
    a_tiles = [int(t) for t in rs.phase_tiles(sample, "A")]
    weights = rs.design_weights(sample, a_tiles).set_index("tile_id")["weight"]
    expected = 1 / sample.set_index("tile_id").loc[a_tiles, "pi_phase_a"]
    assert np.allclose(weights, expected)
    every = [int(t) for t in rs.phase_tiles(sample, "B")]
    assert np.allclose(rs.design_weights(sample, every).set_index("tile_id")["weight"],
                       1 / sample.set_index("tile_id").loc[every, "pi_sample"])
    # Weighted, the drawn tiles stand for every eligible tile.
    assert rs.design_weights(sample, every)["weight"].sum() == pytest.approx((sample["reason"] == "").sum())
    with pytest.raises(ValueError):
        rs.design_weights(sample, [int(sample.loc[~sample["sampled"], "tile_id"].iloc[0])])


def test_the_rp_test_runs_no_bathtub_and_no_volume_cap() -> None:
    variants = calibration_variants({"calibration_variants": list(RP_TEST_VARIANTS)})
    runs = calibration_runs(SweepGrid(), variants)
    assert {v for v, _ in runs} == set(RP_TEST_VARIANTS)
    assert solves_per_family(SweepGrid(), variants) == {
        "bathtub": 0, "straight_line": len(SweepGrid().uniform_rates_m_per_km),
        "eikonal": len(SweepGrid().uniform_rates_m_per_km) + len(SweepGrid().friction_scale_factors)}
    assert len(calibration_variants({})) == 9
    with pytest.raises(ValueError):
        calibration_variants({"calibration_variants": ["eikonal"]})
