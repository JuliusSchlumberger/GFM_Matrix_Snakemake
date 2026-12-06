"""The return-period comparison of the SFINCS calibration: crossings, shifts, scored tiles, bootstrap."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))
import compare_return_periods as crp  # noqa: E402
from calibration_results import COUNTS, COUNTS_POP  # noqa: E402
from flood_agreement import metrics_from_counts  # noqa: E402

GRID = tuple(round(0.05 * i, 2) for i in range(1, 21))
RPS = (10, 100, 500)
REFERENCE_RP = 100
# variant -> return period -> where its pooled bias crosses 1, by construction
POOLED_CROSSING = {"eikonal_landcover": {10: 0.25, 100: 0.30, 500: 0.35},
                   "eikonal_uniform": {10: 0.45, 100: 0.40, 500: 0.35}}
# Tiles 2i and 2i + 1 cross 1 OFFSETS[i] above and below the pooled crossing and share their SFINCS
# flood. Every tile's bias falls linearly with the same slope, so the pooled bias crosses 1 at the
# flood-weighted mean of the tiles' crossings: the pooled crossing. The larger offsets put a tile's
# crossing outside the grid.
OFFSETS = (0.02, 0.07, 0.12, 0.18, 0.23, 0.27, 0.33, 0.41, 0.48, 0.56, 0.64, 0.72, 0.83, 0.95)
BIAS_SLOPE = 0.5
RP_FLOOD_SCALE = {10: 0.6, 100: 1.0, 500: 1.5}
# SFINCS floods tile 28 by 0.4 km2 and tile 29 not at all at RP10, so neither is scored; both cross
# high (UNSCORED_CROSSING) and would raise the pooled crossing at RP100 and RP500 if they were.
UNSCORED_FLOOD_KM2 = {28: {10: 0.4, 100: 300.0, 500: 450.0}, 29: {10: 0.0, 100: 300.0, 500: 450.0}}
UNSCORED_CROSSING = 0.9
N_BOOT = 200
TOLERANCE = 1e-9


def _sfincs_flood_km2(tile: int, rp: int) -> float:
    if tile in UNSCORED_FLOOD_KM2:
        return UNSCORED_FLOOD_KM2[tile][rp]
    return (50.0 - 3.0 * (tile // 2)) * RP_FLOOD_SCALE[rp]


def _tile_crossing(tile: int, pooled: float) -> float:
    if tile in UNSCORED_FLOOD_KM2:
        return UNSCORED_CROSSING
    return pooled + (1 if tile % 2 == 0 else -1) * OFFSETS[tile // 2]


def _row(tile: int, variant: str, parameter: float, run_key: str, flood_km2: float, bias: float) -> dict:
    model_km2 = bias * flood_km2
    matched = 0.9 * min(model_km2, flood_km2)
    counts = (matched, model_km2 - matched, flood_km2 - matched)
    return {"tile_id": tile, "run_key": run_key, "variant": variant, "parameter": parameter,
            **dict(zip(COUNTS, counts)), **dict(zip(COUNTS_POP, (100 * c for c in counts))),
            **metrics_from_counts(*counts)}


def per_tile_table(rp: int) -> pd.DataFrame:
    rows = []
    for tile in range(30):
        flood_km2 = _sfincs_flood_km2(tile, rp)
        rows.append(_row(tile, "bathtub", np.nan, "bathtub", flood_km2, 1.4))
        for variant, pooled in POOLED_CROSSING.items():
            crossing = _tile_crossing(tile, pooled[rp])
            rows += [_row(tile, variant, p, f"{variant}_{p:g}", flood_km2, 1 + BIAS_SLOPE * (crossing - p))
                     for p in GRID]
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def per_tile() -> pd.DataFrame:
    return pd.concat([per_tile_table(rp).assign(rp=rp) for rp in RPS], ignore_index=True)


@pytest.fixture(scope="module")
def comparison(per_tile: pd.DataFrame) -> crp.RPComparison:
    return crp.compare_return_periods(per_tile, RPS, REFERENCE_RP, min_flood_km2=1.0, n_boot=N_BOOT, seed=0)


def test_bias_crossing_is_the_first_fall_through_one_and_skips_missing_biases() -> None:
    parameter = np.array([0.1, 0.2, 0.3, 0.4])
    bias = np.array([[1.2, 0.8, 1.1, 0.6],  # falls through 1 twice: the first counts
                     [np.nan, 1.5, np.nan, 0.5],  # interpolates across the missing run
                     [1.0, 0.9, 0.8, 0.7],  # exactly 1 at the smallest parameter
                     [0.9, 0.8, 0.7, 0.6],
                     [1.5, 1.3, 1.2, 1.1],
                     [np.nan] * 4])
    crossing, side = crp.bias_crossings(parameter, bias)
    np.testing.assert_allclose(crossing[:3], [0.15, 0.3, 0.1])
    assert np.isnan(crossing[3:]).all()
    assert side.tolist() == ["within", "within", "within", "below", "above", "undefined"]


def test_best_csi_parameter_takes_the_smallest_parameter_on_ties() -> None:
    best, best_csi, csi_range = crp.best_parameters(np.array([0.1, 0.2, 0.3, 0.4]),
                                                    np.array([[0.5, 0.7, 0.7, 0.6], [np.nan] * 4]))
    assert (best[0], best_csi[0]) == (0.2, 0.7) and csi_range[0] == pytest.approx(0.2)
    assert np.isnan([best[1], best_csi[1], csi_range[1]]).all()


def test_pooled_crossing_is_the_constructed_one_at_every_return_period(comparison) -> None:
    summary = comparison.factor_summary.set_index(["variant", "rp"])
    for variant, by_rp in POOLED_CROSSING.items():
        for rp, crossing in by_rp.items():
            assert summary.at[(variant, rp), "bias_crossing"] == pytest.approx(crossing, abs=1e-6)
            assert summary.at[(variant, rp), "bias_crossing_side"] == "within"


def test_every_tile_crossing_is_its_constructed_one_or_flagged_outside_the_grid(comparison) -> None:
    factors = comparison.per_tile_factors
    for r in factors[factors["scored"]].itertuples(index=False):
        crossing = _tile_crossing(r.tile_id, POOLED_CROSSING[r.variant][r.rp])
        side = "below" if crossing < GRID[0] else "above" if crossing > GRID[-1] else "within"
        assert r.bias_crossing_side == side
        if side == "within":
            assert r.bias_crossing == pytest.approx(crossing, abs=TOLERANCE)
        else:
            assert np.isnan(r.bias_crossing)
    assert {"below", "above"} <= set(factors["bias_crossing_side"])
    no_flood = factors[(factors["tile_id"] == 29) & (factors["rp"] == 10)]
    assert (no_flood["bias_crossing_side"] == "undefined").all()


def test_crossing_shifts_against_the_reference_follow_the_constructed_direction(comparison) -> None:
    summary = comparison.factor_summary.set_index(["variant", "rp"])
    shifts = comparison.tile_shifts.set_index(["variant", "rp"])
    for variant, by_rp in POOLED_CROSSING.items():
        assert summary.at[(variant, REFERENCE_RP), "bias_crossing_shift"] == 0.0
        for rp in (10, 500):
            expected = by_rp[rp] - by_rp[REFERENCE_RP]
            down, up = ("down", "up") if expected < 0 else ("up", "down")
            assert summary.at[(variant, rp), "bias_crossing_shift"] == pytest.approx(expected, abs=1e-6)
            # Every tile's crossing moves by the pooled shift.
            assert shifts.at[(variant, rp), "bias_crossing_shift_median"] == pytest.approx(expected, abs=TOLERANCE)
            assert shifts.at[(variant, rp), f"bias_crossing_share_{down}"] == 1.0
            # The best CSI parameter moves one grid step the same way, or stays at a grid edge.
            assert shifts.at[(variant, rp), f"best_CSI_parameter_share_{down}"] > 0
            assert shifts.at[(variant, rp), f"best_CSI_parameter_share_{up}"] == 0


def test_tiles_without_the_minimum_sfincs_flood_at_one_return_period_are_not_scored(comparison) -> None:
    assert comparison.n_tiles_flooded == {10: 28, 100: 30, 500: 30}
    assert comparison.n_tiles_scored == 28
    scored = comparison.per_tile_factors.groupby("tile_id")["scored"].first()
    assert not scored[[28, 29]].any() and scored.drop([28, 29]).all()
    assert (comparison.pooled["n_tiles"] == 28).all()
    assert set(comparison.pooled.loc[comparison.pooled["parameter"].isna(), "variant"]) == {"bathtub"}


def test_bootstrap_intervals_contain_the_point_estimates(comparison) -> None:
    s = comparison.factor_summary
    for value, lo, hi in (("bias_crossing", "bias_crossing_p5", "bias_crossing_p95"),
                          ("bias_crossing_shift", "bias_crossing_shift_p5", "bias_crossing_shift_p95")):
        assert ((s[lo] - TOLERANCE <= s[value]) & (s[value] <= s[hi] + TOLERANCE)).all(), value
    p = comparison.pooled
    assert ((p["bias_p5"] - TOLERANCE <= p["bias"]) & (p["bias"] <= p["bias_p95"] + TOLERANCE)).all()
    assert (s["boot_share_off_grid"] == 0).all()


def test_a_bootstrap_bound_past_the_grid_edge_is_nan_and_counted_off_grid() -> None:
    pooled = pd.DataFrame({"rp": 100, "variant": "eikonal_uniform", "parameter": [0.1, 0.2, 0.3], "n_tiles": 5,
                           "CSI": [0.5, 0.6, 0.55], "bias": [1.1, 0.9, 0.8]})
    boot_bias = np.array([[0.9, 0.8, 0.7]] * 3 + [[1.1, 0.9, 0.8]] * 7)  # 3 of 10 resamples cross below the grid
    row = crp.factor_summary(pooled, {(100, "eikonal_uniform"): boot_bias}, 100, {100: 5}).iloc[0]
    assert row["bias_crossing"] == pytest.approx(0.15) and row["boot_share_off_grid"] == pytest.approx(0.3)
    assert np.isnan(row["bias_crossing_p5"]) and row["bias_crossing_p95"] == pytest.approx(0.15)


def test_the_same_seed_gives_the_same_bootstrap_intervals(per_tile, comparison) -> None:
    again = crp.compare_return_periods(per_tile, RPS, REFERENCE_RP, min_flood_km2=1.0, n_boot=N_BOOT, seed=0)
    pd.testing.assert_frame_equal(again.factor_summary, comparison.factor_summary)


def test_csi_loss_is_zero_at_the_reference_and_positive_where_the_best_parameter_moves(comparison) -> None:
    s = comparison.factor_summary
    assert (s.loc[s["rp"] == REFERENCE_RP, "CSI_loss"] == 0).all()
    assert (s.loc[s["rp"] != REFERENCE_RP, "CSI_loss"] > 0).all()


def test_main_writes_the_four_tables_and_the_figure(tmp_path, monkeypatch) -> None:
    root = tmp_path / "root"
    for rp in RPS:
        analysis = root / "rp_test" / f"RP{rp}" / "_analysis"
        analysis.mkdir(parents=True)
        per_tile_table(rp).to_csv(analysis / "variant_runs_per_tile.csv", index=False)
    paths = {"root": root.as_posix(), "processed_inputs_dir": "{root}/processed_inputs",
             "figures_root": "{root}/figures", "investigations_root": "{root}/investigations",
             "run": "{production_run}", "run_root": "{root}/{run}", "production_run": "main_production",
             "production_run_root": "{root}/{production_run}"}
    config = tmp_path / "config.yml"
    config.write_text(yaml.safe_dump({"paths": paths}))
    monkeypatch.setattr(sys, "argv", ["compare_return_periods.py", "--config", str(config),
                                      "--base-dir-name", "rp_test", "--n-boot", "50"])
    crp.main()
    analysis = root / "rp_test" / "_analysis"
    for name in ("rp_pooled.csv", "rp_factor_summary.csv", "rp_per_tile_factors.csv", "rp_tile_shifts.csv"):
        assert len(pd.read_csv(analysis / name)), name
    figure = root / "figures" / "sfincs_runs" / "rp_test" / "rp_factor_comparison"
    for suffix in (".png", ".pdf", ".txt"):
        assert figure.with_suffix(suffix).exists(), suffix
    assert "0.3 at RP100" in figure.with_suffix(".txt").read_text(encoding="utf-8").splitlines()[0]
