"""The return-period comparison of the SFINCS calibration: crossings, shifts, scored tiles, bootstrap."""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))
import compare_return_periods as crp  # noqa: E402
import rp_test_mechanisms as mechanisms  # noqa: E402
from calibration_results import COUNTS, COUNTS_POP  # noqa: E402
from flood_agreement import metrics_from_counts  # noqa: E402
from rp_test_characteristics import CHARACTERISTIC_COLUMNS  # noqa: E402

GRID = tuple(round(0.05 * i, 2) for i in range(1, 21))
RPS = (10, 100, 500)
REFERENCE_RP = 100
SCENARIOS = [f"RP{rp}" for rp in RPS]
REFERENCE = f"RP{REFERENCE_RP}"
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
    return pd.concat([per_tile_table(rp).assign(scenario=f"RP{rp}") for rp in RPS], ignore_index=True)


@pytest.fixture(scope="module")
def comparison(per_tile: pd.DataFrame) -> crp.RPComparison:
    return crp.compare_return_periods(per_tile, SCENARIOS, REFERENCE, min_flood_km2=1.0, n_boot=N_BOOT, seed=0)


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
    summary = comparison.factor_summary.set_index(["variant", "scenario"])
    for variant, by_rp in POOLED_CROSSING.items():
        for rp, crossing in by_rp.items():
            assert summary.at[(variant, f"RP{rp}"), "bias_crossing"] == pytest.approx(crossing, abs=1e-6)
            assert summary.at[(variant, f"RP{rp}"), "bias_crossing_side"] == "within"


def test_every_tile_crossing_is_its_constructed_one_or_flagged_outside_the_grid(comparison) -> None:
    factors = comparison.per_tile_factors
    for r in factors[factors["scored"]].itertuples(index=False):
        crossing = _tile_crossing(r.tile_id, POOLED_CROSSING[r.variant][int(r.scenario.removeprefix("RP"))])
        side = "below" if crossing < GRID[0] else "above" if crossing > GRID[-1] else "within"
        assert r.bias_crossing_side == side
        if side == "within":
            assert r.bias_crossing == pytest.approx(crossing, abs=TOLERANCE)
        else:
            assert np.isnan(r.bias_crossing)
    assert {"below", "above"} <= set(factors["bias_crossing_side"])
    no_flood = factors[(factors["tile_id"] == 29) & (factors["scenario"] == "RP10")]
    assert (no_flood["bias_crossing_side"] == "undefined").all()


def test_crossing_shifts_against_the_reference_follow_the_constructed_direction(comparison) -> None:
    summary = comparison.factor_summary.set_index(["variant", "scenario"])
    shifts = comparison.tile_shifts.set_index(["variant", "scenario"])
    for variant, by_rp in POOLED_CROSSING.items():
        assert summary.at[(variant, REFERENCE), "bias_crossing_shift"] == 0.0
        for rp in (10, 500):
            expected = by_rp[rp] - by_rp[REFERENCE_RP]
            down, up = ("down", "up") if expected < 0 else ("up", "down")
            key = (variant, f"RP{rp}")
            assert summary.at[key, "bias_crossing_shift"] == pytest.approx(expected, abs=1e-6)
            # Every tile's crossing moves by the pooled shift.
            assert shifts.at[key, "bias_crossing_shift_median"] == pytest.approx(expected, abs=TOLERANCE)
            assert shifts.at[key, f"bias_crossing_share_{down}"] == 1.0
            # The best CSI parameter moves one grid step the same way, or stays at a grid edge.
            assert shifts.at[key, f"best_CSI_parameter_share_{down}"] > 0
            assert shifts.at[key, f"best_CSI_parameter_share_{up}"] == 0


def test_tiles_without_the_minimum_sfincs_flood_at_one_return_period_are_not_scored(comparison) -> None:
    assert comparison.n_tiles_flooded == {"RP10": 28, "RP100": 30, "RP500": 30}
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
    pooled = pd.DataFrame({"scenario": "RP100", "variant": "eikonal_uniform", "parameter": [0.1, 0.2, 0.3], "n_tiles": 5,
                           "CSI": [0.5, 0.6, 0.55], "bias": [1.1, 0.9, 0.8]})
    boot_bias = np.array([[0.9, 0.8, 0.7]] * 3 + [[1.1, 0.9, 0.8]] * 7)  # 3 of 10 resamples cross below the grid
    row = crp.factor_summary(pooled, {("RP100", "eikonal_uniform"): boot_bias}, "RP100", {"RP100": 5}).iloc[0]
    assert row["bias_crossing"] == pytest.approx(0.15) and row["boot_share_off_grid"] == pytest.approx(0.3)
    assert np.isnan(row["bias_crossing_p5"]) and row["bias_crossing_p95"] == pytest.approx(0.15)


def test_the_same_seed_gives_the_same_bootstrap_intervals(per_tile, comparison) -> None:
    again = crp.compare_return_periods(per_tile, SCENARIOS, REFERENCE, min_flood_km2=1.0, n_boot=N_BOOT, seed=0)
    pd.testing.assert_frame_equal(again.factor_summary, comparison.factor_summary)


def test_csi_loss_is_zero_at_the_reference_and_positive_where_the_best_parameter_moves(comparison) -> None:
    s = comparison.factor_summary
    assert (s.loc[s["scenario"] == REFERENCE, "CSI_loss"] == 0).all()
    assert (s.loc[s["scenario"] != REFERENCE, "CSI_loss"] > 0).all()


def test_tile_csi_loss_is_its_best_csi_minus_its_csi_at_its_own_reference_best_parameter(per_tile, comparison) -> None:
    f = comparison.per_tile_factors
    f = f[f["scored"]].set_index(["variant", "tile_id", "scenario"])
    assert (f.xs(REFERENCE, level="scenario")["CSI_loss"] == 0).all()
    csi = per_tile.dropna(subset=["parameter"]).set_index(["scenario", "variant", "tile_id", "parameter"])["CSI"]
    for (variant, tile, scenario), r in f.drop(REFERENCE, level="scenario").iterrows():
        reference_best = f.at[(variant, tile, REFERENCE), "best_CSI_parameter"]
        assert r["CSI_loss"] == pytest.approx(r["best_CSI"] - csi[scenario, variant, tile, reference_best], abs=TOLERANCE)
        assert (r["CSI_loss"] > 0) == (r["best_CSI_parameter"] != reference_best)
    shifts = comparison.tile_shifts.set_index(["variant", "scenario"])
    loss = f.xs(("eikonal_uniform", "RP10"), level=("variant", "scenario"))["CSI_loss"]
    assert shifts.at[("eikonal_uniform", "RP10"), "CSI_loss_median"] == pytest.approx(loss.median())


def test_best_parameter_agreement_is_the_tiles_correlation_and_the_share_within_one_grid_step(comparison) -> None:
    f = comparison.per_tile_factors
    f = f[f["scored"] & (f["variant"] == "eikonal_landcover")]
    best = f.pivot(index="tile_id", columns="scenario", values="best_CSI_parameter")
    shifts = comparison.tile_shifts.set_index(["variant", "scenario"])
    for scenario in ("RP10", "RP500"):
        row = shifts.loc[("eikonal_landcover", scenario)]
        assert row["best_CSI_parameter_r"] == pytest.approx(best[scenario].corr(best[REFERENCE]))
        assert row["best_CSI_parameter_share_near"] == 1.0  # every tile moves by at most one step by construction
        assert row["best_CSI_parameter_share_none"] < 1.0
    stats = crp._agreement_stats(np.array([0.1, 0.1, np.nan]), np.array([0.1, 0.3, 0.2]), "x")
    assert np.isnan(stats["x_r"]) and stats["x_share_near"] == 0.5  # one value at the reference: no correlation


def tile_characteristics() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    table = pd.DataFrame({c: rng.uniform(0.1, 2.0, 30) for c in CHARACTERISTIC_COLUMNS}).assign(tile_id=range(30))
    table["level_rise_m"] = 0.05 * (1 + table["tile_id"])
    table["friction_shift_m_per_km"] = np.where(table["tile_id"] % 5, 0.0, 0.2)
    return table


def tile_changes(per_tile: pd.DataFrame, comparison, characteristics: pd.DataFrame) -> pd.DataFrame:
    factors = comparison.per_tile_factors
    tiles = factors.loc[factors["scored"], "tile_id"].unique()
    at_high = crp.per_tile_factors(per_tile, crp.sfincs_flood(per_tile), tiles, mechanisms.HIGH)
    return mechanisms.tile_changes(at_high, characteristics)


def test_tile_changes_compare_both_scenarios_at_the_best_rp500_parameter(per_tile, comparison) -> None:
    characteristics = tile_characteristics()
    characteristics.loc[3, "level_rise_m"] = 0.0
    changes = tile_changes(per_tile, comparison, characteristics)
    assert set(changes["tile_id"]) == set(range(28)) - {3}  # 28 and 29 not scored, 3 without a level rise
    csi = per_tile.set_index(["scenario", "variant", "tile_id", "parameter"])["CSI"]
    for r in changes.sample(10, random_state=0).itertuples():
        at_low, at_high = (csi[s, r.variant, r.tile_id] for s in ("RP10", "RP500"))
        assert at_high[r.parameter_high] == pytest.approx(at_high.max())
        assert r.CSI_change_same_parameter == pytest.approx(at_low[r.parameter_high] - at_high.max())
        assert r.CSI_gain_retuned == pytest.approx(at_low.max() - at_low[r.parameter_high])
        assert 2**r.parameter_log2_change == pytest.approx(r.parameter_high / r.parameter_low)
    assert (changes["CSI_gain_retuned"] >= 0).all()


def test_panel_groups_split_by_rank_and_by_the_sign_of_the_friction_change() -> None:
    values = pd.Series([5.0, 1.0, 1.0, 3.0, 9.0, 7.0, 2.0])
    group = mechanisms.equal_groups(values, 3)
    assert group.value_counts().max() - group.value_counts().min() <= 1 and set(group) == {0, 1, 2}
    assert values[group == 0].max() <= values[group == 1].min() and values[group == 1].max() <= values[group == 2].min()
    friction = next(p for p in mechanisms.PANELS if p.column == "friction_shift_m_per_km")
    group, labels = mechanisms.panel_groups(pd.Series([-0.1, 0.0, 0.3]), friction)
    assert [labels[g] for g in group] == ["lower", "equal", "higher"]


def test_mean_interval_holds_the_mean_and_is_nan_for_an_empty_group() -> None:
    mean, lo, hi = mechanisms.mean_interval(np.arange(20.0), n_boot=200, seed=0)
    assert mean == 9.5 and lo < mean < hi
    assert np.isnan(mechanisms.mean_interval(np.array([]), n_boot=200, seed=0)).all()


@pytest.mark.parametrize("with_characteristics", [True, False])
def test_main_writes_the_tables_and_figures_with_an_slr_scenario(tmp_path, monkeypatch, capsys,
                                                                 with_characteristics) -> None:
    root = tmp_path / "root"
    for label, rp in (*((f"RP{rp}", rp) for rp in RPS), ("RP100_SLR_1000", 500)):
        analysis = root / "rp_test" / label / "_analysis"
        analysis.mkdir(parents=True)
        per_tile_table(rp).to_csv(analysis / "variant_runs_per_tile.csv", index=False)
    if with_characteristics:
        (root / "rp_test" / "_analysis").mkdir()
        tile_characteristics().to_csv(root / "rp_test" / "_analysis" / "tile_characteristics.csv", index=False)
    paths = {"root": root.as_posix(), "processed_inputs_dir": "{root}/processed_inputs",
             "figures_root": "{root}/figures", "investigations_root": "{root}/investigations",
             "run": "{production_run}", "run_root": "{root}/{run}", "production_run": "main_production",
             "production_run_root": "{root}/{production_run}"}
    config = tmp_path / "config.yml"
    config.write_text(yaml.safe_dump({"paths": paths}))
    monkeypatch.setattr(sys, "argv", ["compare_return_periods.py", "--config", str(config),
                                      "--base-dir-name", "rp_test", "--n-boot", "50",
                                      "--slr-scenarios", "RP100_SLR_1000"])
    crp.main()
    analysis = root / "rp_test" / "_analysis"
    for name in ("rp_pooled.csv", "rp_factor_summary.csv", "rp_per_tile_factors.csv", "rp_tile_shifts.csv"):
        assert len(pd.read_csv(analysis / name)), name
    figure = root / "figures" / "sfincs_runs" / "rp_test" / "rp_factor_comparison"
    for suffix in (".png", ".pdf", ".txt"):
        assert figure.with_suffix(suffix).exists(), suffix
    caption = figure.with_suffix(".txt").read_text(encoding="utf-8").splitlines()
    summary = pd.read_csv(analysis / "rp_factor_summary.csv")
    best = summary.set_index(["variant", "scenario"])["best_CSI_parameter"]
    assert f"{best['eikonal_landcover', 'RP100']:g} at RP100," in caption[0]
    assert re.search(rf"{best['eikonal_landcover', 'RP100_SLR_1000']:g} at RP100, SLR \+1 m", caption[0])
    tiles_line = next(line for line in caption if line.startswith("(b, e) Per tile, the parameter of its highest CSI"))
    r = pd.read_csv(analysis / "rp_tile_shifts.csv").set_index(["variant", "scenario"])["best_CSI_parameter_r"]
    assert f"(b) r = {r['eikonal_landcover', 'RP10']:.2f} at RP10" in tiles_line
    loss_line = next(line for line in caption if line.startswith("(c, f) Per tile, the CSI lost"))
    factors = pd.read_csv(analysis / "rp_per_tile_factors.csv").query(
        "scored and variant == 'eikonal_landcover' and scenario == 'RP10'")
    assert f"(c) none in {(factors['CSI_loss'] <= TOLERANCE).mean():.0%} of the tiles" in loss_line
    assert set(summary["scenario"]) == {"RP10", "RP100", "RP500", "RP100_SLR_1000"}
    for name in ("rp_mechanisms", "rp_same_parameter"):
        for suffix in (".png", ".pdf", ".txt"):
            assert figure.with_name(name + suffix).exists() == with_characteristics, name + suffix
    assert (analysis / "rp_tile_changes.csv").exists() == with_characteristics
    assert ("no tile characteristics in" in capsys.readouterr().out) != with_characteristics


def test_one_cell_of_weight_one_pools_and_resamples_as_the_unweighted_comparison(per_tile, comparison) -> None:
    tiles = np.arange(30)
    sample = pd.DataFrame({"tile_id": tiles, "reason": "", "cell": "all", "sampled": True, "phase": "B",
                           "pi_sample": 1.0, "pi_phase_a": 0.5})
    weighted = crp.compare_return_periods(per_tile, SCENARIOS, REFERENCE, min_flood_km2=1.0, n_boot=N_BOOT, seed=0,
                                          sample=sample)
    pd.testing.assert_frame_equal(weighted.pooled, comparison.pooled)
    assert weighted.weighting == "draw" and comparison.weighting == ""


def test_pooled_counts_carry_the_design_weights(per_tile) -> None:
    tiles = np.arange(28)
    weights = pd.Series(np.where(tiles < 10, 3.0, 1.0), index=tiles)
    pooled = crp.pooled_table(per_tile, tiles, weights)
    for row in pooled.sample(5, random_state=0).itertuples():
        g = per_tile[(per_tile["scenario"] == row.scenario) & (per_tile["run_key"] == row.run_key)
                     & per_tile["tile_id"].isin(tiles)]
        expected = metrics_from_counts(*g[list(COUNTS)].mul(g["tile_id"].map(weights), axis=0).sum())
        assert row.CSI == pytest.approx(expected["CSI"]) and row.bias == pytest.approx(expected["bias"])


def test_the_design_bootstrap_resamples_within_each_cell() -> None:
    cells = np.array(["a"] * 3 + ["b"] * 5)
    draws = crp.design_resample_weights(cells, np.ones(8), n_boot=50, seed=1)
    assert (draws[:, :3].sum(axis=1) == 3).all() and (draws[:, 3:].sum(axis=1) == 5).all()
    weighted = crp.design_resample_weights(cells, np.array([2.0] * 3 + [1.0] * 5), n_boot=50, seed=1)
    assert np.allclose(weighted[:, :3], 2 * draws[:, :3]) and np.allclose(weighted[:, 3:], draws[:, 3:])


def test_scenario_labels_parse_and_display() -> None:
    from calibration_paths import parse_scenario, rp_test_base_name, scenario_label

    assert parse_scenario("RP100_SLR_1000") == (100, "SLR_1000") and parse_scenario("RP10") == (10, "SLR_0")
    assert scenario_label(100, "SLR_0") == "RP100" and rp_test_base_name("t", 100, "SLR_1000") == "t/RP100_SLR_1000"
    assert crp.display_label("RP100_SLR_-1000") == "RP100, SLR -1 m" and crp.display_label("RP500") == "RP500"
    with pytest.raises(ValueError):
        parse_scenario("RP100_1000")
    styles = crp.scenario_styles(["RP10", "RP100", "RP500", "RP100_SLR_1000"])
    assert styles["RP100_SLR_1000"][0] == styles["RP100"][0]  # its return period's colour
    assert len({(ls, m) for _, ls, m in styles.values()}) == 4  # its own line style and marker


def test_return_period_colour_does_not_depend_on_the_scenarios_drawn() -> None:
    from matplotlib.colors import to_rgb

    every, two, one = (crp.scenario_styles(s) for s in (
        ["RP2", "RP10", "RP25", "RP100", "RP250", "RP500", "RP1000"], ["RP10", "RP100"], ["RP100"]))
    assert every["RP100"][0] == two["RP100"][0] == one["RP100"][0] and every["RP10"][0] == two["RP10"][0]
    luminance = [np.dot(to_rgb(colour), (0.2126, 0.7152, 0.0722)) for colour, _, _ in every.values()]
    assert np.all(np.diff(luminance) < 0)  # light to dark as the return period rises
