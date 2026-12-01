"""Test the solver-convergence figure and the round-cap comparison on synthetic runs."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))
from compute_round_cap_effect import depth_changes, pooled_effect  # noqa: E402
from plot_solver_convergence import (  # noqa: E402
    VARIANTS, capped_share, last_round_changes, plot_convergence, plot_effect,
)


def _solver() -> pd.DataFrame:
    # Of 10 tiles per run: one stopped in its first solve only, one in its final solve.
    states = ["True True"] * 8 + ["False True", "True False"]
    rows = []
    for variant, tag in zip(VARIANTS, ("rate", "fsf")):
        for parameter in (0.1, 0.3):
            for tile, state in enumerate(states):
                rows.append({"tile_id": tile, "variant": variant, "parameter": parameter,
                             "run_key": f"{variant}_{tag}{parameter:g}", "outer_iterations_used": 2,
                             "outer_converged": True, "inner_converged_per_outer": state,
                             "inner_rounds_per_outer": "80 5" if state.startswith("F") else "9 80",
                             "all_inner_converged": "False" not in state,
                             "max_inner_rounds": 80 if "False" in state else 12})
    return pd.DataFrame(rows)


def test_capped_share_tells_final_from_earlier_solves() -> None:
    share = capped_share(_solver())
    assert np.allclose(share["any_capped"], 20.0) and np.allclose(share["final_capped"], 10.0)


RUNS = {"eikonal_uniform_cap": "eikonal_uniform_cap_rate0.1", "eikonal_landcover_cap": "eikonal_landcover_cap_fsf0.3"}


def _at_cap() -> pd.DataFrame:
    s = _solver()
    s = s[s["run_key"].isin(RUNS.values()) & ~s["all_inner_converged"]]
    return s[["tile_id", "run_key", "inner_rounds_per_outer"]].assign(
        last_round_n_cells=[0, 500] * 2, last_round_n_land_cells=[0, 20] * 2,
        last_round_depth_change_sum_m=[0.0, 80.0] * 2, last_round_depth_change_max_m=[0.0, 1.5] * 2)


def test_last_round_panels_take_only_repeats_with_the_tables_rounds(tmp_path: Path) -> None:
    solver, at_cap = _solver(), _at_cap()
    assert last_round_changes(solver, None, RUNS).empty
    at_cap.loc[at_cap.index[0], "inner_rounds_per_outer"] = "7 7"
    assert len(last_round_changes(solver, at_cap, RUNS)) == len(at_cap) - 1
    last_round = last_round_changes(solver, _at_cap(), RUNS)
    plot_convergence(solver, RUNS, dict.fromkeys(VARIANTS, 80), 10, tmp_path / "conv.png", 0.03, last_round)
    text = (tmp_path / "conv.txt").read_text(encoding="utf-8")
    assert "2 of 2 stopped tiles, 500 cells (20 land), summed depth change 80.0 m (0.16 m per changing cell)" in text


def test_convergence_figure_renders_without_last_round_changes(tmp_path: Path) -> None:
    plot_convergence(_solver(), RUNS, dict.fromkeys(VARIANTS, 80), 10, tmp_path / "conv.png", 0.03,
                     last_round_changes(_solver(), None, RUNS))
    assert (tmp_path / "conv.png").exists()
    assert "every tile within 2 of at most 10" in (tmp_path / "conv.txt").read_text(encoding="utf-8")


def test_pooled_csi_changes_only_by_the_resolved_tiles(tmp_path: Path) -> None:
    key = "eikonal_uniform_cap_rate0.1"
    per_tile = pd.DataFrame({"tile_id": [1, 2], "run_key": key, "matched_km2": [8.0, 80.0],
                             "model_only_km2": [1.0, 10.0], "sfincs_only_km2": [1.0, 10.0]})
    effect = pd.DataFrame({"tile_id": [1], "variant": "eikonal_uniform_cap", "run_key": key, "round_cap": 1000,
                           "converged": True, "max_rounds_used": 120, "flooded_km2_before": 9.0,
                           "flooded_change_km2": 1.0, "CSI_before": 0.8, "CSI_after": 0.9,
                           "matched_km2_before": 8.0, "matched_km2_after": 9.0, "model_only_km2_before": 1.0,
                           "model_only_km2_after": 1.0, "sfincs_only_km2_before": 1.0, "sfincs_only_km2_after": 0.0})
    pooled = pooled_effect(per_tile, effect)
    assert np.isclose(pooled["CSI_before"].iloc[0], 88 / 110) and np.isclose(pooled["CSI_after"].iloc[0], 89 / 110)
    plot_effect(effect, pooled, tmp_path / "effect.png")
    assert (tmp_path / "effect.txt").exists()


def test_depth_change_of_a_newly_wet_cell_counts_only_in_the_either_wet_maximum() -> None:
    before, after = np.array([1.0, np.nan, 0.0]), np.array([1.1, 2.0, 0.0])
    d = depth_changes(before, after)
    assert np.isclose(d["max_depth_change_m"], 2.0) and np.isclose(d["max_depth_change_both_wet_m"], 0.1)
