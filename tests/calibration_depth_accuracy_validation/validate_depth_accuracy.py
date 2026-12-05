"""The depth-accuracy figures of the calibration: depth error per swept run, SLR confidence."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))
from plot_depth_accuracy import plot, plot_slr_confidence, selected_label, slr_confidence_table  # noqa: E402

RATES = (0.05, 0.1, 0.2)
RUNS = {"eikonal_uniform_cap": "eikonal_uniform_cap_rate0.1", "bathtub_connected": "bathtub_connected"}
SWEPT_VARIANTS = ("straight_line", "straight_line_cap", "eikonal_uniform", "eikonal_uniform_cap", "eikonal_landcover",
                  "eikonal_landcover_cap")


def _tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    depth = pd.DataFrame([{"run_key": f"eikonal_uniform_cap_rate{r:g}", "variant": "eikonal_uniform_cap",
                           "parameter": r, "n_tiles": 3, "MAE_m": 0.1 + r, "RMSE_m": 0.2 + r,
                           "MAE_m_pop": 0.12 + r, "RMSE_m_pop": 0.25 + r} for r in RATES]
                         + [{"run_key": "bathtub_connected", "variant": "bathtub_connected", "parameter": np.nan,
                             "n_tiles": 3, "MAE_m": 0.5, "RMSE_m": 0.9, "MAE_m_pop": 0.6, "RMSE_m_pop": 1.0}])
    pooled = depth[["run_key", "variant", "parameter"]].assign(CSI=[0.6, 0.7, 0.65, 0.4], CSI_pop=[0.5, 0.6, 0.55, 0.3])
    per_tile = pd.DataFrame({"tile_id": [1, 2, 3] * 2, "run_key": [RUNS["eikonal_uniform_cap"]] * 3
                             + [RUNS["bathtub_connected"]] * 3, "RMSE_m": [0.2, 0.3, 0.5, 0.7, 0.9, np.nan]})
    return depth, pooled, per_tile


def test_depth_accuracy_figure_renders_the_depth_errors_and_csi_per_run(tmp_path) -> None:
    depth, pooled, _ = _tables()
    selection = {"variants": {"eikonal_uniform_cap": {"run_key": RUNS["eikonal_uniform_cap"], "parameter": 0.1}}}
    plot(depth, pooled, selection, tmp_path / "depth_accuracy_by_run.png")
    caption = (tmp_path / "depth_accuracy_by_run.txt").read_text()
    assert (tmp_path / "depth_accuracy_by_run.png").exists() and "RMSE" in caption and "MAE" in caption


@pytest.mark.filterwarnings("error:constrained_layout not applied")
def test_depth_accuracy_figure_fits_all_six_swept_variants_without_collapsing_the_axes(tmp_path) -> None:
    # The column headers are wider than their columns, so constrained layout widens the gaps to fit them;
    # longer headers or more columns collapse the axes to zero width.
    depth = pd.DataFrame([{"run_key": f"{v}_{r:g}", "variant": v, "parameter": r, "n_tiles": 3, "MAE_m": 0.1 + r,
                           "RMSE_m": 0.2 + r, "MAE_m_pop": 0.12 + r, "RMSE_m_pop": 0.25 + r}
                          for v in SWEPT_VARIANTS for r in RATES])
    pooled = depth[["run_key", "variant", "parameter"]].assign(CSI=0.6, CSI_pop=0.5)
    plot(depth, pooled, {}, tmp_path / "depth_accuracy_by_run.png")
    assert (tmp_path / "depth_accuracy_by_run.png").exists()


def test_slr_confidence_rises_with_the_increment_and_falls_with_the_rmse(tmp_path) -> None:
    depth, _, per_tile = _tables()
    table = slr_confidence_table(depth, per_tile, RUNS)
    pooled = table[table["sigma_source"] == "pooled"].set_index(["variant", "increment_m"])["confidence_pct"]
    for variant in RUNS:
        assert (np.diff(pooled.loc[variant].to_numpy()) > 0).all()
    assert (pooled.loc["eikonal_uniform_cap"] > pooled.loc["bathtub_connected"]).all()  # RMSE 0.3 m vs 0.9 m
    spread = table[(table["variant"] == "eikonal_uniform_cap") & (table["increment_m"] == 1.0)].set_index("sigma_source")
    assert spread.at["tile_p5", "sigma_model_m"] < spread.at["tile_p95", "sigma_model_m"]
    labels = {v: selected_label(v, {"parameter": 0.1 if "uniform" in v else None}) for v in RUNS}
    plot_slr_confidence(table, RUNS, labels, tmp_path / "slr_confidence.png")
    assert (tmp_path / "slr_confidence.png").exists() and (tmp_path / "slr_confidence.txt").exists()
