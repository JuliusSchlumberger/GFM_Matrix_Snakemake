"""Check that the ember window crops the growth matrix to its SLR and growth bounds."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from analysis_figures import load_growth_matrix_csv  # noqa: E402
from exposure_analysis import apply_growth_rates_to_eai, interpolate_eai_linear  # noqa: E402

LEVELS_MM = [-1000.0, 0.0, 500.0, 1000.0, 1500.0, 2000.0, 2500.0]


def _write_matrix(path: Path, slr_interp: dict) -> None:
    eai = pd.DataFrame([np.arange(1.0, len(LEVELS_MM) + 1)], index=pd.Index(["NLD"], name="ISO"),
                       columns=[f"SLR_{int(mm)}" for mm in LEVELS_MM])
    axis = np.linspace(slr_interp["min_mm"], slr_interp["max_mm"], slr_interp["n_points"])
    dense = interpolate_eai_linear(eai, LEVELS_MM, axis)
    apply_growth_rates_to_eai(dense, np.array([-0.5, 0.0, 0.5])).to_csv(path)


def test_configured_axis_covers_every_modelled_level() -> None:
    cfg = yaml.safe_load((REPO / "snakemake_workflow" / "config" / "config.yml").read_text())
    si = cfg["visualization"]["slr_interp"]
    axis = np.linspace(si["min_mm"], si["max_mm"], si["n_points"])
    levels = [float(n.split("_")[1]) for n in cfg["boundary_conditions"]["waterlevel_names"]]
    assert axis[0] <= min(levels) and axis[-1] >= max(levels)
    assert all(np.isclose(axis, level).any() for level in levels)


def test_window_drops_levels_below_slr_min_and_above_slr_max(tmp_path) -> None:
    path = tmp_path / "exposure_baseline_growth_matrix.csv"
    _write_matrix(path, {"min_mm": -1000, "max_mm": 2500, "n_points": 176})
    window = {"slr_min_mm": 0, "slr_max_mm": 1500, "growth_min": -0.5, "growth_max": 0.5}
    _, slr_mm, growth = load_growth_matrix_csv(path, window=window)
    assert slr_mm[0] == 0.0 and slr_mm[-1] == 1500.0
    assert len(slr_mm) == 76
    assert growth == [-0.5, 0.0, 0.5]


def test_unwindowed_matrix_keeps_the_negative_levels(tmp_path) -> None:
    path = tmp_path / "exposure_baseline_growth_matrix.csv"
    _write_matrix(path, {"min_mm": -1000, "max_mm": 2500, "n_points": 176})
    df, slr_mm, _ = load_growth_matrix_csv(path)
    assert slr_mm[0] == -1000.0 and slr_mm[-1] == 2500.0
    at_zero_growth = df.xs(0.0, axis=1, level="growth_frac").loc["NLD"]
    assert at_zero_growth[-1000.0] < at_zero_growth[0.0]
