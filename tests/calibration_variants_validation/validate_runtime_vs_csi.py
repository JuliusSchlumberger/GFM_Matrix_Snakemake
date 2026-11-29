"""Runtime-versus-CSI figure of the SFINCS calibration (plot_runtime_vs_csi.py)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sfincs_tiles"))
from plot_runtime_vs_csi import SFINCS, caption, plot, runtime_csi_table  # noqa: E402

SELECTION = {"select_group": "all", "variants": {
    "bathtub": {"run_key": "bathtub"}, "eikonal_uniform_cap": {"run_key": "eikonal_uniform_cap_rate0.125"}}}


def _tables(n_tiles: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(1)
    per_tile, solver = [], []
    for tile in range(n_tiles):
        for key, csi, runtime in (("bathtub", 0.4, 2.0), ("eikonal_uniform_cap_rate0.125", 0.8, 5.0),
                                  ("eikonal_uniform_cap_rate0.3", 0.5, 4.0)):
            per_tile.append({"tile_id": tile, "group": "validation", "run_key": key,
                             "CSI": csi, "matched_km2": csi * (tile + 1), "model_only_km2": (1 - csi) * (tile + 1),
                             "sfincs_only_km2": 0.0})
            solver.append({"tile_id": tile, "run_key": key, "runtime_s": runtime * rng.uniform(0.5, 1.5),
                           "sfincs_s": np.nan if tile == 0 else 600.0})
    return pd.DataFrame(per_tile), pd.DataFrame(solver)


def test_table_has_selected_runs_and_sfincs_on_shared_tiles() -> None:
    table = runtime_csi_table(*_tables(), SELECTION).set_index("variant")
    assert sorted(table.index) == ["bathtub", "eikonal_uniform_cap", SFINCS]
    assert (table.n_tiles == 29).all()  # tile 0 has no SFINCS run time
    assert table.loc[SFINCS, ["csi_pooled", "csi_ci_lo", "csi_ci_hi"]].tolist() == [1.0, 1.0, 1.0]
    assert (table.csi_ci_lo <= table.csi_pooled + 1e-9).all() and (table.csi_pooled <= table.csi_ci_hi + 1e-9).all()
    assert (table.runtime_ci_lo_s <= table.runtime_mean_s).all()
    assert table.loc[SFINCS, "runtime_mean_s"] > table.loc["eikonal_uniform_cap", "runtime_mean_s"]


def test_pooled_csi_weighs_tiles_by_flooded_area() -> None:
    per_tile, solver = _tables()
    big = (per_tile.run_key == "bathtub") & (per_tile.tile_id == 5)
    per_tile.loc[big, ["CSI", "matched_km2", "model_only_km2"]] = [0.0, 0.0, 1e6]
    row = runtime_csi_table(per_tile, solver, SELECTION).set_index("variant").loc["bathtub"]
    assert row.csi_pooled < 0.01 and row.csi_tile_median == 0.4


def test_plot_writes_png_and_pdf(tmp_path) -> None:
    table = runtime_csi_table(*_tables(), SELECTION)
    plot(table, tmp_path / "runtime_vs_csi.png")
    assert (tmp_path / "runtime_vs_csi.png").stat().st_size > 0 and (tmp_path / "runtime_vs_csi.pdf").exists()
    assert caption(table, "all")[0].startswith("Eikonal, uniform rate + volume cap")
