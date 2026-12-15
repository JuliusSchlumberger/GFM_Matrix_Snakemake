"""The calibration's per-run solver table (collect_solver_diagnostics.py)."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sfincs_tiles"))
from collect_solver_diagnostics import sfincs_timing, solver_rows, summarize  # noqa: E402

EIKONAL = {"variant": "eikonal_landcover", "parameter": 0.35, "solve_s": 12.3, "runtime_s": 13.0,
           "solver": {"n_wet_cells": 1234}}
BATHTUB = {"variant": "bathtub", "parameter": None, "solve_s": 0.4, "runtime_s": 0.6,
           "solver": {"model": "bathtub"}}


def test_eikonal_run_reports_wet_cells_and_solve_time() -> None:
    rows = {r["run_key"]: r for r in solver_rows("17", {"eik": EIKONAL, "bt": BATHTUB})}
    assert (rows["eik"]["n_wet_cells"], rows["eik"]["solve_s"]) == (1234, 12.3)
    assert rows["bt"]["n_wet_cells"] is None and rows["bt"]["solve_s"] == 0.4


def test_sfincs_timing_reads_the_log_summary(tmp_path) -> None:
    log = tmp_path / "sfincs.log"
    log.write_text(" Total time             :    423.643\n Total simulation time  :    422.886\n"
                   " Time in momentum       :    220.864 ( 52.2%)\n Average time step (s)  :      5.920\n"
                   " ---- Using 4 of 8 available threads ----\n")
    assert sfincs_timing(log) == {"sfincs_simulation_s": 422.886, "sfincs_mean_dt_s": 5.92, "sfincs_threads": 4}
    assert sfincs_timing(tmp_path / "missing.log") == {"sfincs_simulation_s": None, "sfincs_mean_dt_s": None,
                                                       "sfincs_threads": None}


def test_summary_has_one_row_per_variant_with_sfincs_as_its_own() -> None:
    slow = {**EIKONAL, "solve_s": 30.0}
    table = pd.DataFrame([{**r, "sfincs_simulation_s": 400.0} for r in solver_rows("1", {"a": EIKONAL, "b": BATHTUB})]
                         + [{**r, "sfincs_simulation_s": None} for r in solver_rows("2", {"a": slow})])
    summary = summarize(table).set_index("variant")
    assert sorted(summary.index) == ["bathtub", "eikonal_landcover", "sfincs"]
    eik = summary.loc["eikonal_landcover"]
    assert (eik["n_runs"], eik["solve_s_max"]) == (2, 30.0)
    assert summary.loc["bathtub", "n_runs"] == 1
    assert (summary.loc["sfincs", "n_runs"], summary.loc["sfincs", "solve_s_median"]) == (1, 400.0)  # tile 2: no log
