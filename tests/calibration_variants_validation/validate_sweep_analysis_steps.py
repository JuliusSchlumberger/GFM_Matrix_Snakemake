"""A failed step of run_calibration_sweep_analysis.py skips only the steps that read its output."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sfincs_tiles"))
import run_calibration_sweep_analysis as analysis  # noqa: E402

BEST = "eikonal_landcover_cap_fsf0.25"
EVERY_STEP = ["compute_variant_metrics.py", "plot_depth_accuracy.py", "collect_solver_diagnostics.py",
              "plot_worst_tiles_panel.py", "plot_validation_results.py", "compute_tile_drivers.py",
              "plot_tile_plausibility.py", "forcing figures"]


def _drive(monkeypatch, tmp_path, failing: set[str], panel_writes_selection: bool = True) -> tuple[list[str], int]:
    root, figures = tmp_path / "root", tmp_path / "figures"
    analysis_dir = root / analysis.BASE_DIR_NAME / analysis.ANALYSIS_DIR
    analysis_dir.mkdir(parents=True)
    (analysis_dir / analysis.DEPTH_ACCURACY_NAME).write_text("run_key\n")
    selection = figures / analysis.FIGURES_DIR / analysis.BASE_DIR_NAME / f"worst_tiles_selection_{BEST}.csv"
    selection.parent.mkdir(parents=True)
    selection.write_text("tile_id\n")  # a previous analysis's selection
    os.utime(selection, ns=(10**18, 10**18))
    calls: list[str] = []

    def fake_run(cmd: list[str]) -> bool:
        script = Path(cmd[1]).name
        calls.append(script)
        if script == "plot_worst_tiles_panel.py" and panel_writes_selection:
            os.utime(selection, ns=(2 * 10**18, 2 * 10**18))
        return script not in failing

    def fake_forcing_checks(*_args) -> bool:
        calls.append("forcing figures")
        return "forcing figures" not in failing

    monkeypatch.setattr(analysis, "_run", fake_run)
    monkeypatch.setattr(analysis, "_forcing_checks", fake_forcing_checks)
    monkeypatch.setattr(analysis, "_best_run", lambda *_: BEST)
    monkeypatch.setattr(analysis, "read_root", lambda _: root)
    monkeypatch.setattr(analysis, "read_figures_root", lambda _: figures)
    monkeypatch.setattr(sys, "argv", ["run_calibration_sweep_analysis.py", "--config", "config.yml"])
    try:
        analysis.main()
    except SystemExit as exc:
        return calls, exc.code
    return calls, 0


def test_clean_run_runs_every_step_in_order(monkeypatch, tmp_path) -> None:
    assert _drive(monkeypatch, tmp_path, set()) == (EVERY_STEP, 0)


def test_failed_panel_still_runs_every_other_step_and_exits_1(monkeypatch, tmp_path) -> None:
    assert _drive(monkeypatch, tmp_path, {"plot_worst_tiles_panel.py"}) == (EVERY_STEP, 1)


def test_forcing_figures_skip_a_stale_worst_tile_selection(monkeypatch, tmp_path) -> None:
    calls, code = _drive(monkeypatch, tmp_path, {"plot_worst_tiles_panel.py"}, panel_writes_selection=False)
    assert calls == EVERY_STEP[:-1] and code == 1


def test_failed_metrics_skips_every_step_that_reads_its_tables(monkeypatch, tmp_path) -> None:
    calls, code = _drive(monkeypatch, tmp_path, {"compute_variant_metrics.py"})
    assert calls == ["compute_variant_metrics.py", "collect_solver_diagnostics.py", "compute_tile_drivers.py"]
    assert code == 1


@pytest.mark.parametrize("failing", ["collect_solver_diagnostics.py", "compute_tile_drivers.py"])
def test_plausibility_needs_solver_diagnostics_and_drivers(monkeypatch, tmp_path, failing) -> None:
    calls, code = _drive(monkeypatch, tmp_path, {failing})
    assert calls == [s for s in EVERY_STEP if s != "plot_tile_plausibility.py"] and code == 1


def test_failed_forcing_figures_exit_1(monkeypatch, tmp_path) -> None:
    assert _drive(monkeypatch, tmp_path, {"forcing figures"}) == (EVERY_STEP, 1)
