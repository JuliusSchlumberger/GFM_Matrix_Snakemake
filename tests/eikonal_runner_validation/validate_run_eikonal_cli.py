"""Test run_eikonal_cli's dispatch of each stage of return-period and static events to the tile runner."""

import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "snakemake_workflow" / "scripts"))

import run_eikonal_cli  # noqa: E402


class _Runner:
    current: set[str] = set()  # output file names output_current calls current
    failing: set[str] = set()  # events whose stage raises

    def __init__(self, tile_id, **kwargs):
        self.calls = _Runner.calls

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def output_current(self, output_path, event, waterlevel_name, *, update):
        self.calls.append(("current?", event, waterlevel_name, update))
        return Path(output_path).name in _Runner.current

    def _ran(self, stage, event, waterlevel_name, paths, fingerprint_return_period):
        self.calls.append((stage, event, waterlevel_name, *(Path(p).relative_to(_Runner.mo).as_posix() for p in paths),
                           fingerprint_return_period))
        if event in _Runner.failing:
            raise RuntimeError(f"{event} broke")

    def solve(self, event, waterlevel_name, output_path, fingerprint_return_period=None):
        self._ran("solve", event, waterlevel_name, [output_path], fingerprint_return_period)
        return {"outcome": "solved", "diagnostics": {"n_wet": 3}, "solve_elapsed_s": 0.0}

    def update(self, event, waterlevel_name, solve_path, output_path, fingerprint_return_period=None):
        self._ran("update", event, waterlevel_name, [solve_path, output_path], fingerprint_return_period)
        return {"outcome": "unchanged"}


def _main(tmp_path, monkeypatch, stage: str, *events: str, current=(), failing=()) -> tuple[list, list]:
    config = tmp_path / "resolved_config.yml"
    config.write_text(yaml.safe_dump({
        "simulation": {"model_outputs": str(tmp_path / "mo"), "preprocessing_inputs_dir": None, "flooding": {}},
        "tile_grid": {"path": "tile_grid.gpkg"}, "tile_generation": {"ocean_code": 1}, "vertical_datum": "EGM2008",
        "boundary_conditions": {"return_periods": [2, 100]}}))
    _Runner.calls, _Runner.mo, _Runner.current, _Runner.failing = [], tmp_path / "mo", set(current), set(failing)
    timings = []
    monkeypatch.setattr(run_eikonal_cli, "TileScenarioRunner", _Runner)
    monkeypatch.setattr(run_eikonal_cli, "static_level_inputs", lambda cfg: {})
    monkeypatch.setattr(run_eikonal_cli, "storm_tide_hydrograph_path", lambda cfg: "hydrographs.nc")
    monkeypatch.setattr(run_eikonal_cli, "catalog_source_path", lambda cfg, name: f"{name}.shp")
    monkeypatch.setattr(run_eikonal_cli, "check_vertical_datum", lambda path, datum: None)
    monkeypatch.setattr(run_eikonal_cli, "log_run_timing", lambda log_dir, *a, **k: timings.append(
        (Path(log_dir).relative_to(tmp_path / "mo").as_posix(), *a[1:3], k["diagnostics"])))
    monkeypatch.setattr(sys, "argv", ["run_eikonal_cli.py", "--config", str(config), "--tile-id", "7",
                                      "--stage", stage, "--events", *events])
    run_eikonal_cli.main()
    return [c for c in _Runner.calls if c[0] != "current?"], timings


def test_the_solve_stage_writes_first_solves_and_times_only_return_period_events(tmp_path, monkeypatch, capsys) -> None:
    calls, timings = _main(tmp_path, monkeypatch, "solve", "RP100_SLR_0", "static_SLR_0")
    assert calls == [("solve", "RP100", "SLR_0", "7/results/solve/waterdepth_RP100_SLR_0.tif", "RP2"),
                     ("solve", "static", "SLR_0", "7/results/solve/static_waterdepth_SLR_0.tif", "RP2")]
    assert timings == [("run_timings", "RP100", "SLR_0", {"outcome": "solved", "n_wet": 3})]
    assert "tile 7 static_SLR_0: solved" in capsys.readouterr().out


def test_the_update_stage_takes_the_first_solve_and_writes_the_final_depth(tmp_path, monkeypatch, capsys) -> None:
    calls, timings = _main(tmp_path, monkeypatch, "update", "RP100_SLR_500", "static_SLR_500")
    assert calls == [
        ("update", "RP100", "SLR_500", "7/results/solve/waterdepth_RP100_SLR_500.tif",
         "7/results/waterdepth_RP100_SLR_500.tif", "RP2"),
        ("update", "static", "SLR_500", "7/results/solve/static_waterdepth_SLR_500.tif",
         "7/results/static_waterdepth_SLR_500.tif", "RP2")]
    assert timings == [("run_timings/update", "RP100", "SLR_500", {"outcome": "unchanged"})]
    assert "tile 7 RP100_SLR_500: unchanged" in capsys.readouterr().out


@pytest.mark.parametrize("stage", ["solve", "update"])
def test_a_current_stage_output_is_skipped_without_a_timing_record(tmp_path, monkeypatch, capsys, stage) -> None:
    calls, timings = _main(tmp_path, monkeypatch, stage, "RP100_SLR_0", current=["waterdepth_RP100_SLR_0.tif"])
    assert calls == [] and timings == []
    assert ("current?", "RP100", "SLR_0", stage == "update") in _Runner.calls
    assert "tile 7 RP100_SLR_0: current" in capsys.readouterr().out


def test_a_failed_event_fails_the_process_after_the_other_events_ran(tmp_path, monkeypatch, capsys) -> None:
    with pytest.raises(SystemExit) as failed:
        _main(tmp_path, monkeypatch, "update", "static_SLR_0", "RP100_SLR_0", failing=["static"])
    assert failed.value.code == 1
    assert [c[:2] for c in _Runner.calls if c[0] == "update"] == [("update", "static"), ("update", "RP100")]
    out, err = capsys.readouterr()
    assert "FAILED static_SLR_0: RuntimeError: static broke" in err and "static_SLR_0:" not in out
    assert "tile 7 RP100_SLR_0: unchanged" in out


def test_the_stage_is_required(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["run_eikonal_cli.py", "--config", "c.yml", "--tile-id", "7",
                                      "--events", "RP100_SLR_0"])
    with pytest.raises(SystemExit) as refused:
        run_eikonal_cli.main()
    assert refused.value.code == 2
