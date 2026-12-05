"""Test run_eikonal_cli's dispatch of return-period and static events to the tile runner."""

import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "snakemake_workflow" / "scripts"))

import run_eikonal_cli  # noqa: E402


class _Runner:
    def __init__(self, tile_id, **kwargs):
        self.calls = _Runner.calls

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def output_current(self, output_path, return_period, waterlevel_name):
        return False

    def run(self, return_period, waterlevel_name, output_path):
        self.calls.append(("run", return_period, waterlevel_name, Path(output_path).name))
        return {"outcome": "solved", "diagnostics": {}, "solve_elapsed_s": 0.0}

    def run_static(self, waterlevel_name, output_path, fingerprint_return_period):
        self.calls.append(("static", fingerprint_return_period, waterlevel_name, Path(output_path).name))
        return {"outcome": "solved", "n_static_wet_cells": 1}


def test_a_static_event_writes_the_static_flood_with_no_timing_record(tmp_path, monkeypatch, capsys) -> None:
    config = tmp_path / "resolved_config.yml"
    config.write_text(yaml.safe_dump({
        "simulation": {"model_outputs": str(tmp_path / "mo"), "preprocessing_inputs_dir": None, "flooding": {}},
        "tile_grid": {"path": "tile_grid.gpkg"}, "tile_generation": {"ocean_code": 1}, "vertical_datum": "EGM2008",
        "boundary_conditions": {"return_periods": [2, 100]}}))
    _Runner.calls = []
    timings = []
    monkeypatch.setattr(run_eikonal_cli, "TileScenarioRunner", _Runner)
    monkeypatch.setattr(run_eikonal_cli, "static_level_inputs", lambda cfg: {})
    monkeypatch.setattr(run_eikonal_cli, "storm_tide_hydrograph_path", lambda cfg: "hydrographs.nc")
    monkeypatch.setattr(run_eikonal_cli, "check_vertical_datum", lambda path, datum: None)
    monkeypatch.setattr(run_eikonal_cli, "log_run_timing", lambda *a, **k: timings.append(a[2:4]))
    monkeypatch.setattr(sys, "argv", ["run_eikonal_cli.py", "--config", str(config), "--tile-id", "7",
                                      "--events", "RP100_SLR_0", "static_SLR_0"])
    run_eikonal_cli.main()
    assert _Runner.calls == [("run", "RP100", "SLR_0", "waterdepth_RP100_SLR_0.tif"),
                             ("static", "RP2", "SLR_0", "static_waterdepth_SLR_0.tif")]
    assert timings == [("RP100", "SLR_0")]
    assert "tile 7 static_SLR_0: solved" in capsys.readouterr().out
