"""run_analysis.py runs the steps its analysis.* switches and flags select, and names why it skips one."""

import argparse
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "analysis"))
import run_analysis  # noqa: E402

ALL_ON = {step.switch: True for step in run_analysis._STEPS}
CONFIG, EXPOSURE_DIR, OUT_DIR = Path("config.yml"), Path("exposure"), Path("figures")


def _args(**flags) -> argparse.Namespace:
    off = dict(only_exposure=False, only_plots=False, skip_exposure=False, skip_flood_totals=False,
               skip_world_maps=False)
    return argparse.Namespace(**{**off, **flags})


def _step(key: str) -> run_analysis.Step:
    return next(step for step in run_analysis._STEPS if step.key == key)


def test_only_plots_skips_every_compute_step() -> None:
    reasons = run_analysis.skip_reasons(ALL_ON, _args(only_plots=True))
    assert reasons == {"exposure": "--only-plots", "flood_totals": "--only-plots"}


def test_only_exposure_skips_the_plot_steps_and_keeps_the_compute_switches() -> None:
    reasons = run_analysis.skip_reasons({**ALL_ON, "compute_flood_totals": False}, _args(only_exposure=True))
    plots = {step.key for step in run_analysis._STEPS if step.kind == "plot"}
    assert set(reasons) == plots | {"flood_totals"}
    assert reasons["flood_totals"] == "analysis.compute_flood_totals = false"


def test_a_skip_names_both_the_switch_and_the_flag() -> None:
    reasons = run_analysis.skip_reasons({**ALL_ON, "plot_world_maps": False}, _args(skip_world_maps=True))
    assert reasons == {"world_maps": "analysis.plot_world_maps = false, --skip-world-maps"}


def test_nothing_is_skipped_with_every_switch_on_and_no_flag() -> None:
    assert run_analysis.skip_reasons(ALL_ON, _args()) == {}


def test_every_switch_is_in_config_and_every_script_exists() -> None:
    config = yaml.safe_load((REPO / "snakemake_workflow" / "config" / "config.yml").read_text(encoding="utf-8"))
    assert set(ALL_ON) <= set(config["analysis"])
    scripts = {script for step in run_analysis._STEPS for script, _ in step.runs}
    assert all((run_analysis.SCRIPTS_DIR / script).is_file() for script in scripts)


def test_compute_steps_write_to_the_exposure_dir_and_plot_steps_read_it() -> None:
    compute_io = {"exposure": ["--out-dir", str(EXPOSURE_DIR)], "flood_totals": ["--exposure-dir", str(EXPOSURE_DIR)]}
    for step in run_analysis._STEPS:
        if len(step.runs) > 1:
            continue
        [command] = run_analysis.step_commands(step, CONFIG, EXPOSURE_DIR, OUT_DIR)
        io = compute_io[step.key] if step.kind == "compute" else ["--exposure-dir", str(EXPOSURE_DIR),
                                                                    "--out-dir", str(OUT_DIR)]
        assert command[2:] == ["--config", str(CONFIG), *io], step.key


def test_custom_pathways_plot_reads_the_tables_of_both_ssp_runs() -> None:
    ssp2, ssp5, plot = run_analysis.step_commands(_step("custom_pathways"), CONFIG, EXPOSURE_DIR, OUT_DIR)
    for command, ssp in ((ssp2, "SSP2"), (ssp5, "SSP5")):
        assert command[command.index("--ssp") + 1] == ssp
        # compute_custom_pathways.py writes <out-dir>/custom_pathways_<ssp>.csv
        table = Path(command[command.index("--out-dir") + 1]) / f"custom_pathways_{ssp}.csv"
        assert Path(plot[plot.index(f"--csv-{ssp.lower()}") + 1]) == table
