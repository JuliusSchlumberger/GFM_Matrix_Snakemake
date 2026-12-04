"""run_analysis.py runs the steps its analysis.* switches and flags select, and names why it skips one."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))
import run_analysis  # noqa: E402

ALL_ON = {switch: True for _key, switch, *_ in run_analysis._STEPS}


def _args(**flags) -> argparse.Namespace:
    off = dict(only_exposure=False, only_plots=False, skip_exposure=False, skip_flood_totals=False,
               skip_world_maps=False)
    return argparse.Namespace(**{**off, **flags})


def test_only_plots_skips_every_compute_step() -> None:
    reasons = run_analysis.skip_reasons(ALL_ON, _args(only_plots=True))
    assert reasons == {"exposure": "--only-plots", "flood_totals": "--only-plots"}


def test_only_exposure_skips_the_plot_steps_and_keeps_the_compute_switches() -> None:
    reasons = run_analysis.skip_reasons({**ALL_ON, "compute_flood_totals": False}, _args(only_exposure=True))
    plots = {key for key, _switch, _script, kind, *_ in run_analysis._STEPS if kind == "plot"}
    assert set(reasons) == plots | {"flood_totals"}
    assert reasons["flood_totals"] == "analysis.compute_flood_totals = false"


def test_a_skip_names_both_the_switch_and_the_flag() -> None:
    reasons = run_analysis.skip_reasons({**ALL_ON, "plot_world_maps": False}, _args(skip_world_maps=True))
    assert reasons == {"world_maps": "analysis.plot_world_maps = false, --skip-world-maps"}


def test_nothing_is_skipped_with_every_switch_on_and_no_flag() -> None:
    assert run_analysis.skip_reasons(ALL_ON, _args()) == {}
