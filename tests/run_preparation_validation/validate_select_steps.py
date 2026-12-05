"""run_preparation takes its default steps from preparation.*, one switch per step."""

import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "preparation"))
import run_preparation  # noqa: E402

_OPT_IN_STEPS = {"sync_gtsm", "ea_coastal_dtm", "sf_bay_usgs10m_dem", "scotland_lidar_dem", "wales_resample_2m_dem"}


def _all_on() -> dict[str, bool]:
    return {name: True for name in run_preparation.ALL_STEPS}


def test_config_yml_switches_on_every_step_but_the_opt_in_ones() -> None:
    with open(REPO / "snakemake_workflow" / "config" / "config.yml", encoding="utf-8") as f:
        switches = yaml.safe_load(f)["preparation"]
    assert run_preparation.select_steps([], switches) == set(run_preparation.ALL_STEPS) - _OPT_IN_STEPS


def test_named_steps_run_whatever_the_switches_say() -> None:
    assert run_preparation.select_steps(["sync_gtsm"], {}) == {"sync_gtsm"}


def test_a_misspelt_switch_raises() -> None:
    with pytest.raises(ValueError, match=r"unknown: \['fix_ocean_masks'\]"):
        run_preparation.select_steps([], {**_all_on(), "fix_ocean_masks": False})


def test_a_missing_switch_raises_instead_of_running_its_step() -> None:
    switches = _all_on()
    del switches["fix_ocean_mask"]
    with pytest.raises(ValueError, match=r"missing: \['fix_ocean_mask'\]"):
        run_preparation.select_steps([], switches)
