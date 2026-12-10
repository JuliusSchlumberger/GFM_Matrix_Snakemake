"""Data locations of the SFINCS instability study, read from the config when called.

`<study>` in the scripts' usage lines is `study_dir()`: <paths.investigations_root>/sfincs_instability.
"""

import sys
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "sfincs_tiles")]
import yaml  # noqa: E402
from calibration_paths import (RP_TEST_DIR_NAME, calibration_return_period,  # noqa: E402
                               calibration_waterlevel_name, scenario_label)
from config_utils import load_config  # noqa: E402

CONFIG = REPO / "snakemake_workflow" / "config" / "config.yml"
RP_TEST_SCENARIOS = ("RP10", "RP100", "RP500")
SCAN_DIR_NAME = "rp_test_scan"
LOCAL_RUNS_DIR_NAME = "local_runs"


# Pool workers call these helpers per task: read each config once per process.
@lru_cache(maxsize=None)
def _config(config_path: str) -> dict:
    return load_config(config_path)


def study_dir(config_path: str | Path = CONFIG) -> Path:
    """Return the study's data folder, <paths.investigations_root>/sfincs_instability."""
    return Path(_config(str(config_path))["paths"]["investigations_root"]) / "sfincs_instability"


def data_root(config_path: str | Path = CONFIG) -> str:
    """Return paths.root as this machine's config sets it."""
    return _config(str(config_path))["paths"]["root"]


def rp_test_dir(config_path: str | Path = CONFIG) -> Path:
    """Return the return-period test's folder, <paths.root>/sfincs_rp_test."""
    return Path(data_root(config_path)) / RP_TEST_DIR_NAME


def run_dirs(config_path: str | Path = CONFIG, base_dir_name: str | None = None) -> dict[str, Path]:
    """Return the folder of each scenario's tile folders, keyed by scenario label (e.g. RP100).

    Without `base_dir_name`: the return-period test's three scenarios. With it: the calibration run
    <paths.root>/<base_dir_name> at the scenario its resolved_config.yml names.
    """
    if base_dir_name is None:
        return {s: rp_test_dir(config_path) / s for s in RP_TEST_SCENARIOS}
    run_dir = Path(data_root(config_path)) / base_dir_name
    resolved = yaml.safe_load((run_dir / "resolved_config.yml").read_text(encoding="utf-8"))
    return {scenario_label(calibration_return_period(resolved), calibration_waterlevel_name(resolved)): run_dir}


def tile_model_dir(run_dir: Path, tile_id: int | str) -> Path:
    return run_dir / str(tile_id) / "sfincs_model"


def model_dir(rp_test: Path, scenario: str, tile_id: int | str) -> Path:
    return tile_model_dir(rp_test / scenario, tile_id)


def parse_run(label: str) -> tuple[str, str]:
    """Split a run label such as ``RP100/839`` into scenario and tile id."""
    scenario, tile = label.split("/")
    return scenario, tile
