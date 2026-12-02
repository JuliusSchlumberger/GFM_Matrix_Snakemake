"""Channel-test driver: inputs stay under the data root, outputs go elsewhere; both SFINCS launch forms."""

import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))

from run_channel_test import local_config, sfincs_command  # noqa: E402


def test_inputs_expand_onto_the_data_root_and_outputs_onto_out(tmp_path: Path) -> None:
    cfg = {"paths": {"root": "/data", "processed_inputs_dir": "{root}/processed_inputs", "code_root": "/code"},
           "boundary_conditions": {"waterlevel_nc_dir": "{processed_inputs_dir}/WL_scenarios",
                                   "nc_filename_template": "wl_{return_period}_{waterlevel_name}.nc"},
           "inputs": ["{root}/inputs/a.tif"]}
    config_path = tmp_path / "config.yml"
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out = local_config(config_path, tmp_path / "out")
    assert out["paths"]["root"] == str(tmp_path / "out")
    assert out["paths"]["processed_inputs_dir"] == "/data/processed_inputs"
    assert out["boundary_conditions"]["waterlevel_nc_dir"] == "/data/processed_inputs/WL_scenarios"
    assert out["boundary_conditions"]["nc_filename_template"] == "wl_{return_period}_{waterlevel_name}.nc"
    assert out["inputs"] == ["/data/inputs/a.tif"]


def test_sfincs_runs_as_executable_or_in_the_container_bound_to_its_model_dir() -> None:
    model = Path("/scratch/sfincs_159_control_1")
    assert sfincs_command(Path("/opt/sfincs"), None, None, model) == [str(Path("/opt/sfincs"))]
    assert sfincs_command(None, "apptainer", "/img/sfincs.sif", model) == [
        "apptainer", "exec", "-B", f"{model}:/mnt/data", "/img/sfincs.sif", "sfincs"]
