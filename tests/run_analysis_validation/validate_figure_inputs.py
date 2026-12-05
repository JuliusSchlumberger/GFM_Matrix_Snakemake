"""Analysis figures stop with the missing inputs named instead of leaving a map or overlay out."""

import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]


def _config(tmp_path: Path) -> Path:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    shutil.copy(REPO / "snakemake_workflow" / "config" / "config.yml", config_dir / "config.yml")
    (config_dir / "config_local.yml").write_text(yaml.safe_dump({"paths": {"root": (tmp_path / "root").as_posix()}}))
    return config_dir / "config.yml"


def _run(script: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(REPO / "analysis" / script), *args], capture_output=True, text=True)


def test_world_map_names_the_missing_eai_columns(tmp_path) -> None:
    exp_dir, out_dir = tmp_path / "exposure", tmp_path / "figures"
    exp_dir.mkdir()
    out_dir.mkdir()
    pd.DataFrame({"ISO": ["NLD"]}, index=[1]).to_csv(out_dir / "geo109_iso_lookup.csv")  # skips the build
    pd.DataFrame({"EAI_SSP2_2050": [1.0]}, index=[1]).to_csv(exp_dir / "exposure_baseline_ssp.csv")
    res = _run("plot_world_map.py", "--config", str(_config(tmp_path)), "--exposure-dir", str(exp_dir),
               "--out-dir", str(out_dir), "--ssps", "SSP2", "--years", "2050", "2100")
    assert res.returncode != 0 and "baseline: EAI_SSP2_2100" in res.stderr, res.stderr


def test_burning_ember_names_the_missing_overlay_inputs(tmp_path) -> None:
    exp_dir = tmp_path / "exposure"
    exp_dir.mkdir()
    res = _run("plot_burning_ember.py", "--config", str(_config(tmp_path)), "--exposure-dir", str(exp_dir),
               "--out-dir", str(tmp_path / "figures"))
    assert res.returncode != 0 and "slr_trajectories_global_median.csv" in res.stderr, res.stderr
    assert "Inputs of enabled burning-ember figures are missing" in res.stderr
