"""extract_slr_trajectories.py writes p17/p50/p83 per configured SSP, relative to 2020, or stops."""

import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "preparation"))
import extract_slr_trajectories  # noqa: E402


def _config(root: Path, codes: dict[str, int]) -> Path:
    slr_dir = root / "SLR"
    slr_dir.mkdir()
    for code in (126, 245):  # metres, 2020 at 0.05 m
        pd.DataFrame({"years": [2020, 2050, 2100], "0.17": [0.04, 0.15, 0.3], "0.5": [0.05, 0.2, 0.5],
                      "0.83": [0.06, 0.3, 0.8]}).to_csv(slr_dir / f"SLR_{code}_wg1.csv", index=False)
    catalog = {"ipcc_ar6_slr_wg1_csv": {"data_type": "DataFrame", "driver": "csv", "path": "SLR"}}
    (root / "catalog.yml").write_text(yaml.safe_dump(catalog), encoding="utf-8")
    config = {"paths": {"root": root.as_posix(), "hydromt_data_catalog": (root / "catalog.yml").as_posix(),
                        "processed_inputs_dir": "{root}/processed_inputs", "figures_root": "{root}/figures", "investigations_root": "{root}/investigations", "run": "{production_run}", "run_root": "{root}/{run}", "production_run": "main_production", "production_run_root": "{root}/{production_run}"},
              "visualization": {"ssp_rcp_codes": codes, "slr_trajectories_csv": (root / "traj.csv").as_posix()}}
    (root / "config.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return root / "config.yml"


def _main(monkeypatch: pytest.MonkeyPatch, config: Path) -> None:
    monkeypatch.setattr(sys, "argv", ["extract_slr_trajectories", "--config", str(config)])
    extract_slr_trajectories.main()


def test_every_configured_ssp_gets_mm_relative_to_2020(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _main(monkeypatch, _config(tmp_path, {"SSP1": 126, "SSP2": 245}))
    traj = pd.read_csv(tmp_path / "traj.csv", index_col="year")
    assert list(traj.columns) == [f"{s}_{p}" for s in ("SSP1", "SSP2") for p in ("p17", "p50", "p83")]
    assert (traj.loc[2020] == 0).all() and traj.loc[2100, "SSP2_p50"] == pytest.approx(450.0)


def test_an_ssp_without_its_ar6_file_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    with pytest.raises(SystemExit) as stop:
        _main(monkeypatch, _config(tmp_path, {"SSP2": 245, "SSP5": 585}))
    assert stop.value.code == 1 and "SLR_585_wg1.csv (SSP5)" in capsys.readouterr().out
    assert not (tmp_path / "traj.csv").exists()
