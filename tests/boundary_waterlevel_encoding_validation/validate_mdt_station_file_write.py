"""Test that the MDT station file is rewritten only when its content changes (Snakemake mtime trigger)."""

import os
import sys
from pathlib import Path

import numpy as np
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "preparation"))

import prepare_boundary_conditions as pbc  # noqa: E402

OLD_MTIME = 1_000_000.0


def _stations(mdt: list[float]) -> xr.Dataset:
    ds = xr.Dataset(
        {"MDT": (["stations"], np.array(mdt)),
         "MDT_convention_shift": (["stations"], np.array([0.1, 0.2, 0.3]),
                                  {"units": "m", "applied_to_scenario_files": 1})},
        coords={"station_x_coordinate": ("stations", [0.0, 1.0, 2.0]),
                "station_y_coordinate": ("stations", [50.0, 51.0, 52.0])},
        attrs={"title": "MDT values"},
    )
    return ds


def _written(tmp_path: Path) -> Path:
    path = tmp_path / "MDT_mapped_on_coastal_points.nc"
    assert pbc.write_if_changed(_stations([0.3, np.nan, -0.1]), path)
    os.utime(path, (OLD_MTIME, OLD_MTIME))
    return path


def test_an_identical_rewrite_keeps_the_mdt_file_and_its_mtime(tmp_path) -> None:
    path = _written(tmp_path)
    assert not pbc.write_if_changed(_stations([0.3, np.nan, -0.1]), path)
    assert path.stat().st_mtime == OLD_MTIME
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]


def test_a_changed_value_or_attribute_replaces_the_mdt_file(tmp_path) -> None:
    path = _written(tmp_path)
    assert pbc.write_if_changed(_stations([0.3, np.nan, -0.2]), path)
    assert path.stat().st_mtime > OLD_MTIME
    with xr.open_dataset(path) as ds:
        assert float(ds["MDT"][2]) == -0.2
    os.utime(path, (OLD_MTIME, OLD_MTIME))
    flipped = _stations([0.3, np.nan, -0.2])
    flipped["MDT_convention_shift"].attrs["applied_to_scenario_files"] = 0
    assert pbc.write_if_changed(flipped, path)
    assert path.stat().st_mtime > OLD_MTIME
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]
