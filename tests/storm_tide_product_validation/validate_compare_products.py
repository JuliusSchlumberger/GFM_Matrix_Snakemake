"""preparation/compare_storm_tide_products.py on small synthetic products."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "preparation"))
import compare_storm_tide_products as csp  # noqa: E402

RPS = csp.stp.RPS
N = 3
HALF_HR = 72


def _product(root: Path, tc_station: int | None, level_shift_m: float = 0.0, peak_shift_m: float = 0.0,
             other_shape: float = 0.0, end_m: float = 0.0) -> Path:
    root.mkdir()
    levels = np.arange(1, len(RPS) + 1) * 0.1 + np.arange(N)[:, None] + level_shift_m
    frame = pd.DataFrame(levels, columns=[f"rp{rp}_m" for rp in RPS]).assign(
        lon=np.arange(N) * 1.0, lat=0.0, level_source="product")
    frame.to_parquet(root / "levels.parquet")
    frame.to_parquet(root / "node_levels.parquet")
    width = np.full((N, len(RPS)), 2.0 + other_shape * 10.0)
    sources = np.full((N, len(RPS)), "gtsm_events", dtype=object)
    if tc_station is not None:
        width[tc_station], sources[tc_station] = 1.0, "tc_gaussian"
    t = np.arange(-csp.stp.N_STEPS // 2 + 1, csp.stp.N_STEPS // 2 + 1) / csp.stp.STEPS_PER_HR
    hyd = ((levels + peak_shift_m)[..., None] - np.abs(t) * 0.05 / width[..., None]).astype(np.float32)
    hyd[..., t > HALF_HR - 1] += end_m
    hyd[..., np.abs(t) > HALF_HR] = np.nan
    np.save(root / "hydrographs.npy", hyd)
    pd.DataFrame([{"station": k, "rp": rp, "shape_source": sources[k, j], "half_window_hr": HALF_HR}
                  for k in range(N) for j, rp in enumerate(RPS)]).to_parquet(root / "hydrograph_info.parquet")
    for f in ("GFM_storm_tide_levels.nc", "GFM_storm_tide_hydrographs.nc"):
        (root / f).touch()
    return root


def test_only_tc_shapes_and_window_ends_replaced_passes(tmp_path) -> None:
    old = _product(tmp_path / "old", tc_station=1, end_m=-0.5)
    assert csp.compare(old, _product(tmp_path / "new", tc_station=None)) == []


@pytest.mark.parametrize(("kw", "message"), [
    ({"tc_station": 1}, "still have a TC shape"),
    ({"tc_station": None, "level_shift_m": 0.01}, "levels differ"),
    ({"tc_station": None, "peak_shift_m": 0.01}, "peaks off their level"),
    ({"tc_station": None, "other_shape": 1.0}, "changed near the peak"),
    ({"tc_station": None, "end_m": -0.5}, "jump at a window end"),
])
def test_other_changes_are_reported(tmp_path, kw, message) -> None:
    old = _product(tmp_path / "old", tc_station=1)
    assert any(message in p for p in csp.compare(old, _product(tmp_path / "new", **kw)))


def test_missing_file_is_reported(tmp_path) -> None:
    old, new = _product(tmp_path / "old", tc_station=1), _product(tmp_path / "new", tc_station=None)
    (new / "hydrographs.npy").unlink()
    assert "missing" in csp.compare(old, new)[0]
