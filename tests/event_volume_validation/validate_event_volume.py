"""Test the event-volume corrections on a synthetic coast-sill-basin transect."""

import sys
from pathlib import Path

import numpy as np
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from event_volume import (  # noqa: E402
    basin_volume_cap,
    level_pool_level,
    load_coast_hg,
    spill_level,
    weir_inflow_volume,
)

DT = 600.0


def _transect() -> tuple[np.ndarray, np.ndarray]:
    # Columns: 0 sea, 1-9 rising coast, 10 sill at 1.5 m, 11-40 basin floor at 0.2 m, 41+ high ground.
    dem = np.full((5, 50), 5.0)
    dem[:, 0] = 0.0
    dem[:, 1:10] = np.linspace(0.3, 1.2, 9)
    dem[:, 10] = 1.5
    dem[:, 11:41] = 0.2
    sources = np.zeros(dem.shape, dtype=bool)
    sources[:, 0] = True
    return dem, sources


def test_spill_level_is_ground_on_rising_coast_and_sill_in_basin() -> None:
    dem, sources = _transect()
    fill = spill_level(dem, sources)
    assert np.allclose(fill[:, 1:11], dem[:, 1:11])
    assert np.allclose(fill[:, 11:41], 1.5)


def test_weir_volume_is_the_head_to_the_three_halves_over_the_sill() -> None:
    h = np.concatenate([np.zeros(10), np.full(6, 2.0), np.zeros(10)])
    assert np.isclose(weir_inflow_volume(h, 1.0, 10.0, DT), 1.7 * 10.0 * 1.0 * 6 * DT)


def test_level_pool_level_conserves_volume() -> None:
    z = np.array([0.0, 0.5, 1.0, 1.0])
    level = level_pool_level(z, 100.0, 120.0)
    assert np.isclose(np.clip(level - z, 0, None).sum() * 100.0, 120.0)


def test_basin_cap_limits_fill_to_sill_inflow() -> None:
    dem, sources = _transect()
    fill = spill_level(dem, sources)
    depth = np.zeros_like(dem)
    depth[:, 1:41] = np.clip(1.8 - dem[:, 1:41], 0, None)   # bathtub-like fill at 1.8 m
    # Peak stays above the 1.5 m sill for 2 steps only.
    h = np.concatenate([np.zeros(20), [1.0, 1.8, 1.8, 1.0], np.zeros(20)])
    capped, records = basin_volume_cap(depth, dem, fill, lambda r, c: h, DT, 900.0, 30.0)
    rec = records[0]
    assert rec["capped"]
    assert np.isclose(capped[:, 11:41].sum() * 900.0, rec["inflow_m3"], rtol=1e-6)
    assert np.array_equal(capped[:, 1:11], depth[:, 1:11])  # open coast untouched


def test_load_coast_hg_slices_the_generator_file_at_the_return_period(tmp_path) -> None:
    steps = np.arange(7) * np.timedelta64(600, "s")
    curve = np.array([np.nan, 0.5, 1.5, 2.0, 1.5, 0.5, np.nan])
    hyd = np.stack([np.stack([curve, curve + 1.0]), np.stack([curve * 2, curve * 2 + 1.0])])
    xr.Dataset({"storm_tide_hydrograph": (("stations", "return_period", "time"), hyd)},
               coords={"station_x_coordinate": ("stations", [100.0, 100.5]),
                       "station_y_coordinate": ("stations", [10.0, 10.0]),
                       "return_period": [10, 100], "time": steps}).to_netcdf(tmp_path / "gen.nc")
    lonlat, series, dt_s = load_coast_hg(tmp_path / "gen.nc", (99.9, 9.9, 100.6, 10.1), return_period=100)
    assert dt_s == 600.0 and len(lonlat) == 2
    assert np.isneginf(series[:, 0]).all() and series[1].max() == 5.0

