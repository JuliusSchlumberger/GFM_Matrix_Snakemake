"""Test spill_level on a synthetic coast-sill-basin transect and load_coast_hg on a synthetic file."""

import sys
from pathlib import Path

import numpy as np
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from event_volume import load_coast_hg, spill_level  # noqa: E402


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

