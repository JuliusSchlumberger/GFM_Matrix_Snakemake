"""Synthetic checks of src/land_motion.py: AR6 rate lookup, binning and the shifted-level EAI."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from land_motion import (  # noqa: E402
    LAND_MOTION_BAND_COLUMN, LAND_MOTION_COLUMN, LandMotion, ar6_land_motion_rate_mm_per_yr, binned_land_motion_mm_per_yr,
    eai_at_shifted_levels, eai_past_end_levels, nearest_land_motion, shifted_levels_mm, year_level_reached,
)


def _write_vlm(path: Path, rate_of) -> None:
    lon, lat = np.meshgrid(np.arange(-180.0, 180.0, 10.0), np.arange(-90.0, 91.0, 10.0))
    rate = rate_of(lon.ravel(), lat.ravel())
    change = np.concatenate([[50.0], rate])  # one tide gauge, not read
    values = np.stack([np.stack([change * 15.0, change * 95.0])] * 3)
    xr.Dataset({"sea_level_change": (("quantiles", "years", "locations"), values),
                "lat": ("locations", np.concatenate([[0.0], lat.ravel()])),
                "lon": ("locations", np.concatenate([[0.0], lon.ravel()]))},
               coords={"quantiles": [0.17, 0.5, 0.83], "years": [2020, 2100],
                       "locations": np.concatenate([[7], 1_000_000_000 + np.arange(rate.size)])}).to_netcdf(path)


def test_ar6_rate_is_bilinear_on_the_grid_and_wraps_at_the_dateline(tmp_path: Path) -> None:
    # 0.01 mm/yr per degree of latitude, plus 2 mm/yr on the 170 W meridian only
    _write_vlm(tmp_path / "vlm.nc", lambda lon, lat: 0.01 * lat + np.where(lon == -170.0, 2.0, 0.0))
    query = np.array([[12.3, 45.6], [-175.0, 20.0], [175.0, 20.0], [185.0, 20.0], [0.0, 95.0]])
    rate = ar6_land_motion_rate_mm_per_yr(tmp_path / "vlm.nc", query, 0.5)
    np.testing.assert_allclose(rate, [0.456, 0.2 + 1.0, 0.2, 0.2 + 1.0, 0.9], atol=1e-12)


def test_binned_land_motion_is_rate_over_fingerprint_to_the_class_width() -> None:
    binned = binned_land_motion_mm_per_yr(np.array([1.0, 0.3, -2.0]), np.array([0.5, 1.0, 0.8]), 0.25)
    np.testing.assert_allclose(binned, [2.0, 0.25, -2.5])
    with pytest.raises(ValueError, match="zero or missing climate fingerprint"):
        binned_land_motion_mm_per_yr(np.array([1.0]), np.array([0.0]), 0.25)


def test_each_class_is_read_at_its_shifted_level_and_held_at_the_end_levels() -> None:
    levels = [-1000.0, 0.0, 1000.0]
    index = pd.MultiIndex.from_tuples([("AAA", -5.0), ("AAA", 2.5), ("BBB", 20.0)], names=["ISO", LAND_MOTION_COLUMN])
    eai = pd.DataFrame([[0.0, 10.0, 30.0], [0.0, 10.0, 30.0], [1.0, 2.0, 4.0]], index=index)
    out = eai_at_shifted_levels(eai, levels, level_mm=500.0, year=2100)
    # AAA: 500 - 400 = 100 mm -> 12; 500 + 200 = 700 mm -> 24. BBB: 500 + 1600 -> held at 1000 mm.
    assert out["AAA"] == pytest.approx(12.0 + 24.0)
    assert out["BBB"] == pytest.approx(4.0)
    assert eai_at_shifted_levels(eai, levels, level_mm=500.0, year=2020)["AAA"] == pytest.approx(2 * 20.0)


def test_eai_past_the_end_levels_is_split_off_below_and_above() -> None:
    levels = [-1000.0, 0.0, 1000.0]
    index = pd.MultiIndex.from_tuples([("AAA", -20.0), ("AAA", 2.5), ("BBB", 20.0)], names=["ISO", LAND_MOTION_COLUMN])
    eai = pd.DataFrame([[1.0, 10.0, 30.0], [0.0, 10.0, 30.0], [1.0, 2.0, 4.0]], index=index)
    parts = eai_past_end_levels(eai, levels, level_mm=500.0, year=2100)
    # AAA -20: 500 - 1600 mm, held at -1000 mm (1); AAA 2.5: 700 mm (24); BBB: 2100 mm, held at 1000 mm (4).
    assert parts.loc["AAA"].tolist() == pytest.approx([25.0, 1.0, 0.0])
    assert parts.loc["BBB"].tolist() == pytest.approx([4.0, 0.0, 4.0])
    assert parts["eai"].equals(eai_at_shifted_levels(eai, levels, level_mm=500.0, year=2100))


def test_bounded_eai_reads_each_class_at_its_quadrature_bound() -> None:
    # Median 500 mm, p83 800 mm (+300) and a 5 mm/yr half-width (+400 by 2100): the class stands at
    # 500 + 500 = 1000 mm on the p83 bound and 0 mm on the p17 bound. EAI 10 -> 30 from 0 to 1000 mm.
    index = pd.MultiIndex.from_tuples([("AAA", 0.0, 5.0)], names=["ISO", LAND_MOTION_COLUMN, LAND_MOTION_BAND_COLUMN])
    eai = pd.DataFrame([[10.0, 30.0]], index=index)
    assert eai_at_shifted_levels(eai, [0.0, 1000.0], 800.0, 2100, 1, 500.0)["AAA"] == pytest.approx(30.0)
    assert eai_at_shifted_levels(eai, [0.0, 1000.0], 200.0, 2100, -1, 500.0)["AAA"] == pytest.approx(10.0)
    assert eai_at_shifted_levels(eai, [0.0, 1000.0], 500.0, 2100)["AAA"] == pytest.approx(20.0)


def test_likely_range_bounds_sit_the_quadrature_sum_away_from_the_median() -> None:
    # 2100: climate +300 mm, land motion 5 mm/yr x 80 years = 400 mm -> 500 mm; a 2 mm/yr median adds 160.
    assert shifted_levels_mm(800.0, 2.0, 2100, 1, 500.0, 5.0) == pytest.approx(500.0 + 160.0 + 500.0)
    assert shifted_levels_mm(200.0, 2.0, 2100, -1, 500.0, 5.0) == pytest.approx(500.0 + 160.0 - 500.0)
    assert shifted_levels_mm(500.0, 2.0, 2100) == pytest.approx(660.0)
    with pytest.raises(ValueError, match="needs the median"):
        shifted_levels_mm(800.0, 2.0, 2100, 1)


def test_year_a_level_is_reached_follows_the_trajectory_plus_land_motion() -> None:
    years, level = np.array([2020.0, 2050.0, 2100.0]), np.array([0.0, 150.0, 500.0])
    assert year_level_reached(years, level, 300.0) == pytest.approx(np.interp(300.0, level, years))
    # sinking 2 mm/yr: 2050 stands at 210 mm, 2100 at 660 mm -> 300 mm in 2050 + 90 / 450 x 50 years
    assert year_level_reached(years, level, 300.0, 2.0) == pytest.approx(2060.0)
    assert year_level_reached(years, level, 0.0, -5.0) == 2020.0
    assert np.isnan(year_level_reached(years, level, 300.0, -5.0))  # rising 5 mm/yr: 100 mm by 2100


def test_nearest_land_motion_is_great_circle_across_the_dateline() -> None:
    stations = LandMotion(station_lonlat=np.array([[179.5, 60.0], [170.0, 60.0], [-170.0, 60.0]]),
                          station_mm_per_yr=np.array([1.0, 2.0, 3.0]), station_band_mm_per_yr=np.array([0.5, 0.5, 0.5]))
    assert nearest_land_motion(stations, -179.9, 60.0) == (1.0, 0.5)
