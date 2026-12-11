"""Synthetic checks of tide_statistics, storm_tide_hydrograph, along_water and the study's cell_hydrograph."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "studies" / "boundary_forcing"))

from along_water import along_water_distances, along_water_idw  # noqa: E402
from cell_hydrograph import (  # noqa: E402
    cell_hydrograph,
    fit_duration_scale,
    median_surge_shape,
    spring_tide_window,
    storm_events,
)
from storm_tide_hydrograph import (  # noqa: E402
    STEPS_PER_HR,
    annual_maximum_events,
    gaussian_shape,
    high_water_indices,
    high_water_window,
    median_surge_parts,
    rp_event_selection,
    rp_hydrograph,
    scale_to_peak,
)
from tide_statistics import high_water_statistics, spring_high_waters  # noqa: E402

DT_S = 600.0
M2_HR, S2_HR = 12.4206, 12.0


def _tide(days: float = 120.0, m2: float = 1.0, s2: float = 0.3) -> np.ndarray:
    t_hr = np.arange(0, days * 24, DT_S / 3600)
    return m2 * np.cos(2 * np.pi * t_hr / M2_HR) + s2 * np.cos(2 * np.pi * t_hr / S2_HR)


def test_mhws_is_m2_plus_s2_and_mhw_is_m2() -> None:
    stats = high_water_statistics(_tide(), DT_S)
    assert abs(stats["mhws_m"] - 1.3) < 0.03
    assert abs(stats["mhw_m"] - 1.0) < 0.05
    assert stats["mhws_m"] < stats["hat_m"] <= 1.3 + 1e-6


def test_spring_window_is_centred_on_a_spring_high_water() -> None:
    tide = _tide()
    stats = high_water_statistics(tide, DT_S)
    window = spring_tide_window(tide, spring_high_waters(tide, DT_S), stats["mhws_m"], 72.0)
    half = 72 * STEPS_PER_HR
    assert window.size == 2 * half + 1
    assert abs(window[half] - stats["mhws_m"]) < 0.05


def test_scale_to_peak_hits_target() -> None:
    tide = _tide(days=7)[: 2 * 72 * STEPS_PER_HR + 1]
    shape = gaussian_shape(8.0, 72.0)
    level, a = scale_to_peak(tide, shape, 3.0)
    assert abs(level.max() - 3.0) < 1e-6 and a > 0


def test_gaussian_dur50_is_twice_half_width() -> None:
    shape = gaussian_shape(8.0, 72.0)
    assert abs((shape > 0.5).sum() / STEPS_PER_HR - 16.0) < 0.5


def _surge_with_events(peaks_m, widths_hr) -> np.ndarray:
    n = int(len(peaks_m) * 10 * 24 * STEPS_PER_HR)
    t = np.arange(n) / STEPS_PER_HR
    surge = np.zeros(n)
    for i, (p, w) in enumerate(zip(peaks_m, widths_hr)):
        surge += p * np.exp(-np.log(2) * ((t - (i * 240 + 120)) / w) ** 2)
    return surge


def test_pooled_fit_recovers_longer_events_for_larger_peaks() -> None:
    peaks = np.linspace(0.3, 1.5, 12)
    surge = _surge_with_events(peaks, 4.0 * np.exp(0.8 * peaks))
    events = storm_events(surge, 60.0)
    a, b = fit_duration_scale(events["surge_peak_m"], events["dur50_hr"])
    assert b > 0.5
    tide = np.zeros(2 * 60 * STEPS_PER_HR + 1)
    big = cell_hydrograph(tide, events, 2.0, 0.0, 60.0, "pooled")
    small = cell_hydrograph(tide, events, 0.5, 0.0, 60.0, "pooled")
    assert big["tau_hr"] > small["tau_hr"]
    assert abs(big["level"].max() - 2.0) < 1e-6


def test_along_water_distance_follows_the_channel_round_a_peninsula() -> None:
    water = np.zeros((20, 20), dtype=bool)
    water[:, :3] = True      # open sea on the west
    water[17:, :] = True     # channel along the south
    water[:, 17:] = True     # inlet up the east side
    station = np.array([[0, 0]])
    target = np.array([[0, 19]])  # head of the inlet, 19 cells east of the station
    d = along_water_distances(water, 100.0, station, target)[0, 0]
    assert d > 3000.0  # down 17, across 17, up 17 cells, not 1900 m straight
    values, fallback = along_water_idw(np.array([[1000.0], [4000.0]]), np.array([1.0, 2.0]), k=2)
    assert abs(values[0] - (1 / 1e6 + 2 / 16e6) / (1 / 1e6 + 1 / 16e6)) < 1e-9 and not fallback[0]


def test_annual_maxima_rank_gives_empirical_return_periods() -> None:
    years = np.repeat(np.arange(2000, 2010), 8760)
    level = np.zeros(len(years))
    for k in range(10):
        level[k * 8760 + 4000] = 1.0 + k
    events = annual_maximum_events(level, years, 72)
    assert len(events) == 10
    assert abs(events.rp_yr.max() - 11.0) < 1e-9 and abs(events.rp_yr.min() - 1.1) < 1e-9


def test_rp_selection_window_and_largest_events_beyond_the_record() -> None:
    rp = np.array([1.2, 1.8, 3.0, 6.0, 12.0, 25.0, 45.0])
    assert set(rp_event_selection(rp, 2.0)) == {0, 1, 2}
    assert set(rp_event_selection(rp, 10.0)) == {3, 4}
    assert set(rp_event_selection(rp, 100.0)) == {5, 6}


def test_rp_selection_follows_the_record_length() -> None:
    long_record = 76.0 / np.arange(1, 76)  # 75 annual maxima: largest empirical RP 76 y
    assert set(rp_event_selection(long_record, 50.0)) == {0, 1, 2}
    assert set(rp_event_selection(long_record, 100.0)) == {0, 1}
    short_record = 31.0 / np.arange(1, 31)
    assert set(rp_event_selection(short_record, 50.0)) == {0, 1}


def test_median_surge_shape_recentres_on_the_surge_maximum() -> None:
    t = np.arange(-72, 73)
    windows = np.vstack([np.exp(-np.log(2) * ((t - lag) / 9.0) ** 2) * amp for lag, amp in ((-3, 0.5), (4, 1.2))])
    shape = median_surge_shape(windows)
    centre = len(shape) // 2
    assert int(np.argmax(shape)) == centre and abs(shape[centre] - 1.0) < 1e-9
    half = (shape >= 0.5).sum() / STEPS_PER_HR
    assert abs(half - 18.0) < 1.0  # half width at half maximum 9 h


def test_median_surge_shape_has_no_jump_at_shifted_window_ends_or_gaps() -> None:
    t = np.arange(-72, 73)
    # flat tails of different height: an event leaving the median would shift it at once
    windows = np.vstack([tail + (1.0 - tail) * np.exp(-(((t - lag) / 8.0) ** 2))
                         for lag, tail in ((-10, 0.1), (0, 0.5), (9, 0.6))])
    windows[1, 10:30] = np.nan
    shape = median_surge_shape(windows)
    ends = np.abs(np.arange(len(shape)) - len(shape) // 2) > 45 * STEPS_PER_HR
    assert np.abs(np.diff(shape))[ends[1:]].max() < 1e-6
    assert shape[0] == pytest.approx(0.5) and shape[-1] == pytest.approx(0.5)


def test_negative_surge_is_not_scaled_to_the_return_level() -> None:
    t = np.arange(-72, 73)
    background = -0.05 * np.abs(np.sin(t / 10.0))
    windows = np.vstack([background + (peak_m - background) * np.exp(-((t / 4.0) ** 2)) for peak_m in (0.001, 0.04)])
    shape, negative_m = median_surge_parts(windows)
    assert shape.min() >= 0.0 and shape[len(shape) // 2] == pytest.approx(1.0)
    assert -0.05 <= negative_m.min() < -0.03 and negative_m[len(shape) // 2] == 0.0
    tide = np.full(len(shape), 1.0)
    level = rp_hydrograph(tide + negative_m, shape, 1.5)["level"]
    assert level.max() == pytest.approx(1.5) and level.min() >= 0.95 - 1e-9
    assert (tide + 0.5 * median_surge_shape(windows)).min() < -5.0


def test_rp_hydrograph_reaches_the_target_on_a_high_water_at_the_chosen_level() -> None:
    tide = _tide()
    hw = high_water_indices(tide)
    window = high_water_window(tide, hw, 1.25, 72.0)
    assert abs(window[len(window) // 2] - 1.25) < 0.05
    shape = gaussian_shape(8.0, 72.0)
    out = rp_hydrograph(window, shape, 2.5)
    assert abs(out["level"].max() - 2.5) < 1e-6 and out["amplitude_m"] > 0


def _mixed_tide(scale: float = 1.0, days: float = 400.0) -> np.ndarray:
    t_hr = np.arange(0, days * 24, DT_S / 3600)
    return scale * (np.cos(2 * np.pi * t_hr / M2_HR) + 0.3 * np.cos(2 * np.pi * t_hr / S2_HR)
                    + 0.4 * np.cos(2 * np.pi * t_hr / 23.9345) + 0.3 * np.cos(2 * np.pi * t_hr / 25.8193))


def test_high_water_window_tolerance_gives_near_equal_tides_the_same_date() -> None:
    a, b = _mixed_tide(), _mixed_tide(scale=1.003)
    hw_a, hw_b = high_water_indices(a), high_water_indices(b)
    tie_break = {"tolerance_m": 0.05, "reference_idx": len(a) // 2}
    same_tie_break, same_closest = [], []
    for target in np.linspace(1.2, 1.9, 36):
        wa, wb = high_water_window(a, hw_a, target, 72.0, **tie_break), high_water_window(b, hw_b, target, 72.0, **tie_break)
        same_tie_break.append(np.abs(wa - wb).max() < 0.02)
        wa, wb = high_water_window(a, hw_a, target, 72.0), high_water_window(b, hw_b, target, 72.0)
        same_closest.append(np.abs(wa - wb).max() < 0.02)
    assert np.mean(same_tie_break) >= 0.8 and np.mean(same_closest) <= 0.3


def test_high_water_window_tolerance_takes_the_high_water_nearest_the_reference() -> None:
    tide = _mixed_tide()
    hw = high_water_indices(tide)
    half = 72 * STEPS_PER_HR
    hw = hw[(hw - half >= 0) & (hw + half < len(tide))]
    ref = len(tide) // 3
    near = hw[np.abs(tide[hw] - 1.6) <= 0.05]
    assert near.size > 1
    centre = near[np.argmin(np.abs(near - ref))]
    window = high_water_window(tide, hw, 1.6, 72.0, tolerance_m=0.05, reference_idx=ref)
    assert np.array_equal(window, tide[centre - half: centre + half + 1])
    assert abs(window[half] - 1.6) <= 0.05


def test_high_water_window_tolerance_falls_back_to_the_closest_height() -> None:
    tide = _mixed_tide()
    hw = high_water_indices(tide)
    closest = high_water_window(tide, hw, 5.0, 72.0)
    assert np.array_equal(high_water_window(tide, hw, 5.0, 72.0, tolerance_m=0.05, reference_idx=0), closest)
    with pytest.raises(ValueError):
        high_water_window(tide, hw, 1.6, 72.0, tolerance_m=0.05)


def test_high_water_window_ceiling_keeps_neighbouring_high_waters_below_the_target() -> None:
    tide = _tide()
    hw = high_water_indices(tide)
    assert high_water_window(tide, hw, 1.25, 72.0).max() >= 1.28
    window = high_water_window(tide, hw, 1.25, 72.0, ceiling_m=1.28)
    assert window.max() < 1.28
    out = rp_hydrograph(window, gaussian_shape(8.0, 72.0), 1.28)
    assert abs(out["level"].max() - 1.28) < 1e-6 and out["amplitude_m"] > 0


def test_k_nearest_through_water_keeps_a_targets_own_side_of_an_isthmus() -> None:
    from along_water import k_nearest_through_water
    water = np.ones((40, 40), bool)
    water[20, :35] = False  # a wall open only at its east end
    sources = np.array([[18, 5], [21, 5], [30, 10], [10, 10]])
    target = np.array([[22, 6]])  # south of the wall, next to the source straight across it
    idx, d = k_nearest_through_water(water, 100.0, sources, target, k=3, limit_m=2_000.0, chunk=1)
    assert idx[0, :2].tolist() == [1, 2] and np.isfinite(d[0, :2]).all()
    assert np.isinf(d[0, 2])  # the sources north of the wall lie beyond the 2 km limit by water
    idx, d = k_nearest_through_water(water, 100.0, sources, target, k=3, limit_m=np.inf, chunk=2)
    # without a limit the north side follows, round the wall's open end
    assert idx[0, :2].tolist() == [1, 2] and idx[0, 2] in (0, 3) and np.isfinite(d[0]).all() and (np.diff(d[0]) >= 0).all()
