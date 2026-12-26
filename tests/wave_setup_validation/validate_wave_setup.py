"""Synthetic checks of the wave setup: exposure, the Hs store and the setup models of stations and nodes."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import Polygon, box

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "preparation"))
sys.path.insert(0, str(REPO / "tests" / "storm_tide_product_validation"))
import storm_tide_product as stp  # noqa: E402
import wave_setup as ws  # noqa: E402
from validate_storm_tide_product import _synthetic_station  # noqa: E402

CELL_M = 100.0
STEPS = int(ws.FETCH_KM * 1000 / CELL_M)


def _grid(n: int = 2 * STEPS + 21) -> np.ndarray:
    return np.ones((n, n), dtype=bool)


def _rc_at(row: int, col: int):
    return lambda lonlat: np.tile([row, col], (len(lonlat), 1))


def _direction(bearing_deg: float) -> int:
    return int(bearing_deg // ws.SECTOR_DEG)


def test_a_coast_facing_north_has_full_fetch_from_the_north_and_none_from_the_land() -> None:
    water = _grid()
    mid = water.shape[0] // 2
    water[mid + 1:] = False  # land to the south
    f = ws.point_fetch_factors(water, _rc_at(mid, mid), np.zeros((1, 2)), CELL_M)[0]
    assert f[_direction(0)] == pytest.approx(1.0) and f[_direction(300)] == pytest.approx(1.0)
    assert f[_direction(180)] == 0.0


def test_fetch_scales_to_zero_with_the_distance_to_land() -> None:
    water = _grid()
    mid = water.shape[0] // 2
    water[:, :mid - 100] = False  # land 10 km to the west
    f = ws.point_fetch_factors(water, _rc_at(mid, mid), np.zeros((1, 2)), CELL_M)[0]
    assert f[_direction(270)] == pytest.approx(10.0 / ws.FETCH_KM, abs=0.01)
    assert f[_direction(90)] == pytest.approx(1.0)


def test_a_point_with_no_water_within_a_kilometre_has_no_fetch() -> None:
    water = _grid()
    mid = water.shape[0] // 2
    water[mid - 15:] = False  # the nearest water 1.5 km north
    assert not ws.point_fetch_factors(water, _rc_at(mid, mid), np.zeros((1, 2)), CELL_M).any()


def test_fetch_factors_on_land_polygons_separate_open_coast_from_a_lagoon() -> None:
    lagoon = [(5.0, -0.6), (5.1, -0.6), (5.1, -0.5), (5.0, -0.5)]
    land = np.array([box(-1.0, -1.0, 1.0, 0.0),  # open coast facing north at lat 0
                     Polygon([(4.5, -1.0), (5.6, -1.0), (5.6, 0.0), (4.5, 0.0)], [lagoon])])
    points = np.array([[0.0, 0.0005], [5.05, -0.55], [0.0, -0.5]])  # coast, lagoon, inland
    raw, smoothed = ws.fetch_factors(points, land, workers=1)
    assert smoothed[0, _direction(0)] == pytest.approx(1.0) and smoothed[0, _direction(180)] < 0.05
    assert raw[1].max() < 0.25  # 11 km of lagoon at most
    assert not raw[2].any() and not smoothed[2].any()


def test_storm_directions_weigh_the_high_waters_by_hs() -> None:
    p = ws.storm_directions(np.array([355.0, 5.0, 185.0, np.nan]), np.array([1.0, 1.0, 2.0, 5.0]))
    assert p.sum() == pytest.approx(1.0)
    assert p[_direction(355)] == p[_direction(5)] == pytest.approx(0.25) and p[_direction(185)] == pytest.approx(0.5)
    assert not ws.storm_directions(np.array([np.nan]), np.array([1.0])).any()


def test_exposure_is_the_fetch_seen_from_the_storm_directions() -> None:
    f = np.zeros(ws.N_DIRECTIONS)
    f[:ws.N_DIRECTIONS // 2] = 1.0  # open to the east half
    east, west = np.zeros(ws.N_DIRECTIONS), np.zeros(ws.N_DIRECTIONS)
    east[_direction(90)], west[_direction(270)] = 1.0, 1.0
    assert ws.exposure(east, f) == pytest.approx(1.0, abs=0.01) and ws.exposure(west, f) == pytest.approx(0.0, abs=0.01)
    assert ws.exposure(0.5 * (east + west), f) == pytest.approx(1.0, abs=0.01)
    assert ws.exposure(np.zeros(ws.N_DIRECTIONS), f) == 0.0
    rows = ws.exposure(np.vstack([east, west]), f)
    assert rows.shape == (2,) and rows[0] > rows[1]


def test_exposure_needs_more_than_one_open_sector() -> None:
    gap = np.zeros(ws.N_DIRECTIONS)
    gap[_direction(90)] = 1.0
    east = np.zeros(ws.N_DIRECTIONS)
    east[_direction(90)] = 1.0
    assert ws.exposure(east, gap) < 0.5
    assert ws.exposure(east, gap, s=0) == 1.0


def test_spread_keeps_the_mean_and_unit_range() -> None:
    f = np.random.default_rng(0).random((50, ws.N_DIRECTIONS))
    g = ws.spread(f)
    assert np.allclose(g.mean(axis=1), f.mean(axis=1)) and g.min() >= -1e-12 and g.max() <= 1 + 1e-12


def test_storm_mask_takes_the_largest_shares_first() -> None:
    d = np.zeros(ws.N_DIRECTIONS)
    d[[3, 4, 20]] = [0.6, 0.35, 0.05]
    assert set(np.flatnonzero(ws.storm_mask(d))) == {3, 4}


def test_station_waves_read_the_store_on_the_record_axis(tmp_path) -> None:
    hours = np.arange(ws.WAVE_STORE_START, ws.WAVE_STORE_START + np.timedelta64(48, "h"), np.timedelta64(1, "h"))
    hs, mwd = np.linspace(0.5, 5.0, len(hours)), np.linspace(10.0, 350.0, len(hours))
    hs[3] = np.nan
    xr.Dataset({"swh": ("valid_time", hs), "mwd": ("valid_time", mwd)},
               coords={"valid_time": hours}).to_netcdf(tmp_path / "cell.nc")
    dests = {name: tmp_path / f"{name}.npy" for name in ws.WAVE_SCALES}
    ws.build_wave_store([tmp_path / "cell.nc"], ws.WAVE_STORE_START + np.timedelta64(48, "h"), dests, workers=1)
    start = ws.WAVE_STORE_START + np.timedelta64(2, "h")
    out = ws.station_wave(dests["swh"], "swh", 0, start, 50)
    assert out[0] == pytest.approx(hs[2], abs=0.01) and np.isnan(out[1])
    assert np.isnan(out[46:]).all()  # beyond the store
    assert ws.station_wave(dests["mwd"], "mwd", 0, start, 50)[5] == pytest.approx(mwd[7], abs=0.01)


def test_setup_sample_adds_the_setup_share_of_hs_to_the_skew_surge() -> None:
    sample = {"skew": np.array([0.5, -0.1, 0.2]), "hw": np.array([0, 2, 4]), "year": np.array([1, 1, 2]),
              "years": np.array([1, 2])}
    hs = np.array([2.0, 0, 1.0, 0, np.nan])
    ss = stp.setup_sample(sample, hs)
    assert ss["skew"] == pytest.approx([0.5 + ws.SETUP_FRACTION * 2.0, -0.1 + ws.SETUP_FRACTION * 1.0])
    assert ss["raw_skew"] == pytest.approx([0.5, -0.1])


def _setup_station(e: float):
    st, g, th, years = _synthetic_station()
    hs = 1.0 + 0.5 * np.abs(np.sin(np.arange(len(g)) / 500.0))
    t10 = np.cos(2 * np.pi * np.arange(6 * 24 * 400) / 6 / 12.42)
    base = {**st, "pooled_shape": 0.1, "tc": None, "coast_rp": np.zeros(len(stp.RPS)), "swh": hs,
            "pooled_shape_setup": 0.1, "wave_exposure": e}
    return base, g, th, t10, years


def test_station_levels_rise_with_exposure_and_keep_the_surge_only_ones() -> None:
    rows = {e: stp.station_product(*_setup_station(e))[0] for e in (0.0, 0.5, 1.0)}
    assert rows[0.0]["rp100_m"] == pytest.approx(rows[0.0]["rp100_no_setup_m"])
    assert rows[0.0]["rp100_m"] < rows[0.5]["rp100_m"] < rows[1.0]["rp100_m"]
    assert rows[1.0]["rp100_no_setup_m"] == pytest.approx(rows[0.0]["rp100_m"])
    # setup adds at least the setup share of the smallest Hs at every high water
    assert rows[1.0]["rp2_m"] - rows[0.0]["rp2_m"] > ws.SETUP_FRACTION * 1.0 - 0.02


def test_tc_levels_take_setup_from_the_cyclone_hs_only_in_the_setup_levels() -> None:
    base, g, th, t10, years = _setup_station(0.5)
    storm = np.arange(1000, 1048)
    base["swh"] = base["swh"].copy()
    base["swh"][storm] = 8.0
    tc = np.linspace(3.0, 6.0, len(stp.RPS))  # high enough to set the rare RPs
    without = stp.station_product({**base, "tc": tc}, g, th, t10, years)[0]
    with_tc = stp.station_product({**base, "tc": tc, "tc_hours": storm}, g, th, t10, years)[0]
    assert with_tc["tc_hs_rp1000_m"] == 8.0 and np.isnan(without["tc_hs_rp1000_m"])
    # one cyclone in the record: RPs more frequent than the record length get no cyclone setup
    assert with_tc["tc_hs_rp2_m"] == 0.0
    assert with_tc["rp1000_m"] > without["rp1000_m"]
    assert with_tc["rp1000_no_setup_m"] == pytest.approx(without["rp1000_no_setup_m"], abs=0.05)
    # where the TC part dominates, the level rises by about e x 0.2 x the cyclone Hs
    assert with_tc["rp1000_m"] - without["rp1000_m"] == pytest.approx(0.5 * ws.SETUP_FRACTION * 8.0, abs=0.1)


def test_station_without_setup_inputs_is_surge_only() -> None:
    base, g, th, t10, years = _setup_station(1.0)
    del base["swh"]
    row, _, _, vector, setup_vector, _ = stp.station_product(base, g, th, t10, years)
    assert "rp100_no_setup_m" not in row and row["wave_exposure"] == 0.0
    assert np.array_equal(vector, setup_vector)


def test_station_band_blends_the_surge_and_setup_offsets_by_exposure() -> None:
    probs = (stp.SHAPE_GRID == 0.1).astype(float)
    base, g, th, t10, years = _setup_station(0.5)
    st = {**base, "shape_probs": probs, "shape_probs_setup": probs, "r_log_sd": 0.05}
    with patch.object(stp, "BAND_BOOTSTRAPS", 30):
        row = stp.station_product(st, g, th, t10, years)[0]
    off, setup_off = row["rp100_p95_offset_m"], row["rp100_p95_setup_offset_m"]
    assert row["rp100_p95_m"] == pytest.approx(row["rp100_m"] + 0.5 * off + 0.5 * setup_off)
    assert row["rp100_p05_m"] < row["rp100_m"] < row["rp100_p95_m"]


def test_setup_profile_takes_the_storm_directions_of_the_setup_extremes() -> None:
    base, g, th, _, years = _setup_station(1.0)
    storms = (np.arange(len(g)) // 24) % 50 == 0  # one day in fifty: 6 m waves from the west
    base["swh"] = np.where(storms, 6.0, 1.0)
    mwd = np.where(storms, 270.0, 90.0)
    _, _, directions, _ = stp.setup_shape_profile({**base, "mwd": mwd}, g, th, years)
    assert directions.sum() == pytest.approx(1.0)
    assert directions[_direction(270)] > directions[_direction(90)]


def test_node_storm_directions_blend_the_stations_that_have_one() -> None:
    from prepare_storm_tide_product import node_storm_directions
    dirs = np.zeros((3, ws.N_DIRECTIONS))
    dirs[0, 0], dirs[1, 9] = 1.0, 1.0  # station 2 has none
    nodes = [{"neighbours": np.array([0, 1, 2]), "weights": np.array([0.25, 0.25, 0.5])},
             {"neighbours": np.array([2]), "weights": np.array([1.0])}]
    out = node_storm_directions(nodes, dirs)
    assert out[0, 0] == out[0, 9] == pytest.approx(0.5) and not out[1].any()


def test_node_model_blends_the_setup_models_in_at_its_exposure() -> None:
    surge = np.vstack([np.r_[np.linspace(0, 1, len(stp.BLEND_QUANTILES)), [0.5, 0.01, 0.1, 0.2, 0.5]]] * 2)
    setup = surge.copy()
    setup[:, :len(stp.BLEND_QUANTILES)] += 0.3
    node = {"neighbours": np.array([0, 1]), "weights": np.array([0.5, 0.5])}
    m0, s0 = stp.node_model(surge, setup, {**node, "wave_exposure": 0.0})
    m1, s1 = stp.node_model(surge, setup, {**node, "wave_exposure": 0.5})
    assert m0 is s0 and m1["sorted"] == pytest.approx(s1["sorted"] + 0.15)


def test_node_band_offsets_mix_the_surge_and_setup_offsets_at_the_node_exposure() -> None:
    from prepare_storm_tide_product import node_band_offsets
    lev = pd.DataFrame({f"rp{rp}_m": [1.0, 2.0] for rp in stp.RPS})
    for rp in stp.RPS:
        for q, sign in (("05", -1.0), ("95", 1.0)):
            lev[f"rp{rp}_p{q}_m"] = [np.nan, np.nan]
            lev[f"rp{rp}_p{q}_offset_m"] = [sign * 0.2, sign * 0.4]
            lev[f"rp{rp}_p{q}_setup_offset_m"] = [sign * 0.6, sign * 0.8]
    nodes = [{"neighbours": np.array([0, 1]), "weights": np.array([0.5, 0.5]), "wave_exposure": e} for e in (0.0, 1.0)]
    out = node_band_offsets(nodes, lev)[(100, "rp100_p95_m")]
    assert out == pytest.approx([0.3, 0.7])
