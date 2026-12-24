"""Synthetic checks of the storm-tide product's rules and the storm-tide source switch."""

import logging
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.stats import genpareto
from shapely import box

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "preparation"))
from boundaries import storm_tide_hydrograph_path, storm_tide_levels_path  # noqa: E402
from flood_model import _idw_nearest_k  # noqa: E402
from skew_surge import cluster_excesses, profile_loglik, skew_level, skew_surges, surge_model, total_level  # noqa: E402
from prepare_boundary_conditions import area_mean, nearest_slr_m  # noqa: E402
from storm_tide_product import (  # noqa: E402
    BLEND_QUANTILES, FAILED_LEVEL_SOURCE, FLAG_COLUMNS, NODE_LEVEL_SOURCE, RPS, SHAPE_GRID, blended_model, export_levels, loo_basin_fit,
    model_vector, pooled_shapes, ratio_covariate, running_mean, station_basins, station_flags, station_ratio, station_ratios,
    MAX_KINK_M, kinked, smoothed_surge_parts, station_hydrographs, station_product, station_records, station_surge_model, tc_hours, tc_input_levels, trial_root)
import storm_tide_product as stp  # noqa: E402
from storm_tide_hydrograph import gaussian_shape, shape_kink  # noqa: E402
from tide_prediction import consistent_version_flag, remove_annual_means  # noqa: E402
from tide_statistics import high_waters  # noqa: E402

HOURS = np.arange(24 * 30, dtype=float)


def _local_maxima(tide: np.ndarray) -> np.ndarray:
    return np.flatnonzero((tide[1:-1] > tide[:-2]) & (tide[1:-1] >= tide[2:])) + 1


def test_high_waters_drop_a_low_water_bump_and_keep_a_lesser_high_water() -> None:
    m2 = 2 * np.pi / 12.42
    # Shallow-water tide: an M4 overtide above a quarter of M2 puts a bump into every low water.
    shallow = 4.0 * np.cos(m2 * HOURS) + 1.5 * np.cos(2 * m2 * HOURS)
    every, prominent = _local_maxima(shallow), high_waters(shallow, 3600.0)
    assert len(every) > len(prominent)
    assert len(prominent) == pytest.approx(len(HOURS) / 12.42, abs=2)
    # Mixed tide: the lesser high water is weak but sits well above the low waters.
    k1 = 2 * np.pi / 23.93
    mixed = 0.5 * np.cos(m2 * HOURS) + 0.45 * np.cos(k1 * HOURS)
    assert len(high_waters(mixed, 3600.0)) == len(_local_maxima(mixed))


def test_series_end_cycles_are_not_skew_surges() -> None:
    # Mixed tide starting just after its higher high water: a first cycle from index 0 would read the
    # diurnal inequality as a skew surge.
    tide = 0.5 * np.cos(2 * np.pi / 12.42 * (HOURS + 2)) + 0.4 * np.cos(2 * np.pi / 23.93 * (HOURS + 2))
    hw = high_waters(tide, 3600.0)
    skew = skew_surges(tide, hw, tide[hw])
    assert np.isnan(skew[[0, -1]]).all()
    assert np.nanmax(np.abs(skew)) < 0.05


def test_clusters_split_by_hours_between_high_waters_not_by_cycle_count() -> None:
    s = np.zeros(2000)
    s[[100, 104, 112]] = [1.0, 2.0, 3.0]
    semidiurnal = np.arange(2000) * 12.42
    diurnal = np.arange(2000) * 24.84
    # 4 then 8 cycles apart: 50 and 99 h on a semidiurnal coast (two storms), 99 and 199 h on a diurnal one (three)
    assert len(cluster_excesses(s, semidiurnal)[1]) == 2
    assert len(cluster_excesses(s, diurnal)[1]) == 3


def test_high_waters_count_one_per_cycle_for_double_high_waters_and_mid_range_bumps() -> None:
    m2 = 2 * np.pi / 12.42
    t = np.arange(0.0, 24 * 30, 1 / 6)
    cycles = t[-1] / 12.42
    # Double high water: an M4 at its trough under the M2 crest splits the crest in two (~3.5 h apart).
    double = np.cos(m2 * t) - 0.4 * np.cos(2 * m2 * t + 0.2)
    # Mid-range bump: M4 + M6 overtides put a maximum at ~40 % of the range on the flank.
    bump = np.cos(m2 * t) + 0.2 * np.cos(2 * m2 * t + 0.52) + 0.3 * np.cos(3 * m2 * t + 0.52)
    for tide in (double, bump):
        assert len(_local_maxima(tide)) > 1.8 * cycles
        assert len(high_waters(tide, 600.0)) == pytest.approx(cycles, abs=2)


def test_version_flag_grows_to_a_neighbour_on_the_same_artefact_unless_a_gauge_vetoes() -> None:
    lonlat = np.array([[0.0, 0.0], [0.03, 0.0], [5.0, 0.0]])
    mh22 = np.array([2.54, 2.37, 2.37])
    mh14 = np.array([1.20, 1.20, 1.20])
    assert consistent_version_flag(mh22, mh14, lonlat).tolist() == [True, True, False]
    veto = np.array([[0.05, 0.0]])
    assert consistent_version_flag(mh22, mh14, lonlat, veto).tolist() == [True, False, False]


def test_idw_power_weights_the_nearest_station_more() -> None:
    cell = np.radians([[0.0, 0.0]])
    stations = np.radians([[0.0, 0.01], [0.0, 0.03]])
    values = np.array([1.0, 0.0])
    p2, p3 = (_idw_nearest_k(cell, stations, values, 2, p)[0] for p in (2.0, 3.0))
    assert p2 == pytest.approx(0.9)
    assert p3 == pytest.approx(27 / 28)


def test_station_ratio_needs_three_gauges() -> None:
    gauges = pd.DataFrame({"lat": [0.0, 0.1, 0.2, 40.0], "lon": [0.0, 0.0, 0.0, 0.0],
                           "ratio_fes": [3.0, 3.0, 3.0, 1.1], "calibrate": True})
    stations = pd.DataFrame({"lat": [0.05, -40.0], "lon": [0.0, 0.0]})
    r = station_ratios(stations, gauges)
    assert r.r_idw.iloc[0] == pytest.approx(3.0)
    assert np.isnan(r.r_idw.iloc[1]) and r.r_neighbours.iloc[1] == 0


def test_tc_dominated_gauges_calibrate_station_r_only_with_their_switch(monkeypatch) -> None:
    gauges = pd.DataFrame({"lat": [0.0, 0.1, 0.2, 0.3], "lon": 0.0, "ratio_fes": [1.0, 1.0, 1.0, 5.0],
                           "calibrate": [True, True, True, False]})
    stations = pd.DataFrame({"lat": [0.15], "lon": [0.0]})
    monkeypatch.setattr(stp, "RATIO_CALIBRATE_TC", False)
    assert station_ratios(stations, gauges).r_idw.iloc[0] == pytest.approx(1.0)
    monkeypatch.setattr(stp, "RATIO_CALIBRATE_TC", True)
    assert station_ratios(stations, gauges).r_idw.iloc[0] > 1.0


def test_gauges_behind_a_land_wall_leave_station_r_only_over_sea(monkeypatch) -> None:
    # three gauges ~110 km east of the station, a wall of land from 6 S to 6 N between them
    gauges = pd.DataFrame({"lat": [-0.1, 0.0, 0.1], "lon": 1.0, "ratio_fes": 2.0, "calibrate": True})
    stations = pd.DataFrame({"lat": [0.0], "lon": [0.0]})
    land = np.array([box(0.45, -6.0, 0.55, 6.0)])
    monkeypatch.setattr(stp, "SPREAD_OVER_SEA", False)
    assert station_ratios(stations, gauges, land).r_idw.iloc[0] == pytest.approx(2.0)
    monkeypatch.setattr(stp, "SPREAD_OVER_SEA", True)
    over_sea = station_ratios(stations, gauges, land)
    assert np.isnan(over_sea.r_idw.iloc[0]) and over_sea.r_neighbours.iloc[0] == 0
    short_wall = np.array([box(0.45, -6.0, 0.55, 1.0)])
    km = stp.neighbours_within(gauges[["lon", "lat"]].to_numpy(), np.array([[0.0, 0.0]]), 400.0, short_wall)[1][0]
    assert len(km) == 3 and 200.0 < km.min() < 400.0  # around the wall's end at 1 N, not 111 km straight


def test_station_r_left_out_matches_a_rebuild_without_that_gauge() -> None:
    gauges = pd.DataFrame({"lat": [0.0, 0.5, 1.0, 1.5], "lon": 0.0, "ratio_fes": [1.0, 2.0, 3.0, 4.0],
                           "calibrate": True}, index=[10, 11, 12, 13])
    stations = pd.DataFrame({"lat": [0.2, 1.2], "lon": [0.0, 0.0]})
    loo = station_ratios(stations, gauges, leave_out=np.array([10, 13])).r_idw.to_numpy()
    assert loo[0] == pytest.approx(station_ratios(stations.iloc[[0]], gauges.drop(index=10)).r_idw.iloc[0])
    assert loo[1] == pytest.approx(station_ratios(stations.iloc[[1]], gauges.drop(index=13)).r_idw.iloc[0])


def test_a_higher_idw_power_pulls_station_r_to_the_nearest_gauge(monkeypatch) -> None:
    gauges = pd.DataFrame({"lat": [0.0, 1.0, 2.0], "lon": 0.0, "ratio_fes": [2.0, 1.0, 1.0], "calibrate": True})
    stations = pd.DataFrame({"lat": [0.1], "lon": [0.0]})
    r = {}
    for power in (1, 2, 3):
        monkeypatch.setattr(stp, "RATIO_IDW_POWER", power)
        r[power] = station_ratios(stations, gauges).r_idw.iloc[0]
    assert 1.0 < r[1] < r[2] < r[3] < 2.0


def test_gtsm_surge_loses_each_years_mean_only_with_its_switch(monkeypatch) -> None:
    n = 2 * 8784  # 1979 and 1980 (leap year) from 1979-01-01
    series = np.where(np.arange(n) < 8760, 300, 500).astype(np.int16)[None, :]  # mm
    loaded = [({7: 0}, np.arange(n), series)]
    start = np.datetime64("1979-01-01T00:00")
    assert np.allclose(stp.record_surge(loaded, 7, n, start), 0.0)
    monkeypatch.setattr(stp, "DEMEAN_GTSM", False)
    assert set(np.unique(stp.record_surge(loaded, 7, n, start))) == {0.3, 0.5}


def test_a_capped_shape_keeps_rp100_within_reach_of_a_heavy_tailed_record() -> None:
    rng = np.random.default_rng(0)
    s = rng.normal(0.0, 0.1, 20 * 705)
    s[rng.choice(len(s), 40, replace=False)] = 0.3 + 0.2 * rng.pareto(1.0, 40)  # a shape-1 tail
    hw = np.arange(len(s)) * 12.42
    open_model = surge_model(s, hw, 20)
    capped = surge_model(s, hw, 20, max_shape=stp.REFERENCE_MAX_SHAPE)
    assert open_model["shape"] > stp.REFERENCE_MAX_SHAPE == capped["shape"]
    assert skew_level(capped, 100) < skew_level(open_model, 100)


def test_ratio_covariate_recovers_a_power_law_and_falls_back_to_it() -> None:
    s10 = np.array([0.1, 0.2, 0.5, 1.0, 2.0])
    gauges = pd.DataFrame({"skew_gtsmfes_m": s10, "ratio_fes": 1.03 * s10 ** -0.32, "calibrate": True})
    slope, intercept = ratio_covariate(gauges)
    assert slope == pytest.approx(-0.32) and np.exp(intercept) == pytest.approx(1.03)
    model = {"sorted": np.linspace(0.0, 1.0, 100)}
    st = {"r_idw": np.nan, "r_covariate": (slope, intercept)}
    with patch("storm_tide_product.skew_level", return_value=0.1):
        assert station_ratio(st, model) == pytest.approx(1.03 * 0.1 ** -0.32)
        assert station_ratio({**st, "r_idw": 1.2}, model) == 1.2


def test_storm_tide_source_picks_the_files() -> None:
    cfg = {"paths": {"root": "/p", "hydromt_data_catalog": "snakemake_workflow/config/data_catalog_gfm.yml"},
           "boundary_conditions": {"storm_tide_source": "gfm_product", "storm_tide_product_dir": "/p/product"}}
    assert storm_tide_levels_path(cfg, "/p/COAST-RP.nc") == Path("/p/product/GFM_storm_tide_levels.nc")
    assert storm_tide_hydrograph_path(cfg) == Path("/p/product/GFM_storm_tide_hydrographs.nc")
    cfg["boundary_conditions"]["storm_tide_source"] = "coast_rp"
    assert storm_tide_levels_path(cfg, "/p/COAST-RP.nc") == Path("/p/COAST-RP.nc")
    assert storm_tide_hydrograph_path(cfg) == Path("/p/inputs/COAST_HG/COAST-HG_RP100.nc")
    cfg["boundary_conditions"]["storm_tide_source"] = "coastrp"
    with pytest.raises(ValueError):
        storm_tide_hydrograph_path(cfg)


def test_blended_model_averages_quantiles_and_gpd_parameters() -> None:
    a = {"sorted": np.linspace(0.0, 1.0, 101), "u": 0.9, "p_u": 0.1, "shape": 0.1, "scale": 0.2, "theta": 0.5}
    b = {"sorted": np.linspace(1.0, 3.0, 51), "u": 2.8, "p_u": 0.1, "shape": -0.1, "scale": 0.4, "theta": 0.7}
    m = blended_model(np.vstack([model_vector(a), model_vector(b)]), np.array([0.75, 0.25]))
    assert len(m["sorted"]) == len(BLEND_QUANTILES)
    assert m["sorted"][0] == pytest.approx(0.25) and m["sorted"][-1] == pytest.approx(1.5)
    assert m["shape"] == pytest.approx(0.05) and m["theta"] == pytest.approx(0.55)


def test_export_levels_appends_the_coastline_nodes(tmp_path: Path) -> None:
    coast = xr.Dataset({f"storm_tide_rp_{rp:04d}": ("stations", [1.0, 2.0]) for rp in RPS},
                       coords={"station_id": ("stations", ["a", "b"]), "station_x_coordinate": ("stations", [0.0, 1.0]),
                               "station_y_coordinate": ("stations", [50.0, 50.0])})
    coast.to_netcdf(tmp_path / "coast_rp.nc")
    lev = pd.DataFrame({"station_id": ["a", "b"], "level_source": ["product", None], "r": [1.1, np.nan],
                        "atlas": ["fes2022", "fes2022"], "gpd_shape": [0.1, np.nan],
                        **{f"rp{rp}_m": [3.0, np.nan] for rp in RPS}, **{c: [True, False] for c in FLAG_COLUMNS}})
    nodes = pd.DataFrame({"lon": [0.5], "lat": [50.1], "atlas": ["fes2014"], "gpd_shape": [0.05],
                          **{f"rp{rp}_m": [4.0] for rp in RPS}, **{c: [True] for c in FLAG_COLUMNS}},
                         index=pd.Index([7], name="node"))
    export_levels(lev, tmp_path / "coast_rp.nc", tmp_path / "levels.nc", nodes)
    with xr.open_dataset(tmp_path / "levels.nc") as ds:
        assert ds.station_id.values.tolist() == ["a", "b", "node_7"]
        assert ds.storm_tide_rp_0100.values.tolist() == [3.0, 2.0, 4.0]
        assert ds.level_source.values.tolist() == ["product", "coast_rp", NODE_LEVEL_SOURCE]
        assert ds.station_x_coordinate.values[2] == 0.5
        assert ds.flag_fallback_r.values.tolist() == [1, 0, 1]


def test_export_levels_keeps_failed_stations_marked_with_coast_rp_levels(tmp_path: Path) -> None:
    coast = xr.Dataset({f"storm_tide_rp_{rp:04d}": ("stations", [1.0, 2.0]) for rp in RPS},
                       coords={"station_id": ("stations", ["a", "b"]), "station_x_coordinate": ("stations", [0.0, 1.0]),
                               "station_y_coordinate": ("stations", [50.0, 50.0])})
    coast.to_netcdf(tmp_path / "coast_rp.nc")
    lev = pd.DataFrame({"station_id": ["a", "b"], "level_source": ["product", FAILED_LEVEL_SOURCE], "r": [1.1, np.nan],
                        "atlas": ["fes2022", "fes2022"], "gpd_shape": [0.1, np.nan],
                        **{f"rp{rp}_m": [3.0, np.nan] for rp in RPS}, **{c: [True, False] for c in FLAG_COLUMNS}})
    export_levels(lev, tmp_path / "coast_rp.nc", tmp_path / "levels.nc")
    with xr.open_dataset(tmp_path / "levels.nc") as ds:
        assert ds.storm_tide_rp_0100.values.tolist() == [3.0, 2.0]
        assert ds.level_source.values.tolist() == ["product", FAILED_LEVEL_SOURCE]


def test_running_mean_ignores_missing_hours_and_the_row_ends() -> None:
    w = np.full((1, 40), 0.5)
    w[0, 20:23] = np.nan
    out = running_mean(w, 13)[0]
    assert np.allclose(out, 0.5)


def test_slr_lookup_takes_the_nearest_value_inside_the_open_one_degree_box() -> None:
    slr_lonlat = np.array([[0.9, 0.9], [1.0, 0.0], [0.5, 0.5], [0.2, 0.0]])
    slr_mm = np.array([100.0, 200.0, 300.0, np.nan])
    station = np.array([[0.0, 0.0], [10.0, 10.0]])
    # [1.0, 0.0] lies on the box edge, [0.2, 0.0] has no value
    assert nearest_slr_m(slr_lonlat, slr_mm, station)[0] == pytest.approx(0.3)
    assert np.isnan(nearest_slr_m(slr_lonlat, slr_mm, station)[1])


def test_global_mean_slr_weights_grid_points_by_area() -> None:
    # one point per 1-degree latitude row of a regular grid: polar rows cover less ocean
    lat = np.arange(-89.5, 90.0, 1.0)
    values = np.where(np.abs(lat) > 60, 1.0, 0.0)
    assert values.mean() == pytest.approx(60 / 180)
    assert area_mean(values, lat) == pytest.approx(1 - np.sin(np.radians(60)), abs=1e-3)
    assert area_mean(np.append(values, np.nan), np.append(lat, 0.0)) == pytest.approx(area_mean(values, lat))


def test_profile_likelihood_peaks_at_the_sample_shape() -> None:
    x = genpareto.rvs(0.2, scale=0.3, size=1000, random_state=np.random.default_rng(1))
    prof = profile_loglik(x, SHAPE_GRID)
    assert SHAPE_GRID[np.argmax(prof)] == pytest.approx(0.2, abs=0.03)
    assert np.isfinite(prof).all()


def test_effective_count_is_one_for_identical_stations_and_n_for_independent_ones() -> None:
    rng = np.random.default_rng(6)
    series = rng.normal(size=40)
    assert stp.effective_count(np.tile(series, (5, 1))) == pytest.approx(1.0)
    assert stp.effective_count(rng.normal(size=(5, 4000))) == pytest.approx(5.0, rel=0.05)


def test_pooled_shape_draws_peak_at_the_pooled_shape_and_widen_for_correlated_pools() -> None:
    lonlat = np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]])
    profiles = -((SHAPE_GRID[None, :] - 0.1) / 0.1) ** 2 * np.ones((3, 1))
    rng = np.random.default_rng(7)
    same = np.tile(rng.normal(size=40), (3, 1))
    shape, probs_same, n_same = stp.pooled_shape_draws(lonlat, profiles, same, lonlat[:1], radius_km=300.0)
    _, probs_indep, n_indep = stp.pooled_shape_draws(lonlat, profiles, rng.normal(size=(3, 4000)), lonlat[:1],
                                                     radius_km=300.0)
    assert shape[0] == pytest.approx(0.1) and SHAPE_GRID[np.argmax(probs_same[0])] == pytest.approx(0.1)
    assert n_same[0] == pytest.approx(1.0) and n_indep[0] > 2.5
    spread = [np.sqrt(np.sum(p[0] * (SHAPE_GRID - 0.1) ** 2)) for p in (probs_same, probs_indep)]
    assert spread[0] > spread[1]


def test_ratio_log_sd_takes_nearby_gauges_and_the_fallback_gauges_median() -> None:
    gauges = np.array([[0.0, 0.0], [0.1, 0.0], [20.0, 0.0], [40.0, 0.0]])
    err = np.array([0.1, -0.1, 0.5, 0.3])
    fallback = np.array([False, False, False, True])
    query = np.array([[0.05, 0.0], [10.0, 50.0], [0.05, 0.0]])
    sd = stp.ratio_log_sd(gauges, err, fallback, query, np.array([False, False, True]), radius_km=100.0)
    assert sd[0] == pytest.approx(stp.MAD_TO_SD * 0.1)
    assert sd[1] == pytest.approx(stp.MAD_TO_SD * 0.1)  # none near: median of the IDW gauges |0.1, 0.1, 0.5|
    assert sd[2] == pytest.approx(stp.MAD_TO_SD * 0.3)


class _NoResampling:
    def __init__(self, seed) -> None:
        pass

    def integers(self, lo, hi, n):
        return np.arange(n)

    def choice(self, a, p=None):
        return a[np.argmax(p)]

    def normal(self, *args):
        return 0.0


def _band_station():
    st, g, th, years = _synthetic_station()
    t10 = np.cos(2 * np.pi * np.arange(6 * 24 * 400) / 6 / 12.42)
    base = {**st, "pooled_shape": 0.1, "tc": None, "coast_rp": np.zeros(len(RPS))}
    row, *_ = station_product(base, g, th, t10, years)
    sample = stp._station_fit(base, g, th, years)[3]
    return base, row, sample, t10


def test_level_band_collapses_to_the_level_without_resampling() -> None:
    base, row, sample, t10 = _band_station()
    probs = (SHAPE_GRID == 0.1).astype(float)
    with patch.object(stp.np.random, "default_rng", _NoResampling):
        band = stp.level_band({**base, "shape_probs": probs, "r_log_sd": 0.0}, sample, row["r"], t10, None, n_boot=2)
    for rp in RPS:
        assert band[f"rp{rp}_p05_m"] == pytest.approx(row[f"rp{rp}_m"], abs=0.002)
        assert band[f"rp{rp}_p95_m"] == pytest.approx(row[f"rp{rp}_m"], abs=0.002)


def test_level_band_brackets_the_level_and_widens_with_return_period() -> None:
    base, row, sample, t10 = _band_station()
    probs = np.exp(-((SHAPE_GRID - 0.1) / 0.05) ** 2)
    st = {**base, "shape_probs": probs / probs.sum(), "r_log_sd": 0.1}
    band = stp.level_band(st, sample, row["r"], t10, None, n_boot=100)
    width = np.array([band[f"rp{rp}_p95_m"] - band[f"rp{rp}_p05_m"] for rp in RPS])
    assert all(band[f"rp{rp}_p05_m"] < row[f"rp{rp}_m"] < band[f"rp{rp}_p95_m"] for rp in RPS)
    assert (np.diff(width) > 0).all()
    assert band == stp.level_band(st, sample, row["r"], t10, None, n_boot=100)


def test_station_product_writes_a_band_only_with_shape_probs() -> None:
    st, g, th, years = _synthetic_station()
    t10 = np.cos(2 * np.pi * np.arange(6 * 24 * 400) / 6 / 12.42)
    base = {**st, "pooled_shape": 0.1, "tc": None, "coast_rp": np.zeros(len(RPS))}
    assert "rp100_p05_m" not in station_product(base, g, th, t10, years)[0]
    with patch.object(stp, "BAND_BOOTSTRAPS", 20):
        row = station_product({**base, "shape_probs": (SHAPE_GRID == 0.1).astype(float), "r_log_sd": 0.05},
                              g, th, t10, years)[0]
    assert np.isfinite(row["rp100_p05_m"]) and np.isfinite(row["rp100_p95_m"])


def test_pooled_shapes_sum_the_profiles_within_the_radius() -> None:
    def profile(c, weight=1.0):
        return -weight * (SHAPE_GRID - c) ** 2
    # two stations 50 km apart (the second with ten times the information), one 2,000 km away
    lonlat = np.array([[0.0, 0.0], [0.45, 0.0], [18.0, 0.0]])
    profiles = np.vstack([profile(0.4), profile(0.1, 10.0), profile(-0.1)])
    query = np.vstack([lonlat, [[90.0, 0.0]]])
    shapes = pooled_shapes(lonlat, profiles, query, radius_km=300.0)
    assert shapes[0] == shapes[1] == pytest.approx(round((0.4 + 1.0) / 11.0, 2))
    assert shapes[2] == pytest.approx(-0.1)
    assert np.isnan(shapes[3])


def _synthetic_station(n_years: int = 20, seed: int = 0):
    hours = np.arange(n_years * 8766)
    th = np.cos(2 * np.pi * hours / 12.42)
    rng = np.random.default_rng(seed)
    g = rng.normal(0.0, 0.02, len(hours))
    # a heavy-tailed surge at every high water, small enough to pass the despike
    hw = high_waters(th, 3600.0)
    g[hw] += genpareto.rvs(0.5, scale=0.005, size=len(hw), random_state=rng)
    years = 1950 + hours // 8766
    return {"station": 0, "atlas": "fes2022", "mhws_m": 1.0, "r": 1.0}, g, th, years


def _yearly_storms(th):
    hours = np.arange(len(th))
    g = np.random.default_rng(1).normal(0.0, 0.01, len(th))
    hw = high_waters(th, 3600.0)
    for k, year in enumerate(range(0, len(th) - 8765, 8766)):
        centre = hw[np.searchsorted(hw, year + 4000)]
        near = slice(centre - 100, centre + 101)
        g[near] += (0.5 + 0.02 * k) * np.exp(-np.log(2.0) * ((hours[near] - centre) / 9.0) ** 2)
    return g


def test_station_fit_has_no_shape_cap_and_takes_the_pooled_shape() -> None:
    st, g, th, years = _synthetic_station()
    row, _, _, _ = station_surge_model(st, g, th, years)
    assert row["gpd_shape"] == row["gpd_shape_mle"] > 0.35
    row, model, _, _ = station_surge_model({**st, "pooled_shape": 0.12}, g, th, years)
    assert model["shape"] == pytest.approx(0.12) and row["gpd_shape_mle"] > 0.35
    row, _, _, _ = station_surge_model({**st, "pooled_shape": np.nan}, g, th, years)
    assert row["gpd_shape"] == row["gpd_shape_mle"]


def test_fixed_r_of_one_ignores_the_gauge_ratio_inputs() -> None:
    st, g, th, years = _synthetic_station()
    plain, _, plain_corrected, _ = station_surge_model(st, g, th, years)
    gauge_inputs = {**st, "r_idw": 1.8, "r_covariate": (-0.3, 0.5)}
    row, _, corrected, _ = station_surge_model(gauge_inputs, g, th, years)
    assert row["r"] == plain["r"] == 1.0
    assert skew_level(corrected, 100) == pytest.approx(skew_level(plain_corrected, 100))
    scaled_row, _, scaled_corrected, _ = station_surge_model({k: v for k, v in gauge_inputs.items() if k != "r"},
                                                             g, th, years)
    assert scaled_row["r"] == 1.8 and skew_level(scaled_corrected, 100) > skew_level(corrected, 100)


def test_cyclone_mask_drops_the_masked_cycles_from_the_fit() -> None:
    st, g, th, years = _synthetic_station()
    storm = np.arange(5000, 5049)
    g[storm] += 3.0  # a step, not a spike: despike keeps it
    open_row, open_model, _, _ = station_surge_model(st, g, th, years)
    row, model, _, _ = station_surge_model({**st, "tc_hours": storm}, g, th, years)
    assert open_row["tc_masked_share"] == 0.0 and 0.0 < row["tc_masked_share"] < 0.001
    assert len(model["sorted"]) < len(open_model["sorted"])
    assert open_model["sorted"].max() > 2.5 > model["sorted"].max()


def _ratio_gauge(tmp_path: Path, gauge_extra=None) -> dict:
    """A gauge recording GTSM's surge on the station tide (+ gauge_extra) over 20 years from RECORD_START."""
    st, g, th, _ = _synthetic_station()
    n = len(th)
    # no yearly mean, which the gauge record loses and GTSM keeps; the store holds millimetres
    g = np.round(remove_annual_means(np.arange(n), th + g, stp.RECORD_START) - th, 3)
    times = stp.RECORD_START + np.arange(n).astype("timedelta64[h]")
    store = tmp_path / "store"
    store.mkdir()
    pd.DataFrame({"gtsm_index": [7]}).to_parquet(store / "stations.parquet")
    np.save(store / "time.npy", times.astype("datetime64[ns]"))
    np.save(store / "series.npy", np.rint(g * 1000).astype(np.int16)[None, :])
    obs = th + g + (0.0 if gauge_extra is None else gauge_extra)
    (tmp_path / "records").mkdir()
    np.savez(tmp_path / "records" / "gauge.npz", t=times.astype("datetime64[s]"), z=obs.astype(np.float64))
    t10 = np.interp(np.arange(0, 60 * 24, 1 / 6), np.arange(60 * 24), th[:60 * 24])  # 60 days at 10 min
    bases = []
    for k, column in enumerate((th, np.zeros(n), t10, np.zeros(len(t10)))):
        bases.append(tmp_path / f"b{k}.npy")
        np.save(bases[-1], np.asarray(column, dtype=np.float64)[:, None])
    return {"records": tmp_path / "records", "store": store, "bases": {"fes2022": tuple(bases)},
            "site": {"file_name": "gauge", "gtsm_index": 7, "hc_gauge": np.array([1.0 + 0j]), "atlas": "fes2022",
                     "hc": np.array([1.0 + 0j]), "pooled_shape": 0.1, "tc_hours": None}}


def test_gauge_ratio_is_one_where_the_gauge_records_gtsm_on_the_station_tide(tmp_path: Path) -> None:
    inp = _ratio_gauge(tmp_path)
    row = stp.gauge_ratios([inp["site"]], inp["records"], inp["store"], inp["bases"], 1).iloc[0]
    assert row.ratio_fes == pytest.approx(1.0, abs=0.01)
    assert row.ratio_shape == 0.1 and row.n_years == 20 and row.first_year == stp.RECORD_FIRST_YEAR


def test_gauge_ratio_masks_the_cyclone_cycles_on_the_gauge_side_too(tmp_path: Path) -> None:
    storm = np.zeros(20 * 8766)
    storm[5000:5009] = 3.0  # a cyclone the gauge records and GTSM misses
    inp = _ratio_gauge(tmp_path, storm)
    open_row = stp.gauge_ratios([inp["site"]], inp["records"], inp["store"], inp["bases"], 1).iloc[0]
    masked = {**inp["site"], "tc_hours": np.arange(4990, 5060)}
    row = stp.gauge_ratios([masked], inp["records"], inp["store"], inp["bases"], 1).iloc[0]
    assert open_row.ratio_fes > 1.05
    assert row.ratio_fes == pytest.approx(1.0, abs=0.01) and 0.0 < row.tc_masked_share < 0.001
    # the COAST-RP_TC reference keeps the cyclone: a TC-dominated gauge's extremes are its cyclones
    assert row[f"gauge_rp{stp.REFERENCE_RP}_m"] == open_row[f"gauge_rp{stp.REFERENCE_RP}_m"]


def test_tc_dominated_station_takes_its_gtsm_event_shape() -> None:
    st, _, th, years = _synthetic_station()
    g = _yearly_storms(th)
    t10 = np.cos(2 * np.pi * np.arange(6 * 24 * 400) / 6 / 12.42)
    tc = np.linspace(30.0, 50.0, len(RPS))
    base, _, info, _, _, _ = station_product({**st, "tc": None, "coast_rp": np.zeros(len(RPS))}, g, th, t10, years)
    row, hyd, tc_info, _, _, _ = station_product({**st, "tc": tc, "coast_rp": np.zeros(len(RPS))}, g, th, t10, years)
    assert row["tc_dominant_rp100"] and row["rp100_m"] > base["rp100_m"]
    assert {i["shape_source"] for i in tc_info} == {i["shape_source"] for i in info} == {"gtsm_events"}
    assert np.nanmax(hyd, axis=1) == pytest.approx([row[f"rp{rp}_m"] for rp in RPS], abs=1e-3)


def test_surge_shape_uses_hours_beyond_the_window_and_survives_the_record_ends() -> None:
    hours = np.arange(2000.0)
    g = 0.4 + 0.3 * np.sin(hours / 40.0)
    centres = np.array([300, 800, 1300])
    for c, lag in zip(centres, (-9, 0, 10)):
        g += 2.0 * np.exp(-(((hours - c - lag) / 8.0) ** 2))
    shape, negative_m = smoothed_surge_parts(g, centres, 72)
    assert (negative_m == 0.0).all() and len(shape) == 2 * 72 * 6 + 1 and shape[72 * 6] == pytest.approx(1.0)
    ends = np.abs(np.arange(len(shape)) - 72 * 6) > 50 * 6
    # the slow background alone changes by 0.3 / 40 per hour, the surge maximum is about 2 m
    assert np.abs(np.diff(shape))[ends[1:]].max() < 0.3 / 40.0 / 6.0
    cut = g[centres[0] - 72:centres[0] + 73]
    edge, _ = smoothed_surge_parts(cut, np.array([72]), 72)
    assert np.isfinite(edge).all() and np.abs(np.diff(edge)).max() < 0.02


def test_kink_limits_spare_small_kinks_and_large_real_surges() -> None:
    steps = np.abs(np.arange(-432, 433)) / 6.0
    sharp = np.clip(1.0 - steps / 3.0, 0.0, 1.0)  # slope change 11% of the peak
    broad = np.clip(1.0 - steps / 12.0, 0.0, 1.0)  # 3%
    assert kinked(sharp, 1.0) and not kinked(sharp, 0.3)
    assert not kinked(broad, 5.0)


def test_long_surge_station_hydrographs_span_the_72_h_window() -> None:
    st, _, th, years = _synthetic_station()
    g = _yearly_storms(th) + 1.2  # the level never falls to MSL: every annual maximum outlasts +-72 h
    t10 = np.cos(2 * np.pi * np.arange(6 * 24 * 400) / 6 / 12.42)
    levels = {rp: 4.0 + 0.3 * j for j, rp in enumerate(RPS)}
    hyd, info, parts = station_hydrographs(st, g, th, t10, years, levels, broken_surge=False)
    assert hyd.shape == (len(RPS), 2 * 72 * 6 + 1) and np.isfinite(hyd).all()
    assert parts.shape == (len(RPS), 2, hyd.shape[1]) and np.isfinite(parts).all()
    assert (hyd[:, [0, -1]] > 0).all()
    assert {i["half_window_hr"] for i in info} == {72}
    assert hyd.max(axis=1) == pytest.approx([levels[rp] for rp in RPS], abs=1e-3)


def test_events_without_surge_take_the_gaussian_and_peak_at_the_centre() -> None:
    st, _, th, years = _synthetic_station()
    g = _yearly_storms(th)
    t10 = np.cos(2 * np.pi * np.arange(6 * 24 * 400) / 6 / 12.42)
    levels = {rp: 3.0 + 0.3 * j for j, rp in enumerate(RPS)}
    _, info, _ = station_hydrographs(st, g, th, t10, years, levels, broken_surge=False)
    noise = np.random.default_rng(0).normal(0.0, 0.001, len(g))  # millimetres, as at the GTSM resolution
    hyd, noise_info, noise_parts = station_hydrographs(st, noise, th, t10, years, levels, broken_surge=False)
    assert {i["shape_source"] for i in info} == {"gtsm_events"}
    assert noise_info[-1]["shape_source"] == "kink_gaussian"
    centre = hyd.shape[1] // 2
    for j, i in enumerate(noise_info):
        assert np.nanmax(hyd[j]) == pytest.approx(levels[i["rp"]], abs=1e-3)
        if i["shape_source"] == "kink_gaussian":
            assert abs(int(np.nanargmax(hyd[j])) - centre) <= 6
            # the nodes blend what the hydrograph used: the Gaussian and no negative surge
            assert np.allclose(noise_parts[j, 0], gaussian_shape(8.0, 72.0)) and (noise_parts[j, 1] == 0).all()
            assert shape_kink(hyd[j][np.isfinite(hyd[j])]) < MAX_KINK_M


def test_tc_shift_reaches_the_tc_levels() -> None:
    assert tc_input_levels({"tc": np.array([1.0, 2.0]), "tc_shift_m": 0.2}) == pytest.approx([1.2, 2.2])
    assert tc_input_levels({"tc": None}) is None


def test_trial_root_interpolates_a_rising_bias_and_otherwise_takes_the_nearest_trial() -> None:
    trials = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    assert trial_root(trials, np.array([-0.25, -0.15, -0.05, 0.05, 0.15])) == pytest.approx(0.25)
    assert trial_root(trials, np.array([0.1, 0.2, 0.3, 0.4, 0.5])) == 0.0  # clamped to the range
    assert trial_root(trials, np.array([-0.2, -0.03, -0.03, 0.1, 0.2])) == pytest.approx(0.1)


def test_loo_basin_fit_leaves_the_basin_out_and_falls_back_to_all_gauges() -> None:
    trials = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    # each gauge's error rises with the shift; its zero sits at the gauge's own 'true' shift
    true = {"NA": 0.3, "WP": 0.1, "SP": 0.2}
    basin = np.array(["NA", "NA", "NA", "WP", "WP", "SP"])
    err = trials[:, None] - np.array([true[b] for b in basin])[None, :]
    per, all_value = loo_basin_fit(trials, err, basin)
    assert all_value == pytest.approx(np.median([0.3, 0.3, 0.3, 0.1, 0.1, 0.2]))
    assert per["NA"] == pytest.approx(0.1)  # median of WP, WP, SP
    assert per["WP"] == pytest.approx(0.3)  # median of NA x3, SP
    assert per["SP"] == pytest.approx(0.3)
    assert per.get("EP", all_value) == all_value
    lone, lone_all = loo_basin_fit(trials, err[:, :3], basin[:3])
    assert lone["NA"] == lone_all == pytest.approx(0.3)


def test_total_level_of_a_constant_tide_is_the_skew_surge_level() -> None:
    model = {"sorted": np.linspace(-0.5, 0.5, 1001), "u": 0.4, "p_u": 0.1, "shape": 0.0, "scale": 0.1, "theta": 1.0,
             "cycles_per_yr": 705.0}
    z = total_level(model, np.array([1.0]), np.array([1.0]), 705.0, 100)
    assert z == pytest.approx(1.0 + skew_level(model, 100), abs=1e-6)


def _ibtracs(path: Path, rows: list[tuple]) -> Path:
    header = "SID,ISO_TIME,BASIN,LAT,LON,WMO_WIND,USA_WIND\n ,Year-Month-Day,,degrees_north,degrees_east,kts,kts\n"
    path.write_text(header + "".join(",".join(map(str, r)) + "\n" for r in rows))
    return path


def test_station_basins_keep_the_north_atlantic_code(tmp_path: Path) -> None:
    path = _ibtracs(tmp_path / "ibtracs.csv", [("a", "1990-09-01 00:00:00", "NA", 25.0, -80.0, 50, " "),
                                               ("a", "1990-09-01 06:00:00", "NA", 25.5, -80.5, 60, " "),
                                               ("b", "1990-09-02 00:00:00", "EP", 24.0, -82.0, 40, " ")])
    assert station_basins(np.array([[-80.2, 25.2], [0.0, 0.0]]), path).tolist() == ["NA", "none"]


def test_tc_hours_take_storms_with_wind_or_without_any_wind_on_record(tmp_path: Path) -> None:
    path = _ibtracs(tmp_path / "ibtracs.csv", [("weak", "1950-01-02 00:00:00", "SI", -20.0, 50.0, 20, " "),
                                               ("strong", "1950-01-03 00:00:00", "SI", -20.0, 50.0, 40, " "),
                                               ("old", "1950-01-05 00:00:00", "SI", -20.0, 50.0, " ", " ")])
    stations = pd.DataFrame({"lat": [-20.5, 40.0], "lon": [50.0, 0.0]}, index=[3, 4])
    hours = tc_hours(stations, 24 * 30, path, np.datetime64("1950-01-01T00:00"), half_hr=1)
    assert list(hours) == [3]
    assert hours[3].tolist() == [47, 48, 49, 95, 96, 97]


def test_station_flags() -> None:
    flags = station_flags([0.25, 0.1, np.nan], [True, False, False], [False, True, False])
    assert list(flags.columns) == list(FLAG_COLUMNS)
    assert flags.to_numpy().tolist() == [[True, True, False], [False, False, True], [False, False, False]]


def test_station_records_join_the_early_and_main_surge_stores(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(stp, "DEMEAN_GTSM", False)  # the join alone
    start = np.datetime64("1950-01-01T00:00")
    n_hours = 48
    for name, first, values in (("early", start, [1.0] * 12 + [2.0] * 12),
                                ("main", start + np.timedelta64(24, "h"), [3.0] * 24)):
        store = tmp_path / name
        store.mkdir()
        pd.DataFrame({"gtsm_index": [7]}).to_parquet(store / "stations.parquet")
        np.save(store / "time.npy", (first + np.arange(24).astype("timedelta64[h]")).astype("datetime64[ns]"))
        np.save(store / "series.npy", (np.array(values) * 1000).astype(np.int16)[None, :])
    bases = []
    for k, n in enumerate((n_hours, n_hours, 6, 6)):
        bases.append(tmp_path / f"b{k}.npy")
        np.save(bases[-1], np.full((n, 1), 1.0 if k in (0, 2) else 0.0))
    st = {"station": 0, "atlas": "fes2022", "gtsm_index": 7, "hc": np.array([1.0 + 0j])}
    (_, g, th, t10, years), = station_records([st], [tmp_path / "early", tmp_path / "main"], {"fes2022": bases}, start)
    assert g.tolist() == [1.0] * 12 + [2.0] * 12 + [3.0] * 24
    assert th.tolist() == [1.0] * n_hours and t10.tolist() == [1.0] * 6
    assert years[0] == 1950 and len(years) == n_hours


def test_tc_shift_fit_applies_the_all_basin_shift_and_reports_the_basin_left_out_fits(tmp_path: Path) -> None:
    import prepare_storm_tide_product as prep
    stations = pd.DataFrame({"lon": [-80.0, 120.0, 0.0], "lat": [25.0, 20.0, 50.0]})
    gauges = pd.DataFrame({"lon": [-80.05, 120.05, 0.0, 60.0], "lat": [25.0, 20.0, 50.0, 0.0],
                           "station_class": ["tc_dominated", "tc_dominated", "no_tc", "tc_dominated"],
                           "calibrate": [False, False, True, False], "ratio_fes": [1.1, 1.2, 1.0, 1.0],
                           "skew_gtsmfes_m": [0.5, 0.6, 0.4, 0.3], "n_years": 30, "first_year": 1990,
                           "last_year": 2019, "gauge_rp100_m": [2.3, 3.1, 1.0, 1.0]},
                          index=["us", "cn", "uk", "far"])
    todo = [{"station": k, "tc": None} for k in range(3)]
    trials = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    # station RP100 = 2.0 / 3.0 + shift: zero bias at 0.3 (us) and 0.1 (cn)
    levels = pd.DataFrame([2.0 + trials, 3.0 + trials], columns=list(trials))
    with patch("storm_tide_product.trial_levels", return_value=levels) as tl, \
            patch("storm_tide_product.station_basins", return_value=np.array(["NA", "WP"], dtype=object)):
        shift = prep.tc_shift_fit(prep._Paths(tmp_path, tmp_path), stations, todo, gauges, tmp_path,
                                              [], None, 1)
    assert [i["station"] for i in tl.call_args[0][0]] == [0, 1]  # "far" has no station within 25 km
    assert shift == pytest.approx(0.2)
    table = pd.read_csv(tmp_path / "tc_shifts.csv", keep_default_na=False)
    assert table.basin.tolist() == ["all", "NA", "WP"] and table.gauges.tolist() == [2, 1, 1]
    assert table.shift_m.tolist() == pytest.approx([0.2, 0.1, 0.3])


def _records_without_series(chunk, *args, **kwargs):
    return ((st, None, None, None, None) for st in chunk)


def test_a_station_whose_numbers_fail_is_reported_and_a_read_error_stops_the_stage() -> None:
    import storm_tide_product as stp

    def profile(st, *_):
        if st["station"] == 2:
            raise ValueError("no excess above the threshold")
        return 0, np.zeros(len(SHAPE_GRID))

    def unreadable(*_):
        raise OSError(5, "Input/output error")

    chunk = [{"station": k} for k in (1, 2, 3)]
    with patch("storm_tide_product.station_records", _records_without_series), \
            patch("storm_tide_product.shape_profile", profile):
        out, failed = stp._profile_task((chunk, [], {}, None))
    assert [s for s, *_ in out] == [1, 3] and failed == [(2, "ValueError: no excess above the threshold")]
    with patch("storm_tide_product.station_records", _records_without_series), \
            patch("storm_tide_product.station_product", unreadable), pytest.raises(OSError):
        stp._station_task((chunk, [], {}, None))


def test_failed_stations_are_logged_with_their_count_and_ids(caplog: pytest.LogCaptureFixture) -> None:
    import storm_tide_product as stp
    with caplog.at_level(logging.WARNING, logger="storm_tide_product"):
        stp._report_failures([(4, "ValueError: x"), (9, "IndexError: y")], "station", "have no shape profile")
    assert "failed station 4: ValueError: x" in caplog.text
    assert "2 station(s) failed and have no shape profile: [4, 9]" in caplog.text


def test_node_constants_cache_holds_only_for_its_own_nodes(tmp_path: Path) -> None:
    from prepare_storm_tide_product import fes_constants_cached
    path = tmp_path / "node_fes_constants.npz"
    nodes = np.array([[0.0, 50.0], [1.0, 51.0]])
    np.savez(path, fes2022=np.zeros((1, 2)), fes2014=np.zeros((1, 2)))  # no node positions in it
    computed = []

    def constants(model: float, lonlat: np.ndarray) -> np.ndarray:
        computed.append(len(lonlat))
        return model + lonlat[:, :1] * np.ones((1, 2))

    models = {"fes2022": 1.0, "fes2014": 2.0}
    with patch("tide_prediction.grouped_constants", side_effect=constants):
        first = fes_constants_cached(path, models, nodes)
        again = fes_constants_cached(path, models, nodes)
        more = fes_constants_cached(path, models, np.vstack([nodes, [[2.0, 52.0]]]))
    assert computed == [2, 2, 3, 3]
    assert all(np.array_equal(first[a], again[a]) for a in models)
    assert more["fes2014"].shape == (3, 2) and more["fes2014"][2, 0] == 4.0


def test_node_mhws_cache_holds_only_for_its_own_nodes(tmp_path: Path) -> None:
    from prepare_storm_tide_product import fes_mhws_cached
    path = tmp_path / "node_fes_mhws.npz"
    nodes = np.array([[0.0, 50.0], [1.0, 51.0]])
    computed = []

    def mhws(bases: tuple, hc: np.ndarray, workers: int) -> np.ndarray:
        computed.append(len(hc))
        return hc[:, 0].real + 0.5

    hc = {"fes2022": np.array([[2.0], [3.0]], dtype=complex), "fes2014": np.array([[1.0], [1.5]], dtype=complex)}
    bases = {a: (None, None, "re", "im") for a in hc}
    with patch("storm_tide_product.nodal_mhws", side_effect=mhws):
        first = fes_mhws_cached(path, bases, hc, nodes, 1)
        again = fes_mhws_cached(path, bases, hc, nodes, 1)
        other = fes_mhws_cached(path, bases, {a: v[:1] for a, v in hc.items()}, nodes[:1], 1)
    assert computed == [2, 2, 1, 1]
    assert first["fes2022"].tolist() == again["fes2022"].tolist() == [2.5, 3.5] and other["fes2014"].tolist() == [1.5]


def test_a_coastline_node_takes_fes2014_on_its_own_mhws_not_its_stations_atlas() -> None:
    from prepare_storm_tide_product import node_atlas
    # A basin head (Cobequid Bay: FES2022 MHWS 14.5 m, FES2014 7.2 m) and its mouth 100 km away,
    # whose FES2022 is right: only the head switches, whatever atlas the nearest station has.
    lonlat = np.array([[-63.5, 45.37], [-64.8, 45.1]])
    mhws = {"fes2022": np.array([14.5, 5.0]), "fes2014": np.array([7.2, 4.8])}
    assert node_atlas(mhws, lonlat, np.empty((0, 2))).tolist() == ["fes2014", "fes2022"]


def test_a_coastline_node_hydrograph_rides_its_own_tide_and_peaks_at_its_level() -> None:
    from storm_tide_product import N_STEPS, node_hydrographs
    # A macrotidal head (amplitude 7 m) whose stations carry a Gaussian surge and a small set-down:
    # the node keeps its own 14 m range and reaches its own RP level.
    t10 = 7.0 * np.cos(2 * np.pi * np.arange(6 * 24 * 40) / 6 / 12.42)
    parts = np.zeros((2, len(RPS), 2, N_STEPS))
    parts[:, :, 0], parts[:, :, 1] = gaussian_shape(8.0, 72.0), -0.1
    ratios, weights, fallback = np.full((2, len(RPS)), 0.9), np.array([0.7, 0.3]), np.full(len(RPS), 0.9)
    levels = 8.0 + 0.2 * np.arange(len(RPS))
    hyd = node_hydrographs(t10, 7.0, levels, parts, ratios, weights, fallback)
    assert hyd.max(axis=1) == pytest.approx(levels, abs=1e-3)
    assert (np.ptp(hyd, axis=1) > 13.0).all()
    # Stations without a hydrograph at a return period: the Gaussian and the fallback share stand in.
    parts[:, 3] = np.nan
    assert node_hydrographs(t10, 7.0, levels, parts, ratios, weights, fallback)[3].max() == pytest.approx(levels[3], abs=1e-3)


def test_hydrographs_pack_to_int16_millimetres_and_refuse_levels_beyond_the_range() -> None:
    from storm_tide_product import HYDROGRAPH_FILL, pack_hydrographs
    packed = pack_hydrographs(np.array([1.2344, -8.6006, np.nan]))
    assert packed.dtype == np.int16 and packed.tolist() == [1234, -8601, HYDROGRAPH_FILL]
    with pytest.raises(ValueError, match="int16"):
        pack_hydrographs(np.array([40.0]))


def test_hydrograph_file_appends_the_coastline_nodes_and_its_readers_decode_millimetres(tmp_path: Path) -> None:
    from event_volume import load_coast_hg
    from storm_tide_product import N_STEPS, export_hydrographs, pack_hydrographs
    lev = pd.DataFrame({"station_id": ["a", "b"], "lon": [10.0, 10.5], "lat": [50.0, 50.2]})
    hyd = np.full((2, len(RPS), N_STEPS), np.nan, dtype=np.float32)
    hyd[0] = np.linspace(-1.0, 2.0, N_STEPS)  # station b has no hydrograph
    nodes = pd.DataFrame({"lon": [10.1, 10.2, 10.3], "lat": [50.05, 50.1, 50.15]})
    node_hyd = pack_hydrographs(np.linspace(0.0, 3.0, N_STEPS)[None, None, :] + 0.1 * np.arange(3)[:, None, None]
                                + np.zeros((3, len(RPS), N_STEPS)))
    dest = tmp_path / "hydrographs.nc"
    export_hydrographs(lev, hyd, dest, nodes, node_hyd)
    with xr.open_dataset(dest) as ds:
        assert ds.station_id.values.tolist() == ["a", "b", "node_0", "node_1", "node_2"]
        values = ds["storm_tide_hydrograph"].sel(return_period=100).values
    assert np.isnan(values[1]).all() and np.abs(values[0] - hyd[0, 0]).max() <= 0.00051  # 1 mm steps, float32 decode
    assert np.abs(values[4] - (np.linspace(0.0, 3.0, N_STEPS) + 0.2)).max() <= 0.00051
    lonlat, series, dt_s = load_coast_hg(dest, (10.0, 50.0, 10.3, 50.15), return_period=100)
    assert dt_s == 600.0 and len(series) == 4  # the station without a hydrograph is left out


def test_a_coastline_node_blends_the_stations_on_its_own_side_of_an_isthmus() -> None:
    from storm_tide_product import water_neighbours
    land = np.array([box(-66.0, 45.0, -62.0, 45.1)])  # a 300 km isthmus between two basins
    stations = np.array([[-64.0, 45.15], [-64.0, 44.60], [-64.3, 44.50]])  # one across it, two on the node's side
    node = np.array([[-64.0, 44.98]])  # 19 km from the first in a straight line, 42-58 km from the others
    nb, km = water_neighbours(node, stations, land, 3, 1)
    assert nb[0, :2].tolist() == [1, 2] and (km[0, :2] < 70).all()  # 42 and 58 km in a straight line
    assert np.isinf(km[0, 2])  # the way round the isthmus is longer than NODE_WATER_KM


def test_node_water_stations_cache_holds_only_for_its_own_nodes_and_stations(tmp_path: Path) -> None:
    import geopandas as gpd
    from prepare_storm_tide_product import node_water_stations
    land_path = tmp_path / "land.gpkg"
    gpd.GeoDataFrame(geometry=[box(0.0, 0.0, 1.0, 1.0)], crs=4326).to_file(land_path)
    nodes, stations = np.array([[2.0, 0.5], [2.5, 0.5]]), np.array([[3.0, 0.5]])
    calls = []

    def neighbours(points, st, land, k, workers):
        calls.append((len(points), len(st)))
        return np.zeros((len(points), k), np.int64), np.ones((len(points), k))

    path = tmp_path / "node_water_stations.npz"
    with patch("storm_tide_product.water_neighbours", side_effect=neighbours):
        node_water_stations(path, nodes, stations, land_path, 1, 1)
        node_water_stations(path, nodes, stations, land_path, 1, 1)
        node_water_stations(path, nodes, np.vstack([stations, [[3.5, 0.5]]]), land_path, 1, 1)
    assert calls == [(2, 1), (2, 2)]


class _InlinePool:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, items):
        return map(fn, items)


def test_station_hydrographs_at_the_product_levels_are_the_builds() -> None:
    from storm_tide_product import station_hydrographs_at_levels
    st, _, th, years = _synthetic_station()
    st = {**st, "tc": None, "coast_rp": np.full(len(RPS), 3.0)}
    t10 = np.cos(2 * np.pi * np.arange(6 * 24 * 400) / 6 / 12.42)
    clean = _yearly_storms(th)
    broken = clean + np.where(np.arange(len(clean)) % 1000 == 0, 2.5, 0.0)  # GTSM_QA jumps: COAST-RP, Gaussian
    for g, sources in ((clean, {"gtsm_events"}), (broken, {"gtsm_qa_gaussian"})):
        row, hyd, info, _, _, parts = station_product(st, g, th, t10, years)
        levels = {rp: row[f"rp{rp}_m"] for rp in RPS}
        again, again_info, again_parts = station_hydrographs_at_levels({**st, "levels_m": levels}, g, th, t10, years)
        assert {i["shape_source"] for i in info} == sources and again_info == info
        assert np.array_equal(again, hyd, equal_nan=True) and np.array_equal(again_parts, parts, equal_nan=True)


def test_node_hydrographs_on_given_levels_land_on_their_rows_for_both_atlases(tmp_path: Path) -> None:
    import storm_tide_product as stp
    steps = np.arange(6 * 24 * 40)
    bases = {}
    for a in ("fes2022", "fes2014"):
        bases[a] = (None, None, tmp_path / f"{a}_re.npy", tmp_path / f"{a}_im.npy")
        np.save(bases[a][2], np.cos(2 * np.pi * steps / 6 / 12.42)[:, None])
        np.save(bases[a][3], np.sin(2 * np.pi * steps / 6 / 12.42)[:, None])
    parts = np.zeros((2, len(RPS), 2, stp.N_STEPS))
    parts[:, :, 0] = gaussian_shape(8.0, 72.0)
    np.save(tmp_path / "parts.npy", parts)
    np.save(tmp_path / "ratios.npy", np.full((2, len(RPS)), 0.9))
    todo = [{"node": k, "atlas": a, "hc": np.array([amp + 0j]), "neighbours": np.array([0, 1]),
             "weights": np.array([0.5, 0.5]), "mhws_m": amp, "levels_m": 1.5 * amp + 0.1 * np.arange(len(RPS))}
            for k, (a, amp) in enumerate((("fes2014", 3.0), ("fes2022", 1.0), ("fes2014", 2.0)))]
    hyd = np.full((3, len(RPS), stp.N_STEPS), stp.HYDROGRAPH_FILL, dtype=np.int16)
    with patch("storm_tide_product.process_pool", lambda workers: _InlinePool()):
        stp.build_node_hydrographs(todo, bases, 1, tmp_path / "parts.npy", tmp_path / "ratios.npy", hyd)
    for n in todo:
        h = hyd[n["node"]] / 1000.0
        assert h.max(axis=1) == pytest.approx(n["levels_m"], abs=1e-3)
        assert (np.ptp(h, axis=1) > 1.9 * n["mhws_m"]).all()  # each node rides its own tide


def _hydrograph_rebuild(tmp_path: Path, station_factor: float = 1.0, ratio: float = 0.9, node_factor: float = 1.0,
                        rebuild: dict | None = None):
    """Run run_hydrographs (or rebuild_hydrographs with `rebuild`) on a two-station (one failed),
    three-node product with the heavy steps stubbed."""
    import prepare_storm_tide_product as prep
    import storm_tide_product as stp
    paths = prep._Paths(tmp_path / "product", tmp_path / "cache")
    paths.gauges.mkdir(parents=True)
    paths.cache.mkdir()
    rp_cols = {f"rp{rp}_m": [2.0 + 0.1 * j, np.nan] for j, rp in enumerate(RPS)}
    pd.DataFrame({"station": [0, 1], "station_id": ["a", "b"], "gtsm_index": [3, 4], "lon": [0.0, 1.0],
                  "lat": [50.0, 51.0]}).to_csv(paths.stations, index=False)
    pd.DataFrame({"station_id": ["a", "b"], "lon": [0.0, 1.0], "lat": [50.0, 51.0],
                  "level_source": ["product", FAILED_LEVEL_SOURCE], "atlas": ["fes2022", None], "mhws_m": [1.0, np.nan],
                  "tide_factor": [1.0, 1.0], "tide_gauges": [0, 0], **rp_cols},
                 index=pd.Index([0, 1], name="station")).to_parquet(paths.levels)
    nodes = pd.DataFrame({"lon": [0.1, 0.2, 0.3], "lat": [50.0] * 3, "atlas": ["fes2022", "fes2014", "fes2022"],
                          "tide_factor": [1.0, 1.1, 1.0], "tide_gauges": [0, 1, 0], "nearest_station_km": [5.0, 6.0, 7.0],
                          "stations_through_water": [True, True, False],
                          **{f"rp{rp}_m": [3.0 + 0.1 * j] * 3 for j, rp in enumerate(RPS)}})
    nodes.to_parquet(paths.node_levels)
    ratios = np.full((2, len(RPS)), np.nan, dtype=np.float32)
    ratios[0] = 0.9
    np.save(paths.tide_ratios, ratios)
    np.save(paths.hydrographs, np.zeros((2, len(RPS), stp.N_STEPS), np.float32))
    pd.DataFrame({"x": [0.0]}).to_parquet(paths.gauges / "gauges.parquet")
    pd.DataFrame({"lon": [0.0], "lat": [50.0]}).to_parquet(paths.tide_gauges)
    for p in (paths.surge_models, paths.tide_links_stations, paths.tide_links_nodes, paths.constants, paths.mhws,
              paths.coastline_nodes, paths.node_constants, paths.node_mhws, paths.node_water_stations):
        p.write_bytes(b"")
    for store in (paths.gtsm_stations, paths.gtsm_stations_early):
        store.mkdir(parents=True)
        (store / "series.npy").write_bytes(b"")
    atlas = {"hc": {a: np.ones((2, 1), complex) for a in ("fes2022", "fes2014")},
             "mhws": {a: np.ones(2) for a in ("fes2022", "fes2014")}, "use14": np.array([False, False]),
             "tide_factor": np.array([station_factor, 1.0]), "tide_gauges": np.array([0, 0]),
             "fes2022_ok_lonlat": np.empty((0, 2))}
    seen = {}

    def stations_built(todo, stores, bases, hyd, parts, workers, start):
        seen["stations"] = todo
        for t in todo:
            hyd[t["station"]] = t["levels_m"][100]
            parts[t["station"]] = 0.0
        return [{"station": t["station"], "rp": rp, "tide_level_ratio": ratio} for t in todo for rp in t["levels_m"]
                if np.isfinite(t["levels_m"][rp])]

    def nodes_built(todo, bases, workers, parts_path, ratios_path, hyd, scale_m=stp.HYDROGRAPH_SCALE_M):
        seen["nodes"], seen["node_ratios"] = todo, np.load(ratios_path)
        for n in todo:
            hyd[n["node"]] = stp.pack_hydrographs(np.full((len(n["levels_m"]), stp.N_STEPS), n["levels_m"][:, None]),
                                                  scale_m)

    fields = {k: nodes[k].to_numpy() for k in prep.NODE_FIELDS}
    fields["tide_factor"] = fields["tide_factor"] * node_factor
    node_todo = [{"node": j} for j in range(3)]
    seen["levels"] = {p.name: p.read_bytes() for p in (paths.levels, paths.node_levels)}
    catalog = type("Catalog", (), {"get_source": lambda self, name: type("Source", (), {"path": str(tmp_path)})()})()
    with patch.object(prep, "load_data_catalog", return_value=catalog), \
            patch.object(prep, "_bases"), patch.object(prep.tp, "ensure_local_fes"), \
            patch.object(prep.tp, "fes2022_model"), patch.object(prep.tp, "fes2014_model"), \
            patch.object(prep, "station_atlas", return_value=atlas), \
            patch.object(prep, "node_inputs", return_value=(nodes[["lon", "lat"]], node_todo, fields)), \
            patch.object(stp, "build_station_hydrographs", stations_built), \
            patch.object(stp, "build_node_hydrographs", nodes_built):
        cfg = {"storm_tide_product": {"workers": 1, "cache_dir": str(paths.cache)},
               "boundary_conditions": {"storm_tide_product_dir": str(paths.root)}}
        if rebuild is None:
            prep.run_hydrographs(cfg)
        else:
            prep.rebuild_hydrographs(cfg, **rebuild)
    return paths, seen


def test_hydrograph_rebuild_keeps_the_levels_and_rewrites_every_hydrograph(tmp_path: Path) -> None:
    from boundaries import PRODUCT_HYDROGRAPHS_FILENAME
    root = tmp_path / "product"
    paths, seen = _hydrograph_rebuild(tmp_path)
    assert seen["levels"] == {p.name: p.read_bytes() for p in (paths.levels, paths.node_levels)}
    assert [t["station"] for t in seen["stations"]] == [0]  # the failed station keeps no hydrographs
    assert seen["stations"][0]["levels_m"][100] == pytest.approx(2.5)
    assert seen["nodes"][1]["levels_m"].tolist() == pytest.approx([3.0 + 0.1 * j for j in range(len(RPS))])
    hyd = np.load(paths.hydrographs)
    assert (hyd[0] == pytest.approx(2.5)) and np.isnan(hyd[1]).all()
    assert np.load(paths.node_hydrographs)[2, 5, 0] == 3500
    with xr.open_dataset(root / PRODUCT_HYDROGRAPHS_FILENAME) as ds:
        assert ds.sizes["stations"] == 5 and float(ds.storm_tide_hydrograph[4, 5, 0]) == pytest.approx(3.5)
    assert not list(root.glob("*.part*"))


def test_hydrograph_rebuild_refuses_caches_or_shares_that_no_longer_give_the_levels(tmp_path: Path) -> None:
    from boundaries import PRODUCT_HYDROGRAPHS_FILENAME
    with pytest.raises(ValueError, match="tide_factor"):
        _hydrograph_rebuild(tmp_path / "factor", station_factor=1.05)
    with pytest.raises(ValueError, match="tide-at-peak"):
        _hydrograph_rebuild(tmp_path / "ratio", ratio=0.8)
    with pytest.raises(ValueError, match="coastline nodes"):
        _hydrograph_rebuild(tmp_path / "node", node_factor=1.01)
    for case in ("factor", "ratio", "node"):
        root = tmp_path / case / "product"
        assert not np.load(root / "hydrographs.npy").any()  # the previous build's, untouched
        assert not list(root.glob("*.part*")) and not (root / PRODUCT_HYDROGRAPHS_FILENAME).exists()


def test_hydrographs_on_other_levels_go_to_their_own_directory_and_skip_missing_levels(tmp_path: Path) -> None:
    from boundaries import PRODUCT_HYDROGRAPHS_FILENAME
    station_levels = np.full((2, len(RPS)), np.nan)
    station_levels[0] = [4.0 + 0.1 * j for j in range(len(RPS))]
    station_levels[0, RPS.index(25)] = np.nan  # a return period without a level
    node_levels = np.full((3, len(RPS)), 5.0)
    dest = tmp_path / "other"
    paths, seen = _hydrograph_rebuild(tmp_path, rebuild={"dest": dest, "station_levels": station_levels,
                                                         "node_levels": node_levels})
    assert [t["station"] for t in seen["stations"]] == [0]
    assert np.isnan(seen["stations"][0]["levels_m"][25]) and seen["stations"][0]["levels_m"][100] == pytest.approx(4.5)
    assert (seen["nodes"][2]["levels_m"] == 5.0).all()
    assert not np.load(paths.hydrographs).any()  # the product's own files untouched
    assert not (paths.root / PRODUCT_HYDROGRAPHS_FILENAME).exists()
    assert np.load(dest / "hydrographs.npy")[0] == pytest.approx(4.5)
    assert (dest / PRODUCT_HYDROGRAPHS_FILENAME).exists() and (dest / "node_hydrographs.npy").exists()


def test_hydrographs_on_other_return_periods_keep_the_products_shares_where_it_has_them(tmp_path: Path) -> None:
    import xarray as xr
    from boundaries import PRODUCT_HYDROGRAPHS_FILENAME
    rps = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)  # RFA v2's: RP1, RP20, RP200 new, no RP25, RP250
    station_levels = np.full((2, len(rps)), np.nan)
    station_levels[0] = [4.0 + 0.1 * j for j in range(len(rps))]
    dest = tmp_path / "other"
    paths, seen = _hydrograph_rebuild(tmp_path, ratio=0.9, rebuild={
        "dest": dest, "station_levels": station_levels, "node_levels": np.full((3, len(rps)), 5.0), "rps": rps})
    assert list(seen["stations"][0]["levels_m"]) == list(rps)
    assert seen["node_ratios"].shape == (2, len(rps))
    np.testing.assert_allclose(seen["node_ratios"][0], 0.9)  # the product's at shared RPs, rebuilt at new ones
    assert np.isnan(seen["node_ratios"][1, rps.index(20)])  # the failed station built none
    with xr.open_dataset(dest / PRODUCT_HYDROGRAPHS_FILENAME) as ds:
        assert list(ds.return_period.values) == list(rps)
    assert np.load(paths.tide_ratios).shape == (2, len(RPS))  # the product's own table untouched
    with pytest.raises(ValueError, match="other return periods"):
        _hydrograph_rebuild(tmp_path / "nodest", rebuild={"rps": rps})


def test_station_hydrographs_at_other_return_periods_match_production_at_the_shared_ones() -> None:
    from storm_tide_product import station_hydrographs_at_levels
    st, _, th, years = _synthetic_station()
    st = {**st, "tc": None, "coast_rp": np.full(len(RPS), 3.0)}
    t10 = np.cos(2 * np.pi * np.arange(6 * 24 * 400) / 6 / 12.42)
    g = _yearly_storms(th)
    row, hyd, _, _, _, _ = station_product(st, g, th, t10, years)
    rps = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
    levels = {rp: row[f"rp{rp}_m"] if rp in RPS else row["rp10_m"] + 0.01 * rp ** 0.5 for rp in rps}
    again, info, _ = station_hydrographs_at_levels({**st, "levels_m": levels}, g, th, t10, years)
    assert again.shape == (len(rps), hyd.shape[1]) and [i["rp"] for i in info] == list(rps)
    for j, rp in enumerate(rps):
        assert np.nanmax(again[j]) == pytest.approx(levels[rp], abs=1e-4)  # peaks at its level, new RPs too
        if rp in RPS:
            np.testing.assert_array_equal(again[j], hyd[RPS.index(rp)])


def test_hydrograph_file_step_is_the_finest_that_holds_the_levels() -> None:
    import storm_tide_product as stp
    assert stp.hydrograph_scale_m(30.0) == stp.HYDROGRAPH_SCALE_M
    assert stp.hydrograph_scale_m(44.0) == 0.002
    with pytest.raises(ValueError, match="beyond every"):
        stp.hydrograph_scale_m(400.0)
    with pytest.raises(ValueError, match="int16"):
        stp.pack_hydrographs(np.array([44.0]))  # the product's 1 mm step still refuses it


def test_hydrographs_on_levels_beyond_the_mm_range_keep_them_at_a_coarser_step(tmp_path: Path) -> None:
    import xarray as xr
    from boundaries import PRODUCT_HYDROGRAPHS_FILENAME
    from event_volume import GENERATOR_VARIABLE
    station_levels = np.full((2, len(RPS)), np.nan)
    station_levels[0] = [4.0 + 0.1 * j for j in range(len(RPS))]
    station_levels[0, -1] = 44.25  # as RFA v2 publishes at Atchafalaya Bay, RP1000
    node_levels = np.full((3, len(RPS)), 5.0)
    node_levels[1, -1] = 42.23
    dest = tmp_path / "other"
    _hydrograph_rebuild(tmp_path, rebuild={"dest": dest, "station_levels": station_levels, "node_levels": node_levels})
    with xr.open_dataset(dest / PRODUCT_HYDROGRAPHS_FILENAME) as ds:
        var = ds[GENERATOR_VARIABLE]
        assert var.encoding["scale_factor"] == 0.002
        assert float(var.sel(return_period=RPS[-1]).isel(stations=3).max()) == pytest.approx(42.23, abs=0.001)
        assert float(var.sel(return_period=100).isel(stations=2).max()) == pytest.approx(5.0, abs=0.001)


def test_station_hydrographs_leave_a_return_period_without_a_level_empty() -> None:
    from storm_tide_product import station_hydrographs_at_levels
    st, _, th, years = _synthetic_station()
    st = {**st, "tc": None, "coast_rp": np.full(len(RPS), 3.0)}
    t10 = np.cos(2 * np.pi * np.arange(6 * 24 * 400) / 6 / 12.42)
    g = _yearly_storms(th)
    row, hyd, info, _, _, parts = station_product(st, g, th, t10, years)
    levels = {rp: row[f"rp{rp}_m"] for rp in RPS}
    levels[250] = np.nan
    again, again_info, again_parts = station_hydrographs_at_levels({**st, "levels_m": levels}, g, th, t10, years)
    k = RPS.index(250)
    assert np.isnan(again[k]).all() and np.isnan(again_parts[k]).all()
    assert np.array_equal(np.delete(again, k, axis=0), np.delete(hyd, k, axis=0), equal_nan=True)
    assert again_info == [i for i in info if i["rp"] != 250]


def test_a_gtsm_store_missing_a_gauge_point_is_extracted_again(tmp_path: Path) -> None:
    import prepare_storm_tide_product as prep
    assert not prep._store_covers(tmp_path, [7])
    np.save(tmp_path / "series.npy", np.zeros((1, 3), dtype=np.int16))
    pd.DataFrame({"gtsm_index": [7]}).to_parquet(tmp_path / "stations.parquet")
    assert prep._store_covers(tmp_path, [7, 7])
    assert not prep._store_covers(tmp_path, [7, 8])


def test_node_band_offsets_blend_the_stations_offsets_over_those_with_a_band() -> None:
    from prepare_storm_tide_product import node_band_offsets
    lev = pd.DataFrame({f"rp{rp}_m": [1.0, 2.0, 3.0] for rp in RPS})
    for rp in RPS:
        lev[f"rp{rp}_p05_m"] = [0.8, 1.6, np.nan]
        lev[f"rp{rp}_p95_m"] = [1.5, 2.5, np.nan]
    nodes = [{"neighbours": np.array([0, 1, 2]), "weights": np.array([1.0, 3.0, 5.0])},
             {"neighbours": np.array([2]), "weights": np.array([1.0])}]
    out = node_band_offsets(nodes, lev)
    assert out[(100, "rp100_p05_m")][0] == pytest.approx((1 * -0.2 + 3 * -0.4) / 4)
    assert out[(100, "rp100_p95_m")][0] == pytest.approx(0.5)
    assert np.isnan(out[(100, "rp100_p05_m")][1])


def test_spread_land_reads_the_land_only_with_the_over_sea_switch(tmp_path) -> None:
    import geopandas as gpd

    path = tmp_path / "land.gpkg"
    gpd.GeoDataFrame(geometry=[box(0.0, 0.0, 1.0, 1.0)], crs="EPSG:4326").to_file(path, driver="GPKG")
    with patch.object(stp, "SPREAD_OVER_SEA", True):
        assert len(stp.spread_land(path)) == 1
    with patch.object(stp, "SPREAD_OVER_SEA", False):
        assert stp.spread_land(path) is None
