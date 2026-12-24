"""studies/coastal_rfa/rfa.py on synthetic points, levels and hydrographs."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "studies" / "coastal_rfa"))
import rfa  # noqa: E402


def _coast(n: int = 50, spacing_deg: float = 0.009):
    return np.zeros(n), np.arange(n) * spacing_deg  # ~1 km apart along a meridian


def test_ln_rp_interpolation_is_exact_for_a_gumbel_line():
    rps = np.array(rfa.RFA_RPS, dtype=float)
    levels = (1.0 + 0.3 * np.log(rps))[None, :]
    out = rfa.interp_ln_rp(levels, rfa.RFA_RPS, (25, 250))
    np.testing.assert_allclose(out[0], 1.0 + 0.3 * np.log([25, 250]))


def test_neighbour_pairs_are_unique_ordered_and_within_range():
    lon, lat = _coast()
    pairs = rfa.neighbour_pairs(lon, lat, max_km=1.5)
    assert (pairs.i < pairs.j).all()
    assert not pairs.duplicated(["i", "j"]).any()
    assert pairs.distance_km.max() <= 1.5
    assert len(pairs) == len(lon) - 1  # second neighbours lie 2 km away


def test_jump_cause_takes_setup_before_record_type_before_region():
    pairs = pd.DataFrame({"i": [0, 0, 0, 0], "j": [1, 2, 3, 4]})
    setup = np.array([0, 1, 0, 0, 0])
    record = np.array(["gtsm", "gesla", "gesla", "gtsm", "gtsm"])
    region = np.array(["a", "b", "b", "b", "a"])
    assert list(rfa.jump_cause(pairs, setup, record, region)) == ["setup class", "record type", "1° region", "none"]


def test_decreasing_rows_flags_only_falling_curves():
    levels = np.array([[1.0, 1.1, 1.2], [1.0, 0.9, 1.2], [1.0, 1.0, 1.0]])
    assert list(rfa.decreasing_rows(levels)) == [False, True, False]


def test_match_within_takes_the_median_of_points_in_range():
    lon, lat = _coast(5)
    values = np.arange(5, dtype=float)[:, None]
    med, count = rfa.match_within(rfa.ball_tree(lon, lat), values, [0.0, 50.0], [lat[2], 0.0], radius_km=1.5)
    assert count.tolist() == [3, 0]
    assert med[0, 0] == 2.0 and np.isnan(med[1, 0])


def test_gaussian_smooth_keeps_a_constant_and_damps_a_step():
    lon, lat = _coast(41)
    tree = rfa.ball_tree(lon, lat)
    np.testing.assert_allclose(rfa.gaussian_smooth(tree, np.full(41, 2.0), lon, lat, 2.0), 2.0)
    step = np.where(np.arange(41) < 20, 0.0, 1.0)
    smooth = rfa.gaussian_smooth(tree, step, lon, lat, 2.0)
    assert np.abs(np.diff(smooth)).max() < np.abs(np.diff(step)).max()
    assert np.all(np.diff(smooth) >= -1e-12)


def test_gaussian_smooth_of_columns_equals_smoothing_each_column():
    lon, lat = _coast(41)
    tree = rfa.ball_tree(lon, lat)
    values = np.column_stack([np.arange(41.0), np.where(np.arange(41) < 20, 0.0, 1.0)])
    both = rfa.gaussian_smooth(tree, values, lon, lat, 2.0)
    for k in range(2):
        np.testing.assert_allclose(both[:, k], rfa.gaussian_smooth(tree, values[:, k], lon, lat, 2.0))


def test_monotone_in_rp_never_falls_and_keeps_rising_curves():
    levels = np.array([[1.0, 1.2, 1.4], [1.0, 1.3, 1.1]])
    out = rfa.monotone_in_rp(levels)
    np.testing.assert_array_equal(out[0], levels[0])
    np.testing.assert_array_equal(out[1], [1.0, 1.3, 1.3])


def test_rescaling_reproduces_the_product_hydrograph_and_shift_keeps_its_shape():
    t = np.arange(-432, 433) / 6.0
    tide = 1.5 * np.cos(2 * np.pi * t / 12.42)
    negative = np.full_like(t, -0.05)
    shape = np.exp(-0.5 * (t / 8.0) ** 2)
    hydrograph = tide + negative + 0.8 * shape
    base, a = rfa.split_hydrograph(hydrograph, shape, negative, tide_peak_m=1.5)
    assert abs(a - 0.8) < 1e-9
    back, a_back = rfa.rescaled(base, shape, hydrograph.max())
    np.testing.assert_allclose(back, hydrograph, atol=1e-6)
    higher, a_high = rfa.rescaled(base, shape, hydrograph.max() + 0.5)
    assert a_high > a_back and abs(higher.max() - hydrograph.max() - 0.5) < 1e-6
    shifted = rfa.shifted(hydrograph, hydrograph.max() + 0.5)
    np.testing.assert_allclose(shifted - hydrograph, 0.5)
    # A shift raises the low tides too, a rescale leaves them in place.
    assert rfa.event_measures(shifted, 1 / 6)["mean_level_m"] > rfa.event_measures(higher, 1 / 6)["mean_level_m"]


def test_epoch_offset_is_the_2011_to_2020_part_of_the_2020_offset():
    np.testing.assert_allclose(rfa.epoch_offset_m(np.array([0.049])), 0.049 * 8.5 / 15.0)


def test_coast_walk_keeps_a_constant_and_never_crosses_between_separate_coasts():
    lon_a, lat_a = _coast(30)
    lon = np.concatenate([lon_a, lon_a + 0.05])  # a parallel shore ~5.5 km away, beyond edge_km
    lat = np.concatenate([lat_a, lat_a])
    walk, step_var = rfa.coast_walk(lon, lat, edge_km=1.5)
    np.testing.assert_allclose(rfa.walk_smooth(walk, np.full(60, 2.0), 10), 2.0)
    values = np.r_[np.zeros(30), np.ones(30)]
    np.testing.assert_array_equal(rfa.walk_smooth(walk, values, 50), values)
    step = np.where(np.arange(30) < 15, 0.0, 1.0)
    smooth = rfa.walk_smooth(walk[:30, :30], step, rfa.walk_steps(step_var[:30], 2.0))
    assert np.abs(np.diff(smooth)).max() < 1.0
    assert np.all(np.diff(smooth) >= -1e-12)


def test_source_comparison_summarises_differences_per_point_kind_and_skips_missing_levels() -> None:
    import compare_sources as cs

    kind = cs.point_kind(np.array(["1", "2", "node_0", "node_1"], dtype=object))
    assert list(kind) == ["station", "station", "node", "node"]
    diff = np.array([[0.1, 0.2], [0.3, np.nan], [-0.1, -0.2], [np.nan, np.nan]])
    s = cs.difference_summary(diff, kind, [10, 100]).set_index(["return_period", "points"])
    assert s.loc[("RP10", "all"), "n"] == 3 and s.loc[("RP10", "all"), "n_without"] == 1
    assert np.isclose(s.loc[("RP10", "station"), "median_m"], 0.2)
    assert s.loc[("RP100", "node"), "n"] == 1 and np.isclose(s.loc[("RP100", "node"), "median_m"], -0.2)


def test_hydrograph_window_stats_give_peak_and_mean_and_nan_without_a_hydrograph() -> None:
    import compare_sources as cs

    hyd = np.array([[0.0, 1.0, 0.5], [np.nan, np.nan, np.nan], [0.2, np.nan, 0.4]])
    peak, mean = cs.window_stats(hyd)
    np.testing.assert_allclose(peak, [1.0, np.nan, 0.4])
    np.testing.assert_allclose(mean, [0.5, np.nan, 0.3])


def test_node_comparison_summarises_pairs_per_class_and_ranks_regions() -> None:
    import node_comparison as nc

    nodes = pd.DataFrame({
        "prod_rp100_m": [1.0, 1.0, 2.0, 2.0, 3.0, 3.0], "coast_rp_rp100_m": [1.0, 0.9, 1.5, 1.5, 3.0, np.nan],
        "rfa_rp100_m": [1.1, 1.0, 2.6, 2.4, 3.0, 3.0], "tc_dominant_rp100": [False, False, True, True, False, False],
        "exposure_class": nc.exposure_class(np.array([0.0, 0.05, 0.8, 0.9, 0.3, 0.3])),
        "wave_exposure": [0.0, 0.05, 0.8, 0.9, 0.3, 0.3], "region": ["A", "A", "B", "B", "C", "C"],
        "rfa_setup": ["no", "no", "yes", "yes", None, "no"], "rfa_record_type": ["gtsm"] * 6})
    for rp in (2, 10, 50, 1000):
        for k in ("prod", "coast_rp", "rfa"):
            nodes[f"{k}_rp{rp}_m"] = nodes[f"{k}_rp100_m"]
    assert list(nodes.exposure_class) == ["sheltered", "sheltered", "exposed", "exposed", "moderate", "moderate"]
    overall, by_class = nc.pair_tables(nodes)
    s = overall.set_index(["pair", "return_period"]).loc[("Production − COAST-RP", "RP100")]
    assert s.n == 5 and np.isclose(s.share_within_agree, 0.6)  # NaN left out; 0.5 m beyond ±0.25 m
    c = by_class.set_index(["pair", "return_period", "tc_dominated", "exposure"]).loc[
        ("RFA v2 − production", "RP2", True, "exposed")]
    assert np.isclose(c.median_m, 0.5)
    nc.MIN_REGION_NODES, nc.N_RANKED = 2, 1
    ranked = nc.ranked_regions(nc.region_table(nodes)).reset_index()
    assert dict(zip(ranked.group, ranked.region)) == {"RFA v2 higher": "B", "RFA v2 lower": "C", "closest": "C"}


def test_node_comparison_keeps_only_nodes_inside_a_tile_search_box() -> None:
    import geopandas as gpd
    import node_comparison as nc
    from shapely.geometry import box

    tiles = gpd.GeoDataFrame(geometry=[box(10.0, 60.0, 11.0, 61.0)], crs="EPSG:4326")
    nodes = pd.DataFrame({"lon": [10.5, 11.9, 12.5, 10.5], "lat": [60.5, 61.9, 60.5, 68.0]})
    assert list(nc.in_tile_search(nodes, tiles, buffer_deg=1.0, min_size_deg=2.0)) == [True, True, False, False]


def test_node_attribution_gives_the_driving_factor_the_whole_spread() -> None:
    import node_attribution as na

    rng = np.random.default_rng(0)
    driver = np.repeat(np.array(["a", "b", "c"], dtype=object), 200)
    noise = rng.choice(np.array(["x", "y"], dtype=object), size=600)
    d = np.select([driver == "a", driver == "b"], [-1.0, 0.0], 2.0)
    explained = na.explained_spread(d, {"driver": driver, "noise": noise}).set_index("factor")
    assert np.isclose(explained.at["driver", "alone"], 1.0) and explained.at["driver", "unique"] > 0.99
    assert explained.at["noise", "alone"] < 0.01 and abs(explained.at["noise", "unique"]) < 1e-9
    assert np.isclose(explained.shapley.sum(), explained.all_factors.iloc[0])
    assert explained.at["driver", "shapley"] > 0.99 and explained.at["noise", "shapley"] < 0.01
    classes = na.quantile_classes(np.r_[np.arange(10.0), np.nan])
    assert classes[-1] == na.NO_VALUE and len(set(classes[:-1])) == na.N_QUANTILE_BINS
    assert sorted(["> 0.5 m", "no TC part", "0–0.5 m", "< 0 m"], key=na._class_order) == [
        "no TC part", "< 0 m", "0–0.5 m", "> 0.5 m"]


def test_published_rfa_takes_the_nearest_point_within_reach_plus_the_datum_shift() -> None:
    import coastal_rfa as cr
    import node_comparison as nc

    points = pd.DataFrame({"lon": [0.0, 1.0], "lat": [0.0, 0.0]})
    levels = np.tile(np.arange(len(cr.RFA_RPS), dtype=float), (2, 1)) + np.array([[0.0], [10.0]])
    nodes = pd.DataFrame({"lon": [0.01, 0.98, 0.5], "lat": [0.0, 0.0, 0.0]})
    nc.published_rfa_at_nodes(nodes, points, levels, np.array([0.5, -0.5, 0.0]))
    i100 = cr.RFA_RPS.index(100)
    assert np.allclose(nodes.rfa_rp100_m[:2], [i100 + 0.5, i100 + 10 - 0.5])
    assert np.isnan(nodes.rfa_rp100_m[2]) and list(nodes.rfa_support) == ["nearest point", "nearest point", "none"]
