"""The coastal RFA review (studies/coastal_rfa) on synthetic points and levels."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "studies" / "coastal_rfa"))


def _coast(n: int = 50, spacing_deg: float = 0.009):
    return np.zeros(n), np.arange(n) * spacing_deg  # ~1 km apart along a meridian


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
    s = overall.set_index(["pair", "return_period"]).loc[("GFM-ST − Dullaart et al.", "RP100")]
    assert s.n == 5 and np.isclose(s.share_within_agree, 0.6)  # NaN left out; 0.5 m beyond ±0.25 m
    c = by_class.set_index(["pair", "return_period", "tc_dominated", "exposure"]).loc[
        ("Collings et al. − GFM-ST", "RP2", True, "exposed")]
    assert np.isclose(c.median_m, 0.5)
    nc.MIN_REGION_NODES, nc.N_RANKED = 2, 1
    ranked = nc.ranked_regions(nc.region_table(nodes)).reset_index()
    assert dict(zip(ranked.group, ranked.region)) == {"Collings et al. higher": "B", "Collings et al. lower": "C", "closest": "C"}


def test_node_agreement_classes_add_up_and_figures_render(tmp_path) -> None:
    import node_comparison as nc

    rng = np.random.default_rng(4)
    n = 3000
    nodes = pd.DataFrame({"lon": rng.uniform(-180, 180, n), "lat": rng.uniform(-60, 70, n),
                          "tc_dominant_rp100": rng.random(n) < 0.3,
                          "exposure_class": nc.exposure_class(rng.random(n))})
    for i, rp in enumerate(nc.TABLE_RPS):
        base = rng.gamma(2.0, 1.0, n) + 0.3 * i
        nodes[f"prod_rp{rp}_m"] = base
        nodes[f"coast_rp_rp{rp}_m"] = base - rng.normal(0.2, 0.3, n)
        nodes[f"rfa_rp{rp}_m"] = base + rng.normal(0.0, 0.5 + i, n)
    nodes.loc[0, "coast_rp_rp100_m"] = np.nan
    agreement = nc.agreement_table(nodes)
    totals = agreement.groupby(["pair", "return_period"]).share.sum()
    assert np.allclose(totals, 1.0) and len(totals) == len(nc.PAIRS) * len(nc.TABLE_RPS)
    assert agreement.groupby(["pair", "return_period"]).n.sum().min() == n - 1  # NaN left out
    nodes["rfa_setup"] = np.where(rng.random(n) < 0.4, "yes", "no")
    nodes.loc[:9, "rfa_setup"] = None
    by_setup = nc.setup_table(nodes)
    assert by_setup.groupby(["pair", "return_period"]).n.sum().min() == n - 10  # no flag within COAST_KM left out (the NaN row among them)
    nc.rf.apply_style()
    nc.figure_agreement(nodes, agreement, by_setup, tmp_path / "fig04")
    nc.figure_difference_map(nodes, "Collings et al. − GFM-ST", tmp_path / "fig09b")
    assert (tmp_path / "fig04.png").exists() and (tmp_path / "fig09b.png").exists()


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


def test_setup_factor_per_pair_is_added_setup_flag_disagreement_or_flag() -> None:
    import node_attribution as na

    nodes = pd.DataFrame({"prod_rp100_m": [1.0, 1.3, 2.0, 1.0], "prod_no_setup_rp100_m": [1.0, 1.0, 1.2, np.nan],
                          "wave_exposure": [0.0, 0.3, 0.8, 0.0], "rfa_setup": ["yes", "no", "yes", None]})
    added = na.setup_classes(nodes, "GFM-ST − Dullaart et al.", 100)[na.SETUP_ADDED_FACTOR]
    assert list(added) == ["< 0.01 m", "0.25–0.5 m", "> 0.5 m", na.NO_VALUE]
    disagreement = na.setup_classes(nodes, "Collings et al. − GFM-ST", 100)[na.SETUP_DISAGREEMENT_FACTOR]
    assert list(disagreement) == ["> 0.5 RFA more", "−0.5 to −0.1", "0.1 to 0.5", na.NO_VALUE]
    flag = na.setup_classes(nodes, "Collings et al. − Dullaart et al.", 100)[na.RFA_FLAG_FACTOR]
    assert list(flag) == ["yes", "no", "yes", na.NO_VALUE]
    assert sorted(set(disagreement), key=na._class_order) == [
        na.NO_VALUE, "−0.5 to −0.1", "0.1 to 0.5", "> 0.5 RFA more"]


def test_each_pair_has_its_factor_set_and_rfa_pairs_skip_production_only_factors() -> None:
    import node_attribution as na

    assert set(na.PAIR_FACTORS) == set(na.FIGURES.values())
    for pair in ("Collings et al. − GFM-ST", "Collings et al. − Dullaart et al."):
        assert set(na.PAIR_FACTORS[pair]) == {"TC-dominated", "RFA record type"}
    assert "MHWS (m)" in na.PAIR_FACTORS["GFM-ST − Dullaart et al."]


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


def test_regional_zoom_reports_peak_levels_per_area_and_country() -> None:
    import regional_zoom as rz

    rz.MIN_COUNTRY_POINTS = 2
    nodes = pd.DataFrame({"lon": [-75.0, -74.0, -70.0, 0.0], "lat": [20.0, 20.5, 19.0, 0.0],
                          "region": ["A, CUB", "B, CUB", "C, DOM", "D, XXX"]})
    for rp in rz.ZOOM_RPS:
        for prefix in rz.DATASETS.values():
            nodes[f"{prefix}_rp{rp}_m"] = [1.0, 3.0, 2.0, 9.0]
    areas, countries = rz.area_tables(nodes)
    top = areas.set_index(["area", "return_period", "dataset"]).loc[("Caribbean", "RP100", "Collings et al.")]
    assert top.n == 3 and top.max_m == 3.0 and top.max_region == "B, CUB" and top.median_m == 2.0
    assert set(countries.country) == {"CUB"}
    fits = rz.area_correlation(nodes)
    assert len(fits) == len(rz.AREAS) * len(rz.ZOOM_RPS)
    carib = fits[fits.area == "Caribbean"].iloc[0]
    assert carib.n == 3 and np.isclose(carib.pearson_r, 1.0) and np.isclose(carib.slope, 1.0)


def test_fit_stats_recovers_a_noise_free_line() -> None:
    import rfa_figures as rf

    x = np.array([0.5, 1.0, 2.0, 4.0, np.nan])
    s = rf.fit_stats(x, 2.0 + 0.5 * x)
    assert s["n"] == 4 and np.isclose(s["slope"], 0.5) and np.isclose(s["intercept_m"], 2.0)
    assert np.isclose(s["pearson_r"], 1.0) and np.isclose(s["spearman_rho"], 1.0)
    assert rf.level_limits(x, [-0.4, 3.2]) == (-1.0, 4.0)


def test_level_correlation_fits_every_pair_and_return_period_and_draws_them(tmp_path) -> None:
    import level_correlation as lc

    rng = np.random.default_rng(0)
    nodes = pd.DataFrame({"lon": np.zeros(200), "lat": np.zeros(200)})
    for rp in lc.RPS:
        base = rng.gamma(2.0, 1.0, 200) + np.log(rp)
        nodes[f"coast_rp_rp{rp}_m"] = base
        nodes[f"prod_rp{rp}_m"] = base + 0.2
        nodes[f"rfa_rp{rp}_m"] = base + rng.normal(0, 0.5, 200)
    fits = lc.correlation_table(nodes)
    assert len(fits) == len(lc.FIGURES) * len(lc.RPS)
    prod = fits[fits.pair == "GFM-ST − Dullaart et al."]
    assert np.allclose(prod.pearson_r, 1.0) and np.allclose(prod.intercept_m, 0.2)
    assert (fits[fits.pair == "Collings et al. − Dullaart et al."].pearson_r < 1.0).all()
    lc.rf.apply_style()
    lc.figure_pair(nodes, "Collings et al. − GFM-ST", fits, tmp_path / "fig08")
    assert (tmp_path / "fig08.png").exists()


def test_rfa_modification_stages_add_up_and_end_at_the_coastal_rfa_source(tmp_path) -> None:
    import coastal_rfa as cr
    import rfa_modifications as rm

    rng = np.random.default_rng(1)
    lon, lat = _coast(60)
    setup = (np.arange(60) // 10) % 2
    points = pd.DataFrame({"lon": lon, "lat": lat, "setup": setup, "record_type": "gtsm"})
    growth = np.log(np.array(cr.RFA_RPS, dtype=float))
    levels = 1.0 + 0.6 * setup[:, None] + 0.3 * growth[None, :] + rng.normal(0, 0.02, (60, 1))
    levels[7] += 3.0  # outlier
    levels[33, 6:] = levels[33, 5] - 0.2  # falls after RP50
    q_lon, q_lat = lon + 0.002, lat
    kw = {"sigma_km": 2.0, "coast_km": 5.0, "donor_km": 100.0, "outlier_km": 5.0, "outlier_m": 1.0,
          "outlier_neighbours": 6}
    stages, counts = rm.stage_levels(points, levels, q_lon, q_lat, q_lon, q_lat, **kw)
    source, _, _ = cr.support_levels(points, levels, q_lon, q_lat, **kw)
    np.testing.assert_allclose(stages["smoothed"], source)
    assert counts["outliers"] == 1 and counts["falling"] == 1
    assert not cr.falling(stages["falling tails repaired"]).any()
    changes = rm.step_changes(stages)
    steps = sum(changes[s] for s in rm.STAGES[1:])
    np.testing.assert_allclose(steps, changes["all steps"])
    assert np.nanmax(np.abs(changes["outliers left out"][7])) > 2.0
    table = rm.change_table(changes)
    assert len(table) == len(rm.STEPS) * len(rm.RPS)
    extremes = rm.extremes_table(stages["published"][:, cr.RFA_RPS.index(rm.EXTREME_RP)], changes)
    assert list(extremes.stage) == list(rm.STAGES)
    published = stages["published"][:, [cr.RFA_RPS.index(rp) for rp in rm.RPS]]
    versions = rm.level_versions(published, changes)
    levels = rm.level_table(versions)
    assert len(levels) == 2 * len(rm.RPS)
    np.testing.assert_allclose(versions["Modified"], stages["smoothed"][:, [cr.RFA_RPS.index(rp) for rp in rm.RPS]])
    rm.rf.apply_style()
    rm.figure_modifications(pd.Series(q_lon), pd.Series(q_lat), changes, versions, levels, tmp_path / "fig03")
    assert (tmp_path / "fig03.png").exists()


def test_rfa_handling_smoothing_damps_a_setup_step_and_hydrograph_helpers_hold(tmp_path) -> None:
    import rfa_handling as rh

    lon, lat = _coast(80)
    points = pd.DataFrame({"lon": lon, "lat": lat})
    level = np.where(np.arange(80) < 40, 1.0, 1.6)  # a 0.6 m setup-class step
    q_lon, q_lat = lon[::2] + 0.001, lat[::2]
    smooth = rh.smoothing_table(points, level, q_lon, q_lat, sigmas_km=(0.0, 1.0, 2.0, 5.0), pair_km=3.0)
    assert smooth.loc[0, "change_p99_m"] == 0.0
    assert smooth.loc[0, "jump_p99_m"] > 0.2  # one pair of ~40 spans the step
    assert (np.diff(smooth.jump_p99_m) < 0).all() and (np.diff(smooth.change_p99_m) > 0).all()

    cov = rh.coverage_table(np.array([1.0, 4.0, 7.0, 30.0, 200.0]), no_level_km=6.0)
    assert cov.n_nodes.sum() == 5 and cov.loc[cov.from_km == 6.0, "n_nodes"].item() == 1

    hyd = np.array([[0.0, 2.0, 1.0], [np.nan, np.nan, np.nan]])
    peak, mean = rh.window_stats(hyd)
    assert peak[0] == 2.0 and mean[0] == 1.0 and np.isnan(peak[1])
    assert np.isclose(rh.mean_level_ratio(np.array([1.0, -0.5, 0.1]), np.array([0.3, -0.15, 5.0])), 0.3)
    is_station = np.array([True, True, True, False])
    assert rh.example_row(np.array([0.0, 0.5, 1.0, 9.0]), is_station) == 2

    rh.rf.apply_style()
    hours = np.linspace(-72, 72, 145)
    example = {"station_id": "x", "hours": hours, "GFM-ST": np.exp(-(hours / 10) ** 2),
               "Collings et al., modified": 1.5 * np.exp(-(hours / 10) ** 2)}
    rng = np.random.default_rng(2)
    peak_diff = rng.normal(0, 0.5, 500)
    rh.figure_forcing(smooth, 2.0, {"peak_diff": peak_diff, "mean_diff": 0.3 * peak_diff, "example": example},
                      tmp_path / "fig02")
    rh.figure_forcing(smooth, 2.0, None, tmp_path / "fig02_without_hydrographs")
    assert (tmp_path / "fig02_without_hydrographs.png").exists()
    assert (tmp_path / "fig02.png").exists()
