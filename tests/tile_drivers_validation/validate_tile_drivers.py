"""Test the per-tile disagreement drivers and the plausibility figures on synthetic tiles."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))
import compute_tile_drivers  # noqa: E402
from calibration_paths import shard, threaded_map  # noqa: E402
from calibration_results import RESULT_NAME  # noqa: E402
from compute_tile_drivers import DRIVER_COLUMNS, read_drivers, tile_drivers  # noqa: E402
from plot_tile_plausibility import (  # noqa: E402
    FEATURES, attenuation_analysis, attenuation_groups, choice_gain_table, core_seconds, depth_sums_table,
    distribution_table,
    gap_statistic, holm, plot_choice_gains, plot_metric_distributions, tile_score_values,
    plot_sweep_metrics, similarity, sweep_table,
)


def _ramp_tile(slope_m_per_cell: float) -> dict:
    # Sea in the first 10 columns, land rising eastward; a 2 m surge.
    mask = np.zeros((50, 100), dtype=np.int8)
    mask[:, :10] = 1
    dem = np.tile(np.arange(100, dtype=np.float32) - 9.0, (50, 1)) * slope_m_per_cell
    dem[:, :10] = -1.0
    t = np.linspace(0, 1, 49)
    hydro = np.column_stack([0.2 + 1.8 * np.exp(-((t - 0.5) / 0.1) ** 2)] * 3)
    return {"dem_m": dem, "mask": mask, "friction_per_m": np.full(mask.shape, 0.0004, np.float32),
            "peak_levels_m": np.array([1.9, 2.0, 2.4]), "hydrographs_m": hydro, "hydrograph_dt_s": 600.0, "cell_dx_m": 30.0, "cell_dy_m": 30.0}


def test_flatter_coast_has_longer_bathtub_reach() -> None:
    steep = tile_drivers(**_ramp_tile(0.5))
    flat = tile_drivers(**_ramp_tile(0.05))
    assert flat["reach_km"] > 5 * steep["reach_km"] > 0
    assert np.isclose(flat["coast_km"], 50 * 30 / 1000, rtol=0.05)
    assert np.isclose(flat["friction_m_per_km"], 0.4)
    assert np.isclose(flat["surge_range_m"], 1.8, atol=0.01)
    assert np.isclose(flat["peak_level_spread_m"], 0.5)


def test_land_behind_a_ridge_is_not_in_the_bathtub_zone() -> None:
    tile = _ramp_tile(0.0)
    tile["dem_m"][:, 10:] = 1.0
    open_zone = tile_drivers(**tile)["bathtub_zone_km2"]
    tile["dem_m"][:, 12] = 5.0
    assert tile_drivers(**tile)["bathtub_zone_km2"] < 0.05 * open_zone


def test_coast_above_the_peak_level_does_not_overtop() -> None:
    tile = _ramp_tile(0.05)
    full = tile_drivers(**tile)
    tile["dem_m"][:25, 10] = 5.0
    half = tile_drivers(**tile)
    assert np.isclose(full["overtop_coast_pct"], 100.0)
    assert np.isclose(half["overtop_coast_pct"], 50.0, atol=2.0)


def test_low_land_behind_an_overtopped_sill_counts_as_enclosed() -> None:
    tile = _ramp_tile(0.0)
    tile["dem_m"][:, 10:] = 0.5
    assert tile_drivers(**tile)["enclosed_pct"] == 0.0
    tile["dem_m"][:, 15] = 1.5  # sill below the 2 m peak: the land behind it is still in the bathtub zone
    enclosed = tile_drivers(**tile)["enclosed_pct"]
    assert np.isclose(enclosed, 100 * 84 / 90, atol=1.0)


def test_a_surge_plateau_holds_the_peak_longer_than_repeated_high_tides() -> None:
    tile = _ramp_tile(0.05)
    t_h = np.arange(0, 72, 600 / 3600)
    tides = 1.0 + np.cos(2 * np.pi * t_h / 12.42)                          # five high tides near 2 m
    plateau = 0.5 + 1.5 * np.exp(-(((t_h - 36) / 14) ** 4))               # one long surge at 2 m
    tile["hydrographs_m"] = np.column_stack([tides] * 3)
    tidal = tile_drivers(**tile)["peak_hold_h"]
    tile["hydrographs_m"] = np.column_stack([plateau] * 3)
    assert tile_drivers(**tile)["peak_hold_h"] > 3 * tidal > 0




def test_lake_share_counts_lake_cells() -> None:
    tile = _ramp_tile(0.05)
    tile["mask"][:5, 50:60] = 2
    assert np.isclose(tile_drivers(**tile)["lake_pct"], 100 * 50 / 5000)


def _synthetic_runs(n: int = 60) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)
    drivers = pd.DataFrame({"tile_id": np.arange(n), "river_pct": rng.uniform(0.01, 5, n),
                            "reach_km": rng.uniform(0.01, 3, n), "friction_m_per_km": rng.uniform(0.1, 2, n),
                            "surge_range_m": rng.uniform(0.5, 4, n), "peak_level_spread_m": rng.uniform(0, 2, n),
                            "lake_pct": rng.uniform(0, 3, n), "overtop_coast_pct": rng.uniform(0, 100, n),
                            "enclosed_pct": rng.uniform(0, 60, n), "peak_hold_h": rng.uniform(1, 20, n)})
    rows = []
    for key, over in (("bathtub_connected", 3.0), ("eikonal_landcover_fsf0.3", 1.0)):
        sfincs = rng.uniform(5, 50, n)
        model = sfincs * over * (1 + drivers["river_pct"].to_numpy())
        matched = np.minimum(sfincs, model) * 0.9
        rows.append(pd.DataFrame({"tile_id": np.arange(n), "run_key": key, "matched_km2": matched,
                                  "model_only_km2": model - matched, "sfincs_only_km2": sfincs - matched}))
    per_tile = pd.concat(rows)
    per_tile["CSI"] = per_tile.matched_km2 / (per_tile.matched_km2 + per_tile.model_only_km2 + per_tile.sfincs_only_km2)
    per_tile["HR"] = per_tile.matched_km2 / (per_tile.matched_km2 + per_tile.sfincs_only_km2)
    per_tile["FAR"] = per_tile.model_only_km2 / (per_tile.matched_km2 + per_tile.model_only_km2)
    return per_tile, drivers








def test_shards_split_the_tiles_without_overlap_or_gap() -> None:
    tiles = list(range(10))
    parts = [shard(tiles, f"{k}/4") for k in range(4)]
    assert sorted(sum(parts, [])) == tiles and parts[1] == [1, 5, 9]
    assert shard(tiles, None) == tiles




def test_read_drivers_joins_shard_parts_and_ignores_outdated_files(tmp_path: Path) -> None:
    row = {c: 1.0 for c in DRIVER_COLUMNS}
    pd.DataFrame([{"tile_id": 1, **row}]).to_csv(tmp_path / "tile_drivers.csv", index=False)
    pd.DataFrame([{"tile_id": 2, **row}]).to_csv(tmp_path / "tile_drivers.part0of2.csv", index=False)
    pd.DataFrame([{"tile_id": 3, "coast_km": 1.0}]).to_csv(tmp_path / "tile_drivers.part1of2.csv", index=False)
    assert list(read_drivers(tmp_path)["tile_id"]) == [1, 2]
    assert read_drivers(tmp_path / "missing").empty


def test_shard_reruns_keep_their_part_and_together_cover_every_scored_tile(tmp_path: Path, monkeypatch) -> None:
    # Shards starting one after another, then all rerun after one more tile was scored (post --rescore).
    base = tmp_path / "cal"

    def score(tile_id: int) -> None:
        (base / str(tile_id) / "outputs").mkdir(parents=True)
        (base / str(tile_id) / "outputs" / RESULT_NAME).touch()

    def run_shards() -> list[list[int]]:
        for k in range(2):
            monkeypatch.setattr(sys, "argv", ["compute_tile_drivers.py", "--config", "c.yml", "--base-dir-name", "cal",
                                              "--shard", f"{k}/2", "--workers", "1"])
            compute_tile_drivers.main()
        return [list(pd.read_csv(base / "_analysis" / f"tile_drivers.part{k}of2.csv").tile_id) for k in range(2)]

    monkeypatch.setattr(compute_tile_drivers, "read_root", lambda _: tmp_path)
    monkeypatch.setattr(compute_tile_drivers, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(compute_tile_drivers, "_one", lambda d: {"tile_id": int(d.name), **{c: 1.0 for c in DRIVER_COLUMNS}})
    for t in range(1, 9):
        score(t)
    first = run_shards()
    score(9)
    second = run_shards()
    assert sorted(sum(second, [])) == list(range(1, 10))
    assert all(set(a) <= set(b) for a, b in zip(first, second))


def test_threaded_map_keeps_input_order_with_a_small_window() -> None:
    import time
    items = list(range(50))
    out = list(threaded_map(lambda i: time.sleep(0.001 * (i % 7)) or i * i, items, workers=4, window=3))
    assert out == [i * i for i in items]




def test_sweep_pooled_csi_peaks_at_the_planted_rate_inside_its_interval(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    n, rates, best = 80, (0.05, 0.1, 0.2), 0.1
    sfincs = rng.uniform(5, 50, n)
    rows = []
    for base in ("straight_line", "eikonal_uniform", "eikonal_landcover"):
        for variant in (base, f"{base}_cap"):
            for rate in rates:
                model = sfincs * (1 + 4 * abs(rate - best)) * rng.uniform(0.9, 1.1, n)
                matched = np.minimum(sfincs, model) * 0.9
                rows.append(pd.DataFrame({
                    "tile_id": np.arange(n), "variant": variant, "parameter": rate, "run_key": f"{variant}_{rate}",
                    "matched_km2": matched, "model_only_km2": model - matched, "sfincs_only_km2": sfincs - matched,
                    "matched_pop": 10 * matched, "model_only_pop": 10 * (model - matched),
                    "sfincs_only_pop": 10 * (sfincs - matched)}))
    table = sweep_table(pd.concat(rows), 1.0)
    assert not table.variant.str.endswith("_cap").any()
    csi = table[(table.metric == "CSI") & (table.variant == "eikonal_uniform") & (table.weight == "area")]
    assert csi.loc[csi.pooled.idxmax(), "parameter"] == best
    assert ((csi.tile_p5 <= csi.pooled) & (csi.pooled <= csi.tile_p95)).all()
    assert (csi.tile_p5 <= csi.tile_p50).all() and (csi.tile_p50 <= csi.tile_p95).all()
    plot_sweep_metrics(table, {"eikonal_uniform": best}, 1.0, "CSI", tmp_path / "sweep_metrics.png")
    caption = (tmp_path / "sweep_metrics.txt").read_text()
    assert (tmp_path / "sweep_metrics.png").exists() and "people" not in caption.lower()


def test_ramp_tile_land_zone_and_forcing_characteristics() -> None:
    d = tile_drivers(**_ramp_tile(0.05))  # land rises 0.05 m per cell from the coast; median peak 2.0 m
    assert np.isclose(d["land_pct"], 90.0)
    assert np.isclose(d["land_km2"], 50 * 90 * 900 / 1e6)
    assert np.isclose(d["coast_density_km_per_km2"], d["coast_km"] / d["land_km2"])
    assert np.isclose(d["zone_land_pct"], 100 * 39 / 90)  # columns 10-48 lie below 2.0 m
    assert np.isclose(d["zone_depth_m"], 1.0, atol=0.03)
    assert np.isclose(d["peak_level_m"], 2.0) and np.isclose(d["surge_range_iqr_m"], 0.0)


def _swept_runs(n: int = 40) -> tuple[pd.DataFrame, pd.DataFrame, dict, np.ndarray]:
    # Each tile's CSI peaks at its own planted value; runtime 100 s per unit parameter, SFINCS 600 s x 4 threads.
    rng = np.random.default_rng(2)
    values = (0.05, 0.1, 0.2)
    sfincs, planted = rng.uniform(5, 50, n), rng.choice(values, n)
    runs = [("bathtub", "bathtub", np.nan, 3.0 * sfincs)]
    runs += [(v, f"{v}_{p}", p, sfincs * (1 + 4 * np.abs(p - planted)))
             for v in ("straight_line", "eikonal_uniform", "eikonal_landcover") for p in values]
    per_tile, solver = [], []
    for variant, key, p, model in runs:
        matched = np.minimum(sfincs, model) * 0.9
        per_tile.append(pd.DataFrame({"tile_id": np.arange(n), "variant": variant, "parameter": p, "run_key": key,
                                      "matched_km2": matched, "model_only_km2": model - matched,
                                      "sfincs_only_km2": sfincs - matched}))
        solver.append(pd.DataFrame({"tile_id": np.arange(n), "run_key": key,
                                    "runtime_s": 2.0 if np.isnan(p) else 100 * p,
                                    "sfincs_simulation_s": np.r_[np.nan, np.full(n - 1, 600.0)], "sfincs_threads": 4}))
    per_tile = pd.concat(per_tile, ignore_index=True)
    per_tile["CSI"] = per_tile.matched_km2 / (per_tile.matched_km2 + per_tile.model_only_km2 + per_tile.sfincs_only_km2)
    per_tile["HR"] = per_tile.matched_km2 / (per_tile.matched_km2 + per_tile.sfincs_only_km2)
    per_tile["FAR"] = per_tile.model_only_km2 / (per_tile.matched_km2 + per_tile.model_only_km2)
    entries = {"bathtub": {"run_key": "bathtub", "parameter": None},
               **{v: {"run_key": f"{v}_0.1", "parameter": 0.1}
                  for v in ("straight_line", "eikonal_uniform", "eikonal_landcover")},
               "eikonal_landcover_cap": {"run_key": "eikonal_landcover_cap_0.2", "parameter": 0.2}}
    return per_tile, pd.concat(solver, ignore_index=True), entries, planted


def _depth_sums(per_tile: pd.DataFrame, planted: np.ndarray) -> pd.DataFrame:
    # Depth error 0.1 m at a tile's planted value, growing away from it; the bathtub 0.6 m. Weight: matched area.
    error_m = np.where(per_tile.parameter.isna(), 0.6,
                       0.1 + 2 * np.abs(per_tile.parameter - planted[per_tile.tile_id]))
    return pd.DataFrame({"tile_id": per_tile.tile_id, "run_key": per_tile.run_key, "weight": per_tile.matched_km2,
                         "abs_error": per_tile.matched_km2 * error_m,
                         "squared_error": per_tile.matched_km2 * 2 * error_m**2,
                         "signed_error": per_tile.matched_km2 * error_m, "deeper_weight": per_tile.matched_km2})


def test_depth_sums_pool_to_the_area_weighted_mean_error() -> None:
    sums = {1: {"weight": 1.0, "abs_error": 0.1, "squared_error": 0.01},
            2: {"weight": 3.0, "abs_error": 0.9, "squared_error": 0.27}}
    results = {t: {"runs": {"a": {"vs_sfincs": {"depth_error": {"area": d}}}, "b": {"vs_sfincs": {}}}}
               for t, d in sums.items()}
    depth = depth_sums_table(results)
    assert list(depth.run_key) == ["a", "a"]  # a run without depth errors is left out
    per_tile = pd.DataFrame({"tile_id": [1, 2], "run_key": "a", "variant": "bathtub", "parameter": np.nan,
                             "matched_km2": [1.0, 3.0], "model_only_km2": 1.0, "sfincs_only_km2": 0.0})
    table = distribution_table(per_tile, pd.DataFrame(columns=["tile_id", "run_key", "core_s"]), depth,
                               {"bathtub": {"run_key": "a", "parameter": None}}, 0.0)
    assert np.isclose(table.MAE_m_pooled[0], 1.0 / 4.0) and np.isclose(table.RMSE_m_pooled[0], np.sqrt(0.28 / 4.0))
    assert np.isnan(table.ME_m_pooled[0])  # scored without the signed sums


def test_metric_distributions_show_each_variant_once_at_its_selected_run(tmp_path: Path) -> None:
    per_tile, solver, entries, planted = _swept_runs()
    core, sfincs_core_s = core_seconds(solver)
    table = distribution_table(per_tile, core, _depth_sums(per_tile, planted), entries, 1.0)
    assert list(table.variant) == ["bathtub", "straight_line", "eikonal_uniform", "eikonal_landcover"]  # no cap
    assert (table.run == "selected").all() and np.allclose(table.core_s_mean[1:], 10.0)
    assert (table.MAE_m_pooled[1:] < table.MAE_m_pooled[0]).all() and (table.RMSE_m_pooled > table.MAE_m_pooled).all()
    values = tile_score_values(per_tile, core, _depth_sums(per_tile, planted), entries, 1.0)
    assert np.allclose(values.groupby("variant", sort=False)["CSI"].median(), table.set_index("variant")["CSI_p50"])
    plot_metric_distributions(table, values, sfincs_core_s, 1.0, "CSI", tmp_path / "dist.png")
    caption = (tmp_path / "dist.txt").read_text()
    assert (tmp_path / "dist.png").exists() and "SFINCS 2400 on average" in caption
    assert "n = 39 tiles" in caption and "chosen by area CSI" in caption
    assert "SLAB: 0.1 m/km" in caption and "LAB: fsf 0.1" in caption
    assert "PB: plain bathtub" in caption and "brings the depths closer to SFINCS" in caption


def test_choice_gains_best_value_per_tile_never_lowers_pooled_csi(tmp_path: Path) -> None:
    per_tile, _, entries, planted = _swept_runs()
    cap = per_tile[per_tile.variant == "eikonal_landcover"].copy()
    cap["variant"], cap["run_key"] = "eikonal_landcover_cap", "eikonal_landcover_cap_" + cap.parameter.astype(str)
    cap["model_only_km2"] *= 0.5  # the cap trims false alarms
    cap["CSI"] = cap.matched_km2 / (cap.matched_km2 + cap.model_only_km2 + cap.sfincs_only_km2)
    runs = pd.concat([per_tile, cap], ignore_index=True)
    table = choice_gain_table(runs, _depth_sums(runs, planted), entries)
    cases = table.groupby("variant")["case"].apply(set)
    assert "bathtub" not in cases and cases["straight_line"] == {"baseline", "best"}
    assert cases["eikonal_landcover"] == {"baseline", "best", "cap", "best_cap"}
    gains = table.set_index(["variant", "case"])
    assert (gains.xs("best", level="case").CSI_change > 0).all()
    assert gains.loc[("eikonal_landcover", "cap"), "EB_change"] < 0  # fewer false alarms
    assert (gains.xs("best", level="case").MAE_m_change < 0).all()  # each tile at its planted value
    plot_choice_gains(table, tmp_path / "gains.png")
    assert (tmp_path / "gains.png").exists() and "both together raise" in (tmp_path / "gains.txt").read_text()


GRID = (0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.3, 0.45)


def _attenuation_sweep(n: int = 120, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    # A tile's best rate follows its planted bathtub depth; every other characteristic is noise.
    rng = np.random.default_rng(seed)
    depth = rng.uniform(0, 1, n)
    best = np.array(GRID)[np.minimum((depth * len(GRID)).astype(int), len(GRID) - 1)]
    rows = []
    for variant in ("eikonal_uniform_cap", "eikonal_landcover_cap"):
        for i in range(n):
            for p in GRID:
                csi = 0.8 - 0.15 * abs(np.log2(p / best[i]))
                rows.append({"tile_id": i, "group": "calibration", "variant": variant, "parameter": p,
                             "run_key": f"{variant}_{p}", "matched_km2": 100 * csi,
                             "model_only_km2": 50 * (1 - csi), "sfincs_only_km2": 50 * (1 - csi), "CSI": csi})
    features = pd.DataFrame({"tile_id": np.arange(n), **{f: rng.uniform(0, 1, n) for f, _ in FEATURES}})
    features["zone_depth_m"] = depth
    return pd.DataFrame(rows), features


def test_attenuation_groups_find_each_tiles_best_value_and_direction() -> None:
    per_tile, _ = _attenuation_sweep()
    curves = per_tile[per_tile.variant == "eikonal_uniform_cap"].pivot(index="tile_id", columns="parameter",
                                                                       values="CSI")
    g = attenuation_groups(curves, 0.125)
    assert np.allclose(g["best_value"], curves.idxmax(axis=1))
    assert set(g.loc[g.best_value == 0.125, "response"]) == {"Global value"}
    assert set(g.loc[g.best_value == 0.05, "response"]) == {"Strong lower"}
    assert set(g.loc[g.best_value == 0.45, "response"]) == {"Strong higher"}
    assert set(g.loc[g.best_value.isin([0.05, 0.075]), "best_group"]) == {"0.05-0.075"}
    assert (g["gain"] >= 0).all() and g["shape"].str.startswith("Shape ").all()


def test_gap_statistic_finds_planted_clusters_and_none_in_noise() -> None:
    rng = np.random.default_rng(0)
    blobs = np.concatenate([rng.normal(c, 0.05, (60, 4)) for c in (0.0, 1.0, 2.0)])
    assert gap_statistic(blobs)[0] == 3
    assert gap_statistic(rng.uniform(0, 1, (180, 4)))[0] == 1


def test_holm_adjusts_in_rank_order_and_keeps_nan() -> None:
    p = pd.Series({"a": 0.01, "b": 0.04, "c": 0.03, "d": np.nan})
    adj = holm(p)
    assert np.allclose(adj[["a", "c", "b"]], [0.03, 0.06, 0.06]) and np.isnan(adj["d"])


def test_similarity_names_the_planted_characteristic_and_beats_chance() -> None:
    per_tile, features = _attenuation_sweep(n=200)
    curves = per_tile[per_tile.variant == "eikonal_uniform_cap"].pivot(index="tile_id", columns="parameter",
                                                                       values="CSI")
    labels = attenuation_groups(curves, 0.125).set_index("tile_id")["best_group"]
    profiles, scores, rules = similarity(labels, features.set_index("tile_id"), n_permutations=20)
    top = profiles.drop_duplicates("feature").sort_values("epsilon2", ascending=False)["feature"].iloc[0]
    assert top == "zone_depth_m"
    assert scores["tree_balanced_accuracy"] > max(0.7, scores["tree_permutation_p95"])
    assert scores["cluster_ami"] >= 0 and len(rules) >= 2 and rules["rule"].str.contains("zone_depth_m").all()


def test_attenuation_analysis_writes_its_figures_and_tables(tmp_path: Path) -> None:
    per_tile, features = _attenuation_sweep()
    entries = {"eikonal_uniform_cap": {"parameter": 0.125}, "eikonal_landcover_cap": {"parameter": 0.125}}
    attenuation_analysis(per_tile, entries, features, 1.0, tmp_path, n_permutations=20)
    for name in ("attenuation_curves", "attenuation_profiles_best_group", "attenuation_profiles_response",
                 "attenuation_profiles_shape", "attenuation_predictability"):
        assert (tmp_path / f"{name}.png").exists() and (tmp_path / f"{name}.txt").exists()
    scores = pd.read_csv(tmp_path / "attenuation_similarity.csv")
    assert len(scores) == 6
    caption = (tmp_path / "attenuation_curves.txt").read_text()
    assert caption.count("Interpretation, ") == 2
    assert caption.count("tiles with a high best value have high bathtub depth in zone") == 2  # the planted driver
