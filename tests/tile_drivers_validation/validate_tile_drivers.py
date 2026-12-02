"""Test the per-tile disagreement drivers and the plausibility figures on synthetic tiles."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))
from calibration_paths import shard, threaded_map  # noqa: E402
from compute_tile_drivers import DRIVER_COLUMNS, read_drivers, tile_drivers  # noqa: E402
from plot_tile_plausibility import (  # noqa: E402
    FEATURES, attenuation_analysis, attenuation_groups, gap_statistic, holm, plot_metric_distributions,
    plot_sweep_metric, similarity, sweep_table,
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
    csi = table[(table.metric == "CSI") & (table.variant == "eikonal_uniform_cap") & (table.weight == "area")]
    assert csi.loc[csi.pooled.idxmax(), "parameter"] == best
    assert ((csi.tile_p5 <= csi.pooled) & (csi.pooled <= csi.tile_p95)).all()
    assert (csi.tile_p5 <= csi.tile_p50).all() and (csi.tile_p50 <= csi.tile_p95).all()
    for metric in ("CSI", "bias"):
        plot_sweep_metric(table, metric, {"eikonal_uniform": best}, 1.0, tmp_path / f"sweep_{metric}.png")
        assert (tmp_path / f"sweep_{metric}.png").exists()


def test_ramp_tile_land_zone_and_forcing_characteristics() -> None:
    d = tile_drivers(**_ramp_tile(0.05))  # land rises 0.05 m per cell from the coast; median peak 2.0 m
    assert np.isclose(d["land_pct"], 90.0)
    assert np.isclose(d["land_km2"], 50 * 90 * 900 / 1e6)
    assert np.isclose(d["coast_density_km_per_km2"], d["coast_km"] / d["land_km2"])
    assert np.isclose(d["zone_land_pct"], 100 * 39 / 90)  # columns 10-48 lie below 2.0 m
    assert np.isclose(d["zone_depth_m"], 1.0, atol=0.03)
    assert np.isclose(d["peak_level_m"], 2.0) and np.isclose(d["surge_range_iqr_m"], 0.0)


def test_metric_distributions_render(tmp_path: Path) -> None:
    per_tile, _ = _synthetic_runs()
    runs = {"bathtub_connected": "bathtub_connected", "eikonal_landcover": "eikonal_landcover_fsf0.3"}
    labels = {"bathtub_connected": "Connected bathtub", "eikonal_landcover": "Eikonal (fsf 0.3)"}
    plot_metric_distributions(per_tile, runs, labels, 1.0, tmp_path / "dist.png")
    assert (tmp_path / "dist.png").exists() and (tmp_path / "dist.txt").exists()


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
