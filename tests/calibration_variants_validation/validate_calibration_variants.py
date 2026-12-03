"""The SFINCS calibration's runs, run tables, variant selection and blocked cross-validation."""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))

from calibration_paths import FRICTION_SCALE_FACTORS, UNIFORM_RATES_M_PER_KM, SweepGrid, sweep_grid  # noqa: E402
from calibration_results import blocked_cv, cv_folds, run_tables, select_runs  # noqa: E402
from run_calibration_models import calibration_runs, parse_run  # noqa: E402


def test_calibration_runs_and_parse_run() -> None:
    runs = calibration_runs(SweepGrid())
    assert len(runs) == 3 + 4 * len(UNIFORM_RATES_M_PER_KM) + 2 * len(FRICTION_SCALE_FACTORS)
    assert parse_run("eikonal_landcover_cap:0.25") == ("eikonal_landcover_cap", 0.25)
    assert parse_run("bathtub") == ("bathtub", None)


def _result(tid: int, runs: dict) -> dict:
    return {"tile_id": str(tid), "runs": {
        k: {"variant": v, "parameter": p,
            "vs_sfincs": {"matched_km2": m, "model_only_km2": o, "sfincs_only_km2": s, "HR": 0, "FAR": 0,
                          "CSI": m / (m + o + s), "bias": (m + o) / (m + s)}}
        for k, (v, p, m, o, s) in runs.items()}}


def test_run_tables_pool_all_tiles_and_select_the_best_run() -> None:
    results = {}
    for tid in (1, 2, 3):
        results[tid] = _result(tid, {
            "eikonal_landcover_fsf0.2": ("eikonal_landcover", 0.2, 8, 4, 1),
            "eikonal_landcover_fsf0.3": ("eikonal_landcover", 0.3, 8, 1, 2),
            "bathtub_connected": ("bathtub_connected", None, 6, 6, 1),
        })
    per_tile, pooled = run_tables(results, SweepGrid())
    assert len(per_tile) == 9
    row = pooled[pooled.run_key == "eikonal_landcover_fsf0.3"].iloc[0]
    assert row.n_tiles_scored == 3 and np.isclose(row.CSI, 24 / 33)
    sel = select_runs(pooled)
    lc = sel["variants"]["eikonal_landcover"]
    assert sel["select_by"] == "CSI"
    assert lc["run_key"] == "eikonal_landcover_fsf0.3" and lc["parameter"] == 0.3
    assert lc["scores"]["n_tiles_scored"] == 3
    assert sel["best_variant"] == "eikonal_landcover"
    assert select_runs(pooled, "bias")["variants"]["eikonal_landcover"]["run_key"] == "eikonal_landcover_fsf0.3"
    pooled["CSI_pop"] = np.where(pooled.run_key == "eikonal_landcover_fsf0.2", 0.9, 0.5)
    assert select_runs(pooled, "CSI_pop")["variants"]["eikonal_landcover"]["run_key"] == "eikonal_landcover_fsf0.2"


def test_blocked_cv_holds_out_whole_blocks_and_finds_a_regional_optimum() -> None:
    # West of 0 deg the best value is 0.2, east of it 0.3; west holds more flooded area, so all tiles pick 0.2.
    meta = pd.DataFrame({"tile_id": range(40), "lon": np.r_[np.full(30, -100.0), np.full(10, 100.0)]
                         + np.tile(np.arange(10) * 2.0, 4), "lat": 10.0})
    folds = cv_folds(meta, n_folds=2)
    assert folds.groupby((meta.lon // 15).to_numpy()).nunique().max() == 1  # a block never straddles folds
    rows = []
    for t in range(40):
        west = t < 30
        for p in (0.2, 0.3):
            good = (p == 0.2) == west
            rows.append({"tile_id": t, "variant": "eikonal_uniform", "run_key": f"u{p}", "parameter": p,
                         "matched_km2": 9.0 if good else 5.0, "model_only_km2": 1.0, "sfincs_only_km2": 1.0})
    cv_rows, summary = blocked_cv(pd.DataFrame(rows), folds)
    s = summary.iloc[0]
    assert s.parameter_all_tiles == 0.2 and s.n_tiles == 40
    assert s.CSI_out_of_sample <= s.CSI_in_sample + 1e-12
    assert len(cv_rows) == folds.nunique()


def test_depth_accuracy_pools_exact_differences(tmp_path) -> None:
    from calibration_paths import DEPTH_ACCURACY_NAME
    from calibration_results import depth_accuracy_table
    from flood_agreement import WET_THRESHOLD_M, depth_diff_hists

    rng = np.random.default_rng(1)
    results, truth = {}, []
    for tid in (1, 2):
        sfincs = np.where(rng.random(4000) < 0.7, rng.uniform(0, 3.5, 4000), np.nan)
        model = np.clip(np.nan_to_num(sfincs) + rng.normal(0, 0.3, 4000), 0, None)
        s_wet, m_wet = np.nan_to_num(sfincs) > WET_THRESHOLD_M, model > WET_THRESHOLD_M
        h = depth_diff_hists(model, sfincs, m_wet, s_wet, np.ones(4000))
        out = tmp_path / str(tid) / "outputs"
        out.mkdir(parents=True)
        np.savez_compressed(out / DEPTH_ACCURACY_NAME, **{"r__area": h})
        results[tid] = {"runs": {"r": {"variant": "eikonal_landcover", "parameter": 0.3}}}
        truth.append(np.abs(model - np.nan_to_num(sfincs))[s_wet])
    table = depth_accuracy_table(tmp_path, results, SweepGrid())
    row = table[(table.cells == "reference_wet") & (table.sfincs_class_m == "all")].iloc[0]
    err = np.concatenate(truth)
    assert row.n == len(err) and row.n_tiles == 2
    for tau in (0.1, 0.2, 0.5):
        # 1 cm bins: a cell within tau of a bin edge may land either side
        assert abs(row[f"within_{tau:g}m"] - (err <= tau).mean()) < 0.01
    either = table[table.cells == "either_wet"].iloc[0]
    assert either.n >= row.n


def test_window_test_pools_counts_over_tiles_with_every_window() -> None:
    from compare_window_test import complete_tiles, pooled_scores

    tiles = pd.DataFrame({"tile_id": ["1", "1", "2"], "window": ["control", "full", "control"]})
    assert complete_tiles(tiles, ["control", "full"]) == ["1"]
    rows = [{"tile_id": t, "window": w, "variant": v, "parameter": p, "run_key": v, "matched_km2": m,
             "model_only_km2": 1.0, "sfincs_only_km2": 1.0, "matched_pop": 10 * m, "model_only_pop": 0.0,
             "sfincs_only_pop": 10.0}
            for t in ("1", "2") for w in ("control", "full") for v, p in (("bathtub", None), ("eikonal_uniform", 0.1))
            for m in (4.0,)]
    out = pooled_scores(pd.DataFrame(rows))
    assert len(out) == 4  # runs without a parameter are kept
    assert np.allclose(out["CSI"], 8 / 12) and np.allclose(out["CSI_pop"], 80 / 100)


def test_corrections_need_hydrographs_spanning_the_simulated_time(tmp_path) -> None:
    import run_calibration_models as rcm
    hours = np.arange(0.0, 144.0 + 1e-9, 1.0)
    pd.DataFrame({"elapsed_hr": hours, "0": np.sin(hours)}).to_csv(tmp_path / "corrected_hydrographs.csv", index=False)
    gpd.GeoDataFrame({"kind": ["coast"]}, geometry=gpd.points_from_xy([10.0], [50.0]), crs="EPSG:4326").to_file(
        tmp_path / "matched_boundary_points.gpkg")
    inp = "tref                 = 20260101 000000\ntstart               = 20260101 000000\ntstop                = {}\n"
    (tmp_path / "sfincs.inp").write_text(inp.format("20260107 000000"))
    _, series, dt_s = rcm.sfincs_hydrographs(tmp_path)
    assert series.shape == (1, 145) and dt_s == 3600.0
    (tmp_path / "sfincs.inp").write_text(inp.format("20260103 220000"))  # the 70 h of another build
    with pytest.raises(ValueError, match="span 144 h, SFINCS simulates 70 h"):
        rcm.sfincs_hydrographs(tmp_path)


def test_run_tables_leave_out_runs_off_the_current_grid() -> None:
    results = {1: _result(1, {"eikonal_uniform_rate0.1": ("eikonal_uniform", 0.1, 8, 1, 1),
                              "eikonal_uniform_rate0.125": ("eikonal_uniform", 0.125, 8, 1, 1),
                              "bathtub": ("bathtub", None, 8, 4, 1)})}
    per_tile, _ = run_tables(results, SweepGrid())
    assert sorted(per_tile.run_key) == ["bathtub", "eikonal_uniform_rate0.1"]
    assert UNIFORM_RATES_M_PER_KM[0] == 0.05 and UNIFORM_RATES_M_PER_KM[-1] == 1.0 and len(UNIFORM_RATES_M_PER_KM) == 20
    assert FRICTION_SCALE_FACTORS == UNIFORM_RATES_M_PER_KM


def test_sweep_grid_of_the_config_limits_the_runs_made_and_scored() -> None:
    assert sweep_grid({}) == SweepGrid()
    grid = sweep_grid({"calibration_sweep": {"uniform_rates_m_per_km": [0.125, 0.075, 0.075],
                                             "friction_scale_factors": [0.3]}})
    assert grid.uniform_rates_m_per_km == (0.075, 0.125) and grid.friction_scale_factors == (0.3,)
    assert len(calibration_runs(grid)) == 3 + 4 * 2 + 2 * 1
    results = {1: _result(1, {"eikonal_uniform_rate0.125": ("eikonal_uniform", 0.125, 8, 1, 1),
                              "eikonal_uniform_rate0.1": ("eikonal_uniform", 0.1, 8, 1, 1),
                              "eikonal_landcover_fsf0.3": ("eikonal_landcover", 0.3, 8, 1, 1),
                              "eikonal_landcover_fsf0.2": ("eikonal_landcover", 0.2, 8, 1, 1),
                              "bathtub": ("bathtub", None, 8, 4, 1)})}
    per_tile, _ = run_tables(results, grid)
    assert sorted(per_tile.run_key) == ["bathtub", "eikonal_landcover_fsf0.3", "eikonal_uniform_rate0.125"]
    assert sweep_grid({"calibration_sweep": {"friction_scale_factors": [0.3]}}).uniform_rates_m_per_km \
        == UNIFORM_RATES_M_PER_KM
    with pytest.raises(ValueError, match="positive"):
        sweep_grid({"calibration_sweep": {"friction_scale_factors": []}})


def test_choice_tables_pool_each_variant_at_its_global_and_its_best_run_per_tile(tmp_path) -> None:
    from calibration_paths import DEPTH_ACCURACY_NAME
    from calibration_results import best_runs, choice_tables
    from flood_agreement import DIFF_EDGES

    # Tiles 1-2 prefer rate 0.2, tile 3 (large) 0.1, tile 4 ties; the cap removes tile 1's false alarms at 0.2.
    counts = {1: ((6, 3, 1), (8, 1, 1)), 2: ((6, 3, 1), (8, 1, 1)), 3: ((80, 1, 1), (60, 1, 21)), 4: ((5, 1, 1), (5, 1, 1))}
    results = {}
    for tid, (c1, c2) in counts.items():
        cap2 = (8, 0, 1) if tid == 1 else c2
        results[tid] = _result(tid, {"bathtub": ("bathtub", None, 5, 5, 1),
                                     "eikonal_uniform_rate0.1": ("eikonal_uniform", 0.1, *c1),
                                     "eikonal_uniform_rate0.2": ("eikonal_uniform", 0.2, *c2),
                                     "eikonal_uniform_cap_rate0.1": ("eikonal_uniform_cap", 0.1, *c1),
                                     "eikonal_uniform_cap_rate0.2": ("eikonal_uniform_cap", 0.2, *cap2)})
        hists = {}
        for key, diff in (("bathtub", 0.505), ("eikonal_uniform_rate0.1", 0.105), ("eikonal_uniform_rate0.2", 0.305),
                          ("eikonal_uniform_cap_rate0.1", 0.105), ("eikonal_uniform_cap_rate0.2", 0.305)):
            h = np.zeros((3, 8, len(DIFF_EDGES) + 1))
            h[0, 0, np.digitize(diff, DIFF_EDGES)] = 100.0  # every cell both wet, shallowest class
            hists[f"{key}__area"] = h
        (tmp_path / str(tid) / "outputs").mkdir(parents=True)
        np.savez_compressed(tmp_path / str(tid) / "outputs" / DEPTH_ACCURACY_NAME, **hists)
    per_tile, pooled = run_tables(results, SweepGrid())
    selection = select_runs(pooled)
    assert selection["variants"]["eikonal_uniform"]["run_key"] == "eikonal_uniform_rate0.1"
    one, best = (t.set_index("variant") for t in choice_tables(tmp_path, per_tile, selection))
    assert list(one.index) == list(best.index) == ["bathtub", "eikonal_uniform"]  # no "_cap" rows
    assert np.isclose(one.at["eikonal_uniform", "CSI"], 97 / 109) and np.isclose(best.at["eikonal_uniform", "CSI"], 101 / 109)
    assert best.at["eikonal_uniform", "run_key"] == "eikonal_uniform_best_per_tile"
    assert np.isclose(one.at["eikonal_uniform", "volume_cap_effect_CSI"], 0.0)
    assert np.isclose(best.at["eikonal_uniform", "volume_cap_effect_CSI"], 101 / 108 - 101 / 109)
    assert np.isnan(best.at["bathtub", "volume_cap_effect_CSI"])
    assert np.isclose(one.at["eikonal_uniform", "MAE_m"], 0.105) and np.isclose(best.at["eikonal_uniform", "MAE_m"], 0.205)
    assert np.isclose(best.at["bathtub", "MAE_m"], 0.505)
    assert best_runs(per_tile, "eikonal_uniform", "eikonal_uniform_rate0.1").loc[4] == "eikonal_uniform_rate0.1"  # tie
    dry = pd.DataFrame({"tile_id": 9, "variant": "v", "parameter": [0.1, 0.2], "run_key": ["a", "b"], "matched_km2": 0.0,
                        "model_only_km2": [2.0, 0.0], "sfincs_only_km2": 0.0, "CSI": [0.0, np.nan]})
    assert best_runs(dry, "v", "a").loc[9] == "b"  # neither floods: full agreement
