"""The SFINCS calibration's runs, run tables, variant selection and blocked cross-validation."""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))

from calibration_paths import (  # noqa: E402
    FRICTION_SCALE_FACTORS, HYDROGRAPHS_NAME, UNIFORM_RATES_M_PER_KM, SweepGrid, sweep_grid, write_hydrograph_table,
)
from calibration_results import blocked_cv, cv_folds, run_tables, select_runs  # noqa: E402
from run_calibration_models import calibration_runs  # noqa: E402


def test_calibration_runs_cover_every_variant_at_every_sweep_value() -> None:
    runs = calibration_runs(SweepGrid())
    assert len(runs) == 3 + 4 * len(UNIFORM_RATES_M_PER_KM) + 2 * len(FRICTION_SCALE_FACTORS)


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


def test_depth_errors_pool_exactly_over_tiles_on_the_cells_both_flood() -> None:
    from calibration_results import depth_accuracy_table, tiles_without_depth_errors
    from flood_agreement import WET_THRESHOLD_M, depth_error_sums

    rng = np.random.default_rng(1)
    results, errors, areas, people = {}, [], [], []
    for tid in (1, 2):
        sfincs = np.where(rng.random(4000) < 0.7, rng.uniform(0, 3.5, 4000), np.nan)
        model = np.clip(np.nan_to_num(sfincs) + rng.normal(0, 0.3, 4000), 0, None)
        both = (np.nan_to_num(sfincs) > WET_THRESHOLD_M) & (model > WET_THRESHOLD_M)
        area, pop = rng.uniform(0.5, 1.0, 4000), rng.uniform(0.0, 50.0, 4000)
        results[tid] = _result(tid, {"r": ("eikonal_landcover", 0.3, 8, 1, 1)})
        results[tid]["runs"]["r"]["vs_sfincs"]["depth_error"] = {
            "area": depth_error_sums(model, sfincs, both, area), "pop": depth_error_sums(model, sfincs, both, pop)}
        errors.append((model - sfincs)[both])
        areas.append(area[both])
        people.append(pop[both])
    results[3] = _result(3, {"r": ("eikonal_landcover", 0.3, 8, 1, 1)})  # scored without depth errors
    per_tile, _ = run_tables(results, SweepGrid())
    tiles = per_tile.set_index("tile_id")
    assert np.isclose(tiles.at[1, "MAE_m"], np.average(np.abs(errors[0]), weights=areas[0]))
    assert tiles.loc[3, ["MAE_m", "RMSE_m", "MAE_m_pop", "RMSE_m_pop"]].isna().all()
    assert tiles_without_depth_errors(results) == [3]
    row = depth_accuracy_table(results, per_tile).iloc[0]
    err = np.concatenate(errors)
    for suffix, w in (("", np.concatenate(areas)), ("_pop", np.concatenate(people))):
        assert np.isclose(row[f"MAE_m{suffix}"], np.average(np.abs(err), weights=w), rtol=1e-12)
        assert np.isclose(row[f"RMSE_m{suffix}"], np.sqrt(np.average(err ** 2, weights=w)), rtol=1e-12)
        assert np.isclose(row[f"ME_m{suffix}"], np.average(err, weights=w), rtol=1e-12)
        assert np.isclose(row[f"deeper_pct{suffix}"], 100 * w[err > 0].sum() / w.sum(), rtol=1e-12)
    assert row.n_tiles == 2 and row.RMSE_m >= row.MAE_m >= abs(row.ME_m)


def test_tiles_scored_without_the_signed_sums_leave_mean_error_undefined_not_partial() -> None:
    from calibration_results import pooled_depth_errors
    from flood_agreement import depth_error_sums

    cells = np.ones(3, dtype=bool)
    new = depth_error_sums(np.array([1.0, 2.0, 3.0]), np.array([0.5, 2.5, 3.0]), cells, np.ones(3))
    old = {k: new[k] for k in ("weight", "abs_error", "squared_error")}
    results = {t: {"runs": {"r": {"vs_sfincs": {"depth_error": {"area": sums}}}}} for t, sums in ((1, new), (2, old))}
    both = pooled_depth_errors(results, [(1, "r"), (2, "r")])
    assert np.isclose(both["MAE_m"], 1.0 / 3.0) and np.isnan(both["ME_m"]) and np.isnan(both["deeper_pct"])
    alone = pooled_depth_errors(results, [(1, "r")])
    assert np.isclose(alone["ME_m"], 0.0) and np.isclose(alone["deeper_pct"], 100 / 3)


def test_corrections_need_hydrographs_spanning_the_simulated_time(tmp_path) -> None:
    import run_calibration_models as rcm
    hours = np.arange(0.0, 144.0 + 1e-9, 1.0)
    write_hydrograph_table(tmp_path / HYDROGRAPHS_NAME, pd.DataFrame({"elapsed_hr": hours, 0: np.sin(hours)}))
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


def test_choice_tables_pool_each_variant_at_its_global_and_its_best_run_per_tile() -> None:
    from calibration_results import best_runs, choice_tables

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
        for key, e in results[tid]["runs"].items():  # every run this much too deep on its 100 km2 both flood
            error_m = {"bathtub": 0.505, "eikonal_uniform_rate0.1": 0.105, "eikonal_uniform_rate0.2": 0.305,
                       "eikonal_uniform_cap_rate0.1": 0.105, "eikonal_uniform_cap_rate0.2": 0.305}[key]
            e["vs_sfincs"]["depth_error"] = {"area": {"weight": 100.0, "abs_error": 100.0 * error_m,
                                                      "squared_error": 100.0 * error_m ** 2}}
    per_tile, pooled = run_tables(results, SweepGrid())
    selection = select_runs(pooled)
    assert selection["variants"]["eikonal_uniform"]["run_key"] == "eikonal_uniform_rate0.1"
    one, best = (t.set_index("variant") for t in choice_tables(results, per_tile, selection))
    assert list(one.index) == list(best.index) == ["bathtub", "eikonal_uniform"]  # no "_cap" rows
    assert np.isclose(one.at["eikonal_uniform", "CSI"], 97 / 109) and np.isclose(best.at["eikonal_uniform", "CSI"], 101 / 109)
    assert best.at["eikonal_uniform", "run_key"] == "eikonal_uniform_best_per_tile"
    assert np.isclose(one.at["eikonal_uniform", "volume_cap_effect_CSI"], 0.0)
    assert np.isclose(best.at["eikonal_uniform", "volume_cap_effect_CSI"], 101 / 108 - 101 / 109)
    assert np.isnan(best.at["bathtub", "volume_cap_effect_CSI"])
    assert np.isclose(one.at["eikonal_uniform", "MAE_m"], 0.105) and np.isclose(best.at["eikonal_uniform", "MAE_m"], 0.205)
    assert np.isclose(best.at["eikonal_uniform", "RMSE_m"], np.sqrt((2 * 0.305 ** 2 + 2 * 0.105 ** 2) / 4))
    assert np.isclose(best.at["bathtub", "MAE_m"], 0.505) and np.isnan(best.at["bathtub", "MAE_m_pop"])
    assert best_runs(per_tile, "eikonal_uniform", "eikonal_uniform_rate0.1").loc[4] == "eikonal_uniform_rate0.1"  # tie
    dry = pd.DataFrame({"tile_id": 9, "variant": "v", "parameter": [0.1, 0.2], "run_key": ["a", "b"], "matched_km2": 0.0,
                        "model_only_km2": [2.0, 0.0], "sfincs_only_km2": 0.0, "CSI": [0.0, np.nan]})
    assert best_runs(dry, "v", "a").loc[9] == "b"  # neither floods: full agreement


def test_run_tables_refuse_tiles_scored_at_different_wet_thresholds() -> None:
    results = {tid: {**_result(tid, {"bathtub": ("bathtub", None, 8, 4, 1)}), "settings": {"wet_threshold_m": t}}
               for tid, t in ((1, 0.1), (2, 0.1), (3, 0.05))}
    with pytest.raises(ValueError, match=r"0\.05 m: 1 tile\(s\), e\.g\. \[3\]"):
        run_tables(results, SweepGrid())
    del results[3]
    assert len(run_tables(results, SweepGrid())[0]) == 2
