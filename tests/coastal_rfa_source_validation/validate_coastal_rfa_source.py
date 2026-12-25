import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import coastal_rfa as cr  # noqa: E402
from boundaries import storm_tide_hydrograph_path, storm_tide_levels_path  # noqa: E402

RPS = np.array(cr.RFA_RPS, dtype=float)
SETTINGS = {"sigma_km": 2.0, "coast_km": 5.0, "donor_km": 100.0, "outlier_km": 5.0,
            "outlier_m": 1.0, "outlier_neighbours": 10}


def _coast(n: int, lon0: float = 0.0, setup: int = 0, record: str = "gtsm") -> pd.DataFrame:
    return pd.DataFrame({"lon": np.full(n, lon0), "lat": np.arange(n) * 0.009, "setup": np.int8(setup),
                         "record_type": record})  # ~1 km apart along a meridian


def _gumbel(n: int, base: float = 1.0, slope: float = 0.2) -> np.ndarray:
    return np.tile(base + slope * np.log(RPS), (n, 1))


def test_a_falling_tail_continues_with_the_growth_of_the_nearest_rising_curve() -> None:
    points = _coast(20)
    levels = _gumbel(20)
    levels[5, 7:] = levels[5, 6] - np.array([0.1, 0.3, 0.5])  # falls after RP100
    fixed, counts = cr.repair_falling_tails(points, levels, donor_km=100.0)
    assert counts == {"falling": 1, "donor": 1, "running_max": 0}
    assert not cr.falling(fixed).any()
    np.testing.assert_allclose(fixed[5], levels[4])  # neighbour's growth from RP100 on
    np.testing.assert_array_equal(np.delete(fixed, 5, axis=0), np.delete(levels, 5, axis=0))


def test_a_falling_tail_without_a_donor_of_its_class_keeps_its_running_maximum() -> None:
    points = pd.concat([_coast(1, setup=1), _coast(5, lon0=0.01, setup=0)], ignore_index=True)
    levels = _gumbel(6)
    levels[0, 8:] = levels[0, 7] - 0.2
    fixed, counts = cr.repair_falling_tails(points, levels, donor_km=100.0)
    assert counts["running_max"] == 1 and counts["donor"] == 0
    np.testing.assert_allclose(fixed[0], np.maximum.accumulate(levels[0]))


def test_outliers_flag_a_spike_but_not_a_setup_class_step() -> None:
    points = _coast(40)
    points.loc[20:, "setup"] = np.int8(1)
    rp100 = np.where(points.setup == 1, 3.0, 1.5)  # 1.5 m setup step
    rp100[10] += 2.0
    flags = cr.outliers(points, rp100, radius_km=5.0, threshold_m=1.0, neighbours=10)
    assert flags.tolist() == [i == 10 for i in range(40)]


def test_support_levels_keep_a_constant_and_leave_points_beyond_3_sigma_without_a_level() -> None:
    points = pd.concat([_coast(60), _coast(5, lon0=3.0)], ignore_index=True)  # second group: a far river
    levels = _gumbel(65)
    levels[60:] += 10.0
    coast = points.iloc[:60]
    lon = np.r_[coast.lon, 0.1, 1.0]  # every coast point, then 11 km and 111 km off it
    lat = np.r_[coast.lat, 0.2, 0.2]
    out, source, counts = cr.support_levels(points, levels, lon, lat, **SETTINGS)
    assert counts["beyond_coast"] == 5
    assert source.tolist() == ["rfa"] * 60 + ["none", "none"]
    np.testing.assert_allclose(out[:60], _gumbel(60))
    assert np.isnan(out[60:]).all() and counts["support_none"] == 2


def test_local_msl_levels_plus_the_scenario_terms_give_the_rfa_on_the_dem_surface_at_2020() -> None:
    rfa = _gumbel(3)
    geoid, mdt, offset = np.array([0.1, -0.2, 0.0]), np.array([0.3, np.nan, -0.1]), np.array([0.05, 0.04, 0.06])
    local = cr.local_msl_levels(rfa, geoid, mdt, offset)
    scenario = local + (np.nan_to_num(mdt) + offset)[:, None]  # what the scenario build adds (no conversion)
    np.testing.assert_allclose(scenario, rfa + (geoid + cr.epoch_offset_m(offset))[:, None])


def test_the_coastal_rfa_source_reads_its_own_directory() -> None:
    cfg = {"boundary_conditions": {"storm_tide_source": "coastal_rfa", "storm_tide_product_dir": "/p/product",
                                   "coastal_rfa": {"product_dir": "/p/rfa"}}}
    assert storm_tide_levels_path(cfg, "/p/COAST-RP.nc") == Path("/p/rfa/GFM_storm_tide_levels.nc")
    assert storm_tide_hydrograph_path(cfg) == Path("/p/rfa/GFM_storm_tide_hydrographs.nc")
    cfg["boundary_conditions"]["storm_tide_source"] = "other"
    with pytest.raises(ValueError, match="storm_tide_source"):
        storm_tide_levels_path(cfg, "/p/COAST-RP.nc")


def _rfa_stage(tmp_path: Path, n_stations: int = 2, n_nodes: int = 3) -> tuple[dict, np.ndarray]:
    import xarray as xr
    from boundaries import PRODUCT_LEVELS_FILENAME

    product, rfa = tmp_path / "product", tmp_path / "rfa"
    product.mkdir()
    rfa.mkdir()
    n = n_stations + n_nodes
    coords = {"station_id": ("stations", np.arange(n)), "station_x_coordinate": ("stations", np.linspace(0, 1, n)),
              "station_y_coordinate": ("stations", np.full(n, 50.0))}
    xr.Dataset(coords=coords).to_netcdf(product / PRODUCT_LEVELS_FILENAME)
    pd.DataFrame({"x": range(n_stations)}).to_parquet(product / "levels.parquet")
    pd.DataFrame({"x": range(n_nodes)}).to_parquet(product / "node_levels.parquet")
    levels = _gumbel(n) + np.arange(n)[:, None]
    xr.Dataset({f"storm_tide_rp_{rp:04d}": ("stations", levels[:, j]) for j, rp in enumerate(cr.RFA_RPS)},
               coords=coords).to_netcdf(rfa / PRODUCT_LEVELS_FILENAME)
    config = {"boundary_conditions": {"storm_tide_product_dir": str(product), "coastal_rfa": {"product_dir": str(rfa)}}}
    return config, levels


def test_rfa_hydrographs_only_rebuilds_on_its_own_levels_at_every_rfa_return_period(tmp_path, monkeypatch) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "preparation"))
    import prepare_coastal_rfa as pcr

    config, levels = _rfa_stage(tmp_path)
    calls = []
    monkeypatch.setattr(pcr, "rebuild_hydrographs", lambda cfg, **kw: calls.append(kw))
    pcr.run_hydrographs(config)
    (kw,), = [calls]
    assert kw["dest"] == tmp_path / "rfa" and tuple(kw["rps"]) == cr.RFA_RPS  # RP1, RP20, RP200 included
    assert kw["station_levels"].shape == (2, len(cr.RFA_RPS)) and kw["node_levels"].shape == (3, len(cr.RFA_RPS))
    np.testing.assert_array_equal(np.vstack([kw["station_levels"], kw["node_levels"]]), levels)


def test_an_rfa_build_deletes_its_files_before_anything_can_fail(tmp_path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "preparation"))
    import prepare_coastal_rfa as pcr
    from boundaries import PRODUCT_HYDROGRAPHS_FILENAME, PRODUCT_LEVELS_FILENAME

    config, _ = _rfa_stage(tmp_path)
    rfa = tmp_path / "rfa"
    (rfa / PRODUCT_HYDROGRAPHS_FILENAME).write_bytes(b"")
    (tmp_path / "product" / "levels.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="complete storm_tide_product"):
        pcr.run(config)
    assert not (rfa / PRODUCT_LEVELS_FILENAME).exists() and not (rfa / PRODUCT_HYDROGRAPHS_FILENAME).exists()


def test_rfa_hydrographs_only_needs_the_rfa_levels(tmp_path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "preparation"))
    import prepare_coastal_rfa as pcr
    from boundaries import PRODUCT_LEVELS_FILENAME

    config, _ = _rfa_stage(tmp_path)
    (tmp_path / "rfa" / PRODUCT_LEVELS_FILENAME).unlink()
    with pytest.raises(FileNotFoundError, match="without --hydrographs-only"):
        pcr.run_hydrographs(config)
