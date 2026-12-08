"""Test the return-period test's tile characteristics on synthetic tiles and their shard/merge files."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))
sys.path.insert(0, str(REPO_ROOT / "src"))
from lake_river_surface import LAND_CODE, OCEAN_CODE, RIVER_CODE  # noqa: E402
from rp_test_characteristics import (  # noqa: E402
    CHARACTERISTIC_COLUMNS, CHARACTERISTICS_NAME, HIGH_RP, LOW_RP, MID_RP, edge_share_pct, front_inflow_m3,
    match_station_flags, read_characteristics, storage_inflow_ratio, tile_characteristics, update_characteristics,
)

CELL_M = 30.0
DT_S = 600.0


def _tile() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A sea strip, a gentle slope up to a 2 m ridge, a 0.5 m basin behind it, high ground beyond."""
    rows, cols = 40, 70
    col = np.tile(np.arange(cols, dtype=np.float32), (rows, 1))
    dem = 0.05 * (col - 5)
    dem[:, 30:32] = 2.0
    dem[:, 32:50] = 0.5
    dem[:, 50:] = 5.0
    mask = np.full((rows, cols), LAND_CODE, dtype=np.uint8)
    mask[:, :5] = OCEAN_CODE
    mask[10, 8:28] = RIVER_CODE
    friction = np.full((rows, cols), 0.0003, dtype=np.float32)
    friction[:, 32:50] = 0.001
    return dem, mask, friction


def _levels(rise_m: float = 1.0) -> pd.DataFrame:
    low = np.array([1.4, 1.5, 1.6])
    return pd.DataFrame({LOW_RP: low, MID_RP: low + rise_m / 2, HIGH_RP: low + rise_m})


def _hydrographs(peaks_m: dict[int, float]) -> dict[int, np.ndarray]:
    t = np.arange(49)
    shape = np.exp(-(((t - 24) / 6.0) ** 2))
    out = {}
    for rp, peak in peaks_m.items():
        series = np.vstack([peak * shape, 0.9 * peak * shape, peak * shape])
        series[1, :4] = np.nan  # outside that station's window
        out[rp] = series
    return out


def _row(levels: pd.DataFrame, **kwargs) -> dict:
    dem, mask, friction = _tile()
    return tile_characteristics(dem, mask, friction, levels, _hydrographs({LOW_RP: 1.5, HIGH_RP: 2.5}), DT_S,
                                CELL_M, CELL_M, 1.0, **kwargs)


def test_the_rp500_zone_reaches_the_basin_behind_the_ridge() -> None:
    row = _row(_levels(), people=np.ones((40, 70)), tc_flags=np.array([1, 0, 0, 1]))
    assert row["zone_rp500_km2"] > row["zone_rp10_km2"] > 0
    assert row["enclosed_rp500_pct"] > 0
    assert row["friction_shift_m_per_km"] > 0  # the basin is rougher than the slope
    assert row["river_pct"] > 0
    assert row["level_rise_m"] == pytest.approx(1.0, abs=1e-6)
    assert row["zone_growth_km2_per_m_per_km"] > 0
    assert row["peak_hold_rp10_h"] > 0 and row["peak_hold_rp500_h"] > 0
    assert np.isfinite(row["storage_inflow_ratio_rp10"]) and row["storage_inflow_ratio_rp500"] > 0
    assert row["population_rp500"] == pytest.approx(row["zone_rp500_km2"] / (CELL_M * CELL_M / 1e6))
    assert row["tc_coast_pct"] == pytest.approx(50.0)
    assert set(row) | {"lon_deg", "lat_deg"} == set(CHARACTERISTIC_COLUMNS)


def test_zone_growth_is_nan_when_the_level_does_not_rise() -> None:
    row = _row(_levels(rise_m=0.0))
    assert np.isnan(row["zone_growth_km2_per_m_per_km"])
    assert np.isnan(row["population_rp500"]) and np.isnan(row["tc_coast_pct"])


def test_edge_share_counts_only_zone_cells_near_the_raster_edge() -> None:
    zone = np.zeros((20, 20), dtype=bool)
    zone[8:12, 8:12] = True
    assert edge_share_pct(zone, CELL_M, CELL_M, band_m=60.0) == 0.0
    zone[0, :] = True
    share = edge_share_pct(zone, CELL_M, CELL_M, band_m=60.0)
    assert 0.0 < share < 100.0
    assert np.isnan(edge_share_pct(np.zeros((5, 5), dtype=bool), CELL_M, CELL_M))


def test_front_inflow_sums_the_sea_above_each_cells_ground() -> None:
    ground = np.array([0.0, 0.5, 3.0])
    sea = np.array([0.0, 1.0, 2.0, 1.0, np.nan, 0.0])
    expected = sum(max(0.0, h - g) for g in ground for h in sea[np.isfinite(sea)]) * 10.0 * 2.0 * 1.5
    assert front_inflow_m3(ground, sea, 10.0, 2.0, 1.5) == pytest.approx(expected)


def test_storage_inflow_ratio_grows_with_the_storage() -> None:
    zone = np.ones((1, 10), dtype=bool)
    front = np.zeros((1, 10), dtype=bool)
    front[0, 0] = True
    hydrograph = np.array([0.0, 0.5, 1.0, 0.5, 0.0])
    shallow = storage_inflow_ratio(np.full((1, 10), 0.5), zone, front, 1.0, hydrograph, DT_S, CELL_M, CELL_M, 1.0)
    deep = np.full((1, 10), 0.0)
    deep[0, 0] = 0.5  # same front ground
    assert storage_inflow_ratio(deep, zone, front, 1.0, hydrograph, DT_S, CELL_M, CELL_M, 1.0) > shallow > 0
    assert np.isnan(storage_inflow_ratio(deep, ~zone, front, 1.0, hydrograph, DT_S, CELL_M, CELL_M, 1.0))


def test_station_flags_are_matched_by_position() -> None:
    product = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    stations = np.array([[1.0, 1.0], [2.0, 2.00001], [5.0, 5.0]])
    assert match_station_flags(stations, product, np.array([1, 0, 1], dtype=np.int8)).tolist() == [0, 1]


def _fake(tile_id: int, failing: frozenset = frozenset()) -> dict:
    if tile_id in failing:
        return {"tile_id": tile_id}
    return {"tile_id": tile_id, **{c: float(tile_id) for c in CHARACTERISTIC_COLUMNS}}


def test_shards_write_parts_that_a_plain_run_merges(tmp_path) -> None:
    ids = [1, 2, 3, 4, 5]
    _, failed = update_characteristics(tmp_path, ids, lambda t: _fake(t, frozenset({3})), "0/2", workers=1)
    assert failed == 1
    update_characteristics(tmp_path, ids, _fake, "1/2", workers=1)
    assert read_characteristics(tmp_path)["tile_id"].tolist() == [1, 2, 4, 5]
    path, failed = update_characteristics(tmp_path, ids, _fake, None, workers=1)
    assert failed == 0 and path.name == CHARACTERISTICS_NAME
    assert pd.read_csv(path)["tile_id"].tolist() == ids
    assert read_characteristics(tmp_path)["level_rise_m"].tolist() == [float(t) for t in ids]
