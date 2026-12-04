"""Synthetic checks of the through-water gauge selection of src/tide_correction."""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import tide_correction as tc  # noqa: E402


def _two_fjords(tmp_path: Path) -> Path:
    # land everywhere except two north-south fjords at lon -0.05 and +0.05 joined by open sea south of
    # lat -0.3; within each fjord the gauge and point are 5.6 km apart, across fjords 11 km
    land = gpd.GeoDataFrame(geometry=[box(-1, -0.3, -0.06, 1), box(-0.04, -0.3, 0.04, 1), box(0.06, -0.3, 1, 1)],
                            crs="EPSG:4326")
    path = tmp_path / "land.gpkg"
    land.to_file(path)
    return path


def test_gauge_in_the_next_fjord_does_not_correct_the_point(tmp_path: Path) -> None:
    gauges = np.array([[-0.05, 0.05], [0.05, 0.05]])
    points = np.array([[-0.05, 0.0], [0.05, 0.0]])
    links = tc.water_links(points, gauges, _two_fjords(tmp_path), workers=1)
    assert links.toarray().tolist() == [[True, False], [False, True]]
    factor, count = tc.correction_factors(points, gauges, np.log([2.0, 0.5]), links=links, correlation_km=None)
    assert np.allclose(factor, [2.0, 0.5]) and count.tolist() == [1, 1]
    unlinked, n = tc.correction_factors(points, gauges, np.log([2.0, 0.5]), correlation_km=None)
    assert np.allclose(unlinked, 1.0) and n.tolist() == [2, 2]


def _fits(**overrides) -> pd.DataFrame:
    # two records of one site (0.5 km apart) and one site 50 km away; record 0 is preferred (research quality)
    df = pd.DataFrame({"file_name": ["site_a-1-xxx-cmems", "site_a-2-xxx-uhslc_fd", "site_b-3-xxx-cmems"],
                       "lon": [0.0, 0.0045, 0.45], "lat": [0.0, 0.0, 0.0], "n_years": [3, 18, 10],
                       "cover": [1.0, 1.0, 1.0], "floor_share": [0.0, 0.0, 0.0], "range_m": [2.0, 2.0, 2.0]})
    for k, v in overrides.items():
        df[k] = v
    return df


def test_site_keeps_its_preferred_record_when_both_fit() -> None:
    assert tc.usable_sites(_fits()).tolist() == [True, False, True]


def test_site_falls_back_to_its_other_record_when_the_preferred_one_fails() -> None:
    assert tc.usable_sites(_fits(cover=[0.1, 1.0, 1.0])).tolist() == [False, True, True]


def _km_east(km: float) -> np.ndarray:
    return np.array([[km / (tc.EARTH_RADIUS_KM * np.pi / 180.0), 0.0]])


def test_one_gauge_counts_less_the_farther_it_is() -> None:
    point = np.zeros((1, 2))
    near, far = (tc.kriged_log_ratio(point[0], _km_east(km), np.log([2.0])) for km in (1.0, 20.0))
    assert near == pytest.approx(np.exp(-1.0 / tc.CORRELATION_KM) * np.log(2.0), rel=1e-6)
    assert far == pytest.approx(np.exp(-20.0 / tc.CORRELATION_KM) * np.log(2.0), rel=1e-6)
    assert 0 < far < near < np.log(2.0)


def test_gauges_clustered_on_one_side_share_their_weight() -> None:
    point = np.zeros(2)
    alone = tc.kriged_log_ratio(point, _km_east(10.0), np.log([2.0]))
    pair = tc.kriged_log_ratio(point, np.vstack([_km_east(10.0), _km_east(10.5)]), np.log([2.0, 2.0]))
    assert alone < pair < 1.1 * alone


def test_factor_without_a_gauge_is_one() -> None:
    factor, count = tc.correction_factors(np.zeros((1, 2)), _km_east(40.0), np.log([2.0]))
    assert factor.tolist() == [1.0] and count.tolist() == [0]


def _gesla_file(path: Path, step_min: int, days: float) -> Path:
    t = pd.date_range("2000-01-01", periods=int(days * 1440 / step_min), freq=f"{step_min}min")
    flags = np.where(np.arange(len(t)) % 10 == 0, 0, 1)  # every tenth sample not for use
    with open(path, "w") as f:
        f.write("# header\n")
        for ti, u in zip(t, flags):
            f.write(f"{ti:%Y/%m/%d} {ti:%H:%M:%S} 1.000 1 {u}\n")
    return path


def test_fit_span_does_not_depend_on_the_sampling_step(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(tc, "READ_CHUNK_ROWS", 500)
    for step in (1, 15):
        t, z = tc.first_valid_days(_gesla_file(tmp_path / f"rec_{step}", step, 3.0), 2.0)
        span_days = (t.iloc[-1] - t.iloc[0]) / pd.Timedelta(days=1)
        assert 2.0 - step / 1440 - 1e-9 <= span_days <= 2.0
        assert len(t) == len(z)


def test_a_read_error_that_outlasts_the_retries_raises(tmp_path: Path, monkeypatch) -> None:
    attempts = []

    def unreadable(*args, **kwargs):
        attempts.append(args)
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(tc.pd, "read_csv", unreadable)
    with pytest.raises(OSError):
        tc.first_valid_days(_gesla_file(tmp_path / "rec", 15, 3.0), 2.0)
    assert len(attempts) == 4  # retry_transient_io's default attempts


def test_a_record_that_does_not_parse_is_counted_and_left_out(tmp_path: Path) -> None:
    _gesla_file(tmp_path / "short", 15, 3.0)  # parses, but shorter than MIN_DAYS: no fit
    (tmp_path / "garbled").write_text("# header\n2000/01/01 00:00:00 not_a_level 1 1\n")
    with pytest.raises(tc.MalformedRecord):
        tc.first_valid_days(tmp_path / "garbled", 2.0)
    fits, malformed = tc._fit_task((str(tmp_path), ["short", "garbled"]))
    assert fits == [None, None] and malformed == ["garbled"]
