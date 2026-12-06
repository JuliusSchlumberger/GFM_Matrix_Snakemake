"""Test the calibration tile selection's antimeridian flag and its stratified sample."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sfincs_tiles"))
from select_calibration_tiles import strata, stratified_sample, touches_antimeridian  # noqa: E402


def test_antimeridian_flag_catches_tiles_stored_past_180_and_wrapped_ones() -> None:
    bounds = pd.DataFrame({"minx": [170.0, 178.3, -180.0, -179.0, -179.5],
                           "maxx": [172.0, 180.2, -178.0, 179.0, -178.0]})
    assert touches_antimeridian(bounds).tolist() == [False, True, True, True, False]


def test_strata_combine_the_latitude_band_with_each_drivers_median_half() -> None:
    drivers = pd.DataFrame({"bathtub_zone_km2": [1.0, 9.0, 5.0, 2.0], "peak_hold_h": [3.0, 1.0, 8.0, 4.0]},
                           index=[1, 2, 3, 4])
    lat = pd.Series([5.0, -30.0, 60.0, -23.4], index=[1, 2, 3, 4])
    assert strata(drivers, lat).tolist() == [
        "tropics/bathtub_zone_km2_lo/peak_hold_h_lo", "mid/bathtub_zone_km2_hi/peak_hold_h_lo",
        "high/bathtub_zone_km2_hi/peak_hold_h_hi", "tropics/bathtub_zone_km2_lo/peak_hold_h_hi"]


def test_a_stratified_sample_is_proportional_seeded_and_reproducible() -> None:
    stratum = pd.Series(["a"] * 60 + ["b"] * 30 + ["c"] * 10, index=range(100, 200))
    first = stratified_sample(stratum, 10, seed=7)
    assert first == stratified_sample(stratum, 10, seed=7)
    assert first != stratified_sample(stratum, 10, seed=8)
    assert stratum.loc[[int(t) for t in first]].value_counts().to_dict() == {"a": 6, "b": 3, "c": 1}
    assert first == sorted(first, key=int) and len(set(first)) == 10
    uneven = pd.Series(["a"] * 5 + ["b"] * 4 + ["c"] * 2, index=range(11))
    drawn = stratified_sample(uneven, 4, seed=1)  # quotas 1.82 / 1.45 / 0.73: the largest fractions round up
    assert uneven.loc[[int(t) for t in drawn]].value_counts().to_dict() == {"a": 2, "b": 1, "c": 1}
    with pytest.raises(ValueError):
        stratified_sample(stratum, 101, seed=1)
