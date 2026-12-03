"""Test the int16-cm encoding of boundary water levels, in numpy and via GeoPackage.

Stations must share the DEM's int16-cm precision, since
flood_model._idw_seed_values compares them directly against the decoded DEM.
"""

import sys
import tempfile
from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely.geometry import Point, box

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import boundaries as bnd  # noqa: E402
import rasters  # noqa: E402


def test_encode_decode_roundtrip() -> None:
    print("=== encode_waterlevel_cm / decode_waterlevel_cm: pure round-trip ===")
    values_m = np.array([0.0, 2.35, -1.20, 9.99, 0.001, -0.001], dtype=np.float64)
    encoded = rasters.encode_waterlevel_cm(values_m)
    assert encoded.dtype == np.int16, encoded.dtype
    assert list(encoded) == [0, 235, -120, 999, 0, 0], list(encoded)
    decoded = rasters.decode_waterlevel_cm(encoded)
    assert np.allclose(decoded, np.round(values_m, 2), atol=1e-6), decoded
    print(f"PASS: {values_m} -> encoded {list(encoded)} (int16 cm) -> decoded {decoded} (matches, rounded to nearest cm)")
    print()


def test_encode_empty_array() -> None:
    print("=== encode_waterlevel_cm: empty array (dry/no-station tile placeholder) ===")
    empty = np.array([], dtype=np.float64)
    encoded = rasters.encode_waterlevel_cm(empty)
    assert encoded.dtype == np.int16, encoded.dtype
    assert len(encoded) == 0, encoded
    print("PASS: empty input -> empty int16 output, no crash (the min/max check that would "
          "raise on an empty array is correctly bypassed)")
    print()


def _stations(levels: dict[int, float], column: str) -> gpd.GeoDataFrame:
    # A station cache: one row per station index with a level, in index order.
    idx = sorted(levels)
    return gpd.GeoDataFrame({column: [levels[i] for i in idx], bnd.STATION_INDEX: np.array(idx, dtype=np.int32)},
                            geometry=[Point(10.0 + 0.1 * i, 50.0) for i in idx], crs="EPSG:4326")


def test_tile_boundaries_store_int16_levels_and_each_scenarios_own_stations(tmp_path: Path) -> None:
    stations = gpd.GeoDataFrame(
        {bnd.STATION_INDEX: np.array([3, 7, 9], dtype=np.int32),
         "RP100_SLR_0": [2.35, -1.20, 9.99], "RP100_SLR_500": [2.85, np.nan, 10.49]},
        geometry=[Point(10.0, 50.0), Point(11.0, 51.0), Point(12.0, 52.0)], crs="EPSG:4326")
    path = tmp_path / bnd.BOUNDARIES_FILENAME
    bnd.save_tile_boundaries(stations, path)

    raw = gpd.read_file(path)
    assert np.issubdtype(raw["RP100_SLR_0"].dtype, np.integer)
    assert raw["RP100_SLR_0"].tolist() == [235, -120, 999]
    assert raw["RP100_SLR_500"].tolist() == [285, rasters.WATERLEVEL_NODATA_INT16, 1049]
    slr0 = bnd.read_scenario_boundaries(path, "RP100", "SLR_0")
    assert slr0.columns.tolist() == ["SLR_0", "geometry"] and slr0["SLR_0"].tolist() == [235, -120, 999]
    slr500 = bnd.read_scenario_boundaries(path, "RP100", "SLR_500")
    assert slr500["SLR_500"].tolist() == [285, 1049]
    assert [p.x for p in slr500.geometry] == [10.0, 12.0]
    assert np.allclose(rasters.decode_waterlevel_cm(slr500["SLR_500"].to_numpy()), [2.85, 10.49], atol=1e-6)


def test_tile_boundaries_without_stations_keep_their_scenario_columns(tmp_path: Path) -> None:
    empty = gpd.GeoDataFrame({bnd.STATION_INDEX: np.array([], dtype=np.int32), "RP100_SLR_0": np.array([], float)},
                             geometry=gpd.GeoSeries([], crs="EPSG:4326"), crs="EPSG:4326")
    path = tmp_path / bnd.BOUNDARIES_FILENAME
    bnd.save_tile_boundaries(empty, path)
    assert bnd.read_scenario_boundaries(path, "RP100", "SLR_0").empty


def test_extract_tile_boundaries_reproduces_each_scenarios_own_selection(tmp_path: Path) -> None:
    caches = {}
    for (rp, slr), levels in {("RP100", "SLR_0"): {0: 1.0, 1: 1.1, 2: 1.2, 40: 9.0},
                              ("RP100", "SLR_500"): {0: 1.5, 2: 1.7, 40: 9.5}}.items():
        caches[(rp, slr)] = tmp_path / f"stations_{rp}_{slr}.gpkg"
        _stations(levels, slr).to_file(caches[(rp, slr)], driver="GPKG")
    tile = gpd.GeoDataFrame(geometry=[box(9.9, 49.9, 10.3, 50.1)], crs="EPSG:4326")
    mask_dir = tmp_path / "mask"
    mask_dir.mkdir()

    stations = bnd.extract_tile_boundaries(tile, caches, buffer_deg=0.05, min_search_size_deg=0.0,
                                           mask_dir=mask_dir, connectivity_resolution_m=1000.0,
                                           connectivity_water_fraction_threshold=0.5)
    assert stations[bnd.STATION_INDEX].tolist() == [0, 1, 2]  # station 40 lies outside the search box
    path = tmp_path / bnd.BOUNDARIES_FILENAME
    bnd.save_tile_boundaries(stations, path)
    for (rp, slr), cache in caches.items():
        search = {"buffer_deg": 0.05, "min_search_size_deg": 0.0}
        own = bnd.select_stations_for_tile(bnd.read_stations_cache(cache, bnd.station_search_bounds(tile, **search)),
                                           tile, **search)
        got = bnd.read_scenario_boundaries(path, rp, slr)
        assert got[slr].tolist() == rasters.encode_waterlevel_cm(own[slr].to_numpy()).tolist()
        assert [(p.x, p.y) for p in got.geometry] == [(p.x, p.y) for p in own.geometry]


def main() -> None:
    test_encode_decode_roundtrip()
    test_encode_empty_array()
    with tempfile.TemporaryDirectory() as tmp:
        test_tile_boundaries_store_int16_levels_and_each_scenarios_own_stations(Path(tmp))
    print("All waterlevel-encoding validation checks passed.")


if __name__ == "__main__":
    main()
