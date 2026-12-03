"""SFINCS forcing from either storm-tide source: the product is put on COAST-HG's time axis."""

import sys
import tempfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import xarray as xr
import yaml
from shapely.geometry import Point

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))

from boundary_lines_geometry import NODE_LEVEL_SOURCE, TILE_STATIONS_GPKG, _tile_stations  # noqa: E402
from build_line_forcing import (  # noqa: E402
    attach_hydrographs, blended_shapes, common_window, peak_relative_shapes, read_hydrographs, stations_used,
)
from gfm_config import storm_tide_hydrograph_path, storm_tide_product_levels_path  # noqa: E402

LON, LAT = 10.0, 50.0
STEP = np.timedelta64(600, "s")
HALF = 720  # +-120 h


def _product(path: Path, half_window_steps: int = 432) -> np.ndarray:
    t = np.arange(-HALF, HALF + 1)
    series = np.full((1, 2, len(t)), np.nan, dtype=np.float32)
    inside = np.abs(t) <= half_window_steps
    for j, peak in enumerate((0.8, 1.2)):
        series[0, j, inside] = peak * np.cos(np.pi * t[inside] / (2 * half_window_steps + 2)) ** 2
    xr.Dataset({"storm_tide_hydrograph": (("stations", "return_period", "time"), series)},
               coords={"station_x_coordinate": ("stations", [LON]), "station_y_coordinate": ("stations", [LAT]),
                       "return_period": [10, 100], "time": t * STEP}).to_netcdf(path)
    return series[0, 1]


def _point(level_m: float) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({"rp100_level_m": [level_m]}, geometry=[Point(LON + 0.01, LAT)], crs="EPSG:4326")


def test_product_rp100_keeps_its_whole_window_and_peaks_at_zero_hours() -> None:
    for half_steps in (432, HALF):
        with tempfile.TemporaryDirectory() as tmp:
            nc = Path(tmp) / "product.nc"
            _product(nc, half_steps)
            _, _, series, peak_hr = read_hydrographs(nc)
            assert peak_hr[int(np.nanargmax(series[0]))] == 0.0
            assert np.isclose(np.nanmax(series), 1.2)  # RP100, not RP10
            window = common_window(series)
            assert (peak_hr[window][0], peak_hr[window][-1]) == (-half_steps / 6, half_steps / 6)


def test_common_window_is_the_shortest_stations_and_never_holds_an_end_level() -> None:
    peak_hr = np.arange(-120.0, 121.0)
    long, short = np.zeros(241), np.full(241, np.nan)
    short[48:193] = 0.0
    window = common_window(np.vstack([long, short]))
    assert (peak_hr[window][0], peak_hr[window][-1]) == (-72.0, 72.0)
    with pytest.raises(ValueError):
        common_window(np.full((1, 241), np.nan))


def test_blend_peaks_at_zero_where_its_stations_peak_at_different_times() -> None:
    t = np.arange(50.0)
    shapes = peak_relative_shapes(np.vstack([np.exp(-((t - 15) / 4) ** 2), np.exp(-((t - 35) / 4) ** 2),
                                             np.full(50, np.nan)]))
    stations = np.array([[10.0, 50.0], [10.2, 50.0], [14.0, 50.0]])  # the third too far to be used
    at = np.array([[10.1, 50.0], [10.05, 50.0]])
    assert stations_used(at, stations, 3).tolist() == [0, 1]
    out = blended_shapes(at, stations, shapes, 3, 3.0)["shape"]
    assert np.isfinite(out).all() and np.allclose(out.max(axis=1), 0.0)


def test_product_forcing_peak_equals_the_boundary_level() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        nc = Path(tmp) / "product.nc"
        _product(nc)
        points, hydro = attach_hydrographs(_point(2.35), nc)
        assert np.isclose(hydro[0].max(), 2.35)
        assert np.isclose(float(points.mdt_offset_m.iloc[0]), 2.35 - 1.2, atol=1e-4)
        assert hydro.elapsed_hr.iloc[int(np.argmax(hydro[0].to_numpy()))] == 72.0
        assert hydro.elapsed_hr.iloc[-1] == 144.0


def test_config_picks_the_hydrograph_file_of_the_storm_tide_source() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cfg = {"paths": {"root": "/data", "processed_inputs_dir": "{root}/processed_inputs"},
               "boundary_conditions": {"storm_tide_source": "gfm_product",
                                       "storm_tide_product_dir": "{processed_inputs_dir}/storm_tide_product",
                                       "coast_hg_path": "{root}/inputs/COAST_HG/COAST-HG_RP100.nc"}}
        path = Path(tmp) / "config.yml"
        path.write_text(yaml.safe_dump(cfg))
        assert storm_tide_hydrograph_path(path) == Path(
            "/data/processed_inputs/storm_tide_product/GFM_storm_tide_hydrographs.nc")
        assert storm_tide_product_levels_path(path) == Path(
            "/data/processed_inputs/storm_tide_product/GFM_storm_tide_levels.nc")
        cfg["boundary_conditions"]["storm_tide_source"] = "coast_rp"
        path.write_text(yaml.safe_dump(cfg))
        assert storm_tide_hydrograph_path(path) == Path("/data/inputs/COAST_HG/COAST-HG_RP100.nc")
        assert storm_tide_product_levels_path(path) is None


def test_boundary_line_stations_leave_out_the_coastline_nodes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        lon, lat = np.array([10.0, 10.1, 10.2]), np.array([50.0, 50.0, 50.0])
        levels = Path(tmp) / "levels.nc"
        xr.Dataset({"level_source": ("stations", np.array(["gtsm_era5", NODE_LEVEL_SOURCE, "coast_rp"]))},
                   coords={"station_x_coordinate": ("stations", lon),
                           "station_y_coordinate": ("stations", lat)}).to_netcdf(levels)
        tile = Path(tmp) / "1"
        (tile / TILE_STATIONS_GPKG).parent.mkdir(parents=True)
        # A fourth station holds levels of another scenario only: not a RP100_SLR_0 station.
        gpd.GeoDataFrame({"station_index": np.array([0, 1, 2, 3], dtype=np.int32),
                          "RP100_SLR_0": np.array([120, 130, 140, -32768], dtype=np.int16),
                          "RP10_SLR_0": np.array([100, 110, 120, 90], dtype=np.int16)},
                         geometry=gpd.points_from_xy([*lon, 10.3], [*lat, 50.0]), crs="EPSG:4326",
                         ).to_file(tile / TILE_STATIONS_GPKG)
        st = _tile_stations(tile, levels)
        assert st.station_index.tolist() == [0, 2]
        assert np.allclose(st.rp100_level_m, [1.2, 1.4])
        assert len(_tile_stations(tile)) == 3
