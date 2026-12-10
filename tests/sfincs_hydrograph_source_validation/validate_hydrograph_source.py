"""SFINCS forcing from either storm-tide source: the product is put on COAST-HG's time axis."""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))

from build_coast_forcing import (  # noqa: E402
    blended_shapes, common_window, peak_relative_shapes, read_hydrographs, stations_used,
)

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


def test_product_rp100_keeps_its_whole_window_and_peaks_at_zero_hours() -> None:
    for half_steps in (432, HALF):
        with tempfile.TemporaryDirectory() as tmp:
            nc = Path(tmp) / "product.nc"
            _product(nc, half_steps)
            _, _, series, peak_hr = read_hydrographs(nc, 100)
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



def test_product_series_is_the_calibrations_return_period() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        nc = Path(tmp) / "product.nc"
        _product(nc)
        assert np.isclose(np.nanmax(read_hydrographs(nc, 10)[2]), 0.8)
        assert np.isclose(np.nanmax(read_hydrographs(nc, 100)[2]), 1.2)
        with pytest.raises(KeyError):
            read_hydrographs(nc, 500)  # not in the product: no silent fallback to another return period


def test_a_tile_reads_only_the_points_its_cells_blend_and_finds_the_same_neighbours() -> None:
    from build_coast_forcing import _neighbours, hydrograph_rows
    rng = np.random.default_rng(0)
    points = np.column_stack([LON + rng.uniform(-2, 2, 200), LAT + rng.uniform(-1, 1, 200)])
    cells = np.column_stack([LON + rng.uniform(-0.2, 0.2, 30), LAT + rng.uniform(-0.1, 0.1, 30)])
    t = np.arange(-HALF, HALF + 1)
    with tempfile.TemporaryDirectory() as tmp:
        nc = Path(tmp) / "product.nc"
        series = np.broadcast_to(np.arange(len(points), dtype=np.float32)[:, None, None], (len(points), 1, len(t)))
        xr.Dataset({"storm_tide_hydrograph": (("stations", "return_period", "time"), series)},
                   coords={"station_x_coordinate": ("stations", points[:, 0]),
                           "station_y_coordinate": ("stations", points[:, 1]),
                           "return_period": [100], "time": t * STEP}).to_netcdf(nc)
        rows = hydrograph_rows(nc, cells, 5)
        lon, lat, read, _ = read_hydrographs(nc, 100, rows)
    assert len(rows) < len(points) and (read[:, 0] == rows).all()
    among_rows = _neighbours(cells, np.column_stack([lon, lat]), 5)[1]
    assert (rows[among_rows] == _neighbours(cells, points, 5)[1]).all()
