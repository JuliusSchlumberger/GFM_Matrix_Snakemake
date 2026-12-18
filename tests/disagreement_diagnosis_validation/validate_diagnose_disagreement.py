import sys
from pathlib import Path

import numpy as np
import pandas as pd
from affine import Affine

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "validation"))
import diagnose_disagreement as dd  # noqa: E402

_RES = 1 / 3600.0
_T = Affine(_RES, 0, 0.0, 0, -_RES, 50.0)


def test_bathtub_stops_at_a_ridge_above_the_forcing_level():
    z = np.zeros((5, 7), dtype="float32")
    z[:, 3] = 5.0  # ridge
    mask = np.zeros_like(z)
    mask[:, 0] = dd._OCEAN
    connected = dd._bathtub_connected(z, mask, np.full_like(z, 2.0))
    assert connected[:, 1:3].all()
    assert not connected[:, 3:].any()


def test_forcing_field_lies_between_the_station_levels_and_grows_with_distance():
    stations = pd.DataFrame({"lon": [0.0, 0.05], "lat": [49.98, 49.98], "level_m": [2.0, 4.0]})
    level, dist_km = dd._forcing_field(stations, _T, (72, 180), 50.0)
    assert level.shape == (72, 180)
    assert 2.0 <= level.min() and level.max() <= 4.0
    assert level[:, 0].mean() < level[:, -1].mean()
    assert dist_km[0, 90] > dist_km[-1, 0]


def test_sea_distance_grows_away_from_ocean_cells():
    mask = np.zeros((4, 50), dtype="float32")
    mask[:, 0] = dd._OCEAN
    km = dd._sea_distance_km(mask, _T, 50.0)
    assert (km[:, 0] == 0).all()
    assert np.all(np.diff(km[0]) > 0)
    assert 0.9 < km[0, 49] < 1.0  # 49 arcsec of longitude at 50N


def _synthetic_region():
    shape = (20, 30)
    z = np.tile(np.linspace(-1.0, 4.0, shape[1], dtype="float32"), (shape[0], 1))
    mask = np.zeros(shape, dtype="float32")
    mask[:, 0] = dd._OCEAN
    fraction = (z <= 2.0).astype("float32")
    fraction[:, 0] = 0.0
    water = mask == dd._OCEAN
    stations = pd.DataFrame({"lon": [0.0], "lat": [49.995], "level_m": [2.0]})
    return dd.Region([0.0, 49.9945, 30 * _RES, 50.0], _T, shape, 50.0, z, mask, np.full(shape, np.nan, "float32"),
                     stations, np.full(shape, 2.0, "float32"), np.zeros(shape, "float32"),
                     dd._sea_distance_km(mask, _T, 50.0), fraction, water, np.ones(shape, bool), np.ones(shape, bool),
                     np.full(shape, 40, "int16"), "XXX", 1.0, 0.01, 0.5)


def test_a_flood_short_of_the_reachable_peak_level_is_a_miss_from_attenuation():
    import sweep_forcing_friction as sw
    region = _synthetic_region()
    exact = np.where(region.dem <= 2.0, 1.0, 0.0).astype("float32")
    assert sw.score(region, exact)["CSI"] == 1.0
    short = np.where(region.dem <= 1.0, 1.0, 0.0).astype("float32")
    df, stats, cause, land_use = dd.classify(region, short, np.where(short > 0, 1.0, np.nan))
    assert stats["EB"] == 0.0 and 0 < stats["CSI"] < 1
    assert set(np.unique(cause[(region.dem > 1.0) & (region.dem <= 2.0)])) == {13}
    assert df.set_index("code").loc[[11, 12, 20], "area_km2"].sum() == 0.0
    assert land_use.index[0].startswith("40")


def test_misses_above_the_peak_or_behind_higher_ground_are_forcing_too_low():
    region = _synthetic_region()
    region.dem[:, 10] = 3.0  # ridge above the 2 m peak; benchmark floods behind it up to 2 m
    region.fraction[:] = (region.dem <= 2.5).astype("float32")
    region.fraction[:, 0] = 0.0
    none = np.zeros(region.shape, dtype="float32")
    _, _, cause, _ = dd.classify(region, none, np.full(region.shape, np.nan, "float32"))
    behind = (np.arange(region.shape[1]) > 10) & (region.dem[0] <= 2.0 - dd.LEVEL_TOL_M)
    assert (cause[:, behind] == 12).all()
    assert (cause[:, (region.dem[0] > 2.0 + dd.LEVEL_TOL_M) & (region.dem[0] <= 2.5)] == 11).all()
    assert (cause[:, 1:10][region.dem[:, 1:10] <= 2.0] == 13).all()


def _fake_sfincs_run(root, region, return_period):
    import geopandas as gpd
    import rasterio
    import xarray as xr
    from shapely.geometry import box

    tile_poly = box(0.0, 50.0 - 20 * _RES, 25 * _RES, 50.0)
    gpkg = root / "tiles.gpkg"
    gpd.GeoDataFrame({"tile_id": [7]}, geometry=[tile_poly], crs=4326).to_file(gpkg)
    sdir = root / "calib" / "7" / "sfincs_model"
    sdir.mkdir(parents=True)
    (root / "calib" / "resolved_config.yml").write_text(f"calibration_return_period: {return_period}\n")
    hmax = np.full(region.shape, np.nan, dtype="float32")
    hmax[:, 20:] = 0.5
    with rasterio.open(sdir / "hmax_subgrid.tif", "w", driver="GTiff", height=20, width=30, count=1,
                       dtype="float32", crs="EPSG:4326", transform=_T, nodata=np.nan) as dst:
        dst.write(hmax, 1)
    msk = np.ones((10, 15), dtype="float32")
    msk[:, :5] = 0
    xr.Dataset({"msk": (("n", "m"), msk)}).to_netcdf(sdir / "sfincs_map.nc")
    return {"paths": {"root": str(root)}, "tile_grid": {"path": str(gpkg)}}


def test_sfincs_depth_is_scored_on_its_active_cells_inside_its_own_tile(tmp_path):
    region = _synthetic_region()
    cfg = _fake_sfincs_run(tmp_path, region, 100)
    wet, depth = dd.sfincs_model(cfg, region, "calib", "RP100")
    assert np.isnan(wet[:, :10]).all()  # inactive SFINCS cells
    assert np.isnan(wet[:, 25:]).all()  # outside the tile polygon
    assert (wet[:, 10:20] == 0).all() and (wet[:, 20:25] == 1).all()
    assert np.allclose(depth[:, 20:25], 0.5) and np.isnan(depth[:, 10:20]).all()


def test_sfincs_run_at_another_return_period_is_refused(tmp_path):
    import pytest

    region = _synthetic_region()
    cfg = _fake_sfincs_run(tmp_path, region, 500)
    with pytest.raises(SystemExit):
        dd.sfincs_model(cfg, region, "calib", "RP100")
