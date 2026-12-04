"""Coast-mode SFINCS forcing (coast_forcing) on synthetic tiles, its msk built as build_sfincs_tile does."""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import xarray as xr
from affine import Affine
from pyproj import Transformer

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sfincs_tiles"))

from build_coast_forcing import (  # noqa: E402
    INTERP_TOL_M, MAX_MATCH_KM, MSK_ACTIVE, MSK_BOUNDARY, blended_shapes, coarsen_mask, coast_forcing, coast_msk,
    level_at_nearest_seed, open_sea, peak_relative_shapes, production_seed_levels,
)
from calibration_paths import BOUNDARIES_FILENAME  # noqa: E402
from subgrid_coast import native_mask_on_grid  # noqa: E402

RULE = {"knn": 5, "idw_power": 3.0, "river_code": 3}  # production's seeding (simulation.flooding)
OFFSET_CELLS = 3  # sfincs.coast_offset_cells
MAIN_RES_M, SUBGRID = 1000.0, 4  # coarser than production's 120 m / 4, to stay small
HOURS = np.arange(-12, 13)


def _broad(peak_m: float) -> np.ndarray:
    return peak_m * np.cos(np.pi * HOURS / 26) ** 2


def _narrow(peak_m: float) -> np.ndarray:
    return peak_m * np.exp(-(HOURS / 3.0) ** 2)


def _coast_case(root: Path, tile: tuple, land: tuple, seeds: list, hydrographs: list, crs: str) -> dict:
    """Write a tile's inputs/ and a product hydrograph file, then build its msk and forcing.

    tile, land: (minx, miny, maxx, maxy) degrees; seeds: (lon, lat, RP100_SLR_0 level m) of
    boundaries.gpkg; hydrographs: (lon, lat, RP100 series m above local MSL on HOURS).
    """
    inputs = root / "tile" / "inputs"
    inputs.mkdir(parents=True)
    dx, dy = 0.005, 0.0025
    transform = Affine(dx, 0, tile[0], 0, -dy, tile[3])
    width, height = round((tile[2] - tile[0]) / dx), round((tile[3] - tile[1]) / dy)
    lon = tile[0] + (np.arange(width) + 0.5) * dx
    lat = tile[3] - (np.arange(height) + 0.5) * dy
    is_land = ((lon[None, :] >= land[0]) & (lon[None, :] <= land[2])
               & (lat[:, None] >= land[1]) & (lat[:, None] <= land[3]))
    # float32 with raster_format.nodata, as rasters.save_raster writes a tile's mask.tif
    with rasterio.open(inputs / "mask.tif", "w", driver="GTiff", height=height, width=width, count=1,
                       dtype="float32", crs="EPSG:4326", transform=transform, nodata=-9999) as dst:
        dst.write(np.where(is_land, 0, 1).astype(np.float32), 1)
    gpd.GeoDataFrame({"station_index": np.arange(len(seeds), dtype=np.int32),
                      "RP100_SLR_0": np.array([round(s[2] * 100) for s in seeds], dtype=np.int16)},
                     geometry=gpd.points_from_xy([s[0] for s in seeds], [s[1] for s in seeds]), crs="EPSG:4326",
                     ).to_file(inputs / BOUNDARIES_FILENAME)
    series = np.stack([[h[2] * 0.8, h[2]] for h in hydrographs]).astype(np.float32)  # RP10, RP100
    nc = root / "hydrographs.nc"
    xr.Dataset({"storm_tide_hydrograph": (("stations", "return_period", "time"), series)},
               coords={"station_x_coordinate": ("stations", [h[0] for h in hydrographs]),
                       "station_y_coordinate": ("stations", [h[1] for h in hydrographs]),
                       "return_period": [10, 100], "time": HOURS * np.timedelta64(3600, "s")}).to_netcdf(nc)
    # SFINCS grid: an axis-aligned UTM rectangle around the tile (build_sfincs_tile's is rotated).
    edge = np.linspace(0, 1, 50)
    ring_lon = np.concatenate([tile[0] + edge * (tile[2] - tile[0]), np.full(50, tile[2]),
                               tile[0] + edge * (tile[2] - tile[0]), np.full(50, tile[0])])
    ring_lat = np.concatenate([np.full(50, tile[1]), tile[1] + edge * (tile[3] - tile[1]),
                               np.full(50, tile[3]), tile[1] + edge * (tile[3] - tile[1])])
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(ring_lon, ring_lat)
    x0, y1 = np.floor(x.min() / MAIN_RES_M) * MAIN_RES_M, np.ceil(y.max() / MAIN_RES_M) * MAIN_RES_M
    shape = (int(np.ceil((y1 - y.min()) / MAIN_RES_M)), int(np.ceil((x.max() - x0) / MAIN_RES_M)))
    main = Affine(MAIN_RES_M, 0, x0, 0, -MAIN_RES_M, y1)
    fine = native_mask_on_grid(inputs / "mask.tif", main @ Affine.scale(1 / SUBGRID), crs,
                               (shape[0] * SUBGRID, shape[1] * SUBGRID))
    coarse = coarsen_mask(fine, SUBGRID)
    msk = coast_msk(coarse, RULE["river_code"], OFFSET_CELLS)
    points, hydro, start, stats = coast_forcing(msk, main, crs, inputs.parent, RULE, nc,
                                                start_cells=open_sea(coarse) & (msk == MSK_ACTIVE))
    return {"msk": msk, "points": points, "series": hydro.drop(columns="elapsed_hr").to_numpy().T,
            "elapsed_hr": hydro["elapsed_hr"].to_numpy(), "start": start, "stats": stats, "tile_dir": inputs.parent}


# A tile ending 0.01 deg short of the antimeridian, so the calibration keeps it
# (select_calibration_tiles.touches_antimeridian): an island, sea to the edges, one seed
# station and one hydrograph station just across 180 deg.
ANTIMERIDIAN_TILE = (179.0, 64.5, 179.99, 65.0)


@pytest.fixture(scope="module")
def antimeridian(tmp_path_factory: pytest.TempPathFactory) -> dict:
    return _coast_case(
        tmp_path_factory.mktemp("antimeridian"), ANTIMERIDIAN_TILE, land=(179.2, 64.6, 179.85, 64.9),
        seeds=[(179.25, 64.95, 2.0), (-179.98, 64.75, 3.0)],
        hydrographs=[(179.1, 64.75, _broad(1.2)), (-179.97, 64.75, _narrow(1.6))],
        crs="EPSG:32660")


def test_forcing_points_lie_on_boundary_cells_inside_a_tile_just_short_of_the_antimeridian(antimeridian: dict) -> None:
    points, msk = antimeridian["points"], antimeridian["msk"]
    assert len(points) > 10 and antimeridian["stats"]["n_boundary_cells"] >= len(points)
    assert (msk[points["row"], points["col"]] == MSK_BOUNDARY).all()
    minx, miny, maxx, maxy = ANTIMERIDIAN_TILE
    assert points.geometry.x.between(minx, maxx).all() and points.geometry.y.between(miny, maxy).all()


def test_forcing_near_the_antimeridian_is_finite_and_within_its_stations(antimeridian: dict) -> None:
    series, start, msk = antimeridian["series"], antimeridian["start"], antimeridian["msk"]
    assert np.isfinite(series).all() and np.isfinite(antimeridian["elapsed_hr"]).all()
    assert antimeridian["elapsed_hr"][0] == 0 and (np.diff(antimeridian["elapsed_hr"]) > 0).all()
    assert np.isfinite(start[msk == MSK_BOUNDARY]).all()
    levels = antimeridian["points"]["rp100_level_m"]
    assert levels.between(2.0, 3.0).all() and np.allclose(series.max(axis=1), levels)
    assert antimeridian["stats"]["max_interp_error_m"] <= INTERP_TOL_M


def test_stations_across_the_antimeridian_force_the_coast_next_to_them(antimeridian: dict) -> None:
    # The stations at -179.97/-179.98 lie a few km east of the east coast. Measured in plain
    # longitude they would be ~360 deg away: the east coast would take the west seed's 2.0 m and
    # the west station's broad hydrograph.
    points, series = antimeridian["points"], antimeridian["series"]
    east, west = (points.geometry.x > 179.88).to_numpy(), (points.geometry.x < 179.2).to_numpy()
    assert east.any() and west.any()
    assert (points.loc[east, "rp100_level_m"] > 2.5).all() and (points.loc[west, "rp100_level_m"] < 2.5).all()
    assert (points.loc[east, "hydrograph_station"] == 1).all()
    assert (points.loc[east, "hydrograph_dist_km"] < MAX_MATCH_KM).all() and (points.loc[east, "n_hydrographs"] == 2).all()
    level = points.loc[east, "rp100_level_m"].to_numpy()[:, None]
    off_narrow = np.abs(series[east] - (level + _narrow(1.6) - 1.6)).mean(axis=1)
    off_broad = np.abs(series[east] - (level + _broad(1.2) - 1.2)).mean(axis=1)
    assert (off_narrow < off_broad).all()


# A straight north-south coast at 3.3 E, land to the east.
NORTH_SEA_TILE, NORTH_SEA_LAND = (3.0, 51.0, 3.5, 51.5), (3.3, 51.0, 3.5, 51.5)


def test_boundary_cell_series_peaks_at_its_seed_level_with_the_mdt_added(tmp_path: Path) -> None:
    # The hydrograph is above local MSL, the seed level (boundaries.gpkg) a total level
    # including MDT: the series is the hydrograph shifted up by MDT, its peak the seed level.
    peak_m, mdt_m = 1.2, 0.3
    hydrograph_m = _broad(peak_m)
    case = _coast_case(tmp_path, NORTH_SEA_TILE, NORTH_SEA_LAND, seeds=[(3.2, 51.25, peak_m + mdt_m)],
                       hydrographs=[(3.1, 51.25, hydrograph_m)], crs="EPSG:32631")
    series, msk = case["series"], case["msk"]
    assert len(series) > 10
    assert np.allclose(series.max(axis=1), peak_m + mdt_m)
    assert np.allclose(case["points"]["rp100_level_m"], peak_m + mdt_m)
    assert np.allclose(series - hydrograph_m, mdt_m, atol=1e-6)
    assert np.allclose(case["start"][msk == MSK_BOUNDARY], hydrograph_m[0] + mdt_m, atol=1e-6)


def test_two_station_blend_lies_between_its_stations_and_leans_to_the_nearer() -> None:
    stations = np.array([[3.0, 51.0], [3.0, 51.36]])  # 40 km apart
    shapes = peak_relative_shapes(np.vstack([_broad(1.2), _narrow(1.6)]))
    at = np.column_stack([np.full(9, 3.0), np.linspace(51.02, 51.34, 9)])  # from the broad station to the narrow
    blend = blended_shapes(at, stations, shapes, knn=5, idw_power=3.0)
    assert (blend["n_used"] == 2).all()
    assert ((blend["shape"] >= shapes.min(axis=0) - 1e-12) & (blend["shape"] <= shapes.max(axis=0) + 1e-12)).all()
    # 6 h before the peak the narrow shape is the lower one: the blend falls toward it
    assert (np.diff(blend["shape"][:, list(HOURS).index(-6)]) < 0).all()


def test_forcing_between_two_stations_lies_between_them_and_peaks_at_the_nearest_seed(tmp_path: Path) -> None:
    case = _coast_case(tmp_path, NORTH_SEA_TILE, NORTH_SEA_LAND,
                       seeds=[(3.2, 51.02, 1.0), (3.2, 51.48, 2.0)],
                       hydrographs=[(3.2, 51.05, _broad(1.2)), (3.2, 51.45, _narrow(1.6))], crs="EPSG:32631")
    points, series = case["points"], case["series"]
    level = points["rp100_level_m"].to_numpy()
    assert ((level >= 1.0) & (level <= 2.0)).all()
    assert level[points.geometry.y.argmax()] > level[points.geometry.y.argmin()]
    seed_lonlat, seed_level = production_seed_levels(case["tile_dir"], RULE)
    nearest = level_at_nearest_seed(np.column_stack([points.geometry.x, points.geometry.y]), seed_lonlat, seed_level)
    assert np.allclose(series.max(axis=1), nearest)
    shapes = np.vstack([_broad(1.2) - 1.2, _narrow(1.6) - 1.6])
    assert ((series >= level[:, None] + shapes.min(axis=0) - 1e-6)
            & (series <= level[:, None] + shapes.max(axis=0) + 1e-6)).all()
