"""Functions for extracting water-level boundary points for a tile and scenario."""

import logging
import math
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import rasterio.transform
import xarray as xr
from affine import Affine
from rasterio.windows import Window, from_bounds
from scipy import ndimage
from shapely.geometry import box

from config_utils import catalog_source_path, retry_transient_io
from flood_model import effective_dem, local_msl_grid
from lake_river_surface import OCEAN_CODE, water_surface
from local_msl import MDT_STATIONS_FILENAME, msl_station_levels
from merge import EIKONAL_NODATA, decode_waterdepth_array
from rasters import WATERLEVEL_NODATA_INT16, decode_dem_cm, encode_waterlevel_cm, read_lake_river_surface
from tiles import _scan_mask_dir, mosaic_water_fraction_downsampled

logger = logging.getLogger(__name__)

_STRUCTURE_8 = np.ones((3, 3), dtype=bool)

# A tile's boundary stations of every scenario, in its inputs directory (`extract_tile_boundaries`).
BOUNDARIES_FILENAME = "boundaries.gpkg"
# Position of a station in its source file: one station has one index in every scenario's cache.
STATION_INDEX = "station_index"


def scenario_name(return_period: str, waterlevel_name: str) -> str:
    """Return the "RP100_SLR_0" name of a scenario, the column of its levels in boundaries.gpkg."""
    return f"{return_period}_{waterlevel_name}"


def load_waterlevel_stations(nc_path: str | Path, variable: str, x_var: str, y_var: str, column_name: str) -> gpd.GeoDataFrame:
    """Load COAST-RP_EWL water level stations from NetCDF as a GeoDataFrame.

    `column_name` is the scenario's waterlevel_name (the boundary column). Water levels are
    float64 metres, geometries EPSG:4326, `STATION_INDEX` the station's position in the file.
    NaN stations are dropped (the eikonal model cannot handle missing boundary values).
    """
    with retry_transient_io(xr.open_dataset, nc_path) as ds:
        waterlevel = ds[variable].values.astype(np.float64)
        lon = ds[x_var].values
        lat = ds[y_var].values

    stations = gpd.GeoDataFrame(
        {column_name: waterlevel, STATION_INDEX: np.arange(len(waterlevel), dtype=np.int32)},
        geometry=gpd.points_from_xy(lon, lat),
        crs="EPSG:4326",
    )
    return stations[stations[column_name].notna()].reset_index(drop=True)


def read_stations_cache(cache_path: str | Path, bounds: tuple[float, float, float, float]) -> gpd.GeoDataFrame:
    """Read the stations of one scenario's cache inside the lon/lat `bounds`, in file order.

    The cache holds every station of the product (~480k), so only the box is read, through the
    GeoPackage's spatial index. That read returns rows in index order and leaves an empty result
    untyped: file order and the cache's dtypes are restored, as a full read gives them.
    """
    info = pyogrio.read_info(cache_path)
    if STATION_INDEX not in info["fields"]:
        raise ValueError(f"{cache_path} has no {STATION_INDEX} column: rebuild the station caches "
                         "(cache_waterlevel_stations, or preparation/cache_*_stations.py for prebuilt ones)")
    stations = retry_transient_io(pyogrio.read_dataframe, cache_path, bbox=bounds, fid_as_index=True)
    return stations.sort_index().astype(dict(zip(info["fields"], info["dtypes"])))


def station_search_bounds(
    tile: gpd.GeoDataFrame, buffer_deg: float = 0.0, min_search_size_deg: float = 0.0,
) -> tuple[float, float, float, float]:
    """Return the (minx, miny, maxx, maxy) lon/lat box a tile's stations are searched in.

    The envelope of "bbox + buffer_deg" (plain lon/lat, not latitude-corrected) and a
    `min_search_size_deg` square centred on the tile. The floor exists because domain
    bboxes are not uniformly padded, so small chunks could otherwise starve the solver's
    k-nearest-neighbour IDW candidate pool.
    """
    minx, miny, maxx, maxy = tile.to_crs("EPSG:4326").total_bounds
    buf_minx, buf_miny, buf_maxx, buf_maxy = minx - buffer_deg, miny - buffer_deg, maxx + buffer_deg, maxy + buffer_deg

    cx, cy = (minx + maxx) / 2.0, (miny + maxy) / 2.0
    half = min_search_size_deg / 2.0
    min_minx, min_miny, min_maxx, min_maxy = cx - half, cy - half, cx + half, cy + half

    return (min(buf_minx, min_minx), min(buf_miny, min_miny), max(buf_maxx, min_maxx), max(buf_maxy, min_maxy))


def select_stations_for_tile(
    stations: gpd.GeoDataFrame,
    tile: gpd.GeoDataFrame,
    buffer_deg: float = 0.0,
    min_search_size_deg: float = 0.0,
) -> gpd.GeoDataFrame:
    """Select stations within the tile's `station_search_bounds`."""
    search_area = box(*station_search_bounds(tile, buffer_deg, min_search_size_deg))
    return stations[stations.intersects(search_area)].reset_index(drop=True)


def filter_stations_by_ocean_connectivity(
    stations: gpd.GeoDataFrame,
    tile: gpd.GeoDataFrame,
    mask_dir: str | Path,
    target_resolution_m: float,
    water_fraction_threshold: float,
) -> gpd.GeoDataFrame:
    """Drop candidate stations that aren't ocean-connected to this tile.

    The bbox buffer is distance-only, so stations across a land barrier pass it.
    Labels a downsampled ocean mask (8-connectivity, as `flood_model.coastline_mask`)
    over tile + stations and keeps stations sharing a component with the tile.
    Conservative pre-filter: inconclusive cases (no confident water in the tile
    bbox, or a station cell below `water_fraction_threshold`, the minimum ocean
    fraction of a coarse cell) are kept.
    """
    if stations.empty:
        return stations

    tile_minx, tile_miny, tile_maxx, tile_maxy = tile.to_crs("EPSG:4326").total_bounds
    station_xs = stations.geometry.x.to_numpy()
    station_ys = stations.geometry.y.to_numpy()
    envelope = (
        min(tile_minx, float(station_xs.min())),
        min(tile_miny, float(station_ys.min())),
        max(tile_maxx, float(station_xs.max())),
        max(tile_maxy, float(station_ys.max())),
    )

    mask_index = _scan_mask_dir(Path(mask_dir))
    result = mosaic_water_fraction_downsampled(envelope, mask_index, target_resolution_m, OCEAN_CODE)
    if result is None:
        return stations  # no DeltaDTM coverage anywhere in the envelope - can't determine connectivity
    water_fraction, transform = result
    is_water = water_fraction >= water_fraction_threshold
    labels, _n = ndimage.label(is_water, structure=_STRUCTURE_8)

    inv_transform = ~transform

    def _rowcol(x: float, y: float) -> tuple[int, int]:
        col, row = inv_transform * (x, y)
        row = min(max(int(row), 0), labels.shape[0] - 1)
        col = min(max(int(col), 0), labels.shape[1] - 1)
        return row, col

    tr0, tc0 = _rowcol(tile_minx, tile_maxy)
    tr1, tc1 = _rowcol(tile_maxx, tile_miny)
    r0, r1 = sorted((tr0, tr1))
    c0, c1 = sorted((tc0, tc1))
    tile_window = labels[r0:r1 + 1, c0:c1 + 1]
    tile_water_window = is_water[r0:r1 + 1, c0:c1 + 1]
    tile_components = set(np.unique(tile_window[tile_water_window]).tolist()) - {0}

    if not tile_components:
        return stations  # no confident water found within the tile's own bbox at this resolution

    keep = np.ones(len(stations), dtype=bool)
    for i in range(len(stations)):
        row, col = _rowcol(float(station_xs[i]), float(station_ys[i]))
        if not is_water[row, col]:
            continue  # station's own coarse cell isn't confidently water - inconclusive, keep
        if labels[row, col] not in tile_components:
            keep[i] = False

    n_dropped = int((~keep).sum())
    if n_dropped:
        logger.info("  ocean-connectivity filter: dropped %d/%d candidate station(s) not ocean-connected "
                    "to this tile at ~%.0fm resolution", n_dropped, len(stations), target_resolution_m)
    return stations[keep].reset_index(drop=True)


def extract_tile_boundaries(
    tile: gpd.GeoDataFrame,
    stations_caches: dict[tuple[str, str], str | Path],
    *,
    buffer_deg: float,
    min_search_size_deg: float,
    mask_dir: str | Path,
    connectivity_resolution_m: float,
    connectivity_water_fraction_threshold: float,
) -> gpd.GeoDataFrame:
    """Return a tile's boundary stations of every scenario, one level column (m) per scenario.

    `stations_caches` maps (return_period, waterlevel_name) to that scenario's station cache. A
    scenario keeps the stations inside `station_search_bounds` that
    `filter_stations_by_ocean_connectivity` keeps, which runs once per distinct candidate set.
    Rows are the union over scenarios in `STATION_INDEX` order; columns are named by
    `scenario_name`, NaN where a scenario has no level. Station selection does not consult
    lower-hop neighbours; hinterland forcing from them happens at run time.
    """
    search = {"buffer_deg": buffer_deg, "min_search_size_deg": min_search_size_deg}
    bounds = station_search_bounds(tile, **search)
    kept_by_candidates: dict[tuple[int, ...], np.ndarray] = {}
    levels: dict[str, pd.Series] = {}
    points = []
    crs = "EPSG:4326"
    for (return_period, waterlevel_name), cache_path in stations_caches.items():
        candidates = select_stations_for_tile(read_stations_cache(cache_path, bounds), tile, **search)
        crs = candidates.crs or crs
        key = tuple(candidates[STATION_INDEX].tolist())
        if key not in kept_by_candidates:
            kept = filter_stations_by_ocean_connectivity(
                candidates, tile, mask_dir=mask_dir, target_resolution_m=connectivity_resolution_m,
                water_fraction_threshold=connectivity_water_fraction_threshold,
            )
            kept_by_candidates[key] = kept[STATION_INDEX].to_numpy()
        selected = candidates[candidates[STATION_INDEX].isin(kept_by_candidates[key])].set_index(STATION_INDEX)
        levels[scenario_name(return_period, waterlevel_name)] = selected[waterlevel_name].astype(np.float64)
        points.append(selected.geometry)
    geometry = pd.concat(points) if points else gpd.GeoSeries([], crs=crs)
    geometry = geometry[~geometry.index.duplicated()].sort_index()
    out = gpd.GeoDataFrame({STATION_INDEX: geometry.index.to_numpy(dtype=np.int32)},
                           geometry=gpd.GeoSeries(geometry.to_numpy(), crs=crs), crs=crs)
    for name, series in levels.items():
        out[name] = series.reindex(geometry.index).to_numpy(dtype=np.float64)
    return out


def save_tile_boundaries(stations: gpd.GeoDataFrame, output_path: str | Path) -> None:
    """Write `extract_tile_boundaries`' stations with levels as int16 centimetres.

    A scenario's missing levels become `rasters.WATERLEVEL_NODATA_INT16`; read a scenario
    back with `read_scenario_boundaries`. Written to a temp file and renamed, so a rewrite
    replaces the file instead of changing it in place.
    """
    stations = stations.copy()
    for column in stations.columns:
        if column in (STATION_INDEX, stations.geometry.name):
            continue
        values = stations[column].to_numpy(dtype=np.float64)
        encoded = np.full(values.shape, WATERLEVEL_NODATA_INT16, dtype=np.int16)
        has_level = ~np.isnan(values)
        encoded[has_level] = encode_waterlevel_cm(values[has_level])
        stations[column] = encoded
    output_path = Path(output_path)
    tmp_path = output_path.with_name(f"{output_path.stem}.tmp{os.getpid()}{output_path.suffix}")
    try:
        retry_transient_io(stations.to_file, tmp_path, driver="GPKG")
        retry_transient_io(os.replace, tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def select_scenario_boundaries(stations: gpd.GeoDataFrame, return_period: str, waterlevel_name: str) -> gpd.GeoDataFrame:
    """Return one scenario's stations of a read boundaries.gpkg: int16-cm levels in a `waterlevel_name` column.

    Decode the levels with `rasters.decode_waterlevel_cm`.
    """
    column = scenario_name(return_period, waterlevel_name)
    if column not in stations.columns:
        raise ValueError(f"boundaries file holds no levels of scenario {column}")
    values = stations[column].to_numpy()
    has_level = values != WATERLEVEL_NODATA_INT16
    return gpd.GeoDataFrame({waterlevel_name: values[has_level].astype(np.int16)},
                            geometry=stations.geometry.to_numpy()[has_level], crs=stations.crs)


def read_scenario_boundaries(path: str | Path, return_period: str, waterlevel_name: str) -> gpd.GeoDataFrame:
    """Read one scenario's stations from a tile's boundaries.gpkg (`select_scenario_boundaries`)."""
    return select_scenario_boundaries(retry_transient_io(gpd.read_file, path), return_period, waterlevel_name)


# Written by preparation/prepare_storm_tide_product.py into boundary_conditions.storm_tide_product_dir.
PRODUCT_LEVELS_FILENAME = "GFM_storm_tide_levels.nc"
PRODUCT_HYDROGRAPHS_FILENAME = "GFM_storm_tide_hydrographs.nc"
STORM_TIDE_SOURCES = ("gfm_product", "coast_rp", "coastal_rfa")
# Written by prepare_boundary_conditions.py next to the scenario NetCDFs: the source they hold.
STORM_TIDE_SOURCE_MARKER = "storm_tide_source.txt"


# Written next to it: whether the scenario NetCDFs hold an MDT in the DEM's conventions.
MDT_CONVENTION_MARKER = "mdt_convention.txt"


def _read_marker(marker: Path) -> str:
    if not marker.exists():
        raise FileNotFoundError(f"{marker} is missing: the scenario NetCDFs next to it predate it; rebuild them "
                                "with `run_preparation.py boundary_conditions`")
    return marker.read_text().strip()


def mdt_converted(config: dict) -> bool:
    """Return whether MDT is converted to the DEM's level surface and tide system (vertical_datum)."""
    return bool(config["boundary_conditions"]["mdt_correction"]["convert_conventions"])


def check_scenario_mdt(waterlevel_nc_dir: str | Path, converted: bool) -> None:
    """Raise when the scenario NetCDFs in `waterlevel_nc_dir` hold the other MDT convention."""
    held = _read_marker(Path(waterlevel_nc_dir) / MDT_CONVENTION_MARKER)
    if held != ("converted" if converted else "as_released"):
        raise RuntimeError(f"{waterlevel_nc_dir} holds levels with the MDT {held}, the config asks for "
                           f"mdt_correction.convert_conventions {converted}: run `run_preparation.py "
                           "boundary_conditions` with this config, or use the matching setting")


def storm_tide_source(config: dict) -> str:
    source = config["boundary_conditions"]["storm_tide_source"]
    if source not in STORM_TIDE_SOURCES:
        raise ValueError(f"boundary_conditions.storm_tide_source must be one of {STORM_TIDE_SOURCES}, not {source!r}")
    return source


def check_scenario_source(waterlevel_nc_dir: str | Path, source: str) -> None:
    """Raise when the scenario NetCDFs in `waterlevel_nc_dir` were built from another source.

    One processed_inputs tree serves every config of a data root, so a config pinned to the
    other source must not silently read them.
    """
    held = _read_marker(Path(waterlevel_nc_dir) / STORM_TIDE_SOURCE_MARKER)
    if held != source:
        raise RuntimeError(f"{waterlevel_nc_dir} holds {held} levels, the config asks for {source}: run "
                           "`run_preparation.py boundary_conditions` with this config, or use the matching source")


def storm_tide_levels_path(config: dict, coast_rp_path: str | Path) -> Path:
    """Return the RP-level NetCDF (COAST-RP layout) of `boundary_conditions.storm_tide_source`."""
    if storm_tide_source(config) == "coast_rp":
        return Path(coast_rp_path)
    return storm_tide_source_dir(config) / PRODUCT_LEVELS_FILENAME


def storm_tide_hydrograph_path(config: dict) -> Path:
    """Return the hydrograph NetCDF of `boundary_conditions.storm_tide_source`.

    gfm_product and coastal_rfa: `storm_tide_hydrograph` (stations, return_period, time); coast_rp:
    COAST-HG, one RP100 hydrograph per station (`event_volume.load_coast_hg` reads both).
    """
    if storm_tide_source(config) == "coast_rp":
        return catalog_source_path(config, "coast_hg")
    return storm_tide_source_dir(config) / PRODUCT_HYDROGRAPHS_FILENAME


def storm_tide_source_dir(config: dict) -> Path:
    """Return the directory of the product-layout level and hydrograph files of a gfm_product or coastal_rfa source."""
    bc = config["boundary_conditions"]
    if storm_tide_source(config) == "coastal_rfa":
        return Path(bc["coastal_rfa"]["product_dir"])
    return Path(bc["storm_tide_product_dir"])


def static_level_inputs(config: dict) -> dict:
    """Return the `static_station_levels` arguments (all but RP and SLR) for a config.

    `boundary_conditions.static_level_m`, where set, is the mean sea level in a scenario's own
    national datum and replaces MDT + 2020 offset.
    """
    bc = config["boundary_conditions"]
    own_level = {"static_level_m": float(bc["static_level_m"])} if bc["static_level_m"] is not None else {}
    return {
        **own_level,
        "waterlevel_nc_dir": bc["waterlevel_nc_dir"],
        "nc_filename_template": bc["nc_filename_template"],
        "nc_variable_template": bc["nc_variable_template"],
        "mdt_path": str(Path(bc["station_inputs_dir"]) / MDT_STATIONS_FILENAME),
        "convert_mdt": mdt_converted(config),
    }


def static_station_levels(
    waterlevel_nc_dir: str | Path,
    nc_filename_template: str,
    nc_variable_template: str,
    mdt_path: str | Path,
    return_period: str,
    waterlevel_name: str,
    baseline_waterlevel_name: str = "SLR_0",
    static_level_m: float | None = None,
    convert_mdt: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (lonlat, level) of the static sea level MDT + 2020 offset + SLR fingerprint per station.

    `static_level_m` replaces MDT + 2020 offset (a scenario in a national datum). `convert_mdt`
    adds the station file's MDT_SHIFT_VARIABLE, as the scenario NetCDFs must (`check_scenario_mdt`).

    The fingerprint is total(RP, SLR) - total(RP, baseline), so storm tide and the 2020 offset
    cancel in it; the offset is added back from the MDT station file. MDT NaN -> 0 as in
    prepare_boundary_conditions.combine_scenarios.
    Metres in the DEM datum.
    """
    def _read(name: str) -> tuple[xr.Dataset, str]:
        fmt = {"return_period": return_period, "waterlevel_name": name}
        path = Path(waterlevel_nc_dir) / nc_filename_template.format(**fmt)
        ds = retry_transient_io(xr.open_dataset, path)
        return ds, nc_variable_template.format(**fmt)

    ds_slr, var_slr = _read(waterlevel_name)
    ds_base, var_base = _read(baseline_waterlevel_name)
    ds_mdt = retry_transient_io(xr.open_dataset, mdt_path)
    try:
        lonlat = np.column_stack([ds_slr["station_x_coordinate"].values, ds_slr["station_y_coordinate"].values])
        for other in (ds_base, ds_mdt):
            other_lonlat = np.column_stack([other["station_x_coordinate"].values, other["station_y_coordinate"].values])
            if not np.allclose(lonlat, other_lonlat):
                raise ValueError("static_station_levels: station order differs between water-level and MDT files")
        fingerprint = ds_slr[var_slr].values.astype(np.float64) - ds_base[var_base].values.astype(np.float64)
        try:
            _, msl = msl_station_levels(ds_mdt, convert_mdt, static_level_m)
        except KeyError as exc:
            raise KeyError(f"{mdt_path}: {exc}") from exc
        if convert_mdt and static_level_m is None:
            check_scenario_mdt(waterlevel_nc_dir, True)
    finally:
        for ds in (ds_slr, ds_base, ds_mdt):
            ds.close()
    return lonlat, msl + fingerprint


def msl_stations(static_level_inputs: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (lonlat, level m) of the 2020 local mean sea level per station (`local_msl`).

    `static_level_inputs` as `static_level_inputs(config)` returns.
    """
    path = static_level_inputs["mdt_path"]
    with retry_transient_io(xr.open_dataset, path) as ds:
        try:
            return msl_station_levels(ds, bool(static_level_inputs["convert_mdt"]),
                                      static_level_inputs.get("static_level_m"))
        except KeyError as exc:
            raise KeyError(f"{path}: {exc}") from exc


def collect_edge_seeds(
    target_dem_path: str | Path,
    source_paths: list[tuple[str | Path, str | Path, str | Path, str | Path]],
    msl: tuple[np.ndarray, np.ndarray],
    k: int,
    idw_power: float,
    lake_river_surface_settings: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect a tile's seeds from its partners' wet cells along their shared sides.

    `source_paths` holds `(dem, mask, lake_river_surface, waterdepth)` per partner (same scenario),
    on the target's lattice. Their wet cells (depth > 0, not nodata) in the one-cell ring around
    the target that a target cell borders (not the ring's corners) give the absolute water level
    `effective_dem(dem, mask, water surface) + depth` in metres, the water surface being the local
    MSL and on lakes/rivers the partner's lake_river_surface.tif; the raw DEM would double-count
    terrain on non-land cells, since depth is `waterlevel - effective_dem`. `msl` (`msl_stations`),
    `k`, `idw_power` and `lake_river_surface_settings` must be those the partners were solved with.
    Cell centres snap to the padded grid with floor. Returns `(rows, cols, values)` on the target
    grid padded by one cell on every side (`eikonal_runner.ring_padded`), empty if no partner is
    wet there; collisions keep the maximum. Raises ValueError if a partner's mask/surface/waterdepth
    grid differs from its DEM.
    """
    with retry_transient_io(rasterio.open, target_dem_path) as target_src:
        target_transform = target_src.transform
        height, width = target_src.height, target_src.width
        target_crs = target_src.crs
    padded_transform = target_transform * Affine.translation(-1, -1)
    padded_bounds = rasterio.transform.array_bounds(height + 2, width + 2, padded_transform)
    seed_grid = np.full((height + 2, width + 2), -np.inf, dtype=np.float32)
    for source in source_paths:
        xs, ys, water_levels = _wet_cell_levels(source, padded_bounds, target_crs, target_dem_path, msl, k, idw_power,
                                                lake_river_surface_settings)
        if not len(water_levels):
            continue
        rows, cols = rasterio.transform.rowcol(padded_transform, xs, ys, op=math.floor)
        rows, cols = np.asarray(rows), np.asarray(cols)
        side = (((rows == 0) | (rows == height + 1)) & (cols >= 1) & (cols <= width)) | (
            ((cols == 0) | (cols == width + 1)) & (rows >= 1) & (rows <= height))
        np.maximum.at(seed_grid, (rows[side], cols[side]), water_levels[side])
    seed_rows, seed_cols = np.nonzero(seed_grid > -np.inf)
    return seed_rows, seed_cols, seed_grid[seed_rows, seed_cols].astype(np.float64)


def _wet_cell_levels(
    source: tuple[str | Path, str | Path, str | Path, str | Path], bounds, target_crs, target_dem_path: str | Path,
    msl: tuple[np.ndarray, np.ndarray], k: int, idw_power: float, lake_river_surface_settings: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Centre (x, y) and absolute water level of a source tile's wet cells within `bounds`.
    source_dem_path, source_mask_path, source_surface_path, source_waterdepth_path = source
    empty = (np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.float32))
    with retry_transient_io(rasterio.open, source_dem_path) as dem_src:
        if dem_src.crs != target_crs:
            raise ValueError(f"neighbour {source_dem_path} is in {dem_src.crs}, the tile {target_dem_path} in "
                             f"{target_crs}")
        source_transform = dem_src.transform
        raw_window = from_bounds(*bounds, transform=source_transform).round_offsets().round_lengths()
        col_off = max(0, raw_window.col_off)
        row_off = max(0, raw_window.row_off)
        col_end = min(dem_src.width, raw_window.col_off + raw_window.width)
        row_end = min(dem_src.height, raw_window.row_off + raw_window.height)
        if col_end <= col_off or row_end <= row_off:
            return empty
        window = Window(col_off, row_off, col_end - col_off, row_end - row_off)
        source_dem = decode_dem_cm(dem_src.read(1, window=window))
        source_win_transform = dem_src.window_transform(window)
        source_shape = (dem_src.height, dem_src.width)

    with retry_transient_io(rasterio.open, source_mask_path) as mask_src:
        if (mask_src.height, mask_src.width) != source_shape:
            raise ValueError(
                f"mask raster grid does not match its DEM's ({source_mask_path} vs {source_dem_path})"
            )
        source_mask = mask_src.read(1, window=window)
    # The neighbour's whole grid, windowed: the surface its depth was solved on.
    source_water_surface = water_surface(
        local_msl_grid(source_shape, source_transform, *msl, k=k, idw_power=idw_power, crs=target_crs,
                       window=(row_off, col_off, *source_mask.shape)),
        source_mask,
        read_lake_river_surface(source_surface_path, lake_river_surface_settings, transform=source_transform,
                                shape=source_shape, window=window))
    source_effective_dem = effective_dem(source_dem, source_mask, source_water_surface)

    with retry_transient_io(rasterio.open, source_waterdepth_path) as wd_src:
        if wd_src.transform != source_transform or (wd_src.height, wd_src.width) != source_shape:
            raise ValueError(
                f"waterdepth raster grid does not match its DEM's ({source_waterdepth_path} vs "
                f"{source_dem_path}) - rasters.save_waterdepth_raster's own contract requires them identical"
            )
        source_depth = decode_waterdepth_array(wd_src.read(1, window=window))

    wet_rows, wet_cols = np.nonzero((source_depth != EIKONAL_NODATA) & (source_depth > 0))
    if len(wet_rows) == 0:
        return empty
    xs, ys = rasterio.transform.xy(source_win_transform, wet_rows, wet_cols)
    levels = (source_effective_dem[wet_rows, wet_cols] + source_depth[wet_rows, wet_cols]).astype(np.float32)
    return np.asarray(xs), np.asarray(ys), levels
