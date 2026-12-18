"""Cache the SF Bay local-input scenario's stations (and DEM manifest) for `stations_cache_prebuilt`.

The stations are the CoSMoS v2.1 RP100 water elevation (NAVD88, county `waterelev` rasters) along the
shore, as Kasmalkar et al. (2024) force their comparison. Writes
stations_RP100_SLR_0.gpkg to boundary_conditions.stations_cache_dir and
simulation.dem_source_manifest. Run once, before `preprocess`.

Usage:
    python cache_sf_bay_cosmos_stations.py --config <sf_bay_local_cosmos_materialized.yml>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import rasterio.warp
import rasterio.windows
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boundaries import STATION_INDEX  # noqa: E402
from config_utils import load_config, load_data_catalog, retry_transient_io  # noqa: E402
from tiles import load_tile_grid  # noqa: E402

DEM_KEY = "sf_bay_lidar_dem_navd88"
WATERLEVEL_NAME = "SLR_0"
COSMOS_RP = 100
COSMOS_COUNTIES = ("alameda", "san_mateo", "santa_clara", "contra_costa", "marin", "solano", "napa", "sonoma")
WATERELEV = "{county}_flooding_slr000.zip!flooding/v2.1/county_{county}_waterelev_slr000_w100.tif"
SHORE_BAND_M, BIN_M, MIN_BIN_CELLS = 300.0, 2000.0, 30
# Bridges and causeways split the bay's 0 m fill into separate bodies (North and South Bay ~340 km2 each
# at 10 m); flooded ponds at 0 m (< 0.5 km2) would give inland flood levels instead of shoreline ones.
MIN_WATER_BODY_KM2 = 1.0


def shoreline_levels(level_m: np.ndarray, dem_m: np.ndarray, flat_water_m: float, transform) -> np.ndarray:
    """Return (x, y, level m) rows of the water elevation along the main water body's shore.

    `level_m` (NaN where the map has none) and `dem_m` share a projected grid; the water bodies are the
    components at the DEM's `flat_water_m` of at least MIN_WATER_BODY_KM2. Each BIN_M square with enough water cells within
    SHORE_BAND_M of land gives one row: their median level, at the cell nearest their mean position.
    """
    cell_m = abs(transform.a)
    labels, n = ndimage.label(dem_m == flat_water_m)
    if n == 0:
        raise ValueError(f"no DEM cell at the flat water value {flat_water_m}")
    sizes_km2 = np.bincount(labels.ravel()) * cell_m**2 / 1e6
    water = (labels > 0) & (sizes_km2[labels] >= MIN_WATER_BODY_KM2)
    near_land = ndimage.distance_transform_edt(water) * cell_m <= SHORE_BAND_M
    rows, cols = np.nonzero(water & near_land & np.isfinite(level_m))
    bin_cells = int(BIN_M / cell_m)
    bins, member = np.unique(np.column_stack([rows // bin_cells, cols // bin_cells]), axis=0, return_inverse=True)
    out = []
    for i in range(len(bins)):
        sel = np.flatnonzero(member.ravel() == i)
        if len(sel) < MIN_BIN_CELLS:
            continue
        r, c = rows[sel], cols[sel]
        nearest = np.argmin((r - r.mean()) ** 2 + (c - c.mean()) ** 2)
        x, y = rasterio.transform.xy(transform, int(r[nearest]), int(c[nearest]))
        out.append((x, y, float(np.median(level_m[r, c]))))
    if not out:
        raise ValueError("no shoreline level found in the water elevation")
    return np.array(out)


def cosmos_stations(cosmos_dir: Path, dem_path: Path, bounds_4326, flat_water_m: float) -> gpd.GeoDataFrame:
    """Return the CoSMoS RP100 shoreline water elevations (NAVD88) around `bounds_4326`."""
    with retry_transient_io(rasterio.open, dem_path) as dem:
        bounds = rasterio.warp.transform_bounds("EPSG:4326", dem.crs, *bounds_4326)
        window = (rasterio.windows.from_bounds(*bounds, transform=dem.transform).round_offsets().round_lengths()
                  .intersection(rasterio.windows.Window(0, 0, dem.width, dem.height)))
        ground = dem.read(1, window=window).astype(np.float32)
        transform, crs, nodata = dem.window_transform(window), dem.crs, dem.nodata
    ground[ground == nodata] = -9999.0
    level = np.full(ground.shape, np.nan, dtype=np.float32)
    for county in COSMOS_COUNTIES:
        path = f"zip://{(cosmos_dir / WATERELEV.format(county=county)).as_posix()}"
        with retry_transient_io(rasterio.open, path) as src:
            with WarpedVRT(src, crs=crs, transform=transform, width=ground.shape[1], height=ground.shape[0],
                           resampling=Resampling.nearest, nodata=-9999.0) as vrt:
                value = vrt.read(1)
        level = np.where(np.isnan(level) & (value != -9999.0), value, level)
    levels = shoreline_levels(level, ground, flat_water_m, transform)
    lon, lat = rasterio.warp.transform(crs, "EPSG:4326", levels[:, 0], levels[:, 1])
    return gpd.GeoDataFrame({WATERLEVEL_NAME: levels[:, 2], STATION_INDEX: np.arange(len(levels), dtype=np.int32)},
                            geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326")


def run(config: dict) -> None:
    catalog = load_data_catalog(config)
    bc = config["boundary_conditions"]
    if bc["return_periods"] != [COSMOS_RP]:
        raise ValueError(f"the CoSMoS map is RP{COSMOS_RP}, not {bc['return_periods']}")
    tiles = load_tile_grid(config["tile_grid"]["path"])
    bounds = tuple(tiles.to_crs("EPSG:4326").total_bounds)
    dem = catalog.get_source(DEM_KEY)
    stations = cosmos_stations(Path(config["validation"]["benchmark_root"]) / "California", Path(dem.path), bounds,
                               float(dem.meta["flat_fill_value"]))
    out_dir = Path(bc["stations_cache_dir"])
    retry_transient_io(out_dir.mkdir, parents=True, exist_ok=True)
    path = out_dir / f"stations_RP{COSMOS_RP}_{WATERLEVEL_NAME}.gpkg"
    retry_transient_io(stations.to_file, path, driver="GPKG")
    level = stations[WATERLEVEL_NAME]
    print(f"{len(stations)} CoSMoS shoreline station(s), {level.min():.2f}..{level.max():.2f} m NAVD88, "
          f"median {level.median():.2f} -> {path}")
    manifest = Path(config["simulation"]["dem_source_manifest"])
    retry_transient_io(manifest.parent.mkdir, parents=True, exist_ok=True)
    manifest.write_text("tile_id,dem_source\n" + "".join(f"{int(t)},{DEM_KEY}\n" for t in tiles["tile_id"]))
    print(f"wrote {manifest} ({len(tiles)} tiles)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
