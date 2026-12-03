"""Build a runnable subgrid SFINCS model for one GFM tile (no weirs, restart or discharge).

Forced at the eikonal's coastline (build_coast_forcing.py). Inputs: the tile's inputs/ and the
build_elevation.py and build_roughness.py outputs in the model directory. Runs in hydromt-sfincs-dev:
    <sfincs_python> build_sfincs_tile.py --tile-id 1907 --model-dir <scratch>/sfincs_model
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
import yaml
from hydromt_sfincs import SfincsModel
from rasterio.warp import Resampling, reproject
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_paths import (  # noqa: E402
    BASE_DIR_NAME, HYDROGRAPHS_NAME, MAIN_RES_M, SUBGRID_NR_PIXELS, read_hydrograph_table, write_hydrograph_table,
)
from gfm_config import read_root, storm_tide_hydrograph_path  # noqa: E402
from retry_io import retry_transient_io  # noqa: E402


def _validate_subgrid_params(resolution_m: float, subgrid_nr_pixels: int) -> None:
    # hydromt_sfincs subgrid.create() requires nr_subgrid_pixels % 2 == 0 (components/grid/subgrid.py)
    if subgrid_nr_pixels <= 0 or subgrid_nr_pixels % 2 != 0:
        raise ValueError(
            f"subgrid_nr_pixels must be a positive multiple of 2 (hydromt_sfincs's own "
            f"requirement), got {subgrid_nr_pixels}"
        )
    if resolution_m <= 0:
        raise ValueError(f"resolution_m must be positive, got {resolution_m}")


def _reproject_nearest_to_grid(src_path: Path, dst_transform, dst_crs, dst_shape: tuple[int, int]) -> np.ndarray:
    # Nearest, because hydromt_sfincs ignores `reproj_method` and always resamples
    # bilinear. The lon/lat source and UTM destination rectangles are rotated against
    # each other, so destination corners can fall outside the source: those NaNs are
    # nearest-valid filled, else they would corrupt a boundary cell's subgrid table.
    with retry_transient_io(rasterio.open, src_path) as src:
        dst_arr = np.empty(dst_shape, dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1), destination=dst_arr,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=dst_transform, dst_crs=dst_crs,
            src_nodata=np.nan, dst_nodata=np.nan,
            resampling=Resampling.nearest,
        )

    missing = np.isnan(dst_arr)
    if missing.any():
        if missing.all():
            raise ValueError(
                f"{src_path}: reprojected onto the destination subgrid with ZERO valid cells - "
                "no real data to nearest-fill from. Check the source file's own coverage against "
                "this tile's bbox."
            )
        nearest_idx = ndimage.distance_transform_edt(missing, return_distances=False, return_indices=True)
        dst_arr = dst_arr[tuple(nearest_idx)]

    assert not np.isnan(dst_arr).any(), f"{src_path}: NaN survived the nearest-valid-neighbour fill - should be impossible"
    return dst_arr


def _set_mask(sf: SfincsModel, tile_gdf: gpd.GeoDataFrame, msk: np.ndarray) -> None:
    # Set directly: create_boundary only takes cells on the active edge, and in a 1-2 cell channel
    # every ocean cell is coastline.
    sf.mask.create_active(include_polygon=tile_gdf.to_crs("EPSG:4326"), reset_mask=True)
    da = sf.grid.data["mask"]
    if msk.shape != da.shape:
        raise ValueError(f"coast mask {msk.shape} does not match the SFINCS grid {da.shape}")
    sf.grid.set(da.copy(data=msk), name="mask")


def _create_coast_mask_and_forcing(sf: SfincsModel, tile_gdf: gpd.GeoDataFrame, tile_dir: Path, sfincs_dir: Path,
                                   seed_rule: dict, hydrograph_nc: Path, factor: int, fine_transform,
                                   fine_shape: tuple[int, int], offset_cells: int) -> tuple[np.ndarray, np.ndarray]:
    # build_coast_forcing.py: msk from the native mask's ocean fraction per SFINCS cell. Writes the
    # forcing points and hydrographs to `sfincs_dir`; returns (msk, the start levels of the boundary
    # cells and the open sea inside them, NaN elsewhere).
    from build_coast_forcing import MSK_ACTIVE, coarsen_mask, coast_forcing, coast_msk, open_sea
    from subgrid_coast import native_mask_on_grid
    fine = native_mask_on_grid(tile_dir / "mask.tif", fine_transform, sf.crs, fine_shape)
    coarse = coarsen_mask(fine, factor)
    msk = coast_msk(coarse, int(seed_rule["river_code"]), offset_cells)
    _set_mask(sf, tile_gdf, msk)
    points, hydro, start, stats = coast_forcing(msk, sf.grid.data["mask"].raster.transform, sf.crs, tile_dir.parent,
                                                seed_rule, hydrograph_nc,
                                                start_cells=open_sea(coarse) & (msk == MSK_ACTIVE))
    points.to_file(sfincs_dir / "matched_boundary_points.gpkg", driver="GPKG")
    write_hydrograph_table(sfincs_dir / HYDROGRAPHS_NAME, hydro)
    print("      coast boundary: " + ", ".join(f"{k}={v}" for k, v in stats.items()))
    return msk, start


# 120 m grid / 4 = 30 m subgrid = DeltaDTM's native resolution; finer would let
# hydromt_sfincs's forced bilinear resampling fabricate sub-pixel depressions.
MAIN_RES_M_DEFAULT = MAIN_RES_M
SUBGRID_NR_PIXELS_DEFAULT = SUBGRID_NR_PIXELS
SUBGRID_NR_LEVELS_DEFAULT = 20  # hypsometric bins; memory scales linearly with this
SUBGRID_NRMAX_DEFAULT = 2000  # hydromt_sfincs default block size



def build_sfincs_tile(
    tile_id: str, root: Path, seed_rule: dict, hydrograph_nc: Path,
    resolution_m: float = MAIN_RES_M_DEFAULT,
    tref: datetime | None = None,
    subgrid_nr_pixels: int = SUBGRID_NR_PIXELS_DEFAULT,
    subgrid_nr_levels: int = SUBGRID_NR_LEVELS_DEFAULT,
    subgrid_nrmax: int = SUBGRID_NRMAX_DEFAULT,
    base_dir_name: str = BASE_DIR_NAME,
    rotated: bool = True,
    coast_offset_cells: int = 0,
    model_dir: Path | None = None,
) -> Path:
    """Build and write the SFINCS model to `model_dir` (default `root`/`base_dir_name`/`tile_id`/sfincs_model).

    Forced at the eikonal's coastline cells, or `coast_offset_cells` cells seaward of them
    (build_coast_forcing.py), which also writes the forcing points and hydrographs to `model_dir`;
    zsini is the start level of the boundary cells and the sea inside them. `seed_rule`: production's
    seeding parameters, knn and idw_power (config simulation.flooding) and river_code (tile_generation);
    `hydrograph_nc`: the storm-tide hydrographs (gfm_config.storm_tide_hydrograph_path).
    The run covers the whole forcing series. `tref` defaults to 2026-01-01 (only elapsed time matters).
    Inputs are the tile's inputs/ and, in `model_dir`, the prep rasters.
    Raises RuntimeError if the mask has no waterlevel-boundary cells.
    """
    _validate_subgrid_params(resolution_m, subgrid_nr_pixels)
    tile_dir = root / base_dir_name / tile_id / "inputs"
    sfincs_dir = Path(model_dir) if model_dir is not None else root / base_dir_name / tile_id / "sfincs_model"
    sfincs_dir.mkdir(parents=True, exist_ok=True)

    tile_gdf = retry_transient_io(gpd.read_file, tile_dir / "tile_geometry.gpkg")

    # hydromt create() methods need catalog-keyed sources, not raw DataArrays
    local_catalog_path = sfincs_dir / "data_catalog_local.yml"
    local_catalog = {
        "meta": {"root": str(sfincs_dir)},
        "local_elevation": {"data_type": "RasterDataset", "uri": "elevation_combined.tif", "driver": "rasterio"},
        "local_roughness": {"data_type": "RasterDataset", "uri": "manning_n.tif", "driver": "rasterio"},
    }
    with open(local_catalog_path, "w") as fh:
        yaml.dump(local_catalog, fh, sort_keys=False)

    # rotated: create_from_region fits the grid to the region geometry, so fewer cells
    # are wasted on corners than with an axis-aligned UTM grid. write_gis=False: no gis/ copies.
    sf = SfincsModel(data_libs=[str(local_catalog_path)], root=str(sfincs_dir), mode="w+", write_gis=False)
    sf.grid.create_from_region(region={"geom": tile_gdf}, res=resolution_m, crs="utm", rotated=rotated)
    print(f"[1/8] grid created: {dict(sf.grid.data.sizes)} cells, crs={sf.crs}, rotated={rotated}")

    # Mask before subgrid: subgrid.create() reads grid.mask.
    main_transform = sf.grid.data.raster.transform
    main_crs = sf.grid.data.raster.crs
    main_height, main_width = sf.grid.data.sizes["y"], sf.grid.data.sizes["x"]
    fine_transform = main_transform * main_transform.scale(1.0 / subgrid_nr_pixels)
    fine_height, fine_width = main_height * subgrid_nr_pixels, main_width * subgrid_nr_pixels
    coast_msk, coast_start = _create_coast_mask_and_forcing(
        sf, tile_gdf, tile_dir, sfincs_dir, seed_rule, hydrograph_nc, subgrid_nr_pixels,
        fine_transform, (fine_height, fine_width), coast_offset_cells)
    n_active = int((sf.grid.data["mask"] > 0).sum())
    n_bnd = int((sf.grid.data["mask"] == 2).sum())
    print(f"[2/8] mask: {n_active} active cell(s), {n_bnd} waterlevel-boundary cell(s)")
    if n_bnd == 0:
        raise RuntimeError(
            f"tile {tile_id}: 0 waterlevel-boundary cells (coast boundary) - "
            "No weir/discharge fallback exists in this pipeline - this tile can't be forced."
        )

    # Pre-reproject elevation and Manning's n (nearest) onto the exact subgrid so
    # hydromt's forced bilinear pass is a no-op: bilinear below DeltaDTM's native
    # resolution fabricates depressions; nearest keeps every pixel a real sample.

    # subgrid.create()'s re-read can reintroduce NaN, but only in padding outside the active domain
    subgrid_sources = {}
    for name, src_uri in [("local_elevation_subgrid", "elevation_combined.tif"), ("local_roughness_subgrid", "manning_n.tif")]:
        out_path = sfincs_dir / f"{Path(src_uri).stem}_subgrid_src.tif"
        fine_arr = _reproject_nearest_to_grid(sfincs_dir / src_uri, fine_transform, main_crs, (fine_height, fine_width))
        profile = {
            "driver": "GTiff", "dtype": "float32", "count": 1,
            "height": fine_height, "width": fine_width,
            "transform": fine_transform, "crs": main_crs, "nodata": np.nan, "compress": "deflate",
        }
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(fine_arr, 1)
        subgrid_sources[name] = out_path.name

    local_catalog["local_elevation_subgrid"] = {"data_type": "RasterDataset", "uri": subgrid_sources["local_elevation_subgrid"], "driver": "rasterio"}
    local_catalog["local_roughness_subgrid"] = {"data_type": "RasterDataset", "uri": subgrid_sources["local_roughness_subgrid"], "driver": "rasterio"}
    with open(local_catalog_path, "w") as fh:
        yaml.dump(local_catalog, fh, sort_keys=False)
    # DataCatalog is parsed once at construction: rebuild sf to pick up the new entries
    sf = SfincsModel(data_libs=[str(local_catalog_path)], root=str(sfincs_dir), mode="w+", write_gis=False)
    sf.grid.create_from_region(region={"geom": tile_gdf}, res=resolution_m, crs="utm", rotated=rotated)
    _set_mask(sf, tile_gdf, coast_msk)

    # dep_subgrid.tif is needed by run_sfincs_tile.py's downscale_floodmap()
    sf.subgrid.create(
        elevation_list=[{"elevation": "local_elevation_subgrid"}],
        roughness_list=[{"manning": "local_roughness_subgrid"}],
        nr_subgrid_pixels=subgrid_nr_pixels,
        nr_levels=subgrid_nr_levels,
        nrmax=subgrid_nrmax,
        write_dep_tif=True,
        write_man_tif=True,
    )
    print(f"[3/8] subgrid table created: {subgrid_nr_pixels}x refinement "
          f"({resolution_m:.0f}m main / {resolution_m / subgrid_nr_pixels:.0f}m subgrid), "
          f"{subgrid_nr_levels} levels, nearest-sourced")

    # Forcing points and their hydrographs, peaks at production's seed levels (build_coast_forcing.py)
    matched_points = retry_transient_io(gpd.read_file, sfincs_dir / "matched_boundary_points.gpkg")
    hydrographs = retry_transient_io(read_hydrograph_table, sfincs_dir / HYDROGRAPHS_NAME)

    elapsed_hr = hydrographs["elapsed_hr"].to_numpy()
    station_cols = [c for c in hydrographs.columns if c != "elapsed_hr"]

    tref = tref or datetime(2026, 1, 1)
    times = pd.DatetimeIndex([tref + timedelta(hours=float(h)) for h in elapsed_hr])
    wl_df = hydrographs[station_cols].copy()
    wl_df.index = times
    wl_df.columns = range(len(station_cols))

    # matched points and hydrograph columns share order (both from build_coast_forcing.coast_forcing);
    # water_level.create() matches the "index" column to the timeseries columns
    locations_gdf = matched_points.copy()
    locations_gdf["index"] = range(len(station_cols))

    sf.config.set("tref", tref)
    sf.config.set("tstart", tref)
    tstop = times[-1]
    sf.config.set("tstop", tstop)

    # water_level.create() raises NoDataException if no location is within `buffer`.
    # "mask", not "dep": with subgrid there is no "dep". Use .raster.bounds: on a
    # rotated grid the x/y coords are pixel indices (real positions are xc/yc).
    grid_coords = sf.grid.data["mask"]
    grid_x_min, grid_y_min, grid_x_max, grid_y_max = grid_coords.raster.bounds
    locations_utm = locations_gdf.to_crs(sf.crs)
    station_x = locations_utm.geometry.x.to_numpy()
    station_y = locations_utm.geometry.y.to_numpy()
    dx = np.maximum(np.maximum(grid_x_min - station_x, station_x - grid_x_max), 0.0)
    dy = np.maximum(np.maximum(grid_y_min - station_y, station_y - grid_y_max), 0.0)
    dist_to_grid_bbox = float(np.sqrt(dx ** 2 + dy ** 2).max())
    # generous: hydromt's masking distance is not the bbox distance, and only
    # pre-filtered stations exist, so nothing unrelated can be pulled in
    buffer_m = dist_to_grid_bbox * 2.0 + 25_000.0

    # Locations in UTM: water_level.create() reprojects boundary-cell polygons to the
    # locations' CRS, and in EPSG:4326 near +-180 deg that gives a GEOS "side location conflict".
    sf.water_level.create(timeseries=wl_df, locations=locations_utm, buffer=buffer_m)
    print(f"[4/8] water-level forcing: {len(station_cols)} station(s), {len(times)} timestep(s), "
          f"{tref} -> {tstop} ({elapsed_hr[-1]:.1f} h), buffer={buffer_m / 1000:.1f} km")

    # zsini on the coarse grid (unaffected by subgrid)
    zsini_arr = np.where(np.isfinite(coast_start), coast_start, np.float32(-9999.0)).astype(np.float32)

    zsini_da = xr.DataArray(zsini_arr, dims=grid_coords.dims, coords=grid_coords.coords)
    zsini_da = zsini_da.rio.write_crs(sf.crs)
    zsini_da = zsini_da.rio.write_transform(grid_coords.rio.transform())

    sf.initial_conditions.create(zsini=zsini_da, fill_value=-9999.0, reproj_method="nearest")
    is_ocean_wet = zsini_arr > -9999.0
    n_wet = int(is_ocean_wet.sum())
    print(f"[5/8] zsini set - {n_wet} ocean cell(s) initialized "
          f"{float(zsini_arr[is_ocean_wet].min()):.4f} to {float(zsini_arr[is_ocean_wet].max()):.4f} m "
          "(boundary cells and the sea inside them); everything else dry (-9999.0, bed-level fallback)"
          if n_wet else "[5/8] zsini set - WARNING: 0 ocean cells found, every cell left dry")

    # dtmaxout spans the whole run so zsmax is one whole-run maximum (default 86400 s
    # is shorter than the events). +1 h margin so it never resets. dtmapout likewise: no reader
    # needs zs snapshots, so the map file holds zs once (0 would switch the map file off).
    total_span_s = elapsed_hr[-1] * 3600.0
    sf.config.set("dtmaxout", total_span_s + 3600.0)
    sf.config.set("dtmapout", total_span_s + 3600.0)
    sf.config.set("baro", 0)
    print(f"[6/8] output config: dtmaxout=dtmapout={total_span_s + 3600.0:.0f}s (whole-run max, one zs map)")

    sf.write()
    print(f"[7/8] wrote SFINCS model to {sfincs_dir}")
    return sfincs_dir


def main() -> None:
    """Build the SFINCS model for one tile from the command line."""
    _repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tile-id", required=True)
    parser.add_argument("--config", default=str(_repo_root / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--resolution-m", type=float, default=MAIN_RES_M_DEFAULT, help="main computational grid resolution")
    parser.add_argument("--subgrid-nr-pixels", type=int, default=SUBGRID_NR_PIXELS_DEFAULT, help="subgrid refinement factor (must be a multiple of 2) - subgrid res = resolution-m / this")
    parser.add_argument("--subgrid-nr-levels", type=int, default=SUBGRID_NR_LEVELS_DEFAULT)
    parser.add_argument("--subgrid-nrmax", type=int, default=SUBGRID_NRMAX_DEFAULT)
    parser.add_argument("--base-dir-name", default=BASE_DIR_NAME, help="output root directory name under paths.root")
    parser.add_argument("--model-dir", type=Path, default=None,
                        help="where the model is built (default: the tile's sfincs_model/); holds the prep rasters")
    parser.add_argument("--coast-offset-cells", type=int, default=0,
                        help="put the boundary this many cells seaward of the coastline")
    parser.add_argument(
        "--no-rotated", dest="rotated", action="store_false",
        help="use an axis-aligned UTM grid instead of the default rotated grid",
    )
    args = parser.parse_args()

    root = read_root(Path(args.config))
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    seed_rule = {"knn": config["simulation"]["flooding"]["knn"],
                 "idw_power": config["simulation"]["flooding"]["idw_power"],
                 "river_code": config["tile_generation"]["river_code"]}
    build_sfincs_tile(
        args.tile_id, root, seed_rule, storm_tide_hydrograph_path(Path(args.config)),
        resolution_m=args.resolution_m,
        subgrid_nr_pixels=args.subgrid_nr_pixels, subgrid_nr_levels=args.subgrid_nr_levels, subgrid_nrmax=args.subgrid_nrmax,
        base_dir_name=args.base_dir_name, rotated=args.rotated,
        coast_offset_cells=args.coast_offset_cells, model_dir=args.model_dir,
    )


if __name__ == "__main__":
    main()
