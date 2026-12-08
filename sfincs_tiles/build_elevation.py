"""Build one tile's SFINCS elevation: DeltaDTM on land, GEBCO at sea, both on local MSL.

On dem.tif's native EPSG:4326 grid; the eikonal model reads dem.tif instead.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.fill import fillnodata
from rasterio.warp import Resampling, reproject
from scipy.ndimage import distance_transform_edt, label

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from logs import configure_logging  # noqa: E402
from config_utils import retry_transient_io  # noqa: E402
from eikonal_runner import compute_tile_lake_river_surface  # noqa: E402
from flood_model import local_msl_grid  # noqa: E402
from rasters import grid_spacing_m  # noqa: E402
from lake_river_surface import (  # noqa: E402
    LAND_CODE, OCEAN_CODE, lake_river_cells,
)

# GEBCO bounds relative to local MSL. Storm surge never reaches deeper; deeper bathymetry only
# shrinks the CFL timestep. No pixel of any class lies below MIN_BATHYMETRY_M: land below it is
# DEM noise (submerged reef slopes the mask calls land), and the floor keeps every pixel above
# hydromt_sfincs's subgrid_v_table clamp at zvolmin = -20 m, below which depth uses the unclamped
# elevation and land floods spuriously.
MIN_BATHYMETRY_M = -10.0
# Above the sea surface: spikes from GEBCO's ~450 m resolution at the DeltaDTM transition.
MAX_OCEAN_ELEVATION_M = 0.0
# Steepest seabed drop per metre of distance from land, lake or river, below local MSL: deep
# water against steep land or rock makes SFINCS's advection term unstable (cells oscillating
# metres above the forced level; docs/findings/sfincs_calibration.md).
MAX_SEABED_SLOPE = 1.0 / 50.0

GEBCO_COAST_CLIP_M = 200.0  # GEBCO discarded and interpolated within this of land
GEBCO_COAST_CLIP_MAX_SEARCH_DISTANCE_PX = 50  # margin over the ~7 px (200 m / ~30 m) gap


def _fill_coastal_transition_elevation(
    gebco_corrected: np.ndarray, land_lake_river: np.ndarray, ocean: np.ndarray, cell_size_m: tuple[float, float],
    clip_m: float = GEBCO_COAST_CLIP_M,
    interp_max_search_distance_px: float = GEBCO_COAST_CLIP_MAX_SEARCH_DISTANCE_PX,
) -> tuple[np.ndarray, dict]:
    # At ~450 m the nearest GEBCO sample can already be clamped at MIN_BATHYMETRY_M,
    # so bilinear alone gives no gradual approach to shore.
    if not ocean.any():
        return gebco_corrected, {"n_coastal_transition_cells": 0}

    land = ~ocean & ~np.isnan(land_lake_river)  # land_lake_river is finite everywhere land/lake/river
    px_w_m, px_h_m = cell_size_m
    dist_to_land_m = distance_transform_edt(~land, sampling=(px_h_m, px_w_m))

    near_coast_ocean = ocean & (dist_to_land_m <= clip_m)
    if not near_coast_ocean.any():
        return gebco_corrected, {"n_coastal_transition_cells": 0}

    combined_pre = np.where(ocean, gebco_corrected, land_lake_river).astype(np.float32)
    fill_source = np.where(near_coast_ocean, np.nan, combined_pre)
    valid_mask = (~np.isnan(fill_source)).astype(np.uint8)
    interpolated = fillnodata(
        fill_source, mask=valid_mask, max_search_distance=interp_max_search_distance_px,
    )
    gebco_filled = np.where(near_coast_ocean, interpolated, gebco_corrected)
    return gebco_filled, {"n_coastal_transition_cells": int(near_coast_ocean.sum())}


def _seabed(elevation: np.ndarray, ocean: np.ndarray, land: np.ndarray, msl_m: np.ndarray) -> np.ndarray:
    # Ocean, and land below local MSL that reaches the ocean through pixels below MSL: water the
    # mask calls land (reef flats and slopes). Land below MSL behind higher ground (polders) is
    # not reached: 4-connected, so a dike only diagonally continuous still holds.
    wet = ocean | (land & (elevation < msl_m))
    labels, _ = label(wet)
    sea_labels = np.unique(labels[ocean])
    return wet & np.isin(labels, sea_labels[sea_labels > 0])


def build_combined_elevation(
    dem_path: Path,
    mask_path: Path,
    gebco_path: Path,
    msl_stations: tuple[np.ndarray, np.ndarray],
    knn: int,
    idw_power: float,
    surface_settings: dict,
    min_bathymetry_m: float = MIN_BATHYMETRY_M,
    max_ocean_elevation_m: float = MAX_OCEAN_ELEVATION_M,
    max_seabed_slope: float = MAX_SEABED_SLOPE,
    same_hop_surface_paths: list[Path] = (),
) -> tuple[np.ndarray, dict]:
    """Return the combined elevation (m, DEM datum) on dem.tif's grid plus diagnostics.

    dem.tif is int16 cm (DeltaDTM); mask.tif must be pixel-identical. The 2020 local MSL is
    production's (`flood_model.local_msl_grid` of `msl_stations`, `knn`, `idw_power`).
    GEBCO, relative to local MSL, is clipped to [min_bathymetry_m, max_ocean_elevation_m] and
    lifted onto it. No pixel lies below MSL + min_bathymetry_m, and no seabed pixel (ocean, and
    land below MSL that reaches it through pixels below MSL) below MSL - max_seabed_slope x its
    distance (m) to the other land, lakes and rivers. Lakes and rivers stand on production's
    surface for the tile
    (`eikonal_runner.compute_tile_lake_river_surface` with `surface_settings`, config
    simulation.flooding.lake_river_surface, and the same-hop partners' second surfaces
    `same_hop_surface_paths`), so SFINCS and the flood models share it.
    Raises ValueError on a grid mismatch or no ocean cells.
    """
    with retry_transient_io(rasterio.open, dem_path) as src:
        dem_cm = src.read(1)
        dem_nodata = src.nodata
        profile = src.profile.copy()
        transform = src.transform
        crs = src.crs
        shape = src.shape
    dem_m = np.where(dem_cm == dem_nodata, np.nan, dem_cm.astype(np.float64) / 100.0)

    with retry_transient_io(rasterio.open, mask_path) as src:
        mask = src.read(1)
        if mask.shape != shape:
            raise ValueError(f"mask.tif shape {mask.shape} != dem.tif shape {shape} - expected pixel-identical grids")

    ocean = mask == OCEAN_CODE
    lake_river = lake_river_cells(mask)
    if not ocean.any():
        raise ValueError("No ocean cells (mask==1) in this tile - nothing for GEBCO to fill in")

    # Bilinear: GEBCO's 15" (~450 m) under ~30 m pixels would, with nearest, leave a
    # hard artificial cliff against DeltaDTM.
    with retry_transient_io(rasterio.open, gebco_path) as src:
        gebco_arr = np.empty(shape, dtype=np.float64)
        reproject(
            source=rasterio.band(src, 1), destination=gebco_arr,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=transform, dst_crs=crs,
            src_nodata=src.nodata, dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

    msl_m = local_msl_grid(shape, transform, *msl_stations, k=knn, idw_power=idw_power, crs=crs).astype(np.float64)
    gebco_corrected = np.clip(gebco_arr, min_bathymetry_m, max_ocean_elevation_m) + msl_m

    lake_river_elevation, _, surface_info = compute_tile_lake_river_surface(
        dem_path, mask_path, msl_stations, k=knn, idw_power=idw_power, settings=surface_settings,
        same_hop_surface_paths=same_hop_surface_paths)

    land = mask == LAND_CODE
    floor_m = msl_m + min_bathymetry_m
    land_floored = np.where(land, np.maximum(dem_m, floor_m), dem_m)
    land_lake_river = np.where(lake_river, lake_river_elevation, land_floored)

    cell_size_m = grid_spacing_m(transform, crs, shape[0])
    gebco_corrected, coastal_transition_info = _fill_coastal_transition_elevation(
        gebco_corrected, land_lake_river, ocean, cell_size_m,
    )
    combined = np.maximum(np.where(ocean, gebco_corrected, land_lake_river), floor_m)
    seabed = _seabed(combined, ocean, land, msl_m)
    shore = (land & ~seabed) | lake_river
    n_sloped = 0
    if shore.any():
        px_w_m, px_h_m = cell_size_m
        seabed_min_m = msl_m - max_seabed_slope * distance_transform_edt(~shore, sampling=(px_h_m, px_w_m))
        sloped = seabed & (combined < seabed_min_m)
        combined[sloped] = seabed_min_m[sloped]
        n_sloped = int(sloped.sum())

    return combined, {
        "profile": profile, "transform": transform, "crs": crs,
        "msl_m_min": float(msl_m.min()), "msl_m_max": float(msl_m.max()),
        "n_ocean_nan": int(np.isnan(gebco_arr[ocean]).sum()),
        "n_floored": int(np.nansum(gebco_arr[ocean] < min_bathymetry_m)),
        "n_ceiled": int(np.nansum(gebco_arr[ocean] > max_ocean_elevation_m)),
        "n_land_floored": int(np.nansum(dem_m[land] < floor_m[land])) if land.any() else 0,
        "n_submerged_land": int((seabed & land).sum()),
        "n_seabed_sloped": n_sloped,
        **surface_info,
        **coastal_transition_info,
    }


def write_elevation(out_path: Path, combined: np.ndarray, info: dict) -> None:
    """Write `combined` as float32 GeoTIFF (NaN nodata) with dem.tif's profile."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile = {**info["profile"], "dtype": "float32", "nodata": np.nan, "count": 1}
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(combined.astype(np.float32), 1)


def main() -> None:
    """Build and write elevation_combined.tif for one tile."""
    configure_logging()
    import argparse

    from boundaries import msl_stations, static_level_inputs
    from calibration_paths import BASE_DIR_NAME, same_hop_surfaces
    from config_utils import catalog_source_path, load_config

    _repo_root = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile-id", required=True)
    parser.add_argument("--config", default=str(_repo_root / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--out", default=None, help="output GeoTIFF path (default: {base-dir-name}/{tile_id}/sfincs_model/elevation_combined.tif)")
    parser.add_argument("--base-dir-name", default=BASE_DIR_NAME, help="output root directory name under paths.root")
    args = parser.parse_args()

    config = load_config(args.config)
    root = Path(config["paths"]["root"])
    flooding = config["simulation"]["flooding"]
    surface = flooding["lake_river_surface"]

    tile_dir = root / args.base_dir_name / args.tile_id / "inputs"
    same_hop = same_hop_surfaces(tile_dir)
    combined, info = build_combined_elevation(
        tile_dir / "dem.tif", tile_dir / "mask.tif", catalog_source_path(config, "gebco"),
        msl_stations(static_level_inputs(config)), int(flooding["knn"]), float(flooding["idw_power"]), surface,
        same_hop_surface_paths=same_hop,
    )

    print(f"Local MSL (DEM datum): {info['msl_m_min']:+.4f} to {info['msl_m_max']:+.4f} m")
    print(f"Ocean cells with no valid GEBCO value: {info['n_ocean_nan']}")
    print(f"Ocean cells floored at {MIN_BATHYMETRY_M:.0f} m below MSL: {info['n_floored']}")
    print(f"Ocean cells ceiled at MSL: {info['n_ceiled']}")
    print(f"Lake/river cells ({surface['method']}): {info['n_lake_river_cells']}, "
          f"at local MSL: {info['n_lake_river_at_msl']}")
    print(f"Same-hop partner surfaces: {len(same_hop)}, entry cells taken from them: "
          f"{info.get('n_lake_river_same_hop_entry_cells', 0)}")
    print(f"Land cells floored at {MIN_BATHYMETRY_M:.0f} m below MSL: {info['n_land_floored']}")
    print(f"Land cells below local MSL reaching the ocean (seabed): {info['n_submerged_land']}")
    print(f"Seabed cells raised to the 1:{1 / MAX_SEABED_SLOPE:.0f} slope from the shore: {info['n_seabed_sloped']}")
    print(f"Ocean cells within {GEBCO_COAST_CLIP_M:.0f} m of the coast: GEBCO discarded and "
          f"interpolated instead: {info['n_coastal_transition_cells']}")
    finite = combined[np.isfinite(combined)]
    print(f"Combined elevation range: {finite.min():.2f} to {finite.max():.2f} m (n={finite.size})")

    out_path = Path(args.out) if args.out else root / args.base_dir_name / args.tile_id / "sfincs_model" / "elevation_combined.tif"
    write_elevation(out_path, combined, info)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
