"""Extract, encode and write the per-tile rasters (DEM, mask, friction, lake/river surface, water depth).

Tiles are exact rectangles, so clipping with `bbox=...` needs no extra geometry mask.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
import rasterio
import rasterio.transform
import xarray as xr
from affine import Affine
from pyproj import Geod
from rasterio.features import rasterize
from rasterio.fill import fillnodata
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds
from scipy import ndimage

from config_utils import atomic_write, retry_transient_io
from lake_river_surface import (
    LAKE_CODE, LAND_CODE, MASK_NODATA_CODE, OCEAN_CODE, RIVER_CODE, SURFACE_TAG_PREFIX, surface_tags,
)

from merge import WATERDEPTH_NODATA_INT16, WATERDEPTH_SCALE, decode_waterdepth_array

if TYPE_CHECKING:
    import hydromt

logger = logging.getLogger(__name__)

# DeltaDTM is valid up to 30 m, so int16 cm (+-327.67 m) has ample headroom; the
# 99 m gap-fill sentinel sits above any real value and inside int16's range.
DEM_SCALE = 100  # cm per metre
SURFACE_BANDS = 2  # lake_river_surface.tif: ground, distance from the sea
DEM_NODATA_M = 99.0

# Friction (the land-cover-indexed attenuation rate, m/m = lookup-table n / 100) spans
# ~0.0001-0.0012; x1e6 keeps 2 significant digits with ~27x headroom below int16's max.
FRICTION_SCALE = 1_000_000

_WGS84 = Geod(ellps="WGS84")


def grid_spacing_m(transform: Affine, crs, height: int) -> tuple[float, float]:
    """Return the grid's tile-mean cell size (dx_m, dy_m) along rows and columns.

    Geographic grids: geodesic (WGS84) cell width and height at the tile's centre
    latitude, so dx shrinks with cos(latitude); across a 1-degree tile it varies by
    < 2 % below 60 deg. Projected grids: the pixel size, which must be in metres.
    """
    if crs is None:
        raise ValueError("grid_spacing_m: the grid has no CRS")
    crs = rasterio.crs.CRS.from_user_input(crs)
    res_x, res_y = abs(transform.a), abs(transform.e)
    if crs.is_geographic:
        lat = transform.f + transform.e * height / 2.0
        lon = transform.c
        dx_m = _WGS84.inv(lon, lat, lon + res_x, lat)[2]
        dy_m = _WGS84.inv(lon, lat - res_y / 2.0, lon, lat + res_y / 2.0)[2]
        return float(dx_m), float(dy_m)
    if crs.linear_units not in ("metre", "meter", "m"):
        raise ValueError(f"grid_spacing_m: projected CRS {crs} has units {crs.linear_units!r}, not metres")
    return res_x, res_y


def _encode_int16(values: np.ndarray, scale: float, label: str, valid_hint: str) -> np.ndarray:
    # Raise on overflow: numpy's int16 cast wraps silently.
    scaled = np.round(values.astype(np.float64) * scale)
    lo, hi = np.iinfo(np.int16).min, np.iinfo(np.int16).max
    if scaled.min() < lo or scaled.max() > hi:
        raise ValueError(
            f"{label} value out of int16 range after x{scale:g} scaling: "
            f"[{scaled.min() / scale:g}, {scaled.max() / scale:g}] (expected {valid_hint})"
        )
    return scaled.astype(np.int16)


def encode_dem_cm(dem_m: np.ndarray) -> np.ndarray:
    """Encode a float DEM (metres) as int16 centimetres, clipping to int16's range.

    DEM_VALUE_CLIPPED_TO_INT16_RANGE: real depressions beyond -327.68 m (Dead Sea,
    Danakil Depression) are clipped, not rejected, since they never flood either way.
    """
    lo_m = np.iinfo(np.int16).min / DEM_SCALE  # -327.68
    hi_m = np.iinfo(np.int16).max / DEM_SCALE  # 327.67
    n_clipped = int(np.sum((dem_m < lo_m) | (dem_m > hi_m)))
    if n_clipped:
        logger.warning("  DEM_VALUE_CLIPPED_TO_INT16_RANGE: %d cell(s) outside [%g, %g] m (actual range [%g, %g] m) "
                       "clipped before int16-cm encoding - see encode_dem_cm's docstring.",
                       n_clipped, lo_m, hi_m, float(dem_m.min()), float(dem_m.max()))
    dem_m = np.clip(dem_m, lo_m, hi_m)
    return _encode_int16(dem_m, DEM_SCALE, "DEM", f"within DeltaDTM's <=30m validity envelope + the {DEM_NODATA_M}m gap-fill sentinel")


def decode_dem_cm(dem_int16: np.ndarray) -> np.ndarray:
    """Decode an int16-centimetre DEM to float32 metres."""
    return dem_int16.astype(np.float32) / DEM_SCALE


def encode_friction_int16(friction: np.ndarray) -> np.ndarray:
    """Encode the per-metre attenuation rate (lookup-table n / 100) as int16 x `FRICTION_SCALE`."""
    return _encode_int16(friction, FRICTION_SCALE, "Friction", "within the land-cover lookup table's n / 100 range")


def decode_friction_int16(friction_int16: np.ndarray) -> np.ndarray:
    """Decode an int16 friction raster to float32 (per-metre convention).

    Divides by `np.float32(FRICTION_SCALE)`: a plain int divisor > 16 bits makes
    numpy promote to float64, doubling the solver's peak memory.
    """
    return friction_int16.astype(np.float32) / np.float32(FRICTION_SCALE)


def encode_waterdepth_cm(waterdepth_m: np.ndarray) -> np.ndarray:
    """Encode water depth (metres, 0 where dry) as int16 centimetres.

    Raises ValueError if a value would collide with `WATERDEPTH_NODATA_INT16`.
    """
    encoded = _encode_int16(waterdepth_m, WATERDEPTH_SCALE, "Water depth", "well below the int16 'not computed' sentinel")
    if (encoded == WATERDEPTH_NODATA_INT16).any():
        raise ValueError(
            f"Water depth reaches {WATERDEPTH_NODATA_INT16 / WATERDEPTH_SCALE}m, "
            "colliding with the int16 'not computed' sentinel - implausible for a real flood depth."
        )
    return encoded


decode_waterdepth_cm = decode_waterdepth_array  # int16 cm -> float32 m, sentinel -> EIKONAL_NODATA


# Boundary water levels (COAST-RP + SLR) in boundaries.gpkg use the same int16-cm
# precision as the DEM they are compared against when seeding.
WATERLEVEL_SCALE = 100  # cm per metre
# A station without a level in one scenario's column of boundaries.gpkg.
WATERLEVEL_NODATA_INT16 = np.iinfo(np.int16).min


def encode_waterlevel_cm(waterlevel_m: np.ndarray) -> np.ndarray:
    """Encode boundary water levels (metres) as int16 centimetres.

    An empty input (tile with no COAST-RP station) is returned as an empty int16 array.
    """
    if waterlevel_m.size == 0:
        return waterlevel_m.astype(np.int16)
    encoded = _encode_int16(
        waterlevel_m, WATERLEVEL_SCALE, "Boundary water level",
        "within COAST-RP storm-tide + SLR fingerprint's realistic range",
    )
    if (encoded == WATERLEVEL_NODATA_INT16).any():
        raise ValueError(f"Boundary water level reaches {WATERLEVEL_NODATA_INT16 / WATERLEVEL_SCALE} m, "
                         "colliding with the int16 'no level' sentinel")
    return encoded


def decode_waterlevel_cm(waterlevel_int16: np.ndarray) -> np.ndarray:
    """Decode int16-cm boundary water levels to float32 metres."""
    return waterlevel_int16.astype(np.float32) / WATERLEVEL_SCALE


def load_raster(path: str | Path) -> xr.DataArray:
    """Load a single-band GeoTIFF as a DataArray with the `band` dim squeezed out."""
    import hydromt  # noqa: F401 - registers the `.raster` accessor callers use on the result
    import rioxarray  # noqa: F401 - registers the rasterio xarray backend and spatial metadata
    return retry_transient_io(xr.open_dataarray, path, engine="rasterio").squeeze("band", drop=True)


def get_tile_bbox(tile: gpd.GeoDataFrame) -> list[float]:
    """Return ``[minx, miny, maxx, maxy]`` of a single-row tile GeoDataFrame."""
    return tile.total_bounds.tolist()


def dem_bounds_4326(dem: xr.DataArray) -> list[float]:
    """Return `dem`'s own bounds reprojected to EPSG:4326, for `get_rasterdataset(bbox=...)`.

    HydroMT interprets `bbox` as EPSG:4326 regardless of the source's own CRS - a
    no-op for every deltadtm tile (already EPSG:4326), but required for a local
    DEM source in a projected CRS (e.g. England's EPSG:27700 LIDAR), where
    `dem.raster.bounds` on its own is in the wrong units entirely.
    """
    import hydromt  # noqa: F401 - registers the `.raster` accessor
    return list(transform_bounds(dem.raster.crs, "EPSG:4326", *dem.raster.bounds))


def compute_model_bbox(
    data_catalog: hydromt.DataCatalog,
    dem_source: str,
    mask_source: str,
    tile_bbox: list[float],
    buffer_arcsec: float = 1.0,
    elevation_threshold_m: float | None = None,
) -> list[float]:
    """Shrink the tile bbox to the flood-relevant DEM extent plus a buffer.

    A cell is dropped only if it is confirmed high land: mask land (or no mask
    coverage) with a valid elevation >= `elevation_threshold_m` (m). Water cells
    and land without elevation are kept. `None` keeps every non-nodata DEM cell.
    `buffer_arcsec` (~30 m per arcsec) adds a seaward ocean strip for flood entry.
    Returns `tile_bbox` unchanged if no cell is valid; the result is clipped to
    `tile_bbox` and to +/-180/+/-90.
    """
    da = data_catalog.get_rasterdataset(dem_source, bbox=tile_bbox)

    if elevation_threshold_m is None:
        valid = (da.values != da.raster.nodata).squeeze()
    else:
        da_mask = data_catalog.get_rasterdataset(mask_source, bbox=tile_bbox)
        da_mask.raster.set_nodata(MASK_NODATA_CODE)
        mask_vals = da_mask.raster.reproject_like(da, method="nearest").values.squeeze()
        dem_vals = da.values.squeeze()

        # No mask coverage (255) counts as land, as in extract_dem.
        is_land = (mask_vals == LAND_CODE) | (mask_vals == MASK_NODATA_CODE)
        dem_valid = dem_vals != da.raster.nodata
        confirmed_high_land = is_land & dem_valid & (dem_vals >= elevation_threshold_m)
        valid = ~confirmed_high_land

    if not valid.any():
        return list(tile_bbox)

    y_coords = da.y.values  # descending (north first)
    x_coords = da.x.values  # ascending
    dy = float(abs(y_coords[1] - y_coords[0])) if len(y_coords) > 1 else 0.0
    dx = float(abs(x_coords[1] - x_coords[0])) if len(x_coords) > 1 else 0.0
    rows, cols = np.where(valid)

    buf = buffer_arcsec / 3600.0
    minx = float(x_coords[cols.min()]) - dx / 2 - buf
    miny = float(y_coords[rows.max()]) - dy / 2 - buf   # rows.max() = southernmost
    maxx = float(x_coords[cols.max()]) + dx / 2 + buf
    maxy = float(y_coords[rows.min()]) + dy / 2 + buf   # rows.min() = northernmost

    # Clamp to the global range even if tile_bbox itself overshoots +/-180: a bbox
    # past the antimeridian makes reprojection windows wrap the globe (100s of GB).
    return [
        max(max(minx, tile_bbox[0]), -180.0),
        max(max(miny, tile_bbox[1]), -90.0),
        min(min(maxx, tile_bbox[2]), 180.0),
        min(min(maxy, tile_bbox[3]), 90.0),
    ]


def _gap_fill_thresholds(
    transform: Affine, crs, height: int, min_hard_fill_component_size_m2: float, interp_max_search_distance_m: float,
) -> tuple[float, float]:
    # The cell area makes the gap-size threshold exact in m^2. The geometric-mean cell size makes
    # fillnodata's pixel radius search the area of a disk of interp_max_search_distance_m, also on
    # a geographic grid, whose cells narrow east-west with cos(latitude).
    dx_m, dy_m = grid_spacing_m(transform, crs, height)
    return min_hard_fill_component_size_m2 / (dx_m * dy_m), interp_max_search_distance_m / math.sqrt(dx_m * dy_m)


def _compute_dem_gap_fill(
    dem_vals: np.ndarray,
    nodata: float,
    is_land: np.ndarray,
    min_hard_fill_component_size: float,
    interp_max_search_distance: float,
    interp_smoothing_iterations: int,
    land_fill_value_m: float,
) -> np.ndarray:
    missing = dem_vals == nodata
    missing_land = missing & is_land

    structure = ndimage.generate_binary_structure(2, 1)  # 4-connectivity
    labels, _ = ndimage.label(missing_land, structure=structure)
    component_sizes = np.bincount(labels.ravel())
    cell_component_size = component_sizes[labels]
    small_gap = missing_land & (cell_component_size < min_hard_fill_component_size)

    if small_gap.any():
        interpolated = fillnodata(
            dem_vals.astype(np.float32).copy(),
            mask=(~missing).astype(np.uint8),
            max_search_distance=interp_max_search_distance,
            smoothing_iterations=interp_smoothing_iterations,
        )
        # With no valid DEM in the window, fillnodata leaves the nodata sentinel;
        # hard-fill those so no raw nodata reaches encode_dem_cm.
        interpolated = np.where(interpolated == nodata, land_fill_value_m, interpolated)
    else:
        interpolated = dem_vals  # never read below (small_gap is all-False)

    return np.where(
        is_land,
        np.where(small_gap, interpolated, land_fill_value_m),
        0.0,
    ).astype(np.float32)


_GEBCO_BBOX_BUFFER_DEG = 0.01  # ~1.1km - safely > GEBCO's ~0.0042deg (463m) native pixel


def _buffer_bbox_for_coarse_source(bbox: list[float], buffer_deg: float = _GEBCO_BBOX_BUFFER_DEG) -> list[float]:
    # get_rasterdataset snaps to the source's native grid, which for GEBCO (~463 m)
    # can fall half a pixel short of the tile edge and leave a nodata sliver.
    return [
        max(bbox[0] - buffer_deg, -180.0),
        max(bbox[1] - buffer_deg, -90.0),
        min(bbox[2] + buffer_deg, 180.0),
        min(bbox[3] + buffer_deg, 90.0),
    ]


def resolve_offshore_mask_gaps_via_gebco(
    mask_vals: np.ndarray,
    nodata_sentinel: int,
    gebco_vals: np.ndarray,
    gebco_nodata: float,
    ocean_code: int = OCEAN_CODE,
    land_code: int = LAND_CODE,
) -> tuple[np.ndarray, dict]:
    """Reclassify mask nodata cells to ocean where GEBCO and connectivity agree.

    A nodata cell becomes ocean only if GEBCO < 0 there AND it is 4-connected via
    GEBCO-negative nodata cells to confirmed mask ocean; all other nodata becomes
    `land_code`. Connectivity keeps inland below-sea-level basins (Dead Sea,
    Danakil) as land. A false land strip offshore would starve hydromt_sfincs'
    `create_boundary()`, which only forces ocean cells on the domain perimeter.
    Nearshore gaps usually stay land: GEBCO reads up to +16.6 m on ocean near the
    DeltaDTM/GEBCO transition.

    Returns the corrected mask and ``{"n_resolved_ocean", "n_still_land"}``.
    """
    is_nodata = mask_vals == nodata_sentinel
    is_ocean = mask_vals == ocean_code

    if not is_ocean.any():
        corrected = np.where(is_nodata, land_code, mask_vals)
        n_nodata = int(is_nodata.sum())
        return corrected, {"n_resolved_ocean": 0, "n_still_land": n_nodata}

    gebco_negative = (gebco_vals != gebco_nodata) & (gebco_vals < 0)
    candidate = is_ocean | (is_nodata & gebco_negative)

    structure = ndimage.generate_binary_structure(2, 1)  # 4-connectivity
    labels, _ = ndimage.label(candidate, structure=structure)
    anchor_labels = np.unique(labels[is_ocean])
    anchor_labels = anchor_labels[anchor_labels != 0]

    resolved_ocean = is_nodata & np.isin(labels, anchor_labels)
    corrected = np.where(resolved_ocean, ocean_code, np.where(is_nodata, land_code, mask_vals))

    return corrected, {
        "n_resolved_ocean": int(resolved_ocean.sum()),
        "n_still_land": int(is_nodata.sum() - resolved_ocean.sum()),
    }


def relabel_small_isolated_ocean_patches(
    mask_vals: np.ndarray,
    ocean_code: int = OCEAN_CODE,
    lake_code: int = LAKE_CODE,
    min_cells: int = 30,
) -> tuple[np.ndarray, dict]:
    """Relabel ocean components smaller than `min_cells` (4-connected) to `lake_code`.

    deltadtm_mask sometimes codes small inland water bodies as ocean; as lakes they stand on the
    lake/river surface, not on the sea's local MSL.
    Returns the mask and ``{"n_relabeled", "n_components_relabeled"}``.
    """
    ocean = mask_vals == ocean_code
    structure = ndimage.generate_binary_structure(2, 1)  # 4-connectivity
    labels, n_components = ndimage.label(ocean, structure=structure)
    if n_components == 0:
        return mask_vals, {"n_relabeled": 0, "n_components_relabeled": 0}

    sizes = ndimage.sum(ocean, labels, index=np.arange(1, n_components + 1))
    small_labels = np.nonzero(sizes < min_cells)[0] + 1
    if len(small_labels) == 0:
        return mask_vals, {"n_relabeled": 0, "n_components_relabeled": 0}

    to_relabel = np.isin(labels, small_labels)
    corrected = np.where(to_relabel, lake_code, mask_vals)
    return corrected, {"n_relabeled": int(to_relabel.sum()), "n_components_relabeled": int(len(small_labels))}


# Two cells of the 1 arcsec (~30 m) DeltaDTM mask: the positional uncertainty of its land/water edge.
UNSURVEYED_LAND_BUFFER_M = 60.0
# Far above a pond the coarse global mask may call water (one 30 m cell is 0.001 km2); far below a bay
# piece cut off by bridges (SF Bay's North and South Bay are ~340 km2 each at 10 m).
ENCLOSED_WATER_MIN_KM2 = 1.0


def _projected_pixel_size_m(da: xr.DataArray) -> float | None:
    crs = da.raster.crs
    return abs(float(da.raster.res[0])) if crs is not None and crs.is_projected else None


def derive_local_water_mask(
    dem_raw: np.ndarray,
    nodata: float,
    global_mask_on_grid: np.ndarray,
    ocean_code: int = OCEAN_CODE,
    lake_code: int = LAKE_CODE,
    river_code: int = RIVER_CODE,
    land_code: int = LAND_CODE,
    flat_fill_value: float | None = None,
    pixel_size_m: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Classify a local DEM tile's mask from its own water footprint, not the global mask.

    Every valid (non-nodata, non-`flat_fill_value`) cell is land, trusting the
    source's own elevation directly: a topographic LIDAR survey does not cover
    open water (nodata marks it), so non-nodata is normally the only test that
    matters for distinguishing real terrain from an unresolved water body -
    unlike the global mask's land/water boundary, which is coarser than a
    1m-class LIDAR footprint and can misclassify part of a feature (e.g. a
    diked basin) as land. A seamless nationwide DEM (e.g. USGS 3DEP) instead
    fills open water with a flat reference elevation rather than leaving
    nodata (confirmed for SF Bay's USGS10m source: no nodata anywhere, but
    open bay water reads exactly 0.0 m) - `flat_fill_value` (e.g. `0.0`) adds
    that value, alongside nodata, as a second water-candidate signal; `None`
    (default) keeps the original nodata-only behaviour.
    A candidate component not touching the tile edge is an ordinary gap/flat patch
    -> land, unless (with `pixel_size_m`) it covers ENCLOSED_WATER_MIN_KM2 and most of
    its cells are global-mask water: a bay cut off by bridges or causeways in the DEM,
    which a tile can enclose whole; it takes the majority water code. An edge-touching
    candidate component is unresolved water; its
    *type* (ocean/lake/river) is still decided by majority vote against
    `global_mask_on_grid`, since "which kind of water body is this" stays a
    reliable question for the global mask even where "exactly which pixels are
    water" is not - this keeps a lake/river tile edge from being seeded with
    ocean boundary forcing. A component with no water-coded vote at all
    defaults to ocean (edge-touching unsurveyed/flat-filled water is, by
    construction, water) - `diag["n_defaulted_to_ocean"]` reports how often
    this happens.
    With `pixel_size_m` (a projected tile), an edge-touching candidate cell the global mask
    calls land and that lies more than `UNSURVEYED_LAND_BUFFER_M` from its nearest
    global-mask water stays land: ground outside the survey's footprint (e.g. England beside
    the Wales lidar), which one component spanning both it and the sea would otherwise turn
    into open water. Nearer the global water edge the component's water code holds, so the
    strip between the survey's edge and the coarser global coastline stays water.
    """
    is_candidate = dem_raw == nodata
    if flat_fill_value is not None:
        is_candidate = is_candidate | (dem_raw == flat_fill_value)
    mask_out = np.full(dem_raw.shape, land_code, dtype=np.uint8)
    if not is_candidate.any():
        return mask_out, {"n_edge_components": 0, "n_defaulted_to_ocean": 0, "n_unsurveyed_land_cells": 0,
                          "n_enclosed_water_components": 0}

    structure_8 = np.ones((3, 3), dtype=bool)
    labels, n_labels = ndimage.label(is_candidate, structure=structure_8)
    edge_labels = set(np.unique(np.concatenate(
        [labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]
    ))) - {0}

    water_codes = (ocean_code, lake_code, river_code)
    n_enclosed_water = 0
    enclosed = np.setdiff1d(np.arange(1, n_labels + 1), list(edge_labels))
    if enclosed.size and pixel_size_m is not None:
        size = np.bincount(labels.ravel(), minlength=n_labels + 1)
        enclosed = enclosed[size[enclosed] * pixel_size_m**2 / 1e6 >= ENCLOSED_WATER_MIN_KM2]
        votes = {code: np.bincount(labels.ravel(), weights=(global_mask_on_grid == code).ravel(),
                                   minlength=n_labels + 1) for code in water_codes}
        water_votes = sum(votes.values())
        for lbl in enclosed[water_votes[enclosed] * 2 > size[enclosed]]:
            mask_out[labels == lbl] = max(water_codes, key=lambda code: votes[code][lbl])
            n_enclosed_water += 1
    unsurveyed_land = None
    if pixel_size_m is not None:
        global_water = np.isin(global_mask_on_grid, water_codes)
        far_from_water = (ndimage.distance_transform_edt(~global_water, sampling=pixel_size_m)
                          > UNSURVEYED_LAND_BUFFER_M) if global_water.any() else np.ones(global_water.shape, bool)
        unsurveyed_land = (global_mask_on_grid == land_code) & far_from_water
    n_defaulted = 0
    n_unsurveyed_land = 0
    for lbl in edge_labels:
        component = labels == lbl
        votes = global_mask_on_grid[component]
        votes = votes[np.isin(votes, water_codes)]
        if votes.size == 0:
            code = ocean_code
            n_defaulted += 1
        else:
            vals, counts = np.unique(votes, return_counts=True)
            code = int(vals[np.argmax(counts)])
        mask_out[component] = code
        if unsurveyed_land is not None:
            land_part = component & unsurveyed_land
            mask_out[land_part] = land_code
            n_unsurveyed_land += int(land_part.sum())

    return mask_out, {"n_edge_components": len(edge_labels), "n_defaulted_to_ocean": n_defaulted,
                      "n_unsurveyed_land_cells": n_unsurveyed_land, "n_enclosed_water_components": n_enclosed_water}


def extract_local_dem_mask(
    data_catalog: hydromt.DataCatalog,
    dem_source: str,
    bbox: list[float],
    dem: xr.DataArray,
    global_mask_source: str = "deltadtm_mask",
    flat_fill_value: float | None = None,
) -> xr.DataArray:
    """Derive a local-input tile's mask from `dem_source`'s own water footprint.

    Re-fetches `dem_source` raw (unfilled) at `bbox` and resamples it onto
    `dem`'s exact grid (nearest) before classifying - a bbox round trip does
    not reproduce `dem`'s grid pixel-for-pixel when `dem_source` is in a
    projected CRS (`bbox` is EPSG:4326; re-fetching with it snaps to a
    slightly different extent than the original fetch did), so this must
    realign rather than assume the two already match. Classifies with
    `derive_local_water_mask`, which only consults `global_mask_source` as a
    coarse ocean/lake/river label for the DEM's own water footprint, never
    to define where that footprint is.
    """
    da_raw = data_catalog.get_rasterdataset(dem_source, bbox=bbox)
    dem_raw_vals = da_raw.raster.reproject_like(dem, method="nearest").values.squeeze()

    da_mask = data_catalog.get_rasterdataset(global_mask_source, bbox=bbox)
    da_mask.raster.set_nodata(MASK_NODATA_CODE)
    global_mask_vals = da_mask.raster.reproject_like(dem, method="nearest").values.squeeze()

    mask_vals, diag = derive_local_water_mask(
        dem_raw_vals, da_raw.raster.nodata, global_mask_vals, flat_fill_value=flat_fill_value,
        pixel_size_m=_projected_pixel_size_m(dem),
    )
    if diag["n_defaulted_to_ocean"]:
        logger.warning("  derive_local_water_mask: %d edge-touching water candidate component(s), %d with no "
                       "ocean/lake/river vote - defaulted to ocean.",
                       diag["n_edge_components"], diag["n_defaulted_to_ocean"])
    return dem.copy(data=mask_vals.reshape(dem.shape))


def read_dem_square(data_catalog: hydromt.DataCatalog, dem_source: str, square: gpd.GeoDataFrame) -> xr.DataArray:
    """Read `dem_source` cut exactly to a fine tiling's `square`.

    Raises ValueError unless the DEM covers the square and its sides lie on the DEM's pixel edges:
    otherwise neighbouring squares would not share the DEM's lattice.
    """
    da = data_catalog.get_rasterdataset(dem_source, geom=square)
    bounds = square.to_crs(da.raster.crs).total_bounds
    if not np.allclose(da.raster.bounds, bounds, rtol=0, atol=1e-6 * abs(da.raster.res[0])):
        raise ValueError(f"{dem_source} does not cover the tile square {list(bounds)} on its pixel lattice "
                         f"(clipped to {list(da.raster.bounds)})")
    return da


def extract_dem(
    data_catalog: hydromt.DataCatalog,
    dem_source: str,
    bbox: list[float],
    mask_source: str,
    geoid_offset_raster: str | Path,
    min_hard_fill_component_size_m2: float,
    interp_max_search_distance_m: float,
    interp_smoothing_iterations: int = 0,
    land_fill_value_m: float = DEM_NODATA_M,
    gebco_source: str = "gebco",
    native_datum: str = "egm2008",
    hybrid_grid_raster: str | Path | None = None,
    goco06s_absolute_raster: str | Path | None = None,
    derive_mask_from_dem: bool = False,
    flat_fill_value: float | None = None,
    clip_geom: gpd.GeoDataFrame | None = None,
) -> xr.DataArray:
    """Clip the DEM to `bbox`, geoid-correct it and fill every missing cell.

    Returns int16 centimetres (`encode_dem_cm`). `dem_source`'s vertical-datum
    offset to GOCO06s is added to valid cells only, via `native_datum` and
    `vertical_datum.compute_vertical_datum_offset` - `"egm2008"` (default,
    every production/DeltaDTM tile) uses `geoid_offset_raster` unchanged; a
    local DEM source in a different native datum (e.g. `"odn_osgm15"`) passes
    its own `hybrid_grid_raster`/`goco06s_absolute_raster` instead. An
    unrecognized `native_datum` raises `NotImplementedError` rather than
    silently applying the EGM2008 offset to a DEM in a different datum.
    Fill values follow the DeltaDTM mask (mask nodata resolved via
    `resolve_offshore_mask_gaps_via_gebco`):

    - missing land, 4-connected gap smaller than `min_hard_fill_component_size_m2`:
      interpolated (`fillnodata`, radius `interp_max_search_distance_m`);
    - larger missing-land gaps: `land_fill_value_m` (99 m, never floods);
    - missing ocean/lake/river: 0.0, so flooding propagates through water.

    Both thresholds are converted to cells of the clipped DEM (`grid_spacing_m`), so they
    keep their size in metres at every latitude and native resolution.

    `derive_mask_from_dem=True` (local-input tiles) replaces `mask_source`'s
    role entirely - see `derive_local_water_mask` - rather than reprojecting
    and GEBCO-gap-resolving the global mask onto `dem_source`'s grid.
    `flat_fill_value` is passed through to `derive_local_water_mask` for
    sources (e.g. USGS 3DEP) that fill open water with a flat elevation
    instead of leaving it nodata; ignored unless `derive_mask_from_dem=True`.
    `clip_geom` (a fine tiling's square) replaces `bbox` for the DEM itself, which is
    then cut exactly to the square (`read_dem_square`).
    """
    da = (data_catalog.get_rasterdataset(dem_source, bbox=bbox) if clip_geom is None
          else read_dem_square(data_catalog, dem_source, clip_geom))
    min_hard_fill_component_size, interp_max_search_distance = _gap_fill_thresholds(
        da.raster.transform, da.raster.crs, da.raster.height,
        min_hard_fill_component_size_m2, interp_max_search_distance_m,
    )

    # VRT coverage gaps read as NaN, not the nodata sentinel, and would bypass gap
    # filling and become 0 m after the int16 cast (NaN comparisons are False).
    if np.isnan(da.values).any():
        da = da.copy(data=np.where(np.isnan(da.values), da.raster.nodata, da.values))

    # Captured before the vertical-datum offset below, which is added to every valid
    # cell including a flat-fill one (e.g. 0.0 m open water) - derive_local_water_mask
    # must see the DEM's own raw encoding, not an already-shifted value.
    raw_vals_for_mask = da.values.squeeze().copy()

    from vertical_datum import compute_vertical_datum_offset

    valid_dem = (da.values != da.raster.nodata)
    offset = compute_vertical_datum_offset(
        native_datum, da.raster.transform, da.raster.crs,
        da.raster.height, da.raster.width,
        geoid_offset_raster=geoid_offset_raster,
        hybrid_grid_raster=hybrid_grid_raster,
        goco06s_absolute_raster=goco06s_absolute_raster,
    ).reshape(da.shape)
    corrected = np.where(valid_dem, da.values + offset, da.values).astype(da.dtype)
    da = da.copy(data=corrected)

    if derive_mask_from_dem:
        da_mask = data_catalog.get_rasterdataset(mask_source, bbox=bbox)
        da_mask.raster.set_nodata(MASK_NODATA_CODE)
        global_mask_vals = da_mask.raster.reproject_like(da, method="nearest").values.squeeze()
        mask_vals, diag = derive_local_water_mask(
            raw_vals_for_mask, da.raster.nodata, global_mask_vals, flat_fill_value=flat_fill_value,
            pixel_size_m=_projected_pixel_size_m(da),
        )
        if diag["n_defaulted_to_ocean"]:
            logger.warning("  derive_local_water_mask: %d edge-touching water candidate component(s), %d with no "
                           "ocean/lake/river vote - defaulted to ocean.",
                           diag["n_edge_components"], diag["n_defaulted_to_ocean"])
    else:
        da_mask = data_catalog.get_rasterdataset(mask_source, bbox=bbox)
        da_mask.raster.set_nodata(MASK_NODATA_CODE)  # uint8 nodata; mirrors extract_dem_mask
        mask_vals = da_mask.raster.reproject_like(da, method="nearest").values.squeeze()

        da_gebco = data_catalog.get_rasterdataset(gebco_source, bbox=_buffer_bbox_for_coarse_source(bbox))
        gebco_vals = da_gebco.raster.reproject_like(da, method="nearest").values.squeeze()
        mask_vals, _ = resolve_offshore_mask_gaps_via_gebco(
            mask_vals, MASK_NODATA_CODE, gebco_vals, da_gebco.raster.nodata,
        )

    is_land = mask_vals == LAND_CODE

    dem_vals = da.values.reshape(mask_vals.shape)
    fill = _compute_dem_gap_fill(
        dem_vals, da.raster.nodata, is_land,
        min_hard_fill_component_size, interp_max_search_distance,
        interp_smoothing_iterations, land_fill_value_m,
    ).reshape(da.shape)

    result = da.where(da != da.raster.nodata, da.copy(data=fill))
    return result.copy(data=encode_dem_cm(result.values))


def extract_dem_mask(
    data_catalog: hydromt.DataCatalog,
    mask_source: str,
    bbox: list[float],
    dem: xr.DataArray,
    nodata_sentinel: int = MASK_NODATA_CODE,
    gebco_source: str = "gebco",
) -> xr.DataArray:
    """Clip the DeltaDTM mask and reproject it (nearest) onto the DEM grid.

    Codes: 0 land, 1 ocean, 2 lake, 3 river. No-coverage cells become land unless
    `resolve_offshore_mask_gaps_via_gebco` resolves them to ocean; small ocean
    patches are relabeled to lake (`relabel_small_isolated_ocean_patches`).
    """
    da_mask = data_catalog.get_rasterdataset(mask_source, bbox=bbox)
    da_mask.raster.set_nodata(nodata_sentinel)
    da_mask_repr = da_mask.raster.reproject_like(dem, method="nearest")

    da_gebco = data_catalog.get_rasterdataset(gebco_source, bbox=_buffer_bbox_for_coarse_source(bbox))
    gebco_vals = da_gebco.raster.reproject_like(dem, method="nearest").values.squeeze()
    mask_vals, _ = resolve_offshore_mask_gaps_via_gebco(
        da_mask_repr.values.squeeze(), nodata_sentinel, gebco_vals, da_gebco.raster.nodata,
    )
    mask_vals, _ = relabel_small_isolated_ocean_patches(mask_vals)
    return da_mask_repr.copy(data=mask_vals.reshape(da_mask_repr.shape))


def compute_friction(
    data_catalog: hydromt.DataCatalog,
    lulc_source: str,
    lookup_source: str,
    bbox: list[float],
    dem: xr.DataArray,
    default_friction: float,
) -> xr.DataArray:
    """Map land use onto the DEM grid as the land-cover-indexed attenuation rate (int16).

    Rate = n / 100 per metre, with n the class value of `lookup_source` (a Manning's n
    roughness table, index `copernicus_worldcover`, column `manning_n`): the table sets
    the relative class values only, calibration the absolute rate. Unclassified cells
    get `default_friction` (same per-metre convention, should match
    `flooding.default_friction`). The calibration multiplier
    `simulation.flooding.friction_scale_factor` is applied at runtime, not here.
    """
    from hydromt.exceptions import NoDataException

    _MISSING = np.float32(-9999.0)  # internal sentinel for unclassified cells

    # Copernicus land use stops near 80N: HydroMT either raises NoDataException or
    # returns < 2 cells in a dim (reproject_like then fails). Both mean no land use.
    try:
        da_lulc = data_catalog.get_rasterdataset(lulc_source, bbox=bbox)
    except NoDataException:
        da_lulc = None

    if da_lulc is None or da_lulc.raster.height < 2 or da_lulc.raster.width < 2:
        friction = np.full((dem.raster.height, dem.raster.width), default_friction, dtype=np.float32)
        return dem.copy(data=encode_friction_int16(friction))

    da_lulc_repr = da_lulc.raster.reproject_like(dem, method="mode")
    da_lulc_repr = da_lulc_repr.where(da_lulc_repr != da_lulc_repr.attrs["_FillValue"], _MISSING)

    df_map = data_catalog.get_dataframe(lookup_source)
    df_map = df_map.set_index("copernicus_worldcover")
    df_map = df_map.rename(columns={"manning_n": "N"})
    df_map["N"] = df_map["N"].replace(-999.000, _MISSING)

    max_code = int(df_map.index.max())
    lookup = np.full(max_code + 1, _MISSING, dtype="float32")
    lookup[df_map.index.to_numpy(dtype=int)] = df_map["N"].to_numpy(dtype="float32")

    lulc = da_lulc_repr.values
    valid = np.isfinite(lulc) & (lulc >= 0) & (lulc <= max_code)
    roughness = np.full(lulc.shape, _MISSING, dtype="float32")
    roughness[valid] = lookup[lulc[valid].astype(int)]

    friction = np.where(roughness != _MISSING, roughness / 100, default_friction).astype(np.float32)
    return da_lulc_repr.copy(data=encode_friction_int16(friction))


def _atomic_raster_write(output_path: str | Path, profile: dict[str, Any], write_fn) -> None:
    # Temp file + os.replace so a killed job never leaves a truncated raster at output_path.
    atomic_write(output_path, write_fn, "w", opener=rasterio.open, **profile)


def save_raster(
    da: xr.DataArray,
    output_path: str | Path,
    raster_config: dict[str, Any],
    dtype: str = "float32",
) -> None:
    """Write `da` atomically with the `raster_format` settings, creating parent dirs.

    Always tiled 512x512 (downstream reads small windows; plain GTiff defaults to
    strips). Integer dtypes force predictor 1, which beat predictor 2 under zstd on
    this pipeline's DEM/friction rasters in both size and speed.
    """
    predictor = 1 if np.dtype(dtype).kind in "iu" else raster_config["predictor"]
    # run_eikonal_cli.py runs outside Snakemake, which would otherwise create the dir.
    retry_transient_io(Path(output_path).parent.mkdir, parents=True, exist_ok=True)
    profile = {
        "driver": raster_config["driver"],
        "crs": da.raster.crs,
        "transform": da.raster.transform,
        "dtype": dtype,
        "count": 1,
        "nodata": raster_config["nodata"],
        "compress": raster_config["compression"],
        "predictor": predictor,
        "width": da.raster.width,
        "height": da.raster.height,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
    }
    _atomic_raster_write(output_path, profile, lambda dst: dst.write(da.values, indexes=1))


def save_waterdepth_raster(
    reference_path: str | Path, waterdepth: np.ndarray, output_path: str | Path,
) -> None:
    """Write water depth (metres, 0 where dry) as int16 cm on `reference_path`'s grid."""
    with retry_transient_io(rasterio.open, reference_path) as ref:
        transform, crs = ref.transform, ref.crs
        height, width = ref.height, ref.width

    encoded = encode_waterdepth_cm(waterdepth)
    profile = {
        "driver": "GTiff",
        "dtype": "int16",
        "count": 1,
        "nodata": WATERDEPTH_NODATA_INT16,
        "compress": "zstd",
        "predictor": 1,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "crs": crs,
        "transform": transform,
        "width": width,
        "height": height,
    }
    retry_transient_io(Path(output_path).parent.mkdir, parents=True, exist_ok=True)
    _atomic_raster_write(output_path, profile, lambda dst: dst.write(encoded, indexes=1))


def save_lake_river_surface(
    reference_path: str | Path, surface_m: np.ndarray, sea_distance_m: np.ndarray, output_path: str | Path,
    raster_config: dict[str, Any], settings: dict[str, Any],
) -> None:
    """Write a lake/river ground and distance from the sea (`lake_river_surface`) as float32 bands 1 and 2.

    On `reference_path`'s grid, NaN where undefined, tagged with `settings`.
    """
    with retry_transient_io(rasterio.open, reference_path) as ref:
        transform, crs = ref.transform, ref.crs
        height, width = ref.height, ref.width
    for name, band in (("lake/river surface", surface_m), ("sea distance", sea_distance_m)):
        if band.shape != (height, width):
            raise ValueError(f"{name} {band.shape} is not on {reference_path}'s grid {(height, width)}")
    profile = {
        "driver": raster_config["driver"], "dtype": "float32", "count": SURFACE_BANDS, "nodata": np.nan,
        "compress": raster_config["compression"], "predictor": raster_config["predictor"],
        "tiled": True, "blockxsize": 512, "blockysize": 512,
        "crs": crs, "transform": transform, "width": width, "height": height,
    }

    def write(dst) -> None:
        dst.write(surface_m.astype(np.float32), indexes=1)
        dst.write(sea_distance_m.astype(np.float32), indexes=2)
        dst.set_band_description(1, "lake_river_surface_m")
        dst.set_band_description(2, "sea_distance_m")
        dst.update_tags(**surface_tags(settings))

    retry_transient_io(Path(output_path).parent.mkdir, parents=True, exist_ok=True)
    _atomic_raster_write(output_path, profile, write)


def _check_surface_file(src, path, settings: dict[str, Any]) -> None:
    found = {k: v for k, v in src.tags().items() if k.startswith(SURFACE_TAG_PREFIX)}
    expected = surface_tags(settings)
    if src.count != SURFACE_BANDS or found != expected:
        raise ValueError(f"{path} was computed with {found or 'no recorded settings'} ({src.count} band(s)), the "
                         f"config sets {expected} ({SURFACE_BANDS} bands): rerun compute_lake_river_surface")


def read_lake_river_surface(
    path: str | Path, settings: dict[str, Any], *, transform: Affine, shape: tuple[int, int],
    window: Window | None = None,
) -> np.ndarray:
    """Read a tile's lake/river ground (float32 m, NaN elsewhere), optionally a `window` of it.

    Raises ValueError if the file is not on the grid (`transform`, `shape`) of its tile's DEM or was
    computed with other `settings` (simulation.flooding.lake_river_surface).
    """
    with retry_transient_io(rasterio.open, path) as src:
        if src.transform != transform or src.shape != tuple(shape):
            raise ValueError(f"{path} is not on its DEM's grid ({src.shape} vs {tuple(shape)})")
        _check_surface_file(src, path, settings)
        return src.read(1, window=window)


def read_lake_river_entry(
    paths: list[str | Path], settings: dict[str, Any], *, transform: Affine, shape: tuple[int, int], crs,
) -> tuple[np.ndarray, np.ndarray]:
    """Return partner tiles' sea-connected lake/river ground and sea distance (float32 m) on a tile's edge.

    `paths` are the partners' lake_river_surface.tif, on the tile's lattice. A partner cell in the
    one-cell ring around the tile beside a side (not a corner) gives its ground to the outermost
    tile cell it borders, and its sea distance plus the cell step across; NaN elsewhere. Cell centres
    snap to the padded grid with floor, as in `boundaries.collect_edge_seeds`; where partners meet,
    the lowest ground and the shortest distance count.
    """
    height, width = shape
    padded_transform = transform * Affine.translation(-1, -1)
    padded_bounds = rasterio.transform.array_bounds(height + 2, width + 2, padded_transform)
    dx_m, dy_m = grid_spacing_m(transform, crs, height)
    level = np.full(shape, np.nan, dtype=np.float32)
    distance = np.full(shape, np.nan, dtype=np.float32)
    for path in paths:
        with retry_transient_io(rasterio.open, path) as src:
            if src.crs != crs:
                raise ValueError(f"partner {path} is in {src.crs}, the tile in {crs}")
            _check_surface_file(src, path, settings)
            raw = from_bounds(*padded_bounds, transform=src.transform).round_offsets().round_lengths()
            col_off, row_off = max(0, raw.col_off), max(0, raw.row_off)
            col_end = min(src.width, raw.col_off + raw.width)
            row_end = min(src.height, raw.row_off + raw.height)
            if col_end <= col_off or row_end <= row_off:
                continue
            window = Window(col_off, row_off, col_end - col_off, row_end - row_off)
            surface, sea_distance = src.read(1, window=window), src.read(2, window=window)
            window_transform = src.window_transform(window)
        rows, cols = np.nonzero(np.isfinite(surface) & np.isfinite(sea_distance))
        if rows.size == 0:
            continue
        xs, ys = rasterio.transform.xy(window_transform, rows, cols)
        p_rows, p_cols = rasterio.transform.rowcol(padded_transform, xs, ys, op=math.floor)
        p_rows, p_cols = np.asarray(p_rows), np.asarray(p_cols)
        across_rows = ((p_rows == 0) | (p_rows == height + 1)) & (p_cols >= 1) & (p_cols <= width)
        across_cols = ((p_cols == 0) | (p_cols == width + 1)) & (p_rows >= 1) & (p_rows <= height)
        side = across_rows | across_cols
        target = (np.clip(p_rows[side] - 1, 0, height - 1), np.clip(p_cols[side] - 1, 0, width - 1))
        step_m = np.where(across_rows[side], dy_m, dx_m)
        np.fmin.at(level, target, surface[rows[side], cols[side]])
        np.fmin.at(distance, target, sea_distance[rows[side], cols[side]] + step_m)
    return level, distance


def average_pool_to_grid(
    numerator: np.ndarray,
    domain: np.ndarray,
    src_transform,
    src_crs,
    dst_transform,
    dst_crs,
    dst_shape: tuple[int, int],
    numerator_nodata: float,
) -> np.ndarray:
    """Compute the fraction of each destination cell belonging to a class.

    `numerator` is 1 in-class, 0 in-domain otherwise, `numerator_nodata` outside
    the domain; `domain` is 1/0 with no nodata. Uses ``ff = A x B`` with
    ``A = avg(numerator, nodata excluded) = sum(class) / n_in_domain`` and
    ``B = avg(domain) = n_in_domain / n_total``, so ``ff = sum(class) / n_total``;
    NaN where coverage is zero. Must be two separate `reproject()` calls: a
    multi-band `Resampling.average` call shares one validity mask across bands
    and corrupts `B` wherever `numerator` is nodata.
    """
    out_h, out_w = dst_shape
    dst_kwargs = dict(
        dst_transform=dst_transform, dst_crs=dst_crs,
        dst_nodata=np.nan, resampling=Resampling.average,
    )

    frac_a = np.full((out_h, out_w), np.nan, dtype="float32")
    reproject(
        source=numerator, destination=frac_a,
        src_transform=src_transform, src_crs=src_crs,
        src_nodata=numerator_nodata, **dst_kwargs,
    )

    frac_b = np.full((out_h, out_w), np.nan, dtype="float32")
    reproject(
        source=domain, destination=frac_b,
        src_transform=src_transform, src_crs=src_crs,
        src_nodata=None, **dst_kwargs,
    )

    return frac_a * frac_b


FLOOD_FRACTION_NODATA = -1.0


def write_flood_fraction(
    waterdepth_path: str | Path,
    population_path: str | Path,
    threshold_m: float,
    output_path: str | Path,
    block_size: int,
) -> None:
    """Write a chunk's flood fraction (0-1) on the population grid from its fine water depth.

    ff = flooded fine pixels (depth > `threshold_m`, m) / all fine pixels of the population cell
    (`average_pool_to_grid`); float32, nodata FLOOD_FRACTION_NODATA outside the depth's domain.
    A zero-byte `population_path` (chunk without population) gives a zero-byte output.
    """
    from merge import open_depth

    if Path(population_path).stat().st_size == 0:
        retry_transient_io(Path(output_path).touch)
        return

    with open_depth(waterdepth_path) as wd:
        src_transform, src_crs = wd.transform, wd.crs
        exceeded = np.empty((wd.height, wd.width), dtype="float32")  # 1/0 in the domain, nodata outside
        domain = np.empty((wd.height, wd.width), dtype="float32")  # 1/0, no nodata
        for row_off in range(0, wd.height, block_size):
            bh = min(block_size, wd.height - row_off)
            for col_off in range(0, wd.width, block_size):
                bw = min(block_size, wd.width - col_off)
                depth = wd.read(1, window=Window(col_off, row_off, bw, bh))
                valid = np.isfinite(depth) if wd.nodata is None else (depth != wd.nodata)
                # Valid-but-dry pixels must be 0, not nodata: average_pool_to_grid treats nodata
                # as outside the domain, which would drop dry pixels and inflate ff.
                exceeded[row_off:row_off + bh, col_off:col_off + bw] = np.where(
                    valid, np.where(depth > threshold_m, 1.0, 0.0), FLOOD_FRACTION_NODATA).astype("float32")
                domain[row_off:row_off + bh, col_off:col_off + bw] = np.where(valid, 1.0, 0.0).astype("float32")

    # Plain rasterio, not xarray: backend-plugin discovery costs ~4 s per process.
    with rasterio.open(population_path) as pop_src:
        out_h, out_w = pop_src.height, pop_src.width
        dst_transform, dst_crs = pop_src.transform, pop_src.crs
    frac = average_pool_to_grid(
        numerator=exceeded, domain=domain, src_transform=src_transform, src_crs=src_crs,
        dst_transform=dst_transform, dst_crs=dst_crs, dst_shape=(out_h, out_w),
        numerator_nodata=FLOOD_FRACTION_NODATA,
    )
    profile = {"driver": "GTiff", "crs": dst_crs, "transform": dst_transform, "width": out_w, "height": out_h,
               "count": 1, "dtype": "float32", "nodata": FLOOD_FRACTION_NODATA, "compress": "lzw"}
    with retry_transient_io(rasterio.open, output_path, "w", **profile) as dst:
        dst.write(np.where(np.isnan(frac), FLOOD_FRACTION_NODATA, frac).astype("float32"), 1)


def polygon_domain_mask(
    perimeter_gdf: gpd.GeoDataFrame, dst_transform: Affine, dst_crs, dst_shape: tuple[int, int],
) -> np.ndarray:
    """Rasterize study-area perimeter polygons into a boolean domain mask.

    Point-in-polygon (`all_touched=False`), no buffer: the official perimeter is the
    agency's study design. Callers must pre-filter `perimeter_gdf` to relevant zones.
    """
    if dst_crs is not None and perimeter_gdf.crs is not None and perimeter_gdf.crs != dst_crs:
        perimeter_gdf = perimeter_gdf.to_crs(dst_crs)
    geoms = [g for g in perimeter_gdf.geometry if g is not None and not g.is_empty]
    if not geoms:
        return np.zeros(dst_shape, dtype=bool)
    return rasterize(
        [(g, 1) for g in geoms], out_shape=dst_shape, transform=dst_transform,
        fill=0, dtype="uint8", all_touched=False,
    ).astype(bool)


GLOBAL_VERTICAL_DATUM = "XGM2019e"  # of every level and DEM unless a scenario sets `vertical_datum`
HYBRID_BRIDGE_DATUM = "GOCO06s"  # target of vertical_datum.HYBRID_GRID_BRIDGES
NATIVE_DATUM_TAG = "native"
VERTICAL_DATUM_TAG = "VERTICAL_DATUM"


def tag_vertical_datum(dem_path: str | Path, native_datum: str) -> None:
    """Record in a DEM the datum `native_datum`'s bridge leads to (or that it was kept in its own).

    Tags a copy and renames it over the DEM, so the DEM is replaced, not edited in place (the SFINCS
    calibration hardlinks it).
    """
    tag = {"native": NATIVE_DATUM_TAG, "egm2008": GLOBAL_VERTICAL_DATUM}.get(native_datum, HYBRID_BRIDGE_DATUM)
    dem_path = Path(dem_path)
    tmp_path = dem_path.with_name(f"{dem_path.name}.tmp{os.getpid()}")
    try:
        retry_transient_io(shutil.copyfile, dem_path, tmp_path)
        with retry_transient_io(rasterio.open, tmp_path, "r+") as dst:
            dst.update_tags(**{VERTICAL_DATUM_TAG: tag})
        retry_transient_io(os.replace, tmp_path, dem_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def check_vertical_datum(dem_path: str | Path, levels_datum: str) -> None:
    """Raise when a DEM's datum tag contradicts the water levels' `levels_datum` (config `vertical_datum`).

    Global levels need a DEM tagged with their datum: an untagged one is of an older geoid correction.
    Under a scenario's national datum an untagged DEM is not checked.
    """
    with retry_transient_io(rasterio.open, dem_path) as src:
        tag = src.tags().get(VERTICAL_DATUM_TAG)
    if levels_datum == GLOBAL_VERTICAL_DATUM:
        if tag != GLOBAL_VERTICAL_DATUM:
            raise ValueError(f"{dem_path} is in {tag or 'an untagged (older) datum'}, the water levels in {levels_datum} "
                             "(config vertical_datum): rerun the preprocessing (extract_dem)")
    elif tag not in (None, NATIVE_DATUM_TAG):
        raise ValueError(f"{dem_path} is in {tag}, the scenario's water levels in {levels_datum} (config vertical_datum)")
