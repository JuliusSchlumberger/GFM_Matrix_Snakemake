"""WorldPop people per pixel on a finer grid; numpy/rasterio only, so hydromt-sfincs-dev imports it too."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window

# WGS84 ellipsoid: semi-major axis and flattening.
WGS84_A_KM = 6378.137
WGS84_F = 1 / 298.257223563
_WGS84_E2 = WGS84_F * (2 - WGS84_F)
_WGS84_E = np.sqrt(_WGS84_E2)


def _authalic_q(lat_deg):
    s = np.sin(np.radians(lat_deg))
    return s / (2 * (1 - _WGS84_E2 * s * s)) + np.arctanh(_WGS84_E * s) / (2 * _WGS84_E)


def cell_area_km2(lat_top, lat_bottom, dlon_deg: float):
    """Area (km2) of a lon/lat cell on the WGS84 ellipsoid; array latitudes give one area per cell.

    a^2 (1 - e^2) dlon |q(lat_top) - q(lat_bottom)| with q(phi) = sin phi / (2 (1 - e^2 sin^2 phi))
    + atanh(e sin phi) / (2 e): the ellipsoid's area element integrated between the two parallels,
    exact (the global 1-degree grid sums to the WGS84 area, 510,065,621.7 km2).
    """
    return (WGS84_A_KM ** 2 * (1 - _WGS84_E2) * np.radians(dlon_deg)
            * np.abs(_authalic_q(lat_top) - _authalic_q(lat_bottom)))


def population_per_pixel(pop_path: str | Path, shape: tuple, transform, crs,
                         open_raster: Callable = rasterio.open) -> tuple[np.ndarray, np.ndarray]:
    """Return (people per pixel, people per km2 of the pixel's population cell) on a finer grid.

    Each pixel takes count x pixel area / cell area of the population cell its centre lies in, so
    a fully covered cell sums to its count: production's equal share (rasters.average_pool_to_grid
    divides by all fine pixels of a cell). Pixel area from `transform` (metres or degrees at the
    pixel's latitude). NaN-free; zero outside settled cells. `open_raster` lets callers on a
    network share retry transient errors. A grid crossing the antimeridian reads both sides of
    the (then necessarily global) population raster, with longitudes continuing past 180.
    """
    h, w = shape
    bounds = transform_bounds(crs, "EPSG:4326", *rasterio.transform.array_bounds(h, w, transform), densify_pts=21)
    crosses_antimeridian = bounds[0] > bounds[2]
    src_crs = "+proj=longlat +datum=WGS84 +lon_wrap=180 +no_defs" if crosses_antimeridian else "EPSG:4326"
    with open_raster(pop_path) as src:
        pad = 2 * abs(src.transform.a)
        # Affine arithmetic, not windows.from_bounds: its GDAL transformer crashes hydromt-sfincs-dev on Windows.
        c0, r0 = ~src.transform * (bounds[0] - pad, bounds[3] + pad)
        c1, r1 = ~src.transform * (bounds[2] + pad, bounds[1] - pad)
        if crosses_antimeridian:
            if not np.isclose(src.width * abs(src.transform.a), 360.0):
                raise ValueError(f"population_per_pixel: grid crosses the antimeridian but {pop_path} is not global")
            c1 += src.width
        win = Window(c0, r0, c1 - c0, r1 - r0).round_offsets().round_lengths()
        if crosses_antimeridian:
            east = Window(win.col_off, win.row_off, src.width - win.col_off, win.height)
            west = Window(0, win.row_off, win.col_off + win.width - src.width, win.height)
            count = np.hstack([src.read(1, window=part, boundless=True, fill_value=0) for part in (east, west)])
            count = count.astype(np.float64)
        else:
            count = src.read(1, window=win, boundless=True, fill_value=0).astype(np.float64)
        nodata = src.nodata
        wtr = src.window_transform(win)
    count[(count == nodata) | ~np.isfinite(count) | (count < 0)] = 0.0
    lat_top = wtr.f + wtr.e * np.arange(count.shape[0])
    area = cell_area_km2(lat_top, lat_top + wtr.e, abs(wtr.a))[:, None] * np.ones(count.shape[1])
    density = np.divide(count, area, out=np.zeros_like(count), where=area > 0)
    out_density = np.zeros(shape, dtype=np.float64)
    reproject(density, out_density, src_transform=wtr, src_crs=src_crs, dst_transform=transform, dst_crs=crs,
              resampling=Resampling.nearest)
    if rasterio.crs.CRS.from_user_input(crs).is_geographic:
        lat = transform.f + transform.e * (np.arange(h) + 0.5)
        pixel_km2 = cell_area_km2(lat - transform.e / 2, lat + transform.e / 2, abs(transform.a))[:, None]
    else:
        pixel_km2 = abs(transform.a * transform.e - transform.b * transform.d) / 1e6
    return out_density * pixel_km2, out_density
