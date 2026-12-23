"""Pool 30 m flood depths onto the ~1 km exposure grid: land, design depth and exposure fractions.

Population is spread evenly over the land pixels of its exposure cell, and a pixel belongs to the
cell holding its centre. Entry points: write_land_chunk, write_design_depth_chunk,
write_exposure_fractions; read_bands reads their exposure-grid rasters.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import rasterio
from affine import Affine
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

from config_utils import retry_transient_io
from lake_river_surface import LAKE_CODE, OCEAN_CODE, RIVER_CODE
from merge import WATERDEPTH_NODATA_INT16, is_cm_depth
from population_grid import cell_area_km2
from protection import GEOGUNIT_INVALID
from rasters import _atomic_raster_write

LAND_PIXELS = "land_pixels"
LAND_AREA_KM2 = "land_area_km2"
FLOODPLAIN = "floodplain"
FLOODED = "flooded"
_WATER_CODES = (OCEAN_CODE, LAKE_CODE, RIVER_CODE)


def defended_band(design: str) -> str:
    """Name the band of the land share where an event beats the defence designed at `design`."""
    return f"defended_{design}"


def outside_band(design: str) -> str:
    """Name the band of the land share an event floods outside the design floodplain at `design`."""
    return f"outside_{design}"


@dataclass(frozen=True)
class CellGrid:
    """The exposure grid: the population raster's transform, CRS and shape."""

    transform: Affine
    crs: rasterio.crs.CRS
    shape: tuple[int, int]

    @classmethod
    def of(cls, path: str | Path) -> "CellGrid":
        with retry_transient_io(rasterio.open, path) as src:
            return cls(src.transform, src.crs, (src.height, src.width))

    @property
    def size(self) -> int:
        return self.shape[0] * self.shape[1]

    def profile(self, count: int) -> dict:
        return {"driver": "GTiff", "crs": self.crs, "transform": self.transform, "width": self.shape[1],
                "height": self.shape[0], "count": count, "dtype": "float32", "compress": "zstd"}


def _windows(height: int, width: int, block_size: int) -> Iterator[Window]:
    for row_off in range(0, height, block_size):
        for col_off in range(0, width, block_size):
            yield Window(col_off, row_off, min(block_size, width - col_off), min(block_size, height - row_off))


def pixel_cells(transform: Affine, crs, window: Window, grid: CellGrid) -> np.ndarray:
    """Return the flat exposure-cell index of each pixel centre in `window`, -1 outside `grid`."""
    if transform.b or transform.d or grid.transform.b or grid.transform.d:
        raise ValueError("pixel_cells: rotated rasters are not supported")
    cols = window.col_off + np.arange(window.width) + 0.5
    rows = window.row_off + np.arange(window.height) + 0.5
    xs, ys = transform.c + cols * transform.a, transform.f + rows * transform.e
    if crs == grid.crs:
        xs, ys = np.broadcast_to(xs[None, :], (len(ys), len(xs))), np.broadcast_to(ys[:, None], (len(ys), len(xs)))
    else:
        xs, ys = Transformer.from_crs(crs, grid.crs, always_xy=True).transform(*np.meshgrid(xs, ys))
    col = np.floor((xs - grid.transform.c) / grid.transform.a).astype(np.int64)
    row = np.floor((ys - grid.transform.f) / grid.transform.e).astype(np.int64)
    inside = (col >= 0) & (col < grid.shape[1]) & (row >= 0) & (row < grid.shape[0])
    return np.where(inside, row * grid.shape[1] + col, -1)


def _count(cells: np.ndarray, selected: np.ndarray, n: int) -> np.ndarray:
    keep = selected & (cells >= 0)
    return np.bincount(cells[keep], minlength=n).astype(np.float64)


def _share(count: np.ndarray, land: np.ndarray) -> np.ndarray:
    return np.divide(count, land, out=np.zeros_like(count), where=land > 0)


def read_depth_cm(src, window: Window) -> np.ndarray:
    """Read water depth in whole centimetres (int32), 0 where it was not computed."""
    raw = src.read(1, window=window)
    if is_cm_depth(src):
        return np.where(raw == WATERDEPTH_NODATA_INT16, 0, raw).astype(np.int32)
    valid = np.isfinite(raw) if src.nodata is None else np.isfinite(raw) & (raw != src.nodata)
    return np.where(valid, np.rint(raw * 100.0), 0).astype(np.int32)


def _pixel_area_km2(transform: Affine, crs, window: Window) -> np.ndarray:
    if crs is not None and crs.is_geographic:
        tops = transform.f + (window.row_off + np.arange(window.height)) * transform.e
        rows = cell_area_km2(tops, tops + transform.e, abs(transform.a))
        return np.broadcast_to(rows[:, None], (window.height, window.width))
    return np.full((window.height, window.width), abs(transform.a * transform.e) / 1e6)


def _write_grid(path: str | Path, grid: CellGrid, bands: dict[str, np.ndarray]) -> None:
    def _write(dst):
        for i, (name, values) in enumerate(bands.items(), start=1):
            dst.write(values.reshape(grid.shape).astype("float32"), i)
            dst.set_band_description(i, name)
    _atomic_raster_write(path, grid.profile(len(bands)), _write)


def read_bands(path: str | Path) -> dict[str, np.ndarray]:
    """Read every band of an exposure-grid raster as float64, keyed by band description."""
    def _read():
        with rasterio.open(path) as src:
            return {name: src.read(i).astype("float64") for i, name in enumerate(src.descriptions, start=1)}
    return retry_transient_io(_read)


def _placeholders(population_path: str | Path, *outputs: str | Path) -> bool:
    # A chunk without population (zero-byte population raster) gets zero-byte outputs.
    if Path(population_path).stat().st_size:
        return False
    for path in outputs:
        retry_transient_io(Path(path).touch)
    return True


def write_land_chunk(
    reference_path: str | Path, mask_path: str | Path, population_path: str | Path,
    land_mask_path: str | Path, land_grid_path: str | Path, block_size: int,
) -> None:
    """Write the chunk's 30 m land mask (uint8 1/0) and its land pixels and land area per exposure cell.

    Land is every DeltaDTM mask pixel that is not ocean, lake or river, read nearest-neighbour onto
    the reference (merged depth) grid; mask code 255 (outside DeltaDTM coverage) counts as land.
    """
    if _placeholders(population_path, land_mask_path, land_grid_path):
        return
    grid = CellGrid.of(population_path)
    land_px = np.zeros(grid.size)
    land_km2 = np.zeros(grid.size)
    with retry_transient_io(rasterio.open, reference_path) as ref, retry_transient_io(rasterio.open, mask_path) as msk:
        profile = {"driver": "GTiff", "crs": ref.crs, "transform": ref.transform, "width": ref.width,
                   "height": ref.height, "count": 1, "dtype": "uint8", "compress": "zstd", "tiled": True,
                   "blockxsize": 512, "blockysize": 512}
        with WarpedVRT(msk, crs=ref.crs, transform=ref.transform, width=ref.width, height=ref.height,
                       resampling=Resampling.nearest) as mask:
            def _write(dst):
                for window in _windows(ref.height, ref.width, block_size):
                    land = ~np.isin(mask.read(1, window=window), _WATER_CODES)
                    dst.write(land.astype("uint8"), 1, window=window)
                    cells = pixel_cells(ref.transform, ref.crs, window, grid)
                    keep = land & (cells >= 0)
                    land_px[:] += np.bincount(cells[keep], minlength=grid.size)
                    area = _pixel_area_km2(ref.transform, ref.crs, window)
                    land_km2[:] += np.bincount(cells[keep], weights=area[keep], minlength=grid.size)
            _atomic_raster_write(land_mask_path, profile, _write)
    _write_grid(land_grid_path, grid, {LAND_PIXELS: land_px, LAND_AREA_KM2: land_km2})


def write_design_depth_chunk(
    depth_paths: dict[int, str | Path], geogunit_path: str | Path, land_mask_path: str | Path,
    population_path: str | Path, design_rp: dict[int, int], default_rp: int, threshold_cm: int,
    design_depth_path: str | Path, floodplain_path: str | Path, block_size: int,
) -> None:
    """Write the chunk's 30 m design depth: each pixel's depth in the run at its geogunit's design RP.

    `depth_paths`: merged depth (int16 cm) per modelled RP at the design SLR. `design_rp`: geogunit
    id -> design RP (`protection.design_return_periods`); pixels without a geogunit take
    `default_rp`. Also writes the design floodplain per exposure cell: the share of its land pixels
    deeper than `threshold_cm`.
    """
    if _placeholders(population_path, design_depth_path, floodplain_path):
        return
    grid = CellGrid.of(population_path)
    with retry_transient_io(rasterio.open, geogunit_path) as src:
        geo = src.read(1).ravel()
    rp_of_cell = np.full(grid.size + 1, default_rp, dtype=np.int64)  # last entry: pixels outside the grid
    known = (geo != GEOGUNIT_INVALID) & np.isin(geo, list(design_rp))
    rp_of_cell[:-1][known] = [design_rp[int(g)] for g in geo[known]]
    missing = sorted(set(np.unique(rp_of_cell).tolist()) - set(depth_paths))
    if missing:
        raise ValueError(f"write_design_depth_chunk: no merged depth for design RP(s) {missing}")

    land_px, floodplain = np.zeros(grid.size), np.zeros(grid.size)
    sources = {rp: retry_transient_io(rasterio.open, path) for rp, path in depth_paths.items()}
    with retry_transient_io(rasterio.open, land_mask_path) as land_src:
        try:
            first = next(iter(sources.values()))
            profile = {**first.profile, "dtype": "int16", "nodata": WATERDEPTH_NODATA_INT16, "count": 1,
                       "compress": "zstd", "tiled": True, "blockxsize": 512, "blockysize": 512}

            def _write(dst):
                for window in _windows(first.height, first.width, block_size):
                    cells = pixel_cells(first.transform, first.crs, window, grid)
                    pixel_rp = rp_of_cell[np.where(cells >= 0, cells, grid.size)]
                    design = np.zeros(cells.shape, dtype=np.int32)
                    for rp in np.unique(pixel_rp):
                        at_rp = pixel_rp == rp
                        design[at_rp] = read_depth_cm(sources[int(rp)], window)[at_rp]
                    dst.write(design.astype("int16"), 1, window=window)
                    land = land_src.read(1, window=window).astype(bool)
                    land_px[:] += _count(cells, land, grid.size)
                    floodplain[:] += _count(cells, land & (design > threshold_cm), grid.size)
            _atomic_raster_write(design_depth_path, profile, _write)
        finally:
            for src in sources.values():
                src.close()
    _write_grid(floodplain_path, grid, {FLOODPLAIN: _share(floodplain, land_px)})


def write_exposure_fractions(
    event_path: str | Path, design_depth_paths: dict[str, str | Path], land_mask_path: str | Path,
    population_path: str | Path, threshold_cm: int, output_path: str | Path, block_size: int,
) -> None:
    """Write the shares of each exposure cell's land pixels one event exposes.

    Bands: `flooded` (depth > `threshold_cm`), then per design SLR `defended_<SLR>` (depth >
    max(threshold, design depth): the defence fails) and `outside_<SLR>` (flooded where the design
    depth is at most the threshold: outside the design floodplain). Depths compare in whole
    centimetres, so an event exactly at the design depth is held.
    """
    if _placeholders(population_path, output_path):
        return
    grid = CellGrid.of(population_path)
    land_px, flooded = np.zeros(grid.size), np.zeros(grid.size)
    defended = {d: np.zeros(grid.size) for d in design_depth_paths}
    outside = {d: np.zeros(grid.size) for d in design_depth_paths}
    designs = {d: retry_transient_io(rasterio.open, p) for d, p in design_depth_paths.items()}
    try:
        with retry_transient_io(rasterio.open, event_path) as ev, retry_transient_io(rasterio.open, land_mask_path) as land_src:
            for window in _windows(ev.height, ev.width, block_size):
                cells = pixel_cells(ev.transform, ev.crs, window, grid)
                land = land_src.read(1, window=window).astype(bool)
                depth = read_depth_cm(ev, window)
                wet = land & (depth > threshold_cm)
                land_px += _count(cells, land, grid.size)
                flooded += _count(cells, wet, grid.size)
                for d, src in designs.items():
                    design = read_depth_cm(src, window)
                    defended[d] += _count(cells, wet & (depth > design), grid.size)
                    outside[d] += _count(cells, wet & (design <= threshold_cm), grid.size)
    finally:
        for src in designs.values():
            src.close()
    bands = {FLOODED: _share(flooded, land_px)}
    for d in design_depth_paths:
        bands[defended_band(d)] = _share(defended[d], land_px)
        bands[outside_band(d)] = _share(outside[d], land_px)
    _write_grid(output_path, grid, bands)
