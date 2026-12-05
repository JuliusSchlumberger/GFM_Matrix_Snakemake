"""The tile's native land/ocean mask on a SFINCS (sub)grid, and the eikonal coastline on it."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retry_io import retry_transient_io  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from flood_model import open_sea_mask  # noqa: E402
from lake_river_surface import lake_river_cells  # noqa: E402

_STRUCTURE_8 = np.ones((3, 3), dtype=bool)
# DeltaDTM mask codes of a tile's mask.tif; = src/lake_river_surface's (validate_sfincs_src_parity.py).
LAND_CODE, OCEAN_CODE, LAKE_CODE, RIVER_CODE = 0, 1, 2, 3
NODATA_CODE = 4  # subgrid cells the native lon/lat mask.tif does not cover


def native_mask_on_grid(native_mask_path: Path, transform, crs, shape: tuple[int, int]) -> np.ndarray:
    """Reproject the native lon/lat mask.tif (nearest) onto a UTM grid, int8 codes.

    The UTM rectangle overshoots the lon/lat mask at the corners (meridian convergence); those
    cells and any non-mask code get NODATA_CODE.
    """
    with retry_transient_io(rasterio.open, native_mask_path) as src:
        mask_f = np.empty(shape, dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1), destination=mask_f,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=transform, dst_crs=crs,
            resampling=Resampling.nearest,
        )
    valid_code = np.isin(mask_f, [LAND_CODE, OCEAN_CODE, LAKE_CODE, RIVER_CODE])
    return np.where(valid_code, mask_f, np.float32(NODATA_CODE)).astype(np.int8)


def domain_edge(mask: np.ndarray) -> np.ndarray:
    """Mark the domain edge of a rotated grid: the array edge and the cells next to NODATA_CODE.

    The NODATA_CODE corners lie outside the lon/lat tile, so the tile edge runs along them.
    """
    edge = np.zeros(mask.shape, dtype=bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    return edge | ndimage.binary_dilation(mask == NODATA_CODE, structure=_STRUCTURE_8)


def open_sea(mask: np.ndarray, ocean_code: int = OCEAN_CODE) -> np.ndarray:
    """Mark the ocean bodies reaching the domain edge (`domain_edge`)."""
    return open_sea_mask(mask, ocean_code, seeds=domain_edge(mask))


def subgrid_coastline_mask(mask: np.ndarray, ocean_code: int, sea: np.ndarray | None = None) -> np.ndarray:
    """Mark coastline cells on the rotated subgrid, as flood_model.coastline_mask does.

    Ocean within 1 px of land, lake or river in `sea`, the open sea (default `open_sea`).
    """
    shore = (mask == LAND_CODE) | lake_river_cells(mask)
    sea = open_sea(mask, ocean_code) if sea is None else sea
    return ndimage.binary_dilation(shore, structure=_STRUCTURE_8) & sea
