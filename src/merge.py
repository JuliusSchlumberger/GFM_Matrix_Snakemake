"""Merge per-tile flood depth rasters into spatial-chunk rasters.

`merge_tile_rasters_chunk` assumes every tile natively shares one EPSG:4326 pixel
grid with the chunk grid itself (chunk_bounds are always EPSG:4326 -
build_chunk_grid), so merging is whole-pixel offsetting, no resampling - true of
every deltadtm-sourced tile. A local-input source in its own projected native CRS
(e.g. England's EPSG:27700 LIDAR) instead uses `merge_native_chunk`, scored
against a national benchmark directly in that native CRS (docs/findings/local_input_validation.md) rather than
reprojecting the merged raster onto the global grid. EIKONAL_NODATA marks cells
the eikonal model did not compute; 0.0 means computed, not flooded. Merged depth is
written as int16 centimetres; read it with `open_depth`.
"""

from __future__ import annotations

import os
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from affine import Affine
from rasterio.crs import CRS

from config_utils import retry_transient_io
from rasterio.windows import Window

EIKONAL_NODATA = np.finfo(np.float32).max

# Per-tile rasters hold int16 centimetres (rasters.encode_waterdepth_cm); readers decode them to
# float32 m + EIKONAL_NODATA (decode_waterdepth_array), the merge compares the centimetres. int16
# max is the "not computed" sentinel. Single definition: rasters imports these.
WATERDEPTH_NODATA_INT16 = np.iinfo(np.int16).max
WATERDEPTH_SCALE = 100  # cm per metre


def decode_waterdepth_array(raw: np.ndarray) -> np.ndarray:
    """Decode an int16-centimetre waterdepth array to float32 metres.

    ``WATERDEPTH_NODATA_INT16`` cells become ``EIKONAL_NODATA``.
    """
    patch = raw.astype(np.float32) / WATERDEPTH_SCALE
    patch[raw == WATERDEPTH_NODATA_INT16] = EIKONAL_NODATA
    return patch


# Merged depth is stored like the per-tile rasters (int16 cm, WATERDEPTH_NODATA_INT16), with a
# 0.01 band scale for GIS. DepthRaster reads it as float32 metres with this nodata, the value
# float32 merged rasters written before carry, so readers handle both alike.
MERGED_NODATA_M = -9999.0
PROVENANCE_DTYPE = "int16"


def is_cm_depth(src: rasterio.DatasetReader) -> bool:
    """Return whether `src` stores water depth as int16 centimetres."""
    return src.dtypes[0] == "int16" and src.nodata == WATERDEPTH_NODATA_INT16


def _cm_to_m(raw: np.ndarray) -> np.ndarray:
    depth = raw.astype(np.float32) / np.float32(WATERDEPTH_SCALE)
    depth[raw == WATERDEPTH_NODATA_INT16] = MERGED_NODATA_M
    return depth


class DepthRaster:
    """A water-depth raster opened read-only; `read` returns float32 metres.

    An int16-centimetre file decodes, its sentinel becoming `MERGED_NODATA_M` (also its
    `nodata`, `dtypes` and `profile`); any other file passes through unchanged. Average
    resampling on read is exact either way (a mean of centimetres / 100).
    """

    def __init__(self, path: str | Path, **kwargs):
        self._src = rasterio.open(path, **kwargs)
        self._cm = is_cm_depth(self._src)

    def __getattr__(self, name: str):
        return getattr(self._src, name)

    def __enter__(self) -> "DepthRaster":
        return self

    def __exit__(self, *exc) -> None:
        self._src.close()

    def close(self) -> None:
        self._src.close()

    @property
    def nodata(self):
        return MERGED_NODATA_M if self._cm else self._src.nodata

    @property
    def dtypes(self):
        return ("float32",) * self._src.count if self._cm else self._src.dtypes

    @property
    def profile(self):
        profile = self._src.profile
        return {**profile, "dtype": "float32", "nodata": MERGED_NODATA_M} if self._cm else profile

    def read(self, *args, **kwargs):
        if not self._cm:
            return self._src.read(*args, **kwargs)
        if kwargs.get("fill_value") == MERGED_NODATA_M:
            kwargs["fill_value"] = WATERDEPTH_NODATA_INT16
        raw = self._src.read(*args, **kwargs)
        if np.ma.isMaskedArray(raw):
            return np.ma.MaskedArray(_cm_to_m(raw.data), mask=raw.mask)
        return _cm_to_m(raw)


def open_depth(path: str | Path, **kwargs) -> DepthRaster:
    """Open a water-depth raster for reading in metres (see `DepthRaster`)."""
    return retry_transient_io(DepthRaster, path, **kwargs)


def _read_waterdepth_patch_cm(src: rasterio.DatasetReader, window: Window) -> np.ndarray:
    return src.read(1, window=window, boundless=True, fill_value=WATERDEPTH_NODATA_INT16)


@dataclass
class _TileMeta:
    # src stays open across block reads so GDAL reuses its cache; caller closes it.
    src: rasterio.DatasetReader
    path: str
    row_off: int    # output-grid offsets/size of the tile-chunk intersection
    col_off: int
    n_rows: int
    n_cols: int
    src_r0: int     # same intersection's origin inside the source tile
    src_c0: int


def _make_chunk_transform(
    chunk_bounds: tuple[float, float, float, float],
    ref_transform: Affine,
) -> tuple[Affine, int, int]:
    px = ref_transform.a
    py = -ref_transform.e
    ox, oy = ref_transform.c, ref_transform.f
    minx, miny, maxx, maxy = chunk_bounds
    c0 = round((minx - ox) / px)
    r0 = round((oy - maxy) / py)
    c1 = round((maxx - ox) / px)
    r1 = round((oy - miny) / py)
    out_transform = Affine(px, 0.0, ox + c0 * px, 0.0, -py, oy - r0 * py)
    return out_transform, c1 - c0, r1 - r0


def _open_overlapping_tiles(
    tile_rasters: list[str | Path],
    out_transform: Affine,
    out_w: int,
    out_h: int,
) -> list[_TileMeta]:
    px = out_transform.a
    py = -out_transform.e
    ox, oy = out_transform.c, out_transform.f
    chunk_minx = ox
    chunk_maxy = oy
    chunk_maxx = ox + out_w * px
    chunk_miny = oy - out_h * py

    metas: list[_TileMeta] = []
    for path in tile_rasters:
        src = retry_transient_io(rasterio.open, path)
        ix0 = max(chunk_minx, src.bounds.left)
        ix1 = min(chunk_maxx, src.bounds.right)
        iy0 = max(chunk_miny, src.bounds.bottom)
        iy1 = min(chunk_maxy, src.bounds.top)
        if ix0 >= ix1 or iy0 >= iy1:
            src.close()
            continue
        row_off = max(0, round((chunk_maxy - iy1) / py))
        col_off = max(0, round((ix0 - chunk_minx) / px))
        n_rows = max(1, round((iy1 - iy0) / py))
        n_cols = max(1, round((ix1 - ix0) / px))
        src_r0 = max(0, round((src.bounds.top - iy1) / py))
        src_c0 = max(0, round((ix0 - src.bounds.left) / px))
        metas.append(_TileMeta(
            src=src,
            path=str(path),
            row_off=row_off,
            col_off=col_off,
            n_rows=n_rows,
            n_cols=n_cols,
            src_r0=src_r0,
            src_c0=src_c0,
        ))
    return metas


PROVENANCE_NODATA = -1  # no tile covers this cell


def _tile_id_from_path(path: str) -> int:
    # Relies on the model_outputs/{tile_id}/results/... path convention.
    return int(Path(path).parents[1].name)


_EPSG_4326 = CRS.from_epsg(4326)


def merge_tile_rasters_chunk(
    tile_rasters: list[str | Path],
    chunk_bounds: tuple[float, float, float, float],
    waterdepth_output_path: str | Path,
    provenance_output_path: str | Path | None,
    block_size: int,
    raster_config: dict[str, Any],
) -> None:
    """Merge per-tile water depths (m) in one chunk by per-cell maximum.

    Max-combine lets one tile recover another's under-resolution but cannot
    correct over-estimation, so a station wrongly assigned across a thin land
    barrier poisons the mosaic; flood_model.py's native-resolution
    ocean-connectivity check is therefore sole authority on boundary assignment.

    Unless `provenance_output_path` is None, also writes an int16 provenance raster (winning
    tile_id, PROVENANCE_NODATA where uncovered). ``chunk_bounds`` is (minx, miny, maxx, maxy) in EPSG:4326
    (build_chunk_grid's own convention - every chunk_id names a 4326 cell) - every
    tile must already natively share EPSG:4326 (true of every deltadtm-sourced
    tile). A tile in a different, projected native CRS (checked from the data
    itself, not configured - e.g. a local-input DEM source such as England's
    EPSG:27700 LIDAR) raises rather than silently producing a degenerate output:
    reprojecting a merged flood-depth raster this large onto the global chunk
    grid is expensive and unnecessary when the comparison it feeds (a national
    benchmark, itself a vector) can instead be scored directly in the tiles' own
    native CRS - see `merge_native_chunk` and docs/findings/local_input_validation.md.
    """
    if not tile_rasters:
        raise ValueError("tile_rasters must not be empty")

    native_crss = set()
    for path in tile_rasters:
        with retry_transient_io(rasterio.open, path) as src:
            native_crss.add(src.crs)
    if native_crss != {_EPSG_4326}:
        raise ValueError(
            f"merge_tile_rasters_chunk: tile(s) not natively EPSG:4326 ({native_crss}) - "
            f"this chunk-grid merge assumes every tile already shares one EPSG:4326 pixel "
            f"grid (build_chunk_grid). Use merge_native_chunk for a local-input "
            f"source in its own projected CRS instead."
        )

    _merge_tiles_in_native_grid(
        tile_rasters, chunk_bounds, waterdepth_output_path, provenance_output_path,
        block_size, raster_config,
    )


def native_tile_bounds(tile_rasters: list[str | Path]) -> dict[Path, tuple[float, float, float, float]]:
    """Return each tile raster's bounds in its native CRS; raise unless all share one CRS."""
    if not tile_rasters:
        raise ValueError("tile_rasters must not be empty")
    bounds, crss = {}, set()
    for path in tile_rasters:
        with retry_transient_io(rasterio.open, path) as src:
            crss.add(src.crs)
            bounds[Path(path)] = tuple(src.bounds)
    if len(crss) > 1:
        raise ValueError(f"native_tile_bounds: tiles span several native CRSs ({crss}), expected one")
    return bounds


def native_chunk_plan(
    tile_bounds: dict[Path, tuple[float, float, float, float]], chunk_m: float,
    ref_transform: Affine | None = None,
) -> dict[str, tuple[tuple[float, float, float, float], list[Path]]]:
    """Group tiles into square chunks of `chunk_m` (native CRS units), aligned to multiples of it.

    Returns {chunk_id: (bounds, tiles)} sorted by chunk_id. A tile goes to every chunk it
    intersects; a chunk's bounds are its square clipped to the union of its tiles, so chunks
    never overlap and no empty area is written. Chunk ids are "x<i>_y<j>", the square's
    lower-left corner in units of `chunk_m`. With `ref_transform` (the tiles' shared pixel
    grid) the square's sides snap to the nearest pixel edge, and a chunk left without a whole
    pixel is dropped: its sliver lies inside the neighbouring chunk's pixels.
    """
    if chunk_m <= 0:
        raise ValueError(f"chunk_m must be positive, got {chunk_m}")
    members: dict[tuple[int, int], list[Path]] = {}
    for path in sorted(tile_bounds):
        minx, miny, maxx, maxy = tile_bounds[path]
        for i in range(int(np.floor(minx / chunk_m)), int(np.ceil(maxx / chunk_m))):
            for j in range(int(np.floor(miny / chunk_m)), int(np.ceil(maxy / chunk_m))):
                members.setdefault((i, j), []).append(path)
    plan = {}
    for (i, j), paths in sorted(members.items()):
        ux0, uy0, ux1, uy1 = _union_bounds_of([tile_bounds[p] for p in paths])
        sx0, sy0, sx1, sy1 = i * chunk_m, j * chunk_m, (i + 1) * chunk_m, (j + 1) * chunk_m
        if ref_transform is not None:
            sx0, sx1 = (_snap(v, ref_transform.c, ref_transform.a) for v in (sx0, sx1))
            sy0, sy1 = (_snap(v, ref_transform.f, ref_transform.e) for v in (sy0, sy1))
        bounds = (max(sx0, ux0), max(sy0, uy0), min(sx1, ux1), min(sy1, uy1))
        if bounds[0] < bounds[2] and bounds[1] < bounds[3]:
            plan[f"x{i}_y{j}"] = (bounds, paths)
    return plan


def merge_native_chunk(
    tile_rasters: list[str | Path],
    chunk_bounds: tuple[float, float, float, float],
    waterdepth_output_path: str | Path,
    provenance_output_path: str | Path | None,
    block_size: int,
    raster_config: dict[str, Any],
) -> None:
    """Merge per-tile water depths (m) by per-cell maximum over one native-CRS chunk.

    For local-input tiles sharing one projected CRS (e.g. England's EPSG:27700 LIDAR), at
    their full native resolution, never reprojected: a national benchmark (a vector) is
    reprojected into the native CRS for scoring instead, which is far cheaper (docs/findings/local_input_validation.md).
    `chunk_bounds` come from `native_chunk_plan`.
    """
    _merge_tiles_in_native_grid(
        tile_rasters, chunk_bounds, waterdepth_output_path, provenance_output_path,
        block_size, raster_config,
    )


def _snap(value: float, origin: float, step: float) -> float:
    return origin + round((value - origin) / step) * step


def _union_bounds_of(bounds: list[tuple[float, float, float, float]]) -> tuple[float, float, float, float]:
    return (min(b[0] for b in bounds), min(b[1] for b in bounds),
            max(b[2] for b in bounds), max(b[3] for b in bounds))


def _merge_tiles_in_native_grid(
    tile_rasters: list[str | Path],
    chunk_bounds: tuple[float, float, float, float],
    waterdepth_output_path: str | Path,
    provenance_output_path: str | Path | None,
    block_size: int,
    raster_config: dict[str, Any],
) -> None:
    """Merge per-tile water depths (m) by per-cell maximum, on the tiles' own shared grid.

    `chunk_bounds` must be in the SAME CRS/grid the tiles themselves already share
    (whole-pixel offsets only, no resampling) - the EPSG:4326 chunk grid for every
    deltadtm-sourced tile, or a native-CRS bounding envelope for a foreign-CRS one
    (merge_tile_rasters_chunk's dispatch). Depth is written as int16 cm (WATERDEPTH_NODATA_INT16
    where uncovered, band scale 0.01 for GIS), and, unless `provenance_output_path` is None, an
    int16 provenance raster (winning tile_id, PROVENANCE_NODATA where uncovered). The maximum is
    taken on the tiles' int16 centimetres; ties keep the first tile. Peak memory ~
    block_size**2 x tiles_per_block. Outputs are written to temp files and
    os.replace-d so a killed job cannot leave a truncated file that Snakemake
    treats as complete.
    """
    with retry_transient_io(rasterio.open, tile_rasters[0]) as ref:
        ref_transform = ref.transform
        crs = ref.crs

    out_transform, out_w, out_h = _make_chunk_transform(chunk_bounds, ref_transform)
    tile_metas = _open_overlapping_tiles(tile_rasters, out_transform, out_w, out_h)
    tile_ids = {tm.path: _tile_id_from_path(tm.path) for tm in tile_metas}

    common = {
        "crs": crs,
        "transform": out_transform,
        "width": out_w,
        "height": out_h,
        "count": 1,
        "driver": raster_config["driver"],
        "compress": raster_config["compression"],
        "tiled": True,
        "bigtiff": "YES",
    }
    if max(tile_ids.values(), default=0) > np.iinfo(PROVENANCE_DTYPE).max:
        raise ValueError(f"tile_id {max(tile_ids.values())} does not fit the {PROVENANCE_DTYPE} provenance raster")
    wd_profile = {
        **common,
        "dtype": "int16",
        "nodata": WATERDEPTH_NODATA_INT16,
        "predictor": 2,
    }
    prov_profile = {
        **common,
        "dtype": PROVENANCE_DTYPE,
        "nodata": PROVENANCE_NODATA,
        "predictor": 2,
    }

    # Inline temp+rename (not rasters._atomic_raster_write): two files share one block loop.
    wd_tmp = Path(waterdepth_output_path).with_name(f"{Path(waterdepth_output_path).name}.tmp{os.getpid()}")
    prov_tmp = (None if provenance_output_path is None else
                Path(provenance_output_path).with_name(f"{Path(provenance_output_path).name}.tmp{os.getpid()}"))
    try:
        with ExitStack() as stack:
            wd_dst = stack.enter_context(retry_transient_io(rasterio.open, wd_tmp, "w", **wd_profile))
            prov_dst = (None if prov_tmp is None else
                        stack.enter_context(retry_transient_io(rasterio.open, prov_tmp, "w", **prov_profile)))
            wd_dst.scales, wd_dst.units = (1.0 / WATERDEPTH_SCALE,), ("m",)
            for row_off in range(0, out_h, block_size):
                block_h = min(block_size, out_h - row_off)
                for col_off in range(0, out_w, block_size):
                    block_w = min(block_size, out_w - col_off)

                    # Below every real depth (>= 0 cm); cells no tile covers keep it.
                    best_cm = np.full((block_h, block_w), np.iinfo(np.int16).min, dtype=np.int16)
                    best_tile_id = np.full((block_h, block_w), PROVENANCE_NODATA, dtype=PROVENANCE_DTYPE)

                    for tm in tile_metas:
                        out_r0 = max(row_off, tm.row_off)
                        out_r1 = min(row_off + block_h, tm.row_off + tm.n_rows)
                        out_c0 = max(col_off, tm.col_off)
                        out_c1 = min(col_off + block_w, tm.col_off + tm.n_cols)
                        if out_r0 >= out_r1 or out_c0 >= out_c1:
                            continue
                        s_r0 = tm.src_r0 + (out_r0 - tm.row_off)
                        s_c0 = tm.src_c0 + (out_c0 - tm.col_off)
                        win = Window(s_c0, s_r0, out_c1 - out_c0, out_r1 - out_r0)
                        patch = _read_waterdepth_patch_cm(tm.src, win)

                        br0, br1 = out_r0 - row_off, out_r1 - row_off
                        bc0, bc1 = out_c0 - col_off, out_c1 - col_off
                        sub_best = best_cm[br0:br1, bc0:bc1]
                        sub_id = best_tile_id[br0:br1, bc0:bc1]
                        wins = (patch != WATERDEPTH_NODATA_INT16) & (patch > sub_best)
                        sub_best[wins] = patch[wins]
                        sub_id[wins] = tile_ids[tm.path]

                    covered = best_tile_id != PROVENANCE_NODATA
                    merged = np.where(covered, best_cm, np.int16(WATERDEPTH_NODATA_INT16))
                    window = Window(col_off, row_off, block_w, block_h)
                    wd_dst.write(merged.astype("int16"), 1, window=window)
                    if prov_dst is not None:
                        prov_dst.write(best_tile_id, 1, window=window)
        retry_transient_io(os.replace, wd_tmp, waterdepth_output_path)
        if prov_tmp is not None:
            retry_transient_io(os.replace, prov_tmp, provenance_output_path)
    except BaseException:
        wd_tmp.unlink(missing_ok=True)
        if prov_tmp is not None:
            prov_tmp.unlink(missing_ok=True)
        raise
    finally:
        for tm in tile_metas:
            tm.src.close()
