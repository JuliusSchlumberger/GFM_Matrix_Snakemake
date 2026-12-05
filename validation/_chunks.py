"""Merged-chunk lookup and mosaic helpers shared by the validation scripts."""

import functools
import math
import sys
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.merge import merge as rasterio_merge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_utils import merged_waterlevel_names, path_ready, retry_transient_io, return_period_label  # noqa: E402
from merge import MERGED_NODATA_M, WATERDEPTH_NODATA_INT16, _cm_to_m, is_cm_depth  # noqa: E402
from output_paths import merged_waterdepth  # noqa: E402
from tiles import build_chunk_grid, chunk_id_from_corner, load_tile_grid  # noqa: E402


def _postprocess_chunk_id(x: float, y: float, chunk_size_deg: float) -> str:
    xi = int(math.floor(x / chunk_size_deg) * chunk_size_deg)
    yi = int(math.floor(y / chunk_size_deg) * chunk_size_deg)
    return chunk_id_from_corner(xi, yi)


def models_event(cfg: dict, rp: str, slr: str) -> bool:
    """Return whether the run of `cfg` models the ("RP100", "SLR_0") event."""
    bc = cfg["boundary_conditions"]
    return (rp in {return_period_label(r) for r in bc["return_periods"]}
            and slr in merged_waterlevel_names(bc, cfg["adaptation"]))


@functools.lru_cache(maxsize=None)
def _tile_grid_chunk_ids(tile_grid_path: str, chunk_size_deg: float) -> frozenset[str]:
    return frozenset(build_chunk_grid(load_tile_grid(tile_grid_path), chunk_size_deg)["chunk_id"])


def _chunks_overlapping_bbox(cfg: dict, bbox: list[float], rp: str, slr: str) -> list[Path]:
    """Return the merged water-depth chunks of one event over `bbox` in the run of `cfg`.

    The run merges exactly the chunks of its tile grid (tiles.build_chunk_grid, as the Snakefile);
    one of those without its merged file raises FileNotFoundError naming every missing file, so
    an unfinished merge never scores part of a region. An event the run does not model raises
    ValueError.
    """
    if not models_event(cfg, rp, slr):
        raise ValueError(f"{rp} {slr} is not modelled by this run (boundary_conditions.return_periods, "
                         f"waterlevel_names, adaptation.slr_intensities)")
    chunk_size_deg = float(cfg["postprocessing"]["chunk_size_deg"])
    expected = _tile_grid_chunk_ids(str(cfg["tile_grid"]["path"]), chunk_size_deg)
    minx, miny, maxx, maxy = bbox
    eps = 1e-9
    x0 = math.floor(minx / chunk_size_deg) * chunk_size_deg
    x1 = math.floor((maxx - eps) / chunk_size_deg) * chunk_size_deg
    y0 = math.floor(miny / chunk_size_deg) * chunk_size_deg
    y1 = math.floor((maxy - eps) / chunk_size_deg) * chunk_size_deg
    paths, missing = [], []
    x = x0
    while x <= x1 + eps:
        y = y0
        while y <= y1 + eps:
            chunk_id = _postprocess_chunk_id(x, y, chunk_size_deg)
            if chunk_id in expected:
                p = merged_waterdepth(cfg["postprocessing"]["merged_outputs"], chunk_id, rp, slr)
                (paths if path_ready(p) else missing).append(p)
            y += chunk_size_deg
        x += chunk_size_deg
    if missing:
        raise FileNotFoundError(f"{len(missing)} merged chunk(s) of {rp} {slr} over {bbox} are missing "
                                f"(rerun the merge): {', '.join(str(p) for p in missing)}")
    return paths


def _mosaic_read(chunk_paths: list[Path], bbox: list[float]) -> tuple[np.ndarray | None, Affine | None]:
    """Mosaic depth rasters over `bbox` in metres, nodata MERGED_NODATA_M (int16 cm decoded)."""
    if not chunk_paths:
        return None, None
    srcs = [retry_transient_io(rasterio.open, p) for p in chunk_paths]
    try:
        cm = {is_cm_depth(s) for s in srcs}
        if len(cm) > 1:
            raise ValueError(f"mixed int16-cm and float depth rasters: {chunk_paths}")
        nodata = WATERDEPTH_NODATA_INT16 if cm == {True} else MERGED_NODATA_M
        mosaic, out_transform = rasterio_merge(srcs, bounds=bbox, nodata=nodata)
    finally:
        for s in srcs:
            s.close()
    return (_cm_to_m(mosaic[0]) if cm == {True} else mosaic[0]), out_transform
