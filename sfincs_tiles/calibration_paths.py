"""Output names and waterdepth decoder of the SFINCS calibration (both envs).

Imports only numpy/rasterio (lazily) so gfm and hydromt-sfincs-dev can share it.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RETURN_PERIOD = "RP100"
WATERLEVEL_NAME = "SLR_0"
# A calibration tile's inputs/, copied from model_outputs (run_final_tile.sh).
TILE_INPUT_FILES = ("tile_geometry.gpkg", "model_bbox.json", "dem.tif", "mask.tif", "friction.tif",
                    f"boundaries_{RETURN_PERIOD}_{WATERLEVEL_NAME}.gpkg")
# Sweep grids of the calibration group: land-cover friction_scale_factor (per metre, x the
# subgrid cell size) and uniform attenuation (m/km).
FRICTION_SCALE_FACTORS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8)
UNIFORM_RATES_M_PER_KM = (0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.3, 0.45)
RUNS_NAME = "model_runs.json"  # per tile: run key -> variant, parameter, solver diagnostics
SELECTION_NAME = "variant_selection.json"  # per base dir: the calibrated run of each variant
PER_TILE_NAME = "variant_runs_per_tile.csv"  # per base dir: every run's scores on every tile
# per re-solve dir (compute_round_cap_effect.py)
ROUND_CAP_EFFECT_NAME = "round_cap_effect.csv"
POOLED_ROUND_CAP_EFFECT_NAME = "pooled_round_cap_effect.csv"
ROUND_CAP_AT_CAP_NAME = "round_cap_at_cap.csv"  # solver table of the solves repeated at the calibration's cap
AT_CAP_DIR_NAME = "outputs_at_cap"  # per tile: the runs repeated at the calibration's cap
# per tile, beside calibration_result.json: "<run key>__<area|pop>" -> flood_agreement.depth_diff_hists
# Peak bytes per subgrid cell of one eikonal solve + volume cap in a worker (inputs included), and
# of the parent's inputs: one-pass solves measured 71-80 and ~15 B/cell (tiles of 20 and 66 Mcells);
# scoring a tile (compute_calibration_result) peaks at ~55 B/cell.
SOLVE_BYTES_PER_CELL = 100
INPUT_BYTES_PER_CELL = 20
DEPTH_ACCURACY_NAME = "calibration_depth_accuracy.npz"
# per tile: "<run key>__<area|pop>" -> flood_agreement.depth_given_model_hists
DEPTH_GIVEN_MODEL_NAME = "calibration_depth_given_model.npz"
_RUN_SUFFIX = f"_waterdepth_{RETURN_PERIOD}_{WATERLEVEL_NAME}.tif"


def shard(items: list, spec: str | None) -> list:
    """Return shard "K/N" of `items` (every N-th item from the K-th, K = 0..N-1); all for None."""
    if spec is None:
        return list(items)
    k, n = (int(v) for v in spec.split("/"))
    if not 0 <= k < n:
        raise ValueError(f"shard {spec!r}: need 0 <= K < N")
    return list(items)[k::n]


def shard_marker(out_dir: Path, spec: str) -> Path:
    """Return the file a finished dedup shard "K/N" leaves in `out_dir`."""
    k, n = spec.split("/")
    return out_dir / f"dedup_shard_{k}of{n}.ok"


def threaded_map(fn: Callable, items: Iterable, workers: int = 8, window: int = 32) -> Iterator:
    """Yield fn(item) in input order, `workers` at a time, at most `window` results held.

    For per-tile reads from a network share, where latency, not CPU, sets the pace.
    """
    with ThreadPoolExecutor(workers) as ex:
        pending: deque = deque()
        for item in items:
            pending.append(ex.submit(fn, item))
            if len(pending) >= window:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def run_path(out_dir: Path, key: str) -> Path:
    """Return the waterdepth raster path of run `key` (flood_variants.run_key)."""
    return out_dir / f"{key}{_RUN_SUFFIX}"


WATERDEPTH_SCALE = 100.0  # waterdepth rasters are int16 cm
WATERDEPTH_NODATA_INT16 = 32767


# Twin of src/rasters.py's decode_waterdepth_cm: hydromt-sfincs-dev can't import src/
# (src/config_utils needs hydromt 0.9). Pinned by tests/metric_parity_validation/validate_sfincs_src_parity.py.
def decode_waterdepth_cm(path: Path):
    """Decode an int16-cm waterdepth raster to float32 metres, NaN at nodata.

    Only nodata cells become NaN; a stored 0 cm (dry, or below 1 cm) stays 0.0. So NaN
    does not mean "dry": callers test wetness as ``np.isfinite(d) & (d > threshold)``.
    Returns ``(depth_m, transform, crs, shape)``.
    """
    import numpy as np
    import rasterio

    with rasterio.open(path) as src:
        raw = src.read(1)
        nodata = src.nodata if src.nodata is not None else WATERDEPTH_NODATA_INT16
        transform, crs, shape = src.transform, src.crs, src.shape
    depth_m = raw.astype(np.float32) / WATERDEPTH_SCALE
    depth_m[raw == nodata] = np.nan
    return depth_m, transform, crs, shape
