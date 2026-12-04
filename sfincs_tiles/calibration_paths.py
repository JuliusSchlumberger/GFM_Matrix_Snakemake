"""Layout, file names and shared readers of the SFINCS calibration (both envs).

Imports numpy, pandas, geopandas and rasterio lazily so gfm and hydromt-sfincs-dev can share it.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

BASE_DIR_NAME = "sfincs_comparison"  # the calibration under paths.root; tile folders directly inside
# Non-tile entries of the base dir. tile_ids.txt and resolved_config.yml stay at its top level.
JOBS_DIR = "_jobs/tiles"  # HPC job scripts (tile and post jobs), tile lists and logs
ANALYSIS_DIR = "_analysis"  # tile selection, run tables, variant_selection.json, drivers, exposure_depth/
ARCHIVE_DIR = "_archive"  # earlier sweeps' tables, one folder per --archive suffix
FIGURES_DIR = "sfincs_runs"  # under paths.figures_root: one folder of figures per base dir
RETURN_PERIOD = "RP100"
WATERLEVEL_NAME = "SLR_0"
# SFINCS grid: 120 m main cells of 4 x 4 subgrid pixels at 30 m (DeltaDTM's resolution), the grid the
# flood models run on; build_sfincs_tile.py's defaults.
MAIN_RES_M = 120.0
SUBGRID_NR_PIXELS = 4
BOUNDARIES_FILENAME = "boundaries.gpkg"  # = src/boundaries.BOUNDARIES_FILENAME
WATERLEVEL_NODATA_INT16 = -32768  # = src/rasters.WATERLEVEL_NODATA_INT16
HYDROGRAPHS_NAME = "corrected_hydrographs.npz"  # per tile: elapsed_hr + one series (m) per forcing point
# Full sweep grids of the calibration, 0.05-1.0 in steps of 0.05: land-cover friction_scale_factor
# (per metre, x the subgrid cell size) and uniform attenuation (m/km), the latter up to the published
# maxima (Vafeidis et al. 2019: up to 1.0 m/km, urban; Kasmalkar et al. 2023: 0.05-1.0 m/km).
FRICTION_SCALE_FACTORS = tuple(round(0.05 * i, 2) for i in range(1, 21))
UNIFORM_RATES_M_PER_KM = tuple(round(0.05 * i, 2) for i in range(1, 21))
SWEEP_CONFIG_KEY = "calibration_sweep"  # resolved_config.yml: the part of the grids a calibration runs and scores
RUNS_NAME = "model_runs.json"  # per tile: run key -> variant, parameter, solver diagnostics
SELECTION_NAME = "variant_selection.json"  # per base dir: the calibrated run of each variant
PER_TILE_NAME = "variant_runs_per_tile.csv"  # per base dir: every run's scores on every tile
# per base dir: each variant pooled at its selected run, and at its best run per tile
POOLED_GLOBAL_NAME = "variant_pooled_global_value.csv"
POOLED_BEST_NAME = "variant_pooled_best_per_tile.csv"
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


def selection_path(root: str | Path, base_dir_name: str = BASE_DIR_NAME) -> Path:
    """Return the calibration's variant_selection.json under paths.root."""
    return Path(root) / base_dir_name / ANALYSIS_DIR / SELECTION_NAME


def run_path(out_dir: Path, key: str) -> Path:
    """Return the waterdepth raster path of run `key` (flood_variants.run_key)."""
    return out_dir / f"{key}{_RUN_SUFFIX}"


WATERDEPTH_SCALE = 100.0  # waterdepth rasters are int16 cm
WATERDEPTH_NODATA_INT16 = 32767


# Twin of src/boundaries.py's read_scenario_boundaries for RP100_SLR_0: hydromt-sfincs-dev can't
# import src/boundaries. Pinned by tests/metric_parity_validation/validate_sfincs_src_parity.py.
def read_calibration_boundaries(path: Path):
    """Read the RP100_SLR_0 stations of a tile's boundaries.gpkg: int16 cm in a SLR_0 column.

    Rows with a level only, in file order; the other scenarios' columns are dropped.
    """
    import geopandas as gpd
    import numpy as np

    from retry_io import retry_transient_io

    stations = retry_transient_io(gpd.read_file, path)
    column = f"{RETURN_PERIOD}_{WATERLEVEL_NAME}"
    if column not in stations.columns:
        raise ValueError(f"boundaries file holds no levels of scenario {column}")
    values = stations[column].to_numpy()
    has_level = values != WATERLEVEL_NODATA_INT16
    return gpd.GeoDataFrame({WATERLEVEL_NAME: values[has_level].astype(np.int16)},
                            geometry=stations.geometry.to_numpy()[has_level], crs=stations.crs)


def write_hydrograph_table(path: Path, hydro) -> None:
    """Write a hydrograph table (elapsed_hr + one column per forcing point) as float64 npz."""
    import numpy as np

    np.savez_compressed(path, columns=np.array([str(c) for c in hydro.columns]),
                        values=hydro.to_numpy(dtype=np.float64))


def read_hydrograph_table(path: Path):
    """Read `write_hydrograph_table`' table: string column names, float64 values."""
    import numpy as np
    import pandas as pd

    with np.load(path) as f:
        return pd.DataFrame(f["values"], columns=f["columns"].tolist())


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


class SweepGrid(NamedTuple):
    """Parameters a calibration runs and scores: uniform rates (m/km) and friction scale factors."""

    uniform_rates_m_per_km: tuple[float, ...] = UNIFORM_RATES_M_PER_KM
    friction_scale_factors: tuple[float, ...] = FRICTION_SCALE_FACTORS

    def parameters(self, variant: str) -> tuple[float, ...]:
        return self.friction_scale_factors if "landcover" in variant else self.uniform_rates_m_per_km

    def contains(self, variant: str, parameter: float | None) -> bool:
        """Return whether a run is on this grid (a bathtub, without parameter, always is)."""
        if parameter is None or math.isnan(parameter):
            return True
        return any(math.isclose(p, parameter, abs_tol=1e-6) for p in self.parameters(variant))

    def describe(self) -> str:
        return (f"uniform rates {' '.join(f'{r:g}' for r in self.uniform_rates_m_per_km)} m/km; "
                f"friction scale factors {' '.join(f'{f:g}' for f in self.friction_scale_factors)}")

    def as_config(self) -> dict[str, list[float]]:
        return {name: list(values) for name, values in self._asdict().items()}


def sweep_grid(config: dict) -> SweepGrid:
    """Return the calibration's sweep grid: config[SWEEP_CONFIG_KEY], else the full grids.

    generate_calibration_jobs.py writes the key into a calibration's resolved_config.yml. A list
    left out is the full grid; values are sorted and deduplicated, and must be positive.
    """
    sweep = config.get(SWEEP_CONFIG_KEY) or {}
    values = {}
    for name, full in SweepGrid()._asdict().items():
        given = sweep.get(name)
        grid = full if given is None else tuple(sorted({round(float(v), 6) for v in given}))
        if not grid or grid[0] <= 0:
            raise ValueError(f"{SWEEP_CONFIG_KEY}.{name}: need positive values, got {given!r}")
        values[name] = grid
    return SweepGrid(**values)
