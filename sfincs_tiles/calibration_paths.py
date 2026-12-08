"""Layout, file names and shared readers of the SFINCS calibration (both envs).

Its readers import numpy, pandas, rasterio and src/ themselves: tile_steps.py, run for every step
of every tile, imports this module and starts without them.
"""

from __future__ import annotations

import math
import sys
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

BASE_DIR_NAME = "sfincs_comparison"  # the calibration under paths.root; tile folders directly inside
RP_TEST_DIR_NAME = "sfincs_rp_test"  # a return-period test under paths.root, <name>/RP<rp> per return period
# Non-tile entries of the base dir. tile_ids.txt and resolved_config.yml stay at its top level.
JOBS_DIR = "_jobs/tiles"  # HPC job scripts (tile and post jobs), tile lists and logs
ANALYSIS_DIR = "_analysis"  # tile selection, run tables, variant_selection.json, drivers, exposure_depth/
ARCHIVE_DIR = "_archive"  # earlier sweeps' tables, one folder per --archive suffix
FIGURES_DIR = "sfincs_runs"  # under paths.figures_root: one folder of figures per base dir
# resolved_config.yml: the return period (years) of a calibration's forcing, seeds and run rasters; one
# per base dir, set when generate_calibration_jobs.py starts it.
RETURN_PERIOD_KEY = "calibration_return_period"
DEFAULT_RETURN_PERIOD = 100
# resolved_config.yml: its SLR scenario (the waterlevel_name wildcard), else WATERLEVEL_NAME; one per base dir.
WATERLEVEL_KEY = "calibration_waterlevel_name"
WATERLEVEL_NAME = "SLR_0"
# SFINCS grid: 120 m main cells of 4 x 4 subgrid pixels at 30 m (DeltaDTM's resolution), the grid the
# flood models run on; build_sfincs_tile.py's defaults.
MAIN_RES_M = 120.0
SUBGRID_NR_PIXELS = 4
# = src/boundaries.BOUNDARIES_FILENAME, pinned by tests/metric_parity_validation: tile_steps.py needs
# it at import, and importing src/boundaries would add seconds to each of its calls.
BOUNDARIES_FILENAME = "boundaries.gpkg"
LAKE_RIVER_SURFACE_NAME = "lake_river_surface.tif"  # production's per-tile lake/river ground
SECOND_SURFACE_DIR = "second"  # production's surface of a tile one same-hop step from the sea
# Under a tile's inputs/: its same-hop partners' production second surfaces, "<partner id>_<name>".
SAME_HOP_SURFACES_DIR = "same_hop"
HYDROGRAPHS_NAME = "corrected_hydrographs.npz"  # per tile: elapsed_hr + one series (m) per forcing point
# Full sweep grids of the calibration, 0.05-1.0 in steps of 0.05: land-cover friction_scale_factor
# (per metre, x the subgrid cell size) and uniform attenuation (m/km), the latter up to the published
# maxima (Vafeidis et al. 2019: up to 1.0 m/km, urban; Kasmalkar et al. 2023: 0.05-1.0 m/km).
FRICTION_SCALE_FACTORS = tuple(round(0.05 * i, 2) for i in range(1, 21))
UNIFORM_RATES_M_PER_KM = tuple(round(0.05 * i, 2) for i in range(1, 21))
SWEEP_CONFIG_KEY = "calibration_sweep"  # resolved_config.yml: the part of the grids a calibration runs and scores
VARIANTS_CONFIG_KEY = "calibration_variants"  # resolved_config.yml: the flood-model variants it runs, else all
RUNS_NAME = "model_runs.json"  # per tile: run key -> variant, parameter, solver diagnostics
SELECTION_NAME = "variant_selection.json"  # per base dir: the calibrated run of each variant
PER_TILE_NAME = "variant_runs_per_tile.csv"  # per base dir: every run's scores on every tile
# per base dir: each variant pooled at its selected run, and at its best run per tile
POOLED_GLOBAL_NAME = "variant_pooled_global_value.csv"
POOLED_BEST_NAME = "variant_pooled_best_per_tile.csv"
DEPTH_ACCURACY_NAME = "variant_runs_depth_accuracy.csv"  # per base dir: every run's pooled depth MAE / RMSE
# Peak bytes per subgrid cell of one eikonal solve + volume cap in a worker (inputs included), and
# of the parent's inputs: one-pass solves measured 71-80 and ~15 B/cell (tiles of 20 and 66 Mcells);
# scoring a tile (compute_calibration_result) peaks at ~55 B/cell.
SOLVE_BYTES_PER_CELL = 100
INPUT_BYTES_PER_CELL = 20


def shard(items: list, spec: str | None) -> list:
    """Return shard "K/N" of `items` (every N-th item from the K-th, K = 0..N-1); all for None."""
    if spec is None:
        return list(items)
    k, n = (int(v) for v in spec.split("/"))
    if not 0 <= k < n:
        raise ValueError(f"shard {spec!r}: need 0 <= K < N")
    return list(items)[k::n]


def same_hop_surfaces(inputs_dir: Path) -> list[Path]:
    """Return the same-hop partners' lake/river surfaces linked into a tile's `inputs_dir`, sorted."""
    return sorted((inputs_dir / SAME_HOP_SURFACES_DIR).glob(f"*_{LAKE_RIVER_SURFACE_NAME}"))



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


def calibration_return_period(config: dict) -> int:
    """Return the return period (years) a calibration runs at: its RETURN_PERIOD_KEY, else 100."""
    return int(config.get(RETURN_PERIOD_KEY, DEFAULT_RETURN_PERIOD))


def calibration_waterlevel_name(config: dict) -> str:
    """Return the SLR scenario a calibration runs at: its WATERLEVEL_KEY, else WATERLEVEL_NAME."""
    return str(config.get(WATERLEVEL_KEY, WATERLEVEL_NAME))


def run_suffix(return_period: int, waterlevel_name: str = WATERLEVEL_NAME) -> str:
    """Return the file-name suffix of a run's waterdepth raster at `return_period` (years) and SLR scenario."""
    return f"_waterdepth_RP{return_period}_{waterlevel_name}.tif"


def scenario_label(return_period: int, waterlevel_name: str = WATERLEVEL_NAME) -> str:
    """Return "RP<rp>", or "RP<rp>_<waterlevel_name>" away from WATERLEVEL_NAME, e.g. "RP100_SLR_1000"."""
    return f"RP{return_period}" if waterlevel_name == WATERLEVEL_NAME else f"RP{return_period}_{waterlevel_name}"


def parse_scenario(label: str) -> tuple[int, str]:
    """Return (return period, SLR scenario) of a scenario_label."""
    rp, sep, waterlevel_name = label.removeprefix("RP").partition("_")
    if not label.startswith("RP") or not rp.isdigit() or (sep and not waterlevel_name.startswith("SLR_")):
        raise ValueError(f"scenario {label!r}: need RP<years> or RP<years>_SLR_<mm>")
    return int(rp), waterlevel_name or WATERLEVEL_NAME


def rp_test_base_name(base_dir_name: str, return_period: int, waterlevel_name: str = WATERLEVEL_NAME) -> str:
    """Return the base dir name of one scenario's calibration in a return-period test."""
    return f"{base_dir_name}/{scenario_label(return_period, waterlevel_name)}"


def run_path(out_dir: Path, key: str, return_period: int, waterlevel_name: str = WATERLEVEL_NAME) -> Path:
    """Return the waterdepth raster path of run `key` (flood_variants.run_key) at a return period and SLR scenario."""
    return out_dir / f"{key}{run_suffix(return_period, waterlevel_name)}"


def read_calibration_boundaries(path: Path, return_period: int, waterlevel_name: str = WATERLEVEL_NAME):
    """Read one scenario's stations of a tile's boundaries.gpkg: int16 cm in a `waterlevel_name` column."""
    from boundaries import read_scenario_boundaries

    return read_scenario_boundaries(path, f"RP{return_period}", waterlevel_name)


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


def read_waterdepth(path: Path):
    """Read an int16-cm waterdepth raster as float32 metres, NaN where it holds no value.

    A stored 0 cm (dry, or below 1 cm) stays 0.0, so NaN does not mean "dry": callers test
    wetness as ``np.isfinite(d) & (d > threshold)``. Returns ``(depth_m, transform, crs, shape)``.
    """
    import numpy as np
    import rasterio
    from merge import WATERDEPTH_NODATA_INT16, decode_waterdepth_array

    with rasterio.open(path) as src:
        raw = src.read(1)
        transform, crs, shape = src.transform, src.crs, src.shape
    depth_m = decode_waterdepth_array(raw)
    depth_m[raw == WATERDEPTH_NODATA_INT16] = np.nan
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


def calibration_variants(config: dict) -> tuple[str, ...]:
    """Return the flood-model variants a calibration runs: config[VARIANTS_CONFIG_KEY], else all.

    In flood_variants.VARIANTS order; generate_calibration_jobs.py writes the key into a calibration's
    resolved_config.yml.
    """
    from flood_variants import VARIANTS

    given = config.get(VARIANTS_CONFIG_KEY)
    if given is None:
        return tuple(VARIANTS)
    unknown = sorted(set(given) - set(VARIANTS))
    if unknown or not given:
        raise ValueError(f"{VARIANTS_CONFIG_KEY}: need names of flood_variants.VARIANTS, got {given!r}")
    return tuple(v for v in VARIANTS if v in set(given))
