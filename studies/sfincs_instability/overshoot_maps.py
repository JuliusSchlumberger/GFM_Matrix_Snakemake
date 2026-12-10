"""Read a SFINCS run's peak water levels and measure how far they rise above its boundary forcing.

Wet cell: active (msk 1) with zsmax more than WET_M above both the bed and its start level (zs at
t=0). SFINCS writes zs and zsmax only where a cell is wet (NaN elsewhere), so a cell dry at t=0 has
no start level. Excess of a wet cell: zsmax - max(forcing peak, start level). Over-limit cell: excess
above OVER_LIMIT_M. Spike: zsmax more than SPIKE_M from the median zsmax of its wet 8 neighbours; a
checkerboard or single-cell instability stands out, a bay that funnels the surge rises smoothly.
"""

import gzip
import warnings
from pathlib import Path

import netCDF4
import numpy as np

WET_M = 0.01  # = huthresh of the calibration runs
OVER_LIMIT_M = 0.5
SPIKE_M = 0.3
ACTIVE, BOUNDARY = 1, 2  # sfincs.msk values

_NEIGHBOURS_8 = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]
_NEIGHBOURS_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def read_inp(model_dir: Path) -> dict[str, str]:
    lines = (model_dir / "sfincs.inp").read_text().splitlines()
    return {k.strip(): v.strip() for k, v in (line.split("=", 1) for line in lines if "=" in line)}


def read_forcing(model_dir: Path) -> np.ndarray:
    """Return the boundary forcing (time in s, then one column per boundary point).

    Reads sfincs.bzs.gz as the tile folders keep it, else a plain sfincs.bzs.
    """
    packed = model_dir / "sfincs.bzs.gz"
    if packed.exists():
        with gzip.open(packed, "rt") as f:
            return np.loadtxt(f, ndmin=2)
    return np.loadtxt(model_dir / "sfincs.bzs", ndmin=2)


def read_peak_map(map_path: Path) -> dict:
    """Return the grid, start levels, wet mask and zsmax (NaN where not wet) of a sfincs_map.nc."""
    with netCDF4.Dataset(map_path) as ds:
        msk = ds["msk"][:].filled(0)
        zb = ds["zb"][:].filled(np.nan)
        zs0 = ds["zs"][0].filled(np.nan)
        zsmax = ds["zsmax"][:].filled(np.nan).reshape((-1, *msk.shape)).max(axis=0)
        x, y = ds["x"][:].filled(np.nan), ds["y"][:].filled(np.nan)
        status = float(ds["status"][:].filled(np.nan)[0]) if "status" in ds.variables else np.nan
    start = np.where(np.isfinite(zs0), zs0, -np.inf)
    wet = (msk == ACTIVE) & np.isfinite(zsmax) & (zsmax - zb > WET_M) & (zsmax - start > WET_M)
    return {"msk": msk, "zb": zb, "zs0": zs0, "start": start, "wet": wet,
            "zsmax": np.where(wet, zsmax, np.nan), "x": x, "y": y, "status": status}


def load_run(model_dir: Path) -> dict:
    """Return the peak map, the forcing, the boundary points and each point's forcing peak."""
    bzs = read_forcing(model_dir)
    bnd = np.loadtxt(model_dir / "sfincs.bnd", ndmin=2)[:, :2]
    if bzs.shape[1] - 1 != len(bnd):
        raise ValueError(f"{model_dir}: {bzs.shape[1] - 1} forcing columns for {len(bnd)} boundary points")
    return {**read_peak_map(model_dir / "sfincs_map.nc"), "bzs": bzs, "bnd": bnd, "peak": bzs[:, 1:].max(axis=0)}


def excess_above(run: dict, forcing_peak_m: float | np.ndarray) -> np.ndarray:
    """Return zsmax - max(forcing peak, start level) per cell, NaN where not wet."""
    return run["zsmax"] - np.maximum(forcing_peak_m, run["start"])


def over_limit(excess: np.ndarray) -> np.ndarray:
    """Return the flat indices of the over-limit cells."""
    return np.flatnonzero(np.nan_to_num(excess, nan=-1) > OVER_LIMIT_M)


def point_spikes(zsmax: np.ndarray, flat: np.ndarray) -> np.ndarray:
    """Return zsmax at `flat` minus the median of its wet 8 neighbours (NaN without any)."""
    n, m = zsmax.shape
    r, c = np.unravel_index(flat, (n, m))
    vals = np.full((len(_NEIGHBOURS_8), flat.size), np.nan)
    for k, (dr, dc) in enumerate(_NEIGHBOURS_8):
        rr, cc = r + dr, c + dc
        ok = (rr >= 0) & (rr < n) & (cc >= 0) & (cc < m)
        vals[k, ok] = zsmax[rr[ok], cc[ok]]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)
        return zsmax.ravel()[flat] - np.nanmedian(vals, axis=0)


def spike_cells(zsmax: np.ndarray, flat: np.ndarray) -> np.ndarray:
    """Return the cells of `flat` that are spikes."""
    if not flat.size:
        return flat
    return flat[np.abs(point_spikes(zsmax, flat)) > SPIKE_M]


def wet_neighbours(wet: np.ndarray, flat: np.ndarray) -> np.ndarray:
    """Return the number of wet 4-neighbours of each cell in `flat`."""
    n, m = wet.shape
    r, c = np.unravel_index(flat, (n, m))
    count = np.zeros(flat.size, int)
    for dr, dc in _NEIGHBOURS_4:
        rr, cc = r + dr, c + dc
        ok = (rr >= 0) & (rr < n) & (cc >= 0) & (cc < m)
        count[ok] += wet[rr[ok], cc[ok]]
    return count
