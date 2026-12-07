"""Vertical land motion (AR6, + = sinking) and the global SLR level it shifts a place to.

The SLR levels leave land motion out (`prepare_boundary_conditions`): the analysis reads each place
at level + rate x (year - 2020), its land motion in global-mean SLR units (AR6 rate / climate
fingerprint). On the likely range (p17 / p83) the climate and land-motion deviations add in
quadrature. Entry points: `ar6_land_motion_rate_mm_per_yr`, `binned_land_motion_mm_per_yr`,
`shifted_levels_mm`, `eai_at_shifted_levels`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

from config_utils import retry_transient_io

# SLR_0 and the SLR trajectories (extract_slr_trajectories.py) stand for 2020.
REFERENCE_YEAR = 2020
# Index levels of EAI per country and land-motion class, in global-mean SLR units: the class's binned
# median rate and the binned half-width of its AR6 likely range.
LAND_MOTION_COLUMN = "land_motion_mm_per_yr"
LAND_MOTION_BAND_COLUMN = "land_motion_band_mm_per_yr"
# AR6's likely range, the quantiles of the SLR trajectories' p17 / p83 columns.
LIKELY_RANGE = (0.17, 0.83)
PERCENTILE_BOUND = {"p17": -1, "p50": 0, "p83": 1}
_AR6_GRID_LOCATION = 1_000_000_000  # AR6 location ids from here on are 1-degree grid points, below are tide gauges


def land_motion_matrix_name(label: str) -> str:
    """Return the file name of a scenario's growth matrix per country and land-motion class."""
    return f"exposure_{label}_growth_matrix_land_motion.csv"


def ar6_component_path(projections_root: str | Path, confidence: str, scenario: str, component: str) -> Path:
    """Return an AR6 regional file, e.g. component "total" or "verticallandmotion"."""
    return (Path(projections_root) / f"{confidence}_confidence" / scenario
            / f"{component}_{scenario}_{confidence}_confidence_values.nc")


def ar6_land_motion_rate_mm_per_yr(vlm_path: str | Path, lonlat: np.ndarray, quantile: float) -> np.ndarray:
    """Return AR6 vertical land motion (mm/yr, + = sinking) at (lon, lat), bilinear on AR6's 1-degree grid.

    AR6 land motion is linear in time and the same in every SSP: the rate is its 2020-2100 change / 80.
    The grid, AR6's own interpolation of the tide-gauge rates, covers land and sea; single-gauge rates
    (e.g. subsiding deltas) do not reach it.
    """
    with retry_transient_io(xr.open_dataset, vlm_path) as ds:
        grid = ds.sel(locations=ds.locations[ds.locations >= _AR6_GRID_LOCATION], quantiles=quantile)
        change = grid.sea_level_change.sel(years=2100) - grid.sea_level_change.sel(years=2020)
        rate = change.values.astype(float) / 80.0
        lat, lon = grid.lat.values.astype(float), grid.lon.values.astype(float) % 360.0
    lats, lons = np.unique(lat), np.unique(lon)
    if len(lats) * len(lons) != len(rate):
        raise ValueError(f"{vlm_path}: the AR6 grid points do not form a full lon/lat grid")
    field = np.full((len(lats), len(lons)), np.nan)
    field[np.searchsorted(lats, lat), np.searchsorted(lons, lon)] = rate
    if not np.isfinite(field).all():
        raise ValueError(f"{vlm_path}: the AR6 land-motion grid has missing values")
    wrapped = np.concatenate([field, field[:, :1]], axis=1)
    interp = RegularGridInterpolator((lats, np.append(lons, lons[0] + 360.0)), wrapped)
    query_lon = (np.asarray(lonlat[:, 0], float) - lons[0]) % 360.0 + lons[0]
    return interp(np.column_stack([np.clip(lonlat[:, 1], lats[0], lats[-1]), query_lon]))


def binned_land_motion_mm_per_yr(rate_mm_per_yr: np.ndarray, fingerprint_m_per_m: np.ndarray,
                                 class_width_mm_per_yr: float) -> np.ndarray:
    """Return land motion in global-mean SLR units (rate / climate fingerprint), binned to the class width.

    Where the fingerprint is near zero (next to the ice sheets) the global level barely moves the
    local sea, and the shift leaves the modelled levels.
    """
    shift = np.asarray(rate_mm_per_yr, float) / np.asarray(fingerprint_m_per_m, float)
    if not np.isfinite(shift).all():
        raise ValueError("binned_land_motion_mm_per_yr: a zero or missing climate fingerprint")
    return np.rint(shift / class_width_mm_per_yr) * class_width_mm_per_yr


def shifted_levels_mm(level_mm: float | np.ndarray, land_motion_mm_per_yr: float | np.ndarray,
                      year: float | np.ndarray, bound: int = 0, median_mm: float | np.ndarray | None = None,
                      band_mm_per_yr: float | np.ndarray = 0.0) -> np.ndarray:
    """Return the global SLR level (mm) a place with this land motion stands at in `year`.

    bound 0: `level_mm` + land motion x (year - 2020). bound -1 / +1 (`PERCENTILE_BOUND`): `level_mm` is
    the global p17 / p83 and `median_mm` the p50; the place stands at the median plus its land motion,
    -/+ the climate deviation (level - median) and its land-motion deviation (band x years) added in
    quadrature: independent, the land-motion range symmetric (AR6, within 0.02 mm/yr).
    """
    years = np.asarray(year, float) - REFERENCE_YEAR
    rate = np.asarray(land_motion_mm_per_yr, float)
    if bound == 0:
        return level_mm + rate * years
    if median_mm is None:
        raise ValueError("shifted_levels_mm: a likely-range bound needs the median level")
    deviation = np.hypot(np.asarray(level_mm, float) - median_mm, np.asarray(band_mm_per_yr, float) * years)
    return median_mm + rate * years + bound * deviation


def interp_rows(levels_mm: np.ndarray, values: np.ndarray, query_mm: np.ndarray) -> np.ndarray:
    """Interpolate each row of `values` (rows x levels) linearly at its own query; held at the end levels."""
    x = np.asarray(levels_mm, float)
    q = np.clip(np.asarray(query_mm, float), x[0], x[-1])
    i = np.clip(np.searchsorted(x, q, side="right") - 1, 0, len(x) - 2)
    t = (q - x[i]) / (x[i + 1] - x[i])
    rows = np.arange(values.shape[0])
    return values[rows, i] + t * (values[rows, i + 1] - values[rows, i])


def eai_at_shifted_levels(eai_by_class: pd.DataFrame, slr_mm_values: list[float], level_mm: float,
                          year: float) -> pd.Series:
    """Return per-country EAI with each land-motion class read at its shifted level, summed over classes.

    `eai_by_class`: index (ISO, LAND_MOTION_COLUMN, ...), one column per modelled level `slr_mm_values`;
    the median land motion. Linear between levels and held at the lowest and highest; clipped to >= 0.
    """
    rate = eai_by_class.index.get_level_values(LAND_MOTION_COLUMN).to_numpy(dtype=float)
    query = shifted_levels_mm(level_mm, rate, year)
    values = np.clip(interp_rows(np.asarray(slr_mm_values, float), eai_by_class.to_numpy(float), query), 0.0, None)
    return pd.Series(values, index=eai_by_class.index).groupby(level=0).sum()
