"""Vertical land motion (AR6, + = sinking) and the global SLR level it shifts a place to.

The SLR levels leave land motion out (`prepare_boundary_conditions`): the analysis reads each place
at level + rate x (year - 2020), its land motion in global-mean SLR units (AR6 rate / climate
fingerprint). On the likely range (p17 / p83) the climate and land-motion deviations add in
quadrature. Entry points: `ar6_land_motion_rate_mm_per_yr`, `binned_land_motion_mm_per_yr`,
`shifted_levels_mm`, `eai_at_shifted_levels`, `eai_past_end_levels`, `load_land_motion`.
"""

from __future__ import annotations

from dataclasses import dataclass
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


def year_level_reached(years: np.ndarray, level_mm: np.ndarray, target_mm: float,
                       land_motion_mm_per_yr: float = 0.0) -> float:
    """Return the first year a place stands at `target_mm`, or NaN if not by the trajectory's last year.

    The place's level is the global trajectory (`years`, `level_mm`, linear between them) plus its land
    motion since 2020, piecewise linear: the crossing between two trajectory years is exact.
    """
    years = np.asarray(years, float)
    place = shifted_levels_mm(np.asarray(level_mm, float), land_motion_mm_per_yr, years)
    reached = np.nonzero(place >= target_mm)[0]
    if not len(reached):
        return float("nan")
    k = int(reached[0])
    if k == 0:
        return float(years[0])
    return float(years[k - 1] + (target_mm - place[k - 1]) / (place[k] - place[k - 1]) * (years[k] - years[k - 1]))


def interp_rows(levels_mm: np.ndarray, values: np.ndarray, query_mm: np.ndarray) -> np.ndarray:
    """Interpolate each row of `values` (rows x levels) linearly at its own query; held at the end levels."""
    x = np.asarray(levels_mm, float)
    q = np.clip(np.asarray(query_mm, float), x[0], x[-1])
    i = np.clip(np.searchsorted(x, q, side="right") - 1, 0, len(x) - 2)
    t = (q - x[i]) / (x[i + 1] - x[i])
    rows = np.arange(values.shape[0])
    return values[rows, i] + t * (values[rows, i + 1] - values[rows, i])


def eai_at_shifted_levels(eai_by_class: pd.DataFrame, slr_mm_values: list[float], level_mm: float,
                          year: float, bound: int = 0, median_mm: float | None = None) -> pd.Series:
    """Return per-country EAI with each land-motion class read at its shifted level, summed over classes.

    `eai_by_class`: index (ISO, LAND_MOTION_COLUMN, ...), one column per modelled level `slr_mm_values`;
    the median land motion. Linear between levels and held at the lowest and highest; clipped to >= 0.
    bound -1 / +1: `level_mm` is the global p17 / p83 and `median_mm` the p50 (`shifted_levels_mm`); the
    index then also needs LAND_MOTION_BAND_COLUMN.
    """
    return eai_past_end_levels(eai_by_class, slr_mm_values, level_mm, year, bound, median_mm)["eai"]


def eai_past_end_levels(eai_by_class: pd.DataFrame, slr_mm_values: list[float], level_mm: float,
                        year: float, bound: int = 0, median_mm: float | None = None) -> pd.DataFrame:
    """Return per-country EAI at the shifted levels (`eai`) and the parts held at the end levels.

    `below` / `above`: EAI of the classes whose shifted level lies under the lowest / over the highest
    modelled level, read there. `above` understates EAI: fast-sinking land, or a climate fingerprint
    near zero next to the ice sheets, which inflates land motion in global-mean units.
    """
    x = np.asarray(slr_mm_values, float)
    rate = eai_by_class.index.get_level_values(LAND_MOTION_COLUMN).to_numpy(dtype=float)
    band = eai_by_class.index.get_level_values(LAND_MOTION_BAND_COLUMN).to_numpy(dtype=float) if bound else 0.0
    query = shifted_levels_mm(level_mm, rate, year, bound, median_mm, band)
    values = np.clip(interp_rows(x, eai_by_class.to_numpy(float), query), 0.0, None)
    parts = pd.DataFrame({"eai": values, "below": np.where(query < x[0], values, 0.0),
                          "above": np.where(query > x[-1], values, 0.0)}, index=eai_by_class.index)
    return parts.groupby(level=0).sum()


@dataclass
class LandMotion:
    """Hold each COAST-RP station's land motion in global-mean SLR units (mm/yr, + = sinking).

    AR6 land motion / climate fingerprint, binned to land_motion.class_width_mm_per_yr
    (`land_motion.binned_land_motion_mm_per_yr`): a sinking place stands at a higher level.
    station_band_mm_per_yr: half-width of AR6's likely range of it, binned the same way.
    """

    station_lonlat: np.ndarray
    station_mm_per_yr: np.ndarray
    station_band_mm_per_yr: np.ndarray


def load_land_motion(cfg: dict, catalog, return_periods: list[int], slr_scenarios: list[str]) -> LandMotion:
    """Read the stations' climate fingerprint and AR6 land motion into their binned land motion.

    The fingerprint (m per m of global-mean SLR) is the difference of a station's water levels at the
    highest level and SLR_0 per metre; the land motion is AR6's (`land_motion` config, the
    boundary_conditions' projection and confidence).
    """
    bc, lm_cfg = cfg["boundary_conditions"], cfg["land_motion"]
    top = max(slr_scenarios, key=_level_mm)
    if "SLR_0" not in slr_scenarios or _level_mm(top) <= 0:
        raise ValueError(f"land motion needs SLR_0 and a positive level among {slr_scenarios}")
    levels, lonlat = {}, None
    for slr in ("SLR_0", top):
        fmt = {"return_period": f"RP{return_periods[0]}", "waterlevel_name": slr}
        path = Path(bc["waterlevel_nc_dir"]) / bc["nc_filename_template"].format(**fmt)
        with retry_transient_io(xr.open_dataset, path) as ds:
            levels[slr] = ds[bc["nc_variable_template"].format(**fmt)].values.astype("float64")
            lonlat = np.column_stack([ds["station_x_coordinate"].values, ds["station_y_coordinate"].values])
    fingerprint = (levels[top] - levels["SLR_0"]) / (_level_mm(top) / 1000.0)
    vlm_path = ar6_component_path(catalog.get_source("ipcc_ar6_slr_projections").path, bc["confidence_level"],
                                  bc["slr_projection"], "verticallandmotion")
    width = float(lm_cfg["class_width_mm_per_yr"])
    rate = ar6_land_motion_rate_mm_per_yr(vlm_path, lonlat, 0.5)
    low, high = (ar6_land_motion_rate_mm_per_yr(vlm_path, lonlat, q) for q in LIKELY_RANGE)
    if (high < low).any():
        raise ValueError(f"{vlm_path}: land-motion quantile {LIKELY_RANGE[1]} below {LIKELY_RANGE[0]}")
    return LandMotion(station_lonlat=lonlat, station_mm_per_yr=binned_land_motion_mm_per_yr(rate, fingerprint, width),
                      station_band_mm_per_yr=binned_land_motion_mm_per_yr((high - low) / 2, np.abs(fingerprint), width))


def _level_mm(waterlevel_name: str) -> int:
    return int(waterlevel_name.split("_")[1])


def nearest_land_motion(land_motion: LandMotion, lon: float, lat: float) -> tuple[float, float]:
    """Return (land motion, likely-range half-width) of the station nearest (lon, lat), great-circle."""
    lat1, lon1 = np.radians(lat), np.radians(lon)
    lat2, lon2 = np.radians(land_motion.station_lonlat[:, 1]), np.radians(land_motion.station_lonlat[:, 0])
    hav = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    k = int(np.argmin(hav))
    return float(land_motion.station_mm_per_yr[k]), float(land_motion.station_band_mm_per_yr[k])
