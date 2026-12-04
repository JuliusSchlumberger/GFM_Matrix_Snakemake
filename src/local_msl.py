"""Local mean sea level (2020) per station in the DEM datum, from the MDT station file.

Plain numpy/xarray, so sfincs_tiles can import it in its own environment.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

# Written by preparation/prepare_boundary_conditions.py into boundary_conditions.station_inputs_dir.
MDT_STATIONS_FILENAME = "MDT_mapped_on_coastal_points.nc"
MDT_SHIFT_VARIABLE = "MDT_convention_shift"
BASELINE_OFFSET_VARIABLE = "SLR_baseline_offset"


def msl_station_levels(ds_mdt: xr.Dataset, convert_mdt: bool,
                       static_level_m: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (lonlat, level m) of the 2020 local mean sea level per station, DEM datum.

    MSL = MDT (+ MDT_SHIFT_VARIABLE with `convert_mdt`) + B, B the regionalised rise from the
    MDT epoch to 2020 (BASELINE_OFFSET_VARIABLE): the term every storm-tide level is counted
    from (prepare_boundary_conditions.combine_scenarios). MDT NaN -> 0 as there.
    `static_level_m` (a scenario's mean sea level in its own national datum) replaces it.
    """
    lonlat = np.column_stack([ds_mdt["station_x_coordinate"].values, ds_mdt["station_y_coordinate"].values])
    if static_level_m is not None:
        return lonlat, np.full(len(lonlat), float(static_level_m))
    if BASELINE_OFFSET_VARIABLE not in ds_mdt:
        raise KeyError(f"MDT station file has no {BASELINE_OFFSET_VARIABLE}: rerun `run_preparation.py "
                       "boundary_conditions`")
    mdt = ds_mdt["MDT"].values.astype(np.float64)
    if convert_mdt:
        if MDT_SHIFT_VARIABLE not in ds_mdt:
            raise KeyError(f"MDT station file has no {MDT_SHIFT_VARIABLE}: rerun `run_preparation.py "
                           "boundary_conditions`")
        mdt = mdt + ds_mdt[MDT_SHIFT_VARIABLE].values
    return lonlat, np.nan_to_num(mdt, nan=0.0) + ds_mdt[BASELINE_OFFSET_VARIABLE].values.astype(np.float64)
