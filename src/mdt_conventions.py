"""Conversion of an MDT to the level surface and tide system of the geoid-corrected DEM.

A gravity model fixes a geoid's shape; its potential says which level surface is meant, its tide
system whether the permanent luni-solar tide is in it (docs/methods_01 §4). Plain numpy, so
that sfincs_tiles can import it in its own environment.
"""

from __future__ import annotations

import math

import numpy as np

GM_M3_S2 = 3.986004415e14  # EGM2008, XGM2019e, GOCO06s and TOPEX/Poseidon
EARTH_ROTATION_RAD_S = 7.292115e-5
MEAN_GRAVITY_M_S2 = 9.7976
# Level surface of the EGM2008 heights of DeltaDTM / Copernicus DEM: the zero-degree term of NGA's
# tide-free grid (-0.410 m to WGS84) computed back to a potential.
EGM2008_GRID_POTENTIAL_M2_S2 = 62_636_855.69
# Permanent tide, (N_mean - N_zero) / P2(sin lat): the tide potential's degree-2 order-0 amplitude
# over gravity (IERS Conventions 2010; Hughes & Bingham 2008 §2.1: 19.8 (1/2 - 3/2 sin^2 lat) cm).
# The zero-tide geoid lies LOVE_NUMBER_K2 times that above the tide-free one.
PERMANENT_TIDE_P2_M = -0.1985
LOVE_NUMBER_K2 = 0.3
# Share of the permanent tide missing from a geoid of each system, relative to mean tide.
_TIDE_SYSTEM_DEFICIT = {"mean_tide": 0.0, "zero_tide": 1.0, "tide_free": 1.0 + LOVE_NUMBER_K2}


def ellipsoid_potential(semi_major_axis_m: float, inverse_flattening: float) -> float:
    """Return the normal potential (m2/s2) on a level ellipsoid with Earth's GM and rotation."""
    b = semi_major_axis_m * (1.0 - 1.0 / inverse_flattening)
    second_eccentricity = math.sqrt(semi_major_axis_m**2 / b**2 - 1.0)
    linear_eccentricity = math.sqrt(semi_major_axis_m**2 - b**2)
    return (GM_M3_S2 / linear_eccentricity * math.atan(second_eccentricity)
            + EARTH_ROTATION_RAD_S**2 * semi_major_axis_m**2 / 3.0)


def mdt_convention_shift(
    lat_deg: np.ndarray | float, *, reference_potential_m2_s2: float, tide_system: str = "mean_tide",
    target_potential_m2_s2: float = EGM2008_GRID_POTENTIAL_M2_S2, target_tide_system: str = "tide_free",
) -> np.ndarray:
    """Return what to add to an MDT (m) to count it from the corrected DEM's zero level.

    An MDT counts from the geoid of its reference ellipsoid's potential, in `tide_system`
    (altimetry: mean tide). The corrected DEM keeps the level surface and tide system of
    DeltaDTM's EGM2008 grid (vertical_datum changes the geoid's shape only).
    The shift is the MDT geoid's height above the DEM's geoid:
    -(W_reference - W_target) / g + (tide deficit difference) x PERMANENT_TIDE_P2_M x P2(sin lat).
    """
    for system in (tide_system, target_tide_system):
        if system not in _TIDE_SYSTEM_DEFICIT:
            raise ValueError(f"tide system {system!r} not in {sorted(_TIDE_SYSTEM_DEFICIT)}")
    level = -(reference_potential_m2_s2 - target_potential_m2_s2) / MEAN_GRAVITY_M_S2
    p2 = 1.5 * np.sin(np.radians(np.asarray(lat_deg, dtype=np.float64))) ** 2 - 0.5
    tide = (_TIDE_SYSTEM_DEFICIT[target_tide_system] - _TIDE_SYSTEM_DEFICIT[tide_system]) * PERMANENT_TIDE_P2_M * p2
    return level + tide


def mdt_reference_potential(mdt, source: str = "MDT file") -> float:
    """Return the potential (m2/s2) of the ellipsoid an open AVISO MDT dataset names in its `crs` variable."""
    attrs = mdt["crs"].attrs if "crs" in mdt else {}
    if "semi_major_axis" not in attrs or "inverse_flattening" not in attrs:
        raise KeyError(f"{source} does not state its reference ellipsoid (crs variable): the MDT's level surface is "
                       "unknown")
    return ellipsoid_potential(float(attrs["semi_major_axis"]), float(attrs["inverse_flattening"]))
