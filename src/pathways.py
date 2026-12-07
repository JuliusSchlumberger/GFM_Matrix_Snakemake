"""EAI along a (SLR, population change) pathway through a scenario-neutral growth matrix.

Matrix rows: population change (fraction relative to 2020); columns: global SLR (mm).
Bilinear interpolation, linear extrapolation outside the matrix (exact in the
population direction without adaptation, where EAI is linear in population).
`CountryEAI` adds vertical land motion: one matrix per land-motion class, each read at its
shifted level.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator


def matrix_interpolator(matrix: np.ndarray, slr_mm, growth_fracs) -> RegularGridInterpolator:
    """Build an interpolator over (growth fraction, SLR mm) for the matrix."""
    return RegularGridInterpolator((np.asarray(growth_fracs, float), np.asarray(slr_mm, float)), matrix,
                                   bounds_error=False, fill_value=None)


class CountryEAI:
    """EAI of one country along a pathway, each land-motion class read at its shifted level.

    From a land-motion matrix (`analysis_figures.load_growth_matrix_csv` of an
    exposure_*_growth_matrix_land_motion.csv): one (growth, level) matrix per class, bilinear as
    `matrix_interpolator` with linear extrapolation in growth; the shifted level
    (`land_motion.shifted_levels_mm`) is held at the modelled ends. A country without rows has EAI 0.
    """

    def __init__(self, grid: tuple[pd.DataFrame, list[float], list[float]], iso: str):
        from land_motion import LAND_MOTION_BAND_COLUMN, LAND_MOTION_COLUMN

        eai_grid, slr_mm, growth_fracs = grid
        rows = eai_grid.loc[[iso]] if iso in eai_grid.index.get_level_values(0) else eai_grid.iloc[:0]
        self.slr_mm = np.asarray(slr_mm, float)
        self.growth = np.asarray(growth_fracs, float)
        self.rate = rows.index.get_level_values(LAND_MOTION_COLUMN).to_numpy(dtype=float)
        self.band = rows.index.get_level_values(LAND_MOTION_BAND_COLUMN).to_numpy(dtype=float)
        columns = pd.MultiIndex.from_product([slr_mm, growth_fracs], names=["slr_mm", "growth_frac"])
        cube = rows.reindex(columns=columns).to_numpy(float)
        self.matrices = np.clip(cube.reshape(len(rows), len(slr_mm), len(growth_fracs)), 0.0, None)

    def along(self, slr_path_mm, growth_path, years, bound: int = 0, median_path_mm=None) -> np.ndarray:
        """Return EAI at each pathway point (global SLR mm, growth fraction, year).

        bound -1 / +1: `slr_path_mm` is the global p17 / p83 path and `median_path_mm` the p50; each
        class adds its land-motion likely range (`land_motion.shifted_levels_mm`).
        """
        from land_motion import shifted_levels_mm

        years = np.asarray(years, float)
        if not len(self.rate):
            return np.zeros(len(years))
        g = np.asarray(growth_path, float)
        gi = np.clip(np.searchsorted(self.growth, g, side="right") - 1, 0, len(self.growth) - 2)
        gt = (g - self.growth[gi]) / (self.growth[gi + 1] - self.growth[gi])
        median = None if median_path_mm is None else np.asarray(median_path_mm, float)[None, :]
        level = shifted_levels_mm(np.asarray(slr_path_mm, float)[None, :], self.rate[:, None], years[None, :],
                                  bound, median, self.band[:, None])
        level = np.clip(level, self.slr_mm[0], self.slr_mm[-1])
        li = np.clip(np.searchsorted(self.slr_mm, level, side="right") - 1, 0, len(self.slr_mm) - 2)
        lt = (level - self.slr_mm[li]) / (self.slr_mm[li + 1] - self.slr_mm[li])
        c = np.arange(len(self.rate))[:, None]
        m = self.matrices
        low = m[c, li, gi] + lt * (m[c, li + 1, gi] - m[c, li, gi])
        high = m[c, li, gi + 1] + lt * (m[c, li + 1, gi + 1] - m[c, li, gi + 1])
        return np.clip(low + gt * (high - low), 0.0, None).sum(axis=0)


def slr_pathway(slr_traj: pd.DataFrame, column: str, years) -> np.ndarray:
    """Linearly interpolate global SLR (mm) of one trajectory column at `years`."""
    return np.interp(np.asarray(years, float), slr_traj.index.to_numpy(float), slr_traj[column].to_numpy(float))
