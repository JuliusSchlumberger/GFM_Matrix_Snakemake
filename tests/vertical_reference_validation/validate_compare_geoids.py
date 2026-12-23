"""studies/vertical_reference/compare_geoids.py on synthetic coefficients."""

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "studies" / "vertical_reference"))
import compare_geoids as cg  # noqa: E402
from mdt_conventions import GM_M3_S2  # noqa: E402
from vertical_datum import EGM2008_RADIUS_M, geoid_height_grid  # noqa: E402

STEP_DEG = 5.0


def test_degree_bands_sum_to_the_whole_geoid():
    rng = np.random.default_rng(0)
    lmax, split = 12, 6
    coeffs = np.tril(rng.normal(scale=1e-6, size=(2, lmax + 1, lmax + 1)))
    coeffs[1, :, 0] = 0.0
    whole = geoid_height_grid(cg.degree_band_coefficients(coeffs, 2, lmax), GM_M3_S2, EGM2008_RADIUS_M, STEP_DEG)
    low = geoid_height_grid(cg.degree_band_coefficients(coeffs, 2, split), GM_M3_S2, EGM2008_RADIUS_M, STEP_DEG)
    high = geoid_height_grid(cg.degree_band_coefficients(coeffs, split + 1, lmax), GM_M3_S2, EGM2008_RADIUS_M,
                             STEP_DEG)
    np.testing.assert_allclose(low + high, whole, atol=1e-4 * np.abs(whole).max())


def test_mean_tide_reference_lies_below_the_tide_free_dem_geoid_more_at_high_latitude():
    level, tide = cg.convention_terms(np.array([0.0, 60.0]))
    assert -0.30 < level < -0.25  # T/P surface potential 62636858.57 against EGM2008 grid 62636855.69
    assert tide[0] > 0 > tide[1]
    _, tide_free = cg.convention_terms(np.array([0.0, 60.0]), "tide_free")
    np.testing.assert_allclose(tide_free, 0.0, atol=1e-12)
