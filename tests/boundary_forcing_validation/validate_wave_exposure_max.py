"""studies/boundary_forcing/wave_exposure_max.py on a synthetic coastline."""

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "studies" / "boundary_forcing"))
import wave_exposure_max as wem  # noqa: E402


def test_along_coast_step_is_zero_for_constant_field():
    lonlat = np.column_stack([np.linspace(0, 0.2, 20), np.zeros(20)])
    step = wem.along_coast_step(lonlat, {"e": np.full(20, 0.4)})
    assert (step.to_numpy() == 0).all()
