"""FES2022 helpers of the study: the local copy of the atlas and its 10-min prediction basis.

`ensure_local_fes` decompresses the FES2022 files (config storm_tide_product.fes2022_dir, .nc.xz)
into a local cache once. `prediction_basis` is the time x constituent basis of one 18.61-y nodal
cycle at STEP_MIN (hourly steps miss shallow-water crests, `tide_statistics.peak_values`), with
pyTMD's FES nodal corrections and inferred minor constituents: prediction is linear in the
harmonic constants, so it is one matrix product (checked against
`pyTMD.compute.tide_elevations` to 1e-8 m).
"""

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from storm_tide_hydrograph import STEPS_PER_HR  # noqa: E402
from tide_prediction import nodal_times, tide_basis  # noqa: E402
from tide_prediction import ensure_local_fes as _ensure_local_fes  # noqa: E402
from study_paths import config_input  # noqa: E402

FES_MODEL = "FES2022_extrapolated"
STEP_MIN = 60 // STEPS_PER_HR  # 10 min, the step of the synthetic hydrographs


def ensure_local_fes(cache: Path) -> Path:
    return _ensure_local_fes(config_input("storm_tide_product", "fes2022_dir"), cache)


def prediction_basis(constituents: list, model) -> tuple[np.ndarray, np.ndarray]:
    return tide_basis(model, nodal_times())
