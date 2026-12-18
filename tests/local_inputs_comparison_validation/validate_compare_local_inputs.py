import sys
from pathlib import Path

import numpy as np

_TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_TESTS.parent / "validation"))
sys.path.insert(0, str(_TESTS / "disagreement_diagnosis_validation"))
import compare_local_inputs as cl  # noqa: E402
import diagnose_disagreement as dd  # noqa: E402
from validate_diagnose_disagreement import _synthetic_region  # noqa: E402


def _hits_and_misses(region):
    model = np.where(region.dem <= 1.0, 1.0, 0.0).astype("float32")
    return dd.classify(region, model, np.where(model > 0, 1.0, np.nan))[2]


def test_a_shared_datum_offset_cancels_in_the_freeboard():
    region = _synthetic_region()
    cause = _hits_and_misses(region)
    dem = region.dem + 0.5
    df, stats = cl.compare(region, cause, dem, dem, region.forcing + 0.5)
    hits = df.set_index("code").loc[1]
    assert np.isclose(hits["ground_local_minus_global_p50_m"], 0.5)
    assert np.isclose(hits["level_local_minus_global_p50_m"], 0.5)
    assert np.isclose(hits["freeboard_local_p50_m"], hits["freeboard_global_p50_m"])
    assert np.isclose(stats["bathtub_local_cell_mean_CSI"], stats["bathtub_global_CSI"])


def test_an_embankment_in_the_cell_maximum_cuts_the_local_reach():
    region = _synthetic_region()
    cause = _hits_and_misses(region)
    dem_max = region.dem.copy()
    dem_max[:, 5] = 9.0  # a crest the cell mean averages away
    df, _ = cl.compare(region, cause, region.dem, dem_max, region.forcing)
    misses = df.set_index("code").loc[13]
    assert misses["sea_reaches_local_on_cell_mean_share"] == 1.0
    assert misses["sea_reaches_local_on_cell_max_share"] == 0.0
