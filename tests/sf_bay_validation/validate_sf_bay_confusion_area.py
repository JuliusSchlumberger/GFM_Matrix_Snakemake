"""SF Bay confusion areas: a constant cell area counts cells, a per-cell area sums them."""

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "validation")]
import validate_sf_bay as sfb  # noqa: E402


def test_constant_and_per_cell_area_give_the_same_confusion_areas() -> None:
    rng = np.random.default_rng(0)
    model_wet, bench_wet, domain = (rng.random((40, 50)) > p for p in (0.5, 0.6, 0.1))
    constant = sfb._confusion_metrics(model_wet, bench_wet, domain, 4e-6)
    per_cell = sfb._confusion_metrics(model_wet, bench_wet, domain, np.full((40, 50), 4e-6))
    for c in ("tp", "fp", "fn", "tn"):
        assert np.isclose(constant[f"{c}_km2"], per_cell[f"{c}_km2"])
        assert np.isclose(constant[f"{c}_km2"], constant[f"{c}_cells"] * 4e-6)
    assert constant["CSI"] == per_cell["CSI"]
