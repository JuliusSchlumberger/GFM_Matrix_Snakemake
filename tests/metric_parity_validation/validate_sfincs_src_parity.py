"""Pin the sfincs_tiles/ copies of src/ code to their originals (run in `gfm`).

flood_agreement copies src/validation's extent metrics: src/validation imports hydromt.exceptions,
which hydromt-sfincs-dev's hydromt 1.x lacks. calibration_paths copies the boundaries file name, so
tile_steps.py starts without importing src/boundaries. Known differences: no tn/EB.
"""

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "sfincs_tiles"))
import boundaries as src_boundaries  # noqa: E402
import calibration_paths as sf_paths  # noqa: E402
import flood_agreement as sf_agree  # noqa: E402
import lake_river_surface  # noqa: E402
import subgrid_coast as sf_coast  # noqa: E402
import validation as src_val  # noqa: E402


def _same(a: float, b: float) -> bool:
    return (np.isnan(a) and np.isnan(b)) or a == b


def test_confusion_counts_and_metrics_match() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        shape = (40, 50)
        model, bench, dom = (rng.random(shape) < p for p in (0.3, 0.4, 0.8))
        w = rng.random(shape)
        tp, fp, fn, _tn = src_val.confusion_counts(model, bench, dom, w)
        assert sf_agree.confusion_counts(model, bench, dom, w) == (tp, fp, fn)
        s, f = src_val.metrics_from_counts(tp, fp, fn), sf_agree.metrics_from_counts(tp, fp, fn)
        for key in ("HR", "FAR", "CSI", "bias"):
            assert _same(s[key], f[key]), (key, s[key], f[key])
    for counts in ((0.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 0.0, 3.0)):
        s, f = src_val.metrics_from_counts(*counts), sf_agree.metrics_from_counts(*counts)
        assert all(_same(s[key], f[key]) for key in ("HR", "FAR", "CSI", "bias"))
    print("PASS: confusion counts and HR/FAR/CSI/bias identical, incl. zero-denominator NaNs")


def test_boundaries_file_name_and_no_data_code_fit_src() -> None:
    assert sf_paths.BOUNDARIES_FILENAME == src_boundaries.BOUNDARIES_FILENAME
    codes = [getattr(lake_river_surface, c) for c in ("LAND_CODE", "OCEAN_CODE", "LAKE_CODE", "RIVER_CODE")]
    assert sf_coast.NODATA_CODE not in codes
    print("PASS: boundaries.gpkg named as src/boundaries names it; the subgrid no-data code is no mask code")


def main() -> None:
    test_confusion_counts_and_metrics_match()
    test_boundaries_file_name_and_no_data_code_fit_src()
    print("\nAll sfincs_tiles/src parity checks passed.")


if __name__ == "__main__":
    main()
