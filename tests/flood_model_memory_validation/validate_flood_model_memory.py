"""Guard flood_model memory: the int8 mask.

The int8 cast is a source-text check: mask is local to flood_depth_dense, so
its dtype is not observable from the return value. int64 caused OOM on large tiles.
"""

import inspect
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import flood_model as fm  # noqa: E402


def test_mask_is_cast_to_int8_not_left_at_default_dtype() -> None:
    print("=== flood_depth_dense: mask is explicitly cast to int8 (not left at 8x-larger default) ===")
    source = inspect.getsource(fm.flood_depth_dense)
    assert "mask.astype(np.int8)" in source, (
        "flood_depth_dense does not cast mask to int8: a default int64 mask is 8x larger than "
        "the handful of small codes it holds needs and runs large tiles out of memory."
    )
    print("PASS: 'mask.astype(np.int8)' present in flood_depth_dense's own source")
    print()


def main() -> None:
    test_mask_is_cast_to_int8_not_left_at_default_dtype()
    print("All flood_model.py memory validation checks passed.")


if __name__ == "__main__":
    main()
