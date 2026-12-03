"""Mark and filter the standalone tests/ scripts for pytest.

`tests/sfincs_*` need hydromt_sfincs 2.x (hydromt-sfincs-dev env) and are not
collected without it. `needs_data` tests self-skip when the data root is absent; the
marker is only for selection. `slow` tests and `needs_data` tests are left out of the
default run (pyproject addopts); `pytest -m slow` runs them. A test outside them that takes
longer than SLOW_TEST_S fails, so the default run stays short.
"""

from __future__ import annotations

import importlib.metadata
import os
import sys
from pathlib import Path

import pytest

# Figures in tests render off-screen.
os.environ.setdefault("MPLBACKEND", "Agg")

_TESTS_DIR = Path(__file__).resolve().parent
# Five times the slowest default-run test; GFM_SLOW_TEST_S overrides it (0: no limit, e.g. on a busy machine).
SLOW_TEST_S = float(os.environ.get("GFM_SLOW_TEST_S", "30"))
# Test files or node ids (relative to tests/) that take seconds each; folders end with "/".
_SLOW = (
    "tile_drivers_validation/",
    "storm_tide_product_validation/validate_tide_correction.py::test_gauge_in_the_next_fjord_does_not_correct_the_point",
    "calibration_variants_validation/validate_parallel_model_runs.py::test_pool_and_sequential_runs_write_the_same_rasters",
)

# Shared-mount retry pauses, zeroed in every test: a missing test file must not cost seconds.
_RETRY_PAUSES = {
    "config_utils": {"RETRY_DELAY_S": 0.0, "UNREACHABLE_BACKOFF_S": ()},
    "retry_io": {"RETRY_DELAY_S": 0.0},
    "tiles": {"_RASTER_OPEN_RETRY_DELAY_S": 0.0},
}


def _hydromt_sfincs_major() -> int:
    try:
        return int(importlib.metadata.version("hydromt_sfincs").split(".")[0])
    except (importlib.metadata.PackageNotFoundError, ValueError):
        return 0


# sfincs_tiles/ uses the hydromt_sfincs 2.x API; some gfm installs carry an
# unrelated 1.x copy, which imports fine but lacks the modules these tests need.
_HAS_HYDROMT_SFINCS = _hydromt_sfincs_major() >= 2

_NEEDS_DATA = {
    "sfincs_antimeridian_validation/validate_antimeridian_handling.py",
    "sfincs_synthetic_end_to_end/test_sfincs_smoke.py",
}


def _rel(path: Path) -> str:
    return path.resolve().relative_to(_TESTS_DIR).as_posix()


def _is_sfincs_test(path: Path) -> bool:
    return _rel(path).startswith("sfincs_")


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    """Skip collecting sfincs_* tests when hydromt_sfincs is not importable."""
    try:
        if not _HAS_HYDROMT_SFINCS and _is_sfincs_test(collection_path):
            return True
    except ValueError:  # outside tests/
        pass
    return None


@pytest.fixture(autouse=True)
def _no_retry_pauses(monkeypatch: pytest.MonkeyPatch) -> None:
    for module_name, values in _RETRY_PAUSES.items():
        module = sys.modules.get(module_name)
        for attr, value in values.items():
            if module is not None and hasattr(module, attr):
                monkeypatch.setattr(module, attr, value)


@pytest.fixture
def tmp_dir(tmp_path: Path) -> Path:
    """Alias for `tmp_path`: scripts' own `main()` passes a temp dir positionally as `tmp_dir`."""
    return tmp_path


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Attach needs_sfincs / needs_data / slow markers by file location."""
    for item in items:
        path = Path(str(item.fspath))
        try:
            rel = _rel(path)
        except ValueError:
            continue
        if rel.startswith("sfincs_"):
            item.add_marker(pytest.mark.needs_sfincs)
        if rel in _NEEDS_DATA:
            item.add_marker(pytest.mark.needs_data)
        node = f"{rel}::{item.name}"
        if any(node.startswith(s) if s.endswith("/") else node == s or rel == s for s in _SLOW):
            item.add_marker(pytest.mark.slow)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    """Fail a passing test outside `slow` and `needs_data` that ran longer than SLOW_TEST_S (wall clock)."""
    outcome = yield
    report = outcome.get_result()
    if (report.when == "call" and report.passed and 0 < SLOW_TEST_S < call.duration
            and item.get_closest_marker("slow") is None and item.get_closest_marker("needs_data") is None):
        report.outcome = "failed"
        report.longrepr = (f"took {call.duration:.1f} s, over the {SLOW_TEST_S:g} s of the default run: "
                           "make it faster or list it in tests/conftest.py _SLOW (GFM_SLOW_TEST_S=0 on a busy machine)")
