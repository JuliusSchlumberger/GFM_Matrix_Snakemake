"""configure_logging puts the src modules' INFO messages on stdout; without it only their warnings show."""

import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
# An entry point in miniature, run in its own interpreter: pytest's log capture would hide the output.
ENTRY_POINT = """
import logging, sys
sys.path.insert(0, {src!r})
{setup}
from eikonal_runner import log_simulation_progress
log_simulation_progress({tmp!r}, {tmp!r}, {tmp!r}, [], 1)
logging.getLogger("tiles").warning("a src warning")
"""
PROGRESS = "[tile progress] 0 simulated, 0 OOM'd, 0 no-stations, 0 still running (of 0 total tiles)"


def _run(tmp_path: Path, setup: str) -> subprocess.CompletedProcess:
    code = ENTRY_POINT.format(src=str(SRC), tmp=str(tmp_path), setup=setup)
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    return res


def test_configure_logging_prints_src_info_and_warnings_to_stdout_as_plain_text(tmp_path: Path) -> None:
    res = _run(tmp_path, "from logs import configure_logging; configure_logging()")
    assert res.stdout.splitlines()[-2:] == [PROGRESS, "a src warning"]


def test_without_configure_logging_src_warnings_still_show_on_stderr(tmp_path: Path) -> None:
    res = _run(tmp_path, "")
    assert PROGRESS not in res.stdout + res.stderr
    assert "a src warning" in res.stderr.splitlines()
