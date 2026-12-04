"""The HPC jobs' run_snakemake_with_retry gives a failing snakemake call three tries, not ten."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hpc_common import retry_wrapper_lines  # noqa: E402


def test_snakemake_retry_allows_three_attempts_thirty_seconds_apart() -> None:
    assert "  local attempt=1 max_attempts=3 delay=30" in retry_wrapper_lines()


def test_a_command_that_keeps_failing_runs_three_times_and_fails(tmp_path: Path) -> None:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on PATH")
    runs = tmp_path / "runs"
    script = "\n".join(retry_wrapper_lines()).replace("delay=30", "delay=0") + (
        f'\nrun_snakemake_with_retry bash -c "echo run >> {runs.as_posix()}; exit 1"\necho "rc=$?"')
    res = subprocess.run([bash, "-c", script], capture_output=True, text=True, cwd=tmp_path)
    assert res.stdout.strip() == "rc=1"
    assert runs.read_text().split() == ["run"] * 3
