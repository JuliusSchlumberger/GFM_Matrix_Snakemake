"""run_simulation_batch.py: solves that ran out of memory are repeated alone."""

import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "snakemake_workflow" / "scripts"))
import run_simulation_batch as batch  # noqa: E402

OOM = "eikonal_runner.TileOutOfMemoryError: tile 7: out of memory in the solve"


def _run(tmp_path, monkeypatch, solve) -> tuple[list, Path, int]:
    config, triples, fail_log = tmp_path / "c.yml", tmp_path / "t.csv", tmp_path / "fail.txt"
    config.write_text(yaml.safe_dump({"simulation": {"model_outputs": str(tmp_path / "out")}}))
    triples.write_text("7,RP100,SLR_0\n8,RP100,SLR_0\n7,RP250,SLR_0\n")
    marker = tmp_path / "out" / "oom_tiles" / "7.txt"
    marker.parent.mkdir(parents=True)
    marker.write_text("MemoryError")
    calls = []

    def run_one(_python, _config, tile_id, rp, slr, _timeout):
        calls.append((tile_id, rp))
        code, err = solve(tile_id, rp, marker, calls)
        return tile_id, rp, slr, code, 1.0, "", err

    monkeypatch.setattr(batch, "_run_one", run_one)
    monkeypatch.setattr(sys, "argv", ["x", "--triples-file", str(triples), "--config", str(config), "--workers", "1",
                                      "--fail-log", str(fail_log)])
    rc = 0
    try:
        batch.main()
    except SystemExit as exc:
        rc = exc.code
    return calls, fail_log, rc


def test_out_of_memory_solves_run_again_alone_without_marker(tmp_path, monkeypatch) -> None:
    def solve(tile_id, _rp, marker, calls):
        return (1, OOM) if tile_id == "7" and (marker.exists() or len(calls) <= 3) else (0, "")

    calls, fail_log, rc = _run(tmp_path, monkeypatch, solve)
    assert calls[3:] == [("7", "RP100"), ("7", "RP250")]
    assert rc == 0 and not fail_log.exists()


def test_second_out_of_memory_fails_the_batch(tmp_path, monkeypatch) -> None:
    calls, fail_log, rc = _run(tmp_path, monkeypatch, lambda t, *_: (-9, "") if t == "7" else (0, ""))
    assert len(calls) == 5 and rc == 1
    assert fail_log.read_text().splitlines() == ["7 RP100 SLR_0", "7 RP250 SLR_0"]


def test_other_failures_and_timeouts_are_not_repeated(tmp_path, monkeypatch) -> None:
    def solve(tile_id, *_):
        return (batch._TIMED_OUT, "TIMEOUT") if tile_id == "8" else (1, "ValueError: bad CRS")

    calls, fail_log, rc = _run(tmp_path, monkeypatch, solve)
    assert len(calls) == 3 and rc == 1 and len(fail_log.read_text().splitlines()) == 3


@pytest.mark.parametrize(("code", "stderr", "expected"), [
    (-9, "", True), (137, "", True), (1, OOM, True), (1, "numpy.core._exceptions._ArrayMemoryError: x", True),
    (1, "FileNotFoundError", False), (0, "", False), (batch._TIMED_OUT, "", False)])
def test_memory_failures_are_told_apart(code, stderr, expected) -> None:
    assert batch.ran_out_of_memory(code, stderr) is expected
