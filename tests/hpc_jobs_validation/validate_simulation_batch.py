"""run_simulation_batch.py: one process per tile and stage, hops and stages in order, out-of-memory tiles repeated alone."""

import sys
import threading
import time
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "snakemake_workflow" / "scripts"))
import run_simulation_batch as batch  # noqa: E402

OOM = "eikonal_runner.TileOutOfMemoryError: tile 7: out of memory in the solve"


def _run(tmp_path, monkeypatch, solve, triples="7,RP100,SLR_0,0,solve\n8,RP100,SLR_0,0,solve\n7,RP250,SLR_0,0,solve\n",
         workers: int = 1) -> tuple[list, Path, int]:
    config, triples_file, fail_log = tmp_path / "c.yml", tmp_path / "t.csv", tmp_path / "fail.txt"
    out = tmp_path / "out"
    config.write_text(yaml.safe_dump({"simulation": {"model_outputs": str(out)}}))
    triples_file.write_text(triples)
    marker = out / "oom_tiles" / "7.txt"
    marker.parent.mkdir(parents=True)
    marker.write_text("MemoryError")
    calls = []
    lock = threading.Lock()

    def run_tile(_python, _config, tile_id, stage, events, _timeout):
        with lock:
            calls.append((tile_id, stage, list(events)))
        code, err, *stdout = solve(tile_id, marker, calls, stage)  # stdout: the lines of the events it ended
        if code == 0:
            stdout = ["".join(f"tile {tile_id} {s}: solved (1.0 s)\n" for s in events)]
        return tile_id, events, code, 1.0, "".join(stdout), err

    monkeypatch.setattr(batch, "_run_tile", run_tile)
    monkeypatch.setattr(sys, "argv", ["x", "--triples-file", str(triples_file), "--config", str(config),
                                      "--workers", str(workers), "--fail-log", str(fail_log)])
    rc = 0
    try:
        batch.main()
    except SystemExit as exc:
        rc = exc.code
    return calls, fail_log, rc


def test_a_tile_runs_its_events_of_a_stage_in_one_process(tmp_path, monkeypatch) -> None:
    calls, fail_log, rc = _run(tmp_path, monkeypatch, lambda *_: (0, ""))
    assert calls == [("7", "solve", ["RP100_SLR_0", "RP250_SLR_0"]), ("8", "solve", ["RP100_SLR_0"])]
    assert rc == 0 and not fail_log.exists()


@pytest.mark.parametrize("stage", ["solve", "update"])
def test_out_of_memory_tile_runs_again_alone_without_marker(tmp_path, monkeypatch, stage) -> None:
    def solve(tile_id, marker, calls, _stage):
        if tile_id == "7" and len(calls) == 1:
            return 1, f"FAILED RP100_SLR_0: TileOutOfMemoryError: x\nFAILED RP250_SLR_0: x\n{OOM}"
        assert not (tile_id == "7" and marker.exists()), "the retry must run without the marker"
        return 0, ""

    triples = f"7,RP100,SLR_0,0,{stage}\n8,RP100,SLR_0,0,{stage}\n7,RP250,SLR_0,0,{stage}\n"
    calls, fail_log, rc = _run(tmp_path, monkeypatch, solve, triples=triples)
    assert calls[2:] == [("7", stage, ["RP100_SLR_0", "RP250_SLR_0"])]
    assert rc == 0 and not fail_log.exists()


def test_second_out_of_memory_fails_the_batch(tmp_path, monkeypatch) -> None:
    calls, fail_log, rc = _run(tmp_path, monkeypatch, lambda t, *_: (-9, "") if t == "7" else (0, ""))
    assert len(calls) == 3 and rc == 1
    assert fail_log.read_text().splitlines() == ["7 RP100 SLR_0 solve", "7 RP250 SLR_0 solve"]


def test_other_failures_and_timeouts_are_not_repeated(tmp_path, monkeypatch) -> None:
    def solve(tile_id, *_):
        return (batch._TIMED_OUT, "TIMEOUT") if tile_id == "8" else (1, "FAILED RP100_SLR_0: ValueError: bad CRS")

    calls, fail_log, rc = _run(tmp_path, monkeypatch, solve)
    assert len(calls) == 2 and rc == 1
    assert sorted(fail_log.read_text().splitlines()) == ["7 RP100 SLR_0 solve", "7 RP250 SLR_0 solve",
                                                         "8 RP100 SLR_0 solve"]


def _ordered_run(tmp_path, monkeypatch, triples: str) -> tuple[list, dict, int]:
    # Every (tile, stage) process with the (tile, stage) processes that had finished when it started;
    # tile 7's first process is slow, so a step that does not wait for it starts while it runs.
    finished, seen_at_start, lock = set(), {}, threading.Lock()

    def solve(tile_id, _marker, _calls, stage):
        with lock:
            seen_at_start[(tile_id, stage)] = set(finished)
        if (tile_id, stage) == ("7", "solve"):
            time.sleep(0.2)
        with lock:
            finished.add((tile_id, stage))
        return 0, ""

    calls, _, rc = _run(tmp_path, monkeypatch, solve, triples=triples, workers=3)
    return calls, seen_at_start, rc


def test_a_hops_updates_start_only_after_all_its_first_solves_have_finished(tmp_path, monkeypatch) -> None:
    triples = "6,RP100,SLR_0,0,update\n7,RP100,SLR_0,0,solve\n6,RP100,SLR_0,0,solve\n7,RP100,SLR_0,0,update\n"
    calls, seen_at_start, rc = _ordered_run(tmp_path, monkeypatch, triples)
    assert rc == 0 and [c[1] for c in calls] == ["solve", "solve", "update", "update"]
    assert {("6", "solve"), ("7", "solve")} <= seen_at_start[("6", "update")]


def test_a_hop_starts_only_after_the_lower_hops_updates_have_finished(tmp_path, monkeypatch) -> None:
    triples = ("9,RP100,SLR_0,2,solve\n8,RP100,SLR_0,1,update\n7,RP100,SLR_0,0,solve\n8,RP100,SLR_0,1,solve\n"
               "6,RP100,SLR_0,0,update\n7,RP100,SLR_0,0,update\n6,RP100,SLR_0,0,solve\n")
    calls, seen_at_start, rc = _ordered_run(tmp_path, monkeypatch, triples)
    runs = [(c[0], c[1]) for c in calls]
    assert rc == 0 and set(runs[:2]) == {("6", "solve"), ("7", "solve")}
    assert set(runs[2:4]) == {("6", "update"), ("7", "update")}
    assert runs[4:] == [("8", "solve"), ("8", "update"), ("9", "solve")]
    assert {("6", "update"), ("7", "update")} <= seen_at_start[("8", "solve")]
    assert ("8", "update") in seen_at_start[("9", "solve")]


@pytest.mark.parametrize("row", ["7,RP100,SLR_0,0,final", "7,RP100,SLR_0,0"])
def test_a_triples_row_without_a_known_stage_is_refused(tmp_path, row) -> None:
    path = tmp_path / "t.csv"
    path.write_text(f"6,RP100,SLR_0,0,solve\n{row}\n")
    with pytest.raises(ValueError, match="hop_distance,stage"):
        batch.read_triples(path)


def test_a_tile_process_gets_its_stage_and_its_events_as_separate_words(monkeypatch) -> None:
    import subprocess

    calls = []
    monkeypatch.setattr(batch.subprocess, "run",
                        lambda cmd, **kw: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    batch._run_tile("py", "c.yml", "7", "update", ["RP100_SLR_0", "RP10_SLR_500"], 60.0)
    assert calls[0][-7:] == ["--tile-id", "7", "--stage", "update", "--events", "RP100_SLR_0", "RP10_SLR_500"]


def test_failed_scenarios_are_those_the_process_did_not_print_done() -> None:
    scenarios = ["RP10_SLR_0", "RP100_SLR_0", "RP250_SLR_0"]
    stdout = "tile 7 RP10_SLR_0: solved (3.0 s)\ntile 7 RP100_SLR_0: current\n"
    assert batch.failed_scenarios(0, "", scenarios) == []
    assert batch.failed_scenarios(1, stdout, scenarios) == ["RP250_SLR_0"]
    assert batch.failed_scenarios(batch._TIMED_OUT, "", scenarios) == scenarios


def test_an_output_left_by_an_earlier_run_does_not_count_after_a_crash(tmp_path, monkeypatch) -> None:
    stale = tmp_path / "out" / "7" / "results" / "solve" / "waterdepth_RP250_SLR_0.tif"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")

    def solve(tile_id, *_):  # tile 7 ends RP100, then dies before RP250
        return (1, "Segmentation fault", "tile 7 RP100_SLR_0: solved (1.0 s)\n") if tile_id == "7" else (0, "")

    _, fail_log, rc = _run(tmp_path, monkeypatch, solve)
    assert rc == 1 and fail_log.read_text().splitlines() == ["7 RP250 SLR_0 solve"]


@pytest.mark.parametrize(("code", "stderr", "expected"), [
    (-9, "", True), (137, "", True), (1, OOM, True), (1, "numpy.core._exceptions._ArrayMemoryError: x", True),
    (1, "FileNotFoundError", False), (0, "", False), (batch._TIMED_OUT, "", False)])
def test_memory_failures_are_told_apart(code, stderr, expected) -> None:
    assert batch.ran_out_of_memory(code, stderr) is expected
