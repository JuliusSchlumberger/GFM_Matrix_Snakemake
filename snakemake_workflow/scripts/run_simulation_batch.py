"""Run one simulation HPC batch of (tile, event, SLR, hop, stage) items, one process per tile and stage.

Each tile's events of one stage run in one run_eikonal_cli.py process, so what they share is read
once; up to --workers tiles run at once. Each eikonal solve is single-threaded numba, so N workers
on N cpus is not oversubscription. The batch runs its hops in ascending order and, within a hop,
every tile's first solves (stage "solve") before any update (stage "update"), each step only after
the previous one has finished: an update takes its same-hop partners' first solves, and a hop>=1
first solve its lower-hop partners' updated (final) depths. A batch holding only some of a hop's
tiles relies on its job wave for that order (generate_hpc_simulation_jobs.py). Tiles start in the
order of the triples file (the generator puts the largest first). A failed event is logged to
--fail-log and does not abort the batch. An event counts as done only when its tile process printed
it done (run_eikonal_cli.py's "tile <id> <event>: <outcome>"): after a crash or a timeout, an output
an earlier run left does not count. Tiles that ran out of memory are run again after the others of
their hop and stage, one at a time with the job's whole memory; only a second failure counts.

--timeout-min: a shared-mount hang on a compute node can block run_eikonal_cli.py's
first `open(args.config)` indefinitely without raising (so retry_transient_io
cannot help); the timeout, per event of a tile, turns that into a logged failure that the
next resume dispatch retries.

Usage:
    python run_simulation_batch.py --triples-file batch_000_triples.csv \\
        --config resolved_config.yml --workers 24 --fail-log failures.txt
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from eikonal_runner import oom_marker_path  # noqa: E402
from process_pool import available_cpus  # noqa: E402
from run_eikonal_cli import STAGES  # noqa: E402

RUNNER = Path(__file__).resolve().parent / "run_eikonal_cli.py"

# The kernel's out-of-memory killer: SIGKILL as a signal, or as a shell's exit code.
_KILLED = (-9, 137)
_TIMED_OUT = "timeout"
_DONE_LINE = re.compile(r"^tile \S+ (\S+): ", flags=re.MULTILINE)


def ran_out_of_memory(code: int | str, stderr: str) -> bool:
    """Return True if a solve died of memory (also one refused over a marker set by another event)."""
    return code in _KILLED or "TileOutOfMemoryError" in stderr or "MemoryError" in stderr


def read_triples(path: str | Path) -> list[tuple[int, str, str, list[str]]]:
    """Return (hop, stage, tile_id, events) per tile and stage of a triples file, in run order.

    Hops ascending, a hop's solve stage before its update stage, tiles in file order.
    """
    runs: dict[tuple[str, str], tuple[int, list[str]]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row:
                continue
            if len(row) != 5 or row[4] not in STAGES:
                raise ValueError(f"{path}: row {row} is not tile_id,event,waterlevel_name,hop_distance,stage "
                                 f"with a stage of {STAGES}")
            tile_id, event, waterlevel_name, hop, stage = row
            runs.setdefault((tile_id, stage), (int(hop), []))[1].append(f"{event}_{waterlevel_name}")
    order = {key: i for i, key in enumerate(runs)}
    return sorted(((hop, stage, tile_id, events) for (tile_id, stage), (hop, events) in runs.items()),
                  key=lambda r: (r[0], STAGES.index(r[1]), order[(r[2], r[1])]))


def _run_tile(python_exe: str, config_path: str, tile_id: str, stage: str, events: list[str], timeout_s: float):
    cmd = [python_exe, str(RUNNER), "--config", config_path, "--tile-id", tile_id, "--stage", stage,
           "--events", *events]
    t0 = time.time()
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        return tile_id, events, result.returncode, time.time() - t0, result.stdout.strip(), result.stderr.strip()
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or b"").decode("utf-8", "replace").strip() if isinstance(exc.stdout, bytes) else (exc.stdout or "").strip()
        return (tile_id, events, _TIMED_OUT, time.time() - t0, out,
                f"TIMEOUT after {timeout_s:.0f}s (likely a hung shared-mount read on this node - see module docstring)")


def failed_scenarios(code, stdout: str, scenarios: list[str]) -> list[str]:
    """Return the events of an ended tile process that it did not print done."""
    if code == 0:
        return []
    done = set(_DONE_LINE.findall(stdout))
    return [s for s in scenarios if s not in done]


def main() -> None:
    """Run this batch's tiles; exit 1 if any event failed or timed out."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--triples-file", required=True,
                        help="CSV, no header: tile_id,event,waterlevel_name,hop_distance,stage per line")
    parser.add_argument("--config", required=True, help="path to a fully-resolved config.yml (e.g. resolved_config.yml)")
    parser.add_argument("--workers", type=int, default=None, help="default: every core this process may use (the job's allocation)")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--fail-log", default=None,
                        help="path to append 'tile_id event waterlevel_name stage' lines for any failed event")
    parser.add_argument(
        "--timeout-min", type=float, default=20.0,
        help="hard wall-clock limit (minutes) per event of a tile - a tile process that exceeds it is killed "
             "and its unfinished events logged as failed rather than silently hanging the whole batch (see "
             "module docstring). Set well above the slowest real solve this batch's tiles need.",
    )
    args = parser.parse_args()
    args.workers = args.workers or available_cpus()

    with open(args.config, encoding="utf-8") as f:
        model_outputs = Path(yaml.safe_load(f)["simulation"]["model_outputs"])
    runs = read_triples(args.triples_file)
    n_items = sum(len(events) for *_, events in runs)
    print(f"{n_items} (tile, event, SLR, stage) item(s) of {len({r[2] for r in runs})} tile(s) in this batch, "
          f"{args.workers} worker(s)", flush=True)

    n_ok = n_fail = n_timeout = n_done = 0
    t_batch0 = time.time()

    def record(stage: str, result: tuple) -> None:
        nonlocal n_ok, n_fail, n_timeout, n_done
        tile_id, events, code, elapsed, out, err = result
        failed = failed_scenarios(code, out, events)
        n_done += len(events)
        n_fail += len(failed)
        n_ok += len(events) - len(failed)
        n_timeout += len(failed) if code == _TIMED_OUT else 0
        if failed and args.fail_log:
            with open(args.fail_log, "a", encoding="utf-8") as f:
                f.writelines(f"{tile_id} {s.split('_', 1)[0]} {s.split('_', 1)[1]} {stage}\n" for s in failed)
        status = "OK" if not failed else ("TIMEOUT" if code == _TIMED_OUT else "FAIL")
        print(f"[{n_done}/{n_items}] [{status}] tile={tile_id} {stage}: {len(events) - len(failed)}/{len(events)} "
              f"event(s) ok ({elapsed:.0f}s)", flush=True)
        if failed:
            err_line = err.splitlines()[-1] if err else "(empty stderr)"
            print(f"  failed: {','.join(failed)}; stderr: {err_line}", flush=True)

    steps = sorted({(hop, stage) for hop, stage, _, _ in runs}, key=lambda s: (s[0], STAGES.index(s[1])))
    for hop, stage in steps:
        step_tiles = [(tile_id, events) for h, s, tile_id, events in runs if (h, s) == (hop, stage)]
        print(f"--- hop {hop} {stage}: {len(step_tiles)} tile(s)", flush=True)
        out_of_memory = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_run_tile, args.python, args.config, tile_id, stage, events,
                                   args.timeout_min * 60.0 * len(events))
                       for tile_id, events in step_tiles]
            for fut in as_completed(futures):
                result = fut.result()
                tile_id, events, code, _, out, err = result
                if code != 0 and ran_out_of_memory(code, err):
                    left = failed_scenarios(code, out, events) or events
                    n_done += len(events) - len(left)
                    n_ok += len(events) - len(left)
                    out_of_memory.append((tile_id, left))
                    print(f"  out of memory, to be run alone: tile={tile_id} {stage} ({len(left)} event(s))", flush=True)
                else:
                    record(stage, result)
        # A marker fails every later solve of its tile; a tile that fails alone sets it again.
        for tile_id, events in out_of_memory:
            oom_marker_path(model_outputs / "oom_tiles", tile_id).unlink(missing_ok=True)
            record(stage, _run_tile(args.python, args.config, tile_id, stage, events,
                                    args.timeout_min * 60.0 * len(events)))

    print(f"\nBatch done in {time.time() - t_batch0:.0f}s: {n_ok} ok, {n_fail} failed "
          f"({n_timeout} of those were timeouts), {n_items} total", flush=True)
    if n_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
