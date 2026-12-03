"""Run one simulation HPC batch of (tile, RP, SLR) triples, one process per tile.

Each tile's scenarios run in one run_eikonal_cli.py process, so what they share is read once;
up to --workers tiles run at once. Each eikonal solve is single-threaded numba, so N workers on
N cpus is not oversubscription. Tiles start in the order of the triples file (the generator puts
the largest first). An optional fourth column holds the tile's hop distance: hops run in
ascending order, each only after the previous one has finished, because a hop>=1 tile is seeded
from its lower-hop neighbours' outputs. A failed scenario is logged to --fail-log and does not
abort the batch. Tiles that ran out of memory are solved again after the others of their hop,
one at a time with the job's whole memory; only a second failure counts.

--timeout-min: a shared-mount hang on a compute node can block run_eikonal_cli.py's
first `open(args.config)` indefinitely without raising (so retry_transient_io
cannot help); the timeout, per scenario of a tile, turns that into a logged failure that the
next resume dispatch retries.

Usage:
    python run_simulation_batch.py --triples-file batch_000_triples.csv \\
        --config resolved_config.yml --workers 24 --fail-log failures.txt
"""

from __future__ import annotations

import argparse
import csv
import os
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

RUNNER = Path(__file__).resolve().parent / "run_eikonal_cli.py"

# The kernel's out-of-memory killer: SIGKILL as a signal, or as a shell's exit code.
_KILLED = (-9, 137)
_TIMED_OUT = "timeout"
_FAILED_LINE = re.compile(r"^FAILED (\S+):", flags=re.MULTILINE)


def ran_out_of_memory(code: int | str, stderr: str) -> bool:
    """Return True if a solve died of memory (also one refused over a marker set by another scenario)."""
    return code in _KILLED or "TileOutOfMemoryError" in stderr or "MemoryError" in stderr


def read_triples(path: str | Path) -> list[tuple[int, str, list[str]]]:
    """Return (hop, tile_id, scenarios) per tile of a triples file, hops ascending, tiles in file order."""
    tiles: dict[str, tuple[int, list[str]]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row:
                continue
            hop = int(row[3]) if len(row) > 3 else 0
            tiles.setdefault(row[0], (hop, []))[1].append(f"{row[1]}_{row[2]}")
    order = {tile_id: i for i, tile_id in enumerate(tiles)}
    return sorted(((hop, tile_id, scenarios) for tile_id, (hop, scenarios) in tiles.items()),
                  key=lambda t: (t[0], order[t[1]]))


def _run_tile(python_exe: str, config_path: str, tile_id: str, scenarios: list[str], timeout_s: float):
    cmd = [python_exe, str(RUNNER), "--config", config_path, "--tile-id", tile_id, "--scenarios", ",".join(scenarios)]
    t0 = time.time()
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        return tile_id, scenarios, result.returncode, time.time() - t0, result.stdout.strip(), result.stderr.strip()
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or b"").decode("utf-8", "replace").strip() if isinstance(exc.stdout, bytes) else (exc.stdout or "").strip()
        return (tile_id, scenarios, _TIMED_OUT, time.time() - t0, out,
                f"TIMEOUT after {timeout_s:.0f}s (likely a hung shared-mount read on this node - see module docstring)")


def failed_scenarios(code, stderr: str, scenarios: list[str], output_for) -> list[str]:
    """Return the scenarios of a finished tile process without a result.

    Those it reported as FAILED, and, when it did not end normally, those without an output.
    """
    if code == 0:
        return []
    reported = set(_FAILED_LINE.findall(stderr))
    return [s for s in scenarios if s in reported or not os.path.exists(output_for(s))]


def main() -> None:
    """Run this batch's tiles; exit 1 if any scenario failed or timed out."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--triples-file", required=True,
                        help="CSV, no header: tile_id,return_period,waterlevel_name[,hop_distance] per line")
    parser.add_argument("--config", required=True, help="path to a fully-resolved config.yml (e.g. resolved_config.yml)")
    parser.add_argument("--workers", type=int, default=None, help="default: every core this process may use (the job's allocation)")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--fail-log", default=None, help="path to append 'tile_id rp slr' lines for any failed scenario")
    parser.add_argument(
        "--timeout-min", type=float, default=20.0,
        help="hard wall-clock limit (minutes) per scenario of a tile - a tile process that exceeds it is killed "
             "and its unfinished scenarios logged as failed rather than silently hanging the whole batch (see "
             "module docstring). Set well above the slowest real solve this batch's tiles need.",
    )
    args = parser.parse_args()
    args.workers = args.workers or available_cpus()

    with open(args.config, encoding="utf-8") as f:
        model_outputs = Path(yaml.safe_load(f)["simulation"]["model_outputs"])
    tiles = read_triples(args.triples_file)
    n_scenarios = sum(len(s) for _, _, s in tiles)
    print(f"{n_scenarios} (tile_id, return_period, waterlevel_name) triple(s) of {len(tiles)} tile(s) in this batch, "
          f"{args.workers} worker(s)", flush=True)

    n_ok = n_fail = n_timeout = n_done = 0
    t_batch0 = time.time()

    def record(result: tuple) -> None:
        nonlocal n_ok, n_fail, n_timeout, n_done
        tile_id, scenarios, code, elapsed, out, err = result
        failed = failed_scenarios(code, err, scenarios,
                                  lambda s: model_outputs / tile_id / "results" / f"waterdepth_{s}.tif")
        n_done += len(scenarios)
        n_fail += len(failed)
        n_ok += len(scenarios) - len(failed)
        n_timeout += len(failed) if code == _TIMED_OUT else 0
        if failed and args.fail_log:
            with open(args.fail_log, "a", encoding="utf-8") as f:
                f.writelines(f"{tile_id} {s.split('_', 1)[0]} {s.split('_', 1)[1]}\n" for s in failed)
        status = "OK" if not failed else ("TIMEOUT" if code == _TIMED_OUT else "FAIL")
        print(f"[{n_done}/{n_scenarios}] [{status}] tile={tile_id}: {len(scenarios) - len(failed)}/{len(scenarios)} "
              f"scenario(s) ok ({elapsed:.0f}s)", flush=True)
        if failed:
            err_line = err.splitlines()[-1] if err else "(empty stderr)"
            print(f"  failed: {','.join(failed)}; stderr: {err_line}", flush=True)

    for hop in sorted({hop for hop, _, _ in tiles}):
        hop_tiles = [(tile_id, scenarios) for h, tile_id, scenarios in tiles if h == hop]
        out_of_memory = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_run_tile, args.python, args.config, tile_id, scenarios,
                                   args.timeout_min * 60.0 * len(scenarios))
                       for tile_id, scenarios in hop_tiles]
            for fut in as_completed(futures):
                result = fut.result()
                tile_id, scenarios, code, _, _, err = result
                if code != 0 and ran_out_of_memory(code, err):
                    left = failed_scenarios(code, err, scenarios,
                                            lambda s: model_outputs / tile_id / "results" / f"waterdepth_{s}.tif")
                    left = left or scenarios
                    n_done += len(scenarios) - len(left)
                    n_ok += len(scenarios) - len(left)
                    out_of_memory.append((tile_id, left))
                    print(f"  out of memory, to be solved alone: tile={tile_id} ({len(left)} scenario(s))", flush=True)
                else:
                    record(result)
        # A marker fails every later solve of its tile; a tile that fails alone sets it again.
        for tile_id, scenarios in out_of_memory:
            oom_marker_path(model_outputs / "oom_tiles", tile_id).unlink(missing_ok=True)
            record(_run_tile(args.python, args.config, tile_id, scenarios, args.timeout_min * 60.0 * len(scenarios)))

    print(f"\nBatch done in {time.time() - t_batch0:.0f}s: {n_ok} ok, {n_fail} failed "
          f"({n_timeout} of those were timeouts), {n_scenarios} total", flush=True)
    if n_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
