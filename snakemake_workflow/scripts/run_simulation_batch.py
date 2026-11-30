"""Run one simulation HPC batch of (tile, RP, SLR) triples concurrently.

Each triple is a separate run_eikonal_cli.py subprocess; up to --workers run at
once. Each eikonal solve is single-threaded numba, so N workers on N cpus is not
oversubscription. A failed triple is logged to --fail-log and does not abort the
batch. Triples that ran out of memory are solved again after the others, one at a
time with the job's whole memory; only a second failure counts.

--timeout-min: a shared-mount hang on a compute node can block run_eikonal_cli.py's
first `open(args.config)` indefinitely without raising (so retry_transient_io
cannot help); the timeout turns that into a logged failure that the next resume
dispatch retries.

Usage:
    python run_simulation_batch.py --triples-file batch_000_triples.csv \\
        --config resolved_config.yml --workers 24 --fail-log failures.txt
"""

from __future__ import annotations

import argparse
import csv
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


def ran_out_of_memory(code: int | str, stderr: str) -> bool:
    """Return True if a solve died of memory (also one refused over a marker set by another triple)."""
    return code in _KILLED or "TileOutOfMemoryError" in stderr or "MemoryError" in stderr


def _run_one(python_exe: str, config_path: str, tile_id: str, rp: str, slr: str, timeout_s: float):
    cmd = [
        python_exe, str(RUNNER),
        "--config", config_path,
        "--tile-id", tile_id, "--return-period", rp, "--waterlevel-name", slr,
    ]
    t0 = time.time()
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        elapsed = time.time() - t0
        return tile_id, rp, slr, result.returncode, elapsed, result.stdout.strip(), result.stderr.strip()
    except subprocess.TimeoutExpired as exc:
        elapsed = time.time() - t0
        out = (exc.stdout or b"").decode("utf-8", "replace").strip() if isinstance(exc.stdout, bytes) else (exc.stdout or "").strip()
        return (tile_id, rp, slr, _TIMED_OUT, elapsed, out,
                f"TIMEOUT after {timeout_s:.0f}s (likely a hung shared-mount read on this node - see module docstring)")


def main() -> None:
    """Run this batch's triples; exit 1 if any failed or timed out."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--triples-file", required=True, help="CSV, no header: tile_id,return_period,waterlevel_name per line")
    parser.add_argument("--config", required=True, help="path to a fully-resolved config.yml (e.g. resolved_config.yml)")
    parser.add_argument("--workers", type=int, default=None, help="default: every core this process may use (the job's allocation)")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--fail-log", default=None, help="path to append 'tile_id rp slr' lines for any failed triple")
    parser.add_argument(
        "--timeout-min", type=float, default=20.0,
        help="hard per-triple wall-clock limit (minutes) - a triple that exceeds this is killed and logged as "
             "failed rather than silently hanging the whole batch (see module docstring). Set well above the "
             "slowest real solve this batch's tiles need, not just the median case.",
    )
    args = parser.parse_args()
    args.workers = args.workers or available_cpus()

    triples: list[tuple[str, str, str]] = []
    with open(args.triples_file, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row:
                continue
            triples.append((row[0], row[1], row[2]))
    print(f"{len(triples)} (tile_id, return_period, waterlevel_name) triple(s) in this batch, {args.workers} worker(s)", flush=True)

    n_ok = n_fail = n_timeout = n_done = 0
    timeout_s = args.timeout_min * 60.0
    t_batch0 = time.time()

    def record(result: tuple) -> None:
        nonlocal n_ok, n_fail, n_timeout, n_done
        tile_id, rp, slr, code, elapsed, out, err = result
        n_done += 1
        status = "OK" if code == 0 else ("TIMEOUT" if code == _TIMED_OUT else "FAIL")
        if code == 0:
            n_ok += 1
        else:
            n_fail += 1
            n_timeout += code == _TIMED_OUT
            if args.fail_log:
                with open(args.fail_log, "a", encoding="utf-8") as f:
                    f.write(f"{tile_id} {rp} {slr}\n")
        last_line = out.splitlines()[-1] if out else ""
        print(f"[{n_done}/{len(triples)}] [{status}] tile={tile_id} rp={rp} slr={slr} ({elapsed:.0f}s): {last_line}", flush=True)
        if code != 0:
            err_line = err.splitlines()[-1] if err else "(empty stderr)"
            print(f"  stderr: {err_line}", flush=True)

    out_of_memory = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(_run_one, args.python, args.config, tile_id, rp, slr, timeout_s)
            for tile_id, rp, slr in triples
        ]
        for fut in as_completed(futures):
            result = fut.result()
            if ran_out_of_memory(result[3], result[6]):
                out_of_memory.append(result[:3])
                print(f"  out of memory, to be solved alone: tile={result[0]} rp={result[1]} slr={result[2]}", flush=True)
            else:
                record(result)

    if out_of_memory:
        with open(args.config, encoding="utf-8") as f:
            oom_dir = Path(yaml.safe_load(f)["simulation"]["model_outputs"]) / "oom_tiles"
        # A marker fails every later solve of its tile; a solve that fails alone sets it again.
        for tile_id in sorted({t for t, _, _ in out_of_memory}):
            oom_marker_path(oom_dir, tile_id).unlink(missing_ok=True)
        for tile_id, rp, slr in sorted(out_of_memory):
            record(_run_one(args.python, args.config, tile_id, rp, slr, timeout_s))

    print(f"\nBatch done in {time.time() - t_batch0:.0f}s: {n_ok} ok, {n_fail} failed "
          f"({n_timeout} of those were timeouts), {len(triples)} total", flush=True)
    if n_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
