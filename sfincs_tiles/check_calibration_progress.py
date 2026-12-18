"""Report progress of a SFINCS calibration or return-period test (generate_calibration_jobs.py).

Usage:
    python check_calibration_progress.py [--base-dir-name sfincs_comparison] [--list-failed] [--watch 600]
    python check_calibration_progress.py --base-dir-name sfincs_rp_test [--list-failed] [--watch 600]
"""

from __future__ import annotations

import argparse
import getpass
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_paths import BASE_DIR_NAME, JOBS_DIR, parse_scenario  # noqa: E402
from gfm_config import read_root  # noqa: E402

STATES = ("done", "failed", "running", "stopped", "pending")


def live_job_ids() -> set[str] | None:
    """Return the ids of this user's queued and running SLURM jobs; None where squeue is not available."""
    if shutil.which("squeue") is None:
        return None
    res = subprocess.run(["squeue", "-h", "-u", getpass.getuser(), "-o", "%A"], capture_output=True, text=True)
    return set(res.stdout.split()) if res.returncode == 0 else None


def _ids(p: Path) -> list[str]:
    return [t.strip() for t in p.read_text().split() if t.strip()] if p.exists() else []


def _scenario(tile_list: Path) -> str:
    # A return-period test's lists are tiles_<job>_<scenario label>.txt, their tiles in <base>/<label>/;
    # a calibration's are tiles_<job>[_x<lanes>_<lane>].txt, their tiles in <base>/.
    parts = tile_list.stem.split("_", 2)
    label = parts[2] if len(parts) == 3 else ""
    try:
        parse_scenario(label)
    except ValueError:
        return ""
    return label


def _tile_state(out: Path, live_jobs: set[str] | None) -> tuple[str, str]:
    """Return (state, detail); a step marker whose job (run_final_tile.sh: "<step> job <id>") is gone is stopped."""
    if (out / "calibration_run.done").exists():
        return "done", ""
    if (out / "calibration_run.step").exists():
        detail = (out / "calibration_run.step").read_text().strip()
        _, _, job = detail.partition(" job ")
        if live_jobs is not None and job.isdigit() and job not in live_jobs:
            return "stopped", f"{detail} (job ended mid-step)"
        return "running", detail
    if (out / "calibration_run.failed").exists():
        last = (out / "calibration_run.failed").read_text(errors="ignore").strip().splitlines()
        return "failed", last[-1] if last else ""
    return "pending", ""


def _count_progress(base: Path, tile_lists: list[Path], live_jobs: set[str] | None = None) -> dict:
    rows: dict[str, dict[str, int]] = {}
    scenarios: dict[str, dict[str, int]] = {}
    current: dict[str, str] = {}
    failed: list[tuple[str, str]] = []
    for tile_list in tile_lists:
        label = _scenario(tile_list)
        row, tiles_dir = tile_list.stem.replace("tiles", "final"), base
        if label:
            row, tiles_dir = row.removesuffix(f"_{label}"), base / label
        counts = rows.setdefault(row, dict.fromkeys(STATES, 0))
        for tile in _ids(tile_list):
            state, detail = _tile_state(tiles_dir / tile / "outputs", live_jobs)
            counts[state] += 1
            if label:
                scenarios.setdefault(label, dict.fromkeys(STATES, 0))[state] += 1
            name = f"{label} {tile}" if label else tile
            if state == "running":
                current[row] = f"{name}: {detail}"
            elif state in ("failed", "stopped"):
                failed.append((name, detail))
    return {"rows": rows, "current": current, "failed": failed,
            "scenarios": {label: scenarios[label] for label in sorted(scenarios, key=parse_scenario)}}


def tile_progress(base: Path, list_failed: bool) -> None:
    """Print the tile counts per state of each tile job, then of each test scenario."""
    jobs = sorted((base / JOBS_DIR).glob("tiles_*.txt"))
    print(f"tile_ids.txt {'present (' + str(len(_ids(base / 'tile_ids.txt'))) + ' tiles)' if (base / 'tile_ids.txt').exists() else 'not yet'}, "
          f"tile jobs {'written (' + str(len(jobs)) + ' tile lists)' if jobs else 'not yet'}")
    if not jobs:
        return
    progress = _count_progress(base, jobs, live_job_ids())
    print("tile job   done  failed  running  stopped  pending  total   current")
    for row, n in progress["rows"].items():
        print(f"{row:9s} {n['done']:5d} {n['failed']:7d} {n['running']:8d} {n['stopped']:8d} "
              f"{n['pending']:8d} {sum(n.values()):6d}   {progress['current'].get(row, '')}")
    totals = {state: sum(n[state] for n in progress["rows"].values()) for state in STATES}
    for label, n in {"total": totals, **progress["scenarios"]}.items():
        print(f"{label:9s} {n['done']:5d} {n['failed']:7d} {n['running']:8d} {n['stopped']:8d} {n['pending']:8d} "
              f"{sum(n.values()):6d}")
    if totals["stopped"]:
        print(f"stopped: {totals['stopped']} tile(s) whose job ended mid-step; rerun them (`gfm_hpc sfincs run`)")
    if list_failed and progress["failed"]:
        print("\nfailed or stopped:")
        for t, msg in progress["failed"]:
            print(f"  {t}: {msg}")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(repo_root / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--base-dir-name", default=BASE_DIR_NAME)
    parser.add_argument("--list-failed", action="store_true")
    parser.add_argument("--watch", type=float, default=None, metavar="SECONDS",
                        help="re-check and reprint every SECONDS (0 or absent: one report)")
    args = parser.parse_args()
    base = read_root(Path(args.config)) / args.base_dir_name
    while True:
        print(time.strftime("%Y-%m-%d %H:%M:%S"))
        tile_progress(base, args.list_failed)
        if not args.watch:
            break
        time.sleep(args.watch)
        print()


if __name__ == "__main__":
    main()
