"""Report simulation progress per hop from the tiles' first solves and final depths (read-only).

Every event (return period x SLR, and each SLR's static flood) writes its first solve (a solve, or
zeros for a skip) to results/solve/, then its final depth to results/; an out-of-memory tile writes
none and is counted from its oom_tiles/ marker. Hops run in order, within a hop the first solves
before the updates: 0% means "waiting", not "stuck".

Usage:
    python hpc/monitor/check_simulation_progress.py [--config path/to/config.yml] [--watch SECONDS]
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from eikonal_runner import oom_marker_path  # noqa: E402
from config_utils import load_config, merged_waterlevel_names  # noqa: E402
from output_paths import STATIC_EVENT, tile_event_output  # noqa: E402
from progress_report import progress_bar, run_report  # noqa: E402
from tiles import load_tile_grid  # noqa: E402


def _listing(directory: Path) -> set[str]:
    return set(os.listdir(directory)) if directory.is_dir() else set()


def _count_progress(model_outputs: Path, tile_ids_by_hop: dict[int, list[int]], event_files: set[str]) -> dict:
    # event_files: the file name of every event's output, the same in results/ and results/solve/.
    oom_dir = model_outputs / "oom_tiles"
    per_hop = {}
    for hop, tile_ids in sorted(tile_ids_by_hop.items()):
        n_solves = n_finals = n_tiles_complete = n_oom = 0
        for tid in tile_ids:
            results_dir = model_outputs / str(tid) / "results"
            n_tile_finals = len(event_files & _listing(results_dir))
            n_solves += len(event_files & _listing(results_dir / "solve"))
            n_finals += n_tile_finals
            n_tiles_complete += n_tile_finals == len(event_files)
            n_oom += oom_marker_path(oom_dir, str(tid)).exists()
        per_hop[hop] = {"n_tiles": len(tile_ids), "n_tiles_complete": n_tiles_complete, "n_solves": n_solves,
                        "n_finals": n_finals, "n_expected": len(tile_ids) * len(event_files), "n_oom": n_oom}
    return per_hop


def _line(label: str, done: int, expected: int) -> str:
    pct = 100 * done / expected if expected else 0
    return f"{label:<12} [{progress_bar(done, expected)}] {done:>6}/{expected:<6} ({pct:5.1f}%)"


def _print_report(per_hop: dict) -> None:
    for hop, s in per_hop.items():
        oom_note = f", {s['n_oom']} OOM" if s["n_oom"] else ""
        print(f"  hop {hop:<4} {_line('first solve', s['n_solves'], s['n_expected'])}")
        print(f"  {'':<8} {_line('final', s['n_finals'], s['n_expected'])}  "
              f"tiles complete: {s['n_tiles_complete']:>4}/{s['n_tiles']:<4}{oom_note}")

    total = {key: sum(s[key] for s in per_hop.values()) for key in
             ("n_tiles", "n_tiles_complete", "n_solves", "n_finals", "n_expected", "n_oom")}
    oom_note = f", {total['n_oom']} OOM" if total["n_oom"] else ""
    print(f"\n  {'TOTAL':<8} {_line('first solve', total['n_solves'], total['n_expected'])}")
    print(f"  {'':<8} {_line('final', total['n_finals'], total['n_expected'])}  "
          f"tiles complete: {total['n_tiles_complete']:>4}/{total['n_tiles']:<4}{oom_note}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _default_cfg = str(Path(__file__).resolve().parents[2] / "snakemake_workflow" / "config" / "config.yml")
    parser.add_argument("--config", default=_default_cfg, help=f"path to config.yml (default: {_default_cfg})")
    parser.add_argument("--watch", type=float, default=None, metavar="SECONDS",
                         help="re-check and reprint every SECONDS until interrupted (Ctrl+C), "
                              "instead of a single one-shot report")
    args = parser.parse_args()

    cfg = load_config(Path(args.config).resolve())
    tile_gdf = load_tile_grid(cfg["tile_grid"]["path"])
    tile_ids_by_hop: dict[int, list[int]] = {}
    for tid, hop in zip(tile_gdf["tile_id"].astype(int), tile_gdf["hop_distance"].astype(int)):
        tile_ids_by_hop.setdefault(int(hop), []).append(int(tid))
    model_outputs = Path(cfg["simulation"]["model_outputs"])

    bc_cfg = cfg["boundary_conditions"]
    waterlevel_names = merged_waterlevel_names(bc_cfg, cfg["adaptation"])
    event_files = {tile_event_output("", 0, event, slr).name
                   for event in (*(f"RP{rp}" for rp in bc_cfg["return_periods"]), STATIC_EVENT)
                   for slr in waterlevel_names}

    run_report(lambda: _print_report(_count_progress(model_outputs, tile_ids_by_hop, event_files)), args.watch)


if __name__ == "__main__":
    main()
