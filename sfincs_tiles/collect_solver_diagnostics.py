"""Tabulate the eikonal solver diagnostics of every calibration run, one row per tile and run.

Reads each tile's model_runs.json and writes <base>/_analysis/variant_runs_solver.csv plus a per-variant
summary, variant_runs_solver_summary.csv. n_wet_cells (cells the eikonal's fast marching reached
above their ground) stays empty for the other models. solve_s is the solve alone (a capped run shares its base
run's solve); runtime_s adds writing and the volume cap. For context every row also carries
its tile's SFINCS simulation time (reading its inputs excluded) and mean time step, from the
"Total simulation time" and "Average time step" lines of sfincs_model/sfincs.log, and its thread count ("Using N of M available threads"); the summary
lists the SFINCS runs as variant "sfincs".

Usage:
    python collect_solver_diagnostics.py --config <resolved_config.yml>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))
from calibration_paths import ANALYSIS_DIR, BASE_DIR_NAME, RUNS_NAME  # noqa: E402
from gfm_config import read_root  # noqa: E402

SOLVER_NAME = "variant_runs_solver.csv"
SUMMARY_NAME = "variant_runs_solver_summary.csv"


SFINCS_LOG_FIELDS = {"Total simulation time": "sfincs_simulation_s", "Average time step (s)": "sfincs_mean_dt_s"}
SFINCS_THREADS_LINE = re.compile(r"Using (\d+) of \d+ available threads")


def sfincs_timing(log_path: Path) -> dict[str, float | None]:
    """Return the SFINCS simulation time and mean time step (s) and its thread count from its log; None where missing."""
    out = {**dict.fromkeys(SFINCS_LOG_FIELDS.values()), "sfincs_threads": None}
    if not log_path.exists():
        return out
    for line in log_path.read_text(errors="replace").splitlines():
        threads = SFINCS_THREADS_LINE.search(line)
        if threads:
            out["sfincs_threads"] = int(threads.group(1))
            continue
        label, sep, value = line.partition(":")
        column = SFINCS_LOG_FIELDS.get(label.strip())
        if sep and column:
            out[column] = float(value.split()[0])
    return out


def solver_rows(tile_id: str, runs: dict) -> list[dict]:
    """Return one row per run of a tile's model_runs.json."""
    rows = []
    for key, run in sorted(runs.items()):
        s = run.get("solver") or {}
        rows.append({
            "tile_id": tile_id, "run_key": key, "variant": run["variant"],
            "parameter": run.get("parameter"),
            "n_wet_cells": s.get("n_wet_cells"),
            "solve_s": run.get("solve_s"), "runtime_s": run.get("runtime_s"),
        })
    return rows


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Per variant: runs and solve time; SFINCS as one row."""
    tiles = table.drop_duplicates("tile_id").dropna(subset=["sfincs_simulation_s"])
    sfincs = tiles.assign(variant="sfincs", solve_s=tiles["sfincs_simulation_s"],
                          runtime_s=tiles["sfincs_simulation_s"])
    def one(variant: str, g: pd.DataFrame) -> dict:
        return {
            "variant": variant, "n_runs": len(g),
            "solve_s_median": g["solve_s"].median(),
            "solve_s_p90": g["solve_s"].quantile(0.9),
            "solve_s_max": g["solve_s"].max(),
        }
    summary = [one(v, g) for v, g in table.groupby("variant", sort=True)]
    if len(sfincs):
        summary.append(one("sfincs", sfincs))
    return pd.DataFrame(summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--base-dir-name", default=BASE_DIR_NAME)
    args = parser.parse_args()

    base = read_root(Path(args.config)) / args.base_dir_name
    rows = []
    for runs_path in sorted(base.glob(f"*/outputs/{RUNS_NAME}")):
        tile_dir = runs_path.parent.parent
        timing = sfincs_timing(tile_dir / "sfincs_model" / "sfincs.log")
        rows += [{**r, **timing} for r in solver_rows(tile_dir.name, json.loads(runs_path.read_text()))]
    if not rows:
        raise SystemExit(f"no {RUNS_NAME} under {base}")
    table = pd.DataFrame(rows)
    analysis = base / ANALYSIS_DIR
    analysis.mkdir(parents=True, exist_ok=True)
    table.to_csv(analysis / SOLVER_NAME, index=False)
    summary = summarize(table)
    summary.to_csv(analysis / SUMMARY_NAME, index=False)
    print(f"{len(table)} run(s) on {table['tile_id'].nunique()} tile(s) -> {analysis / SOLVER_NAME}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
