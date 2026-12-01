"""Compare calibration runs re-solved with a higher round cap against the calibration's own runs.

Needs hydromt-sfincs-dev. Reads the re-solved runs of --effect-dir-name/<tile>/outputs and the
calibration's rasters and calibration_result.json; writes round_cap_effect.csv (per tile and capped
run) and pooled_round_cap_effect.csv (CSI over all tiles, the re-solved ones replaced), and
round_cap_at_cap.csv (solver table of the runs repeated at the calibration's own cap).

Usage:
    python compute_round_cap_effect.py --config <effect dir>/resolved_config.yml
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_paths import (  # noqa: E402
    AT_CAP_DIR_NAME, PER_TILE_NAME, POOLED_ROUND_CAP_EFFECT_NAME, ROUND_CAP_AT_CAP_NAME, ROUND_CAP_EFFECT_NAME,
    RUNS_NAME, decode_waterdepth_cm, run_path,
)
from collect_solver_diagnostics import solver_rows  # noqa: E402
from flood_agreement import WET_THRESHOLD_M, metrics_from_counts  # noqa: E402
from gfm_config import read_root  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from process_pool import available_cpus  # noqa: E402

COUNTS = ["matched_km2", "model_only_km2", "sfincs_only_km2"]


def depth_changes(before: np.ndarray, after: np.ndarray) -> dict[str, float]:
    """Return the depth changes (m): over cells wet in either map, and the largest in cells wet in both.

    Every cell counts, also inland water, which the scores leave out.
    """
    b, a = np.nan_to_num(before), np.nan_to_num(after)
    either = (b > WET_THRESHOLD_M) | (a > WET_THRESHOLD_M)
    both = (b > WET_THRESHOLD_M) & (a > WET_THRESHOLD_M)
    d = a - b
    return {"max_depth_change_m": float(np.abs(d[either]).max()) if either.any() else 0.0,
            "mean_depth_change_m": float(d[either].mean()) if either.any() else 0.0,
            "max_depth_change_both_wet_m": float(np.abs(d[both]).max()) if both.any() else 0.0}


def pooled_effect(per_tile: pd.DataFrame, effect: pd.DataFrame) -> pd.DataFrame:
    """Return the CSI of each re-solved run pooled over all tiles, before and after the re-solve."""
    rows = []
    for (variant, key), g in effect.groupby(["variant", "run_key"], sort=False):
        before = per_tile[per_tile["run_key"] == key][COUNTS].sum()
        after = before + pd.Series({c: (g[f"{c}_after"] - g[f"{c}_before"]).sum() for c in COUNTS})
        rows.append({"variant": variant, "run_key": key, "n_resolved": len(g),
                     "CSI_before": metrics_from_counts(*before)["CSI"],
                     "CSI_after": metrics_from_counts(*after)["CSI"]})
    return pd.DataFrame(rows)


def _compare_tile(job: tuple[Path, Path, dict]) -> list[dict]:
    from compute_calibration_result import compute_result

    tile_dir, effect_out, flooding = job
    result, _, _ = compute_result(tile_dir, flooding, runs_dir=effect_out)
    old_runs = json.loads((tile_dir / "outputs" / "calibration_result.json").read_text())["runs"]
    rows = []
    for key, run in result["runs"].items():
        if not run["variant"].endswith("_cap"):  # the scored runs; the uncapped twins only feed them
            continue
        old, solver = old_runs[key], run["solver"]
        before, _, _, _ = decode_waterdepth_cm(run_path(tile_dir / "outputs", key))
        after, _, _, _ = decode_waterdepth_cm(run_path(effect_out, key))
        source = "uniform" if "uniform" in run["variant"] else "landcover"
        row = {"tile_id": int(tile_dir.name), "variant": run["variant"], "parameter": run["parameter"],
               "run_key": key, "round_cap": flooding["max_rounds"][source],
               "converged": all(solver["inner_converged_per_outer"]),
               "max_rounds_used": max(solver["inner_rounds_per_outer"]),
               "outer_iterations_used": solver["outer_iterations_used"],
               "flooded_km2_before": old["flooded_km2"], "flooded_km2_after": run["flooded_km2"],
               "flooded_change_km2": run["flooded_km2"] - old["flooded_km2"],
               "CSI_before": old["vs_sfincs"]["CSI"], "CSI_after": run["vs_sfincs"]["CSI"],
               **depth_changes(before, after)}
        for c in COUNTS:
            row[f"{c}_before"], row[f"{c}_after"] = old["vs_sfincs"][c], run["vs_sfincs"][c]
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="the resolved_config.yml of the effect dir")
    parser.add_argument("--base-dir-name", default="calibration_roughness_SFINCS")
    parser.add_argument("--effect-dir-name", default="calibration_round_cap")
    parser.add_argument("--workers", type=int, default=None, help="default: every core this process may use")
    args = parser.parse_args()

    root = read_root(Path(args.config))
    base, effect_dir = root / args.base_dir_name, root / args.effect_dir_name
    flooding = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))["simulation"]["flooding"]
    expected = (effect_dir / "tile_ids.txt").read_text().split()
    solved = [t for t in expected if (effect_dir / t / "outputs" / RUNS_NAME).exists()]
    at_cap = [r for p in sorted(effect_dir.glob(f"*/{AT_CAP_DIR_NAME}/{RUNS_NAME}"))
              for r in solver_rows(p.parent.parent.name, json.loads(p.read_text()))]
    if at_cap:
        pd.DataFrame(at_cap).to_csv(effect_dir / ROUND_CAP_AT_CAP_NAME, index=False)
    rows = []
    with ProcessPoolExecutor(args.workers or available_cpus()) as pool:
        jobs = [(base / t, effect_dir / t / "outputs", flooding) for t in solved]
        for i, part in enumerate(pool.map(_compare_tile, jobs), 1):
            rows += part
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} tile(s) compared", flush=True)
    if not rows:
        raise SystemExit(f"no re-solved run under {effect_dir}")
    effect = pd.DataFrame(rows).sort_values(["variant", "tile_id"])
    effect.to_csv(effect_dir / ROUND_CAP_EFFECT_NAME, index=False)
    pooled = pooled_effect(pd.read_csv(base / PER_TILE_NAME), effect)
    pooled.to_csv(effect_dir / POOLED_ROUND_CAP_EFFECT_NAME, index=False)
    print(pooled.round(5).to_string(index=False))
    missing = sorted(set(expected) - set(solved), key=int)
    if missing:
        print("Tiles without a re-solve:", ", ".join(missing))
        sys.exit(1)


if __name__ == "__main__":
    main()
