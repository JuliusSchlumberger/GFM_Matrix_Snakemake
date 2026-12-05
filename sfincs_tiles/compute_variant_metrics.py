"""Score every flood-model run vs SFINCS over all tiles, pick each variant's run, cross-validate it.

Scores the runs of the calibration's sweep grid (calibration_paths.sweep_grid of --config).
Writes to {base}/_analysis/: variant_runs_{per_tile,pooled}.csv, variant_selection.json (per variant
the run with the best pooled area CSI over all tiles, --select-by, and the best variant: in-sample
fits), variant_blocked_cv{,_folds}.csv (the same selection repeated without each spatial fold of
tiles, scored on the fold held out), variant_runs_depth_accuracy.csv (each run's depth agreement:
MAE and RMSE on the cells both flood, area- and population-weighted; it does not enter the
selection) and variant_pooled_{global_value,best_per_tile}.csv (each variant without volume cap
pooled at its selected run and at its best run per tile, with the cap's effect on CSI and the
depth MAE / RMSE: calibration_results.choice_tables).

Usage:
    python compute_variant_metrics.py [--base-dir-name sfincs_comparison] [--select-by CSI]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_paths import (  # noqa: E402
    ANALYSIS_DIR, BASE_DIR_NAME, DEPTH_ACCURACY_NAME, PER_TILE_NAME, POOLED_BEST_NAME, POOLED_GLOBAL_NAME,
    SELECTION_NAME, sweep_grid,
)
from calibration_results import (  # noqa: E402
    SELECT_BY, blocked_cv, choice_tables, cv_folds, depth_accuracy_table, load_results, run_tables, select_runs,
    tiles_without_depth_errors,
)
from gfm_config import read_root  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_utils import load_config, retry_transient_io  # noqa: E402

METADATA_NAME = "tile_selection_metadata.csv"


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(repo_root / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--base-dir-name", default=BASE_DIR_NAME)
    parser.add_argument("--select-by", choices=SELECT_BY, default=SELECT_BY[0])
    args = parser.parse_args()

    base_dir = read_root(Path(args.config)) / args.base_dir_name
    grid = sweep_grid(load_config(Path(args.config)))
    print(f"sweep grid: {grid.describe()}", flush=True)
    results = load_results(base_dir)
    print(f"{len(results)} tile(s) with a calibration_result.json", flush=True)
    if not results:
        raise SystemExit("nothing to score yet")

    analysis = base_dir / ANALYSIS_DIR
    retry_transient_io(analysis.mkdir, parents=True, exist_ok=True)
    per_tile, pooled = run_tables(results, grid)
    retry_transient_io(per_tile.to_csv, analysis / PER_TILE_NAME, index=False)
    retry_transient_io(pooled.to_csv, analysis / "variant_runs_pooled.csv", index=False)
    for r in pooled.sort_values(["variant", "parameter"]).itertuples():
        print(f"{r.run_key}: n={r.n_tiles_scored}, CSI={r.CSI:.4f}, bias={r.bias:.4f}, HR={r.HR:.4f}, FAR={r.FAR:.4f}, "
              f"CSI_pop={r.CSI_pop:.4f}, bias_pop={r.bias_pop:.4f}")

    unscored = tiles_without_depth_errors(results)
    if unscored:
        print(f"\n{len(unscored)} tile(s) scored without depth errors, left out of the depth errors "
              f"(e.g. {', '.join(map(str, unscored[:10]))}): rescore them (hpc/gfm_hpc.py sfincs post --rescore)")
    depth = depth_accuracy_table(results, per_tile)
    if len(depth):
        retry_transient_io(depth.to_csv, analysis / DEPTH_ACCURACY_NAME, index=False)
        print("\nDepth error vs SFINCS on the cells both flood, MAE / RMSE (m), area | population (report only):")
        for r in depth.sort_values(["variant", "parameter"]).itertuples():
            print(f"  {r.run_key}: {r.MAE_m:.3f} / {r.RMSE_m:.3f} | {r.MAE_m_pop:.3f} / {r.RMSE_m_pop:.3f}")

    selection = select_runs(pooled, args.select_by)
    retry_transient_io((analysis / SELECTION_NAME).write_text, json.dumps(selection, indent=1), encoding="utf-8")
    print(f"\nSelected by {args.select_by} over all tiles (in-sample):")
    for variant, e in selection["variants"].items():
        s = e["scores"]
        print(f"  {variant}: {e['run_key']} - CSI {s['CSI']:.4f}, CSI_pop {s.get('CSI_pop', float('nan')):.4f}, "
              f"n {s['n_tiles_scored']}")
    if "best_variant" in selection:
        print(f"best variant: {selection['best_variant']}")

    global_table, best_table = choice_tables(results, per_tile, selection)
    retry_transient_io(global_table.to_csv, analysis / POOLED_GLOBAL_NAME, index=False)
    retry_transient_io(best_table.to_csv, analysis / POOLED_BEST_NAME, index=False)
    print("\nPooled over all tiles, selected run -> best run per tile:")
    for g, b in zip(global_table.itertuples(), best_table.itertuples()):
        print(f"  {g.variant}: CSI {g.CSI:.4f} -> {b.CSI:.4f}, volume-cap effect {g.volume_cap_effect_CSI:+.4f} -> "
              f"{b.volume_cap_effect_CSI:+.4f}, MAE {g.MAE_m:.3f} -> {b.MAE_m:.3f} m, "
              f"RMSE {g.RMSE_m:.3f} -> {b.RMSE_m:.3f} m")

    meta_path = analysis / METADATA_NAME
    if meta_path.exists():
        folds, summary = blocked_cv(per_tile, cv_folds(pd.read_csv(meta_path)), args.select_by)
        retry_transient_io(folds.to_csv, analysis / "variant_blocked_cv_folds.csv", index=False)
        retry_transient_io(summary.to_csv, analysis / "variant_blocked_cv.csv", index=False)
        print("\nSpatially blocked cross-validation (out-of-sample vs in-sample CSI):")
        for r in summary.itertuples():
            print(f"  {r.variant}: {r.CSI_out_of_sample:.4f} vs {r.CSI_in_sample:.4f}, "
                  f"{r.share_folds_same_run:.0%} of {r.n_folds} folds pick the all-tile run")
    else:
        print(f"no {meta_path}: no blocked cross-validation")
    print(f"\nWrote {PER_TILE_NAME}, variant_runs_pooled.csv, {DEPTH_ACCURACY_NAME}, {SELECTION_NAME}, "
          f"{POOLED_GLOBAL_NAME}, {POOLED_BEST_NAME} and the cross-validation tables in {analysis}")


if __name__ == "__main__":
    main()
