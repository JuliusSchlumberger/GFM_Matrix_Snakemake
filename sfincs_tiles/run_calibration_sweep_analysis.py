"""Run the SFINCS calibration analysis on whatever tiles have a calibration_result.json.

Steps (subprocesses): 1 compute_variant_metrics.py (run tables, variant_selection.json),
plot_depth_accuracy.py (depth accuracy per run), for the raw results
collect_solver_diagnostics.py (sweep rounds, outer iterations and solve time per run),
plot_solver_convergence.py (the same of the selected runs as a figure),
plot_runtime_vs_csi.py (runtime against CSI of the selected runs and SFINCS); 2 the best variant's run by pooled area CSI (--select-by); 3 plot_worst_tiles_panel.py; 4
plot_validation_results.py; 5 compute_tile_drivers.py and plot_tile_plausibility.py (metric
distributions, sweeps, attenuation requirement against tile characteristics); 6 plot_sfincs_tile_diagnostics.py forcing figures for
the worst tiles (or all, --forcing-checks-all) into figures/forcing_checks/.

Usage:
    python run_calibration_sweep_analysis.py --base-dir-name calibration_roughness_SFINCS
    python run_calibration_sweep_analysis.py --base-dir-name calibration_roughness_SFINCS --forcing-checks-only
    # forcing figures for every scored tile instead of only the worst ones:
    python run_calibration_sweep_analysis.py --base-dir-name calibration_roughness_SFINCS --forcing-checks-all
    # a tile subset instead of every tile with a result:
    python run_calibration_sweep_analysis.py --base-dir-name calibration_roughness_SFINCS --tile-ids-file <ids.txt>
    # the same tile set as another base dir's run, for a fair comparison (worst-tiles panel excepted):
    python run_calibration_sweep_analysis.py --base-dir-name calibration_roughness_SFINCS \\
        --common-tile-ids-file <common_ids.txt>
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent

sys.path.insert(0, str(_THIS_DIR))
from calibration_paths import SELECTION_NAME  # noqa: E402
from gfm_config import read_figures_root, read_root  # noqa: E402


def _run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(_REPO_ROOT / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--base-dir-name", default="calibration_roughness_SFINCS")
    parser.add_argument("--tile-ids-file", default=None,
                        help="restrict every step to these tiles (default: every tile with a calibration_result.json)")
    parser.add_argument("--n-panel-tiles", type=int, default=6, help="worst-tile panel size, forwarded to plot_worst_tiles_panel.py")
    parser.add_argument("--min-union-km2", type=float, default=10.0, help="forwarded to plot_worst_tiles_panel.py")
    parser.add_argument("--common-tile-ids-file", default=None,
                        help="restrict the depth-accuracy, runtime-vs-CSI, validation and plausibility steps "
                             "(everything except the worst-tiles panel, which stays on the full tile set) to "
                             "these tiles, e.g. the same set across two base dirs for a fair comparison")
    parser.add_argument(
        "--select-by", choices=["CSI", "CSI_pop", "bias"], default="CSI",
        help="'CSI': highest pooled area CSI (default). 'CSI_pop': highest pooled population-weighted CSI. "
             "'bias': |bias-1| closest to 0 (least over/under-prediction overall).",
    )
    parser.add_argument("--forcing-checks-workers", type=int, default=4,
                        help="step 6: tiles drawn in parallel (worker processes)")
    parser.add_argument("--forcing-checks-all", action="store_true",
                        help="step 6 for every scored tile (default: only the tiles of the worst-tile panels, "
                             "worst_tiles_selection_fsf<X>.csv from step 3)")
    parser.add_argument("--forcing-checks-only", action="store_true",
                        help="only step 6 (forcing figures), from the existing pooled + per-tile metrics")
    args = parser.parse_args()

    python = sys.executable
    root = read_root(Path(args.config))
    common = ["--config", args.config, "--base-dir-name", args.base_dir_name]
    subset = ["--tile-ids-file", args.tile_ids_file] if args.tile_ids_file else []
    common_subset = ["--tile-ids-file", args.common_tile_ids_file] if args.common_tile_ids_file else []
    if args.forcing_checks_only:
        _forcing_checks(args, root, _best_run(root, args))
        return

    _run([python, str(_THIS_DIR / "compute_variant_metrics.py"), *common, *subset, "--select-by", args.select_by])
    if (root / args.base_dir_name / "variant_runs_depth_accuracy.csv").exists():
        _run([python, str(_THIS_DIR / "plot_depth_accuracy.py"), *common, *common_subset])
    _run([python, str(_THIS_DIR / "collect_solver_diagnostics.py"), *common])
    _run([python, str(_THIS_DIR / "plot_solver_convergence.py"), *common])
    _run([python, str(_THIS_DIR / "plot_runtime_vs_csi.py"), *common, *common_subset])
    best = _best_run(root, args)
    _run([python, str(_THIS_DIR / "plot_worst_tiles_panel.py"), *common,
          "--run-key", best, "--n-panel-tiles", str(args.n_panel_tiles),
          "--min-union-km2", str(args.min_union_km2)])
    _run([python, str(_THIS_DIR / "plot_validation_results.py"), *common, *(subset or common_subset), "--run-key", best])
    _run([python, str(_THIS_DIR / "compute_tile_drivers.py"), *common])
    _run([python, str(_THIS_DIR / "plot_tile_plausibility.py"), *common, *common_subset])
    _forcing_checks(args, root, best)


def _best_run(root: Path, args) -> str:
    selection = json.loads((root / args.base_dir_name / SELECTION_NAME).read_text())
    variant = selection["best_variant"]
    e = selection["variants"][variant]
    g = e["scores"]
    print(f"\nBest variant by {selection['select_by']} over all tiles: {variant}, "
          f"run {e['run_key']}, CSI={g['CSI']:.4f}, CSI_pop={g['CSI_pop']:.4f}")
    return e["run_key"]


def _model_prediction(row) -> str:
    if row.model_only_km2 > row.sfincs_only_km2:
        return "overprediction"
    if row.sfincs_only_km2 > row.model_only_km2:
        return "underprediction"
    return "agreement"


def _draw_forcing_checks(argv: list[str]) -> str | None:
    # One tile's failure must not stop the others (reported at the end), so any error is returned.
    import plot_sfincs_tile_diagnostics

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            plot_sfincs_tile_diagnostics.main(argv)
    except (Exception, SystemExit) as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def _forcing_checks(args, root: Path, key: str) -> None:
    # A failing tile is reported at the end (exit 1) instead of aborting the rest.
    base = root / args.base_dir_name
    fig_dir = read_figures_root(Path(args.config)) / "sfincs_runs" / args.base_dir_name
    out_dir = fig_dir / "forcing_checks"
    per_tile = pd.read_csv(base / "variant_runs_per_tile.csv")
    rows = per_tile[per_tile["run_key"] == key].sort_values("tile_id")
    if args.tile_ids_file:
        rows = rows[rows["tile_id"].astype(str).isin(Path(args.tile_ids_file).read_text().split())]
    if not args.forcing_checks_all:
        sel_path = fig_dir / f"worst_tiles_selection_{key}.csv"
        if not sel_path.exists():
            raise SystemExit(f"{sel_path} missing - run the full analysis (step 3) first, or use --forcing-checks-all")
        rows = rows[rows["tile_id"].isin(pd.read_csv(sel_path)["tile_id"])]
    rows = list(rows.itertuples())
    figures = ["coastrp_forcing", "boundary_forcing"]

    jobs = []
    for row in rows:
        prefix = f"{_model_prediction(row)}_{int(row.tile_id)}"
        jobs.append((prefix, ["--config", args.config, "--tile-id", str(int(row.tile_id)),
                              "--base-dir-name", args.base_dir_name,
                              "--figures", *figures, "--fig-dir", str(out_dir), "--out-prefix", prefix,
                              "--run-key", key]))

    print(f"\nforcing figures ({', '.join(figures)}) for {len(rows)} tile(s) -> {out_dir}", flush=True)
    failed = []
    # Worker processes import the plotting stack once, not once per tile.
    with ProcessPoolExecutor(args.forcing_checks_workers) as ex:
        for k, ((prefix, _), error) in enumerate(zip(jobs, ex.map(_draw_forcing_checks, [a for _, a in jobs])), 1):
            if error:
                print(f"  {prefix} FAILED: {error}", flush=True)
                failed.append(prefix)
            if k % 25 == 0 or k == len(rows):
                print(f"  [{k}/{len(rows)}] done, {len(failed)} failed", flush=True)
    print(f"\nforcing figures for {len(rows) - len(failed)}/{len(rows)} tile(s) in {out_dir}")
    if failed:
        print(f"FAILED for {len(failed)} tile(s): {', '.join(failed[:50])}{' ...' if len(failed) > 50 else ''}")
        sys.exit(1)


if __name__ == "__main__":
    main()
