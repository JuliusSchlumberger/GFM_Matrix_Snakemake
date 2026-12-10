"""Run the SFINCS calibration analysis on whatever tiles have a calibration_result.json.

Steps (subprocesses): 1 compute_variant_metrics.py (run tables, variant_selection.json),
plot_depth_accuracy.py (depth MAE and RMSE per run, SLR confidence), for the raw results
collect_solver_diagnostics.py (wet cells and solve time per run); 2 the best variant's run by pooled
area CSI (--select-by); 3 plot_worst_tiles_panel.py; 4 plot_validation_results.py; 5
compute_tile_drivers.py and plot_tile_plausibility.py (metric and core-second distributions, sweeps,
attenuation requirement against tile characteristics); 6 plot_sfincs_tile_diagnostics.py forcing figures for
the worst tiles (or all, --forcing-checks-all) into figures/forcing_checks/.
A failed step skips only the steps that read its output; the script exits 1 at the end when one failed.

Usage:
    python run_calibration_sweep_analysis.py
    # forcing figures for every scored tile instead of only the worst ones:
    python run_calibration_sweep_analysis.py --forcing-checks-all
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
from calibration_paths import (  # noqa: E402
    ANALYSIS_DIR, BASE_DIR_NAME, DEPTH_ACCURACY_NAME, FIGURES_DIR, PER_TILE_NAME, SELECTION_NAME,
)
from gfm_config import read_figures_root, read_root  # noqa: E402

FORCING_CHECK_WORKERS = 4  # step 6: tiles drawn at once (worker processes)


def _run(cmd: list[str]) -> bool:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    returncode = subprocess.run(cmd).returncode
    if returncode:
        print(f"FAILED (exit {returncode}): {Path(cmd[1]).name}", flush=True)
    return returncode == 0


def _skip(step: str, missing: list[str]) -> None:
    print(f"\nskipped {step}: {', '.join(missing)} failed", flush=True)


def _mtime_ns(path: Path) -> int | None:
    return path.stat().st_mtime_ns if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(_REPO_ROOT / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--base-dir-name", default=BASE_DIR_NAME)
    parser.add_argument("--n-panel-tiles", type=int, default=6, help="worst-tile panel size, forwarded to plot_worst_tiles_panel.py")
    parser.add_argument("--min-union-km2", type=float, default=10.0, help="forwarded to plot_worst_tiles_panel.py")
    parser.add_argument(
        "--select-by", choices=["CSI", "CSI_pop", "bias"], default="CSI",
        help="'CSI': highest pooled area CSI (default). 'CSI_pop': highest pooled population-weighted CSI. "
             "'bias': |bias-1| closest to 0 (least over/under-prediction overall).",
    )
    parser.add_argument("--forcing-checks-all", action="store_true",
                        help="step 6 for every scored tile (default: only the tiles of the worst-tile panels, "
                             "worst_tiles_selection_<run key>.csv from step 3)")
    args = parser.parse_args()

    root = read_root(Path(args.config))
    fig_dir = read_figures_root(Path(args.config)) / FIGURES_DIR / args.base_dir_name
    common = ["--config", args.config, "--base-dir-name", args.base_dir_name]
    ok: dict[str, bool] = {}

    def step(script: str, *extra: str) -> None:
        ok[script] = _run([sys.executable, str(_THIS_DIR / script), *common, *extra])

    step("compute_variant_metrics.py", "--select-by", args.select_by)
    metrics = ok["compute_variant_metrics.py"]
    if not metrics:
        _skip("plot_depth_accuracy.py, plot_worst_tiles_panel.py, plot_validation_results.py, "
              "forcing figures", ["compute_variant_metrics.py"])
    elif (root / args.base_dir_name / ANALYSIS_DIR / DEPTH_ACCURACY_NAME).exists():
        step("plot_depth_accuracy.py")
    step("collect_solver_diagnostics.py")
    best = _best_run(root, args) if metrics else None
    if best:
        # Step 6 reads this run's worst-tile selection, which the panel step writes before drawing.
        worst_selection = fig_dir / f"worst_tiles_selection_{best}.csv"
        before = _mtime_ns(worst_selection)
        step("plot_worst_tiles_panel.py", "--run-key", best, "--n-panel-tiles", str(args.n_panel_tiles),
             "--min-union-km2", str(args.min_union_km2))
        written = _mtime_ns(worst_selection) not in (None, before)
        step("plot_validation_results.py", "--run-key", best)
    step("compute_tile_drivers.py")
    plausibility_inputs = ("compute_variant_metrics.py", "collect_solver_diagnostics.py", "compute_tile_drivers.py")
    if all(ok[s] for s in plausibility_inputs):
        step("plot_tile_plausibility.py")
    else:
        _skip("plot_tile_plausibility.py", [s for s in plausibility_inputs if not ok[s]])
    if best and (args.forcing_checks_all or written):
        ok["forcing figures"] = _forcing_checks(args, root, fig_dir, best)
    elif best:
        _skip("forcing figures", [f"plot_worst_tiles_panel.py (no new {worst_selection.name})"])
    failed = [s for s, good in ok.items() if not good]
    if failed:
        print(f"\nanalysis FAILED in: {', '.join(failed)}", flush=True)
        sys.exit(1)


def _best_run(root: Path, args) -> str:
    selection = json.loads((root / args.base_dir_name / ANALYSIS_DIR / SELECTION_NAME).read_text())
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


def _forcing_checks(args, root: Path, fig_dir: Path, key: str) -> bool:
    # A failing tile is reported at the end (False) instead of aborting the rest.
    base = root / args.base_dir_name
    out_dir = fig_dir / "forcing_checks"
    per_tile = pd.read_csv(base / ANALYSIS_DIR / PER_TILE_NAME)
    rows = per_tile[per_tile["run_key"] == key].sort_values("tile_id")
    if not args.forcing_checks_all:
        rows = rows[rows["tile_id"].isin(pd.read_csv(fig_dir / f"worst_tiles_selection_{key}.csv")["tile_id"])]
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
    with ProcessPoolExecutor(FORCING_CHECK_WORKERS) as ex:
        for k, ((prefix, _), error) in enumerate(zip(jobs, ex.map(_draw_forcing_checks, [a for _, a in jobs])), 1):
            if error:
                print(f"  {prefix} FAILED: {error}", flush=True)
                failed.append(prefix)
            if k % 25 == 0 or k == len(rows):
                print(f"  [{k}/{len(rows)}] done, {len(failed)} failed", flush=True)
    print(f"\nforcing figures for {len(rows) - len(failed)}/{len(rows)} tile(s) in {out_dir}")
    if failed:
        print(f"FAILED for {len(failed)} tile(s): {', '.join(failed[:50])}{' ...' if len(failed) > 50 else ''}")
    return not failed


if __name__ == "__main__":
    main()
