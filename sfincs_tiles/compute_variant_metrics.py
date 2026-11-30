"""Score every flood-model run vs SFINCS, pooled per group, and pick each variant's run.

Writes {base}/variant_runs_{per_tile,pooled}.csv and {base}/variant_selection.json: per
variant the run with the best population-weighted CSI pooled over all tiles (--select-by), its score
in every group, and the best variant. run_calibration_models.py reads the selection for its
duration phase. {base}/variant_runs_depth_accuracy.csv reports each run's depth
agreement (within 10-50 cm, bias, MAE per SFINCS depth class, area and population); it does not
enter the selection.

Usage:
    python compute_variant_metrics.py --base-dir-name calibration_roughness_SFINCS [--select-by CSI_pop]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_paths import PER_TILE_NAME, SELECTION_NAME  # noqa: E402
from calibration_results import SELECT_BY, depth_accuracy_table, load_results, run_tables, select_runs  # noqa: E402
from gfm_config import read_root  # noqa: E402
from retry_io import retry_transient_io  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from process_pool import available_cpus  # noqa: E402


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(repo_root / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--base-dir-name", default="calibration_roughness_SFINCS")
    parser.add_argument("--tile-ids-file", default=None, help="restrict to these tiles (default: every tile with a result)")
    parser.add_argument("--select-by", choices=SELECT_BY, default=SELECT_BY[0])
    parser.add_argument("--workers", type=int, default=None, help="processes pooling the depth histograms "
                        "(default: the cores this job may use)")
    args = parser.parse_args()

    base_dir = read_root(Path(args.config)) / args.base_dir_name
    ids = Path(args.tile_ids_file).read_text().split() if args.tile_ids_file else None
    results = load_results(base_dir, ids)
    print(f"{len(results)} tile(s) with a calibration_result.json", flush=True)
    if not results:
        raise SystemExit("nothing to score yet")

    per_tile, pooled = run_tables(results)
    retry_transient_io(per_tile.to_csv, base_dir / PER_TILE_NAME, index=False)
    retry_transient_io(pooled.to_csv, base_dir / "variant_runs_pooled.csv", index=False)
    cal = pooled[pooled.group == "calibration"].sort_values(["variant", "parameter", "alpha"])
    for r in cal.itertuples():
        print(f"{r.run_key}: n={r.n_tiles_scored}, CSI={r.CSI:.4f}, bias={r.bias:.4f}, HT={r.HT:.4f}, FAR={r.FAR:.4f}, "
              f"CSI_pop={r.CSI_pop:.4f}, bias_pop={r.bias_pop:.4f}")

    depth = depth_accuracy_table(base_dir, results, args.workers or available_cpus())
    if len(depth):
        retry_transient_io(depth.to_csv, base_dir / "variant_runs_depth_accuracy.csv", index=False)
        ref = depth[(depth.group == "calibration") & (depth.cells == "reference_wet") & (depth.sfincs_class_m == "all")]
        ref = ref.sort_values(["variant", "parameter", "alpha"])
        if len(ref):
            print("\nDepth vs SFINCS on every SFINCS-wet cell, calibration group (area / population; report only):")
        for key, g in ref.groupby("run_key", sort=False):
            g = g.set_index("weight")
            shares = "  ".join(f"{t:g} m " + "/".join(f"{g.at[w, f'within_{t:g}m']:.2f}" for w in g.index)
                               for t in (0.1, 0.2, 0.5))
            print(f"  {key}: within {shares}, bias {g.at['area', 'bias_m']:+.2f} m")

    selection = select_runs(pooled, args.select_by)
    retry_transient_io((base_dir / SELECTION_NAME).write_text, json.dumps(selection, indent=1), encoding="utf-8")
    print(f"\nSelected by {args.select_by} on {selection['select_group']} tiles (calibration / validation):")
    for variant, e in selection["variants"].items():
        cells = [f"CSI {g['CSI']:.4f}, CSI_pop {g.get('CSI_pop', float('nan')):.4f}, n {g['n_tiles_scored']}"
                 if g else "not run" for g in (e["calibration"], e["validation"])]
        print(f"  {variant}: {e['run_key']} - {' / '.join(cells)}")
    if "best_variant" in selection:
        print(f"best variant: {selection['best_variant']}")
    print(f"\nWrote variant_runs_per_tile.csv, variant_runs_pooled.csv and {SELECTION_NAME} in {base_dir}")


if __name__ == "__main__":
    main()
