"""Write the per-tile attenuation parameters of a best-per-tile run (flood_variants.RUN_NAMES).

Each calibrated tile gets the value with its highest area CSI against SFINCS
(calibration_results.best_runs: ties, and tiles where nothing floods, keep the calibrated value of
all tiles), from the calibration's variant_runs_per_tile.csv. Tiles the calibration does not hold
(hop >= 1: no coast of their own, so no SFINCS run) get the calibrated value of all tiles.

Usage:
    python snakemake_workflow/scripts/write_tile_parameters.py --config <a best-per-tile run's config>
"""

import argparse
import io
import sys
from pathlib import Path

import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO / "src"), str(_REPO / "sfincs_tiles")]
from calibration_paths import ANALYSIS_DIR, BASE_DIR_NAME, PER_TILE_NAME  # noqa: E402
from calibration_results import best_runs  # noqa: E402
from config_utils import atomic_write, load_config  # noqa: E402
from flood_variants import PARAMETER_KEY, TILE_PARAMETERS_KEY, VARIANTS, run_key  # noqa: E402
from tiles import load_tile_grid  # noqa: E402


def tile_parameters(per_tile: pd.DataFrame, variant: str, global_value: float, calibrated_ids: list[int],
                    grid_ids: list[int]) -> pd.DataFrame:
    """Return tile_id, parameter and source (best_per_tile or global_value) of every tile of the grid.

    Raises ValueError unless every calibrated tile on the grid is scored at every swept value.
    """
    runs = per_tile[per_tile["variant"] == variant]
    n_values = runs["run_key"].nunique()
    scored = runs.groupby("tile_id")["run_key"].nunique()
    calibrated = sorted(set(calibrated_ids) & set(grid_ids))
    incomplete = [t for t in calibrated if scored.get(t, 0) != n_values]
    if not calibrated or incomplete:
        raise ValueError(f"{variant}: {len(incomplete)} of {len(calibrated)} calibrated tile(s) not scored at every "
                         f"swept value, e.g. {incomplete[:5]}")
    global_key = run_key(variant, global_value)
    if global_key not in set(runs["run_key"]):
        raise ValueError(f"{variant}: the calibrated value {global_value:g} is not among the swept ones")
    best = best_runs(per_tile, variant, global_key).map(runs.drop_duplicates("run_key").set_index("run_key")["parameter"])
    out = pd.DataFrame({"tile_id": sorted(grid_ids)})
    out["parameter"] = out["tile_id"].map(best.reindex(calibrated)).astype(float)
    out["source"] = out["parameter"].notna().map({True: "best_per_tile", False: "global_value"})
    out["parameter"] = out["parameter"].fillna(float(global_value))
    return out


def main() -> None:
    """Write the run's tile_parameters.csv; refuse to change it under existing results."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="config of a best-per-tile run (materialize_configs.py)")
    args = parser.parse_args()
    config = load_config(args.config)
    flooding = config["simulation"]["flooding"]
    if TILE_PARAMETERS_KEY not in flooding:
        raise SystemExit(f"{args.config} is no best-per-tile run: no simulation.flooding.{TILE_PARAMETERS_KEY}")
    variant = next(v for v, spec in VARIANTS.items()
                   if (spec["model"], spec["friction_source"], spec["cap"])
                   == (flooding["model"], flooding["friction_source"], flooding["volume_cap"]["enabled"]))
    base = Path(config["paths"]["root"]) / BASE_DIR_NAME
    table = tile_parameters(
        pd.read_csv(base / ANALYSIS_DIR / PER_TILE_NAME), variant,
        flooding[PARAMETER_KEY[flooding["friction_source"]]],
        [int(t) for t in (base / "tile_ids.txt").read_text().split()],
        load_tile_grid(config["tile_grid"]["path"])["tile_id"].astype(int).tolist())

    out = Path(flooding[TILE_PARAMETERS_KEY])
    buffer = io.StringIO()
    table.to_csv(buffer, index=False, lineterminator="\n")
    if (out.exists() and out.read_text(encoding="utf-8") != buffer.getvalue()
            and Path(config["simulation"]["model_outputs"]).exists()):
        raise SystemExit(f"{out} would change but {config['simulation']['model_outputs']} holds results solved with it: "
                         "clear those first")
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(out, lambda f: f.write(buffer.getvalue()), encoding="utf-8", newline="")
    n_best = int((table["source"] == "best_per_tile").sum())
    quantiles = table["parameter"].quantile([0.1, 0.5, 0.9]).tolist()
    print(f"wrote {out}: {variant}, {n_best} tile(s) at their best value, {len(table) - n_best} at the calibrated one; "
          "p10/p50/p90 " + "/".join(f"{q:g}" for q in quantiles))


if __name__ == "__main__":
    main()
