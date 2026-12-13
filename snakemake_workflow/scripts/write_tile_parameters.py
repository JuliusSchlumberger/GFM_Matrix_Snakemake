"""Write the per-tile attenuation parameters of a best-per-tile run (flood_variants.RUN_NAMES).

Production: each calibrated tile gets the value with its highest area CSI against SFINCS
(calibration_results.best_runs: ties, and tiles where nothing floods, keep the calibrated value of
all tiles), from the calibration's variant_runs_per_tile.csv. Tiles the calibration does not hold
(hop >= 1: no coast of their own, so no SFINCS run) get the calibrated value of all tiles.

Any other scenario (--production-config): each tile gets the value of the production tile it
overlaps most, by location because a fine tiling numbers its tiles anew; a tile outside
production's grid gets the calibrated value of all tiles.

Usage:
    python snakemake_workflow/scripts/write_tile_parameters.py --config <production's best-per-tile config>
    python snakemake_workflow/scripts/write_tile_parameters.py --config <a scenario's best-per-tile config> \
        --production-config <production's config of the same run>
"""

import argparse
import io
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely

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


def tile_parameters_by_location(tiles: gpd.GeoDataFrame, production_tiles: gpd.GeoDataFrame,
                                production_table: pd.DataFrame, global_value: float) -> pd.DataFrame:
    """Return tile_id, parameter, source and production_tile_id of every tile of `tiles`.

    parameter and source are those of the production tile with the largest overlap (the lowest id
    of equal ones); without any overlap, `global_value`, source global_value and no id.
    """
    own = tiles[["tile_id", "geometry"]].to_crs(production_tiles.crs)
    other = production_tiles[["tile_id", "geometry"]].rename(columns={"tile_id": "production_tile_id"})
    pairs = own.sjoin(other, predicate="intersects").drop(columns="index_right")
    partner = other.set_index("production_tile_id").geometry.loc[pairs["production_tile_id"]]
    # Only ranks the partners of one tile, so the degrees of a geographic CRS serve as well as metres.
    pairs["overlap"] = shapely.area(shapely.intersection(pairs.geometry.to_numpy(), partner.to_numpy()))
    pairs = pairs[pairs["overlap"] > 0].sort_values(["tile_id", "overlap", "production_tile_id"],
                                                    ascending=[True, False, True]).drop_duplicates("tile_id")
    missing = sorted(set(pairs["production_tile_id"]) - set(production_table["tile_id"]))
    if missing:
        raise ValueError(f"production's table has no parameter for {len(missing)} of its tile(s), e.g. {missing[:5]}")
    values = production_table.rename(columns={"tile_id": "production_tile_id"})
    values = values[["production_tile_id", "parameter", "source"]]
    out = pd.DataFrame({"tile_id": sorted(tiles["tile_id"].astype(int))})
    out = out.merge(pairs[["tile_id", "production_tile_id"]], on="tile_id", how="left").merge(
        values, on="production_tile_id", how="left")
    out["parameter"] = out["parameter"].fillna(float(global_value))
    out["source"] = out["source"].fillna("global_value")
    out["production_tile_id"] = out["production_tile_id"].astype("Int64")
    return out[["tile_id", "parameter", "source", "production_tile_id"]]


def _calibrated_table(config: dict, variant: str, global_value: float) -> pd.DataFrame:
    base = Path(config["paths"]["root"]) / BASE_DIR_NAME
    return tile_parameters(pd.read_csv(base / ANALYSIS_DIR / PER_TILE_NAME), variant, global_value,
                           [int(t) for t in (base / "tile_ids.txt").read_text().split()],
                           load_tile_grid(config["tile_grid"]["path"])["tile_id"].astype(int).tolist())


def _production_table(config: dict, production: dict, global_value: float) -> pd.DataFrame:
    name = config["paths"]["run"].rpartition("__")[2]
    if production["paths"]["run"] != f"{production['paths']['production_run']}__{name}":
        raise SystemExit(f"--production-config must be production's {name!r} run, not {production['paths']['run']}")
    table = production["simulation"]["flooding"][TILE_PARAMETERS_KEY]
    if not Path(table).exists():
        raise SystemExit(f"{table} not found: production's run writes it first (hpc/plans/production_eikonal.yml)")
    return tile_parameters_by_location(load_tile_grid(config["tile_grid"]["path"]),
                                       load_tile_grid(production["tile_grid"]["path"]), pd.read_csv(table), global_value)


def main() -> None:
    """Write the run's tile_parameters.csv; refuse to change it under existing results."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="config of a best-per-tile run (materialize_configs.py)")
    parser.add_argument("--production-config", default=None,
                        help="for a scenario other than production: production's config of the same best-per-tile run")
    args = parser.parse_args()
    config = load_config(args.config)
    flooding = config["simulation"]["flooding"]
    if TILE_PARAMETERS_KEY not in flooding:
        raise SystemExit(f"{args.config} is no best-per-tile run: no simulation.flooding.{TILE_PARAMETERS_KEY}")
    variant = next(v for v, spec in VARIANTS.items()
                   if (spec["model"], spec["friction_source"], spec["cap"])
                   == (flooding["model"], flooding["friction_source"], flooding["volume_cap"]["enabled"]))
    global_value = flooding[PARAMETER_KEY[flooding["friction_source"]]]
    is_production = config["paths"]["run"].rpartition("__")[0] == config["paths"]["production_run"]
    if is_production == bool(args.production_config):
        raise SystemExit(f"{config['paths']['run']}: --production-config is for every scenario but production, whose "
                         "tile ids alone are the calibration's")
    table = (_production_table(config, load_config(args.production_config), global_value) if args.production_config
             else _calibrated_table(config, variant, global_value))

    out = Path(flooding[TILE_PARAMETERS_KEY])
    buffer = io.StringIO()
    table.to_csv(buffer, index=False, lineterminator="\n")
    if (out.exists() and out.read_text(encoding="utf-8") != buffer.getvalue()
            and any(Path(config["simulation"]["model_outputs"]).glob("*/results"))):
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
