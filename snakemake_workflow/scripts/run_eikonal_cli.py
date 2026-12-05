"""Run the flood model for some or all scenarios of one tile from a plain CLI call.

HPC entry point of the wave jobs (generate_hpc_simulation_jobs.py, via run_simulation_batch.py).
One process per tile: what its scenarios share is read once (eikonal_runner.TileScenarioRunner).
A scenario whose output is current is skipped; every other outcome gets a run-timing record. Each
scenario that ends prints "tile <id> <scenario>: <outcome>" to stdout ("current" when skipped),
which run_simulation_batch.py counts as done. A failed scenario does not stop the others; the exit
code is 1 if any failed, and each failure is printed to stderr as "FAILED <scenario>: <error>".
The event static_<SLR> writes the tile's static flood (TileScenarioRunner.run_static, SLR
fingerprint at the first configured return period); it gets no run-timing record.

Usage:
    python run_eikonal_cli.py --config <resolved_config.yml> --tile-id <id> --events RP100_SLR_0 static_SLR_500
"""

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from boundaries import BOUNDARIES_FILENAME, static_level_inputs, storm_tide_hydrograph_path  # noqa: E402
from eikonal_runner import TileScenarioRunner, log_run_timing  # noqa: E402
from output_paths import STATIC_EVENT, tile_event_output  # noqa: E402
from rasters import check_vertical_datum  # noqa: E402


def main() -> None:
    """Solve, skip or write a placeholder for each listed scenario of one tile."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to a fully-resolved config.yml (e.g. resolved_config.yml)")
    parser.add_argument("--tile-id", required=True)
    parser.add_argument("--events", nargs="+", required=True, metavar="RP_SLR",
                        help="<return period>_<SLR> of each run, e.g. RP100_SLR_0, or static_<SLR>")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    model_outputs = config["simulation"]["model_outputs"]
    # Group-shared preprocessing inputs for calibration sweeps; see preprocessing.smk.
    preprocessing_inputs_dir = config["simulation"]["preprocessing_inputs_dir"] or model_outputs
    tile_id = args.tile_id
    inputs_dir = os.path.join(preprocessing_inputs_dir, tile_id, "inputs")
    dem_path = os.path.join(inputs_dir, "dem.tif")
    timings_dir = os.path.join(model_outputs, "run_timings")
    scenarios = [event.split("_", 1) for event in args.events]
    fingerprint_return_period = f"RP{config['boundary_conditions']['return_periods'][0]}"

    check_vertical_datum(dem_path, config["vertical_datum"])
    failed = []
    with TileScenarioRunner(
        tile_id,
        dem_path=dem_path, mask_path=os.path.join(inputs_dir, "mask.tif"),
        friction_path=os.path.join(inputs_dir, "friction.tif"),
        lake_river_surface_path=os.path.join(inputs_dir, "lake_river_surface.tif"),
        boundaries_path=os.path.join(inputs_dir, BOUNDARIES_FILENAME),
        model_outputs=model_outputs, preprocessing_inputs_dir=preprocessing_inputs_dir,
        tile_grid_path=config["tile_grid"]["path"], flooding_config=config["simulation"]["flooding"],
        ocean_code=config["tile_generation"]["ocean_code"],
        # Staged to node-local scratch: GDAL/OGR's SQLite lock on a gpkg can
        # hang indefinitely on the shared data root from a cluster compute node.
        stage_boundaries=True,
        static_level_inputs=static_level_inputs(config),
        hydrograph_path=str(storm_tide_hydrograph_path(config)),
    ) as runner:
        for return_period, waterlevel_name in scenarios:
            scenario = f"{return_period}_{waterlevel_name}"
            static = return_period == STATIC_EVENT
            output_path = str(tile_event_output(model_outputs, tile_id, return_period, waterlevel_name))
            start = time.perf_counter()
            try:
                # No timing record for a current output: the earlier solve wrote the real one.
                if runner.output_current(output_path, return_period, waterlevel_name):
                    print(f"tile {tile_id} {scenario}: current", flush=True)
                    continue
                result = (runner.run_static(waterlevel_name, output_path, fingerprint_return_period) if static
                          else runner.run(return_period, waterlevel_name, output_path))
            except Exception as exc:
                failed.append(scenario)
                traceback.print_exc()
                print(f"FAILED {scenario}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                continue
            if not static:
                if result["outcome"] == "solved":
                    record = {"outcome": "solved", **result["diagnostics"]}
                else:
                    record = {k: v for k, v in result.items() if k in ("outcome", "skip_reason")}
                log_run_timing(timings_dir, tile_id, return_period, waterlevel_name,
                               elapsed_s=time.perf_counter() - start, diagnostics=record)
            print(f"tile {tile_id} {scenario}: {result['outcome']} ({time.perf_counter() - start:.1f} s)", flush=True)
    if failed:
        print(f"tile {tile_id}: {len(failed)} of {len(scenarios)} scenario(s) failed: {','.join(failed)}",
              file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
