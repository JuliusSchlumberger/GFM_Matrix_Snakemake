"""Run one stage of the flood model for some or all events of one tile from a plain CLI call.

HPC entry point of the wave jobs (generate_hpc_simulation_jobs.py, via run_simulation_batch.py).
One process per tile and stage: what its events share is read once (eikonal_runner.TileScenarioRunner).
`--stage solve` writes each event's first solve (results/solve/), `--stage update` its final depth
from that first solve and the same-hop partners' (results/). An event whose stage output is current
(TileScenarioRunner.output_current) is skipped; every other one prints "tile <id> <event>: <outcome>"
to stdout ("current" when skipped), which run_simulation_batch.py counts as done. A failed event does
not stop the others; the exit code is 1 if any failed, and each failure is printed to stderr as
"FAILED <event>: <error>". Each return-period event that ran gets a run-timing record, its first
solve in run_timings/ and its update in run_timings/update/ (`elapsed_s`: the event's whole turn in
this process). The event static_<SLR> is the tile's static flood (SLR fingerprint at the first
configured return period); it gets no run-timing record.

Usage:
    python run_eikonal_cli.py --config <resolved_config.yml> --tile-id <id> --stage solve \\
        --events RP100_SLR_0 static_SLR_500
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
from config_utils import catalog_source_path  # noqa: E402
from eikonal_runner import TileScenarioRunner, log_run_timing  # noqa: E402
from output_paths import STATIC_EVENT, tile_event_output, tile_event_solve_output  # noqa: E402
from rasters import check_vertical_datum  # noqa: E402

STAGES = ("solve", "update")


def main() -> None:
    """Run one stage of each listed event of one tile, skipping current outputs."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to a fully-resolved config.yml (e.g. resolved_config.yml)")
    parser.add_argument("--tile-id", required=True)
    parser.add_argument("--stage", required=True, choices=STAGES,
                        help="solve: the first solve; update: the final depth from the same-hop partners' first solves")
    parser.add_argument("--events", nargs="+", required=True, metavar="RP_SLR",
                        help="<return period>_<SLR> of each run, e.g. RP100_SLR_0, or static_<SLR>")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    model_outputs = config["simulation"]["model_outputs"]
    # Group-shared preprocessing inputs for calibration sweeps; see preprocessing.smk.
    preprocessing_inputs_dir = config["simulation"]["preprocessing_inputs_dir"] or model_outputs
    tile_id = args.tile_id
    update = args.stage == "update"
    inputs_dir = os.path.join(preprocessing_inputs_dir, tile_id, "inputs")
    dem_path = os.path.join(inputs_dir, "dem.tif")
    timings_dir = os.path.join(model_outputs, "run_timings", *(["update"] if update else []))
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
        land_path=str(catalog_source_path(config, "land_polygons")),
    ) as runner:
        for event, waterlevel_name in scenarios:
            scenario = f"{event}_{waterlevel_name}"
            solve_path = str(tile_event_solve_output(model_outputs, tile_id, event, waterlevel_name))
            output_path = str(tile_event_output(model_outputs, tile_id, event, waterlevel_name)) if update else solve_path
            start = time.perf_counter()
            try:
                # No timing record for a current output: the run that wrote it wrote the real one.
                if runner.output_current(output_path, event, waterlevel_name, update=update):
                    print(f"tile {tile_id} {scenario}: current", flush=True)
                    continue
                if update:
                    result = runner.update(event, waterlevel_name, solve_path, output_path, fingerprint_return_period)
                else:
                    result = runner.solve(event, waterlevel_name, output_path, fingerprint_return_period)
            except Exception as exc:
                failed.append(scenario)
                traceback.print_exc()
                print(f"FAILED {scenario}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                continue
            if event != STATIC_EVENT:
                record = {key: result[key] for key in ("outcome", "skip_reason") if key in result}
                log_run_timing(timings_dir, tile_id, event, waterlevel_name, elapsed_s=time.perf_counter() - start,
                               diagnostics={**record, **result.get("diagnostics", {})})
            print(f"tile {tile_id} {scenario}: {result['outcome']} ({time.perf_counter() - start:.1f} s)", flush=True)
    if failed:
        print(f"tile {tile_id} {args.stage}: {len(failed)} of {len(scenarios)} event(s) failed: {','.join(failed)}",
              file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
