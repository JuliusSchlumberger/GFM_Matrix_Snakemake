"""Snakemake wrapper running eikonal_runner.run_tile_scenario for one tile scenario.

A not-yet-computed hop>=1 neighbour fails the job without output. The rule does
not declare neighbour outputs as inputs, so run multi-hop grids wave by wave
(as case_studies/global_deltas/run_delta_floodmaps.py and the HPC wave barriers do) or
rerun until done.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from eikonal_runner import (  # noqa: E402
    log_run_timing,
    log_simulation_progress,
    run_tile_scenario,
    tile_output_complete,
)
from logs import configure_logging  # noqa: E402
from rasters import GLOBAL_VERTICAL_DATUM, check_vertical_datum  # noqa: E402
from tiles import load_tile_grid  # noqa: E402

configure_logging()
model_outputs = snakemake.params.model_outputs
tile_id = snakemake.wildcards.tile_id
return_period = snakemake.wildcards.return_period
waterlevel_name = snakemake.wildcards.waterlevel_name

# Read from the config, not a rule param: a new param would mark every existing output outdated.
check_vertical_datum(snakemake.input.dem, snakemake.config.get("vertical_datum") or GLOBAL_VERTICAL_DATUM)
result = run_tile_scenario(
    tile_id, return_period, waterlevel_name,
    dem_path=snakemake.input.dem, mask_path=snakemake.input.mask,
    friction_path=snakemake.input.friction, lake_river_surface_path=snakemake.input.lake_river_surface,
    boundaries_path=snakemake.input.boundaries,
    output_path=snakemake.output.waterdepth,
    model_outputs=model_outputs,
    preprocessing_inputs_dir=snakemake.params.preprocessing_inputs_dir,
    tile_grid_path=snakemake.params.tile_grid_path,
    flooding_config=snakemake.params.flooding_config,
    ocean_code=snakemake.params.ocean_code, river_code=snakemake.params.river_code,
    static_level_inputs=snakemake.params.static_level_inputs,
    hydrograph_path=snakemake.params.hydrograph_path,
)

# Locally only a genuine solve gets a run-timing record.
if result["outcome"] == "solved":
    log_run_timing(
        os.path.join(model_outputs, "run_timings"), tile_id, return_period, waterlevel_name,
        elapsed_s=result["solve_elapsed_s"],
        diagnostics=result["diagnostics"],
    )

# Per-tile milestone only, to keep the O(n_tiles) grid scan infrequent.
n_scenarios_per_tile = snakemake.params.n_scenarios_per_tile
if tile_output_complete(model_outputs, tile_id, n_scenarios_per_tile):
    tile_ids = load_tile_grid(snakemake.params.tile_grid_path)["tile_id"].astype(int).tolist()
    log_simulation_progress(
        model_outputs, os.path.join(model_outputs, "oom_tiles"), os.path.join(model_outputs, "skipped_tiles"),
        tile_ids, n_scenarios_per_tile,
    )
