"""Snakemake wrapper running one stage of one tile event (rules solve_eikonal, run_eikonal)."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from config_utils import catalog_source_path  # noqa: E402
from eikonal_runner import (  # noqa: E402
    log_run_timing,
    log_simulation_progress,
    run_tile_event,
    tile_output_complete,
)
from logs import configure_logging  # noqa: E402
from rasters import check_vertical_datum  # noqa: E402
from tiles import load_tile_grid  # noqa: E402

configure_logging()
model_outputs = snakemake.params.model_outputs
tile_id = snakemake.wildcards.tile_id
return_period = snakemake.wildcards.return_period
waterlevel_name = snakemake.wildcards.waterlevel_name
stage = snakemake.params.stage

# Read from the config, not a rule param: a new param would mark every existing output outdated.
check_vertical_datum(snakemake.input.dem, snakemake.config["vertical_datum"])
runner_kwargs = dict(
    dem_path=snakemake.input.dem, mask_path=snakemake.input.mask,
    friction_path=snakemake.input.friction, lake_river_surface_path=snakemake.input.lake_river_surface,
    model_outputs=model_outputs,
    preprocessing_inputs_dir=snakemake.params.preprocessing_inputs_dir,
    tile_grid_path=snakemake.params.tile_grid_path,
    flooding_config=snakemake.params.flooding_config,
    ocean_code=snakemake.params.ocean_code,
    static_level_inputs=snakemake.params.static_level_inputs,
    land_path=str(catalog_source_path(snakemake.config, "land_polygons")),
)
if stage == "solve":
    result = run_tile_event(tile_id, return_period, waterlevel_name, stage=stage,
                            output_path=snakemake.output.waterdepth, boundaries_path=snakemake.input.boundaries,
                            hydrograph_path=snakemake.params.hydrograph_path, **runner_kwargs)
else:
    result = run_tile_event(tile_id, return_period, waterlevel_name, stage=stage,
                            output_path=snakemake.output.waterdepth, solve_path=snakemake.input.solve, **runner_kwargs)

# Locally only a genuine solve gets a run-timing record: a first solve in run_timings/, an update in
# run_timings/update/ (as run_eikonal_cli.py's).
if result["outcome"] in ("solved", "updated"):
    log_run_timing(
        os.path.join(model_outputs, "run_timings", *(["update"] if stage == "update" else [])),
        tile_id, return_period, waterlevel_name,
        elapsed_s=result["solve_elapsed_s"],
        diagnostics=result["diagnostics"],
    )

# Per-tile milestone only, to keep the O(n_tiles) grid scan infrequent.
if stage == "update":
    n_scenarios_per_tile = snakemake.params.n_scenarios_per_tile
    if tile_output_complete(model_outputs, tile_id, n_scenarios_per_tile):
        tile_ids = load_tile_grid(snakemake.params.tile_grid_path)["tile_id"].astype(int).tolist()
        log_simulation_progress(
            model_outputs, os.path.join(model_outputs, "oom_tiles"), os.path.join(model_outputs, "skipped_tiles"),
            tile_ids, n_scenarios_per_tile,
        )
