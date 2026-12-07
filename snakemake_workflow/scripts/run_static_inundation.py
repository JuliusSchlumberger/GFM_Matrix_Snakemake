"""Snakemake wrapper running one stage of a tile's static flood (rules solve_static_inundation, run_static_inundation)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from eikonal_runner import run_tile_event  # noqa: E402
from logs import configure_logging  # noqa: E402
from output_paths import STATIC_EVENT  # noqa: E402

configure_logging()
stage = snakemake.params.stage
stage_kwargs = ({"boundaries_path": snakemake.input.boundaries} if stage == "solve"
                else {"solve_path": snakemake.input.solve})
run_tile_event(
    snakemake.wildcards.tile_id, STATIC_EVENT, snakemake.wildcards.waterlevel_name,
    stage=stage, output_path=snakemake.output.static_waterdepth,
    fingerprint_return_period=snakemake.params.fingerprint_return_period,
    dem_path=snakemake.input.dem, mask_path=snakemake.input.mask,
    friction_path=snakemake.input.friction,
    lake_river_surface_path=snakemake.input.lake_river_surface,
    model_outputs=snakemake.params.model_outputs,
    preprocessing_inputs_dir=snakemake.params.preprocessing_inputs_dir,
    tile_grid_path=snakemake.params.tile_grid_path,
    flooding_config=snakemake.params.flooding_config,
    ocean_code=snakemake.params.ocean_code,
    static_level_inputs=snakemake.params.static_level_inputs,
    **stage_kwargs,
)
