"""Snakemake wrapper writing one tile's static flood depth for one SLR scenario (rule run_static_inundation)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from eikonal_runner import TileScenarioRunner  # noqa: E402
from logs import configure_logging  # noqa: E402

configure_logging()
with TileScenarioRunner(
    snakemake.wildcards.tile_id,  # noqa: F821
    dem_path=snakemake.input.dem, mask_path=snakemake.input.mask,  # noqa: F821
    friction_path=snakemake.input.friction,  # noqa: F821
    lake_river_surface_path=snakemake.input.lake_river_surface,  # noqa: F821
    boundaries_path=snakemake.input.boundaries,  # noqa: F821
    model_outputs=snakemake.params.model_outputs,  # noqa: F821
    preprocessing_inputs_dir=snakemake.params.preprocessing_inputs_dir,  # noqa: F821
    tile_grid_path=snakemake.params.tile_grid_path,  # noqa: F821
    flooding_config=snakemake.params.flooding_config,  # noqa: F821
    ocean_code=snakemake.params.ocean_code,  # noqa: F821
    static_level_inputs=snakemake.params.static_level_inputs,  # noqa: F821
) as runner:
    runner.run_static(snakemake.wildcards.waterlevel_name, snakemake.output.static_waterdepth,  # noqa: F821
                      snakemake.params.fingerprint_return_period)  # noqa: F821
