"""Resolve and cache the population raster, geogunit IDs and land rasters for one spatial chunk."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from config_utils import get_data_catalog  # noqa: E402
from exposure_grid import prepare_exposure_grid_chunk  # noqa: E402

data_catalog = get_data_catalog(snakemake.params.data_catalog, root=snakemake.params.data_catalog_root)  # noqa: F821

prepare_exposure_grid_chunk(
    reference_path=snakemake.input.reference,  # noqa: F821
    data_catalog=data_catalog,
    population_source=snakemake.params.population_source,  # noqa: F821
    geogunit_source=snakemake.params.geogunit_source,  # noqa: F821
    population_output_path=snakemake.output.population,  # noqa: F821
    geogunit_output_path=snakemake.output.geogunit,  # noqa: F821
    mask_path=snakemake.params.deltadtm_mask,  # noqa: F821
    land_mask_output_path=snakemake.output.land_mask,  # noqa: F821
    land_grid_output_path=snakemake.output.land_grid,  # noqa: F821
    block_size=snakemake.params.block_size,  # noqa: F821
)
