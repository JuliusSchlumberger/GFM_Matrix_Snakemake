"""Compute the coarse-resolution flood fraction for one (chunk, RP, SLR) scenario (rasters.write_flood_fraction)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from rasters import write_flood_fraction  # noqa: E402

write_flood_fraction(
    waterdepth_path=snakemake.input.waterdepth,          # noqa: F821
    population_path=snakemake.input.population,          # noqa: F821
    threshold_m=snakemake.params.threshold_m,            # noqa: F821
    output_path=snakemake.output.flood_fraction,         # noqa: F821
    block_size=snakemake.params.block_size,              # noqa: F821
)
