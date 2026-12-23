"""Write one chunk's exposure fractions for one event (exposure_fractions.write_exposure_fractions)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from exposure_fractions import write_exposure_fractions  # noqa: E402

params = snakemake.params  # noqa: F821
write_exposure_fractions(
    event_path=snakemake.input.waterdepth,  # noqa: F821
    design_depth_paths=dict(zip(params.design_names, snakemake.input.design_depth)),  # noqa: F821
    land_mask_path=snakemake.input.land_mask,  # noqa: F821
    population_path=snakemake.input.population,  # noqa: F821
    threshold_cm=int(round(float(params.threshold_m) * 100)),
    output_path=snakemake.output.exposure_fractions,  # noqa: F821
    block_size=params.block_size,
)
