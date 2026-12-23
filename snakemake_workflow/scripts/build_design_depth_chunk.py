"""Write one chunk's 30 m design depth and design floodplain at one design SLR (exposure_fractions)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from config_utils import get_data_catalog  # noqa: E402
from exposure_fractions import write_design_depth_chunk  # noqa: E402
from protection import design_return_periods, snap_return_period  # noqa: E402

params = snakemake.params  # noqa: F821
return_periods = [int(rp) for rp in params.return_periods]
catalog = get_data_catalog(params.data_catalog, root=params.data_catalog_root)
flopros = catalog.get_dataframe(params.flopros_source)

write_design_depth_chunk(
    depth_paths=dict(zip(return_periods, snakemake.input.waterdepth)),  # noqa: F821
    geogunit_path=snakemake.input.geogunit,  # noqa: F821
    land_mask_path=snakemake.input.land_mask,  # noqa: F821
    population_path=snakemake.input.population,  # noqa: F821
    design_rp=design_return_periods(flopros, return_periods, float(params.default_rp)),
    default_rp=snap_return_period(float(params.default_rp), return_periods),
    threshold_cm=int(round(float(params.threshold_m) * 100)),
    design_depth_path=snakemake.output.design_depth,  # noqa: F821
    floodplain_path=snakemake.output.floodplain,  # noqa: F821
    block_size=params.block_size,
)
