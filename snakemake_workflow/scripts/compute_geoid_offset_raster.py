"""Compute and cache the global EGM2008 -> XGM2019e geoid-offset raster (one-time)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from vertical_datum import write_geoid_offset_raster  # noqa: E402

write_geoid_offset_raster(
    target_gfc=snakemake.input.xgm2019e_gfc,  # noqa: F821
    egm2008_gfc=snakemake.input.egm2008_gfc,  # noqa: F821
    out_path=snakemake.output.offset_raster,  # noqa: F821
)
