"""Compute and write a tile's first or final lake/river ground (eikonal_runner.compute_tile_lake_river_surface)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from boundaries import msl_stations  # noqa: E402
from eikonal_runner import compute_tile_lake_river_surface  # noqa: E402
from rasters import save_lake_river_surface  # noqa: E402

settings = snakemake.params.settings  # noqa: F821
surface, sea_distance, info = compute_tile_lake_river_surface(
    snakemake.input.dem, snakemake.input.mask, msl_stations(snakemake.params.static_level_inputs),  # noqa: F821
    k=int(snakemake.params.knn), idw_power=float(snakemake.params.idw_power), settings=settings,  # noqa: F821
    partner_surface_paths=list(snakemake.input.lower_partner_surfaces),  # noqa: F821
    same_hop_surface_paths=list(snakemake.input.same_partner_first_surfaces),  # noqa: F821
)
save_lake_river_surface(snakemake.input.dem, surface, sea_distance, snakemake.output.lake_river_surface,  # noqa: F821
                        snakemake.params.raster_config, settings)  # noqa: F821
print(f"lake/river surface ({settings['method']}): {info}", flush=True)
