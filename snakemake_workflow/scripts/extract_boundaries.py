"""Extract a tile's water-level boundary points of every return period and SLR scenario."""

import sys
from pathlib import Path

import geopandas as gpd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from boundaries import extract_tile_boundaries, save_tile_boundaries  # noqa: E402
from config_utils import retry_transient_io  # noqa: E402
from logs import configure_logging  # noqa: E402

configure_logging()
bc_cfg = snakemake.params.bc_cfg  # noqa: F821
tile = retry_transient_io(gpd.read_file, snakemake.input.tile_geometry)  # noqa: F821
caches = dict(zip(snakemake.params.scenarios, snakemake.input.stations_caches))  # noqa: F821

# select_stations_for_tile is distance-only and cannot see thin land barriers; the coarse
# long-range ocean-connectivity pass of extract_tile_boundaries removes such stations.
stations = extract_tile_boundaries(
    tile, caches,
    buffer_deg=bc_cfg["station_search_buffer_deg"],
    min_search_size_deg=bc_cfg["station_search_min_size_deg"],
    mask_dir=snakemake.params.mask_dir,  # noqa: F821
    connectivity_resolution_m=bc_cfg["connectivity_resolution_m"],
    connectivity_water_fraction_threshold=bc_cfg["connectivity_water_fraction_threshold"],
)
if stations.empty:
    print(f"  no water-level station found for tile {snakemake.wildcards.tile_id} in any scenario - "  # noqa: F821, T201
          "writing an empty boundaries file")
save_tile_boundaries(stations, snakemake.output.boundaries)  # noqa: F821
