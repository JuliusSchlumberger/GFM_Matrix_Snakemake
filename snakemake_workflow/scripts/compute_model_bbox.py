"""Compute a single tile's model domain bounding box (EPSG:4326)."""

import json
import sys
from pathlib import Path

import geopandas as gpd
from rasterio.warp import transform_bounds

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from config_utils import get_data_catalog, retry_transient_io  # noqa: E402
from rasters import compute_model_bbox, get_tile_bbox  # noqa: E402

tile = retry_transient_io(gpd.read_file, snakemake.input.tile_geometry)  # noqa: F821
if tile.crs.is_geographic:
    data_catalog = get_data_catalog(snakemake.params.data_catalog, root=snakemake.params.data_catalog_root)  # noqa: F821
    model_bbox = compute_model_bbox(
        data_catalog,
        "deltadtm",
        "deltadtm_mask",
        get_tile_bbox(tile),
        buffer_arcsec=snakemake.params.buffer_arcsec,  # noqa: F821
        elevation_threshold_m=snakemake.params.elevation_threshold_m,  # noqa: F821
    )
else:
    # A projected tile is cut to its exact square (extract_dem); its lon/lat box fetches the global layers.
    model_bbox = list(transform_bounds(tile.crs, "EPSG:4326", *tile.total_bounds, densify_pts=21))

with open(snakemake.output.model_bbox, "w") as f:  # noqa: F821
    json.dump(model_bbox, f)
