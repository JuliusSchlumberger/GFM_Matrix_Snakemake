"""Build a small, bounded fine-grained tile cluster for SF Bay's local-input validation.

SF Bay has no catalog `regions` dict to borrow a named test area from the way Wales did
(`wales_nrw_floodzone_seas`'s severn_estuary/menai_strait) - there is no SF Bay entry in
data_catalog_validation.yml at all (validation/validate_sf_bay.py is a standalone path).
Alameda County is used instead (user, 2026-11-06): a per-county CoSMoS depth raster is
already staged at
`{root}/inputs/validation/California/alameda_flooding_slr000.zip` - its own bounds
(read directly via rasterio's zip:// VFS, no extraction needed) are the candidate-grid
footprint here, in place of a catalog bbox.

Otherwise follows build_wales_fine_tiles.py exactly: a uniform 5km candidate grid (see
that script's own docstring for why 5km, not coarser), a per-cell real-coverage + exact-
min-elevation filter against the DEM (the catalog's `sf_bay_lidar_dem` entry, EPSG:26910 -
no reprojection needed between the benchmark's own CRS and the DEM's, unlike Wales's
BNG<->4326 step), then the same hop-distance/tile-assignment pipeline from
connectivity_tiling.py, unchanged.

`_MAX_WATERLEVEL_M` here is derived from COAST-RP (not a local design-levels product - SF
Bay's boundary stays global, datasource.txt): max storm_tide_rp_0250 among COAST-RP stations
within the Bay Area bbox is 1.725 m (queried directly this session), vs England/Wales's
~9.1-9.5 m (Severn/Bristol Channel has one of the world's largest tidal ranges) - SF Bay's
real levels are far smaller, so a looser 5.0 m ceiling (comfortably covers MDT + any local
amplification) is used rather than reusing England/Wales's 10.0 m by rote.

Usage:
    python build_sf_bay_fine_tiles.py --config <config.yml> --region alameda
"""

import argparse
import sys
from pathlib import Path

import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_utils import get_data_catalog, load_config  # noqa: E402
from logs import configure_logging  # noqa: E402
from tiles import fine_tiling_paths  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fine_tiles import _floodable_cells, _padded_domain, _write_fine_tiling  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SF_BAY_CRS = "EPSG:26910"

# See module docstring for derivation.
_MAX_WATERLEVEL_M = 5.0

_ALAMEDA_BENCHMARK_ZIP_MEMBER = "flooding/v2.1/county_alameda_flddepth_slr000_w100.tif"
_REGIONS = {
    "alameda": lambda root: (
        f"zip://{root}/inputs/validation/California/alameda_flooding_slr000.zip!{_ALAMEDA_BENCHMARK_ZIP_MEMBER}"
    ),
}


def output_paths(config: dict, region: str) -> tuple[Path, Path]:
    """Return the tile grid and DEM-source manifest of `region`'s fine tiling."""
    return fine_tiling_paths(config["paths"]["processed_inputs_dir"], "san_francisco_bay", region)


def run(config: dict, region: str) -> None:
    root = Path(config["paths"]["root"])

    catalog_paths = config["paths"]["hydromt_data_catalog"]
    if isinstance(catalog_paths, str):
        catalog_paths = [catalog_paths]
    catalog = get_data_catalog([_REPO_ROOT / p for p in catalog_paths], root=config["paths"]["root"])
    dem_path = Path(catalog["sf_bay_lidar_dem"].path)

    benchmark_path = _REGIONS[region](root)
    with rasterio.open(benchmark_path) as src:
        if str(src.crs) != _SF_BAY_CRS:
            raise ValueError(f"{region} benchmark raster CRS {src.crs} != expected {_SF_BAY_CRS}")
        region_bbox = tuple(src.bounds)
    print(f"region {region!r} bbox ({_SF_BAY_CRS}): {region_bbox}")

    cells = _floodable_cells(dem_path, region_bbox, _MAX_WATERLEVEL_M)
    if not cells:
        raise ValueError(f"no real LIDAR coverage/floodable cells found for region {region!r}")
    domains = [_padded_domain(cell, _SF_BAY_CRS, "sf_bay_5km_cell_plus_overlap") for cell in cells]

    tiles_out, manifest_path = output_paths(config, region)
    _write_fine_tiling(config, catalog, domains, [f"cell at {cell}" for cell in cells],
                       tiles_out, manifest_path, "sf_bay_lidar_dem")


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(_REPO_ROOT / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--region", required=True, choices=list(_REGIONS),
                        help="hardcoded test area - no catalog regions dict exists for SF Bay")
    args = parser.parse_args()
    run(load_config(args.config), args.region)


if __name__ == "__main__":
    main()
