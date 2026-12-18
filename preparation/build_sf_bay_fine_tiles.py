"""Build the fine tiling of an SF Bay region for its local-input validation.

SF Bay has no catalog `regions` dict to borrow a named test area from, as Wales has
(`wales_nrw_floodzone_seas`'s severn_estuary/menai_strait) - there is no SF Bay entry in
data_catalog_validation.yml at all (validation/validate_sf_bay.py is a standalone path).
A region is a CoSMoS depth raster whose bounds are the candidate-grid footprint, in place of
a catalog bbox: `bay` the 9-county mosaic, `alameda` the Alameda County extract
(`{root}/inputs/validation/California/alameda_flooding_slr000.zip`, read via zip://).

Otherwise follows build_wales_fine_tiles.py exactly: a uniform 5km candidate grid (see
that script's own docstring for why 5km, not coarser), a per-cell real-coverage + exact-
min-elevation filter against the DEM (the catalog's `sf_bay_lidar_dem` entry, EPSG:26910 -
no reprojection needed between the benchmark's own CRS and the DEM's, unlike Wales's
BNG<->4326 step), then writes them as touching squares like build_wales_fine_tiles.py.

`_MAX_WATERLEVEL_M` here is derived from COAST-RP (not a local design-levels product - SF
Bay's boundary stays global, datasource.txt): max storm_tide_rp_0250 among COAST-RP stations
within the Bay Area bbox is 1.725 m, vs England/Wales's
~9.1-9.5 m (Severn/Bristol Channel has one of the world's largest tidal ranges) - SF Bay's
real levels are far smaller, so a looser 5.0 m ceiling (comfortably covers MDT + any local
amplification) is used rather than reusing England/Wales's 10.0 m by rote.

Usage:
    python build_sf_bay_fine_tiles.py --config <config.yml> --region bay|alameda [--max-cells-m 100 --anchor sw]
"""

import argparse
import sys
from pathlib import Path

import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_utils import load_config, load_data_catalog  # noqa: E402
from logs import configure_logging  # noqa: E402
from tiles import fine_tiling_paths  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fine_tiles import ANCHORS, _floodable_cells, _write_fine_tiling, group_cells, lattice_origin  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SF_BAY_CRS = "EPSG:26910"

# See module docstring for derivation.
_MAX_WATERLEVEL_M = 5.0

_ALAMEDA_BENCHMARK_ZIP_MEMBER = "flooding/v2.1/county_alameda_flddepth_slr000_w100.tif"
_REGIONS = {
    "alameda": lambda root: (
        f"zip://{root}/inputs/validation/California/alameda_flooding_slr000.zip!{_ALAMEDA_BENCHMARK_ZIP_MEMBER}"
    ),
    # The 9-county CoSMoS mosaic validate_sf_bay.py scores against by default.
    "bay": lambda root: f"{root}/inputs/validation/California/flooding/sf_bay_flddepth_slr000_w100_mosaic.tif",
}


def output_paths(config: dict, region: str) -> tuple[Path, Path]:
    """Return the tile grid and DEM-source manifest of `region`'s fine tiling."""
    return fine_tiling_paths(config["paths"]["processed_inputs_dir"], "san_francisco_bay", region)


def run(config: dict, region: str, max_cells_m: float | None = None, anchor: str = "sw") -> None:
    root = Path(config["paths"]["root"])

    catalog = load_data_catalog(config)
    dem_path = Path(catalog["sf_bay_lidar_dem"].path)

    benchmark_path = _REGIONS[region](root)
    with rasterio.open(benchmark_path) as src:
        if str(src.crs) != _SF_BAY_CRS:
            raise ValueError(f"{region} benchmark raster CRS {src.crs} != expected {_SF_BAY_CRS}")
        region_bbox = tuple(src.bounds)
    print(f"region {region!r} bbox ({_SF_BAY_CRS}): {region_bbox}")

    cells = _floodable_cells(dem_path, region_bbox, _MAX_WATERLEVEL_M, lattice_origin(dem_path))
    if not cells:
        raise ValueError(f"no real LIDAR coverage/floodable cells found for region {region!r}")
    if max_cells_m is not None:
        with rasterio.open(dem_path) as src:
            cells = group_cells(cells, max_cells_m, abs(src.transform.a), anchor)

    tiles_out, manifest_path = output_paths(config, region)
    _write_fine_tiling(config, catalog, cells, _SF_BAY_CRS, [f"cell at {cell}" for cell in cells],
                       tiles_out, manifest_path, "sf_bay_lidar_dem")


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(_REPO_ROOT / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--region", required=True, choices=list(_REGIONS),
                        help="hardcoded test area - no catalog regions dict exists for SF Bay")
    parser.add_argument("--max-cells-m", type=float, default=None,
                        help="group the 5 km cells into tiles of at most this many million pixels")
    parser.add_argument("--anchor", choices=ANCHORS, default="sw", help="corner the groups are laid from")
    args = parser.parse_args()
    run(load_config(args.config), args.region, args.max_cells_m, args.anchor)


if __name__ == "__main__":
    main()
