"""Build the fine-grained tile grid of Wales's local-input validation, for one benchmark region.

Wales has no equivalent of England's `coastal_tiles.gpkg` (a natural 5km OS-grid tile
index baked in by England's own WCS download step, `ea_coastal_dtm.py`) -
`wales_dtm_32bit_cog.tif` is one pre-built 45GB COG with no tile index at all. This
script instead tiles a uniform 5km candidate grid directly over one named benchmark
region (`wales` for the whole country, `severn_estuary` or `menai_strait`:
`wales_nrw_floodzone_seas`'s own `regions` meta), then runs the same per-cell padding/hop-distance/tile-assignment pipeline as
`build_england_fine_tiles.py`, reusing `connectivity_tiling.py`'s primitives UNCHANGED.

5km cells (not coarser) matter here: the elevation filter (`_fine_tiles._floodable_cells`) keys
off each candidate's MIN elevation, not its mean - a coarser cell spanning both a low floodable
strip and high never-flooding terrain still has a low MIN and gets kept whole, since
nothing downstream re-applies the filter to a sub-piece. 5km also keeps results directly
comparable to England's own 5km-EA-core tile-count/hop characteristics.

Candidate cells are kept where the COG has valid pixels, so the `wales` box's English and
sea parts drop out. Every candidate cell is read in full at 1 m (~100 MB each), so the
`wales` region reads a large part of the 45 GB COG: run it as a job.

Usage:
    python build_wales_fine_tiles.py --config <config.yml> --region wales
"""

import argparse
import sys
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box as shapely_box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_utils import get_data_catalog, load_config  # noqa: E402
from logs import configure_logging  # noqa: E402
from tiles import fine_tiling_paths  # noqa: E402
import validation as v  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fine_tiles import _BNG, _floodable_cells, _padded_domain, _write_fine_tiling  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
_REGION_BUFFER_M = 5000.0  # margin added around the named region's own bbox before gridding

# Severn Estuary's own extreme sea levels (ea_coastal_design_sea_levels, "UK MAINLAND" series)
# are the SAME stations that set England's own _MAX_WATERLEVEL_M - confirmed this session by
# directly querying stations within 30km of the severn_estuary bbox (max t250 9.12 m, max
# c2_t250 9.54 m - identical to build_england_fine_tiles.py's own derivation). The Severn's are
# the highest extreme sea levels of the Welsh coast, so the floor only keeps more cells
# elsewhere in Wales (a superset, never a dropped floodable cell).
_MAX_WATERLEVEL_M = 10.0


def output_paths(config: dict, region: str) -> tuple[Path, Path]:
    """Return the tile grid and DEM-source manifest of `region`'s fine tiling.

    The whole country (region `wales`) is domain all_wales, as England's all_england.
    """
    domain = "all_wales" if region == "wales" else region
    return fine_tiling_paths(config["paths"]["processed_inputs_dir"], "wales", domain)


def run(config: dict, region: str) -> None:
    root = Path(config["paths"]["root"])
    cog_path = root / "inputs" / "validation" / "Wales" / "new_inputs" / "lidar_dem" / "wales_dtm_32bit_cog.tif"

    val_cfg = config["validation"]
    bench_catalog = get_data_catalog(_REPO_ROOT / val_cfg["benchmark_catalog"], root=val_cfg["benchmark_root"])
    v.fix_catalog_meta_encoding(bench_catalog, _REPO_ROOT / val_cfg["benchmark_catalog"])
    spec = v.load_benchmark_spec(bench_catalog, "wales_nrw_floodzone_seas")
    if not spec.regions or region not in spec.regions:
        raise ValueError(f"region {region!r} not in wales_nrw_floodzone_seas's regions: {sorted(spec.regions or {})}")
    region_bbox_4326 = spec.regions[region]
    region_bbox_bng = tuple(gpd.GeoSeries([shapely_box(*region_bbox_4326)], crs="EPSG:4326").to_crs(_BNG).total_bounds)

    minx, miny, maxx, maxy = region_bbox_bng
    cells = _floodable_cells(
        cog_path,
        (minx - _REGION_BUFFER_M, miny - _REGION_BUFFER_M, maxx + _REGION_BUFFER_M, maxy + _REGION_BUFFER_M),
        _MAX_WATERLEVEL_M,
    )
    if not cells:
        raise ValueError(f"no real LIDAR coverage/floodable cells found for region {region!r}")
    domains = [_padded_domain(cell, _BNG, "wales_5km_cell_plus_overlap") for cell in cells]

    catalog_paths = config["paths"]["hydromt_data_catalog"]
    if isinstance(catalog_paths, str):
        catalog_paths = [catalog_paths]
    catalog = get_data_catalog([_REPO_ROOT / p for p in catalog_paths], root=config["paths"]["root"])
    tiles_out, manifest_path = output_paths(config, region)
    _write_fine_tiling(config, catalog, domains, [f"cell at {cell}" for cell in cells],
                       tiles_out, manifest_path, "wales_lidar_dem")


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(_REPO_ROOT / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--region", required=True, choices=["wales", "severn_estuary", "menai_strait"],
                        help="one of wales_nrw_floodzone_seas's named regions (wales: the whole country)")
    args = parser.parse_args()
    run(load_config(args.config), args.region)


if __name__ == "__main__":
    main()
