"""Build hop_distance-closed subsets of the production tile grid for case-study runs.

Core = tiles intersecting each named benchmark region SEPARATELY (multi-region
countries span the globe, so a bbox union is wrong), or the tiles under a footprint
(a local-input scenario's fine tiles, a case polygon; its first layer). Core is closed
over lower-hop neighbours with the same intersects query as run_eikonal at runtime;
missing neighbours would silently underflood hop>=1 tiles. hop_distance and
tile_id are copied from the production grid, never recomputed on the subset.
A footprint's subset goes to --out; a benchmark region's to --out or the grid's
subsets/calibration/<key>_<region>.gpkg; each group's to <--out-dir or subsets/calibration/>/<group>.gpkg.
Review the printed core-vs-closure report before using the output.

Usage:
    python select_country_tiles.py --config <config.yml> [--groups <group> ...] [--out-dir <dir>]
    python select_country_tiles.py --config <config.yml> \\
        --benchmark-key scotland_sepa_coastal_m --region firth_of_forth [--out <subset.gpkg>]
    python select_country_tiles.py --config <config.yml> --footprint <fine_tiles.gpkg> --out <subset.gpkg>
"""

import argparse
import sys
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box as shapely_box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_utils import load_config  # noqa: E402
from tiles import load_tile_grid, tiling_subsets_dir  # noqa: E402
from validation import find_benchmark_keys, load_benchmark_catalog  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]

GROUPS = {
    # GBR coastal benchmarks: Wales, Scotland, England (no Northern Ireland).
    "gbr_wales_scotland": ["GBR"],
    "new_brunswick": ["CAN"],
}


def _core_tile_ids(tile_grid: gpd.GeoDataFrame, catalog, country_isos: list[str]) -> set[int]:
    # Per named region, never a bbox union across regions.
    core: set[int] = set()
    seen = []
    for key in find_benchmark_keys(catalog, country_isos):
        meta = catalog.get_source(key).meta or {}
        regions = meta.get("regions") or {}
        if not regions:
            raise ValueError(f"{key} has no meta.regions: its area cannot be selected (one bbox over a "
                             f"multi-region benchmark is wrong)")
        for region_name, bbox in regions.items():
            region_geom = shapely_box(*bbox)
            hits = tile_grid[tile_grid.geometry.intersects(region_geom)]
            core |= set(hits["tile_id"].astype(int))
            seen.append(f"{key}:{region_name} ({len(hits)} tiles)")
    print(f"  regions processed ({len(seen)}):")
    for line in seen:
        print(f"    {line}")
    return core


def _core_tile_ids_single_region(tile_grid: gpd.GeoDataFrame, catalog, benchmark_key: str, region_name: str) -> set[int]:
    meta = catalog.get_source(benchmark_key).meta or {}
    regions = meta.get("regions") or {}
    if region_name not in regions:
        raise KeyError(f"{benchmark_key} has no region {region_name!r}; available: {sorted(regions)}")
    region_geom = shapely_box(*regions[region_name])
    hits = tile_grid[tile_grid.geometry.intersects(region_geom)]
    print(f"  region processed: {benchmark_key}:{region_name} ({len(hits)} tiles)")
    return set(hits["tile_id"].astype(int))


def core_tile_ids_under_footprint(tile_grid: gpd.GeoDataFrame, footprint: gpd.GeoDataFrame) -> set[int]:
    """Return the tile_ids whose area overlaps the footprint's (edge contact alone does not count)."""
    area = footprint.to_crs(tile_grid.crs).geometry.unary_union
    hits = tile_grid[tile_grid.geometry.intersects(area) & ~tile_grid.geometry.touches(area)]
    return set(hits["tile_id"].astype(int))


def _hop_distance_closure(tile_grid: gpd.GeoDataFrame, core_ids: set[int]) -> set[int]:
    # Fixed point: a newly added lower-hop tile may itself be hop>=1.
    closure = set(core_ids)
    changed = True
    while changed:
        changed = False
        for tid in list(closure):
            this_tile = tile_grid[tile_grid["tile_id"] == tid]
            hop = int(this_tile["hop_distance"].iloc[0])
            if hop == 0:
                continue
            this_geom = this_tile.geometry.iloc[0]
            candidates = tile_grid[
                (tile_grid["hop_distance"] < hop)
                & (tile_grid["tile_id"] != tid)
                & tile_grid.geometry.intersects(this_geom)
            ]
            new_ids = set(candidates["tile_id"].astype(int)) - closure
            if new_ids:
                closure |= new_ids
                changed = True
    return closure


def _build_and_write(core_ids: set[int], tile_grid: gpd.GeoDataFrame, out_path: Path) -> None:
    closure_ids = _hop_distance_closure(tile_grid, core_ids)

    pulled_in = closure_ids - core_ids
    hop_counts: dict[int, int] = {}
    for tid in closure_ids:
        hop = int(tile_grid.loc[tile_grid["tile_id"] == tid, "hop_distance"].iloc[0])
        hop_counts[hop] = hop_counts.get(hop, 0) + 1

    print(f"  core tiles: {len(core_ids)}")
    print(f"  closure tiles: {len(closure_ids)} ({len(pulled_in)} pulled in as pure dependency)")
    print(f"  by hop_distance: {dict(sorted(hop_counts.items()))}")
    if core_ids and len(closure_ids) > 2 * len(core_ids):
        print("  ** WARNING: closure is more than 2x core size - review before using **")

    subset = tile_grid.loc[
        tile_grid["tile_id"].isin(closure_ids), ["tile_id", "hop_distance", "geometry"]
    ].copy()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subset.to_file(out_path, driver="GPKG")
    print(f"  wrote {out_path} ({len(subset)} tiles)\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_config = _REPO_ROOT / "snakemake_workflow" / "config" / "config.yml"
    parser.add_argument("--config", default=str(default_config))
    parser.add_argument(
        "--out", default=None,
        help="the subset GeoPackage of --footprint (required) or --benchmark-key (default: the grid's "
             "subsets/calibration/<key>_<region>.gpkg)",
    )
    parser.add_argument(
        "--out-dir", default=None,
        help="--groups: directory of the <group>.gpkg subsets (default: the grid's subsets/calibration/)",
    )
    parser.add_argument(
        "--groups", nargs="+", default=None, choices=list(GROUPS),
        help=f"which GROUPS entries to (re-)build (default: all of them - "
             f"{', '.join(GROUPS)}). Pass this to add/refresh one group without "
             f"touching another, already-complete group's own output file.",
    )
    parser.add_argument(
        "--benchmark-key", default=None,
        help="restrict to exactly one benchmark's one named region instead of a GROUPS "
             "country-iso set (e.g. a cheap local-input validation sample) - requires "
             "--region too; ignores --groups when given.",
    )
    parser.add_argument(
        "--region", default=None,
        help="named region of --benchmark-key to use as the core (required with --benchmark-key)",
    )
    parser.add_argument(
        "--footprint", default=None,
        help="GeoPackage whose first layer's area is the core (a local-input scenario's fine tiles, "
             "a case polygon); requires --out, ignores --groups and --benchmark-key",
    )
    args = parser.parse_args()
    single = args.footprint is not None or args.benchmark_key is not None
    if args.benchmark_key is not None and args.region is None:
        parser.error("--benchmark-key requires --region")
    if args.footprint is not None and args.out is None:
        parser.error("--footprint requires --out")
    if args.out is not None and not single:
        parser.error("--out names the subset of --footprint or --benchmark-key; the groups take --out-dir")
    if args.out_dir is not None and single:
        parser.error("--out-dir is the groups' directory; one subset takes --out")
    groups = {k: GROUPS[k] for k in args.groups} if args.groups else GROUPS

    cfg = load_config(args.config)
    val_cfg = cfg["validation"]

    tile_grid = load_tile_grid(cfg["tile_grid"]["path"])
    tile_grid["tile_id"] = tile_grid["tile_id"].astype(int)
    print(f"Production tile grid: {len(tile_grid)} tiles\n")

    calibration_subsets = tiling_subsets_dir(cfg["tile_grid"]["path"]) / "calibration"

    if args.footprint is not None:
        print(f"=== {Path(args.out).stem} (footprint {args.footprint}) ===")
        core_ids = core_tile_ids_under_footprint(tile_grid, gpd.read_file(args.footprint))
        _build_and_write(core_ids, tile_grid, Path(args.out))
        return

    bench_catalog = load_benchmark_catalog(val_cfg)

    if args.benchmark_key is not None:
        group_name = f"{args.benchmark_key}_{args.region}"
        print(f"=== {group_name} ===")
        core_ids = _core_tile_ids_single_region(tile_grid, bench_catalog, args.benchmark_key, args.region)
        _build_and_write(core_ids, tile_grid, Path(args.out) if args.out else calibration_subsets / f"{group_name}.gpkg")
        return

    out_dir = Path(args.out_dir) if args.out_dir else calibration_subsets
    for group_name, country_isos in groups.items():
        print(f"=== {group_name} ({'+'.join(country_isos)}) ===")
        core_ids = _core_tile_ids(tile_grid, bench_catalog, country_isos)
        _build_and_write(core_ids, tile_grid, out_dir / f"{group_name}.gpkg")


if __name__ == "__main__":
    main()
