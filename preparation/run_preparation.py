"""Run the one-off preparation steps needed before the Snakemake `preprocess` target.

Config is loaded once and passed to each step's run(); a failed step is
reported and the rest continue unless --fail-fast. Steps, in order (also the
CLI names and config.yml preparation.* switches):
  sync_deltadtm       - download DeltaDTM DEM/mask tiles
  fix_ocean_mask      - reclassify ocean_code cells inside OSM land, in place
                        (before build_deltadtm_vrt)
  build_deltadtm_vrt  - build DEM/mask VRT mosaics with relative source paths
  tile_generation     - connectivity-first domain manifest -> tile_grid.path
                        (scenario-independent)
  storm_tide_product  - storm-tide RP levels + per-RP hydrographs from GESLA, GTSM,
                        FES and COAST-RP (only with boundary_conditions.storm_tide_source:
                        gfm_product, unless named explicitly; ~6 h); with storm_tide_source
                        coastal_rfa it builds that source on a complete product instead
  boundary_conditions - storm-tide levels + SLR fingerprint scenario NetCDFs
  sync_gtsm           - download raw hourly GTSM reanalysis water levels (opt-in:
                        off in preparation.*, as are the steps below)
  ea_coastal_dtm      - download the EA LIDAR Composite DTM 2m (2022) for coastal
                        England (opt-in)
  sf_bay_usgs10m_dem  - reproject the (hand-downloaded) USGS 3DEP 10m DEM for SF Bay
                        to the repo's working grid (opt-in)
  scotland_lidar_dem  - download Scottish public-sector LIDAR DTM tiles for the
                        Firth of Forth region (opt-in)
  wales_resample_2m_dem - resample the NRW Wales 1m LIDAR composite COG to 2m
                        (opt-in)

Usage:
    python preparation/run_preparation.py \
        [STEP ...] [--config  snakemake_workflow/config/config.yml] \
        [--skip-existing] [--fail-fast] [--hydrographs-only]

    With no STEP given, runs whichever steps are enabled in config.yml's
    preparation.* block, which has one switch per step (by default all but the
    opt-in ones). Name one or more STEPs to run exactly those instead, ignoring
    preparation.* entirely:

        python run_preparation.py boundary_conditions
        python run_preparation.py tile_generation
"""

import argparse
import logging
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config_utils import load_config  # noqa: E402

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import build_deltadtm_vrt  # noqa: E402
import build_tile_manifest  # noqa: E402
import ea_coastal_dtm  # noqa: E402
import fix_ocean_mask_with_osm_land  # noqa: E402
import prepare_boundary_conditions  # noqa: E402
import prepare_coastal_rfa  # noqa: E402
import prepare_storm_tide_product  # noqa: E402
import scotland_lidar_dem  # noqa: E402
import sf_bay_usgs10m_dem  # noqa: E402
import sync_deltadtm  # noqa: E402
import sync_gtsm_water_levels  # noqa: E402
import wales_resample_2m_dem  # noqa: E402

ALL_STEPS = [
    "sync_deltadtm",
    "fix_ocean_mask",
    "build_deltadtm_vrt",
    "tile_generation",
    "storm_tide_product",
    "boundary_conditions",
    "sync_gtsm",
    "ea_coastal_dtm",
    "sf_bay_usgs10m_dem",
    "scotland_lidar_dem",
    "wales_resample_2m_dem",
]


def select_steps(named_steps: list[str], switches: dict[str, bool]) -> set[str]:
    """Return `named_steps` if any, else the steps switched on in preparation.*.

    Raises ValueError unless `switches` holds exactly one switch per step.
    """
    if named_steps:
        return set(named_steps)
    unknown = sorted(set(switches) - set(ALL_STEPS))
    missing = [name for name in ALL_STEPS if name not in switches]
    if unknown or missing:
        raise ValueError(f"preparation.* needs one switch per step ({', '.join(ALL_STEPS)}); "
                         f"unknown: {unknown}, missing: {missing}")
    return {name for name in ALL_STEPS if switches[name]}


def _run_step(fn, label: str, fail_fast: bool, **kwargs) -> bool:
    """Run fn(**kwargs) with a banner; return success, or exit on failure if fail_fast."""
    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"{'=' * 60}")
    t0 = time.time()
    try:
        fn(**kwargs)
    except Exception:
        elapsed = time.time() - t0
        print(f"\n  [FAIL] FAILED after {elapsed:.0f}s - {label}")
        traceback.print_exc()
        if fail_fast:
            print("  Aborting (--fail-fast).")
            sys.exit(1)
        return False
    print(f"\n  [OK] Done in {time.time() - t0:.0f}s - {label}")
    return True


def main() -> None:
    """Run the selected preparation steps in order; exit 1 if any failed."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    _default_cfg = str(SCRIPTS_DIR.parent / "snakemake_workflow" / "config" / "config.yml")
    parser.add_argument(
        "steps", nargs="*", metavar="STEP",
        help=f"Step(s) to run, from: {', '.join(ALL_STEPS)}. "
             "Omit to use preparation.* in config.yml instead.",
    )
    parser.add_argument("--config", default=_default_cfg,
                        help=f"path to config.yml (default: {_default_cfg})")
    parser.add_argument("--skip-existing", dest="force", action="store_false", default=True,
                        help="reuse the storm_tide_product and boundary_conditions steps' cached "
                             "intermediate/scenario files instead of recomputing them (default: always "
                             "recompute - see prepare_boundary_conditions.run's own docstring for why a "
                             "silent cache-hit here is dangerous); the tile-grid steps have no equivalent "
                             "cache to bypass")
    parser.add_argument("--fail-fast", action="store_true",
                        help="abort on first failed step")
    parser.add_argument("--hydrographs-only", action="store_true",
                        help="storm_tide_product: rebuild only the hydrographs of the current product, on its "
                             "levels (needs a complete build's files)")
    args = parser.parse_args()

    # Not argparse choices=: with nargs="*" it rejects the empty default ("invalid choice: []").
    invalid = [s for s in args.steps if s not in ALL_STEPS]
    if invalid:
        parser.error(
            f"invalid STEP(s): {', '.join(invalid)} (choose from: {', '.join(ALL_STEPS)})"
        )
    if args.hydrographs_only and "storm_tide_product" not in args.steps:
        parser.error("--hydrographs-only needs the storm_tide_product step named")

    # force: an import has already configured the root logger (at WARNING), which would make this a no-op.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )

    config_path = Path(args.config).resolve()
    cfg = load_config(config_path)

    selected = select_steps(args.steps, cfg["preparation"])

    results: dict[str, bool] = {}
    t_start = time.time()

    if "sync_deltadtm" in selected:
        results["sync_deltadtm"] = _run_step(
            sync_deltadtm.run, "Download DeltaDTM DEM/mask tiles",
            args.fail_fast, config=cfg,
        )
    else:
        print("\n  [ SKIP ] Download DeltaDTM tiles")

    if "fix_ocean_mask" in selected:
        results["fix_ocean_mask"] = _run_step(
            fix_ocean_mask_with_osm_land.run, "Fix ocean_code mask misclassification (OSM land polygons)",
            args.fail_fast, config=cfg,
        )
    else:
        print("\n  [ SKIP ] Fix ocean_code mask misclassification")

    if "build_deltadtm_vrt" in selected:
        results["build_deltadtm_vrt"] = _run_step(
            build_deltadtm_vrt.run, "Build DeltaDTM VRT mosaics (relative source paths)",
            args.fail_fast, config=cfg,
        )
    else:
        print("\n  [ SKIP ] Build DeltaDTM VRT mosaics")

    if "tile_generation" in selected:
        results["tile_generation"] = _run_step(
            build_tile_manifest.run, "Build connectivity-first domain manifest -> tile_grid.path",
            args.fail_fast, config=cfg,
        )
    else:
        print("\n  [ SKIP ] Tile generation")

    source = cfg["boundary_conditions"]["storm_tide_source"]
    product_wanted = "storm_tide_product" in args.steps or (
        "storm_tide_product" in selected and source in ("gfm_product", "coastal_rfa"))
    if product_wanted and source == "coastal_rfa" and args.hydrographs_only:
        results["storm_tide_product"] = _run_step(
            prepare_coastal_rfa.run_hydrographs, "Coastal RFA v2 source: hydrographs on its current levels",
            args.fail_fast, config=cfg,
        )
    elif product_wanted and source == "coastal_rfa":
        results["storm_tide_product"] = _run_step(
            prepare_coastal_rfa.run, "Coastal RFA v2 source: levels + hydrographs on the storm-tide product",
            args.fail_fast, config=cfg,
        )
    elif product_wanted and args.hydrographs_only:
        results["storm_tide_product"] = _run_step(
            prepare_storm_tide_product.run_hydrographs, "Storm-tide product: hydrographs on the current levels",
            args.fail_fast, config=cfg,
        )
    elif product_wanted:
        results["storm_tide_product"] = _run_step(
            prepare_storm_tide_product.run, "Storm-tide product (GESLA + GTSM + FES + COAST-RP)",
            args.fail_fast, config=cfg, force=args.force,
        )
    else:
        print("\n  [ SKIP ] Storm-tide product")

    if "boundary_conditions" in selected:
        results["boundary_conditions"] = _run_step(
            prepare_boundary_conditions.run, "Boundary conditions (storm-tide levels + SLR fingerprints)",
            args.fail_fast, config=cfg, force=args.force,
        )
    else:
        print("\n  [ SKIP ] Boundary conditions")

    if "sync_gtsm" in selected:
        results["sync_gtsm"] = _run_step(
            sync_gtsm_water_levels.run, "Download raw hourly GTSM reanalysis water levels",
            args.fail_fast, config=cfg,
        )
    else:
        print("\n  [ SKIP ] Download GTSM hourly water levels (opt-in - name it explicitly: "
              "run_preparation.py sync_gtsm)")

    if "ea_coastal_dtm" in selected:
        results["ea_coastal_dtm"] = _run_step(
            ea_coastal_dtm.run, "Download EA LIDAR Composite DTM 2m (2022), coastal England",
            args.fail_fast, config=cfg,
        )
    else:
        print("\n  [ SKIP ] Download EA coastal LIDAR DTM (opt-in - name it explicitly: "
              "run_preparation.py ea_coastal_dtm)")

    if "sf_bay_usgs10m_dem" in selected:
        results["sf_bay_usgs10m_dem"] = _run_step(
            sf_bay_usgs10m_dem.run, "Reproject USGS 3DEP 10m DEM for SF Bay",
            args.fail_fast, config=cfg,
        )
    else:
        print("\n  [ SKIP ] Reproject USGS 3DEP 10m SF Bay DEM (opt-in - name it explicitly: "
              "run_preparation.py sf_bay_usgs10m_dem)")

    if "scotland_lidar_dem" in selected:
        results["scotland_lidar_dem"] = _run_step(
            scotland_lidar_dem.run, "Download Scottish LIDAR DTM (Firth of Forth)",
            args.fail_fast, config=cfg,
        )
    else:
        print("\n  [ SKIP ] Download Scottish LIDAR DTM (opt-in - name it explicitly: "
              "run_preparation.py scotland_lidar_dem)")

    if "wales_resample_2m_dem" in selected:
        results["wales_resample_2m_dem"] = _run_step(
            wales_resample_2m_dem.run, "Resample NRW Wales LIDAR DTM 1m -> 2m",
            args.fail_fast, config=cfg,
        )
    else:
        print("\n  [ SKIP ] Resample NRW Wales LIDAR DTM to 2m (opt-in - name it explicitly: "
              "run_preparation.py wales_resample_2m_dem)")

    total = time.time() - t_start
    print(f"\n{'=' * 60}")
    print(f"  Preparation pipeline complete  ({total / 60:.1f} min)")
    print(f"{'=' * 60}")
    for step, ok in results.items():
        icon = "[OK]" if ok else "[FAIL]"
        print(f"  {icon}  {step}")
    if results and not all(results.values()):
        print("\n  Some steps failed — check output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
