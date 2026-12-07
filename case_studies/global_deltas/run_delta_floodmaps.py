"""Run the global-deltas flood hazard maps locally (ssp126 / ssp245, RP100, 400 tiles).

Stages per scenario: boundary_conditions, preprocess, simulate, postprocess, with
GFM_CONFIG_PATH = deltas_{scenario}_materialized.yml. simulate builds the final
depths in ascending hop_distance waves (each tile's first solve, then its update
from its same-hop partners, as the rules order them). A failing stage stops its scenario.

Usage:
    python case_studies/global_deltas/run_delta_floodmaps.py                       # both scenarios, all stages
    python case_studies/global_deltas/run_delta_floodmaps.py --slr-projections ssp126   # just one
    python case_studies/global_deltas/run_delta_floodmaps.py --cores 4 --mem-mb 24000
    python case_studies/global_deltas/run_delta_floodmaps.py --skip-boundary-conditions --stages preprocess simulate
    python case_studies/global_deltas/run_delta_floodmaps.py --stages postprocess  # re-run just one stage
"""

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "snakemake_workflow" / "config"

ALL_SLR_PROJECTIONS = ["ssp126", "ssp245"]
ALL_STAGES = ["boundary_conditions", "preprocess", "simulate", "postprocess"]

# Keeps each call under Windows' ~32,767-char CreateProcess limit (~130 chars/path).
_MAX_TARGETS_PER_SNAKEMAKE_CALL = 150


def _run(cmd: list[str], env: dict | None = None) -> bool:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from step_runner import run_step

    return run_step(cmd, label=" ".join(cmd[:2]), cwd=REPO_ROOT, env=env)


def _chunked(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def run_simulate_stage(
    materialized: Path, cores: int, mem_mb: int | None, env: dict,
    return_periods: list[str] | None = None, waterlevel_names: list[str] | None = None,
) -> bool:
    """Run `simulate` wave by wave in ascending hop_distance, blocking per wave.

    Targets match the Snakefile's _SIMULATION_OUTPUTS, split by hop_distance.
    `return_periods`/`waterlevel_names` (e.g. ["RP100", "RP250"] / ["SLR_0"]) restrict the
    eikonal solve to a subset of the config's own full lists - needed whenever those lists
    weren't already narrowed by a scenario override (unrestricted `return_periods` is the
    production default even on a local-input/global-input baseline config, docs/findings/local_input_validation.md, D4/D5).
    """
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from config_utils import load_config, merged_waterlevel_names
    from output_paths import tile_waterdepth
    from tiles import load_tile_grid

    cfg = load_config(materialized)
    tile_grid = load_tile_grid(cfg["tile_grid"]["path"])
    tile_grid["tile_id"] = tile_grid["tile_id"].astype(int)
    model_outputs = cfg["simulation"]["model_outputs"]
    if return_periods is None:
        return_periods = [f"RP{rp}" for rp in cfg["boundary_conditions"]["return_periods"]]
    if waterlevel_names is None:
        waterlevel_names = merged_waterlevel_names(cfg["boundary_conditions"], cfg["adaptation"])

    resources = ["--resources", f"mem_mb={mem_mb}"] if mem_mb else []
    waves = sorted(tile_grid["hop_distance"].unique().tolist())
    for wave in waves:
        wave_tile_ids = tile_grid.loc[tile_grid["hop_distance"] == wave, "tile_id"].tolist()
        # Forward slashes: Snakemake matches targets against run_eikonal's forward-slash output pattern.
        targets = [
            tile_waterdepth(model_outputs, tid, rp, wl).as_posix()
            for tid in wave_tile_ids for rp in return_periods for wl in waterlevel_names
        ]
        print(f"\n  -- simulate wave hop_distance={wave}: {len(wave_tile_ids)} tile(s), "
              f"{len(targets)} target(s) --")
        for chunk in _chunked(targets, _MAX_TARGETS_PER_SNAKEMAKE_CALL):
            ok = _run(["snakemake", "--cores", str(cores), *resources, "-p",
                       "--rerun-incomplete", *chunk], env=env)
            if not ok:
                print(f"  Stopping simulate - wave hop_distance={wave} failed; "
                      f"later waves would read incomplete partner outputs.")
                return False
    return True


def run_scenario(scenario: str, cores: int, mem_mb: int | None, stages: list[str]) -> dict[str, bool]:
    import os

    materialized = CONFIG_DIR / f"deltas_{scenario}_materialized.yml"
    if not materialized.exists():
        raise FileNotFoundError(
            f"{materialized} does not exist - run "
            f"snakemake_workflow/scripts/materialize_configs.py deltas_{scenario} first."
        )

    env = os.environ.copy()
    env["GFM_CONFIG_PATH"] = str(materialized)

    resources = ["--resources", f"mem_mb={mem_mb}"] if mem_mb else []
    results: dict[str, bool] = {}

    for stage in stages:
        print(f"\n{'=' * 60}\n  [{scenario}] {stage}\n{'=' * 60}")
        t0 = time.time()
        if stage == "boundary_conditions":
            ok = _run([sys.executable, "preparation/run_preparation.py", "boundary_conditions",
                       "--config", str(materialized)])
        elif stage == "simulate":
            ok = run_simulate_stage(materialized, cores, mem_mb, env)
        else:
            ok = _run(["snakemake", stage, "--cores", str(cores), *resources, "-p", "--rerun-incomplete"], env=env)
        elapsed = time.time() - t0
        status = "OK" if ok else "FAILED"
        print(f"  [{status}] {scenario}/{stage} in {elapsed:.0f}s")
        results[stage] = ok
        if not ok:
            print(f"  Stopping {scenario} - later stages would read incomplete/missing inputs.")
            break

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slr-projections", nargs="+", choices=ALL_SLR_PROJECTIONS, default=ALL_SLR_PROJECTIONS,
                        help="deltas_<projection> scenario configs to run")
    parser.add_argument("--stages", nargs="+", choices=ALL_STAGES, default=ALL_STAGES)
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--mem-mb", type=int, default=None)
    parser.add_argument("--skip-boundary-conditions", action="store_true",
                         help="shorthand for --stages preprocess simulate postprocess")
    args = parser.parse_args()

    stages = args.stages
    if args.skip_boundary_conditions:
        stages = [s for s in stages if s != "boundary_conditions"]

    all_results: dict[str, dict[str, bool]] = {}
    t_start = time.time()
    for slr_projection in args.slr_projections:
        all_results[slr_projection] = run_scenario(slr_projection, args.cores, args.mem_mb, stages)

    total = time.time() - t_start
    print(f"\n{'=' * 60}\n  Delta flood-hazard-map run complete ({total / 60:.1f} min)\n{'=' * 60}")
    any_failed = False
    for scenario, results in all_results.items():
        for stage, ok in results.items():
            icon = "[OK]" if ok else "[FAIL]"
            print(f"  {icon}  {scenario}/{stage}")
            any_failed = any_failed or not ok

    if any_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
