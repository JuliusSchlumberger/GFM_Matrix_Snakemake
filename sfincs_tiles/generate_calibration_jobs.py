"""Write the SFINCS calibration's HPC chain (<root>/sfincs_comparison); entry point `run()`.

run: a calibration without tile_ids.txt starts by selecting every hop-0 tile
(select_calibration_tiles.py) and writing resolved_config.yml with its sweep grid. Its unfinished
tiles are spread over --n-jobs jobs, longest first (`tile_cost`), plus the post jobs (afterany):
POST_SHARDS jobs for the tile drivers, then the analysis (variant_selection.json, figures) and
the exposure/depth assessment of the best variant's run (_analysis/exposure_depth/). A tile at the
scenario of --adopt-sfincs-from's calibration (default: the return-period test's RP100) takes its SFINCS
runs where they were made from the same inputs and settings (adopt_sfincs_run.py).
A job runs up to --max-lanes tiles at once (default: one per core), each on an equal share of its
cores and memory, as many as a tile's subgrid fits (calibration_paths.SOLVE_BYTES_PER_CELL; before
its build the subgrid is estimated from the tile's area); larger tiles run with fewer lanes after them.
A tile job exits 1 after its loop when one of its tiles is not done; a post job runs every step and
exits 1 at the end when one failed.
post: the post jobs alone (--rescore: rewrite the calibration results from the rasters first).
sweep: sets the part of the parameter grids (calibration_paths) an existing calibration runs and
scores, in its resolved_config.yml; jobs read it when they start a tile's model runs or the
analysis. A new calibration (run) and rerun take the same --uniform-rates-m-per-km /
--friction-scale-factors (default: the full grids).
rerun: resets a finished calibration's tiles in place (`--part models`: the flood-model
runs; `--part eikonal`: only the eikonal runs, their rasters and the tile scores deleted;
`--part sfincs`: forcing, SFINCS model build and run, then the flood-model runs) and writes the
tile jobs as `run` does.
Within a tile, run_final_tile.sh redoes each step whose inputs or settings changed (tile_steps.py).
`--archive SUFFIX` first copies the base dir's result tables to _archive/SUFFIX and moves its
figure folder to <figures>_SUFFIX.
rp-characteristics: the jobs computing a return-period test's tile characteristics
(rp_test_characteristics.py on every selectable hop-0 tile, --n-jobs shards, then a merge) into
<root>/sfincs_rp_test/_analysis/.
rp-test: a return-period test (<root>/sfincs_rp_test): draws --sample tiles from those characteristics,
--phase-a of them a balanced phase A (rp_test_sample.py), then runs a --phase's tiles as one calibration
per scenario of RP_TEST_VARIANTS: each --return-periods at SLR_0 (<base>/RP<rp>) and each
--slr-scenarios (<base>/RP<rp>_SLR_<mm>), their runs packed into --n-jobs jobs after a job that builds
the tiles' boundaries.gpkg; a post job per scenario (run tables, solver diagnostics), then
compare_return_periods.py. A tile at the scenario of --adopt-sfincs-from's calibration takes its SFINCS
runs where they were made from the same inputs and settings (adopt_sfincs_run.py).

Usage (normally through hpc/gfm_hpc.py sfincs ...):
    python generate_calibration_jobs.py run [--submit]
    python generate_calibration_jobs.py rerun --part models [--reset-runs] [--dry-run] [--submit]
    python generate_calibration_jobs.py sweep --uniform-rates-m-per-km 0.05 0.1 --friction-scale-factors 0.2 0.3
    python generate_calibration_jobs.py rerun --part eikonal --archive previous --n-jobs 4 --submit
    python generate_calibration_jobs.py rp-characteristics --submit
    python generate_calibration_jobs.py rp-test --phase A --n-jobs 4 [--submit]

Job resources: the sfincs_* profiles of config_hpc.yml (--profile-set to override).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from pathlib import Path
from typing import NamedTuple

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "src"))
from calibration_paths import (  # noqa: E402
    ANALYSIS_DIR, ARCHIVE_DIR, BASE_DIR_NAME, BOUNDARIES_FILENAME, DEFAULT_RETURN_PERIOD, FIGURES_DIR, INPUT_BYTES_PER_CELL, JOBS_DIR,
    MAIN_RES_M, RETURN_PERIOD_KEY, RP_TEST_DIR_NAME, RUNS_NAME, SOLVE_BYTES_PER_CELL, SUBGRID_NR_PIXELS, SWEEP_CONFIG_KEY,
    VARIANTS_CONFIG_KEY, WATERLEVEL_KEY, WATERLEVEL_NAME, SweepGrid, calibration_return_period, calibration_variants,
    calibration_waterlevel_name, parse_scenario, rp_test_base_name, run_suffix, scenario_label, selection_path,
    sweep_grid,
)
from gfm_config import read_figures_root, read_root  # noqa: E402
from tile_steps import STAMPS_DIR  # noqa: E402

DONE_MARKER, FAILED_MARKER = "calibration_run.done", "calibration_run.failed"
TILE_MARKERS = (DONE_MARKER, FAILED_MARKER, "calibration_run.step")
# Steps of run_final_tile.sh (tile_steps.py) `rerun --part sfincs` redoes whether or not their inputs changed.
SFINCS_STEPS = ("build", "sfincs_run", "downscale", "result")
POST_SHARDS = 12  # post jobs sharing the tile drivers (and the rescore), one node each: ~1.5 min per tile and job
DEFAULT_CONFIG = _HERE.parent / "snakemake_workflow" / "config" / "config.yml"
# Cancels every queued or running calibration tile and post job (job names cal_final_*, cal_post_*).
CANCEL_JOBS = """squeue -u $USER -h -o "%i %j" | awk '$2 ~ /^cal_(final|post)_/ {print $1}' | xargs -r scancel"""
TILE_RESULTS = ("calibration_result.json",)
ARCHIVED_SUFFIXES = (".csv", ".json", ".yml", ".txt")  # result tables and settings of a base dir
MEMORY_FILL = 0.85  # share of a job's memory its tile loops may plan with
# Subgrid cells per (tile area / subgrid cell area): the rotated SFINCS grid's rectangle around the
# tile polygon, 1.00-1.08 on 60 built tiles.
GRID_OVERHANG = 1.1
# A tile's minutes per million cells of its 30 m subgrid, fitted on a full calibration run (1,500 tiles,
# 4-core jobs, one tile at a time): each step's minutes from run_final_tile.sh's step timestamps,
# summed over the tiles and divided by their summed subgrid Mcells. Serial steps in wall minutes:
# inputs, elevation, roughness, SFINCS model build and downscale (BUILD); the scores (SCORE). The
# SFINCS run and the solves in core minutes, spread over the cores they get: SFINCS 0.72 wall
# minutes on 4 threads; a solve's CPU time with its capped twin and raster writes, x1.12 for the
# worker pool (wall time on 4 workers: 0.28 x the summed CPU time).
BUILD_MIN_PER_MCELL = 0.15
SCORE_MIN_PER_MCELL = 0.08
SFINCS_CORE_MIN_PER_MCELL = 2.9
SOLVE_CORE_MIN_PER_MCELL = {"bathtub": 0.004, "straight_line": 0.048, "eikonal": 0.0062}
FALLBACK_SUBGRID_MCELLS = 36.0  # the median tile of that run: a tile with neither subgrid nor footprint
RP_TEST_RETURN_PERIODS = (10, 100, 500)
RP_TEST_SEED = 20261206
RP_TEST_VARIANTS = ("straight_line", "eikonal_uniform", "eikonal_landcover")  # no bathtub, no volume cap
RP_TEST_SLR_SCENARIOS = ("RP100_SLR_1000",)  # beside the return periods at SLR_0
RP_TEST_SAMPLE = 500  # tiles a new return-period test draws
RP_TEST_PHASE_A = 100  # of them, its balanced first phase
RP_TEST_CHARACTERISTIC_JOBS = 24  # rp-characteristics shards
CHARACTERISTICS_JOBS_DIR = "_jobs/characteristics"  # under the test's base dir


class TileWork(NamedTuple):
    """What a tile job runs besides the scores: the build, the SFINCS run, the solves of `families`."""

    build: bool = True
    sfincs: bool = True
    families: tuple[str, ...] = tuple(SOLVE_CORE_MIN_PER_MCELL)


def solves_per_family(grid: SweepGrid, variants: tuple[str, ...] | None = None) -> dict[str, int]:
    """Return a tile's flood-model solves per family (run_calibration_models.calibration_runs).

    A capped run reuses its base run's solve: two bathtub solves, a straight line and an
    eikonal_uniform per uniform rate, an eikonal_landcover per friction scale factor; of `variants`
    only, if given.
    """
    from flood_variants import VARIANTS, base_variant

    solves = dict.fromkeys(SOLVE_CORE_MIN_PER_MCELL, 0)
    for name in {base_variant(v) for v in (variants or VARIANTS)}:
        spec = VARIANTS[name]
        family = "bathtub" if spec["model"].startswith("bathtub") else spec["model"]
        solves[family] += 1 if spec["friction_source"] is None else len(grid.parameters(name))
    return solves


def tile_cost(mcells: float, lanes: int, cpus: int, solves: dict[str, int], work: TileWork) -> float:
    """Return the minutes a tile of `mcells` subgrid Mcells costs a job of `cpus` cores.

    In one of `lanes` lanes, its serial steps run beside the other lanes' (1/lanes of their
    minutes) and its SFINCS run and solves on cpus/lanes cores (their core minutes / cpus).
    """
    serial = (BUILD_MIN_PER_MCELL * work.build + SCORE_MIN_PER_MCELL) * mcells
    core = (SFINCS_CORE_MIN_PER_MCELL * work.sfincs
            + sum(SOLVE_CORE_MIN_PER_MCELL[f] * solves[f] for f in work.families)) * mcells
    return serial / lanes + core / cpus


def _sweep_from_args(args, current: SweepGrid | None = None) -> SweepGrid:
    keep = current or SweepGrid()
    return sweep_grid({SWEEP_CONFIG_KEY: {
        "uniform_rates_m_per_km": args.uniform_rates_m_per_km or keep.uniform_rates_m_per_km,
        "friction_scale_factors": args.friction_scale_factors or keep.friction_scale_factors}})


def _stored_config(base: Path) -> dict:
    import yaml

    path = base / "resolved_config.yml"
    return yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}


def _hpc_view(config: str | Path, profile_sets: list[str] | None) -> dict:
    from config_utils import load_hpc_config
    from hpc_common import apply_profile_sets

    linux_config = load_hpc_config(config)
    apply_profile_sets(linux_config["hpc"], profile_sets)
    return linux_config


def _write_resolved_config(config: Path, base: Path, profile_sets: list[str] | None, grid: SweepGrid,
                           return_period: int, variants: tuple[str, ...] | None = None,
                           waterlevel_name: str | None = None) -> dict:
    """Write {base}/resolved_config.yml (Linux path view of `config`, sweep `grid`, scenario, `variants`).

    Every job of the calibration reads it. `variants` and `waterlevel_name` None keep the stored ones
    (a new calibration: all variants, SLR_0).
    """
    import yaml

    stored = _stored_config(base)
    chosen = {VARIANTS_CONFIG_KEY: list(variants) if variants is not None else stored.get(VARIANTS_CONFIG_KEY),
              WATERLEVEL_KEY: waterlevel_name if waterlevel_name is not None else stored.get(WATERLEVEL_KEY)}
    linux_config = _hpc_view(config, profile_sets)
    linux_config[SWEEP_CONFIG_KEY] = grid.as_config()
    linux_config[RETURN_PERIOD_KEY] = int(return_period)
    linux_config.update({key: value for key, value in chosen.items() if value is not None})
    (base / "resolved_config.yml").write_text(yaml.safe_dump(linux_config), encoding="utf-8", newline="\n")
    return linux_config


def _slurm_hours(hours: int) -> str:
    return f"{hours // 24}-{hours % 24:02d}:00:00"


def _chain(linux_config: dict, local_dir: Path, linux_dir: str):
    from hpc_common import JobChain

    (local_dir / "logs").mkdir(parents=True, exist_ok=True)
    return JobChain(linux_config["hpc"], local_dir, linux_dir)


def _submit(submit: str) -> None:
    from hpc_common import submit_script

    submit_script(submit)


def _add_post_job(chain, linux_config: dict, base_dir_name: str, after: list[str],
                  rescore: bool = False) -> list[str]:
    """Add the post jobs; return their names, the analysis job's last.

    POST_SHARDS jobs each compute their share of the tile drivers. Then, after all shards, one job
    writes the progress report, the analysis (variant_selection.json, figures; it merges the
    driver parts) and the exposure/depth assessment of the best variant's run on every tile.
    `rescore` first rewrites every tile's calibration result from its rasters (each shard its share).
    A post job runs every step and exits 1 at the end when one failed; the exposure/depth steps read
    the analysis's variant_selection.json and run when this job's analysis wrote it, also when a later
    analysis step (a figure) failed.
    """
    root = linux_config["paths"]["root"]
    common = f'--config "{root}/{base_dir_name}/resolved_config.yml" --base-dir-name "{base_dir_name}"'
    cd = f'cd "{linux_config["paths"]["code_root"]}/sfincs_tiles" || exit 1'
    shard_names = []
    for k in range(POST_SHARDS):
        spec, name = f"{k}/{POST_SHARDS}", f"cal_post_sweep_shard{k}"
        steps = [*([f'"$SFINCS_PY" compute_calibration_result.py {common} --shard {spec}'] if rescore else []),
                 f'"$GFM_PY" compute_tile_drivers.py {common} --shard {spec}']
        # No -e: a failed step must not skip the next one; `rc` fails the job at the end instead.
        chain.add(name, "sfincs_post", [cd, "rc=0", *(f"{step} || rc=1" for step in steps), "exit $rc"],
                  after=after, filename=f"post_sweep_shard{k}.sbatch", errexit=False)
        shard_names.append(name)
    raw = "cal_post_sweep"
    exposure_steps = ("exposure_depth_pass.py select", "exposure_depth_pass.py pass --all-tiles",
                      "exposure_depth.py report --all-tiles")
    selection = selection_path(root, base_dir_name).as_posix()
    started = f"{root}/{base_dir_name}/{JOBS_DIR}/post_analysis.started"
    # No -e, as the shards.
    chain.add(raw, "sfincs_post", [
        cd,
        "rc=0",
        f'"$GFM_PY" check_calibration_progress.py {common} || rc=1',
        # Both mtimes are the file server's: the selection is this analysis's when newer than the marker.
        f'touch "{started}" || exit 1',
        f'"$GFM_PY" run_calibration_sweep_analysis.py {common} || rc=1',
        f'if [ "{selection}" -nt "{started}" ]; then',
        "  # exposure/depth assessment of the best variant's run -> _analysis/exposure_depth/ (pooled: full/);",
        "  # select writes every tile's population density (tile_density.csv), which the report reads",
        *(f'  "$GFM_PY" {step} {common} || rc=1' for step in exposure_steps),
        "else",
        f'  echo "the analysis wrote no {selection_path(root, base_dir_name).name}: exposure/depth steps skipped" >&2',
        "  rc=1",
        "fi",
        "exit $rc",
    ], after=shard_names, filename="post_models_sweep.sbatch", errexit=False)
    return [*shard_names, raw]


def _memory_bytes(spec: str) -> int:
    """Return the bytes of a SLURM --mem value ("30G", "30000M", "30000" = MB)."""
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([KMGT]?)B?", str(spec).strip().upper())
    if not m:
        raise ValueError(f"cannot read the memory {spec!r} (expected e.g. 30G)")
    return int(float(m.group(1)) * 1024 ** "KMGT".index(m.group(2) or "M") * 1024)


def subgrid_cells(tile_dir: Path) -> int | None:
    """Return the cells of a tile's SFINCS subgrid (the eikonal runs' grid), None before the build."""
    import rasterio

    path = tile_dir / "sfincs_model" / "subgrid" / "dep_subgrid.tif"
    if not path.exists():
        return None
    with rasterio.open(path) as src:
        return src.width * src.height


def estimated_subgrid_cells(base: Path) -> dict[str, int]:
    """Return each tile's subgrid cells before its build, from its area (tile_selection.gpkg).

    The subgrid covers the tile polygon at MAIN_RES_M / SUBGRID_NR_PIXELS, its rectangle adds up to
    GRID_OVERHANG. Empty without _analysis/tile_selection.gpkg.
    """
    import geopandas as gpd

    path = base / ANALYSIS_DIR / "tile_selection.gpkg"
    if not path.exists():
        return {}
    tiles = gpd.read_file(path)
    area_m2 = tiles.to_crs("EPSG:6933").area  # equal-area (EASE-Grid 2.0)
    cell_m2 = (MAIN_RES_M / SUBGRID_NR_PIXELS) ** 2
    return {str(int(t)): math.ceil(a / cell_m2 * GRID_OVERHANG) for t, a in zip(tiles["tile_id"], area_m2)}


def lane_count(n_cells: int | None, cpus: int, memory_bytes: int, max_lanes: int) -> int:
    """Return how many tiles of `n_cells` a job of `cpus` and `memory_bytes` runs at once (1..max_lanes).

    Each of L lanes gets cpus/L cores and memory/L; a lane must hold one solve and the inputs.
    """
    if n_cells is None:
        return 1
    need = (SOLVE_BYTES_PER_CELL + INPUT_BYTES_PER_CELL) * n_cells
    fitting = [n for n in range(min(max_lanes, cpus), 1, -1)
               if cpus % n == 0 and need <= MEMORY_FILL * memory_bytes / n]
    return fitting[0] if fitting else 1


def _tile_loop(tiles_file: str, run: str, share: str = "") -> list[str]:
    return ["while read -r TILE; do", '  [ -n "$TILE" ] || continue', f'  {share}{run} "$TILE" </dev/null',
            f'done < "{tiles_file}"']


def _tile_lists_check(tile_lists: list[str]) -> list[str]:
    """Return bash lines that exit 1 unless every file of `tile_lists` exists and is not empty.

    Under `set -uo pipefail` a missing list would run no tile and pass the unfinished check.
    """
    files = " ".join(f'"{path}"' for path in tile_lists)
    return [f"for LIST in {files}; do",
            '  [ -s "$LIST" ] || { echo "tile list $LIST is missing or empty" >&2; exit 1; }',
            "done"]


def _unfinished_tiles_check(tile_lists: list[str], base: str) -> list[str]:
    """Return bash lines that exit 1 when a tile of `tile_lists` has no DONE_MARKER.

    run_final_tile.sh records a failed tile in its FAILED_MARKER and exits 0, so the loop goes on;
    a tile that died before recording its failure has no done marker either.
    """
    return [*_tile_lists_check(tile_lists), 'unfinished=""', *_unfinished_loop(tile_lists, base),
            *_unfinished_exit()]


def _unfinished_loop(tile_lists: list[str], base: str, label: str = "") -> list[str]:
    files = " ".join(f'"{path}"' for path in tile_lists)
    return [f"for TILE in $(cat {files}); do",
            f'  [ -f "{base}/$TILE/outputs/{DONE_MARKER}" ] || unfinished="$unfinished {label}$TILE"',
            "done"]


def _unfinished_exit() -> list[str]:
    return ['if [ -n "$unfinished" ]; then',
            f'  echo "tile(s) not done:$unfinished (see their outputs/{FAILED_MARKER})" >&2',
            "  exit 1",
            "fi"]


def cmd_run(args) -> str | None:
    """Start the calibration if it has no tile_ids.txt, then write its unfinished tiles' jobs.

    The start selects every hop-0 tile (select_calibration_tiles.select_tiles) and writes
    resolved_config.yml with the sweep grid of the flags (default: the full grids).
    """
    config_path = Path(args.config)
    base = read_root(config_path) / args.base_dir_name
    return_period = getattr(args, "return_period", None)
    if not (base / "tile_ids.txt").exists():
        from select_calibration_tiles import select_tiles

        base.mkdir(parents=True, exist_ok=True)
        _write_resolved_config(config_path, base, args.profile_set, _sweep_from_args(args),
                               return_period or DEFAULT_RETURN_PERIOD)
        select_tiles(config_path, base)
    elif args.uniform_rates_m_per_km or args.friction_scale_factors:
        raise SystemExit(f"{base} has its tiles: change its sweep grid with `sweep` or `rerun`")
    elif return_period and return_period != (stored := calibration_return_period(_stored_config(base))):
        raise SystemExit(f"{base} runs at RP{stored}: a calibration keeps its return period; "
                         "start another base dir")
    return write_tile_jobs(args)


def write_tile_jobs(args, work: TileWork = TileWork()) -> str | None:
    """Write the jobs of the unfinished tiles (+ post jobs); return the submit script's Linux path.

    Tiles go to --n-jobs jobs, longest first, by `tile_cost` of their subgrid (the built one, else
    estimated from the footprint); a job's --time is its tiles' minutes x --time-margin. Each job
    runs its tiles grouped by lane count, the most lanes first. None when every tile is done.
    A tile done in --adopt-sfincs-from's calibration at this one's scenario is packed without its build
    and SFINCS run, which it takes from there where they match; its job's --time still counts them.
    """
    from hpc_common import lpt_pack, resolve_profile

    linux_config = _hpc_view(args.config, args.profile_set)
    root = read_root(Path(args.config))
    base = root / args.base_dir_name
    ids = [t.strip() for t in (base / "tile_ids.txt").read_text().split() if t.strip()]
    profile = resolve_profile(linux_config["hpc"], "sfincs_tile")
    cpus, memory = int(profile["cpus_per_task"]), _memory_bytes(profile["mem"])
    max_lanes = getattr(args, "max_lanes", None) or cpus
    estimated = estimated_subgrid_cells(base)
    stored = _stored_config(base)
    grid = sweep_grid(stored)
    solves = solves_per_family(grid)
    adopt_from = _adoption(root, args).get((calibration_return_period(stored), calibration_waterlevel_name(stored)))
    cost, limit, lanes, adopted, n_done = {}, {}, {}, [], 0
    for tid in ids:
        if (base / tid / "outputs" / DONE_MARKER).exists():
            n_done += 1
            continue
        cells = subgrid_cells(base / tid) or estimated.get(tid)
        lanes[tid] = lane_count(cells, cpus, memory, max_lanes)
        mcells = cells / 1e6 if cells else FALLBACK_SUBGRID_MCELLS
        limit[tid] = cost[tid] = tile_cost(mcells, lanes[tid], cpus, solves, work)
        if adopt_from and (root / adopt_from / tid / "outputs" / DONE_MARKER).exists():
            adopted.append(tid)
            cost[tid] = tile_cost(mcells, lanes[tid], cpus, solves, work._replace(build=False, sfincs=False))
    if not cost:
        print(f"Nothing to do: {n_done} tile(s) already done.")
        return None

    lb = f"{linux_config['paths']['root']}/{args.base_dir_name}"
    lout = f"{lb}/{JOBS_DIR}"
    chain = _chain(linux_config, base / JOBS_DIR, lout)
    hpc = linux_config["hpc"]
    if not (hpc["container"]["cmd"] and hpc["container"]["sfincs_image"]):
        raise ValueError("hpc.container.cmd and hpc.container.sfincs_image must be set (config_hpc.yml)")
    exports = {"GFM_DATA_ROOT": linux_config["paths"]["root"], "GFM_CODE_ROOT": linux_config["paths"]["code_root"],
               "CONTAINER_CMD": hpc["container"]["cmd"], "SFINCS_IMAGE": hpc["container"]["sfincs_image"],
               "SFINCS_TIMEOUT_S": hpc["sfincs_timeout_s"]}
    adopt = f'ADOPT_SFINCS_FROM="{adopt_from}" ' if adopt_from else ""
    run = (f'{adopt}BASE_DIR_NAME="{args.base_dir_name}" '
           f'bash "{linux_config["paths"]["code_root"]}/sfincs_tiles/run_final_tile.sh"')
    loads = []
    for j, tids in enumerate(lpt_pack(cost, min(args.n_jobs, len(cost)))):
        job_min = sum(cost[t] for t in tids)
        loads.append(job_min)
        hours = max(1, math.ceil(sum(limit[t] for t in tids) * args.time_margin / 60.0))
        body = []
        tile_lists = []
        lane_counts = sorted({lanes[t] for t in tids}, reverse=True)
        if lane_counts == [1]:
            (chain.local_dir / f"tiles_{j:03d}.txt").write_text("\n".join(tids) + "\n", newline="\n")
            tile_lists.append(f"{lout}/tiles_{j:03d}.txt")
            body += _tile_loop(tile_lists[-1], run)
            lane_counts = []
        for n in lane_counts:
            group = {t: cost[t] for t in tids if lanes[t] == n}
            share = f"GFM_CPUS={cpus // n} GFM_MEM_MB={memory // n // 2 ** 20} SFINCS_THREADS={cpus // n} "
            body.append(f"# {len(group)} tile(s), {n} at once on {cpus // n} core(s) and "
                        f"{memory / n / 2 ** 30:.1f} GB each")
            for k, lane in enumerate(lpt_pack(group, min(n, len(group)))):
                name = f"tiles_{j:03d}_x{n}_{k}.txt"
                (chain.local_dir / name).write_text("\n".join(lane) + "\n", newline="\n")
                tile_lists.append(f"{lout}/{name}")
                if n == 1:
                    body += _tile_loop(tile_lists[-1], run)
                    continue
                body += ["(", *("  " + line for line in _tile_loop(tile_lists[-1], run, share)),
                         f') > "{lout}/logs/final_{j:03d}_x{n}_{k}_${{SLURM_JOB_ID}}.out" 2>&1 &']
            if n > 1:
                body.append("wait")
        body = [f'cd "{linux_config["paths"]["code_root"]}/sfincs_tiles" || exit 1',
                f"# {len(tids)} tile(s), estimated {job_min / 60:.1f} h (generate_calibration_jobs.py run)",
                *_tile_lists_check(tile_lists), *body, *_unfinished_tiles_check(tile_lists, lb)]
        # No -e: a failed tile must not end the loop; the check after it fails the job instead.
        chain.add(f"cal_final_{j:03d}", "sfincs_tile", body, filename=f"final_{j:03d}.sbatch",
                  resources={"time": _slurm_hours(hours)}, errexit=False, env="sfincs", exports=exports)
    if args.post:
        _add_post_job(chain, linux_config, args.base_dir_name, chain.names())
    submit = chain.write_submit("submit_all.sh")
    loads.sort()
    print(f"{len(cost)} tile(s) to run ({n_done} already done) over {len(loads)} job(s)")
    if adopt_from:
        print(f"{len(adopted)} of them done in {adopt_from}: they take its SFINCS runs where those match "
              "(estimated without the build and SFINCS run; their job's --time counts them)")
    print(f"sweep grid: {grid.describe()}")
    print("tiles per lane count: " + ", ".join(f"{n} at once: {sum(v == n for v in lanes.values())}"
                                                for n in sorted(set(lanes.values()), reverse=True)))
    print(f"estimated hours per job: {loads[0] / 60:.1f}-{loads[-1] / 60:.1f} (x{args.time_margin:g} margin for "
          f"--time; total {sum(loads) / 60:.0f} h)")
    if args.submit:
        _submit(submit)
    return submit


def cmd_post(args) -> str:
    """Write the post jobs alone and its submit script."""
    linux_config = _hpc_view(args.config, args.profile_set)
    base = read_root(Path(args.config)) / args.base_dir_name
    lout = f"{linux_config['paths']['root']}/{args.base_dir_name}/{JOBS_DIR}"
    chain = _chain(linux_config, base / JOBS_DIR, lout)
    _add_post_job(chain, linux_config, args.base_dir_name, [], rescore=args.rescore)
    submit = chain.write_submit("submit_post_sweep.sh")
    if args.submit:
        _submit(submit)
    return submit


def reset_tiles(base: Path, part: str, reset_runs: bool, dry_run: bool) -> dict[str, int]:
    """Delete the per-tile markers that make run_final_tile.sh skip a tile; return counts.

    `part` models: the tile markers (a step then reruns where its inputs or settings changed).
    `part` eikonal: the tile markers, the eikonal rasters, their model_runs.json entries and the
    tile's scores (a tile failing its rerun then has no result). `part` sfincs: the tile markers and
    the stamps of the SFINCS_STEPS, which then run again (forcing, model build and run, downscale,
    scores). With `reset_runs` also every flood-model raster and result.
    Listed tiles without a directory are counted, not created.
    """
    counts = {"tiles": 0, "missing": 0, "rasters": 0}
    stored = _stored_config(base)
    suffix = run_suffix(calibration_return_period(stored), calibration_waterlevel_name(stored))
    for t in (base / "tile_ids.txt").read_text().split():
        if not (base / t).is_dir():
            counts["missing"] += 1
            continue
        out = base / t / "outputs"
        counts["tiles"] += 1
        doomed = [out / m for m in TILE_MARKERS]
        if part == "sfincs":
            doomed += [base / t / STAMPS_DIR / f"{step}.json" for step in SFINCS_STEPS]
        if part == "eikonal" and out.is_dir():
            rasters = sorted(out.glob(f"eikonal_*{suffix}"))
            counts["rasters"] += len(rasters)
            doomed += rasters + [out / f for f in TILE_RESULTS]
            runs_path = out / RUNS_NAME
            if runs_path.exists() and not dry_run:
                runs = json.loads(runs_path.read_text())
                runs_path.write_text(json.dumps({k: r for k, r in runs.items()
                                                 if not r["variant"].startswith("eikonal")}, indent=1))
        if reset_runs and out.is_dir():
            rasters = sorted(out.glob(f"*{suffix.removesuffix('.tif')}*.tif"))
            counts["rasters"] += len(rasters)
            doomed += rasters + [out / f for f in ("model_runs.json", "eikonal_solver_diagnostics.json",
                                                   "calibration_result.json")]
        if not dry_run:
            for p in doomed:
                p.unlink(missing_ok=True)
    return counts


def archive_results(config_path: Path, names: list[str], suffix: str, dry_run: bool) -> list[str]:
    """Copy each base dir's result tables to its _archive/<suffix>, move its figures to <figures>_<suffix>.

    The tables: the top-level files and those of _analysis/ (ARCHIVED_SUFFIXES). Refuses, before
    touching anything, when a target exists.
    """
    root, figures = read_root(config_path), read_figures_root(config_path) / FIGURES_DIR
    moves = [(root / n, root / n / ARCHIVE_DIR / suffix, figures / n, figures / f"{n}_{suffix}") for n in names]
    taken = [str(p) for _, dst, _, fig_dst in moves for p in (dst, fig_dst) if p.exists()]
    if taken:
        raise SystemExit(f"archive target(s) exist: {', '.join(taken)} - pick another --archive suffix")
    done = []
    for src, dst, fig_src, fig_dst in moves:
        files = sorted(p for d in (src, src / ANALYSIS_DIR) if d.is_dir() for p in d.iterdir()
                       if p.is_file() and p.suffix in ARCHIVED_SUFFIXES)
        done.append(f"{len(files)} file(s) of {src} -> {dst}")
        if fig_src.is_dir():
            done.append(f"{fig_src} -> {fig_dst}")
        if dry_run:
            continue
        dst.mkdir(parents=True)
        for f in files:
            shutil.copy2(f, dst / f.name)
        if fig_src.is_dir():
            shutil.move(str(fig_src), str(fig_dst))
    return done


def cmd_rerun(args) -> str | None:
    """Rerun part of a finished calibration in place: reset tiles, then write (and submit) the tile jobs.

    The rerun takes its settings (solver caps, rates) from `--config` as it stands now and its sweep
    grid from the flags (default: the full grids): it rewrites the calibration's resolved_config.yml.
    Needs tile_ids.txt. `--archive` keeps the base dir's results first; `--dry-run` only reports what
    would be archived and reset.
    """
    root = read_root(Path(args.config))
    base = root / args.base_dir_name
    if not (base / "tile_ids.txt").exists():
        raise SystemExit(f"no {base / 'tile_ids.txt'}")
    print("The rerun rewrites the tile lists (tiles_*.txt) that queued jobs of an earlier run read: "
          f"cancel those jobs first:\n  {CANCEL_JOBS}")

    if args.archive:
        for line in archive_results(Path(args.config), [args.base_dir_name], args.archive, args.dry_run):
            print(("dry run: would archive " if args.dry_run else "archived ") + line)
    counts = reset_tiles(base, args.part, args.reset_runs, args.dry_run)
    if not args.dry_run:
        _write_resolved_config(Path(args.config), base, args.profile_set, _sweep_from_args(args),
                               calibration_return_period(_stored_config(base)))
    what = f"{counts['tiles']} tile(s)"
    if args.reset_runs or args.part == "eikonal":
        what += f", {counts['rasters']} model raster(s)"
    if args.dry_run:
        print(f"dry run: would reset {what} ({counts['missing']} listed without a tile directory)")
        return None
    print(f"reset {what} ({counts['missing']} listed without a tile directory)")

    # Job files of an earlier, larger run would otherwise stay next to the new ones.
    jobs = base / JOBS_DIR
    for pattern in ("final_*.sbatch", "tiles_*.txt"):
        for p in jobs.glob(pattern):
            p.unlink()
    # `models` and `eikonal` keep the SFINCS outputs, so run_final_tile.sh skips the build and the
    # SFINCS run. A model run whose raster exists is skipped: `models` solves what the sweep grid
    # adds (any family), `eikonal` the eikonal runs it deleted, `sfincs` none.
    solved = {"models": TileWork().families, "eikonal": ("eikonal",), "sfincs": ()}[args.part]
    work = TileWork(build=args.part == "sfincs", sfincs=args.part == "sfincs",
                    families=TileWork().families if args.reset_runs else solved)
    submit = write_tile_jobs(args, work)
    print(f"progress: python sfincs_tiles/check_calibration_progress.py --config {args.config} "
          f"--base-dir-name {args.base_dir_name}")
    return submit


def cmd_sweep(args) -> None:
    """Set the sweep grid in an existing calibration's resolved_config.yml; write no jobs.

    A list not given keeps its current value. Written to a temporary file and renamed, so a job
    reading it meanwhile sees the old or the new file, never a partial one.
    """
    import yaml

    if args.uniform_rates_m_per_km is None and args.friction_scale_factors is None:
        raise SystemExit("give --uniform-rates-m-per-km and/or --friction-scale-factors")
    path = read_root(Path(args.config)) / args.base_dir_name / "resolved_config.yml"
    if not path.exists():
        raise SystemExit(f"no {path}: write the calibration's jobs first (run or rerun)")
    resolved = yaml.safe_load(path.read_text(encoding="utf-8"))
    old = sweep_grid(resolved)
    new = _sweep_from_args(args, old)
    resolved[SWEEP_CONFIG_KEY] = new.as_config()
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(yaml.safe_dump(resolved), encoding="utf-8", newline="\n")
    tmp.replace(path)
    print(f"{path}\n  was: {old.describe()}\n  now: {new.describe()}")


def _tile_list(path: Path | None) -> list[int]:
    if path is None:
        return []
    lines = (line.split("#", 1)[0].strip() for line in Path(path).read_text(encoding="utf-8").splitlines())
    return [int(t) for t in lines if t]


def cmd_rp_characteristics(args) -> str:
    """Write the jobs computing a return-period test's tile characteristics; return the submit script's path.

    --n-jobs shards (rp_test_characteristics.py --shard) cover every selectable hop-0 tile; a last job
    merges their parts into _analysis/tile_characteristics.csv once all succeeded. They read
    <base>/characteristics_config.yml, the HPC view of --config.
    """
    import yaml

    linux_config = _hpc_view(args.config, args.profile_set)
    top = read_root(Path(args.config)) / args.base_dir_name
    top.mkdir(parents=True, exist_ok=True)
    (top / "characteristics_config.yml").write_text(yaml.safe_dump(linux_config), encoding="utf-8", newline="\n")
    ltop = f"{linux_config['paths']['root']}/{args.base_dir_name}"
    chain = _chain(linux_config, top / CHARACTERISTICS_JOBS_DIR, f"{ltop}/{CHARACTERISTICS_JOBS_DIR}")
    cd = f'cd "{linux_config["paths"]["code_root"]}/sfincs_tiles" || exit 1'
    run = (f'"$GFM_PY" rp_test_characteristics.py --config "{ltop}/characteristics_config.yml" '
           f'--base-dir-name "{args.base_dir_name}"')
    for k in range(args.n_jobs):
        chain.add(f"cal_rp_chars_{k:03d}", "sfincs_post", [cd, f"{run} --shard {k}/{args.n_jobs}"],
                  filename=f"characteristics_{k:03d}.sbatch")
    chain.add("cal_rp_chars_merge", "sfincs_post", [cd, run], after=chain.names("cal_rp_chars_"),
              needs_success=True, filename="characteristics_merge.sbatch")
    submit = chain.write_submit("submit_characteristics.sh")
    print(f"{args.n_jobs} characteristics job(s) and a merge -> {top / ANALYSIS_DIR}")
    if args.submit:
        _submit(submit)
    return submit


def _print_draw(sample) -> None:
    eligible = sample[sample["reason"] == ""]
    per_cell = eligible.groupby("cell").agg(eligible=("tile_id", "size"), drawn=("sampled", "sum"),
                                            phase_a=("phase", lambda p: int((p == "A").sum())))
    print(per_cell.to_string())
    left_out = sample.loc[sample["reason"] != "", "reason"].value_counts()
    print(f"{len(eligible)} of {len(sample)} tiles eligible"
          + (f" (left out: {', '.join(f'{k} {v}' for k, v in left_out.items())})" if len(left_out) else ""))


def cmd_rp_test(args) -> str | None:
    """Draw a return-period test's tiles if it has none, then write the jobs of the --phase's unfinished runs.

    The draw (rp_test_sample.draw_sample) reads _analysis/tile_characteristics.csv (rp-characteristics)
    and writes _analysis/rp_test_sample.csv and tile_ids.txt (every drawn tile). Each return period is a
    calibration in <base>/RP<rp> of RP_TEST_VARIANTS over the sweep grid of the flags, on the phase's
    tiles: phase A its balanced subset, phase B every drawn tile (phase A's finished runs are skipped). A
    return period added later starts its own on the same tiles.
    """
    from rp_test_sample import SAMPLE_NAME, draw_sample, phase_tiles, read_sample, write_sample

    config_path = Path(args.config)
    root = read_root(config_path)
    top = root / args.base_dir_name
    sample_path = top / ANALYSIS_DIR / SAMPLE_NAME
    if not sample_path.exists():
        from rp_test_characteristics import read_characteristics

        chars = read_characteristics(top / ANALYSIS_DIR)
        if chars.empty:
            raise SystemExit(f"no tile characteristics in {top / ANALYSIS_DIR}: run rp-characteristics first")
        sample = draw_sample(chars, args.sample, args.phase_a, args.seed, _tile_list(args.exclude_tiles))
        write_sample(sample, sample_path)
        (top / "tile_ids.txt").write_text("".join(f"{t}\n" for t in phase_tiles(sample, "B")), newline="\n")
        print(f"drew {args.sample} tiles ({args.phase_a} in phase A, seed {args.seed}): {sample_path}")
    sample = read_sample(sample_path)
    _print_draw(sample)
    ids = phase_tiles(sample, args.phase)
    for rp, waterlevel_name in rp_test_scenarios(args):
        base = root / rp_test_base_name(args.base_dir_name, rp, waterlevel_name)
        listed = base / "tile_ids.txt"
        stored = listed.read_text().split() if listed.exists() else []
        if not stored:
            base.mkdir(parents=True, exist_ok=True)
            _write_resolved_config(config_path, base, args.profile_set, _sweep_from_args(args), rp, RP_TEST_VARIANTS,
                                   waterlevel_name)
        elif args.uniform_rates_m_per_km or args.friction_scale_factors:
            raise SystemExit(f"{base} has its tiles: change its sweep grid with `sweep`")
        if set(ids) - set(stored):
            from select_calibration_tiles import select_tiles

            select_tiles(config_path, base, tile_ids=sorted(set(stored) | set(ids), key=int))
    return write_rp_test_jobs(args, ids)


def _add_inputs_job(chain, linux_config: dict, linux_dir: str, tile_ids: list[str]) -> str:
    """Add the job building the tiles' boundaries.gpkg with Snakemake; return its name.

    Production's rules (extract_boundaries and the station caches it reads) on production's
    scenario NetCDFs as they are; a current boundaries.gpkg is kept.
    """
    import yaml
    from hpc_common import SNAKEMAKE, read_targets_lines

    simulation = linux_config["simulation"]
    inputs_root = simulation["preprocessing_inputs_dir"] or simulation["model_outputs"]
    (chain.local_dir / "inputs_targets.txt").write_text(
        "".join(f"{inputs_root}/{t}/inputs/{BOUNDARIES_FILENAME}\n" for t in tile_ids), newline="\n")
    (chain.local_dir / "inputs_config.yml").write_text(yaml.safe_dump(linux_config), encoding="utf-8",
                                                       newline="\n")
    name = "cal_inputs"
    chain.add(name, "preprocess", [
        f'cd "{linux_config["paths"]["code_root"]}" || exit 1',
        f'stage_configfile_locally "{linux_dir}/inputs_config.yml" LOCAL_CONFIGFILE || exit 1',
        *read_targets_lines("TARGETS", f"{linux_dir}/inputs_targets.txt"),
        f'GFM_CONFIG_PATH="$LOCAL_CONFIGFILE" {SNAKEMAKE} --cores "$SLURM_CPUS_PER_TASK" --rerun-incomplete '
        '"${TARGETS[@]}"',
    ], filename="inputs.sbatch", helpers=("stage_config",))
    return name


def rp_test_scenarios(args) -> list[tuple[int, str]]:
    """Return a return-period test's (return period, SLR scenario): --return-periods at SLR_0, then --slr-scenarios."""
    scenarios = [(int(rp), WATERLEVEL_NAME) for rp in sorted(set(args.return_periods))]
    scenarios += [parse_scenario(label) for label in args.slr_scenarios]
    return list(dict.fromkeys(scenarios))


def _add_rp_post_job(chain, linux_config: dict, base_dir_name: str, after: list[str], tag: str) -> str:
    """Add the post job of one scenario of a return-period test; return its name.

    compute_variant_metrics.py (variant_runs_per_tile.csv, which compare_return_periods reads) and
    collect_solver_diagnostics.py; it runs both and exits 1 at the end when one failed.
    """
    root = linux_config["paths"]["root"]
    common = f'--config "{root}/{base_dir_name}/resolved_config.yml" --base-dir-name "{base_dir_name}"'
    name = f"cal_post_rp{tag}"
    # No -e: a failed step must not skip the next one; `rc` fails the job at the end instead.
    chain.add(name, "sfincs_post", [
        f'cd "{linux_config["paths"]["code_root"]}/sfincs_tiles" || exit 1', "rc=0",
        f'"$GFM_PY" compute_variant_metrics.py {common} || rc=1',
        f'"$GFM_PY" collect_solver_diagnostics.py {common} || rc=1',
        "exit $rc",
    ], after=after, filename=f"post_rp{tag}.sbatch", errexit=False)
    return name


def _adoption(root: Path, args) -> dict[tuple[int, str], str]:
    # {(return period, SLR scenario): base dir name} of the calibration whose SFINCS runs a tile may take.
    source = getattr(args, "adopt_sfincs_from", None)
    if not source:
        return {}
    stored = _stored_config(root / source)
    return {(calibration_return_period(stored), calibration_waterlevel_name(stored)): source}


def write_rp_test_jobs(args, tile_ids: list[str]) -> str | None:
    """Write a return-period test's jobs; return the submit script's Linux path, None when all is done.

    The unfinished (scenario, tile) runs of `tile_ids` go to --n-jobs jobs, longest first (`tile_cost`),
    each job running one tile at a time on all its cores, the rate `tile_cost` was fitted on. Unless
    --no-inputs, they start once the inputs job (`_add_inputs_job`) succeeded. A post job per scenario
    follows, then compare_return_periods.py.
    """
    from hpc_common import lpt_pack, resolve_profile

    config_path = Path(args.config)
    linux_config = _hpc_view(config_path, args.profile_set)
    root = read_root(config_path)
    scenarios = rp_test_scenarios(args)
    names = {s: rp_test_base_name(args.base_dir_name, *s) for s in scenarios}
    cpus = int(resolve_profile(linux_config["hpc"], "sfincs_tile")["cpus_per_task"])
    cost: dict[tuple[tuple[int, str], str], float] = {}
    n_done = 0
    for scenario in scenarios:
        base = root / names[scenario]
        estimated = estimated_subgrid_cells(base)
        stored = _stored_config(base)
        solves = solves_per_family(sweep_grid(stored), calibration_variants(stored))
        for tid in tile_ids:
            if (base / tid / "outputs" / DONE_MARKER).exists():
                n_done += 1
                continue
            cells = subgrid_cells(base / tid) or estimated.get(tid)
            cost[(scenario, tid)] = tile_cost(cells / 1e6 if cells else FALLBACK_SUBGRID_MCELLS, 1, cpus, solves,
                                              TileWork())
    if not cost:
        print(f"Nothing to do: {n_done} run(s) already done.")
        return None

    lroot, code = linux_config["paths"]["root"], linux_config["paths"]["code_root"]
    lout = f"{lroot}/{args.base_dir_name}/{JOBS_DIR}"
    chain = _chain(linux_config, root / args.base_dir_name / JOBS_DIR, lout)
    hpc = linux_config["hpc"]
    if not (hpc["container"]["cmd"] and hpc["container"]["sfincs_image"]):
        raise ValueError("hpc.container.cmd and hpc.container.sfincs_image must be set (config_hpc.yml)")
    exports = {"GFM_DATA_ROOT": lroot, "GFM_CODE_ROOT": code, "CONTAINER_CMD": hpc["container"]["cmd"],
               "SFINCS_IMAGE": hpc["container"]["sfincs_image"], "SFINCS_TIMEOUT_S": hpc["sfincs_timeout_s"]}
    inputs = [_add_inputs_job(chain, linux_config, lout, tile_ids)] if args.inputs else []
    adopt = _adoption(root, args)
    loads = []
    for j, items in enumerate(lpt_pack(cost, min(args.n_jobs, len(cost)))):
        job_min = sum(cost[i] for i in items)
        loads.append(job_min)
        lists = {}
        for scenario in scenarios:
            tids = [t for s, t in items if s == scenario]
            if tids:
                name = f"tiles_{j:03d}_{scenario_label(*scenario)}.txt"
                (chain.local_dir / name).write_text("\n".join(tids) + "\n", newline="\n")
                lists[scenario] = f"{lout}/{name}"
        body = [f'cd "{code}/sfincs_tiles" || exit 1',
                f"# {len(items)} run(s), estimated {job_min / 60:.1f} h (generate_calibration_jobs.py rp-test)",
                *_tile_lists_check(list(lists.values()))]
        for scenario, tiles_file in lists.items():
            adopted = f'ADOPT_SFINCS_FROM="{adopt[scenario]}" ' if scenario in adopt else ""
            body += _tile_loop(tiles_file, f'{adopted}BASE_DIR_NAME="{names[scenario]}" '
                                           f'bash "{code}/sfincs_tiles/run_final_tile.sh"')
        body.append('unfinished=""')
        for scenario, tiles_file in lists.items():
            body += _unfinished_loop([tiles_file], f"{lroot}/{names[scenario]}", f"{scenario_label(*scenario)}/")
        body += _unfinished_exit()
        hours = max(1, math.ceil(job_min * args.time_margin / 60.0))
        # No -e: a failed tile must not end the loop; the check after it fails the job instead.
        chain.add(f"cal_final_{j:03d}", "sfincs_tile", body, after=inputs, needs_success=bool(inputs),
                  filename=f"final_{j:03d}.sbatch", resources={"time": _slurm_hours(hours)}, errexit=False,
                  env="sfincs", exports=exports)
    if args.post:
        tile_jobs = chain.names("cal_final_")
        analyses = [_add_rp_post_job(chain, linux_config, names[s], tile_jobs, tag=f"_{scenario_label(*s)}")
                    for s in scenarios]
        rps = " ".join(str(rp) for rp, w in scenarios if w == WATERLEVEL_NAME)
        slr = " ".join(scenario_label(*s) for s in scenarios if s[1] != WATERLEVEL_NAME)
        chain.add("cal_post_rp_compare", "sfincs_post", [
            f'cd "{code}/sfincs_tiles" || exit 1',
            f'"$GFM_PY" compare_return_periods.py --config "{lroot}/{names[scenarios[0]]}/resolved_config.yml" '
            f'--base-dir-name "{args.base_dir_name}" --return-periods {rps} --slr-scenarios {slr}'.rstrip(),
        ], after=analyses, filename="post_rp_compare.sbatch")
    submit = chain.write_submit("submit_all.sh")
    loads.sort()
    print(f"{len(cost)} run(s) of {len(tile_ids)} tile(s) at {', '.join(scenario_label(*s) for s in scenarios)} to "
          f"run ({n_done} already done) over {len(loads)} job(s), one tile at a time on {cpus} cores"
          + "".join(f"; {scenario_label(*s)} takes the SFINCS runs of {name} where they match"
                    for s, name in adopt.items()))
    print(f"estimated hours per job: {loads[0] / 60:.1f}-{loads[-1] / 60:.1f} (x{args.time_margin:g} margin for "
          f"--time; total {sum(loads) / 60:.0f} h)")
    if args.submit:
        _submit(submit)
    return submit


COMMANDS = {"run": cmd_run, "post": cmd_post, "rerun": cmd_rerun,
            "sweep": cmd_sweep, "rp-characteristics": cmd_rp_characteristics, "rp-test": cmd_rp_test}


def _add_sweep_arguments(parser: argparse.ArgumentParser, default: str) -> None:
    parser.add_argument("--uniform-rates-m-per-km", type=float, nargs="+", default=None, metavar="RATE",
                        help=f"uniform attenuation rates (m/km) to run and score ({default})")
    parser.add_argument("--friction-scale-factors", type=float, nargs="+", default=None, metavar="FSF",
                        help=f"land-cover friction scale factors to run and score ({default})")


def _add_adopt_arguments(parser: argparse.ArgumentParser, default: str, own: str) -> None:
    parser.add_argument("--adopt-sfincs-from", default=default, metavar="BASE_DIR_NAME",
                        help="the calibration whose SFINCS runs a tile at its scenario takes where they were made "
                             f"from the same inputs and settings (default {default})")
    parser.add_argument("--no-adopt", dest="adopt_sfincs_from", action="store_const", const=None,
                        help=f"run every SFINCS model of the {own} itself")


def add_arguments(parser: argparse.ArgumentParser, command: str) -> None:
    """Add the options of `command` (run, post, rerun, sweep, rp-characteristics, rp-test) to `parser`."""
    from hpc_common import add_profile_set_argument

    parser.add_argument("--base-dir-name",
                        default=RP_TEST_DIR_NAME if command in ("rp-test", "rp-characteristics") else BASE_DIR_NAME)
    if command == "sweep":
        _add_sweep_arguments(parser, "default: keep the calibration's current list")
        return
    parser.add_argument("--submit", action="store_true", help="run the written submit script")
    add_profile_set_argument(parser)
    if command == "post":
        parser.add_argument("--rescore", action="store_true",
                            help="first rewrite every tile's calibration_result.json from its rasters")
        return
    if command == "rp-characteristics":
        parser.add_argument("--n-jobs", type=int, default=RP_TEST_CHARACTERISTIC_JOBS, help="shards (jobs)")
        return
    parser.add_argument("--n-jobs", type=int, default=50)
    parser.add_argument("--time-margin", type=float, default=1.5,
                        help="a job's --time: its tiles' estimated minutes (tile_cost) x this")
    if command != "rp-test":
        parser.add_argument("--max-lanes", type=int, default=None,
                            help="tiles a job runs at once, each on cores/N (SFINCS threads too) and memory/N, as "
                                 "far as the tile's subgrid fits (default: the job's cores)")
    parser.add_argument("--no-post", dest="post", action="store_false",
                        help="no post job (variant selection, analyses) after the jobs")
    if command == "run":
        _add_sweep_arguments(parser, "a new calibration's; default: the full grids, calibration_paths")
        parser.add_argument("--return-period", type=int, default=None, metavar="YEARS",
                            help=f"a new calibration's return period (default {DEFAULT_RETURN_PERIOD}); "
                                 "a started one keeps its own")
        _add_adopt_arguments(parser, rp_test_base_name(RP_TEST_DIR_NAME, DEFAULT_RETURN_PERIOD), "calibration")
    if command == "rerun":
        parser.add_argument("--part", choices=["models", "eikonal", "sfincs"], required=True)
        parser.add_argument("--reset-runs", action="store_true",
                            help="also delete every flood-model raster and result")
        parser.add_argument("--archive", default=None, metavar="SUFFIX",
                            help="first copy the base dir's result tables to its _archive/SUFFIX and move its "
                                 "figure folder to <figures>_SUFFIX")
        parser.add_argument("--dry-run", action="store_true", help="only report what would be archived and reset")
        _add_sweep_arguments(parser, "default: the full grid, calibration_paths")
    if command == "rp-test":
        _add_sweep_arguments(parser, "a new return period's; default: the full grids, calibration_paths")
        parser.add_argument("--return-periods", type=int, nargs="+", default=list(RP_TEST_RETURN_PERIODS),
                            metavar="YEARS", help="return periods at SLR_0")
        parser.add_argument("--slr-scenarios", nargs="*", default=list(RP_TEST_SLR_SCENARIOS), metavar="LABEL",
                            help="scenarios at another SLR level, RP<years>_SLR_<mm>")
        parser.add_argument("--phase", choices=["A", "B"], default="A",
                            help="A: the draw's balanced phase A; B: every drawn tile")
        parser.add_argument("--sample", type=int, default=RP_TEST_SAMPLE, help="tiles a new test draws")
        parser.add_argument("--phase-a", type=int, default=RP_TEST_PHASE_A, help="of them, a new test's phase A")
        parser.add_argument("--seed", type=int, default=RP_TEST_SEED, help="seed of a new test's draw")
        parser.add_argument("--exclude-tiles", type=Path, default=None, metavar="FILE",
                            help="tile ids a new test's draw leaves out (one per line, # comments)")
        _add_adopt_arguments(parser, BASE_DIR_NAME, "test")
        parser.add_argument("--no-inputs", dest="inputs", action="store_false",
                            help="no job building the tiles' boundaries.gpkg before the tile jobs")


def run(command: str, args: argparse.Namespace) -> str | None:
    """Run `command` with parsed `args`; return the written submit script's Linux path, if any."""
    return COMMANDS[command](args)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in COMMANDS:
        p = sub.add_parser(command, allow_abbrev=False)
        p.add_argument("--config", default=str(DEFAULT_CONFIG))
        add_arguments(p, command)
    args = parser.parse_args(argv)
    submit = run(args.command, args)
    if submit and not args.submit:
        print(f"Submit on the cluster with: bash {submit}")


if __name__ == "__main__":
    main()
