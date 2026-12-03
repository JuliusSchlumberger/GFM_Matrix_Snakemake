"""Write the SFINCS calibration's HPC chain (<root>/sfincs_comparison); entry point `run()`.

stage1: candidate shards + per-shard screen jobs (line mode: + boundary line and pre-flight) and a
bridge job (afterany) that selects tiles and runs `stage2 --submit`.
--boundary-mode (coast | line) is the SFINCS boundary of run_final_tile.sh; it also sets which
tiles are eligible (coast: every screened tile; line: a suitable line and a passed pre-flight).
stage2: spreads unfinished tiles over jobs, longest processing time first, plus the post jobs
(afterany): --post-shards jobs for the tile drivers, then the analysis (variant_selection.json,
figures) and the exposure/depth assessment of the best variant's run (_analysis/exposure_depth/).
A job runs up to --max-lanes tiles at once (default: one per core), each on an equal share of its
cores and memory, as many as a tile's subgrid fits (calibration_paths.SOLVE_BYTES_PER_CELL; before
its build the subgrid is estimated from the tile's area); larger tiles run with fewer lanes after them.
post: the post jobs alone (--rescore: rewrite the calibration results from the rasters first).
sweep: sets the part of the parameter grids (calibration_paths) an existing calibration runs and
scores, in its resolved_config.yml; jobs read it when they start a tile's model runs or the
analysis. stage1 and rerun take the same --uniform-rates-m-per-km / --friction-scale-factors
(default: the full grids).
rerun: resets a finished calibration's tiles in place (`--part models`: the flood-model
runs; `--part eikonal`: only the eikonal runs, their rasters and the tile scores deleted;
`--part sfincs`: forcing, SFINCS model build and run, then the flood-model runs) and writes stage 2.
Within a tile, run_final_tile.sh redoes each step whose inputs or settings changed (tile_steps.py).
`--archive SUFFIX` first copies the base dir's result tables to _archive/SUFFIX and moves its
figure folder to <figures>_SUFFIX.

Usage (normally through hpc/gfm_hpc.py sfincs ...):
    python generate_calibration_jobs.py stage1 [--submit]
    python generate_calibration_jobs.py stage2 --submit   # what the bridge job runs
    python generate_calibration_jobs.py rerun --part models [--reset-runs] [--dry-run] [--submit]
    python generate_calibration_jobs.py sweep --uniform-rates-m-per-km 0.05 0.1 --friction-scale-factors 0.2 0.3
    python generate_calibration_jobs.py rerun --part eikonal --archive previous --n-jobs 4 --submit

Job resources: the sfincs_* profiles of config_hpc.yml (--profile-set to override).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "src"))
from calibration_paths import (  # noqa: E402
    ANALYSIS_DIR, ARCHIVE_DIR, BASE_DIR_NAME, DEPTH_ACCURACY_NAME, DEPTH_GIVEN_MODEL_NAME, INPUT_BYTES_PER_CELL,
    JOBS_DIR, MAIN_RES_M, RETURN_PERIOD, RUNS_NAME, SELECTION_DIR, SOLVE_BYTES_PER_CELL, SUBGRID_NR_PIXELS,
    SWEEP_CONFIG_KEY, WATERLEVEL_NAME, SweepGrid, sweep_grid,
)
from gfm_config import read_figures_root, read_root  # noqa: E402
from tile_steps import STAMPS_DIR  # noqa: E402

DONE_MARKER = "calibration_run.done"
TILE_MARKERS = ("calibration_run.done", "calibration_run.failed", "calibration_run.step")
# Steps of run_final_tile.sh (tile_steps.py) `rerun --part sfincs` redoes whether or not their inputs changed.
SFINCS_STEPS = ("build", "sfincs_run", "downscale", "result")
FALLBACK_MCELLS = 2.0  # tile without a pre-flight record
POST_SHARDS = 4  # post jobs sharing the tile drivers (and the rescore) (I/O-bound: one node each)
DEFAULT_CONFIG = _HERE.parent / "snakemake_workflow" / "config" / "config.yml"
TILE_RESULTS = ("calibration_result.json", DEPTH_ACCURACY_NAME, DEPTH_GIVEN_MODEL_NAME)
ARCHIVED_SUFFIXES = (".csv", ".json", ".yml", ".txt")  # result tables and settings of a base dir
MEMORY_FILL = 0.85  # share of a job's memory its tile loops may plan with
# Model-only rerun with the one-pass solver, per tile on its share of the job: scoring every run
# (~5 min, compute_calibration_result) + the eikonal runs (~0.1 min per Mcell of subgrid x run_load).
EIKONAL_RERUN_OVERHEAD_MIN = 5.0
EIKONAL_RERUN_MIN_PER_MCELL = 0.1
# Subgrid cells per (tile area / subgrid cell area): the rotated SFINCS grid's rectangle around the
# tile polygon, 1.00-1.08 on 60 built tiles.
GRID_OVERHANG = 1.1


def run_load(grid: SweepGrid) -> float:
    """Return a tile's eikonal solves in units of the 10 solves of eikonal_min_per_mcell.

    One solve per uniform rate and friction scale factor (run_calibration_models.calibration_runs);
    capped twins, straight lines and bathtubs ~free.
    """
    return (len(grid.uniform_rates_m_per_km) + len(grid.friction_scale_factors)) / 10


def _sweep_from_args(args, current: SweepGrid | None = None) -> SweepGrid:
    keep = current or SweepGrid()
    return sweep_grid({SWEEP_CONFIG_KEY: {
        "uniform_rates_m_per_km": args.uniform_rates_m_per_km or keep.uniform_rates_m_per_km,
        "friction_scale_factors": args.friction_scale_factors or keep.friction_scale_factors}})


def _stored_sweep(base: Path) -> SweepGrid:
    import yaml

    path = base / "resolved_config.yml"
    return sweep_grid(yaml.safe_load(path.read_text(encoding="utf-8"))) if path.exists() else SweepGrid()


def _hpc_view(config: str | Path, profile_sets: list[str] | None) -> dict:
    from config_utils import load_hpc_config
    from hpc_common import apply_profile_sets

    linux_config = load_hpc_config(config)
    apply_profile_sets(linux_config["hpc"], profile_sets)
    return linux_config


def _write_resolved_config(config: Path, base: Path, profile_sets: list[str] | None, grid: SweepGrid) -> dict:
    """Write {base}/resolved_config.yml (Linux path view of `config`, sweep `grid`), which every job reads."""
    import yaml

    linux_config = _hpc_view(config, profile_sets)
    linux_config[SWEEP_CONFIG_KEY] = grid.as_config()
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


def cmd_stage1(args) -> str:
    """Write the stage-1 jobs, the bridge job and submit_chain.sh; return the submit script's Linux path.

    Side effects: writes {base}/resolved_config.yml (Linux path view) and runs
    ``select_calibration_tiles.py pool``.
    """
    config_path = Path(args.config)
    base = read_root(config_path) / args.base_dir_name
    base.mkdir(parents=True, exist_ok=True)
    linux_config = _write_resolved_config(config_path, base, args.profile_set, _sweep_from_args(args))

    subprocess.run([sys.executable, str(_HERE / "select_calibration_tiles.py"), "pool",
                    "--config", str(config_path), "--base-dir-name", args.base_dir_name,
                    "--n-shards", str(args.n_jobs)], check=True)

    code = f"{linux_config['paths']['code_root']}/sfincs_tiles"
    lb = f"{linux_config['paths']['root']}/{args.base_dir_name}"
    common = f"--config {lb}/resolved_config.yml --base-dir-name {args.base_dir_name}"
    chain = _chain(linux_config, base / JOBS_DIR / "stage1", f"{lb}/{JOBS_DIR}/stage1")
    # No -e: a job's later steps still run after an earlier one partly failed (the pre-flight
    # after tiles errored in the line build). Steps the rest cannot do without end in `|| exit 1`.
    line = args.boundary_mode == "line"
    mode = f"--boundary-mode {args.boundary_mode}"
    for k in range(args.n_jobs):
        candidates = f"{lb}/{SELECTION_DIR}/candidates"
        shard, screened = f"{candidates}/shard_{k:03d}.txt", f"{candidates}/screened_{k:03d}.txt"
        n = len((base / SELECTION_DIR / "candidates" / f"shard_{k:03d}.txt").read_text().split())
        lines = [f'"$GFM_PY" build_station_boundary_lines.py {common} '
                 f"--tile-ids-file {screened} --skip-existing --plot all",
                 f'"$SFINCS_PY" preflight_sfincs_mask.py {common} '
                 f"--tile-ids-file {screened} --skip-existing"] if line else []
        chain.add(f"cal_stage1_{k:03d}", "sfincs_stage1", [
            f'cd "{code}" || exit 1',
            f"# {n} candidate tile(s): screen" + (" -> boundary lines -> SFINCS mask pre-flight" if line else ""),
            f'"$GFM_PY" select_calibration_tiles.py screen {common} --tile-ids-file {shard} --out-ids {screened} || exit 1',
            *lines,
        ], filename=f"stage1_{k:03d}.sbatch", resources={"time": _slurm_hours(args.stage1_hours)}, errexit=False)
    chain.add("cal_bridge", "sfincs_bridge", [
        f'cd "{code}" || exit 1',
        "# after every stage-1 job: " + ("line summary -> " if line else "")
        + "tile selection + maps -> stage-2 jobs (submitted)",
        *([f'"$GFM_PY" build_station_boundary_lines.py {common} --summarize'] if line else []),
        f'"$GFM_PY" select_calibration_tiles.py select {common} {mode} --n-tiles {args.n_tiles} || exit 1',
        f'"$GFM_PY" generate_calibration_jobs.py stage2 {common} {mode} --n-jobs {args.stage2_jobs} --submit',
    ], after=chain.names(), filename="bridge.sbatch", resources={"time": _slurm_hours(2)}, errexit=False)
    submit = chain.write_submit("submit_chain.sh")
    print(f"stage 1: {args.n_jobs} job(s) + bridge -> {base / JOBS_DIR / 'stage1'}")
    if args.submit:
        _submit(submit)
    return submit


def _add_post_job(chain, linux_config: dict, base_dir_name: str, after: list[str],
                  n_shards: int = POST_SHARDS, rescore: bool = False) -> list[str]:
    """Add the post jobs; return their names.

    n_shards jobs each compute their share of the tile drivers. Then, after all shards, one job
    writes the progress report, the analysis (variant_selection.json, figures; it merges the
    driver parts) and the exposure/depth assessment of the best variant's run on every tile.
    `rescore` first rewrites every tile's calibration result from its rasters (each shard its share).
    """
    root = linux_config["paths"]["root"]
    cfg = f"{root}/{base_dir_name}/resolved_config.yml"
    cd = f'cd "{linux_config["paths"]["code_root"]}/sfincs_tiles" || exit 1'
    shards = []
    for k in range(n_shards):
        spec, name = f"{k}/{n_shards}", f"cal_post_sweep_shard{k}"
        chain.add(name, "sfincs_post", [
            cd,
            *([f'"$SFINCS_PY" compute_calibration_result.py --config {cfg} --base-dir-name {base_dir_name} '
               f"--shard {spec} || exit 1"] if rescore else []),
            f'"$GFM_PY" compute_tile_drivers.py --config {cfg} --base-dir-name {base_dir_name} --shard {spec}',
        ], after=after, filename=f"post_sweep_shard{k}.sbatch", errexit=False)
        shards.append(name)
    raw = "cal_post_sweep"
    chain.add(raw, "sfincs_post", [
        cd,
        f'"$GFM_PY" check_calibration_progress.py --config {cfg} --base-dir-name {base_dir_name}',
        f'"$GFM_PY" run_calibration_sweep_analysis.py --config {cfg} --base-dir-name {base_dir_name}',
        "# exposure/depth assessment of the best variant's run -> _analysis/exposure_depth/ (pooled: full/);",
        "# select writes every tile's population density (tile_density.csv), which the report reads",
        *(f'"$GFM_PY" {step} --config {cfg} --base-dir-name {base_dir_name} || exit 1'
          for step in ("exposure_depth_pass.py select", "exposure_depth_pass.py stage1 --all-tiles",
                       "exposure_depth.py report --all-tiles", "exposure_depth.py cdf --all-tiles")),
    ], after=shards, filename="post_models_sweep.sbatch", errexit=False)
    return [*shards, raw]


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
    """Return each selected tile's subgrid cells before its build, from its area (tile_selection.gpkg).

    The subgrid covers the tile polygon at MAIN_RES_M / SUBGRID_NR_PIXELS, its rectangle adds up to
    GRID_OVERHANG. Empty without _analysis/tile_selection.gpkg.
    """
    import geopandas as gpd

    path = base / ANALYSIS_DIR / "tile_selection.gpkg"
    if not path.exists():
        return {}
    tiles = gpd.read_file(path)
    tiles = tiles[tiles["category"] == "selected"]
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
            f"done < {tiles_file}"]


def cmd_stage2(args) -> str | None:
    """Write the stage-2 jobs for unfinished tiles (+ post job); return the submit script's Linux path.

    Per-tile minutes = overhead_min + Mcells x (sfincs_min_per_mcell + eikonal_min_per_mcell x run_load
    of the calibration's sweep grid); Mcells are the pre-flight's active cells, for `rerun --part
    eikonal` the subgrid's. None when every tile is done.
    A tile in one of L lanes has 1/L of the job's cores: its overhead costs the job 1/L of its minutes,
    its SFINCS run and solves (rates measured on the job's cores) all of them; an eikonal rerun's
    minutes, measured on the tile's share, cost 1/L. Each job runs its tiles grouped by lane count,
    the most lanes first.
    """
    from hpc_common import lpt_pack, resolve_profile

    linux_config = _hpc_view(args.config, args.profile_set)
    base = read_root(Path(args.config)) / args.base_dir_name
    ids = [t.strip() for t in (base / "tile_ids.txt").read_text().split() if t.strip()]
    profile = resolve_profile(linux_config["hpc"], "sfincs_tile")
    cpus, memory = int(profile["cpus_per_task"]), _memory_bytes(profile["mem"])
    max_lanes = getattr(args, "max_lanes", None) or cpus
    eikonal_rerun = getattr(args, "part", None) == "eikonal"
    estimated = estimated_subgrid_cells(base)
    grid = _stored_sweep(base)
    load = run_load(grid)
    est, cost, lanes, n_done = {}, {}, {}, 0
    for tid in ids:
        if (base / tid / "outputs" / DONE_MARKER).exists():
            n_done += 1
            continue
        cells = subgrid_cells(base / tid) or estimated.get(tid)
        pf = base / SELECTION_DIR / "boundary_lines" / "preflight" / f"{tid}.json"
        if eikonal_rerun and cells is not None:
            mcells = cells / 1e6
        else:
            mcells = json.loads(pf.read_text()).get("n_active", 0) / 1e6 if pf.exists() else FALLBACK_MCELLS
        parallel = mcells * (args.sfincs_min_per_mcell + args.eikonal_min_per_mcell * load)
        est[tid] = args.overhead_min + parallel
        lanes[tid] = lane_count(cells, cpus, memory, max_lanes)
        cost[tid] = est[tid] / lanes[tid] if eikonal_rerun else args.overhead_min / lanes[tid] + parallel
    if not est:
        print(f"Nothing to do: {n_done} tile(s) already done.")
        return None

    lb = f"{linux_config['paths']['root']}/{args.base_dir_name}"
    lout = f"{lb}/{JOBS_DIR}/stage2"
    chain = _chain(linux_config, base / JOBS_DIR / "stage2", lout)
    hpc = linux_config["hpc"]
    if not (hpc["container"]["cmd"] and hpc["container"]["sfincs_image"]):
        raise ValueError("hpc.container.cmd and hpc.container.sfincs_image must be set (config_hpc.yml)")
    exports = {"GFM_DATA_ROOT": linux_config["paths"]["root"], "GFM_CODE_ROOT": linux_config["paths"]["code_root"],
               "CONTAINER_CMD": hpc["container"]["cmd"], "SFINCS_IMAGE": hpc["container"]["sfincs_image"],
               "SFINCS_TIMEOUT_S": hpc["sfincs_timeout_s"]}
    run = (f"BASE_DIR_NAME={args.base_dir_name} SFINCS_BOUNDARY_MODE={args.boundary_mode} "
           f'bash {linux_config["paths"]["code_root"]}/sfincs_tiles/run_final_tile.sh')
    loads = []
    for j, tids in enumerate(lpt_pack(cost, min(args.n_jobs, len(est)))):
        job_min = sum(cost[t] for t in tids)
        loads.append(job_min)
        hours = max(1, math.ceil(job_min * args.time_margin / 60.0))
        body = [f'cd "{linux_config["paths"]["code_root"]}/sfincs_tiles" || exit 1',
                f"# {len(tids)} tile(s), estimated {job_min / 60:.1f} h (generate_calibration_jobs.py stage2)"]
        # No -e: a failing tile must not end the loop (run_final_tile.sh records it and exits 0).
        lane_counts = sorted({lanes[t] for t in tids}, reverse=True)
        if lane_counts == [1]:
            (chain.local_dir / f"tiles_{j:03d}.txt").write_text("\n".join(tids) + "\n", newline="\n")
            body += _tile_loop(f"{lout}/tiles_{j:03d}.txt", run)
            lane_counts = []
        for n in lane_counts:
            group = {t: est[t] for t in tids if lanes[t] == n}
            share = f"GFM_CPUS={cpus // n} GFM_MEM_MB={memory // n // 2 ** 20} SFINCS_THREADS={cpus // n} "
            body.append(f"# {len(group)} tile(s), {n} at once on {cpus // n} core(s) and "
                        f"{memory / n / 2 ** 30:.1f} GB each")
            for k, lane in enumerate(lpt_pack(group, min(n, len(group)))):
                name = f"tiles_{j:03d}_x{n}_{k}.txt"
                (chain.local_dir / name).write_text("\n".join(lane) + "\n", newline="\n")
                if n == 1:
                    body += _tile_loop(f"{lout}/{name}", run)
                    continue
                body += ["(", *("  " + line for line in _tile_loop(f"{lout}/{name}", run, share)),
                         f") > {lout}/logs/final_{j:03d}_x{n}_{k}_${{SLURM_JOB_ID}}.out 2>&1 &"]
            if n > 1:
                body.append("wait")
        chain.add(f"cal_final_{j:03d}", "sfincs_tile", body, filename=f"final_{j:03d}.sbatch",
                  resources={"time": _slurm_hours(hours)}, errexit=False, env="sfincs", exports=exports)
    if args.post:
        _add_post_job(chain, linux_config, args.base_dir_name, chain.names(), n_shards=args.post_shards)
    submit = chain.write_submit("submit_all.sh")
    loads.sort()
    print(f"{len(est)} tile(s) to run ({n_done} already done) over {len(loads)} job(s)")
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
    lout = f"{linux_config['paths']['root']}/{args.base_dir_name}/{JOBS_DIR}/stage2"
    chain = _chain(linux_config, base / JOBS_DIR / "stage2", lout)
    _add_post_job(chain, linux_config, args.base_dir_name, [], n_shards=args.post_shards, rescore=args.rescore)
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
            rasters = sorted(out.glob(f"eikonal_*_waterdepth_{RETURN_PERIOD}_{WATERLEVEL_NAME}.tif"))
            counts["rasters"] += len(rasters)
            doomed += rasters + [out / f for f in TILE_RESULTS]
            runs_path = out / RUNS_NAME
            if runs_path.exists() and not dry_run:
                runs = json.loads(runs_path.read_text())
                runs_path.write_text(json.dumps({k: r for k, r in runs.items()
                                                 if not r["variant"].startswith("eikonal")}, indent=1))
        if reset_runs and out.is_dir():
            rasters = sorted(out.glob("*_waterdepth_RP100_SLR_0*.tif"))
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
    root, figures = read_root(config_path), read_figures_root(config_path) / "sfincs_runs"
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
    """Rerun part of a finished calibration in place: reset tiles, then write (and submit) stage 2.

    The rerun takes its settings (solver caps, rates) from `--config` as it stands now and its sweep
    grid from the flags (default: the full grids): it rewrites the calibration's resolved_config.yml. Guards: tile_ids.txt exists; the checkout has the code
    the part needs.
    `--archive` keeps the base dir's results first; `--dry-run` only reports what
    would be archived and reset.
    """
    root = read_root(Path(args.config))
    base = root / args.base_dir_name
    if not (base / "tile_ids.txt").exists():
        raise SystemExit(f"no {base / 'tile_ids.txt'}")
    eikonal_py = _HERE.parent / "src" / "eikonal.py"
    if args.part == "eikonal" and "def solve_eikonal(" not in eikonal_py.read_text(encoding="utf-8"):
        raise SystemExit(f"{eikonal_py} has no solve_eikonal - sync the code first")
    if args.part in ("models", "eikonal"):
        if "def calibration_runs" not in (_HERE / "run_calibration_models.py").read_text(encoding="utf-8"):
            raise SystemExit(f"{_HERE / 'run_calibration_models.py'} has no calibration_runs - sync the code first")
    else:
        if not (_HERE / "connected_forcing.py").exists():
            raise SystemExit(f"{_HERE / 'connected_forcing.py'} missing - sync the code first")
        if "--coast-offset-cells" not in (_HERE / "run_final_tile.sh").read_text(encoding="utf-8"):
            raise SystemExit(f"{_HERE / 'run_final_tile.sh'} has no coast boundary - sync the code first")

    if args.archive:
        for line in archive_results(Path(args.config), [args.base_dir_name], args.archive, args.dry_run):
            print(("dry run: would archive " if args.dry_run else "archived ") + line)
    counts = reset_tiles(base, args.part, args.reset_runs, args.dry_run)
    if not args.dry_run:
        _write_resolved_config(Path(args.config), base, args.profile_set, _sweep_from_args(args))
    what = f"{counts['tiles']} tile(s)"
    if args.reset_runs or args.part == "eikonal":
        what += f", {counts['rasters']} model raster(s)"
    if args.dry_run:
        print(f"dry run: would reset {what} ({counts['missing']} listed without a tile directory)")
        return None
    print(f"reset {what} ({counts['missing']} listed without a tile directory)")

    # Job files of an earlier, larger run would otherwise stay next to the new ones.
    jobs = base / JOBS_DIR / "stage2"
    for pattern in ("final_*.sbatch", "tiles_*.txt"):
        for p in jobs.glob(pattern):
            p.unlink()
    stage2 = argparse.Namespace(**vars(args))
    if args.part == "models":
        # SFINCS outputs exist, so run_final_tile.sh skips SFINCS: estimate only the model runs.
        stage2.sfincs_min_per_mcell, stage2.overhead_min = 0.0, 5.0
    elif args.part == "eikonal":
        stage2.sfincs_min_per_mcell = 0.0
        stage2.overhead_min, stage2.eikonal_min_per_mcell = EIKONAL_RERUN_OVERHEAD_MIN, EIKONAL_RERUN_MIN_PER_MCELL
    elif not args.reset_runs:
        # Eikonal rasters exist, so the sweep is skipped: its time estimate is ~0.
        stage2.eikonal_min_per_mcell = 1.0
    submit = cmd_stage2(stage2)
    print(f"progress: python sfincs_tiles/check_calibration_progress.py --config {stage2.config} "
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
        raise SystemExit(f"no {path}: write the calibration's jobs first (stage1 or rerun)")
    resolved = yaml.safe_load(path.read_text(encoding="utf-8"))
    old = sweep_grid(resolved)
    new = _sweep_from_args(args, old)
    resolved[SWEEP_CONFIG_KEY] = new.as_config()
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(yaml.safe_dump(resolved), encoding="utf-8", newline="\n")
    tmp.replace(path)
    print(f"{path}\n  was: {old.describe()}\n  now: {new.describe()}")


COMMANDS = {"stage1": cmd_stage1, "stage2": cmd_stage2, "post": cmd_post, "rerun": cmd_rerun,
            "sweep": cmd_sweep}


def _add_sweep_arguments(parser: argparse.ArgumentParser, default: str) -> None:
    parser.add_argument("--uniform-rates-m-per-km", type=float, nargs="+", default=None, metavar="RATE",
                        help=f"uniform attenuation rates (m/km) to run and score ({default})")
    parser.add_argument("--friction-scale-factors", type=float, nargs="+", default=None, metavar="FSF",
                        help=f"land-cover friction scale factors to run and score ({default})")


def add_arguments(parser: argparse.ArgumentParser, command: str) -> None:
    """Add the options of `command` (stage1, stage2, post, rerun, sweep) to `parser`."""
    from hpc_common import add_profile_set_argument

    parser.add_argument("--base-dir-name", default=BASE_DIR_NAME)
    if command == "sweep":
        _add_sweep_arguments(parser, "default: keep the calibration's current list")
        return
    parser.add_argument("--submit", action="store_true", help="run the written submit script")
    parser.add_argument("--boundary-mode", choices=["coast", "line"], default="coast",
                        help="SFINCS boundary: coast = 3 cells seaward of the eikonal coastline, no station "
                             "line needed; line = along the station boundary line")
    add_profile_set_argument(parser)
    if command == "stage1":
        parser.add_argument("--n-jobs", type=int, default=10)
        parser.add_argument("--stage2-jobs", type=int, default=20, help="forwarded to the bridge's stage2 call")
        parser.add_argument("--n-tiles", type=int, default=1500)
        parser.add_argument("--stage1-hours", type=int, default=24)
        _add_sweep_arguments(parser, "default: the full grid, calibration_paths")
        return
    parser.add_argument("--post-shards", type=int, default=POST_SHARDS,
                        help="post jobs splitting the tile drivers (each a sfincs_post job)")
    if command == "post":
        parser.add_argument("--rescore", action="store_true",
                            help="first rewrite every tile's raw calibration result from its rasters (new metrics)")
        return
    parser.add_argument("--n-jobs", type=int, default=20)
    parser.add_argument("--overhead-min", type=float, default=35.0)  # inputs, model build + subgrid, postprocessing
    parser.add_argument("--sfincs-min-per-mcell", type=float, default=29.0)  # 12.5 (p90 over 550 runs of 70 h, 4 threads) x 2.3 (144 h)
    parser.add_argument("--eikonal-min-per-mcell", type=float, default=10.0,
                        help="10 eikonal solves, per million active SFINCS cells (rough); scaled by run_load")
    parser.add_argument("--time-margin", type=float, default=1.5)
    parser.add_argument("--max-lanes", type=int, default=None,
                        help="tiles a job runs at once, each on cores/N (SFINCS threads too) and memory/N, as far "
                             "as the tile's subgrid fits (default: the job's cores)")
    parser.add_argument("--no-post", dest="post", action="store_false",
                        help="no post job (variant selection, analyses) after the jobs")
    if command == "rerun":
        parser.add_argument("--part", choices=["models", "eikonal", "sfincs"], required=True)
        parser.add_argument("--reset-runs", action="store_true",
                            help="also delete every flood-model raster and result")
        parser.add_argument("--archive", default=None, metavar="SUFFIX",
                            help="first copy the base dir's result tables to <dir>_SUFFIX and move its "
                                 "figure folder likewise")
        parser.add_argument("--dry-run", action="store_true", help="only report what would be archived and reset")
        _add_sweep_arguments(parser, "default: the full grid, calibration_paths")


def run(command: str, args: argparse.Namespace) -> str | None:
    """Run `command` with parsed `args`; return the written submit script's Linux path, if any."""
    return COMMANDS[command](args)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in COMMANDS:
        p = sub.add_parser(command)
        p.add_argument("--config", default=str(DEFAULT_CONFIG))
        add_arguments(p, command)
    args = parser.parse_args(argv)
    submit = run(args.command, args)
    if submit and not args.submit:
        print(f"Submit on the cluster with: bash {submit}")


if __name__ == "__main__":
    main()
