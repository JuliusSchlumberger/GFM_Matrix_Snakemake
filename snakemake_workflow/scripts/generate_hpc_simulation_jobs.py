"""Write the simulation-wave jobs from the tile grid; entry point `generate()`.

A tile event runs in two stages: its first solve (from the coast at hop 0, else from its lower-hop
partners' final depths), then its update from its same-hop partners' first solves, which writes its
final depth. Every first solve of a hop must end before any of its updates starts, and every update
before the next hop's first solves. Hops 0 and 1 are spread over several jobs, so each of their
stages is a wave of its own, waiting (afterany) until every job of the wave before it has ended:
wave0_batch_<id>_solve, wave0_batch_<id>_update, wave1_batch_<id>_solve, wave1_batch_<id>_update.
Every tile of hop >= 2 (MERGED_HOP) goes into one job, wave2_batch_000, which runs the hops in
order and both stages of each (run_simulation_batch.py). Within a wave, whole tiles are packed by
size (tile grid `approx_cells_M`, largest first) over hpc.n_nodes batches, or over the
hpc.wave_tiers entry of the hop, the same for both stages. A scenario's hpc.wave_packing instead
sizes every wave from its own solve count: ceil(solves x solve_minutes / (cpus_per_task x
target_hours x 60)) jobs of site profile `profile`, at most one per tile. Each batch runs its tiles
via run_simulation_batch.py, cpus_per_task at a time. After the last wave, one job checks that
every final depth exists (else it fails: rerun with --resume), then generates and submits the
postprocessing chain. Does not check that preprocessing is complete: the preprocess chain's
dispatch job does that before calling this.

`resume` batches into resume_wave*.sbatch only the (tile, event, SLR, stage) items to run again:
those whose output is not current as TileScenarioRunner.output_current judges it, and those that
take an output the resume writes again. Cancel the original dispatch's still-running jobs first:
in-flight work counts as missing.
"""

import csv
import math
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from config_utils import atomic_write, load_config, load_hpc_config, merged_waterlevel_names, retry_transient_io  # noqa: E402
from hpc_common import (  # noqa: E402
    JobChain, apply_profile_sets, lpt_pack, resolve_profile,
)
from output_paths import STATIC_EVENT, tile_event_output  # noqa: E402
from run_eikonal_cli import STAGES  # noqa: E402
from tiles import hop_partners, load_tile_grid  # noqa: E402

# Every tile of this hop and above runs in one job, hop by hop.
MERGED_HOP = 2


def _resolve_wave_tier(hop: int, wave_tiers: list[dict]) -> dict:
    """Return the first hpc.wave_tiers entry whose `hops` contains `hop`; `hops: null` matches all."""
    for tier in wave_tiers:
        hops = tier["hops"]
        if hops is None or hop in hops:
            return tier
    raise ValueError(f"no hpc.wave_tiers entry matches hop_distance={hop} - add a catch-all 'hops: null' tier")


def packed_batch_count(n_items: int, n_tiles: int, packing: dict, cpus_per_task: int) -> int:
    """Return how many jobs a wave of `n_items` solves over `n_tiles` tiles gets under hpc.wave_packing."""
    hours = n_items * float(packing["solve_minutes"]) / 60.0
    n = math.ceil(hours / (cpus_per_task * float(packing["target_hours"])))
    return max(1, min(n, n_tiles))


def _wave_batches(wave: int, n_items: int, n_tiles: int, hpc_cfg: dict) -> tuple[int | None, str, dict | None]:
    """Return (batches, job profile, resources) of a wave; batches None means one per tile."""
    packing = hpc_cfg["wave_packing"]
    if packing:
        profile = packing["profile"]
        if profile not in hpc_cfg["profiles"]:
            raise ValueError(f"hpc.wave_packing.profile {profile!r} is not in hpc.profiles (config_hpc.yml)")
        cpus = int(resolve_profile(hpc_cfg, profile)["cpus_per_task"])
        return packed_batch_count(n_items, n_tiles, packing, cpus), profile, None
    if hpc_cfg["wave_tiers"]:
        tier = _resolve_wave_tier(wave, hpc_cfg["wave_tiers"])
        return tier["n_nodes"], "simulate", {k: tier[k] for k in ("partition", "cpus_per_task", "mem", "time")}
    return hpc_cfg["n_nodes"], "simulate", None


def _batch_count(wave: int, n_items: int, n_tiles: int, hpc_cfg: dict) -> int:
    n, _, _ = _wave_batches(wave, n_items, n_tiles, hpc_cfg)
    if wave >= MERGED_HOP:
        return 1
    return n_tiles if n is None else n


def _pack_tiles(weights: dict[str, float], n: int) -> list[list[str]]:
    # Whole tiles, largest first within each batch (lpt_pack hands them out by descending weight).
    return [bucket for bucket in lpt_pack(weights, n) if bucket]


def _job_waves(waves) -> list[tuple[int, tuple[str, ...]]]:
    """Return (hop wave, stages its jobs run) in run order: one wave per stage below MERGED_HOP."""
    return [(wave, stages) for wave in sorted(waves)
            for stages in ([(stage,) for stage in STAGES] if wave < MERGED_HOP else [STAGES])]


def _fresh_batches(hpc_waves: dict[int, list[str]], hpc_cfg: dict, return_periods: list[str],
                   waterlevel_names: list[str], cost: dict[str, float],
                   hop_of: dict[str, int]) -> list[tuple[int, tuple[str, ...], str, list[tuple]]]:
    """Whole tiles per batch, packed by size; a tile's full event set of a stage stays on one node."""
    batches = []
    for wave, stages in _job_waves(hpc_waves):
        tiles = hpc_waves[wave]
        n = _batch_count(wave, len(tiles) * len(return_periods) * len(waterlevel_names), len(tiles), hpc_cfg)
        for i, batch_tiles in enumerate(_pack_tiles({t: cost[t] for t in tiles}, n)):
            # Tile by tile: run_simulation_batch.py runs each tile's events of a stage in one process.
            items = [(t, event, slr, hop_of[t], stage) for stage in stages for t in batch_tiles
                     for event in (*return_periods, STATIC_EVENT) for slr in waterlevel_names]
            batches.append((wave, stages, f"{i:03d}", items))
    return batches


def _result_mtimes(results_dir: Path, events_by_name: dict[str, str]) -> dict[str, float]:
    # Event ("RP100_SLR_0", "static_SLR_0") -> mtime of its output, from one directory listing.
    if not results_dir.is_dir():
        return {}
    with os.scandir(results_dir) as entries:
        return {events_by_name[e.name]: e.stat().st_mtime for e in entries if e.name in events_by_name}


def _resume_batches(hpc_waves: dict[int, list[str]], hpc_cfg: dict, model_outputs: Path,
                    return_periods: list[str], waterlevel_names: list[str], cost: dict[str, float],
                    hop_of: dict[str, int], partners: tuple[dict[int, list[int]], dict[int, list[int]]]) -> list:
    """Only the items to run again, re-packed per wave over the full node budget.

    A first solve (results/solve/) is current when present and not older than its lower-hop
    partners' final depths, a final depth (results/) when present and not older than its own first
    solve and its same-hop partners' (`partners`: tiles.hop_partners); the files are listed, not
    opened. An item that takes an output this resume writes again runs again too, so one resume
    leaves every output current.
    """
    events = [(event, slr) for event in (*return_periods, STATIC_EVENT) for slr in waterlevel_names]
    scenarios = [f"{event}_{slr}" for event, slr in events]
    events_by_name = {tile_event_output("", "0", event, slr).name: f"{event}_{slr}" for event, slr in events}
    lower, same = partners
    mtimes: dict[tuple[str, str], dict[str, float]] = {}

    def stage_mtimes(tid: str, stage: str) -> dict[str, float]:
        if (tid, stage) not in mtimes:
            results = model_outputs / tid / "results"
            mtimes[(tid, stage)] = _result_mtimes(results / "solve" if stage == "solve" else results, events_by_name)
        return mtimes[(tid, stage)]

    rerun: set[tuple[str, str, str]] = set()
    to_run: dict[tuple[int, str], dict[str, list]] = {}
    n_current = dict.fromkeys(STAGES, 0)
    # Hop by hop, first solves before updates: every source of an item is decided before the item.
    for hop in sorted(set(hop_of.values())):
        hop_tiles = [t for wave in sorted(hpc_waves) for t in hpc_waves[wave] if hop_of[t] == hop]
        for stage in STAGES:
            for tid in hop_tiles:
                if stage == "solve":
                    sources = [(str(p), "update") for p in lower[int(tid)]]
                else:
                    sources = [(tid, "solve"), *((str(p), "solve") for p in same[int(tid)])]
                own = stage_mtimes(tid, stage)
                for scenario in scenarios:
                    if scenario in own and not any(
                            (src, src_stage, scenario) in rerun
                            or stage_mtimes(src, src_stage).get(scenario, -math.inf) > own[scenario]
                            for src, src_stage in sources):
                        n_current[stage] += 1
                        continue
                    rerun.add((tid, stage, scenario))
                    event, slr = scenario.split("_", 1)
                    to_run.setdefault((min(hop, MERGED_HOP), stage), {}).setdefault(tid, []).append(
                        (tid, event, slr, hop, stage))

    batches = []
    for wave, stages in _job_waves(hpc_waves):
        per_stage = [to_run.get((wave, stage), {}) for stage in stages]
        weights: dict[str, float] = {}
        for by_tile in per_stage:
            for tid, items in by_tile.items():
                weights[tid] = weights.get(tid, 0.0) + cost[tid] * len(items)
        if not weights:
            continue
        n = _batch_count(wave, sum(len(v) for by_tile in per_stage for v in by_tile.values()), len(weights), hpc_cfg)
        batches += [(wave, stages, f"{i:03d}", [item for by_tile in per_stage for t in bucket
                                                for item in by_tile.get(t, [])])
                    for i, bucket in enumerate(_pack_tiles(weights, n))]
    n_per_stage = len(hop_of) * len(scenarios)
    print(f"{n_current['solve']}/{n_per_stage} first solves and {n_current['update']}/{n_per_stage} final depths "
          f"current, {len(rerun)} item(s) to run.")
    return batches


def generate(config_path: str | Path, *, resume: bool = False, profile_sets: list[str] | None = None) -> str:
    """Write the wave jobs, resolved_config.yml and the submit script; return its Linux path."""
    config_path = Path(config_path)
    local_config = load_config(config_path)
    linux_config = load_hpc_config(config_path)
    hpc_cfg = apply_profile_sets(linux_config["hpc"], profile_sets)

    local_jobs_dir = Path(local_config["hpc"]["jobs_dir"])
    linux_jobs_dir = hpc_cfg["jobs_dir"]
    code_root = linux_config["paths"]["code_root"]
    linux_resolved_config = f"{linux_jobs_dir}/resolved_config.yml"
    retry_transient_io((local_jobs_dir / "logs").mkdir, parents=True, exist_ok=True)
    # atomic_write: a compute node reading this over the shared mount right after a
    # non-atomic write can see a partial file (UnicodeDecodeError).
    atomic_write(local_jobs_dir / "resolved_config.yml", lambda f: yaml.safe_dump(linux_config, f),
                 encoding="utf-8", newline="")

    # Local view: linux_config's path is only for embedding in job scripts.
    tile_gdf = load_tile_grid(local_config["tile_grid"]["path"])
    hop_of = {str(int(tid)): int(hop) for tid, hop in zip(tile_gdf["tile_id"], tile_gdf["hop_distance"])}
    sizes = tile_gdf["approx_cells_M"] if "approx_cells_M" in tile_gdf.columns else [1.0] * len(tile_gdf)
    cost = {str(int(tid)): float(size) for tid, size in zip(tile_gdf["tile_id"], sizes)}
    hpc_waves: dict[int, list[str]] = {}
    for tid, hop in hop_of.items():
        hpc_waves.setdefault(min(hop, MERGED_HOP), []).append(tid)
    return_periods = [f"RP{rp}" for rp in local_config["boundary_conditions"]["return_periods"]]
    waterlevel_names = merged_waterlevel_names(local_config["boundary_conditions"], local_config["adaptation"])

    if resume:
        batches = _resume_batches(hpc_waves, hpc_cfg, Path(local_config["simulation"]["model_outputs"]),
                                  return_periods, waterlevel_names, cost, hop_of, hop_partners(tile_gdf))
        prefix, submit_name = "resume_", "submit_resume_waves.sh"
    else:
        batches = _fresh_batches(hpc_waves, hpc_cfg, return_periods, waterlevel_names, cost, hop_of)
        prefix, submit_name = "", "submit_waves.sh"

    chain = JobChain(hpc_cfg, local_jobs_dir, linux_jobs_dir)
    prev_wave: list[str] = []
    this_wave: list[str] = []
    current = None
    for wave, stages, batch_id, items in batches:
        if (wave, stages) != current:
            prev_wave = this_wave or prev_wave
            this_wave, current = [], (wave, stages)
        # A job of one stage is named after it; the MERGED_HOP job runs both.
        name = f"{prefix}wave{wave}_batch_{batch_id}" + (f"_{stages[0]}" if len(stages) == 1 else "")
        with open(local_jobs_dir / f"{name}_triples.csv", "w", encoding="utf-8", newline="\n") as f:
            csv.writer(f).writerows(items)
        _, profile, resources = _wave_batches(wave, len(items), 1, hpc_cfg)
        body = [
            f'FAIL_LOG="{linux_jobs_dir}/logs/{name}_failures.txt"',
            ': > "$FAIL_LOG"',
            f'stage_configfile_locally "{linux_resolved_config}" LOCAL_CONFIGFILE || exit 1',
            f'stage_tile_grid_locally "{linux_config["tile_grid"]["path"]}" || exit 1',
            "",
            f'"$GFM_PY" "{code_root}/snakemake_workflow/scripts/run_simulation_batch.py" \\',
            f'  --triples-file "{linux_jobs_dir}/{name}_triples.csv" \\',
            '  --config "$LOCAL_CONFIGFILE" \\',
            f'  --timeout-min {hpc_cfg["solve_timeout_min"]} \\',
            '  --fail-log "$FAIL_LOG"',
        ]
        # Not -e: one failed (tile, event, SLR, stage) must not abort the rest of this node's batch, so
        # each setup step exits explicitly on failure instead.
        chain.add(name, profile, body, after=prev_wave, resources=resources, errexit=False,
                  helpers=("stage_config", "stage_tile_grid"))
        this_wave.append(name)
        print(f"  {name}: {len(items)} item(s), {chain.jobs[-1]['cpus_per_task']}-way concurrent")

    # The postprocessing chain is generated once every wave has ended; its generator must get this
    # dispatch's config, or a scenario run would postprocess production's outputs.
    bridge = "gfm_generate_postprocess_and_dispatch"
    chain.add(bridge, "dispatch", [
        f'cd "{code_root}"',
        # The staged config is what the postprocess generator embeds; the tile grid copy is named by
        # environment variables only, so the config keeps the shared tile_grid.path.
        f'stage_configfile_locally "{linux_resolved_config}" LOCAL_CONFIGFILE || exit 1',
        f'stage_tile_grid_locally "{linux_config["tile_grid"]["path"]}" || exit 1',
        # The waves end afterany: a failed solve or update must stop the chain here, not be merged as a gap.
        'echo "=== Checking waterdepth outputs ==="',
        '"$GFM_PY" hpc/gfm_hpc.py check-run --waterdepths --config "$LOCAL_CONFIGFILE" || exit 1',
        'echo "=== Generating postprocessing + exposure dispatch ==="',
        '"$GFM_PY" hpc/gfm_hpc.py run postprocess --config "$LOCAL_CONFIGFILE"',
        'echo "=== Submitting postprocessing + exposure ==="',
        # sbatch exports the environment: the submitted jobs must not point at this node's copy.
        'unset GFM_TILE_GRID_SOURCE GFM_TILE_GRID_COPY',
        f'bash "{linux_jobs_dir}/submit_postprocess_and_exposure.sh"',
    ], after=chain.names(), helpers=("stage_config", "stage_tile_grid"))

    submit = chain.write_submit(submit_name)
    print(f"{len(batches)} wave job(s) + postprocess dispatch -> {local_jobs_dir}")
    if resume:
        print("Cancel the original dispatch's still-running wave jobs first (docs/hpc.md).")
    return submit
