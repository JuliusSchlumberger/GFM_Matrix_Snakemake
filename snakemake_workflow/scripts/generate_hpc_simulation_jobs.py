"""Write the simulation-wave jobs from the tile grid; entry point `generate()`.

A hop_distance>=1 tile is seeded from a lower-hop neighbour's output for the same scenario, so
wave N+1 (afterany) waits until every wave-N job has ended. Waves 0 and 1 are spread over
batches; every tile of hop >= 2 (MERGED_HOP) goes into one job, which runs the hops in order
(run_simulation_batch.py's fourth column). Within a wave, whole tiles are packed by size
(tile grid `approx_cells_M`, largest first) over hpc.n_nodes batches, or over the matching
hpc.wave_tiers entry. A scenario's hpc.wave_packing instead sizes every wave from its own solve
count: ceil(solves x solve_minutes / (cpus_per_task x target_hours x 60)) jobs of site profile
`profile`, at most one per tile. Each batch runs its tiles via run_simulation_batch.py,
cpus_per_task at a time. After the last wave, one job checks that every waterdepth exists (else it
fails: rerun with --resume), then generates and submits the postprocessing chain. Does not check
that preprocessing is complete: the preprocess chain's dispatch job does that before calling this.

--resume batches only the (tile, RP, SLR) items without a current output into resume_wave*.sbatch:
missing, or for a hop>=1 tile older than one of its lower-hop neighbours' outputs. Cancel the
original dispatch's still-running jobs first: in-flight work counts as missing.

Usage:
    python generate_hpc_simulation_jobs.py [--config path/to/config.yml] [--resume] [--profile-set P.F=V]
    bash <printed submit script>
"""

import argparse
import csv
import math
import os
import sys
from pathlib import Path

import geopandas as gpd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from config_utils import atomic_write, load_config, load_hpc_config, merged_waterlevel_names, retry_transient_io  # noqa: E402
from hpc_common import (  # noqa: E402
    JobChain, add_profile_set_argument, apply_profile_sets, lpt_pack, resolve_profile, tile_grid_override_lines,
)
from tiles import lower_hop_neighbours  # noqa: E402

# Every tile of this hop and above runs in one job, hop by hop.
MERGED_HOP = 2


def _resolve_wave_tier(hop: int, wave_tiers: list[dict]) -> dict:
    """Return the first hpc.wave_tiers entry whose `hops` contains `hop`; `hops: null` matches all."""
    for tier in wave_tiers:
        hops = tier.get("hops")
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


def _fresh_batches(hpc_waves: dict[int, list[str]], hpc_cfg: dict, return_periods: list[str],
                   waterlevel_names: list[str], cost: dict[str, float],
                   hop_of: dict[str, int]) -> list[tuple[int, str, list[tuple[str, str, str, int]]]]:
    """Whole tiles per batch, packed by size; a tile's full RP x SLR set stays on one node."""
    batches = []
    for wave in sorted(hpc_waves):
        tiles = hpc_waves[wave]
        n = _batch_count(wave, len(tiles) * len(return_periods) * len(waterlevel_names), len(tiles), hpc_cfg)
        for i, batch_tiles in enumerate(_pack_tiles({t: cost[t] for t in tiles}, n)):
            # Tile by tile: run_simulation_batch.py solves each tile's scenarios in one process.
            items = [(t, rp, slr, hop_of[t]) for t in batch_tiles for rp in return_periods for slr in waterlevel_names]
            batches.append((wave, f"{i:03d}", items))
    return batches


def _result_mtimes(results_dir: Path) -> dict[str, float]:
    # Scenario name -> mtime of each waterdepth_<scenario>.tif, from one directory listing.
    if not results_dir.is_dir():
        return {}
    with os.scandir(results_dir) as entries:
        return {e.name[len("waterdepth_"):-len(".tif")]: e.stat().st_mtime for e in entries
                if e.name.startswith("waterdepth_") and e.name.endswith(".tif")}


def _resume_batches(hpc_waves: dict[int, list[str]], hpc_cfg: dict, model_outputs: Path,
                    return_periods: list[str], waterlevel_names: list[str], cost: dict[str, float],
                    hop_of: dict[str, int], neighbours: dict[int, list]) -> list:
    """Only the items without a current output, re-packed per wave over the full node budget.

    A hop>=1 output older than one of its lower-hop neighbours' outputs of the same scenario
    was seeded from an outdated result: it is solved again (run_eikonal_cli.py does not skip it).
    """
    scenarios = [f"{rp}_{slr}" for rp in return_periods for slr in waterlevel_names]
    mtimes: dict[str, dict[str, float]] = {}

    def result_mtimes(tid: str) -> dict[str, float]:
        if tid not in mtimes:
            mtimes[tid] = _result_mtimes(model_outputs / tid / "results")
        return mtimes[tid]

    batches = []
    n_done = n_total = 0
    for wave in sorted(hpc_waves):
        by_tile: dict[str, list] = {}
        for tid in hpc_waves[wave]:
            own = result_mtimes(tid)
            seeds = [result_mtimes(str(int(n))) for n in neighbours.get(int(tid), [])]
            for scenario in scenarios:
                n_total += 1
                if scenario in own and all(s.get(scenario, -math.inf) <= own[scenario] for s in seeds):
                    n_done += 1
                    continue
                rp, slr = scenario.split("_", 1)
                by_tile.setdefault(tid, []).append((tid, rp, slr, hop_of[tid]))
        if not by_tile:
            continue
        n = _batch_count(wave, sum(len(v) for v in by_tile.values()), len(by_tile), hpc_cfg)
        weights = {t: cost[t] * len(v) for t, v in by_tile.items()}
        batches += [(wave, f"{i:03d}", [item for t in bucket for item in by_tile[t]])
                    for i, bucket in enumerate(_pack_tiles(weights, n))]
    print(f"{n_done}/{n_total} scenario-jobs already done, {n_total - n_done} remaining.")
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
    tile_gdf = retry_transient_io(gpd.read_file, local_config["tile_grid"]["path"])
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
                                  return_periods, waterlevel_names, cost, hop_of, lower_hop_neighbours(tile_gdf))
        prefix, submit_name = "resume_", "submit_resume_waves.sh"
    else:
        batches = _fresh_batches(hpc_waves, hpc_cfg, return_periods, waterlevel_names, cost, hop_of)
        prefix, submit_name = "", "submit_waves.sh"

    chain = JobChain(hpc_cfg, local_jobs_dir, linux_jobs_dir)
    prev_wave: list[str] = []
    this_wave: list[str] = []
    current = None
    for wave, batch_id, items in batches:
        if wave != current:
            prev_wave = this_wave or prev_wave
            this_wave, current = [], wave
        name = f"{prefix}wave{wave}_batch_{batch_id}"
        with open(local_jobs_dir / f"{name}_triples.csv", "w", encoding="utf-8", newline="\n") as f:
            csv.writer(f).writerows(items)
        _, profile, resources = _wave_batches(wave, len(items), 1, hpc_cfg)
        body = [
            f'FAIL_LOG="{linux_jobs_dir}/logs/{name}_failures.txt"',
            ': > "$FAIL_LOG"',
            f'stage_configfile_locally "{linux_resolved_config}" LOCAL_CONFIGFILE || exit 1',
            f'stage_tile_grid_locally "{linux_config["tile_grid"]["path"]}" LOCAL_TILE_GRID || exit 1',
            *tile_grid_override_lines(),
            "",
            f'"$GFM_PY" "{code_root}/snakemake_workflow/scripts/run_simulation_batch.py" \\',
            f'  --triples-file "{linux_jobs_dir}/{name}_triples.csv" \\',
            '  --config "$LOCAL_CONFIGFILE" \\',
            f'  --timeout-min {hpc_cfg["solve_timeout_min"]} \\',
            '  --fail-log "$FAIL_LOG"',
        ]
        # Not -e: one failed (tile, rp, slr) must not abort the rest of this node's batch, so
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
        # The staged config is what the postprocess generator embeds, so tile_grid.path is not staged.
        f'stage_configfile_locally "{linux_resolved_config}" LOCAL_CONFIGFILE || exit 1',
        # The waves end afterany: a failed solve must stop the chain here, not be merged as a gap.
        'echo "=== Checking waterdepth outputs ==="',
        '"$GFM_PY" hpc/gfm_hpc.py check-run --waterdepths --config "$LOCAL_CONFIGFILE" || exit 1',
        'echo "=== Generating postprocessing + exposure dispatch ==="',
        '"$GFM_PY" hpc/gfm_hpc.py run postprocess --config "$LOCAL_CONFIGFILE"',
        'echo "=== Submitting postprocessing + exposure ==="',
        f'bash "{linux_jobs_dir}/submit_postprocess_and_exposure.sh"',
    ], after=chain.names(), helpers=("stage_config",))

    submit = chain.write_submit(submit_name)
    print(f"{len(batches)} wave job(s) + postprocess dispatch -> {local_jobs_dir}")
    if resume:
        print("Cancel the original dispatch's still-running wave jobs first (docs/hpc.md).")
    return submit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config" / "config.yml"))
    parser.add_argument("--resume", action="store_true", help="batch only the missing (tile, RP, SLR) items")
    add_profile_set_argument(parser)
    args = parser.parse_args()
    submit = generate(args.config, resume=args.resume, profile_sets=args.profile_set)
    print(f"Submit on the cluster with: bash {submit}")


if __name__ == "__main__":
    main()
