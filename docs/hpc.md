# Running on a SLURM cluster

The full grid runs as generated sbatch scripts: preprocessing batches, simulation waves, postprocessing and exposure analysis.
The solver is pure Python (Numba), so any number of tiles can run concurrently across nodes.
Every job chain is written and submitted through one front door, `hpc/gfm_hpc.py`, run on the cluster login node with the `gfm` env's python.

## Site setup

Create the `gfm` env (and, for the SFINCS calibration, `hydromt-sfincs-dev`) on the cluster from `environment.yml` / `environment_sfincs.yml` ([install.md](install.md)).
No rule uses a Snakemake `conda:` directive, so the envs play no part in Snakemake's rerun decisions.

Copy the one site file to its gitignored name and replace the example's values with your cluster's:

```
cp snakemake_workflow/config/config_hpc.example.yml snakemake_workflow/config/config_hpc.yml
```

`config_hpc.yml` holds only overrides of `config.yml`:

| Key | Value |
|---|---|
| `paths.root` | the cluster mount of `<data_root>` |
| `paths.code_root` | absolute path of the cluster checkout (`<code_root>`), no `~` |
| `hpc.python.gfm`, `hpc.python.sfincs` | absolute interpreters of the `gfm` and `hydromt-sfincs-dev` envs |
| `hpc.account` | `#SBATCH --account` of every job; `""` omits it |
| `hpc.container.cmd`, `hpc.container.sfincs_image` | SFINCS runs as `<cmd> exec -B <dir>:/mnt/data <image> sfincs` |
| `hpc.state_root` | harness plan state (`<hpc.state_root>/<plan name>`) and the HPC-view configs `gfm_hpc.py config --hpc` writes |
| `hpc.job_env` | shell lines every job runs after the interpreter exports |
| `hpc.profiles.<name>` | job resources (`partition`, `time`, `mem`, `cpus_per_task`, `account`), see [Resource profiles](#resource-profiles) |
| `hpc.wave_tiers` | optional per-hop resources of the simulation waves |
| `hpc.profiles.simulate_packed` | resources of the simulation jobs of a scenario with `hpc.wave_packing` |

No job activates an env: each starts with

```
export GFM_PY="<hpc.python.gfm>"
export SFINCS_PY="<hpc.python.sfincs>"
export PATH="<bin dir of the job's main env>:$PATH"
<hpc.job_env lines>
export PROJ_DATA=... GDAL_DATA=...   # the job's main env's share/proj and share/gdal
```

then turns `$GFM_PY` and `$SFINCS_PY` into wrappers that set `PROJ_DATA` and `GDAL_DATA` to their own
env's (the two envs ship different PROJ versions; with `PROJ_DATA` unset, fiona and pyogrio print
`proj_create_from_database: Open of <env>/share/proj failed` at import). Jobs call `"$GFM_PY" script.py`,
`"$SFINCS_PY" script.py` and `"$GFM_PY" -m snakemake`; subprocesses use `sys.executable`.

### Config layering on a cluster

Each generator loads its config twice:

- with the sibling `config_local.yml`: the paths as the machine running the generator sees them; the scripts are written there, under `hpc.jobs_dir`;
- with `config_local.yml` and then the sibling `config_hpc.yml`: the paths as the compute nodes see them; these are embedded in the scripts and written, fully expanded, to `<jobs_dir>/resolved_config.yml`, which every job reads (staged to node-local disk first).

So the cluster checkout needs both files in `snakemake_workflow/config/`, with `config_local.yml` holding the same paths as `config_hpc.yml`.
A materialized scenario config sits in the same directory, so `config_hpc.yml` layers over it too.
Run `preparation/run_preparation.py` before the first dispatch; its outputs (VRTs with relative sources, tile grid, water-level NetCDFs) are read from `<data_root>`. `gfm_hpc.py product` reruns two of its steps, the storm-tide product and the boundary conditions, on the cluster.

## The front door

```
python hpc/gfm_hpc.py run preprocess --scenario NAME [--preprocess-only | --fuse] [--submit]
python hpc/gfm_hpc.py run simulate|postprocess|exposure --scenario NAME [--resume] [--submit]
python hpc/gfm_hpc.py run flood-totals --scenario NAME [--submit]
python hpc/gfm_hpc.py product [--build-dir DIR | --skip-existing | --hydrographs-only] [--submit]
python hpc/gfm_hpc.py sfincs run|post|rerun|sweep|rp-characteristics|rp-test [...] [--submit]
python hpc/gfm_hpc.py validate --scenario NAME [--only GROUP ...] [--submit]
python hpc/gfm_hpc.py progress preprocess|simulate|postprocess|sfincs --scenario NAME [--watch SECONDS]
python hpc/gfm_hpc.py failures --scenario NAME [--out <report.csv>]
python hpc/gfm_hpc.py config [NAME | --scenario NAME] [--variant V] [--hpc] [--key dotted.key]
```

`--scenario NAME` means `snakemake_workflow/config/<NAME>_materialized.yml` (`production`: `config.yml`), `--variant V` its flood-model variant `<NAME>__<V>_materialized.yml`; `--config PATH` takes any config file.
A command stops when a materialized file differs from what `materialize_configs.py` writes from the current `config.yml`, `config_local.yml` and override (a variant keeps its calibrated parameter): rerun `materialize_configs.py`.
`config --key` exits non-zero for a null value.
A generator writes its job scripts, a submit script and `<submit script>.jobs.json` (jobs, resources, dependencies) and prints the submit script; `--submit` also runs it.
`product` and `validate` run in place, or with `--submit` as one job.
`product --skip-existing` resumes a failed `product`: it keeps the derived files that run wrote and recomputes the boundary conditions; while both product files are still in place (`product` deletes them first) it rebuilds in full.
`product --hydrographs-only` rebuilds the hydrographs of a complete product (stations, coastline nodes, the hydrograph file) on its levels, which stay, as do the boundary conditions; it fails, replacing nothing, where the caches no longer give the levels' inputs. `hpc/plans/storm_tide_hydrographs.yml` runs it. The new hydrograph file reruns the SFINCS coast forcing and the capped hop-0 eikonal runs.
With `boundary_conditions.storm_tide_source: coastal_rfa`, `product` builds the RFA v2 source on the complete gfm product instead (`preparation/prepare_coastal_rfa.py`, into `boundary_conditions.coastal_rfa.product_dir`; the gfm product stays), then the boundary conditions. `--build-dir` moves only that directory, `--hydrographs-only` rebuilds its hydrographs on its levels, and `--skip-existing` recomputes only the boundary conditions once both of its files are in place (its stage deletes them first), else reruns the stage.
`config --hpc` writes the compute nodes' view to `<hpc.state_root>/configs/` and prints its path, for scripts called directly; `--key` prints one value.

## The pipeline chain

```
python hpc/gfm_hpc.py run preprocess --scenario production --submit
```

runs the whole pipeline as one self-continuing chain:

1. The submit script builds the shared inputs on the login node (geoid offset raster, the GOCO06s absolute geoid when a local DEM source bridges through it, one station cache per return period and SLR level unless `boundary_conditions.stations_cache_prebuilt`), then queues the preprocessing batches: tiles split evenly, in tile-id order, over `hpc.n_nodes` (`hpc.single_preprocess_job`: one). A tile's channels are rooted on its lower partners' lake/river surfaces and on its same-hop partners' first and second surfaces, so with several batches a batch builds its hop-0 tiles' first surfaces (`first/lake_river_surface.tif`) and one more job (afterany on every batch) builds every other surface (`second/lake_river_surface.tif`, `lake_river_surface.tif`), hop by hop.
2. A dispatch job (afterany on every preprocessing job) checks that every batch target exists and stops the chain with the count and the first missing paths otherwise; it then writes and submits the simulation waves.
3. Each tile event is first solved, then updated from its same-hop partners' first solves, and a `hop_distance >= 1` tile's first solve takes its lower-hop partners' final depths ([methods_01](methods_01_tile_processing_and_waterlevels.md) §4): so waves 0 and 1 each run as a solve wave and then an update wave, every wave waiting (afterany) until each job of the one before has ended; every tile from hop 2 up runs in one job, which runs the hops in order, first solves before updates. A wave's tiles are packed by size (the tile grid's `approx_cells_M`, largest first) over `hpc.n_nodes`, the matching `hpc.wave_tiers` entry, or, for a scenario with `hpc.wave_packing`, as many jobs of its profile as the wave's solves need (see [Resource profiles](#resource-profiles)); a tile's return periods and SLR levels stay in one job and are solved in one process.
4. After the last wave, one job writes and submits the postprocessing chain: `merge_chunk` -> `prepare_exposure_grid_chunk` -> `build_design_depth_chunk` -> `compute_exposure_fractions_chunk` (whole chunks per job, longest-first by tile count, when there are at least as many chunks as nodes; otherwise four phases, each waiting for the previous), then the exposure analysis (pass 1 -> shares -> pass 2 -> write) and the flood-totals + plots job.

`afterany` (not `afterok`) lets a failed job fail only what reads its output, which a `--resume` dispatch picks up.
A scenario with `postprocessing.merge_only` (the local-input validation scenarios) gets the merges only: `merge_chunk`, or, with a `simulation.dem_source_manifest` (tiles in the local DEM's projected CRS, never reprojected), per return period and SLR level `postprocessing.native_merge_jobs` `preparation/merge_england_local_tiles.py` jobs over square `postprocessing.native_chunk_m` chunks in that CRS, then one job writing `<merged_outputs>/local_native/waterdepth_<RP>_<SLR>.vrt` over them, which the local scorers read.
`--preprocess-only` stops after step 1 (inputs for the SFINCS calibration); `--fuse` (every tile at hop 0, partner tiles in one batch, e.g. with `hpc.single_preprocess_job`) preprocesses and simulates each batch in one job.

## Resource profiles

Every job gets its resources from one profile in `hpc.profiles`: `default`, overlaid with the profile's set values.
A job uses exactly its `cpus_per_task` cores: Snakemake runs with `--cores "$SLURM_CPUS_PER_TASK"`, every worker pool sizes itself with `process_pool.available_cpus()` (`SLURM_CPUS_PER_TASK` first), and SFINCS runs that many OpenMP threads.
Every job exports `OMP_NUM_THREADS=1` (and the OpenBLAS, MKL and numba equivalents), so N processes stay on N cores; SFINCS sets its own.
Size `mem` for the processes' resident memory with a margin; SLURM's figure also counts file cache, which the kernel frees under pressure.

| Profile | Jobs |
|---|---|
| `preprocess` | preprocessing batches |
| `simulate` | simulation waves (`cpus_per_task` = tiles solved at once), overridden per wave by `hpc.wave_tiers` |
| `simulate_packed` | simulation waves of a scenario with `hpc.wave_packing` |
| `postprocess`, `exposure`, `flood_totals` | postprocessing chain |
| `dispatch` | jobs that only write and submit the next chain |
| `sfincs_tile`, `sfincs_post`, `sfincs_summary` | SFINCS calibration (`--time` computed per `sfincs_tile` job; `sfincs_summary`: the return-period test's post job) |
| `validation`, `product` | `validate --submit`, `product --submit` |
| `tile_grid` | the tile grid, full_rerun's `tile_grid` step |

`--profile-set PROFILE.FIELD=VALUE` (repeatable) overrides one value for a run; it is written into the chain's `resolved_config.yml`, so jobs submitted later by the chain keep it.
One simulation solve peaks at about `base_mb + bytes_per_pixel x DEM pixels` (`simulation.eikonal_mem_estimate`), so give a simulation job at least `cpus_per_task` times that for its largest tile.
`hpc.wave_tiers` is a list of tiers with `hops`, `n_nodes`, `partition`, `cpus_per_task`, `mem`, `time`; the first tier whose `hops` contains the wave number wins, `n_nodes: null` means one job per tile, and the last tier must be the catch-all `hops: null`. Waves 0 and 1 are the tiles of `hop_distance` 0 and 1, the same tier for their solve and update waves; every tile from hop 2 up is in wave 2, one job whatever the tier's `n_nodes`.
A scenario's `hpc.wave_packing` (`solve_minutes`, `target_hours`, `profile`) replaces the tiers for that scenario: each solve or update wave gets ceil(solves x `solve_minutes` / (`cpus_per_task` x `target_hours` x 60)) jobs of `profile`, at most one per tile.
Every first solve writes its wall-clock time to `<model_outputs>/run_timings/<tile>_<rp>_<slr>.json`, every update to `run_timings/update/`; `python analysis/summarize_run_timings.py --timings-dir <model_outputs>/run_timings` (or `run_timings/update`) prints the run counts, compute hours and seconds per run and per tile to refit `solve_minutes` and the tiers' `time` (run it on the cluster: a production run leaves ~200k small files).

A tile's process in a simulation job is stopped after `hpc.solve_timeout_min` (default 20) per scenario and its unfinished scenarios are logged as failed, so a hung shared-mount read cannot hold the job; raise it for scenarios whose largest tiles solve slower.

## Logs, failures and resume

A job named `<name>` logs to `<jobs_dir>/logs/<name>_%j.out` / `.err` (the exposure jobs under `<jobs_dir>/exposure/logs/`).
A failed `(tile, event, waterlevel_name, stage)` does not abort its batch; it is appended to `<jobs_dir>/logs/<job>_failures.txt` and its job ends FAILED.
A tile that runs out of memory is repeated after the other tiles of its hop and stage, alone; only a second failure counts.
Later waves still run (a tile whose partner output is missing fails), but nothing is merged until every waterdepth exists: the job after the last wave checks it (`check-run --waterdepths`) and fails otherwise. Postprocessing and exposure jobs start only after the phase before them succeeded (`afterok`, cancelled when it did not).
Valid `return_period` and `waterlevel_name` values: [running.md](running.md#scenario-names).
A first solve or update whose partner output is missing fails without writing output; partners without water along the shared sides give a real all-zero first solve (hop >= 1) or leave the first solve as the final depth.

```
python hpc/gfm_hpc.py failures --scenario NAME        # <jobs_dir>/failure_report.csv
```

`job_error` and `out_of_memory` rows need a rerun; `no_boundary_stations` and `no_upstream_flooding` rows are deliberate results.
`run simulate --resume` batches only the outputs that are missing or older than an output they are computed from (a first solve than its lower-hop partners' final depths, a final depth than its own first solve and its same-hop partners'), and every output computed from one the resume writes again (`resume_wave*`); `run postprocess --resume` and `run exposure --resume` batch the missing outputs per phase and per exposure batch.
Cancel the original dispatch's remaining jobs first (named after their batch and stage, `wave{H}_batch_{id}_{solve|update}`, the hop >= 2 job `wave2_batch_000`):

```
squeue -u $USER -h -o "%i %j" | awk '$2 ~ /^wave[0-9]+_batch_/ {print $1}' | xargs -r scancel
```

Or rerun one item by hand, its first solve and then, once its same-hop partners' first solves exist, its update:

```
"$GFM_PY" <code_root>/snakemake_workflow/scripts/run_eikonal_cli.py \
    --config <jobs_dir>/resolved_config.yml \
    --tile-id <id> --stage solve --events <RP>_<SLR> [<RP>_<SLR> ...]
# then the same with --stage update
```

Monitor with `squeue` / `sacct` and `gfm_hpc.py progress` (the monitors of [running.md](running.md#progress-monitors)).
Generating again after changing anything under `hpc:` rewrites the scripts; scripts of batches that no longer exist stay in `jobs_dir` but are not submitted.

## A small scenario on the cluster

Test a site setup with the Bangkok scenario ([running.md](running.md#4-bangkok--chao-phraya-case-study), steps 1-2 first); its job scripts go to its run root, `<data_root>/case_studies/bangkok/chao_phraya/global_input/hpc_jobs`, apart from production's (`<data_root>/main_production/hpc_jobs`):

```
python snakemake_workflow/scripts/materialize_configs.py bangkok_chao_phraya
python hpc/gfm_hpc.py run preprocess --scenario bangkok_chao_phraya --submit
python hpc/gfm_hpc.py progress simulate --scenario bangkok_chao_phraya --watch 300
```

## Postprocessing by hand

For a small run, or after a resume you want to control, run postprocessing on any machine with the shared mount instead of the generated chain:

```
snakemake postprocess --cores N
```

The HPC results sit at the paths `solve_eikonal` and `run_eikonal` (and their static twins) write, so Snakemake treats the simulation as up to date.

## SFINCS calibration

```
python hpc/gfm_hpc.py sfincs run [--no-adopt] --submit
python hpc/gfm_hpc.py sfincs rerun --part models [--reset-runs] [--dry-run] [--submit]
python hpc/gfm_hpc.py sfincs rerun --part sfincs [--dry-run] [--submit]
python hpc/gfm_hpc.py sfincs rerun --part eikonal --archive previous --n-jobs 4 [--dry-run] [--submit]
python hpc/gfm_hpc.py sfincs rp-characteristics [--n-jobs 24] [--submit]
python hpc/gfm_hpc.py sfincs rp-test --phase A|B [--sample 500 --phase-a 100] [--slr-scenarios RP100_SLR_1000] [--no-adopt] --n-jobs 30 [--submit]
```

`rerun` rewrites the tile lists that queued calibration jobs read: cancel those first with the command it
prints (`generate_calibration_jobs.CANCEL_JOBS`).

`run` starts a calibration without `tile_ids.txt` by selecting every hop-0 tile (`select_calibration_tiles.py`; `--uniform-rates-m-per-km` / `--friction-scale-factors` set its sweep grid, default the full grids), then spreads the unfinished tiles over `--n-jobs` jobs (default 50; longest first by `tile_cost`, a job's `--time` its tiles' estimate x `--time-margin`) and adds one post job on one node (tile drivers, variant selection, analyses, exposure/depth of the best variant). Run again, it writes the jobs of the tiles not yet done. A tile at the scenario of `--adopt-sfincs-from`'s calibration (default `sfincs_rp_test/RP100`, the return-period test's RP100 at SLR_0) takes its SFINCS model, run and downscale where they are current and were made from the same inputs, config entries and settings (`adopt_sfincs_run.py`, hardlinked); a tile done there is packed without its build and SFINCS run, which its job's `--time` still counts; `--no-adopt` runs every SFINCS model itself.
A tile job fails after its tile loop when one of its tiles is not done (`outputs/calibration_run.failed` says why); the post job runs all its steps and fails at the end when one did; the exposure/depth steps read the analysis's `variant_selection.json` and run when this job's analysis wrote it, also when a later analysis step failed. The post job waits for the tile jobs to end, failed or not.
Results land in `<data_root>/sfincs_comparison/` (`--base-dir-name`): a folder per tile (its inputs hardlinked, the kept SFINCS files, outputs/), `_jobs/tiles/` (job scripts, tile lists, logs), `_analysis/` and `_archive/`.
`rerun` reruns part of a finished calibration in place: `--part models` the flood-model runs the sweep grid adds (`--reset-runs` deletes every model raster first, so all run again), `--part sfincs` the forcing, SFINCS model build and run, downscaling and scores; then the post job, unless `--no-post`.
`--part eikonal` reruns only the eikonal runs with the current solver: it deletes their rasters, their `model_runs.json` entries and every tile's scores (bathtub and straight-line rasters stay and are rescored).
All delete the tile markers that make `run_final_tile.sh` skip a tile and the tile job files of the previous run, and rewrite the calibration's `resolved_config.yml` from the current config, so the rerun uses the current solver settings; within a tile each step then reruns where its inputs or settings changed (`outputs/stamps/`). `--dry-run` only reports what would be archived and reset.
`--archive SUFFIX` first copies the result tables (`*.csv`, `*.json`, `*.yml`, `*.txt`) of the base dir and its `_analysis/` to `_archive/SUFFIX/` and moves its figure folder (`<figures_root>/sfincs_runs/<dir>`) to `<dir>_SUFFIX`; it refuses when a target exists.
A tile job runs up to `--max-lanes` tiles at once (default: one per core), each on cores/N and memory/N (`GFM_CPUS`, `GFM_MEM_MB`, `SFINCS_THREADS`) as far as its subgrid fits (`calibration_paths.SOLVE_BYTES_PER_CELL`; before a tile's build, estimated from its area in `_analysis/tile_selection.gpkg`); each job runs its tiles grouped by lane count, the most first, and a lane's log is `_jobs/tiles/logs/final_<job>_x<N>_<lane>_<jobid>.out`.
Within a tile, `run_calibration_models.py` runs as many solves at once as the cores and memory allow.
The raw analysis also writes `variant_runs_solver.csv` (per tile and run: the eikonal run's wet cells, solve seconds, and the tile's SFINCS simulation time (reading its inputs excluded) and mean time step from its `sfincs.log`) and its per-variant summary `variant_runs_solver_summary.csv`, with SFINCS as one more row. The core-seconds per tile of each variant's runs and of SFINCS are in the caption and table of `metric_distributions.png` (plausibility step).
The flood-model variants and how the best one is selected are in [methods_04a](methods_04a_SFINCSvalidation.md#flood-model-variants).
`run_final_tile.sh` takes the roots, interpreters, container and `hpc.sfincs_timeout_s` from the exports of its job header.
A calibration runs at one return period, RP100 unless `run --return-period` starts it at another (`calibration_return_period` in its `resolved_config.yml`; seeds, forcing peaks and hydrographs, run file names).

`rp-test` tests whether the calibrated parameter holds across return periods ([TODO #75](../TODO.md)); `hpc/plans/rp_test.yml` runs it. `rp-characteristics` first computes every selectable hop-0 tile's characteristics from production's tile inputs, the storm-tide product and the population raster (`rp_test_characteristics.py`, `--n-jobs` shards, then a merge, into `<data_root>/sfincs_rp_test/_analysis/tile_characteristics.csv`). The first `rp-test` draws `--sample` tiles from them (`rp_test_sample.py`, seeded, `--exclude-tiles` left out): tiles whose connected bathtub at the RP10 level covers at least 1 km2, in 12 cells (terciles of the RP10-to-RP500 level rise x median halves of the bathtub's growth per metre of level and of its share behind a sill), an equal share per cell, spread within a cell over the other characteristics and the tile centres (local pivotal method), `--phase-a` of them a balanced phase A drawn the same way; `_analysis/rp_test_sample.csv` holds every tile's cell, phase and inclusion probabilities. `--phase A` runs phase A's tiles, `--phase B` every drawn tile (finished runs skipped), each as one calibration per scenario: every `--return-periods` (default 10 100 500) at SLR_0 in `<data_root>/sfincs_rp_test/RP<rp>/` and every `--slr-scenarios` (default RP100_SLR_1000) in `RP<rp>_SLR_<mm>/`; each runs SFINCS and only `straight_line`, `eikonal_uniform` and `eikonal_landcover`, without the volume cap (`calibration_variants` and `calibration_waterlevel_name` in its `resolved_config.yml`). At an SLR scenario SFINCS's boundary series peak at that scenario's seed levels (the whole hydrograph lifted) while the sea starts at the 2020 local MSL, and the eikonal runs take production's `slr_propagation` (two_component: the static level floods the coast-connected land below it, crossed at `water_friction`). A tile in the scenario of `--adopt-sfincs-from`'s calibration (default `sfincs_comparison`, RP100 at SLR_0) takes its SFINCS model, run and downscale where they are current and were made from the same inputs, config entries and settings (`adopt_sfincs_run.py`, `ADOPT_SFINCS_FROM` in `run_final_tile.sh`); `--no-adopt` runs them all. Its first job builds the tiles' `boundaries.gpkg` with Snakemake from production's scenario NetCDFs as they are (`--no-inputs` skips it); the tile jobs start once it succeeded and run one tile at a time on all their cores. One post job on one core (profile `sfincs_summary`) runs each scenario's `compute_variant_metrics.py` and `collect_solver_diagnostics.py`, then `compare_return_periods.py` writes the comparison against RP100 (keyed by scenario label) (`sfincs_rp_test/_analysis/rp_*.csv`, `rp_factor_comparison.png`), pooled with each tile's inverse inclusion probability (phase A's while only phase A is scored) and bootstrapped within the cells; the figure shows per variant (both eikonal variants and straight-line attenuation) each scenario's pooled CSI with each tile's own best parameter, with its best RP100 one and with one RP100 value for all tiles (violins of the per-tile CSI with the pooled one, `rp_pooled_choices.csv`), and, with RP10, RP500 and the tile characteristics, the tiles' RP500 minus RP10 peak level in classes of the CSI lost at RP10 by keeping the best RP500 parameter. The per-tile best parameters and the CSI each tile loses by keeping its RP100 one are in `rp_per_tile_factors.csv` (`CSI_loss`) and `rp_tile_shifts.csv`. With RP10, RP500 and the tile characteristics it also writes `rp_tile_changes.csv`: per tile the CSI loss and peak-level difference of the figure's last row. A later `rp-test` with another return period or SLR scenario adds it on the same tiles. `python hpc/gfm_hpc.py progress sfincs --base-dir-name sfincs_rp_test [--watch SECONDS]` reports its runs per tile job and per scenario.

## Validation

A local-input scenario's `validation.runs` holds its validation commands in named groups; `{config}` stands for the scenario's HPC-view config, `{config:NAME}` for scenario NAME's.

A flood-model variant's config (`materialize_configs.py --variants`) has the scenario's run root with `__<variant>` appended, so each variant scores its own outputs; `{variant}`, empty in a base config and `__<variant>` in a variant's, names another run's paths for the same variant.
`check-run` exits 3 unless every (tile, RP, SLR) waterdepth and every merged output of a run exists and no tile ran out of memory (an out-of-memory solve fails and writes `<model_outputs>/oom_tiles/<tile>.txt`); any other non-zero exit is an error of the check itself.

```
python hpc/gfm_hpc.py check-run --scenario wales_local_input [--variant eikonal_uniform]
python hpc/gfm_hpc.py validate --scenario wales_local_input [--variant eikonal_uniform] [--only scores] [--submit]
```

`hpc/plans/local_validation.yml` runs England and Wales with local and global input, base and four variants, through these checks to the scores and the local-vs-global exposure table. It starts once the production run is complete: the global-input runs of `eikonal_landcover_best_per_tile` merge and score production's tile results and never solve or clear them. `hpc/plans/local_wales_sf_bay.yml` runs Wales and the whole of SF Bay with local input and production's flood model, one 4vcpu job per region: each job builds its fine tiling, station levels and tile factors where they are missing, then runs Snakemake's preprocess and simulate on its own cores, the native merge and the scores. SF Bay is always scored over all 9 counties; its job also scores production there and maps where hits, misses and false alarms change from global to local input (`validation/plot_sf_bay_change.py`).
`<variant>_best_per_tile` is a run of its own: each tile at its best parameter against SFINCS (`simulation.flooding.tile_parameters`, the table `write_tile_parameters.py` writes into the run root), tiles without a SFINCS run at the calibrated one. Every other scenario's table takes each tile's parameter from the production tile it overlaps most (`write_tile_parameters.py --production-config`), since a fine tiling has its own tile ids. `production` takes such a `--variant` too (`materialize_configs.py production --variants ...`); `hpc/plans/production_eikonal.yml` waits for full_rerun's `sfincs_sweep` and then runs production as `eikonal_landcover_cap_best_per_tile`.
`hpc/plans/production_validation.yml` scores production against the regulatory flood maps with `validation/run_validation.py`, one 4vcpu job per case: England, Wales and Scotland, New Brunswick with SF Bay; the tables follow once all three are done.
`hpc/plans/case_studies_rerun.yml` runs the Bangkok / Chao Phraya subset again on the current tile grid with production's flood model and tile parameters, behind its gate: tile subset, run and `check-run`.
`hpc/plans/production_chain.yml` waits for boundary_forcing_rfa.yml's `forcing_and_review`, then runs, one plan at a time: production's tile inputs (full_rerun.yml), the SFINCS sweep from its reset (after seabed_slope_test.yml, which reads the sweep), the return-period test from its reset and production (production_eikonal.yml: `eikonal_landcover_cap_best_per_tile`, with postprocessing and exposure).
`hpc/plans/seabed_slope_test.yml` runs the SFINCS instability study's seabed slope test: 23 sweep tiles with and without build_elevation's 1:50 seabed slope cap, split over two `sfincs_tile` jobs, then one evaluation (`studies/sfincs_instability/seabed_slope_jobs.py`).
`hpc/plans/boundary_forcing_rfa.yml` rebuilds production's storm-tide product and scenario NetCDFs, then the coastal RFA v2 forcing on it as the `coastal_rfa` scenario (`product --scenario coastal_rfa`: its own WL_scenarios under `<data_root>/investigations/coastal_rfa/pipeline`, at all ten RFA return periods), then the coastal RFA review (`studies/coastal_rfa`, fig01-fig09: how the source handles RFA v2, what its repairs change, and how it compares with GFM-ST (production) and Dullaart et al. (COAST-RP); outputs of earlier layouts removed first), all in one 16-core job (`--only forcing_and_review`), one stage after the other; `--only rfa_and_review` runs the same without the product build, on the current product, in one 4-core job. A resume skips the stages already done.

## One core budget for several runs

`hpc/harness.py` runs a plan (`hpc/plans/*.yml`) of steps under one core budget (`max_cores`); run it with the `gfm` env's python, which the steps reuse as `$PY`.
A step is a launcher command run on the login node, or a job, and waits for the steps in its `after:` list.
A job step takes the resources of a [profile](#resource-profiles), `job: {profile: <name>}`, and may change its `time`, `mem` or `cpus_per_task` there; partitions and accounts stay in `config_hpc.yml`.
Inside a step and every job it starts, `hpc/bin/sbatch` stands first on PATH and queues each submission, answering with a placeholder job id; the controller submits a queued job once its dependencies have ended and its cores fit (a `<N>vcpu` partition counts N).
The front door, submit scripts and self-submitting jobs therefore run unchanged.
Steps marked `destructive` (deleting or replacing outputs) run only with `--allow-destructive`; `requires:` lists site files checked before anything is queued.
The steps run in `<code_root>`, and the plan's state lives in `<hpc.state_root>/<plan name>` (`$GFM_HARNESS_STATE_DIR` in a step).

```
tmux new -s harness
python hpc/harness.py run --plan hpc/plans/smoke.yml --poll-s 10   # once per cluster: a few minutes
python hpc/harness.py run --plan hpc/plans/<plan>.yml [--allow-destructive] [--only STEP ...]
python hpc/harness.py status --plan hpc/plans/<plan>.yml [--progress]  # from another shell
python hpc/harness.py retry --plan ... [<step>]                     # this step, or every failed or interrupted one
python hpc/harness.py mark-done --plan ... <step>                   # accept a failed step as it is
```

The plan's state (step states, queued jobs, logs) lets a stopped controller resume where it was; a launcher step whose command was still running when the controller stopped comes back as `interrupted` (retry or mark-done it); one whose command had ended keeps waiting on its jobs. `status` counts each step's jobs since the step last started, with earlier attempts as `(previous runs: ...)`; with `--progress` it also runs the progress monitors a running step names in its `progress:` key (arguments of `gfm_hpc progress`, after the plan's preamble).
A step with a failed job has failed: the log lists its failed jobs, its dependants do not start, independent steps go on, and `run` ends with exit 1. `retry` and `mark-done` work while `run` is going.
A job asking for more cores than the budget is refused (`TOO_BIG`), and one with an `afterok` on a failed job is never submitted (`DEP_NEVER`).

### Timeouts and retries

A step may add a `resume:` command that does what its `run` left undone: a pipeline chain run again skips what exists (Snakemake targets, current waterdepths), `run_missing` resubmits only an incomplete run, `sfincs_resume` (full_rerun) writes the unfinished tiles' jobs, or the post job alone once every tile is done, and full_rerun's `product` resumes with `product --skip-existing`.
When a job of the step ends in `TIMEOUT`, `NODE_FAIL` or `PREEMPTED` (cut off, not failed by its own work), the controller runs `resume` once, after every job of the step has ended (`status` marks the step `[resume]`); such an end of that attempt, one of a step without `resume`, or any other failure fails the step and holds its dependants.
`retry` reruns a failed or interrupted step with its `resume` command when it has one, else with `run`; its dependants start once it is done.
