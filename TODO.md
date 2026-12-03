# TODO

Open items after the cleanup on branch `cleanup` (not merged into `main`). Everything in
the code is done; what remains needs you, the HPC cluster or `<data_root>`.

## Review plan: speed, storage, P: layout, stale code, tests (decided 2026-12-03)

Order: every code phase in one go on branch `review-cleanup` (P0, P5, P1, P2, P4, P3, P7), then the
`<data_root>` batch (P6), then one rerun of the whole harness (product -> production inputs ->
SFINCS sweep -> choose_parameters -> production_run -> case studies). No HPC runs in between.
The proof of each phase is in brackets. All Python code stays in the repo; data, figures and
study outputs live on `<data_root>`.

**P0 retry sleep** (maintain) [unit tests of the four cases; 3 real tiles into scratch bit-identical,
no `[retry` lines; ruff, pytest] Done (7d9ba17): 4/4 real-tile rasters bit-identical, 15 s less per
scenario, default tests 7:40 -> 1:47.
- [x] `path_ready`: on "not found" stat the nearest existing parent; parent answers -> missing at once
  (one re-stat first); share unreachable -> back off up to ~5 min, then raise; other OSErrors retried
  as now. `src/config_utils.py:81`
- [x] `missing_paths`: one directory listing per folder instead of a stat per path. `src/hpc_common.py:136`
- [x] Import hydromt only where a catalog is built. `src/config_utils.py:10`, `src/rasters.py:11`
- [x] conftest fixture setting every retry delay to 0 in tests.

**P1 tests** (maintain) [same pass count; default run ~1 min] Done: plain `pytest` runs 385 tests in
48 s; `pytest -m slow` the 20 slow ones (45 s); `-m needs_data` the data-reading ones.
- [x] Marker `slow` (tests/conftest.py `_SLOW`: tile drivers, fjord, pool parity), out of the default run;
  a default-run test over 10 s fails. No `study` marker: the closed studies' tests are gone and the
  remaining study tests are fast.
- [x] Profile-likelihood test n 20,000 -> 1,000; `MPLBACKEND=Agg`; flood_model_memory test dropped;
  connectivity_* test folders merged.
- [x] Tests for the flood fraction (`rasters.write_flood_fraction`, moved out of the Snakemake script),
  the country EAI and the SLR/population pathways.
- [ ] Not done: smoke tests of `analysis/compute_exposure_analysis.py` (needs a fixture of merged chunks
  and exposure grids) and of connectivity_tiling split/merge (needs DeltaDTM-like mask and DEM tiles);
  `tmp_path` for the `mkdtemp` tests (they clean up already); calibration_selection into
  calibration_variants and the config_local.yml read of `validate_parallel_model_runs.py` (P4's tests).

**P2 production speed and formats** (maintain; int16 chunks and one boundaries file per tile: develop,
values identical) [4 tiles x 45 scenarios bit-identical; 2 chunks: int16 decodes exactly to the
old float32; new boundaries file equals the 45 old ones; new Bangkok dry-run baseline]
- [x] One process per tile for all its scenarios (`eikonal_runner.TileScenarioRunner`), largest tiles
  first; tile 1500: 4 scenarios 223 s -> 87 s, bit-identical.
- [x] Boundaries: one job and one `boundaries.gpkg` per tile, one level column per scenario
  (`boundaries.extract_tile_boundaries`); station caches carry `station_index`, so the global caches
  (`WL_scenarios_cache`) and the prebuilt local ones must be rebuilt (P6 deletes the old ones).
- [x] Remove the OOM tile split; an OOM keeps its marker, is retried alone once, then fails the batch.
- [x] Hop >= 2 in one job, hop by hop; `--resume` and `run_eikonal_cli.py` redo a hop>=1 output older
  than one of its lower-hop neighbours'.
- [x] Batches packed by tile size (`approx_cells_M`, `lpt_pack`).
- [x] Merge: maximum on the int16 centimetres; provenance only with `postprocessing.write_provenance`.
  The chunks were already int16 cm (`merge.py`); only chunks written before that are float32.
- [ ] Not done: flood fraction in the merge pass (needs the exposure grid before the merge; memory,
  2.6 GB per job, is within the 7 GB/core budget; the gain is one read per chunk) and one merge
  process per chunk (saves ~3 s start-up x 41,760 jobs, ~35 core-hours, minutes of wall time).
- [x] Exposure population grids written zstd-compressed.
- [x] Row blocks in the static-level upsampling (32 bytes/pixel peak). `src/flood_model.py:98-108`
- [x] Score each (country, RP) once, not once per benchmark. `validation/run_multi_rp_summary.py`
- [ ] Production's per-tile inputs of 2026-11-30 have no `lake_river_surface.tif`, which the solver needs:
  the harness rerun's production_preprocess creates it.

**P3 `<data_root>` layout** (maintain: paths only) [materialized configs compared before/after;
Bangkok dry run]
- [ ] One tile grid, no versions: `processed_inputs/tiling/` (grid + its build files now in
  `mask/rebuild/`); delete `hpc/plans/sfincs_rerun.yml` and its test (`validate_gfm_hpc.py:379-389`).
- [ ] Config-derived run roots: `main_production/`, `case_studies/<case>/<domain>/<input>[__<variant>]/`,
  `sfincs_comparison/<tid>/` flat (non-tile entries `_jobs/`, `_analysis/`, `_archive/`),
  `investigations/<topic>/`, `references/`, new `paths.investigations_root` (config.yml; approved).
- [ ] New runs write straight into the new layout; old trees are deleted (P6), not moved. Only
  production's `model_outputs/` is renamed into `main_production/` (one mv, after the sweep).
- [ ] Rebuild the case-study tile subsets on the current grid: bangkok, deltas
  (`preparation/build_delta_tile_subset.py`), england/wales/sf_bay global input (`select_country_tiles.py`).
- [ ] `hpc/plans/case_studies_rerun.yml`, one gated step per case study: deltas ssp126 + ssp245 (subset ->
  simulate -> merge -> `compute_delta_flood_extent.py` -> `add_slr_year_column.py` -> figures), Bangkok,
  global-input twins, then local_rerun / local_validation and the exposure tables. Written, not run.
- [ ] Rewrite `docs/output_restructure_plan.md` for this (inventory, one grid, write-in-place).

**P4 SFINCS lean tile** (values unchanged, fewer files) [3 tiles old vs new: zsmax, hmax_subgrid,
variant rasters and calibration_result.json identical]
- [ ] `dtmapout` = run span + 1 h: `zs` stored once instead of 289 times (77 -> ~2.5 MB per tile).
  `sfincs_tiles/build_sfincs_tile.py:254,456`
- [ ] Build, run and downscale on node-local disk; keep on `<data_root>` only what later steps read:
  sfincs.inp, .bnd, .bzs (gz), matched points, hydrographs, `subgrid/dep_subgrid.tif` +
  `manning_subgrid.tif` and `hmax_subgrid.tif` (written zstd + predictor 3 without overviews in the
  first place: 1.6-2.2x, bit-identical),
  sfincs_map.nc, outputs/. Not kept: sfincs_subgrid.nc (980 MB of tile 10's 1,225 MB), prep rasters. `run_final_tile.sh:58-148`
- [ ] Inputs as hardlinks to production's, after checking every production input writer is atomic. `run_final_tile.sh:58-64`
- [ ] Drop `regenerate_dem_mask.py` (output identical to production's), gis/, outputs/hmax.tif and flood_extent.tif.
- [ ] corrected_hydrographs.csv -> npz (24 -> 9 MB, exact): `build_line_forcing.py:283`,
  `build_sfincs_tile.py:232,386`, `run_calibration_models.py:215`, `compute_tile_drivers.py:159`,
  `plot_sfincs_tile_diagnostics.py:176`
- [ ] Step markers record their inputs (size + mtime) and settings; a step reruns when they change.
- [ ] Jobs: build the batch's tiles in parallel -> variant runs + SFINCS -> downscale/score in parallel;
  SFINCS threads per run from a 1/2/4-thread benchmark on one tile. `generate_calibration_jobs.py:245`
- [ ] Base dir `sfincs_comparison`, tile folders directly inside.
- [ ] Exposure depth folded in: `exposure_depth_pass.py stage1` + `exposure_depth.py report|cdf` on the
  selected variant (`variant_selection.json`, not `--fsf 12`) as a step of the post job; old result
  layout dropped. `exposure_depth_pass.py:181`, `exposure_depth.py:484`, `generate_calibration_jobs.py:200`
- [ ] Before the current tree is deleted: keep its top-level CSV/JSON/GPKG files (last sweep) in
  `sfincs_comparison/_archive/`.

**P5 repo: stale code, studies, data out of the repo** (maintain) [moved definitions AST-identical;
ruff; tests; Bangkok dry run] Closed studies and the OOM split deleted (p5a-deletions, 54824f8). Left:
- [ ] `review_critiques/calibration_experiments.py` stays until `boundary_test/fes_tide_stats.py:35,65-80`
  stops importing its `load_tile` (an active study; another session edits boundary_test/ now).
- [ ] `docs/gauge_validation_*` (boundary-forcing figures, listed in `boundary_test/INPUT_ANALYSIS.md:1235`)
  -> `<data_root>/investigations/boundary_forcing/`; the plot script writes `figS4_cyclone_raise`, not `tc_raise`.
- [ ] `data_catalog_gfm.yml:578` `mss_cnes_cls22`: its only reader (vertical datum check) is gone (protected file).
- [x] Validation tables written to `validation.output_dir`, not into the repo (compare_against_published,
  build_overview_table).
- [ ] Delete closed studies' code and tests; each findings file names the last commit holding the
  code: review_critiques/, window test (helpers into calibration_results.py first), coast boundary,
  hop test, channel test, vertical datum check (`input_analysis/vertical_datum_check.py`),
  compare_storm_tide_products, compare_slr_fingerprint_scenarios, run_simulate_waves, 3 doc figure
  scripts, docs/gauge_validation_* duplicates, validation/*.csv, england_hop_test.yml, dead src functions.
- [ ] Kept studies write to `paths.investigations_root`: validate_adaptation_measures; boundary forcing
  moves to `studies/boundary_forcing/`, its defaults leave `.cleanup_baseline` for `<data_root>`
  (`boundary_test/*.py`, e.g. `level_product_gauges.py:240`, `levels_tides.py:43`, `regions.py:16`).
- [ ] Tracked data out of the repo: `boundary_test/input_analysis_data/` (24 CSV) -> `<data_root>`.
- [ ] Code moves (figure_style into src/, input builders into preparation/, monitors into hpc/monitor/,
  case_studies/{bangkok,deltas}/) and the CLI naming pass.
- [ ] Discard worktrees gfm_wt_domain_tiling, gfm_wt_old, wt_671e96b; delete the merged branches
  review-critiques and domain-tiling-assessment.
- [ ] Local junk: `sfincs_tiles/*.npy` (1.0 GB), `batch_logs/`, `preparation/logs/`, `new.log`,
  `sfincs.log`; `run_timings.csv` after P2's timing comparison.
- [ ] `.cleanup_baseline` (92 GB): study results -> investigations; delete refactor baselines, the
  outdated storm_tide_product copy (43 GB), extracted series duplicated by the production cache
  (level_product, level_sources/{gesla,gtsm_*}, ~27 GB), fes/ibtracs copies; keep the dry-run baselines
  named in CLAUDE.local.md.

**P6 `<data_root>` deletions**, one batch after IT answers on snapshot retention and billing
[approved list with sizes; `du -s` before/after on the HPC]
- [ ] Old-grid outputs: bangkok_chao_phraya/, deltas_floodmaps/, {england,wales,sf_bay}_global_input/,
  local_vs_global_exposure/, their subset gpkgs, `*.before_rebuild`, figures/{main_production, validation,
  500_tiles, input_forcing_qa/other, sfincs_runs/calibration_roughness_SFINCS_L0}.
- [ ] Closed studies: calibration_channel_test, calibration_roughness_SFINCS_dedup, england_hop_test,
  fundy_extreme_forcing_experiment, input_analysis/, storm_tide_product_{median,rebuild},
  sfincs_calibration_bline, old england_local_input root folders, delta_merge_scratch;
  calibration_window_test -> its 3 CSVs and logs to investigations.
- [ ] Local-input outputs: replaced when local_rerun succeeds.
- [ ] Raw inputs: GTSM extracted copies (74 GB; the 94 zips stay), ESA WorldCover entirely (118 GB;
  production uses Copernicus LC100, its only reader was the vertical datum check), England
  `_tile_cache` (6 GB), production's 45 per-scenario boundaries files per tile (the rerun writes one
  file per tile); papers, plans, .eml, .xlsx -> references/.
- [ ] Boundary forcing: the harness rerun regenerates the product; its local working data
  (`.cleanup_baseline/level_*`, phase*, caches) is deleted, only figures and summary tables move.

**P7 docs** (text) [lint]
- [ ] `CLAUDE.md:23,34` (deleted rerun_*_calibration.sh, site_env.sh), AUDIT.md, README links.
- [ ] TODO.md: closed sections (local-input validation, reviewer critiques) and `sfincs_tiles/findings_*.md`
  -> `docs/findings/<topic>.md`.

## Next steps

1. **Merge the latest `cleanup` commits into `main`** (the earlier merge is done; `git log origin/main..cleanup`).
2. **On the cluster:** back up the `*_materialized.yml` files in `<code_root>/snakemake_workflow/config/`,
   `git pull` on `main`, create the gitignored site file
   (`cp snakemake_workflow/config/config_hpc.example.yml snakemake_workflow/config/config_hpc.yml`;
   the example holds the example site's values), then `python snakemake_workflow/scripts/materialize_configs.py` (the cluster
   checkout is not under `<data_root>`, so it cannot be done from the local machine). Configs with the old keys
   `slr_scenario` / `slr_scenarios` fail with KeyError.
3. **On the cluster:** `python hpc/gfm_hpc.py sfincs rerun --part models --dry-run` once, to check the
   rerun port (only tested locally with stubbed sbatch).
4. **Cluster `gfm` env:** `mamba install -n gfm pytest=8.4.2 ruff=0.12.0`.
5. **`<data_root>` cleanup:** `sfincs_smoke_test/` is no longer used; delete it if you like. When
   calibration stage 1 runs again, pass `--overwrite` so screen / pre-flight error records cached by
   earlier runs are recomputed.
Global deltas are flood-hazard only; their CSV and figures were regenerated on 2026-10-21 from the
existing ssp126/ssp245 simulations (`flooded_area_km2` = the former unprotected value; old files in
`.cleanup_baseline/deltas_before_hazard_only/`).

Done on 2026-10-18 (outputs regenerated with the new code, values identical to the previous files;
old copies in `.cleanup_baseline/p_backup_regen/`): flood totals (cluster job), Bangkok case exposure,
delta flood extent + SLR-year column, delta design selection and `deltas_design_materialized.yml`
(design runs since removed, item 6),
England FZ3 / FZ2 metrics, calibration_500_tiles batch jobs, the validation summary tables, and the
materialized configs on this machine. The 2026-10-15 production `resolved_config.yml` was moved to
`model_outputs/hpc_jobs/resolved_config_2026-10-15.yml`.

Snakemake: the config-key rename re-triggers `cache_waterlevel_stations`, `extract_boundaries` and
`run_eikonal` the next time a scenario runs (+25 jobs for bangkok_chao_phraya). Accepted.

Renamed CLI flags (old spellings now rejected): `--outdir` -> `--out-dir`, `--figdir` -> `--fig-dir`,
`--output` / `--out-csv` -> `--out`, `--dir` -> `--timings-dir`, `--threads` -> `--workers`,
`--max-outer` -> `--max-outer-iterations`, `--inner-max-rounds` -> `--max-rounds`,
`--tiles` -> `--mask-files`, `--skip-done` / `--no-force` -> `--skip-existing`,
`--n-tiles` -> `--n-panel-tiles` (plots), `--cpus` -> `--cpus-per-task`,
`--flood-totals-cpus` -> `--flood-totals-cpus-per-task`; positional arguments of the calibration
study scripts and `build_tile_subset_by_id.py` are options now (`--out-dir`, `--n-candidates`,
`--fig-dir`, `--tile-ids`, `--tile-ids-file`, `--out`). Notebooks or scripts outside the repo that
import renamed modules (pipeline_plots, analysis_figures, exposure_grid, ...) need the same update.

## Solver

- **SFINCS calibration post shards repeat the tile jobs' scoring:** [compute_calibration_result_dedup.py](sfincs_tiles/compute_calibration_result_dedup.py)
  rescores every run per tile (~3 h per shard on 4-core nodes, ~95-120 s per tile and worker if 4 workers ran;
  the tile jobs' calibration_result step: median 92 s, mean 102 s). Ownership (`sfincs_grid.core_mask`) only
  needs the selected tiles' footprints, so owned land could be scored in the same pass and
  `compute_tile_drivers` moved per tile. Between batches only (running tile jobs execute these files).
- **Production eikonal outputs predate the rectangular-cell solver ([src/rasters.py](src/rasters.py) `grid_spacing_m`):**
  degree-grid tiles were solved as 30 m squares; north of ~55 deg their flood extent changes (tile 2711,
  66 deg, uniform 0.1 m/km: +9 % area, CSI vs its UTM-grid run 0.845 -> 0.912). The SFINCS calibration ran
  on UTM (dx = dy) and is unaffected (parity: <= 0.07 % wet cells), so friction_scale_factor and the
  uniform rate stand. Rerun production eikonal tiles (`--forcerun` or the HPC job generators); removing the
  rule's `pixel_size_m` param already marks them outdated under the params rerun trigger.
- **DeltaDTM tile resolution scales with latitude; `connectivity_tiling._native_cells` didn't (fixed):**
  measured directly against real tiles: DeltaDTM's x-resolution coarsens from 1 arcsec (<50 deg) to
  1.5 arcsec at 55-58N and 2 arcsec at 60N (`<data_root>/inputs/DeltaDTM/*.tif` transforms), while the
  old `_native_cells` assumed a fixed 3600x3600 px/tile everywhere, overestimating Scotland-latitude
  (and any >=50 deg) domain cell counts by 1.5-2x in the budget-aware split/merge/pad phases
  (`budget_cells`, `merge_trigger_cells`, `preferred_ceiling_cells`, `hard_ceiling_cells`). Not a
  flood-depth accuracy bug: `tiles.py`'s actual raster reads already use each tile's real transform;
  only the domain-granularity heuristic was wrong. Fixed in `_native_cells` /
  [src/connectivity_tiling.py:305-338](src/connectivity_tiling.py#L305-L338) (new `_native_pixel_size_deg`,
  looked up per latitude row from an indexed tile, cached, falls back to the equatorial constant where
  nothing is indexed), threaded through `split_component_to_budget`, `merge_small_domains_tiered`,
  `pad_hop0_domains_bbox` and `preparation/build_tile_manifest.py`'s shared `native_px_cache`. Smoke test:
  `tests/connectivity_tiling_native_cells_validation/`. Not yet run in production: domain generation
  (`build_tile_manifest.py`) needs a rerun for >=50 deg regions to pick this up, which changes domain
  boundaries there and orphans the existing Scotland/high-latitude tile outputs under `<data_root>`.
- **High-latitude underprediction = long storm-tide peaks on flat plains:** eikonal_uniform_cap 0.1 vs
  SFINCS at >= 65 deg: pooled HR 0.82, bias 0.86 (0.94 / 1.09 below 60 deg), carried by Arctic coastal
  lowlands (Kolyma, Pechora, Mackenzie, Lena, Gyda; reach 1-4.6 km vs 0.13); missed cells are the inland
  fringe, 7-30 km from the sea, ground 1.6-1.8 m, SFINCS depth 0.3-0.9 m. Forcing stays within 0.5 m of its
  peak 8.8 h continuously at 65-75 deg vs 3.3-4.5 h elsewhere; among flat tiles (reach > 0.3) every region
  underpredicts when that exceeds 8 h (landcover fsf0.3: bias 0.90 Arctic, 0.92 elsewhere) and overpredicts
  under 4 h (1.14).
- **Hop-wave propagation dies out with hop_distance; no seam/alignment bug (2026-12-01, local-input
  England + Wales full-country runs).** `collect_neighbor_wave_seeds` (src/boundaries.py:300-373) seeds
  a hop=N tile only from the flooded cells of hop<N neighbours that fall inside the two tiles' real bbox
  overlap (checked: overlaps are several km2, not bare-touching bboxes - not a geometry bug); if that
  shared overlap has zero wet cells in the neighbour (because that neighbour's own flooding didn't reach
  that far), the tile gets a zero raster (`skipped_tiles/*.txt`: "no non-zero water level found in any
  available overlapping earlier-wave tile") and the zero cascades into the next hop. Joining skip logs to
  `hop_distance` (England: `processed_inputs/mask/validation/england_fine_tiles_all_england.gpkg`; Wales:
  `wales_fine_tiles_wales.gpkg`), RP100/SLR_0:
  | hop | England skip rate (n tiles) | Wales skip rate (n tiles) |
  |---|---|---|
  | 0 | 0% (967) | 0% (244) |
  | 1 | 66% (279) | 38% (60) |
  | 2 | 80% (165) | 36% (25) |
  | 3 | 92% (121) | 56% (9) |
  | 4 | 95% (87) | 100% (5) |
  | 5-8 | 92-97% | 100% (3, hop5) |
  | 9-13 | 100% (66 tiles total) | - |
  Wales mean wet depth among solved tiles also collapses with hop (hop0 5.04 m -> hop1-3 ~1.5-2.0 m ->
  hop4-5 0 m, every tile dry), and edge continuity is clean (14 sampled adjacent-tile boundary pairs:
  mean depth jump 0.006 m at hop_delta=0, 0.059 m at hop_delta=1, matching DEM jumps of ~0 m - merges are
  exact per-pixel copies, no resampling seam). This is the dominant driver of England's catastrophic
  full-country local-input underprediction (`metrics_GBR_england_ea_floodzone3_sea_RP100_SLR_0.csv`:
  HR=0.225, FAR=0.301, CSI=0.205, bias=0.322 - England is only 53% hop=0 tiles, 1,836 total) and a real
  but smaller contributor for Wales (95% hop 0-2; see Section 6 below). Friction/model variant
  (`eikonal_landcover_cap`/`eikonal_uniform`/`eikonal_uniform_cap`) changes Wales's whole-country bias by
  < 0.01 in either direction - consistent with this being a propagation-reach problem, not a friction-rate
  one. Corrects the Section 6 "hop-distance propagation confirmed working" note below: that was true for
  the specific small funnel sample tested (hop 0-3, strong estuary flooding that happened to keep reaching
  every tile), not a general property - at country scale the wave provably runs out of water by hop 2-5
  depending on region. **Decided (user, 2026-12-01): this decay is correct, expected behaviour, not a
  bug** - if a lower-hop neighbour genuinely has no flood depth at the tile it shares with a higher-hop
  tile, that higher-hop tile correctly has nothing to seed from; no code change needed here. Document it
  as a known reach limit of independent per-tile hop solves rather than chasing it as an error. Analysis
  scripts and per-tile/per-edge CSVs + a FN-by-hop diagnostic map in
  `C:\Users\schlumbe\AppData\Local\Temp\claude\42efb37473d5816f\257e0e8b-a252-455f-a4f0-2fb86915deb7\scratchpad\wales_hop_analysis\`
  (session scratchpad, not durable - rerun before relying on it again).
  **Speed-up idea (user, 2026-12-01), not yet built:** once a whole hop wave comes back 100% zero for a
  given (RP, SLR, variant), every tile at a higher hop_distance in that same scenario is guaranteed zero
  too (seeding only ever draws from strictly-lower-hop neighbours, so a fully-dry wave N can never un-dry
  wave N+1). Stop dispatching simulation jobs for waves > N for that scenario and write their
  `waterdepth_*.tif` directly as zero rasters (same `write_zero_waterdepth` + `skipped_tiles` logging path
  `run_tile_scenario` already uses for a no-upstream-flooding skip), instead of submitting and running the
  solver on tiles already known to be dry. Only safe once a wave is fully (not mostly) zero: England hop
  4-8 are 92-97% dry, not useable; hop 9-13 (66 tiles) are the clean 100% case this would actually skip
  for RP100/SLR_0; Wales hop 4-5 (8 tiles) likewise. Needs the "fully zero" check done per (RP, SLR,
  variant) before the next wave's jobs are generated - hook into whichever of
  `generate_hpc_simulation_jobs.py` / `run_simulate_waves.py` currently decides wave-by-wave dispatch.
  Savings scale with how many high hop_distance tiles a region has (small for Wales here, bigger for
  larger/flatter domains where many waves are needed); not built, not estimated end-to-end yet.
- **England's catastrophic full-country FZ3 score is more likely the wrong benchmark than a model problem
  (user, 2026-12-01).** `england_ea_floodzone3_sea` (`snakemake_workflow/config/data_catalog_validation.yml:106-128`)
  is the EA "Flood Map for Planning" Flood Zone 3 - by EA's own published methodology this product shows
  the flood extent **ignoring existing flood defences** (a precautionary planning product), not the
  defended, realistic extent. GFM's local-input England run uses the real 1m LIDAR DTM, which resolves
  actual sea walls/embankments as terrain and therefore respects real defences - so it will structurally
  underflood relative to an undefended benchmark wherever a real defence exists, independently of anything
  the solver does. Evidence so far (not yet a full defended-terrain check):
  - Ruled out as "wrong RP bracket": the catalog already compares both RP100 and RP250 against the same
    fixed FZ3 polygon (`comparison_return_periods: [100, 250]`, "~200yr bracketed by native model RPs" -
    intentional). Both brackets score almost identically badly (RP100 HR=0.225/bias=0.322; RP250
    HR=0.238/bias=0.345, same `benchmark_wet_km2`=5208.67 km2) - a real RP-bracket problem would show RP250
    closing most of the gap; it does not, so RP choice is not the main driver.
  - England vs Wales asymmetry is consistent with this: Wales's NRW benchmark is the same kind of product
    ("Flood Map for Planning: Sea Flood Zones", presumably also undefended) but Wales's coast (Severn
    Estuary, Menai Strait samples) is far less engineered than England's (Thames Estuary, Essex, Humber,
    Wash sea walls) - less defended coastline, less undefended-vs-defended gap, matching Wales's much
    smaller miss (HR 0.79-0.86) vs England's (HR 0.225-0.238).
  - `validation/rescore_england_fz3.py` is the catalog-documented scorer for this benchmark key, but it
    reads from the global merged-chunk grid (`postprocessing.merged_outputs`), not the local-input native
    tile mosaic - it was never run against `england_local_input/all_england` (checked: no output anywhere
    under that tree); the actual score came from the generic `validate_country.py` path instead, same as
    every other local-input benchmark. Not itself the cause (Wales uses the identical generic path and
    scores fine), but means the England-specific scorer's own handling (if it differs) was never exercised
    here either.
  - Not yet explained by this hypothesis alone: FAR is also high for England (0.30-0.31, vs Wales's 0.086)
    - an undefended-benchmark-too-generous explanation predicts mostly missed area (low HR), not a lot of
    extra model-only flooding (high FAR). **Correction (2026-12-01): "as already found for Wales" below
    was wrong - retract.** Wales's own documented mechanism (Section 6, ~line 1468) is the opposite
    direction: 1m LIDAR resolving small real barriers causes *missed* benchmark-wet area (low FAR, 0.012,
    not high), not extra false alarms. England's high-FAR cause is still genuinely open.
  - **Actionable, not yet done:** neither the England nor Wales full-country local-/global-input numbers
    quoted anywhere in this entry use the project's standard 1km false-positive buffer
    (`validation/rescore_1km_fp_buffer.py` / `_local.py`, Bates et al. 2021 / Wing et al. 2017 convention,
    already implemented) - `validate_country.py` (grep confirms: no buffer logic) was used for all of them,
    same gap already found and fixed once for the 15-tile SF Bay/England comparison (Section 5, ~line 1153:
    buffering dropped England-global RP100 FAR 0.422->0.386, RP250 0.420->0.385, a real but modest ~3.5pp
    effect there). Rerunning the full-country England/Wales local- and global-input FZ3 scores through the
    buffered rescorer would show how much of the current 0.30-0.32 FAR is edge-positional mismatch
    (benchmark polygon boundary vs model cell boundary, within 1km) versus genuine false alarms elsewhere -
    a concrete, bounded next step, not a benchmark-source problem we can't fix ourselves.
  - **Confirmed by the global-input comparison (2026-12-01):** the hypothesis makes a falsifiable
    prediction - a coarse ~30m DeltaDTM run cannot resolve metre-scale sea walls as terrain, so it should
    NOT respect real defences and should score close to the undefended FZ3 benchmark (bias near 1), unlike
    the defence-respecting local-input (1m LIDAR) run. Checked `wales_global_input/validation/GBR/
    metrics_GBR_RP{100,250}_SLR_0.csv`, `region=="england"`, `benchmark_key=="england_ea_floodzone3_sea"`:
    RP100 HR=0.694, FAR=0.309, bias=1.006; RP250 HR=0.717, FAR=0.319, bias=1.052 - essentially unbiased and
    a huge improvement over local-input's RP100 HR=0.225/bias=0.322, RP250 HR=0.238/bias=0.345 against the
    *identical* benchmark polygon. This is strong, direct support for the undefended-benchmark explanation:
    the only structural difference between the two runs that plausibly flips bias from 0.33 (badly
    under-flooding) to ~1.0 (unbiased) is DEM resolution's ability to represent defences as terrain.
    Also resolves the FAR puzzle above: FAR is elevated in BOTH local-input (0.30-0.31) and global-input
    (0.31-0.32) England runs, at nearly the same level - so the high-FAR component is a separate,
    resolution-independent issue (benchmark polygon generalization / coverage gaps, as already found for
    Wales), not caused by or diagnostic of the defended-vs-undefended question.
  - Next step (not done): spot-check 2-3 known-defended England locations (e.g. Thames Estuary/Canvey
    Island, a Lincolnshire or Essex sea wall) in the merged local depth raster against the DEM - does the
    model stop water at a linear wall-like DEM ridge while FZ3 shows flooding beyond it? If confirmed, the
    correct comparison product is EA's "Risk of Flooding from Rivers and Sea" (RoFRS), which does account
    for defences, not Flood Map for Planning FZ2/FZ3 - or the model needs to be run in an explicitly
    undefended mode (defences removed from the DEM) before comparing to FZ2/FZ3.
  - Standing confound on all of this (already logged, not re-investigated this session): the known,
    unfixed coastline-seed/static-level coordinate bug ("Rerun all local-input solves..." bullet in the
    "Reviewer critiques" section below, `flood_model.py cell_lonlat`, ~0.8 m average seed-level error for
    England/Wales) is still present in these same Nov 27-29 runs - any of the numbers above could shift
    somewhat once that is fixed and rerun.

## Reviewer critiques (branch `review-critiques`)

Evidence: `review_critiques/` scripts; results, figures and the summary page source in
`.cleanup_baseline/review_critiques/`.

Decided and implemented:
- **SLR propagation (critique 1a):** `simulation.flooding.slr_propagation: two_component` is the
  default. The static level S = MDT + SLR fingerprint spreads by coast connectivity without
  attenuation and acts as sea; only the storm tide on top attenuates. Bangkok tiles: 1.8-2.7x the
  attenuated flooded area from +0.5 m SLR, identical at SLR 0.
- **Event volume (critique 3):** the weir volume cap (A) changed nothing and stays in
  `src/event_volume.py` only for the experiments; the storm-volume cap (C) is kept.
- **Land-cover friction (critique 2):** kept, described as a land-cover-indexed attenuation rate
  (docs/methods_02 §2.2, code comments; config keys and file names unchanged). Land-cover and
  uniform attenuation are within 0.005 pooled CSI on 498 random tiles, with and without B.
- **friction_scale_factor with B:** 7.5 (498 random RP100 tiles, pooled CSI 0.763, bias 1.08;
  9.0 gives 0.757, bias 0.98). Without B the optimum stays 12.0 (CSI 0.742). Results in
  `.cleanup_baseline/review_critiques/calibration/representative/`, figures R1/R2.
- **Straight-line baseline** (level = nearest seed level - rate x Euclidean distance, no solver;
  `--stage distance`): best pooled CSI 0.713 coast-connected (0.10 m/km), 0.668 without
  connectivity, against 0.739 eikonal uniform and 0.763 eikonal + B. Median tile within 0.006;
  worse by > 0.2 CSI on 3-4% of tiles (sills, basins, ridges). Figure R3.
- **Outputs:** new results go to `{root}/model_outputs_v2`, `merged_results_v2`, `figures_v2`,
  `validation_v2`; per-tile inputs stay in `{root}/model_outputs` (`preprocessing_inputs_dir`).
  Every scenario follows config.yml's model settings (no pins: the whole pipeline is rerun,
  user 2026-11-09) and sets `preprocessing_inputs_dir: null` (own inputs).
- **Protection rule:** `protection.rule: flood_fraction | water_level` (implemented, default
  flood_fraction; `minimum_rp` 2 applies to the water-level rule only).
- **Permanent inundation:** to be counted in EAI by anchoring the exceedance curve at p = 1 with
  the permanently inundated exposure, and reported as a separate metric (not implemented yet, see
  Open).

Open:
- **Hydrax reruns: eikonal studies (500 tiles), SFINCS calibration (1,500 tiles), local
  comparisons (2026-11-09).** Everything runs from `hpc/plans/hydrax_rerun.yml` under
  `hpc/harness.py` (120 cores): product -> materialize -> production inputs -> studies, SFINCS
  (stage 1 -> sweep + post job), local base runs + validation, local variants (all,
  user). The global production run and its national-map validation (Scotland, New Brunswick)
  come later, separately (user). Open:
  - The harness has not met SLURM yet: run `hpc/plans/smoke.yml` on Hydrax first.
  - The plan needs `config_hpc.yml` and `config_local.yml` (Linux paths) in the
    Hydrax checkout; `harness.py run` checks them (`requires:`).
  - Scotland local input stays paused; Scotland and New Brunswick are scored from the global run.
  - With the later global run: the SF Bay global baseline (`validate_sf_bay.py --config config.yml ...
    --out-dir .../USA_alameda_sample_global_baseline`) and its row in the local-vs-global exposure
    table (`exposure_validation_report.py --local-vs-global sf_bay ...`).
  - All-England local/global: 1,836 tiles, 14 hop waves, ~3,700 solves per scenario and variant;
    the variant step multiplies that by the variant count.
  - One core-budgeted HPC harness (max 120 cores): wave-0 tier asks 6 x 24 = 144, so one
    wave-0 job waits for cores. The submit scripts capture `sbatch --parsable` ids and chain
    every wave and the merge with `--dependency=afterany:<ids>`; two of them run inside jobs
    (`gfm_generate_jobs_and_dispatch`, `gfm_generate_postprocess_and_dispatch`). The harness's
    sbatch must therefore return an id at once, honour `afterany` on ids it holds back, and be
    on PATH inside jobs. No script in the chain calls squeue/scontrol or uses `singleton`.
- **One way onto the HPC: what remains.** One site file, one job writer with resource profiles,
  the `hpc/gfm_hpc.py` front door and the plan on top of it are in place (docs/hpc.md). Open:
  - The solver studies rewrite finished tiles' CSVs on a resubmit: give them a resume (skip tiles
    whose output is complete), as the eikonal waves have with `--resume`.
  - Harness: `retry_on_timeout` for steps whose jobs hit their wall-clock limit (resubmit once with
    the step's resume command).
  - Harness `status`: show each step's progress from the matching `gfm_hpc.py progress` monitor.
  - First Hydrax run of the front door: smoke plan, then a small real chain (docs/hpc.md,
    "A small scenario on the cluster"); the jobs start Python by absolute path without
    `conda activate`, so check that PROJ/GDAL find their data in the first logs.
- **England national-map score does not reproduce (exposure/depth assessment, 2026-11-09):**
  `validate_country.py --country GBR` on the same `merged_results` chunks gives England FZ3 hits
  +130 % and misses +270 % against the saved `validation/GBR/metrics_GBR_RP100_SLR_0.csv`;
  Scotland, Wales and New Brunswick match exactly. Likely cause: `inputs/validation/England/
  fz{2,3}_sea_modelled.gpkg` were rewritten at 2026-10-16 08:08-09:28, after the saved scores
  (00:42); no chunk over England changed. The saved England scores then use an earlier download.
  Confirm, then rerun the England validation on P:\ so the saved scores match the current
  benchmark. Rerun output: `.cleanup_baseline/exposure_depth/stage3/`.
- **SLR fingerprint ratio:** does the ratio of station SLR to global-mean SLR
  (`prepare_boundary_conditions` fingerprints, 2100 median) change much with the time horizon or
  the SSP? The fingerprints assume it does not.
- **Consistency audit (2026-11-09): what stays open after the fixes on `model-variants`.**
  - England/Wales local input (and the hop test) keep DEM and EA levels in ODN; two_component
    still adds the static level MDT + 2020 offset in the GOCO06s frame
    (`boundaries.static_station_levels`). Kept (user, 2026-11-09): if these scenarios
    overestimate systematically, check this offset first.
  - Every documented run path passes `--rerun-triggers mtime` (run_eikonal_dag.py, HPC
    generators, run_bangkok_case_study.bat), so config changes never rerun outputs there; the
    rerun needs clean output directories. CLAUDE.md / docs/hpc.md describe the profile only.
  - After the reruns (user, 2026-11-09), docs behind the code: methods_02 §4.1 (knn 5 / power 3, edge-connected ocean, IDW per ocean
    component), §2.4 and config.yml:263 (per-RP product hydrographs), §4.4 and
    flood_model.py:37 (no 0.10 m wet threshold; validation at 0.01 m), §4.5 (lakes and rivers
    are not excluded); methods_01 §4 (hop seeds from the whole overlap; coastline nodes; the
    2020 baseline offset); methods_04a (SFINCS harness without a static level; old fsf units in
    "Structural limitations"); README outputs (`*_v2`); eikonal.py:211 epsilon; the 0.25 friction
    provenance (fitted with knn 15 / power 2, no static level) until the recalibration.
- **Flood-model comparison and calibration (branch `model-variants`).** The variants share
  seeds, coastline, static level and wet rule (`src/flood_variants.py`, `flood_model.FLOOD_MODELS`):
  bathtub, connected bathtub (IDW of the seed levels), straight-line attenuation (exact max over
  seeds of level - rate x distance), eikonal with a uniform or a land-cover rate (fast
  marching, dry cells stop the water). Built and tested; the steps below
  run with the new storm-tide forcing (user, 2026-11-09):
  1. Hydrax: product rebuild with coastline nodes, SFINCS forcing and runs, then
     `calibration_split.py` (30 % calibration / 70 % validation by tile-id hash; check
     `calibration_split_balance.csv`).
  2. `gfm_hpc.py sfincs rerun --part models --reset-runs --submit`: friction
     factor and uniform rate on the calibration tiles; post job writes variant_selection.json.
  3. A `selected` phase (not in `generate_calibration_jobs.py` yet): every variant at its selected run on all tiles; validation-group
     scores in variant_selection.json and `plot_validation_results.py --group validation`.
  4. Best variant (pooled CSI on the calibration group) -> config.yml `simulation.flooding`
     (model, friction_source, parameter); production run on Hydrax.
  5. Local cases: `materialize_configs.py <scenario> --variants all --selection
     <variant_selection.json>` for england/wales/scotland/sf_bay local and global input; run and
     score each `<scenario>__<variant>_materialized.yml` with the scenario's usual commands.
  Open: the grids in `sfincs_tiles/calibration_paths.py` (10 friction factors 0.1-0.8, 8 rates
  0.05-0.45 m/km, alphas 0.25-1.5) widen if an optimum lands on an edge; the SFINCS harness has
  no static (two-component) level, as the SFINCS runs have no separate SLR part; New Brunswick
  has no local-input scenario yet; `straight_line` treats lon/lat cells as square, as the
  eikonal step does.
- **Boundary sources: a rule for FES2022 at fjord and estuary heads.** Partly answered by the
  version rule (FES2014 where FES2022 is implausible) and its neighbour growth in the level
  product (§8.5); the cases below where neither atlas fits stay open. FES matches GESLA within
  0.05 m MAE on MHWS at 698 gauges, but misses by > 0.25 m at 20, all at fjord/estuary heads or
  narrow entrances (too high in Juneau, the Salish Sea, Port Phillip; too low in the upper
  St Lawrence). Without gauges, a few head nodes are implausible: Cobequid Bay (MHWS 14.5 m above
  MSL, about the observed spring range), Bahia Lomas (15.5-16.3 m) and one Colorado-delta node
  (15.4 m); FES elsewhere in Minas Basin, the Strait of Magellan and the upper Gulf of California
  matches published ranges. Decide on a detection rule before FES levels go into forcing
  (`boundary_test/INPUT_ANALYSIS.md` §3, §8).
- **Boundary sources: why GTSM's tide is 7-8% too large.** S2 is +20% and M2 +6% against
  GESLA (FES: ~0%). Check against the GTSM v3 validation and the dataset documentation (radiational
  S2, SAL). Confirm the GTSM tide run's MSL reference epoch (data suggest 1986-2005 + an imposed
  ~2.6 mm/yr trend). COAST-RP inherits the tide excess, but its surge part is about 0.1 m too low
  against GESLA GEV fits, so the two partly cancel (§0.25). Replacing only the tide (H1) would
  lower levels that are already about 0.1 m low. Decide how the surge part is treated before H1.
- **FES extraction cache bug (fixed in `fes_tide_stats.extract_constants`):** pyTMD altered the
  cached atlas grid in place, so later extraction groups came back NaN (never wrong values). It
  cost 15 gauges / 6 GTSM stations in `levels_tides.py` (2 tide-set sites) and an unknown share of
  the ~13,600 "invalid" FES nodes in `.cleanup_baseline/boundary_test/fes_nodes.parquet`. Rerun
  `levels_tides.py` and `fes_tide_stats.py` before those outputs are used again.
- **Storm-tide product: run it on `<data_root>` and switch production** (implemented:
  `boundary_conditions.storm_tide_source: gfm_product` is the default; `src/storm_tide_product.py`,
  `preparation/prepare_storm_tide_product.py`; method and gauge validation in
  `boundary_test/INPUT_ANALYSIS.md` §8.4-8.5). The source drives the scenario levels
  (`prepare_boundary_conditions`), the eikonal seeds and static level, the volume cap's hydrographs
  (`boundaries.storm_tide_hydrograph_path`) and the SFINCS forcing shapes (`sfincs_tiles/gfm_config`).
  Done on `<data_root>` (2026-11-07): `run_preparation.py storm_tide_product
  boundary_conditions` without the TC mask, cache (~29 GB) under
  `processed_inputs/storm_tide_product/cache` for both machines; `WL_scenarios` holds the
  product's levels (marker `storm_tide_source.txt`; level + MDT + 2020 offset checked at all
  22,670 stations; the former files predate the 2020 offset, fig24); scenario configs
  re-materialized here. Left:
  1. re-materialize the scenario configs on Hydrax;
  2. Snakemake: the station caches re-run (their scenario NetCDFs are inputs) and with them every
     tile; then the SFINCS forcing, the fsf recalibration on the 498 tiles
     (`sfincs_tiles/generate_calibration_jobs.py stage1|stage2` on Hydrax), test 8 and the tile rerun.
  One processed_inputs tree serves every config of a data root; the deltas scenarios build their
  own WL_scenarios and station caches (`boundary_conditions.waterlevel_nc_dir`,
  `stations_cache_dir`) with `run_preparation.py boundary_conditions` and their config.
  Re-materialize the scenario configs on both machines (`materialize_configs.py`).
- **Storm-tide product: external review of decisions 1-3 (review brief, 2026-11-08).** Order,
  each step gated on the one before; the production rerun waits for steps 1-4.
  1. GPD shape cap: parametric bootstrap of the station shapes (`open_guesses.py shape_noise`).
     Gate: if a light tail reproduces the heavy shapes, replace the cap by a regionally pooled
     shape (~500 km, TC and non-TC pooled separately, station threshold and scale); score capped
     vs regional at gauges with > 60 y. Add a per-station 5-95% band above RP100 and a
     tail-uncertain flag (shape > 0.2 or cap binding).
  2. Cyclone mask: masked ETC fit + COAST-RP_TC scaled by a basin gauge ratio r_TC (N Atlantic,
     NW Pacific, N Indian, Australia/S Pacific; leave one basin out) against the double count, on
     median, MAE, 10-90% and the RP100 jump between neighbouring stations with and without an
     ERA5 landfall. Adopt if MAE within 0.02 m and spread and jumps smaller; else keep with a
     TC-coast flag. US coast: rescore against US-CoastEX (Morim et al., 2025).
  3. Gauge ratio r: open-coast calibration set (drop estuary/harbour/tidal-river gauges),
     multiplicative vs additive, median vs covariate fallback (shelf width, latitude, GTSM cell
     size) or 1 with a flag; leave-one-out on the 451 calibration and the 98 sparse gauges.
  Results (2026-11-08, `open_guesses.py shape_noise | tc_scale | tc_jumps | r_variants`, review brief):
  - 1: not noise. Stations with a TC part: 753 MLE shapes > 0.35 against 6 expected from a light
    tail at their storm counts (91 separate 5-deg cells); without a TC part 70 against 15. The cap
    question is decision 2.
  - 2: masked fit + COAST-RP_TC shifted by 0.24 m (fitted per basin, basin left out; 0.18 m WP):
    TC-dominated RP100 MAE 0.363 vs 0.361 m, 10-90% -0.64..+0.42 vs -0.59..+0.51; shapes > 0.35
    753 -> 69; RP1000 - COAST-RP p99 2.06 -> 1.16 m, max 8.4 -> 3.2 m; neighbour jumps unchanged;
    RP2 MAE (all gauges) 0.088 -> 0.104 m because the shift also lifts COAST-RP_TC's flat tide
    floor. Scaling instead of shifting is worse (MAE 0.413). No tapered shift or other device that
    exists only to improve the fit (user, 2026-11-08). Decided (user, 2026-11-08): mask on, no shift
    and no scale. Masked without a shift: TC-dominated RP100 median -0.165 m, MAE 0.391 m (double
    count -0.027 / 0.361 m); non-TC-dominated unchanged (0.164 vs 0.163 m).
  - 3: covariate fallback r = 1.03 x S10^-0.32 (GTSM RP10 skew surge, m; cap 2) where < 3 gauges
    within 500 km: sparse gauges RP100 MAE 0.226 -> 0.194 m, bias -0.11 -> -0.03 m; all 451
    0.163 -> 0.157 m. Fallback 1 worse; dropping gauges with S10 < 0.2 m no effect; additive
    offset +3 cm RP10 bias. The high ratios are open-ocean islands and Peru-Chile (S10 ~0.1 m),
    not estuaries. Decided (user, 2026-11-08): covariate fallback, fitted on all calibration
    gauges in `storm_tide_product.ratio_covariate`; the station's own GTSM RP10 skew surge sets it.
    Leave-one-out r MAE at the 197 sparse gauges 23% -> 15% (fig30c). It overshoots on calm coasts
    where GTSM is right: East Africa (Zanzibar r 0.79, Lamu 1.08, S10 ~0.24 m) gets r ~1.6, so the
    surge-signal uncertainty there is 0.59 m (fig29). Check the regional residuals of the power law
    after the rebuild.
  - 1950-2024 tail check (`open_guesses.py long_record`; all 23,211 stations rebuilt on 75 years,
    method unchanged; 1950-1978 store and FES basis in `.cleanup_baseline/storm_tide_product/
    open_guesses/long_record`): the cyclone tail stays. TC-part shapes > 0.35: 753 -> 737, the
    75-year median at those stations still 0.40; 245 drop out and 229 enter, so single storms set
    the shape (Hangzhou Bay, Pilbara RP1000 up to +3.2 m from 1950-78 storms). Without a TC part
    70 -> 33 (ETC heavy shapes mostly noise). Gauge RP100 MAE 0.195 (46 yr) vs 0.202 m (75 yr),
    TC-dominated 0.361 vs 0.364 m. Early/late skew RP10 median 1.00 (TC part 1.04, no TC part
    0.985): no pre-1979 storm deficit in ERA5. A longer record does not replace the cap at TC
    stations; justified options are the COAST-RP_TC tail (masked, decision 2) or a regionally
    pooled GPD shape. Decided (user, 2026-11-08): use the 1950-2024 record in production (store,
    FES basis and IBTrACS mask from 1950; IBTrACS before the satellite era is less complete).
    `storm_tide_product.ibtracs_path` is the full IBTrACS (`ibtracs.ALL.list.v04r01.csv`, 1842 on); the
    `*_materialized.yml` still name `ibtracs.since1980` until they are re-materialized.
  4. Tile interpolation: interpolate skew-surge levels and convolve with the local FES tide at
     the tile boundary, vs total-level IDW, on the stations whose current error exceeds 0.2 m.
     Coastline seeds are total-level IDW of the stations now, so an estuary never exceeds its
     nearest stations (Fundy: Cape Enrage MHWS 5.0 m forces Shepody Bay and Cumberland Basin).
     FES2022 (extrapolated grid) at coastline points: Hopewell Cape MHWS 7.6 m, Joggins 6.2 m
     (plausible), but Petitcodiac / Amherst Point 12.8 / 11.5 m (spring range 22-23 m, above
     Fundy's ~16 m maximum) and Rosyth 1.55 m below Leith 2.51 m: extrapolated cells in narrow
     estuaries are not usable as they are. Native cells do not help: `inputs/fes2022b/mask_fes2022B.nc`
     (0 native, 1 extrapolated) marks Amherst Point M2 8.4-9.3 m and Rosyth 1.15 m (Leith 1.80 m) as
     native. At 916 gauges, FES MHWS at the gauge vs IDW of the 5 nearest stations' FES MHWS: MAE
     0.061 vs 0.062 m, local closer at 51%; the 16 gauges where they differ by > 0.2 m split evenly
     (fjords: Juneau, Skagway FES 6-7 m against 2.7 m). Gauges sit near stations, so they do not
     test the estuary heads. GESLA's short records do: upper Fundy gauges agree with FES in open
    water and at Burntcoat Head (observed 0.1-99.9% range 15.2 m, FES spring range 16.1 m), while
    FES is too high in the tidal rivers (Hantsport 13.8 m observed vs 19.3 m; Moncton 8.3 m vs
    21 m). Some records are in feet (Five Islands, Diligent River), sparse (Burntcoat) or dry at
    low water (Moncton, Joggins). No GESLA gauge in the inner Forth. Next: the same check on all
    GESLA records, then a gauge-based correction of FES like r, and test 4 on top.
    All GESLA (first 2 years per record, M2 by least squares; 2,717 gauges after coverage >= 70%,
    no drying floor; `open_guesses/fes_check/fes_vs_gesla_all.parquet`): FES M2 MAE 0.12 m, 385
    gauges off by > 25%, FES at the gauge and IDW of the stations equally good (local closer 53%).
    Large errors in both directions: St Lawrence (Quebec, Ile aux Coudres FES 0.8 vs 1.8-2.0 m),
    Bangladesh (Khepupara 0.06 vs 0.87 m), Alaska/BC fjords, Ungava, Fundy tidal rivers. Gauge
    correction (median log gauge/FES M2 ratio of the other gauges within R, gauge left out):
    MAE 0.121 -> 0.099 / 0.089 / 0.095 / 0.103 / 0.116 m for R 10 / 25 / 50 / 100 / 200 km; at
    gauges with neighbours within 25 km 0.152 -> 0.100 m, 91 gauges worse by > 0.1 m. Feet
    records (old MEDS) still need a filter.
    Built: `src/tide_correction.py` in the product (25 km; `levels.parquet` tide_factor /
    tide_gauges), stage `open_guesses.py tide_correction` (2,373 usable sites: amplitude MAE FES at
    the gauge 0.185, current forcing 0.157, stations corrected 0.139, local corrected 0.133 m;
    feet filtered by a 20 m range) and `tile_interpolation` (test 4 at the 618 ratio gauges: the
    decomposition alone scores as the current IDW, RP100 0.195 vs 0.194 m; where the tide
    correction exceeds 10% (72 gauges) RP100 0.377 -> 0.332 m with corrected station tides, 0.350 m
    with the corrected local tide). fig25-fig28, input analysis section 9. The ratio gauges lie
    <= 10 km from a station; estuary heads are tested for the tide only.
    Decided (user, 2026-11-08): build the decomposition into the tiles. Built: coastline nodes
    (`src/coastline_nodes.py`, one per FES2022 grid cell of DeltaDTM coastline) appended to the
    product levels file; each node blends its knn nearest stations' corrected skew-surge models
    and convolves them with its own gauge-corrected FES tide; the seeds take IDW over stations and
    nodes together. Scored by `open_guesses.py coastline_nodes`. Open:
    - Nodes have no hydrograph: the volume cap takes the nearest station's, whose tide
      range can be smaller (estuary heads), so it stays near its peak too long there.
    - A node blends stations by distance only, across an isthmus too (Chignecto: Fundy and
      Northumberland Strait stations); the tide is the node's own.
  5. Global rerun with flags (tail-uncertain, TC-coast, fallback-r); test 10 afterwards revises
     the flagged stations. The 1950-1978 surge months are on `<data_root>`
     (`inputs/GTSM_storm_tide_hourly/storm_surge_residual`, all 900 months).
  6. Regionally pooled GPD shape (`open_guesses.py pooled_shape`): on 1950-2024 with the mask, each
     station's shape maximises the summed profile likelihood of the stations within 100 / 300 /
     1000 km (scale per station); stability 1979-2024 vs 1950-2024 and gauge scores against the
     cap. Result (mask also covers IBTrACS storms without any wind on record, i.e. most pre-1979
     SI/SP/NI tracks; the wind-only run is kept in `open_guesses/pooled_shape_wind_only`):
     shapes > 0.35 at stations with a TC part 753 (production) -> 6 (75 yr, masked, per station),
     0 pooled at 100-1000 km; without a TC part 32 -> 3 (100-300 km). Change of a station's shape
     from 1979-2024 to 1950-2024 (|full - late| p50 / p90): 0.06 / 0.16 alone, 0.04 / 0.11 at 100 km,
     0.02 / 0.08 at 300 km, 0.02 / 0.05 at 1000 km. Cap and no cap score the same (<= 3 mm); pooling
     does not change the gauge scores (RP10-100 MAE within 3 mm), so the radius rests on stability.
     Masked without a shift, TC-dominated gauges: RP100 median -0.16 m, MAE 0.389 m (production
     -0.03 / 0.361 m). Decided (user, 2026-11-08): pool at 300 km, drop the cap, and shift the
     COAST-RP_TC levels per cyclone basin (test 2's basin fit, 0.18-0.25 m) with the mask on.
  Built into production (`storm_tide_product`, `prepare_storm_tide_product`; not yet run): fit on
  1950-2024 (the 1950-1978 store `gtsm_surge_stations_1950_1978` and a 1950-2024 FES basis in the
  cache), IBTrACS mask at stations with a COAST-RP TC part (`tc_hours`), shape pooled at 300 km
  over all stations except the GTSM-QA ones (`shape_profiles.parquet`, `pooled_shapes`; TC and
  non-TC pooled together, as `pooled_shape` tested it), no cap, COAST-RP_TC + the fitted shift of the
  station's basin (`station_basins`), flags `flag_tail_uncertain` / `flag_tc_coast` /
  `flag_fallback_r` in `levels.parquet` and the levels file. Open:
  - Basin shifts refit in the build (user, 2026-11-09; `prepare_storm_tide_product.tc_shift_fit`,
    `stp.loo_basin_fit`, written to `tc_shifts.csv` / `tc_shift_gauges.parquet`): the
    TC-dominated gauges' stations rebuilt as in production (1950-2024, mask, pooled shape, r
    without the gauge) at trial shifts 0-0.4 m on the raw COAST-RP_TC, against the gauge's own
    skew-surge convolution at RP100 (`gauge_rp100_m` from `stp._ratio_site`). Differences from
    test 9's reference (`surge_correction.py gauge_gauge_rp100_m`): gauge set = the build's ratio
    gauges (>= 20 good years since 1979, GTSM point <= 10 km) instead of `site_sets.extremes`;
    gauge tide from the build's own harmonic fit (`gauge_constants.npz`) instead of
    `gesla_harm`; years = gauge years with GTSM-on-FES coverage instead of GTSM-own-tide
    coverage (both 1979-2024, >= 15 years); station class from the gauge's COAST-RP station
    instead of `extremes.parquet`; station tides carry the gauge tide correction. Check the
    fitted shifts against test 2's 0.18-0.25 m after the rebuild.
  - Flags (decided, user 2026-11-09): tail-uncertain = the pooled shape used > 0.2; TC-coast = a
    COAST-RP TC part (`tc_dominant_rp*` is also in `levels.parquet`); fallback-r = fewer than 3
    gauges within 500 km. Nodes: own shape and TC part, fallback-r if any blended station has it.
  - Not built: step 1's per-station 5-95% band above RP100.
  - Gauge ratios r stay on 1979-2024 (the gauge GTSM store and hourly basis); only the station
    fits use 1950-2024.
  - `level_product_gauges.GaugeCheck` (the baseline of every `open_guesses.py` stage) still builds
    1979-2024 without mask, pooling or shift, and now without the cap.
  - After the rebuild: refresh the §8.4 numbers in `boundary_test/INPUT_ANALYSIS.md` (Against
    COAST-RP, at the gauges), which describe the 11-07 build; check the run time of the second
    station pass (shape profiles).
- **Storm-tide product: decisions taken as estimates (open questions; tested in
  `boundary_test/INPUT_ANALYSIS.md` §8.6, fig19-fig23).**
  - TC mask with COAST-RP_TC shifted per basin (decided, review steps 2 and 6 above). Retest it
    (`boundary_test/open_guesses.py tc_mask`, `tc_scale`) when test 10 replaces the TC part.
  - Interpolation: `knn` 5, `idw_power` 3 (config default now; leave-one-out RP100 MAE 5.7 cm
    against 7.0 cm for k 15 / power 2, fewest stations off by > 0.5 m). The test predicts a station
    from neighbours farther away than a coastline cell's, so it overstates the error; the ranking
    should hold.
  - Along-water interpolation (`src/along_water.py`: water-path distance, built and unit-tested,
    never wired or scored): most of the 73 stations > 1 m off the k 5 prediction sit across
    headlands, at estuary heads or in sparse macrotidal basins, where a water-path distance would
    help. Score it with the same leave-one-out test in those regions before wiring it.
  - High waters (`skew_surge.high_waters`): a maximum in the lowest quarter of the 25-h range with
    a prominence < 10% of it is a low-water bump, not a high water (Ungava: largest skew surge
    4.5 -> 0.8 m). Test 9 rerun: dropping every weak maximum instead scores 5 mm better at RP100
    (MAE 0.168 vs 0.174 m, 451 calibration gauges) but also drops real lesser high waters of
    mixed tides; the low-band rule changes 26 gauge ratios by > 0.05 (the all-maxima rule 77).
    Weak maxima in mixed / diurnal tides (Sandakan, Kapingamarangi) carry part of GTSM's largest
    skew surges: GTSM's RP10 skew surge at Sandakan halves with either rule, the gauge's does not.
  - Gauge ratios without GTSM's own tide: production fits r on gauge vs GTSM-on-FES skew surges
    and takes the common years of those two series; test 9 also required GTSM's harmonic tide
    (`gtsm_harm`) and its years. The port's gauge set may differ by a few sites.
  - GPD shape: no cap, pooled at 300 km (decided, review step 6 above). The gauges cannot tell
    caps apart (RP100 MAE 0.215-0.217 m from none to 0.2). Above RP100 nothing checks the tail;
    test 10 (STORM-forced GTSM) is the check for the cyclone tail.
  - GTSM despike (|residual - 5-h median| > 2 m; >= 5 jumps > 2 m -> COAST-RP levels, 15
    Arafura stations): kept; 3-5 jumps give the same 15, and 1 m would catch real North Sea
    surges.
  - FES version rule and its growth (`tide_prediction.consistent_version_flag`): right wherever
    a gauge checks it (Juneau, Skagway, Port Alberni, Vardo, Le Crouesty, Karachi, Kukup, Port
    Stanley; Sao Marcos resolved: Ponta da Madeira 2.62 m inside the bay supports FES2014 at the
    outer stations). One wrong flag: id_coast_glob_11746 at the Saguenay mouth (Tadoussac gauge
    2.18 m, FES2022 2.65 m, FES2014 1.38 m). Option: apply the gauge veto to the rule itself, not
    only to its growth. 41 flagged stations have no gauge within 150 km; Khambhat and Incheon are
    real macrotidal gulfs where neither atlas is checked.
  - No gauge override of the levels; r carries the gauges' information only through the surge.
  - The hydrographs of the 15 COAST-RP-fallback stations are Gaussian on the FES tide.
  - Hydrograph maxima off time 0 (3.2% overall, 3.4% at RP100; 59% one day away, 20% one
    tidal cycle): a neighbouring high water of the diurnal inequality or spring-neap cycle is
    higher than the centre one; median excess 1.6 cm, 99% < 21 cm. Kept: the maximum is the RP
    level, which is what SFINCS and B use; recentring the window on the maximum would only be
    cosmetic.
- **Storm-tide product: external review (`<data_root>/inputs/Storm-tide product review.md`).**
  Plan; each phase is one session, decisions wait on phase 1.
  0. Code and brief done (failed stations marked and counted, NaN-aware `running_mean`, event
     selection relative to the record). Build A = the `product` step of `hpc/plans/hydrax_rerun.yml`
     on Hydrax (overwrites the 11-07 product and WL_scenarios; the 11-07 build is kept in
     `.cleanup_baseline/storm_tide_product`). Never build locally while it runs: shared cache.
     Phase 0 is on Hydrax (1b3fc5a); it is in build A only if the product job started after the
     pull: `hydrograph_info.parquet` n_events at RP1000 is 2 everywhere with it, 3+ without.
  1. Rescore build A: align `level_product_gauges.GaugeCheck` with production (1950-2024, mask,
     pooled shape, basin shift, tide correction, r left out); 618-gauge levels and 698-gauge
     hydrographs (`generator_validation.py`), by region and tidal class.
     GaugeCheck builds from production's inputs (in-sample parity with levels.parquet: 0.00 m); the
     11-07-base stages of `open_guesses.py` pass OLD_BASE explicitly.
     Levels done (`.cleanup_baseline/phase1_build_a`, r and tide factor left out): RP100 MAE 0.219 m
     (11-07: 0.217, COAST-RP 0.298), RP2 0.099 (0.088); TC-dominated RP100 bias -0.044 (COAST-RP
     -0.247). Better in ENA, NPO, EPO, WNA, SPO; worse in NWN (RP100 0.339 vs 0.252), EAS (0.209 vs
     0.172), NEU (0.181 vs 0.155), WCE, SEA (bias +0.145). Attribution (`open_guesses.py
     ingredients`, `.cleanup_baseline/phase1_build_a/open_guesses/ingredients`), one ingredient out:
     TC shift raises RP2 at stations with a TC part (MAE 0.102 -> 0.080 without; SEA, SPO, EPO) but
     is needed at RP100 (TC-dominated bias -0.044, -0.134 without); tide factor costs NWN (RP100
     0.339 -> 0.279 without) and WCE (0.149 -> 0.115), helps WNA (0.172 vs 0.244), ENA, NZ, SAU;
     IBTrACS mask costs EAS (0.209 -> 0.173 without); 1950 record costs NEU 1 cm (0.171 on 1979);
     pooled shape < 1 cm everywhere. NEU's remaining gap to 11-07 (0.155) is none of the four.
     Hydrographs done (`generator_validation.py --record-cache`, tags _1979 / _1950): the 1950-2024
     record changes the generator_smooth overflow ratios by <= 0.09 and no tidal class's pass_overflow
     except (0,1] m RP10 (ex075 0.90 -> 0.89, at the tolerance); 1-20 m coasts stay 15-25% short.
     Phase 0's selection now scores all 698 sites at RP25-100 (296 site x RP rows had < 2 events).
  2. Cached-data diagnostics (new `open_guesses.py` stages): r vs S10 and vs independent
     covariates (GTSM point depth, shelf width, tidal range) + LOO of the fallback options; r at
     RP2/10/50 at long gauges; steric seasonal gap at ~50 gauges (gauge monthly climatology vs
     FES Sa+Ssa vs GTSM); mask loss (annual maxima masked, ET track points) and despike loss near
     tracks; TC shift bootstrap per basin from `tc_shift_gauges.parquet`; GPD by HW-height tertile.
     Done (`boundary_test/review_diagnostics.py`, `.cleanup_baseline/phase2`, gauge-left-out scores):
     - Basin shift: own-basin fits differ (WP 0.26, NA 0.09, SP 0.26, SI 0.13, NI 0.03 m); left out,
       each basin gets the others' (WP 0.14, NA 0.25). Bootstrap 90%: WP own 0.20-0.29, NA own 0-0.31.
     - TC raise forms (fit at RP100, TC-dominated gauges): shift raises RP2 everywhere (TC-part MAE
       0.080 -> 0.104/0.112); a scale of COAST-RP_TC above its RP2 floor leaves RP2-10 unchanged; own
       basin it zeroes RP100 bias (+0.011) but widens RP50-100 MAE (0.370 vs shift 0.336); basin left
       out it inflates NA (ENA RP100 +0.22). EAS RP100 bias: -0.082 left out, +0.009 own-basin shift.
     - Mask: ET points are 0.1% of masked annual maxima in EAS (12% ENA); a mask without them changes
       no score. The mask drops 23% of EAS annual maxima; EAS's gap is the left-out shift, not ET.
     - Tide neighbours: along water (GEBCO 15") fixes NWN (RP100 0.339 -> 0.236) and WCE (0.149 ->
       0.124) but fails where GEBCO disconnects inlets (Bamfield +0.83 m, WNA 0.172 -> 0.212); over
       2,373 tide gauges amplitude error 16.2% vs 15.5% production; FES-amplitude similarity x1.2 15.1%.
     - r: r_rp50/r_rp10 median 1.01-1.04, r_rp2/r_rp10 0.97-0.99 (p10-p90 at >= 40 y 0.92-1.11).
       Independent covariates are weak (|Spearman| <= 0.15 for depth, shelf, range; S10 -0.58);
       fallback LOO at the 98 isolated gauges: power law on S10 0.26 ln r MAE, + covariates 0.24,
       median r 0.45, r = 1 0.56.
     - Surge-tide independence: q99.9 skew surge top/bottom HW tertile 0.92-0.96 at gauges (GTSM on
       FES 0.80-0.94); level bias by tidal-range class stays within +-4 cm (phase 1).
     - Seasonal gap (gauge minus GTSM monthly cycle at the annual-maximum months): median +2.8 cm,
       p90 +8 cm; EAS +7, WNA +7, SEA +5 cm. FES Sa+Ssa at those months is ~0 (no gap filled by them).
     - Despike: 0 hours dropped within the IBTrACS mask hours at 9,232 TC-part stations (1 hour away).
  3. Decide, then build B and rescore against A by region:
     - TC raise, scored with every TC-dominated gauge within 300 km of the scored gauge left out of
       the fit (review_diagnostics basin_fit_cv; TC-dominated RP100 bias / MAE): no raise -0.131 /
       0.362; shift basin left out (production) -0.032 / 0.353; own basin 0.017 / 0.354 (in sample
       0.336: the gain is overfit); one value over all basins (0.22 m) -0.005 / 0.353; surge scale
       0.016 / 0.393 own basin, -0.008 / 0.436 all basins. Proposed for B: one shift over all basins
       (WP 0.14 -> 0.22, NA 0.25 -> 0.22, others ~unchanged; EAS RP100 bias -0.068 -> -0.035).
     - Tide neighbours along water outside the OSM land polygons (100 m cells, 25 m sub-cells): tide
       amplitude error over 2,373 gauges 15.5% (= production; GEBCO 16.2%); RP100 MAE all gauges
       0.219 -> 0.216, NWN 0.339 -> 0.277, WNA 0.172 -> 0.158 (GEBCO 0.212), WCE 0.149 -> 0.139; no
       region worse by more than 0.004. GEBCO gains more in NWN (0.236) and at spring range > 4 m
       only by cutting inlets. Proposed for B: OSM along water.
     - Build B is production (one all-basin shift 0.223 m; OSM through-water tide neighbours).
       Rescored (`.cleanup_baseline/phase3_build_b`): RP100 MAE 0.219 -> 0.215 m, TC-dominated bias
       -0.044 -> -0.001, EAS RP100 bias -0.082 -> -0.020, NWN 0.339 -> 0.278; RP2 at TC-part
       stations +0.040 -> +0.048 (EAS RP2 MAE 0.060 -> 0.075, SEA 0.170 -> 0.199). Written up in
       INPUT_ANALYSIS.md §8.7, tables in input_analysis_data/gauge_validation/, figures
       docs/gauge_validation_*.
     - Seasonal gap: not in B (a few cm against RP100 MAE 0.22 m; r absorbs part of it at gauges);
       revisit if B leaves negative RP100 bias in EAS/WNA/SEA.
     - No change indicated: ET in the mask, r rule and fallback, despike, surge-tide independence.
  4. Node hydrographs for the volume cap and node levels at the
     SFINCS boundary; test one Fundy tile against GeoNB.
  5. National design levels (WBI, CFB, Daigle 2020) in the level validation, if data available.
- **Per-RP hydrograph generator** (`src/storm_tide_hydrograph.rp_hydrograph`, generator_smooth;
  INPUT_ANALYSIS.md §8.3): its flood volume behind the test 11 sills is within 10% of real events
  at RP 2 and 10, although it falls short on overflow above 0.9 x peak (-20 to -40% on 2-4 m and
  >4 m coasts, never over). Known, not pursued: RP 2 T(0.25) ~30% short (costs 1-9% flood
  volume); the low microtidal troughs belong to GTSM's surge deficit (test 9). Against COAST-HG
  (fig18) its peaks are 2-4x wider (median T(0.25) 12 vs 6 h at RP100), which lowers B's
  multiplier.
  - Rescored on production's 1950-2024 annual maxima: overflow ratios within 0.09 of 1979-2024
    (review plan, phase 1).
- **FES version rule** (decided, INPUT_ANALYSIS.md test 6, §8.2): FES2014 replaces FES2022 where
  the two atlases' MHWS differ by the ratio and minimum difference of
  `tide_prediction.version_flag`; it reaches production through the product's levels. How far a
  gauge value reaches is undefined. Moderate inlet errors (0.25-1 m) stay uncaught.
- **Rerun after the 2020 baseline offset** (`boundary_conditions.slr_baseline_offset_m`, 0.049 m
  regionalised): `run_preparation.py boundary_conditions`, then every tile simulation and the
  analysis. Until then `boundaries.static_station_levels` raises on the old MDT station file.
  The SFINCS calibration runs predate the offset (forcing ~5 cm lower); recalibrating fsf should
  use regenerated forcing (`boundary_test/INPUT_ANALYSIS.md` §7).
- **Bangkok exposure grids predate the WorldPop R2025A switch:**
  `<data_root>/bangkok_chao_phraya/merged_results/chunks/exposure_{population,geogunit}_grid_*.tif`
  (4 chunks, written 2026-10-08) are on an older WorldPop grid (origin x -180.00125, nodata -3.4e38)
  with different counts than the catalog's `population` file (R2025A, 2026-10-13; origin -180/84,
  nodata -99999). Catalog paths are no Snakemake inputs, so nothing reran. Rerun
  `prepare_exposure_grid_chunk` and the Bangkok analysis; the nodata note at
  [analysis/_common.py:75](analysis/_common.py#L75) then describes the old file only.
- **Return periods above 250 y: tail of the storm-tide product.** COAST-RP grows by 0.11 m per decade
  of RP up to RP100 and 0.083 m from RP500 to RP1000 (median of 22,670 stations); RP1000 - RP100 is
  0.79 x RP100 - RP10 (0.72 above 30 deg latitude, 0.94 below; < 0.5 at 16% of stations). The ETC
  tail extrapolates ~40 y of ERA5 by 25x, and the surge correction is validated to RP100 only.
  Keep RP250-1000 (EAI tail term, FLOPROS standards above 250 y) but flag them as extrapolated;
  extend `surge_correction.RPS` to 1000 and compare the convolution's GPD tail against COAST-RP's.
- **Open input-assessment questions** (FES-tide recombination of COAST-RP, surge deficit, FES
  basin-head rule, TC hydrograph source; absolute MSL + MDT deferred): `boundary_test/INPUT_ANALYSIS.md` §8.
- **COAST-RP at TC-dominated stations** is 0.2-0.25 m below GESLA GEV even with its TC
  component (Japan/E Asia, US Atlantic+Gulf); GESLA records may also undersample TCs.
  Test 9 answers it: the skew-surge ratio correction halves the RP10 bias there but leaves RP100
  at -0.10 m (MAE 0.32 m), so TC stations need the STORM-based route of test 10.
- **fsf grid between 7.5 and 9:** the optimum may lie between the tested values (bias crosses 1
  near 8.7). Refine only if the bias matters more than the last 0.005 CSI.
- **HPC calibration tooling does not use the static level:** `sfincs_tiles/run_calibration_models.py` calls
  `flood_depth_dense` without the static level, so stage-1/2 calibration results describe the
  old physics. Wire it when `sfincs_tiles/` may be touched.
- **`run_eikonal_dag.py` OOM tile split:** `tile_split.split_tile` reads the mask from
  `model_outputs/<tile>/inputs`; with `preprocessing_inputs_dir` set it raises FileNotFoundError
  instead of splitting. Pass the inputs dir if splits are needed in production.
- **Permanent inundation p = 1 anchor:** implement with the static-flood extent of the
  two-component solve (flood_depth_dense diagnostic `n_static_wet_cells` only counts it now).
- **Tide in the static level:** decide later whether S = MDT + SLR (current choice) should also
  include a tidal high water (MHHW). Needs a tide dataset (GTSM tide statistics or FES2014); COAST-RP
  cannot separate tide from surge.
- **`protection.default_rp: 5`** for geogunits without FLOPROS values vs the RP2 minimum: keep 5?
- **Flood-fraction rule never exposes saturated cells:** where the design event already floods the
  whole cell (ff = 1), no larger event or SLR can exceed the design flood fraction, so the cell stays
  protected forever. Bangkok case: 33% of the population in the design floodplain sits in such cells.
  Production uses this rule; the water-level rule does not have the flaw.
- **Water-level rule + binary breach is harsh under SLR:** over all COAST-RP stations the median RP100
  standard drops to "fails every year" by ~0.25 m SLR (RP1000 by ~0.4 m), and a defence then counts
  as fully breached. Bangkok: protect at the +1 m design equals no adaptation from +1.5 m. Freeboard
  or an overtopping volume would soften this before the water-level rule is adopted.
- **SLR fingerprints scale vertical land motion with global SLR (production issue, left as is for
  now):** `prepare_boundary_conditions.compute_slr_fingerprints` takes the nearest AR6 point within
  1 deg (tide gauges included), whose 2100 total relative SLR contains VLM, and scales it by T / GMSL.
  Upper Gulf of Thailand stations (13.46 N, 100.2-100.7 E) get 5.16 m at T = 1.5 m; the global
  0.1-99.9 percentiles are -3.9 / +4.3 m. Affects both propagation variants.
- **Materialized configs on the cluster:** re-materialize after pulling (new keys `protection.rule`,
  `protection.minimum_rp`, `flooding.slr_propagation`, `boundary_conditions.coast_hg_path`, new paths).
- **Cluster runs (not planned for now):** SFINCS at +1 m / +2 m SLR (benchmark for 1a) and at
  RP10 / RP1000 on ~100 tiles (transferability, critique 1b; RP100 COAST-HG shape
  shifted to each RP peak).

## Open methods questions

- **TC hydrograph shapes**: the code uses none; the product on `<data_root>` (23 November) still has the donor-gauge / Gaussian shapes. Rebuild the product's hydrographs; levels do not change. Affected: the `*_cap` variants (off in production) and the SFINCS forcing; the size of the effect on the friction calibration is not measured. STORM-forced shapes (test 10) remain open.
- **Hydrograph generator, earlier 1979-2024 run still read by**: `boundary_test/sill_experiment.py:183`, `boundary_test/surge_tail_check.py:65` (`generator_*` without the `_1950` tag). fig31 needs the rebuilt product's durations (no TC shapes).
- **IJsselmeer and Markermeer are ocean-coded and connected to the North Sea in the native mask**
  (tile 1677 `inputs/mask.tif`: code 1, same 8-connected ocean body as the North Sea and the
  Wadden Sea). The eikonal coastline (`flood_model.coastline_mask`) therefore seeds the lake
  shores at storm-tide levels (~3.6 m RP100), as if the Afsluitdijk and Houtribdijk were open.
  Find where the bodies connect (a diagonal leak across the dam or a sluice gap) and whether
  other dammed lakes are affected (Haringvliet, Zeeland, Thames barrier) before the production run.
  Found by `sfincs_tiles/build_coast_forcing.py smoothness` (findings_coast_boundary.md, stage 0b).

## Figures needing a pass under the new "Figures (deliverables)" rules

- **`docs/flood_variant_comparison.png` reconciled with the global `CLAUDE.md`'s "Figures
  (deliverables)" section**: elevation uses Greens, depth uses Blues, friction uses
  Oranges - single-hue sequential ramps, one fixed per variable in `_figure_style.py`
  (the section 9 "Colour" rule was loosened to explicitly allow these, not just
  viridis/cividis/Crameri/cmocean, after the first pass picked viridis/cividis and that
  read as actively worse here - DEM in particular needs green/brown-like low/high, not
  dark-purple-to-yellow). Saved as PNG (300 dpi) + PDF (fonts embedded) at a fixed
  180 mm width via the new `_figure_style.apply_style`/`save_figure` helpers. One
  deliberate, documented override remains: `SHOW_COLORBARS = False` in the script skips
  the rule's "one shared colour bar per group of panels" in favour of the discrete
  0.20 m bands plus point-annotated values already in place - flip it to `True` to
  render the default shared colour bars instead (plumbing is in place but not visually
  tuned, since it's off by default).

- **`src/map_style.py` moved to `analysis/_figure_style.py`**, and its panel-lettering
  function renamed `draw_panel_letter` -> `panel_letters` (every call site updated, ~60
  of them in `input_analysis/make_boundary_forcing_figures.py` alone; the alias in
  `validation/plot_agreement_map.py` renamed `_draw_panel_letter` -> `_panel_letters` to
  match) - both now match this project's CLAUDE.md "Style module" line. `ruff check .` and
  `pytest -m "not needs_data"` both pass. `add_land` (same CLAUDE.md line, "maps always show
  land in light grey") still doesn't exist - no map figure currently calls it;
  `LAND_COLOR`/`draw_caption_box` cover the same convention by hand today.

- **`MEASURE_COLORS` (`plot_timeseries.py`, `plot_extended_pathways.py`) vs
  `MEASURE_PAIR_COLORS` (`plot_custom_pathways.py`) give the same measure name a different
  hue** ("avoid" is green in one, blue in the other) - `MEASURE_PAIR_COLORS` deliberately
  frees up small/large intensity as a second colour dimension, so reconciling the two needs
  a decision (merge the hues, or accept two measure-colour identities for two different
  figure families), not a mechanical fix. Documented as an open comment in
  `_figure_style.py`; not resolved.

- **`boundary_test/site_sets.py` still defines its own `GRID`/`INK`/`MUTED`/`_style`/`_save`**,
  now duplicating `_figure_style.py`'s `GRID`/`INK`/`MUTED`/`style_axes_muted`/`save_figure`
  (the latter gained `_save`'s Windows-retry-on-OSError loop).
  `input_analysis/make_boundary_forcing_figures.py` was switched over to the `_figure_style`
  versions; `boundary_test/msl_sensitivity.py` still imports the local ones. `boundary_test/`
  is a separate sub-tool, out of scope for this pass - left as-is, not reconciled.

- **`sfincs_tiles/plot_validation_results.py` (7 figures), `plot_worst_tiles_panel.py` (2),
  `plot_depth_accuracy.py` (1) were brought up to the figure rules (180 mm, `panel_letters`,
  `write_caption`, frameless legends, shared colour scales/axis limits, `RdYlGn` -> viridis
  for CSI) and verified with synthetic data matching their real input schema, but the real
  production PNGs under `<data_root>/figures/sfincs_runs/calibration_roughness_SFINCS{,_dedup}/`
  are still the stale October renders** - `compute_variant_metrics.py` (needed to rebuild the
  missing `variant_runs_{per_tile,pooled}.csv`/`variant_selection.json`/
  `variant_runs_depth_accuracy.csv`) fails: the per-tile `calibration_result.json` files on
  this data root store results directly under `eikonal`/`bathtub` keys, not the `runs: {run_key:
  {...}}` structure `run_tables`/`pooled_depth_joint` now expect - an old schema, from before
  some since-unidentified refactor. Regenerating the real figures needs either a schema
  migration or an actual model rerun on these ~1000 tiles; out of scope for a figure-styling
  pass. `select_calibration_tiles.py`'s 2 figures, by contrast, *were* regenerated for real
  (their inputs - `tile_selection.gpkg`, `candidates/candidate_funnel.csv` - are current).

## Known behaviour

- `friction_scale_factor` (config.yml) is a bare per-metre rate, rescaled by a tile's own
  `pixel_size_m` (eikonal_runner.py) - production 0.25 x 30 (DeltaDTM) = 7.5 effective, with
  correction B. Outputs kept as computed at effective 9.0 (deltas, bangkok_chao_phraya; pinned as
  0.3) and effective 30.0 (calibration_500_tiles; pinned as 1.0) predate this rescale and are
  unaffected by it (always 30 m tiles); each config says so.
- A hop>=1 triple whose neighbour output is missing fails without writing output. Local multi-hop
  `snakemake simulate` / `run_eikonal_dag.py` can therefore fail when Snakemake schedules a hop-1
  tile before its neighbours (the rule does not declare neighbour inputs); rerun, or run wave by
  wave as `run_delta_floodmaps.py` does.

## Local-input validation (branch `local_input_validation`)

Plan: run the eikonal model with local high-res inputs (England first) against the same
tile grid as the global-input run, to separate model skill from input-data skill. Sections
1-2 done; Section 3's core mechanism done; Section 4 done (preprocess verified end-to-end
for all 15 fine tiles, both configs); Section 5 (England, boundary-forcing bridge through
scoring) done for the Isles of Scilly + Wash hop test. Section 6 (Wales, Severn Estuary
sample) done. User's stated replication order: Wales, then Scotland, then SF Bay/New
Brunswick - Section 7 (Scotland) started then PAUSED before any simulation (boundary-forcing
approach superseded, see Section 7); New Brunswick skipped for the same reason (user,
2026-11-06: "New Brunswick is actually the same case" - also a boundary-only local swap).
Section 8 (SF Bay, Alameda County sample) scored, with a real methodological caveat on the
depth-error numbers - see Section 8.

**Section 1 `[ASSERTED]` items in `data_catalog_local_input.yml` - NEEDS VERIFICATION:**
- `ea_coastal_design_sea_levels`: the "Copyright Associated British Ports 2010-2014" access
  constraint on the dataset page may restrict redistribution of derived outputs - not checked.
- `wales_lidar_dem`: RESOLVED (2026-11-06) - read `LiDAR_Guidance_2018.pdf` directly (the
  Read tool handles PDFs natively; no poppler-utils needed). Confirms ODN ("elevations
  recorded above Ordnance Datum Newlyn") and OGL ("we publish the data under the terms of
  the Open Government Licence") - both now set `native_datum: native`/`source_license` in
  the catalog entry, `[ASSERTED]`/NEEDS VERIFICATION markers removed.
- `sf_bay_lidar_dem`: source_license asserted as US public domain, not confirmed against this
  product's own terms page.
- `new_brunswick_sea_level_rise_reports`: vertical_reference asserted as CGVD2013 (matching
  the existing benchmark entry) and source_license, both unconfirmed against the two source
  PDFs; source_version needs each PDF's own publication date; the extraction script itself
  does not exist yet (re-check `review-critiques`'s `boundary_test/` for reusable PDF/tide
  tooling before writing one).

**Section 3 (vertical datum bridge to GOCO06s) - done:**
`src/vertical_datum.py`'s `compute_vertical_datum_offset`/`_at_points` (closed `DATUM_BRIDGES`
registry: `egm2008`, `odn_osgm15`; anything else raises `NotImplementedError`), wired into
`extract_dem`'s new `native_datum` parameter. `geoid_goco06s_absolute.tif` cached in
`inputs/ICGM/` (rule `compute_goco06s_absolute_raster`). Sign convention for `odn_osgm15`
confirmed against PROJ's own registered `EPSG:4937->5701` transform (3 points: London,
Liverpool, Portsmouth - offsets -1.12/-0.94/-1.45 m, N_OSGM15 and N_GOCO06s both ~45-53 m,
physically plausible). Regression tests: `tests/vertical_datum_validation/`.

**Section 3 - a real bug found and fixed (2026-11-04):** the EA WCS service's "no survey
coverage here" response (e.g. a 5km square entirely over open sea) is an all-zero raster
with NO nodata tag at all, not a properly nodata-flagged empty raster -
`preparation/ea_coastal_dtm.py`'s own comment wrongly assumed uniform nodata tagging across
every downloaded tile. This affected not just any future conversion script but the
production `dtm_1m_2022_coastal.vrt` itself (confirmed by inspecting its XML: GDAL's
per-source `<NODATA>` override only masks pixels equal to the real tiles' sentinel, not a
degenerate tile's literal 0.0) - so `england_lidar_dem` was silently exposing ~35% of
England's coastal tiles as a fake near-zero "underwater plain" to any reader. Fixed:
`mosaic()` now drops any tile whose band has no nodata value set before building the VRT;
regenerated `dtm_1m_2022_coastal.vrt` on `<data_root>` (3661 real tiles kept, 1944 dropped).
Source `.tif` tiles themselves untouched.

**Section 3 - output products done (2026-11-05):**
`preparation/convert_england_dtm_to_goco06s.py` (opt-in `run_preparation.py` step
`england_dtm_goco06s`) converts the corrected VRT's 3660 real tiles one EA 5km tile at a
time: full-res (1m) GOCO06s-referenced DTM + mosaic VRT (`lidar_dem_goco06s/dtm/`,
`england_dtm_goco06s.vrt`, 207 GB on `<data_root>`), and a 100m block-mean-coarsened diff
raster + mosaic VRT (`lidar_dem_goco06s/diff/`, `england_dtm_goco06s_diff.vrt`, 49 MB -
the offset is smooth at GOCO06s's own ~67km half-wavelength, so a full-res diff would be
pure storage cost with no extra signal) plus a `README.md` recording the formula and grid
versions. Diff range over all valid cells: -1.781 to -0.373 m, mean -1.027 m - smooth,
decimetre-to-~1m order, no step-edge artefacts, consistent with the 3-point spot-check.

**Section 3 - still open:**
- `navd88_geoid18` (SF Bay) deliberately not implemented - needs the mandatory NAD83(2011) ->
  ITRF2014 Helmert shift (~0.5-1m in California) the plan's doc flags as non-negligible.
- The EA boundary-shapefile point bridge has its sampling primitive
  (`compute_vertical_datum_offset_at_points`) but the actual script reading the shapefile and
  excluding Stornoway/Lerwick/St Mary's is Section 5's `cache_local_waterlevel_stations.py`,
  not written yet.

**Section 4 (tile subsetting + per-tile dem_source) - done (2026-11-05):**
`preparation/build_england_validation_tiles.py` selects production tiles intersecting
England's dissolved `coastal_tiles.gpkg` footprint, closes over hop dependencies
(`select_country_tiles._hop_distance_closure`, unmodified) -> 28 tiles, all hop 0, 0 pulled
in - and writes `processed_inputs/mask/validation/england_local_tiles.gpkg` (shared by both
`england_local_input.yml`/`england_global_input.yml`, so the comparison stays
apples-to-apples per D5) plus `england_dem_source_manifest.csv` (28 `england_lidar_dem`, 0
`deltadtm` - no hop-dependency tile was pulled in here). Snakefile loads the manifest once
(`_dem_source_for_tile`/`_dem_source_meta_for_tile`, reading `native_datum`/`pixel_size_m`/
`hybrid_grid_raster_path` from the resolved dem_source's own catalog meta - never three
independent values that can drift apart); wired into `extract_dem`'s and `run_eikonal`'s
`params:` in `preprocessing.smk`/`simulation.smk`. `extract_dem_mask`/`compute_friction`
unchanged (mask stays global `deltadtm_mask` always, Section 4b - no new
mask-reconciliation code needed, extract_dem's existing nodata-aware gap-fill already does
the right thing cell-by-cell). `get_data_catalog`'s list-of-paths support (Section 1) needed
one more fix: the Snakefile's own `_data_catalog` build did `os.path.join(workflow.basedir,
<string>)`, which raises on a list - now maps over the list first. Verified: both
`england_local_input`/`england_global_input` dry-run to the identical 1401-job plan (28
tiles) on the identical `tile_grid.path`; `england_lidar_dem`'s catalog meta resolves
correctly through the merged two-catalog list (`native_datum=odn_osgm15`, `pixel_size_m=1`,
`hybrid_grid_raster_path` formats to the real path); `deltadtm` falls back to
`egm2008`/`30.0` with no such meta key.

**Section 4 - investigated, not a bug (2026-11-05):** `coastal_tiles.gpkg` lists 6290
candidate 5km tiles but only 5604 `.tif` files exist on disk (3660 real + 1944 degenerate);
686 candidates were never downloaded at all (604 of them inside the 28 selected production
tiles). Live-tested the EA WCS service directly: 18/18 sampled "missing" tiles return an
identical, reproducible HTTP 500 "Internal server error" right now, while known-good tiles
and `GetCapabilities` succeed normally interleaved with them - ruling out a transient
network blip or an old crashed run. Mapping the 686 against the candidate footprint shows
they trace a thin ring along the buffer polygon's own outer/inner perimeter (`coast.boundary
.buffer(30000)` is a ~60km-wide band; these sit at its far edge), 15-30km from the true
coastline in every case, not along the coast itself - consistent with EA's WCS mosaic having
no granule to serve at that liminal edge (500, not even a blank raster like the degenerate
tiles get). Not critical to the England comparison; no fix made.

**Section 4 - D2/D5 revised, a new fine tile grid replaces the production-tile-subset
approach (2026-11-05):** the first real (non-dry) `extract_dem` run (`england_local_input`,
tile 1750) crashed with `ArrayMemoryError: Unable to allocate 68.7 GiB` - checked and this
was systemic, not a one-off: EVERY one of the 28 selected production tiles is ~50-190GB at
England's native 1m resolution (production's `tile_grid` is sized for DeltaDTM's 30m global
data, ~25M cells/tile; the same bbox at 1m is a 900x pixel-count blow-up). Worse than a
memory bug: even a memory-safe windowed read would leave the eikonal solver needing
~1-1.6 BILLION cells per tile at full 1m resolution - computationally infeasible regardless
of memory. Explicit decision (user): revise D2/D5 rather than downsample England's LIDAR or
only-partially-solve-at-1m - reuse the production tile grid's SIZE PHILOSOPHY (budget_cells,
~25-50M cells/tile) but not its GEOMETRY, via a new, purpose-built, much simpler tile
generator for this one already-known-connected coastal area:

`preparation/build_england_fine_tiles.py` (`--production-tile-id <id>`) tiles one selected
production tile's REAL (non-degenerate) EA 5km cores directly (no new grid-alignment scheme
needed - EA's own existing 5km squares from `coastal_tiles.gpkg` are the cores), pads each by
1km on every side (~7km domains, ~49M cells at 1m - lands almost exactly on the user's ~50M
target: sqrt(50M)=7071m, 7071-2*1000=5071m core, i.e. EA's 5km unit almost exactly), and
computes hop_distance by reusing `connectivity_tiling.compute_hop_distances` **UNMODIFIED**
against the existing global DeltaDTM mask (per the user's explicit request to review/reuse
that algorithm rather than invent a new one). Deliberate simplifications vs. production's
full pipeline, documented in the script's own docstring: no Phase 1/2 connectivity graph
(every tile gets the same `component_id`, since they all come from one already-connected
production tile - `compute_hop_distances`'s own adjacency/BFS still runs for real); no Phase
3/4 budget-splitting/merging (cores are EA's own squares, not recursively derived); no Phase
6 hop=0-only pad (every tile is padded uniformly instead, per the user's overlap request).
Writes `processed_inputs/mask/validation/england_fine_tiles.gpkg` +
`england_fine_dem_source_manifest.csv` (all `england_lidar_dem`, by construction);
`england_local_input.yml`/`england_global_input.yml` repointed at these (still the exact
same file for both configs, preserving D5's apples-to-apples intent at the new scale).

First real run, production tile 3263 (Isles of Scilly, smallest/cheapest of the 28): 15 real
EA tiles -> 15 fine tiles, **all hop=0** (every one independently touches ocean - this
specific footprint never exercised hop>=1 propagation, though the mechanism ran for real,
including the unreachable-domain-drop path). Real `extract_dem` for fine tile_id 0 under
both configs succeeded in ~10s each, no memory issue. Result is a clean illustration of
exactly what the framework is for: DeltaDTM (global, 30m, EPSG:4326) sees this small island
as essentially flat open water (0.0-1.11m, mean 0.002m); the local LIDAR DEM (1m, EPSG:27700,
GOCO06s-corrected) shows real terrain (-6.47 to 18.89m, mean -3.49m, 0% nodata, no spurious
99m hard-fill cells).

**Section 4 - real bugs found running the full `preprocess` chain for all 15 fine tiles
(2026-11-05):** `extract_dem_mask.py`/`compute_friction.py` both built their HydroMT `bbox`
as `list(dem.raster.bounds)` - the DEM's own native-CRS bounds, unreprojected. HydroMT's
`DataCatalog.get_rasterdataset(bbox=...)` always interprets `bbox` as EPSG:4326 regardless of
the source's CRS, so this was a silent no-op for every `deltadtm`-sourced tile (already
EPSG:4326) but wrong for England's EPSG:27700 LIDAR DEM: `extract_dem_mask.py` raised
`hydromt.exceptions.NoDataException: No data was read from source: deltadtm_mask` outright;
`compute_friction.py` had a pre-existing `except NoDataException` fallback that silently
caught the SAME bug and produced uniform default-friction output instead of raising - would
have shipped wrong (but not obviously wrong) friction rasters for every local-input tile.
Fixed with a new `dem_bounds_4326()` helper in `src/rasters.py` (reprojects
`dem.raster.bounds` via `rasterio.warp.transform_bounds` to EPSG:4326) and updated both call
sites to use it instead of `list(dem.raster.bounds)`. `sfincs_tiles/regenerate_dem_mask.py:49`
has the identical pattern but is untouched (always deltadtm/EPSG:4326 there, so inert, and
`sfincs_tiles/` is "don't touch without asking").

**Section 4 - all 15 fine tiles verified, full `preprocess` target (2026-11-05):** ran
`snakemake preprocess` (not just `extract_dem`) for all 15 fine tiles under both
`england_local_input` (743/743 jobs) and `england_global_input` (748/748 jobs), 0 errors,
after the two CRS-bbox fixes above (found by this exact run - no prior test had reached
`extract_dem_mask`/`compute_friction` with a non-EPSG:4326 DEM source). Cross-tile sanity
check: friction now varies correctly by land cover on 11/15 tiles (2-9 distinct values; the
remaining 4 are small near-all-water tiles with little land-cover diversity, not a bug) -
confirms the fix, not just a lack-of-crash. DEM comparison across all 15 shows two distinct,
consistent failure modes of the global DEM: tiles 0-4, DeltaDTM reads as flat open water
(mean ~0.00-0.02m) where local LIDAR shows real terrain up to 19-27m; tiles 5-10/13-14,
DeltaDTM caps at exactly 30.27-30.28m (its own documented `elev_threshold_m` validity
ceiling) where local LIDAR correctly shows true summit heights of 43-49m above it; tiles
11-12 are genuinely near-all-water in both (not a discrepancy). A stale `model_outputs/1750/`
directory under `england_local_input` (partial leftover from the pre-route-3 giant-tile
attempt, abandoned before any `dem.tif` was written there) was found and deleted.

**Section 4 - still open:**
- All 15 fine tiles came back hop=0 for production tile 3263 - hop>=1 propagation has not
  actually been exercised yet. If that matters, add a second `--production-tile-id` run over
  one of the estuary-heavy tiles (e.g. 2459/2460/2461, Humber/Wash) where an inland segment
  is more likely to need multi-hop seeding.
- Adding `dem_source`/`native_datum`/`pixel_size_m`/`hybrid_grid_raster`/
  `goco06s_absolute_raster` as new `params:` on `extract_dem` (and `pixel_size_m` on
  `run_eikonal`) is a real `params:` structure change - it will re-trigger
  extract_dem/extract_dem_mask/compute_friction/run_eikonal for every existing tile in every
  existing scenario the next time each one runs, with output content unchanged for every
  `deltadtm` tile (same precedent as the config-key rename note above - accepted).
- `preparation/build_england_validation_tiles.py` and its outputs (`england_local_tiles.gpkg`,
  `england_dem_source_manifest.csv`) are now superseded by `build_england_fine_tiles.py` for
  the actual local-input solve - left in place (still a valid "subset of production's own
  tile grid" mechanism, just not usable at England's native 1m resolution); not deleted since
  it is not clearly dead (a future coarser-resolution local-input source could still use it).

**Section 5 - boundary-forcing bridge, done (2026-11-05):** fixed `validate_country.py`'s
`_REPO_ROOT / cfg["paths"]["hydromt_data_catalog"]` (pathlib `/` on a list raises TypeError;
same bug as the Snakefile's, same fix: join each entry individually). Added
`boundary_conditions.stations_cache_dir` as an optional override in `preprocessing.smk`
(defaults to the existing shared `{processed_inputs_dir}/WL_scenarios_cache`, same precedent
as `simulation.preprocessing_inputs_dir`) - needed because the global COAST-RP `SLR_0` cache
is shared across every scenario by design; without an override, writing England's own
EA-derived `SLR_0` stations to the default path would have corrupted that shared cache for
every other scenario (bangkok, production, `england_global_input` itself). `england_local_input.yml`
now sets this to an isolated `{root}/england_local_input/processed_inputs/WL_scenarios_cache`,
plus `boundary_conditions.waterlevel_names: ["SLR_0"]` and `adaptation.slr_intensities: []`
(D4 - both are needed: `WATERLEVEL_NAMES` in the Snakefile is their union, so leaving
`adaptation.slr_intensities` at its production default of `["SLR_500","SLR_1000"]` would have
pulled those back in with no local cache for them).

`preparation/cache_local_waterlevel_stations.py` (new, one-off, not Snakemake-tracked) reads
`ea_coastal_design_sea_levels` (3873 points, `t{RP}` columns = return-period levels in ODN,
confirmed to match `config.yml`'s own `return_periods` list exactly, no probability->RP
mapping needed), excludes the 3 named local-chart-datum groups (`location` in
`{"OUTER HEBRIDES", "Shetland", "St. Mary's (Scilly)"}` - Stornoway/Lerwick are those two
regions' own reference tide gauges, St Mary's is named directly; 442/3873 points excluded),
applies the `odn_osgm15` point-bridge (`vertical_datum.compute_vertical_datum_offset_at_points`,
offset range [-1.86, +0.17] m, mean -1.05 m across the whole GB-wide station set - the England
spot-check's -1.1 to -1.45 m range sits well inside this, the wider range here is expected
since GB-wide spans much further geodetically than England alone), and writes
`stations_{RETURN_PERIOD}_SLR_0.gpkg` (note: the Snakemake wildcard is the `RP<n>` form, e.g.
`RP100`, not the plain-int config-list form - caught by a first dry-run showing the real
rule's expected filename) for all 9 configured return periods under the isolated cache dir.
Ran for real (user permission granted) - 3431 stations/file after exclusion.

Verified: dry-run of `england_local_input`'s `preprocess` target now shows exactly 135
`extract_boundaries` jobs (15 tiles x 9 RPs), `waterlevel_name=SLR_0` only, zero
`cache_waterlevel_stations` jobs (correctly bypassed - the pre-seeded cache satisfies it).
Ran the real (non-dry) RP100+RP250/SLR_0 subset (30 jobs, per the plan's own "RP100 first"
step and the user's request to limit scope for the model-vs-model comparison) - all
succeeded. `england_global_input`'s own RP100/RP250/SLR_0 boundaries already existed from
the earlier full-preprocess run (unaffected - it still reads the real, un-isolated global
COAST-RP cache).

**Section 5 - a real, substantial, England-wide RP100 SLR_0 discrepancy found and mapped
(2026-11-05):** `preparation/compare_boundary_forcing_local_vs_global.py` (new) nearest-matches
every EA design-level point (post-exclusion, England-footprint-scoped: 1293 points) against
the real global COAST-RP SLR_0/RP100 cache, both bridged to GOCO06s. 1250/1293 matched within
~11km. Local is LOWER than global **everywhere** in England (diff range -3.01 to -0.30 m,
median -1.13 m, IQR -1.38 to -0.92 m) - never once higher. Figure (2-panel: England map
colored by the gap's magnitude, local-vs-global scatter with 1:1 line) and the matched-pairs
CSV written to `england_local_input/figures/boundary_forcing_local_vs_global_RP100_SLR_0.{png,csv}`.
The gap has real spatial structure, not noise: smallest (~-0.3 m) on the Solway/Cumbria coast
(NW England), largest (-3.0 m) at the Thames Estuary, broadly mid-sized (~-1 to -1.5 m) along
most of the rest of the coastline - consistent with a systematic datum/methodology difference
(onto which an estuary-specific effect stacks at the Thames) rather than a spatially random
bug.

**Section 5 - gap explained: ruled out MDT, confirmed it's the SAME odn_osgm15 term on both
legs, and it cancels in freeboard (2026-11-05):** sampled AVISO MDT (`mdt_cnes_cls22`, the
exact correction COAST-RP's own pipeline adds) at all 1250 matched England points: only
0.03-0.11 m (median 0.064 m), moderately anti-correlated with the gap (r=-0.56) - far too
small to explain a ~1.1 m median gap, so MDT is not the driver (adding it would help by only
a few cm). Resampled the local LIDAR DEM onto DeltaDTM's native 30m grid for all 15 fine
tiles and compared "fair-overlap" pixels (real, non-degenerate terrain on both sides, i.e.
excluding DeltaDTM's near-zero/no-coverage cells and its 30.27/30.28 m cap): on the 6 tiles
with enough reliable samples (tiles 5-10, thousands of pixels each), local LIDAR elevation is
ALSO systematically lower than DeltaDTM, by -0.6 to -1.2 m - the same sign and size as the
boundary-level gap (the small-sample tiles 0-4/13 are noise, pulled from DeltaDTM's
near-degenerate edge, not evidence of anything). This is exactly expected: the DEM's
`odn_osgm15` bridge and the boundary's `odn_osgm15` bridge apply the IDENTICAL correction
term (mean -1.027 m for the DEM diff raster, Section 3; -1.046 m for the England boundary
points here) - both legs of England's local dataset carry the same shift relative to the
global system.

The decisive check: FREEBOARD (water level minus DEM elevation - the quantity that actually
drives flooding) on the same 6 robust tiles: tile 5 -0.23 m, tile 6 -0.29 m, tile 7 -0.36 m,
tile 8 +0.08 m, tile 9 -0.01 m, tile 10 -0.25 m - an order of magnitude smaller than either
individual ~1 m bias, i.e. the shared `odn_osgm15` term very largely cancels once DEM and
boundary are differenced. The Thames Estuary's -3.0 m boundary outlier was not re-tested this
way (no DEM fair-overlap pixels there) and likely still carries a real, separate
estuary-specific effect (surge funnelling and/or a poor nearest-station match in a narrow,
fast-varying channel) on top of the baseline.

**Decision: England's local-input DEM and boundary levels are no longer bridged to GOCO06s -
both stay in their native ODN datum.** Since both legs come from the EA/ODN family already,
bridging only adds the geoid grids' own bilinear-resampling discretisation noise to freeboard
without adding correctness - confirmed by the near-cancellation above. Implemented via a new,
explicit `"native"` entry in `vertical_datum.DATUM_BRIDGES` (a documented no-op returning a
zero offset, never a silent fallthrough) rather than skipping the bridge machinery ad hoc.
`data_catalog_local_input.yml`'s `england_lidar_dem.meta.native_datum` changed from
`odn_osgm15` to `native`; `cache_local_waterlevel_stations.py` now reads this same catalog
meta (rather than hardcoding `odn_osgm15`) so the DEM and boundary legs can never drift
apart again. Snakemake's `params`-change rerun-trigger picked up the DEM change automatically
(`extract_dem`'s `native_datum` param); the boundary cache was regenerated by hand (it isn't
Snakemake-tracked) and `extract_boundaries` picked up the new mtimes. Re-ran both for the
15 tiles / RP100+RP250 / SLR_0 (user permission granted).

**This decision is England-specific and must NOT be generalized without checking each
region's own DEM/boundary source pairing:**
- **SF Bay**: local DEM (NOAA LIDAR, NAVD88/GEOID18) + GLOBAL boundary forcing (COAST-RP,
  stays global per the plan) - a genuinely MIXED pairing. The two legs do NOT share a native
  datum, so bridging the DEM to GOCO06s (the planned `navd88_geoid18` bridge, including its
  mandatory NAD83(2011)->ITRF2014 Helmert shift) remains mandatory, not optional, when this
  region is implemented - review this specifically, don't assume England's shortcut applies.
- **Scotland**: GLOBAL DEM (DeltaDTM, stays global per the plan) + local boundary forcing
  (reuses `ea_coastal_design_sea_levels`, native ODN) - also a MIXED pairing, opposite
  combination from SF Bay. Bridging the boundary points to GOCO06s remains mandatory there
  too (the DEM and boundary do not share a native datum) - review before wiring Scotland's
  boundary-forcing script, don't assume `native_datum=native` applies.
- The general rule going forward: `native_datum="native"` is only valid when EVERY numeric
  input sharing one freeboard calculation (DEM and boundary) comes from the same native,
  un-bridged source; any local/global mix needs the real bridge on whichever leg doesn't
  already match the other's datum.

**Section 5 - comparison script removed (2026-11-05):** `compare_boundary_forcing_local_vs_global.py`
(the one-off diagnostic that produced the gap/freeboard findings above) is deleted now that the
investigation it was for is resolved - its job was done. Its CSV/figure under
`england_local_input/figures/boundary_forcing_local_vs_global_RP100_SLR_0.{png,csv}` are stale
leftovers (computed against the old, now-superseded `odn_osgm15`-bridged local values) - not
deleted yet, flag for cleanup.

**Section 5 - eikonal solve run for real, both configs, RP100+RP250/SLR_0 (2026-11-05):** ran
`run_eikonal` for all 15 fine tiles under both `england_local_input` (60 jobs - 15
`extract_dem_mask`/`compute_friction` re-derived first, picked up by `dem.tif`'s new mtime
from the native-datum change above, cheap and output-content-unchanged; 30 `run_eikonal`) and
`england_global_input` (30 `run_eikonal`, no re-derivation needed - unaffected by the datum
change). All succeeded; depths are physically sensible (e.g. local tile 9 RP100: 4.1% wet,
0.01-8.33 m).

**Section 5 - tile-geometry sanity check: fine tiles vs. production's own tiles, do they
agree? Yes (2026-11-05):** before trusting `england_global_input`'s fine-tile solve as "the"
global baseline, checked whether using a small (~7km) fine tile instead of production's own
much larger tile (sized for 25-50M cells) changes the global-DeltaDTM flood result at all for
this geography - D5 only requires local/global to share a tile grid, not that the grid match
production's. Clipped production's own merged, continuous chunk rasters
(`merged_results/chunks/waterdepth_{N45W010,N50W010}_RP{100,250}_SLR_0.tif`, float32 m,
mosaicked across the N45/N50 chunk boundary the fine tiles happen to straddle) to each fine
tile's bbox and compared against the fresh fine-tile solve. Agreement is close on every tile:
wet-cell counts match within a few percent (tile 5 is the one outlier, +9% wet cells/-0.09 m
mean depth in the fine-tile version; every other tile is within ~1%), mean depths agree to
1-2 cm; tiles 11/12 are zero-flood in both. Conclusion: for Scilly's small, naturally
self-contained islands, tile geometry doesn't materially affect the global-input result - the
fine-tile mechanism (Section 4) is validated against production's own real output, not just
internally self-consistent. Not guaranteed to generalize to a larger or more
hydraulically-connected geography (e.g. an estuary) - re-check if/when a second
`--production-tile-id` test is run (Section 4's still-open hop>=1 item).

**Section 5 - the actual deliverable is scoring against the national benchmark, not a
model-vs-model diff (correction, 2026-11-05):** the comparison this framework is for is
local-input vs. global-input, EACH scored against England's real FZ3-sea flood map
(HR/FAR/CSI/bias, the same metric `rescore_england_fz3.py` already uses for production), not
a direct raster diff between the two eikonal runs.

**Section 5 - a real bug in `merge_chunk`/`src/merge.py`, found running it on England's local
tiles for the first time (2026-11-05):** `merge_tile_rasters_chunk`'s whole design
(module docstring) assumes every tile natively shares one EPSG:4326 pixel grid with the
chunk grid itself - true of every deltadtm-sourced tile, never checked. England's local
tiles are natively EPSG:27700 (BNG, 1m) - `chunk_bounds` (always degrees) got silently
treated as BNG metres, producing a degenerate 5x5-pixel output with zero real data (caught by
the scorer reporting "0/2 chunks had real model data", not by any error). Fixed:
`merge_tile_rasters_chunk` now checks every tile's real CRS and raises clearly (rather than
silently producing garbage) if any tile isn't EPSG:4326 - production and `england_global_input`
are completely unaffected, same code path as always.

First fix attempt (reverted) reprojected the merged BNG raster onto the EPSG:4326 chunk grid -
technically correct but reprojecting a ~479M-pixel array (the 15 tiles' union footprint at 1m)
via `rasterio.warp.reproject` in one shot, x4 concurrent jobs, was heavy enough to likely be
swapping rather than computing (decelerating, non-stalled growth over many minutes). Replaced
with the user's better alternative: **never reproject the big raster at all** - the national
benchmark is a vector, reprojecting a few polygon vertices into the tiles' own native CRS is
trivial by comparison. New `merge_tile_rasters_native` (src/merge.py) merges tiles sharing one
native CRS at full native resolution, no grid/CRS change, finishing in seconds (verified:
EPSG:27700, 1m, 22402x21390 px, 411M valid / 5.18M wet px, depths 0.01-8.77m). Threaded an
optional `dst_crs` through `validation.read_permanent_water_mask`/`read_country_mask`/
`window_scoring_domain` (default unchanged: "EPSG:4326", zero behaviour change for every
existing caller) so a native-CRS window can still correctly query the global, always-4326
permanent-water/geogunit catalog rasters (`bbox` stays EPSG:4326 - the catalog read extent -
the window's own `out_transform`/`dst_crs` is what differs).

`preparation/merge_england_local_tiles.py` (new) merges england_local_input's 15 tiles via
`merge_tile_rasters_native`, one raster per RP, under `merged_results/local_native/` - not
Snakemake-tracked, rerun manually after a new eikonal solve. `validation/rescore_england_fz3_local.py`
(new, companion to `rescore_england_fz3.py`) scores that native-CRS raster directly against
`england_ea_floodzone3_sea`, reprojecting only the benchmark vector (and block bbox corners,
for the catalog lookups) into EPSG:27700 - mirrors the original's block-wise (8192px) design
for the same memory reasons. Also fixed the same `pathlib /`-on-list bug in
`rescore_england_fz3.py` (needed to run it against `england_local_input`'s list-valued catalog).

**Section 5 - first real local-vs-global national-benchmark comparison, Isles of Scilly
(2026-11-05):** ran both scorers (native for local, the original unmodified one for global -
its EPSG:4326 merged chunks from Section 5's earlier tile-geometry check are unaffected by any
of today's changes).

| | local (EA LIDAR + EA boundary) | global (DeltaDTM + COAST-RP) |
|---|---|---|
| RP100 HR / FAR / CSI / bias | 0.884 / 0.386 / 0.568 / 1.439 | 0.721 / 0.422 / 0.473 / 1.246 |
| RP250 HR / FAR / CSI / bias | 0.899 / 0.389 / 0.572 / 1.471 | 0.734 / 0.420 / 0.479 / 1.265 |

The two scorers' printed `benchmark_wet_km2` differ a lot (3.3 vs 13.2 km²) but this is a
diagnostic-only artefact: the ORIGINAL scorer's `benchmark_wet_km2`/`model_wet_km2` accumulate
over a whole 8192px block (~250km wide at 1 arcsec) whenever the block has ANY real model
data, unmasked by `model_domain` - harmless at production's continental scale, but inflates the
diagnostic (not the score) when almost all of a block is nodata around one tiny island cluster.
HR/FAR/CSI/bias themselves ARE correctly restricted to `domain_mask` (`model_domain & in_scope`)
in both scorers.

**Section 5 - methodology correction: the standard scoring uses a 1km false-positive buffer,
the above doesn't (2026-11-06).** The user flagged the global numbers above as off versus
previously-reported England figures (HR .70-.71, FAR .36-.37, bias 1.09-1.12, CSI ~.5).
Cause: `rescore_england_fz3.py`/`rescore_england_fz3_local.py` count a false positive anywhere
in the model domain; the project's actual standard (Bates et al. 2021, following Wing et al.
2017, already implemented in the existing `validation/rescore_1km_fp_buffer.py` - not applied
by mistake in the runs above) restricts false positives to within 1 km of the benchmark's own
flood extent, which HR doesn't depend on but FAR/CSI/bias do. Ran `rescore_1km_fp_buffer.py`
for `england_global_input` - buffered RP100: HR=0.721 (unchanged, FP-independent),
FAR 0.422->0.386, CSI 0.473->0.496; RP250: FAR 0.420->0.385, CSI 0.479->0.503 - now matching
the remembered reference closely. Wrote `validation/rescore_1km_fp_buffer_local.py` (new,
native-CRS counterpart, same relationship to `rescore_england_fz3_local.py` as the original
has to `rescore_england_fz3.py` - simpler buffer-mask step since a projected CRS's pixel size
is already in metres, no per-block latitude correction needed) and ran it for
`england_local_input`. Corrected, apples-to-apples comparison (bias derived algebraically for
the global side, `bias = HR / (1 - FAR)`, since `rescore_1km_fp_buffer.py` doesn't print it -
verified exactly against the local side's own printed bias first):

| | local, buffered | global, buffered |
|---|---|---|
| RP100 HR / FAR / CSI / bias | 0.884 / 0.347 / 0.602 / 1.353 | 0.721 / 0.386 / 0.496 / 1.174 |
| RP250 HR / FAR / CSI / bias | 0.899 / 0.350 / 0.606 / 1.385 | 0.734 / 0.385 / 0.503 / 1.192 |

Local input now scores better on all three FP-dependent metrics too (not just comparable on
FAR as the unbuffered table suggested) - CSI 0.60 vs 0.50, FAR 0.35 vs 0.39 (lower is better),
alongside the already-clear HR advantage (0.88-0.90 vs 0.72-0.73). Local still over-predicts
more (bias 1.35-1.39 vs 1.17-1.19) - consistent with a model that captures more of the true
extent (higher HR) at the cost of some extra false-positive area, not a sign it's worse.

**Section 5 - still open:**
- List-valued `hydromt_data_catalog`: every validation script except
  `run_multi_rp_summary.py` accepts it; ~14 preparation/analysis scripts (production-only
  inputs: storm-tide product, DeltaDTM sync, exposure/analysis figures) still take a single path.
- Only RP100/RP250 scored so far (D5's own "RP100 first" step, kept narrow deliberately) - the
  full RP x SLR_0 grid (9 RPs) would need the same merge+score run repeated, plus (if ever
  wanted) a true FZ2 band score (needs RP1000, not yet solved).
- The benchmark's own `england` region bbox (`[-6.37, 49.88, 1.77, 55.82]`) cuts off the
  westernmost sliver of Scilly (our tiles reach -6.48°) - a small amount of local-input's own
  solved area is excluded from scoring by the benchmark's own extent, not a bug to fix here.
- Wales/SF Bay/Scotland/New Brunswick replication not started.
- Check whether `exposure.exceedance_threshold_m` (0.10 m, the damage/exposure-accounting
  threshold - distinct from `validation.primary_threshold_m`, 0.01 m, used for HR/FAR/CSI/bias
  scoring) is actually appropriate for England and Wales. Motivation: England's bias is quite
  strong (1.17-1.39 depending on scenario/buffering, this session's Section 5 results) and
  `primary_threshold_m`'s own config comment already notes CSI/HR improved monotonically down
  to 0.01 m in earlier Wales/Scotland testing of 0.10/0.05/0.01 m - i.e. a meaningful share of
  the signal sits in shallow depths between 0.01 and 0.10 m. Worth checking whether exposure/
  damage accounting at the coarser 0.10 m threshold is missing or mis-weighting that same
  shallow-flooding signal, not just the extent-scoring metrics.

**Section 4/5 - extending beyond the Isles of Scilly test to all of England (2026-11-06).**
User's framing: the single-production-tile test was always meant to validate the mechanism,
not the final scope - the same method should apply across all of England, which both gives a
real hop>=1 test for free and avoids a deduplication step.

Investigated first (not yet decided to build): naively looping `build_england_fine_tiles.py`
once per one of the 28 selected production tiles (the superseded per-production-tile
closure, `build_england_validation_tiles.py`) would NOT give one fine tile per EA core.
Checked geometrically: production's own tiles overlap each other substantially by design
(real shared area, not edge-slivers - e.g. up to ~14,000 km² between some pairs, matching
`merge_chunk`'s own max-combine philosophy). Of 6290 candidate EA cores, only 1522 intersect
exactly one of the 28 production tiles; **4630 (74%) intersect 2 or more** (max 6) - looping
per production tile would solve most of England 2-3x over.

**Decision: made `--production-tile-id` optional in `build_england_fine_tiles.py` - omitting
it runs every real EA core across all of England in ONE pass**, not per-production-tile.
This sidesteps the deduplication problem entirely (each core gets exactly one fine tile by
construction) and lets hop_distance come out whatever it really is, rather than assuming
every tile is hop=0 as the single-tile Scilly test did. Single-tile mode writes
`england_fine_tiles.gpkg` etc. (the Scilly test grid, outputs directly under
`{root}/england_{local,global}_input/`); all-England mode writes
`england_fine_tiles_all_england.gpkg` + manifest, which `england_local_input.yml`/
`england_global_input.yml` read, with outputs under `{root}/england_{local,global}_input/all_england/`.

**First all-England build - real findings, not just confirmation:** 3660 real EA cores (every
real tile, matching the earlier VRT-regeneration count exactly - confirms no duplication),
**0 dropped as unreachable**, but hop_distance goes all the way to **hop=20** (not just 0/1):
982 hop=0, 488 hop=1, 435 hop=2, ... down to a long tail (654 tiles at hop 6-19, 1 at hop=20).
Most England coastal LIDAR squares sit slightly inland of where the coarse (500m) connectivity
mask resolves "ocean", so they chain through several neighbours before reaching the real coast
- this is physically plausible, not obviously a bug, but far more hop-chaining than the Scilly
test (all hop=0) suggested would be needed.

**Mechanical consequence, checked before trusting any real run:** `run_eikonal.py`'s own
docstring says the rule does NOT declare neighbour outputs as inputs, so Snakemake does not
auto-sequence hop levels - a naive full run would just fail every hop>=1 job whose neighbour
isn't done yet. The fix already exists in this codebase ("run multi-hop grids wave by wave, as
run_delta_floodmaps.py and the HPC wave barriers do") - not yet read/adopted for England;
needed before any hop>=1 England tile can actually be solved. The neighbour-seeding mechanism
itself (`collect_neighbor_wave_seeds`, reading a lower-hop neighbour's wet cells) is
dem_source-agnostic by design and should work unchanged for `england_lidar_dem` tiles, but has
never actually been exercised for one - the Scilly test never reached this code path (all
hop=0). Needs a real small-scale test (a few tiles spanning hop 0->1->2) before trusting it at
the full 3660-tile scale.

**Three refinements investigated, two implemented, one dropped, following the user's own
review of the first all-England build:**

1. *Dropped*: using the LIDAR DEM's own `nodata` as a free ocean-touch signal (confirmed
   empirically: real EA tiles have nodata over open sea, e.g. `SV81nw` 95% nodata, with real
   -often negative, intertidal- elevation elsewhere; DeltaDTM has no equivalent - it needs a
   separate mask file precisely because its own raster is NOT nodata-flagged over water).
   Not pursued: plain nodata also means "no bare-earth return" over inland lakes/wide rivers,
   which the DeltaDTM mask's semantic ocean/lake/river classes can distinguish and plain
   nodata cannot - England's 30km buffer plausibly contains some genuinely inland water, so
   this would risk misclassifying a lake-adjacent tile as ocean-connected.

2. *Implemented*: `compute_hop_distances`'s own ocean-adjacency check was the actual
   bottleneck (736s for 3660 domains) - not because of inherent algorithmic cost, but because
   `_mosaic_nearest_coarse` re-opened the same underlying 1deg mask tile from scratch on every
   single domain call, with zero reuse across nearby domains sharing one tile (real cost on
   the networked data_root - `retry_transient_io`'s own docstring already flags SMB blips on
   it). Fixed in `src/connectivity_tiling.py`: `_mosaic_nearest_coarse`/`_domain_touches_ocean`
   take an optional `open_cache` dict (default `None` keeps every existing caller, including
   production's own `build_tile_manifest.py` Phase 1 `has_floodable`, bit-identical - the
   read+resample call itself is unchanged, only file-open overhead is avoided); `compute_hop_distances`
   now opens one cache for its whole loop and closes it (`close_open_cache`) when done.

3. *Implemented*: a new max-waterlevel elevation pre-filter in `build_england_fine_tiles.py`
   (`_MAX_WATERLEVEL_M = 10.0`). Max design sea level across England's `ea_coastal_design_sea_levels`
   (native ODN, 3 local-datum-exception regions excluded) **at RP250 specifically - this
   validation framework only ever runs RP100/RP250, never RP1000, so the filter is sized
   against what actually gets solved, not a return period this framework doesn't use**: t250
   max 9.12 m, 95% CI upper bound (c2_t250) 9.54 m, rounded up to 10.0 m for a clean margin.
   Any EA core whose own minimum elevation sits above this can never flood under any scenario
   this framework runs, and is dropped before tiling - cheaper than, and done before, the
   ocean-connectivity check (no point hop-checking a tile that can't flood regardless of ocean
   adjacency). Uses GDAL's EXACT (non-approximate) `ComputeStatistics(0)` for the minimum, not
   the default approximate stats - confirmed empirically these differ meaningfully (-4.17 m
   approx vs -5.25 m exact on one real tile) and approximate stats can under-sample a real but
   spatially small low point, which is exactly the wrong direction for a filter whose failure
   mode must never be "wrongly excluded a tile that could actually flood". Costs ~0.5-0.7s/tile
   (~30-45 min one-time for 3660 tiles) - accepted as worthwhile given it runs once per rebuild
   and should materially shrink the final tile count.

**Section 5 - re-ran `build_england_fine_tiles.py` (all-England mode) with both fixes, done
(2026-11-06):** 3660 -> 1837 real EA cores (1824 dropped by the waterlevel filter), 1 further
dropped as unreachable -> **1836 final tiles**. hop=0 share nearly doubled (982/3660=27% ->
967/1836=53%) and max hop dropped from 20 to **13** - removing never-flooding inland tiles also
shortened the inland hop-chains they were part of. Hop-check time: 736s -> **141s** (fewer
domains and ~2.6x faster per domain from the caching fix alone).

**Section 5 - `collect_neighbor_wave_seeds` validated end-to-end for `england_lidar_dem`
tiles, done (2026-11-06):** read `run_delta_floodmaps.py`'s `run_simulate_stage` (groups tiles
by `hop_distance`, runs each wave's targets as a blocking `snakemake` call, stops immediately
if a wave fails - the same pattern `generate_hpc_simulation_jobs.py`'s wave tiers use for the
HPC path) and adapted it for a small, real, self-contained test cluster: 51 tiles near The Wash
estuary (Lincolnshire), hop 0-5, selected by bbox from the all-England build and hop_distance
**recomputed fresh for just this subset** (came back numerically identical - 13/10/11/6/6/5 -
confirming the box cuts no external dependency). New isolated scenario config
`england_hop_test.yml` (same pattern as `england_local_input.yml`, local-only - no global
counterpart needed since this tests the hop mechanism, not a local-vs-global comparison).

Ran `preprocess` (715 jobs; one transient `P:\` network disconnect mid-run killed the first
attempt at 339/715 - unrelated to hop logic, `--rerun-incomplete` resumed and finished cleanly)
then the wave-by-wave `simulate` for RP100/SLR_0: **all 6 waves (hop 0 through 5) completed
successfully**. Spot-checked every hop>=1 tile's actual output: 13 tiles got real, physically
varied flooding propagated from their lower-hop neighbour (wet fraction 0.06%-96%, depths
0.01-7.9 m) and 7 tiles came back correctly dry with an explicit, logged reason in
`skipped_tiles/` ("no non-zero water level found in any available overlapping earlier-wave
tile") - not a silent zero or a crash. Both branches of `eikonal_runner.run_tile_scenario`'s
hop>=1 logic (real seeds found vs. none found) are now confirmed working on real
`england_lidar_dem` data, for the first time - the Scilly test never exercised this at all.

**Section 5 - local-vs-HPC runtime estimate for the full all-England run, done (2026-11-06):**
Extrapolated from the Wash hop-test's real wall-clock (cores=4, same machine, no HPC): preprocess
took ~49 min for 51 tiles/714 input files; simulate (wave-by-wave, RP100/SLR_0 only) took ~15.7
min for 51 tiles over 6 waves. Scaling linearly by tile count to the full 1836-tile/13-wave grid:
preprocess ~**29 h**, simulate ~**9.4 h per RP**. For RP100+RP250 only (the pair the RP250
max-boundary-forcing filter actually needs): ~29 h + ~19 h = **~2 days** of continuous local
run; all 9 RPs would be ~**4-5 days**. Caveats: linear extrapolation from one small, hop-0-light
sample (13/51 tiles were hop=0 vs. 53% for the full grid - likely an overestimate, since more
tiles per wave doesn't slow a throughput-bound 4-core run down); real per-tile variance could
differ (the Humber/Wash estuary tiles were already flagged as slower, TODO.md:236); the small
test already hit one transient `P:\` network disconnect mid-run, and a 2-day unattended local
run has zero margin for that recurring. HPC would cut this to hours via
`generate_hpc_simulation_jobs.py`'s wave-tier mechanism (many tiles per wave run in parallel
across nodes instead of 4 at a time) - but the user may be fine accepting the ~2-day local
runtime instead while away on holiday soon.

**Section 5 - still open:**
- Full all-England scale (1836 tiles after the waterlevel filter, up to hop=13 waves): runs on
  the HPC wave dispatch (`generate_hpc_preprocess_job.py --calibration`, 14 waves, 435 wave
  jobs), not yet run.
- The Wash hop-test tiles/config/outputs (`england_hop_test*`) are a one-off validation
  artifact, not wired into any scoring - fine to leave as-is or clean up later, not blocking.

**Section 6 (Wales, Severn Estuary sample) - done (2026-11-06):** replicated England's
local-vs-global framework for Wales, scoped deliberately to one small sample (same staging
discipline as England's Scilly/Wash tests) - not the full-Wales grid.

`preparation/build_england_validation_tiles.py` deleted: dead code, superseded by
`build_england_fine_tiles.py` (its only other caller of `select_country_tiles
._hop_distance_closure` besides that function's own `main()`, which stays). New
`preparation/build_wales_fine_tiles.py` replaces the tile-selection mechanism entirely for
Wales, since Wales (one 45GB COG) has no natural tile index the way England's
WCS-downloaded tiles did: builds a uniform 5km candidate grid directly over a named
`wales_nrw_floodzone_seas` benchmark region's buffered bbox (`severn_estuary`/
`menai_strait`/`wales`), windowed-reads each candidate's exact min elevation from the COG
via `gdal`, drops cells above the region's own RP250 design-sea-level ceiling (confirmed to
reuse England's own `_MAX_WATERLEVEL_M=10.0` - the same `ea_coastal_design_sea_levels`
"UK MAINLAND" stations set both), then feeds survivors through the unmodified
`connectivity_tiling.py` primitives (`Domain`/`ConnectivityConfig`/`compute_hop_distances`/
`assign_tile_id`). 5km (not 7-10km) because the elevation filter keys off each cell's MIN,
not mean - a coarser cell spanning both floodable and never-flooding terrain still has a
low MIN and is kept whole, and nothing downstream re-applies the filter per sub-piece.

Severn Estuary build: 21 real tiles, hop distribution 0:10/1:7/2:3/3:1 - genuine multi-hop
structure (unlike England's Scilly test, which came back all hop=0), a real exercise of the
hop-propagation mechanism beyond what the Wash test alone proved.

Parameterized for multi-region reuse (defaults preserve England's exact prior behaviour,
each verified via a bare no-arg call): `cache_local_waterlevel_stations.py` gained
`--local-dem-key` (default `england_lidar_dem`); `rescore_england_fz3_local.py` renamed to
`rescore_floodzone3_local.py` and, with `rescore_1km_fp_buffer_local.py` and
`plot_local_vs_global_agreement.py`, gained `--benchmark-key`/`--country-iso`/`--region`
(the last fixing a latent bug: `next(iter(spec.regions.items()))` silently picks whichever
region sorts first in a multi-region benchmark's `regions` dict - harmless for England's
single-region benchmark, wrong for Wales's 3-region one, which would have defaulted to the
full-country `wales` bbox instead of `severn_estuary`). `validate_country.py` gained
`--rp`/`--slr` (overriding `validation.return_period`/`waterlevel_name` - it otherwise only
scores the single RP/SLR pair named in config, no multi-RP loop of its own).

New `preparation/run_simulate_waves.py`: thin CLI wrapper promoting the previously
scratchpad-only wave-by-wave simulate runner
(`run_delta_floodmaps.run_simulate_stage`, already fully generic) to a reusable script for
any materialized config, not just the named `deltas_ssp126/ssp245` scenarios.

**A real near-miss, caught by the user, not by this session's own checks:** the first
`wales_global_input` preprocess invocation ran unrestricted (945 `extract_boundaries` jobs -
21 tiles x 9 RPs x 5 SLR, the production default, matching `england_global_input`'s own
precedent of a full preprocess) - cheap, finished fine. But `run_simulate_stage` reads RPs/
SLR straight from `boundary_conditions`/`adaptation` with no restriction of its own, and
England's actual eikonal solve had only ever been limited to RP100+RP250/SLR_0 by passing
explicit snakemake targets by hand, never inside the (then-new) `run_simulate_waves.py`
wrapper. Running that wrapper as originally written against `wales_global_input` would have
tried to eikonal-solve all 9 RPs x 5 SLR x 21 tiles. Fixed: `run_simulate_stage` and
`run_simulate_waves.py` both gained explicit `return_periods`/`waterlevel_names` override
params/flags (default `None` = config's own full list, preserving
`run_delta_floodmaps.py`'s own ssp126/ssp245 callers unchanged). A second instance of the
same trap: the blanket `snakemake postprocess` target also depends on the full RP x SLR
matrix (`_POSTPROCESS_OUTPUTS`), so running it directly tried to re-trigger `run_eikonal`
for every RP/SLR combo this sample never simulated, failing loudly (hop>=1 neighbour-file
check, not a silent corruption) once it hit a tile needing a never-simulated neighbour - no
wasted compute (checked: `waterdepth_*.tif` count stayed at 42 = 21 tiles x 2 RPs,
unaffected). Fixed by targeting `merge_chunk`'s own output files directly
(`{merged_outputs}/chunks/waterdepth_{chunk_id}_RP{100,250}_SLR_0.tif`, `chunk_id` from
`build_chunk_grid` - one chunk, `N50W005`, for this sample) instead of the blanket rule name.

Ran for real, both scenarios, RP100+RP250/SLR_0 only: preprocess (945+1051 jobs, 0 errors),
simulate (wave-by-wave through hop=3, 42 `waterdepth_*.tif` each, 0 errors) - hop-distance
propagation confirmed working for `wales_lidar_dem` the same way as England's Wash test:
tile 20 (hop=3, the furthest tile) shows real, physically sensible flooding (0.52% wet,
1.95-4.08m depths) correctly seeded from its lower-hop neighbours, not degenerate/all-dry.
**Caveat added (2026-12-01):** this held for this specific small funnel sample (strong estuary
flooding that kept reaching every tile through hop=3); at full-country scale the hop wave
provably runs dry well before that in many places (see the new "Solver" section bullet above,
"Hop-wave propagation dies out with hop_distance") - do not generalize this sample's result.
Merge: `merge_england_local_tiles.py` (unmodified) for local-native, `merge_chunk`
(targeted, see above) for global - both produced physically sensible depths (global
`N50W005` chunk: 27% wet, 0.02-11.8m).

Scoring (severn_estuary region, 100% benchmark coverage confirmed via
`benchmark_wet_outside_model_domain_pct=0.0` - the England/whole-Wales rows in the same
`validate_country.py` run are correctly flagged mostly-outside-domain and not meaningful
here, since this sample's tiles don't cover them):

| | RP100 HR/FAR/CSI/bias | RP250 HR/FAR/CSI/bias |
|---|---|---|
| Global (`validate_country.py`) | 0.820 / 0.012 / 0.811 / 0.830 | 0.834 / 0.014 / 0.825 / 0.846 |
| Local (`rescore_floodzone3_local.py`) | 0.775 / 0.001 / 0.774 / 0.776 | 0.801 / 0.001 / 0.800 / 0.802 |

1km FP-buffer rescoring changed nothing for either scenario (baseline FAR was already
near-zero at this scale, confirmed via `rescore_1km_fp_buffer.py`/`rescore_1km_fp_buffer_local.py`).
Local has a lower hit rate than global here but near-zero false positives, vs. global's
higher hit rate with a small but real false-positive rate - a genuine local-vs-global skill
contrast, not an anomaly; not yet investigated further (see still-open below). Agreement
maps written: `wales_local_input/agreement_local_vs_global_RP{100,250}_SLR_0.png`.

**Bug found from the agreement map itself, fixed same session:** the user spotted a
perfectly axis-aligned gray cross in the local panel only (lon ~-2.97, lat ~51.53) -
dry-looking but also not scored as agreement. Root cause: `window_scoring_domain`'s
per-block catalog reads (permanent-water + WRI geogunit masks) in the `_BLOCK_SIZE=8192px`
chunked native-CRS classification loop (`_category_and_metrics_local` in
`plot_local_vs_global_agreement.py`, and the identical pattern in
`rescore_floodzone3_local.py`/`rescore_1km_fp_buffer_local.py`) read each block's own tight
bbox with no margin. Nearest-neighbour GDAL reprojection of the coarse sources (geogunit
~30 arcsec, DeltaDTM mask ~30m) onto the fine 1m local grid then has no source pixel to
sample right at each block's edge, falls back to fill, and that fill never matches
"in Wales"/"not water" - so every `_BLOCK_SIZE` boundary (every 8.192km) got a false
excluded strip, worst one 100+ rows deep. Only visible locally because the global path's
merged-chunk grid (~90m) never spans more than one block, so the same code path never
seams there - confirmed: global numbers above are unaffected, re-ran unchanged.
Fixed with one shared-primitive change: `src/validation.py::_read_categorical_on_grid`
now pads its catalog-read bbox by `_READ_PAD_DEG=0.02` deg (>=2 geogunit pixels) before
reprojecting, while the destination grid/transform stay exactly as given. Verified
before/after via a row/col nodata-spike scan of the category raster (clean spikes at
rows 8192/16384 and col 8192 pre-fix, gone after) and by eye on the regenerated
`agreement_local_vs_global_RP{100,250}_SLR_0.png` (cross gone, metrics shifted ~+0.004
on HR/CSI/bias for both RPs, FAR unchanged - table above already corrected). England's
earlier Scilly/Wash local-input numbers used the same un-padded code path and likely
carry the same small bias; not re-run this session (see still-open below).

**Section 6 - still open:**
- Per the explicit scope boundary for this pass: the full-Wales fine-tile grid was not
  built, no full-country Wales simulation was run, and no local-vs-HPC call was made - all
  deferred to a follow-up pass, mirroring England's own still-open full-1836-tile status.
  **Done since (2026-11-27..29, Hydrax):** the full-country run (346 tiles, hop 0-5, all 4
  model variants, local and global input) completed; see the full-country metrics below and
  the "Hop-wave propagation" Solver bullet above.
- The local-vs-global HR/FAR contrast above (local misses more of the benchmark but is
  more precise where it does flag) is only a one-region, one-sample observation - not
  compared against England's own Scilly/Wash numbers yet. `friction_scale_factor x
  pixel_size_m` ruled out as a cause (user, 2026-11-06): attenuation per grid cell scales
  linearly with pixel size, so the cost per metre of travel is identical at 1m and 30m -
  not a resolution-dependent bias. Leading hypothesis (**confirmed, 2026-12-01**, severn_estuary
  + menai_strait samples from the full-country run): the only inputs
  that actually differ between `wales_local_input`/`wales_global_input` are the DEM (1m
  LIDAR vs DeltaDTM, ~25-31m at this latitude) and the boundary (`ea_coastal_design_sea_levels`
  vs COAST-RP); local's FAR dropping ~10x (0.012->0.001) alongside its HR dropping
  (0.820->0.775) - i.e. local isn't leaking flood into new area, it's failing to reach some
  benchmark-wet cells it would reach at coarser resolution - is consistent with 1m LIDAR
  relief resolving small real barriers (verges, minor raised ground, hedge lines) that block
  propagation to cells NRW's generalized FZ3 extent still counts as flooded; NRW's
  known_caveats note "defences and wave run-up treatment not reviewed" and give no DEM
  resolution of their own, so the assumption that the benchmark was itself made at LIDAR
  resolution is unconfirmed. Confirmed directly: false-negative (benchmark-wet, model-dry)
  cells sit at systematically higher DEM elevation than true-positive (hit) cells at every
  hop level sampled (median +2.8 m at hop0, +3.3 m at hop1, +1.5 m at hop2) - this holds even
  at hop=0, with no hop-propagation involved at all, so it is a real, separate cause from the
  hop-decay one. At hop>=2 a second, larger-magnitude cause takes over: FN rate jumps from
  11.5% (hop0) / 13.2% (hop1) to 54.1% (hop2) / 99.1% (hop3) of that hop level's own
  benchmark-wet area - almost all of it the hop-wave-decay effect above, not DEM resolution.
  hop>=2 is a small share of benchmark area in these two samples (5.6%) so it is not most of
  the missed km2 there, but the whole-country FN rate (21.2%, from the official metrics CSV)
  is notably higher than either sampled sub-region's (14.4% / 16.6%), so other stretches of
  the Welsh coast likely carry more hop>=2 area and a bigger share of this cause - not yet
  checked at full-country pixel scale (see Solver-section caveat on why).
- The two agreement PNGs look visually similar despite the 1m vs ~28m resolution gap for a
  separate, confirmed (not hypothesized) reason: `plot_local_vs_global_agreement.py` renders
  both panels into one `figsize=[10,10]*2, dpi=300` figure (~3000x3000 px/panel). Local's
  native category array for severn_estuary is 21439x14864 px (diag2_after_fix.log) - about
  7x downsampled onto the panel - while global's native array (~30m over the ~14.5x23km
  region) is only a few hundred px across and gets upsampled onto the same panel. Both
  therefore render at a similar effective ~5-7 m/displayed-pixel, independent of the real
  ~28x native-resolution difference between the two rasters; the resolution difference is
  real in the underlying data and the metrics, just not visible in the published image at
  these figsize/dpi settings.
- Scotland and SF Bay/New Brunswick replication (user's stated order) not started.
- England's earlier Scilly/Wash local-input HR/FAR/CSI numbers were computed before the
  block-boundary domain-mask padding fix above and likely carry the same small (~+0.004-ish)
  upward bias on HR/CSI/bias; not re-verified this session, re-run if those numbers matter
  for a future comparison.

**Section 7 (Scotland) - PAUSED before any simulation, boundary-forcing approach superseded
(2026-11-06):** started replicating the Wales pattern for Scotland (mixed pairing: global
DeltaDTM DEM unchanged, only `ea_coastal_design_sea_levels` swapped in for the boundary,
bridged ODN->GOCO06s via `odn_osgm15` - TODO.md's own prior note that this bridge is
mandatory here, unlike England/Wales's native-ODN no-op). Built and ran, read-only/cheap
steps only:
- `preparation/select_country_tiles.py` gained a `--benchmark-key`/`--region` single-region
  mode (bypassing the whole-`GROUPS` closure) - general-purpose, kept regardless of
  Scotland's status. Regression-checked against a scratch rerun of the no-arg GROUPS path;
  found the *existing* `gbr_wales_scotland_tiles.gpkg`/`new_brunswick_tiles.gpkg` under
  `processed_inputs/mask/calibration/` are themselves stale (44 tiles vs 56 on a fresh
  rebuild) - built 2026-10-07, before `wales_nrw_floodzone_seas`'s regions were reshaped
  2026-10-18/19. Not rebuilt (confirmed via grep this file has no live consumer besides this
  script's own `main()` - `build_england_validation_tiles.py`, its only other caller, is
  already deleted) - harmless staleness, flagged here only for completeness.
- Built `scotland_sepa_coastal_m_firth_of_forth_tiles.gpkg` (new single-region mode): only 4
  production tiles, all hop_distance 0 - unlike Wales's 21-tile/hop 0-3 sample, this sample
  as scoped would exercise NO hop-distance propagation at all (production tiles are much
  larger than Wales's fine tiles).
- `preparation/cache_local_waterlevel_stations.py` gained `--boundary-native-datum` +
  `--hybrid-grid-raster-path`, bypassing `--local-dem-key` entirely (Scotland has no local
  DEM to key off) - general-purpose, kept. Ran it for real with `odn_osgm15` +
  `uk_os_OSGM15_GB.tif` - worked, offsets GB-wide [-1.86, 0.17] m (mean -1.05 m, consistent
  with the magnitude already seen in England's own odn_osgm15 investigation, Section 5).

**Before running preprocess/simulate, checked how close the real boundary stations are to
the Firth of Forth test region - found a real gap, not a bug:** nearest
`ea_coastal_design_sea_levels` station is ~0.49 deg (~55 km) from the region's centre.
Scotland overall has good density (1925/3431 GB stations fall in a broad Scotland bbox), but
the ~91 stations nearest the Firth of Forth all sit along the open coast outside the firth's
mouth (roughly -2.2 to -3.25 deg lon, Angus/Berwickshire coast), not inside the estuary
itself (-3.85 to -3.64 deg lon, where the benchmark region actually is) - a real coverage gap
inside this specific tidal estuary, not a filtering mistake.

**User decision (2026-11-06): do not use local boundary data for Scotland right now.** The
boundary-forcing derivation itself is being reworked elsewhere (moving to FES-based tides,
closer to how a separate reference study does it) - use global boundary data (COAST-RP) for
Scotland instead of `ea_coastal_design_sea_levels`/`odn_osgm15` until that rework lands.
Consequence: with the DEM already global (decided earlier) and now the boundary global too,
Scotland's "local-input" scenario has nothing left to differentiate it from the global-input
baseline - **paused, not abandoned**: no local-input case exists to build or run for Scotland
until the FES-based boundary work defines what "local" means here. No preprocess/simulate
was run. `snakemake_workflow/config/scotland_local_input.yml` (+ its `_materialized.yml`) and
the cached `odn_osgm15`-bridged boundary station `.gpkg`s under
`{root}/scotland_local_input/processed_inputs/WL_scenarios_cache/` are left in place
un-deleted (small, isolated, harmless) but should NOT be used until this is revisited -
they're premised on the now-superseded boundary approach.

**Section 7 - still open:** Scotland local-input validation resumes once the FES-based
boundary-forcing rework defines a real local source for Scotland (or a decision to drop
Scotland's local-input case entirely, if no suitable local source ever materializes). New
Brunswick skipped for the identical reason (user, 2026-11-06).

**SF Bay scoring and datum, open (evidence: the local_validation run's outputs):**
- **Geoid heights of `compute_single_geoid_grid` are off in three ways** ([vertical_datum.py:39](src/vertical_datum.py#L39)), checked
  against the published EGM2008 grid (PROJ us_nga_egm08_25): (1) equipotential U0 = 62636851.7 instead of EGM2008's
  62636856.0: +0.44 m everywhere; (2) the pyshtools grid is in geocentric latitude, read as geodetic (up to 0.19 deg):
  scatter 0.46 -> 0.22 m once converted; (3) Taylor order 2: -0.10 m at 60 deg, -0.24 m at the pole (order 3 returns NaN rows).
  Besides these, GOCO06s stops at degree 300 and misses decimetres of local geoid. Hybrid bridges (`navd88_geoid18`,
  `odn_osgm15`: SF Bay, Scotland) take all of it: SF Bay's DEM is shifted -1.66 m instead of about -0.9 m. England / Wales local
  (`native`) are not affected. Option: bridge to DeltaDTM's datum, H = H_national + N_hybrid - N_EGM2008(published) + the
  EGM2008-GOCO06s offset. In production's EGM2008-GOCO06s offset (1) cancels, (2) does not: > 0.1 m on 23 %, > 0.2 m on 5 % of
  the coast below 60 deg (max 0.58 m; Rotterdam 0.35 -> 0.20 m).
- **MDT reads about 0.35 m too high in the DEM's datum (global levels):** at 104 gauges tied to GNSS (PSMSL ellipsoidal links,
  MSL 1993-2012 minus published EGM2008) CNES-CLS22 is +0.34 m [0.30, 0.37] and DTU22MDT +0.36 m (positive at 92 %); both MDTs agree (0.003 m).
  DeltaDTM sits in published EGM2008 (+0.11 m median against EA lidar on flat land, 54 England tiles). The T/P ellipsoid's potential (U0 =
  62636858.57 m2/s2 against EGM2008's 62636856.0) explains 0.262 m; the mean-tide / tide-free term (-0.07..+0.09 m by latitude)
  narrows the scatter; about 0.08 m is left. Option: subtract those two terms where MDT enters
  (`prepare_boundary_conditions`), never the fitted 0.35 m. Rerun of the levels and production.
  Geoid-free check: land above mean sea level, global pipeline minus lidar/gauge, -0.34 m in England (54 tiles, p10-p90 -0.73..0.02), -0.31 m
  (grass) / -0.05 m (built-up) in SF Bay. The EGM2008-GOCO06s offset leaves the bias (0.339 m) and raises the gauge scatter from 0.13 to 0.29 m
  (0.27 with the latitude fixed): question whether to keep the offset at all.
  Land height above MSL, DeltaDTM - MDT against 3DEP lidar - gauge MSL at 113 US gauges: -0.41 m with the offset, -0.32 m without; scatter 0.29 / 0.24 m
  (bootstrap difference -0.11..+0.02), latitude fixed 0.32 m. England (54 tiles): -0.36 / -0.35 m, scatter 0.32 / 0.20 m. Global re-solves with the MDT
  0.34 m lower: SF Bay CSI 0.454 -> 0.509, bias 2.17 -> 1.90; England RP100 flooded area -8.6 % (24 tiles). Decide MDT and offset together,
  before the next production run.
  **Vertical reference, evidence (CNES-CLS22 mean sea surface - published EGM2008 = sea level in DeltaDTM's frame):** the geoid the MDT's producer
  subtracted (MSS - MDT) is GOCO06s at the T/P ellipsoid's level surface, mean tide: rms 0.016 m of 15 combinations, next best 0.074. MDT - (MSS - EGM2008) over
  the open ocean 0.2952 + 0.2647 P2 m (predicted 0.294 + 0.258 P2). At 80,126 coastal points median +0.325 m as released, -0.013 m as used; scatter
  EGM2008 0.176, GOCO06s to degree 300 with EGM2008 above 0.252, with nothing above 0.351, XGM2019e 0.145 m (SE Asia 0.197 / 0.239 / 0.346 / 0.135). 104 gauges +0.344 -> +0.023 m. A crust (tide-free land)
  term makes the gauges worse: left out. Land (DeltaDTM + EGM2008 - ICESat-2) -0.04 m at 65 lowlands worldwide.
  Reproduced by `input_analysis/vertical_datum_check.py` (with a land check against ICESat-2 at 65 lowlands worldwide).
  Done in code: `convert_conventions: true`, XGM2019e offset (exact, coast scatter 0.145 m, SE Asia 0.135, gauges 0.119), the same shift in `sfincs_tiles/mdt.py`;
  rebuilt by `hpc/plans/sfincs_rerun.yml` (`levels`, `production_preprocess`). Every other scenario with global levels (Bangkok, deltas, calibration_500,
  global-input twins) needs a new preprocessing. Open: the hybrid bridges (`odn_osgm15`, `navd88_geoid18`) still lead to GOCO06s' absolute geoid
  (`rasters.check_vertical_datum` refuses such a DEM with global levels); Scotland needs a bridge to the EGM2008 grid + offset.
- **Rerun all local-input solves (England, Wales, SF Bay, base and variants):** their coastline seeds and static level
  interpolated stations at grid metres read as degrees ([flood_model.py](src/flood_model.py) `cell_lonlat`); seed levels off by
  0.8 m (England, Wales) / 0.25 m (SF Bay) on average in a sample. Tile inputs stay valid; global runs and SFINCS are not affected.
  England / Wales still take MDT + offset as their ODN static level (`boundary_conditions.static_level_m` could set it).
- **SF Bay local run (`sf_bay_local_cosmos.yml`, plan `sf_bay_local.yml`):** built, not yet run on the HPC. Local 54-tile solve: CSI 0.468, FAR 0.47
  (shifted or peak-scaled cap hydrograph: same). The remaining overprediction is unexplained; untested: levees, DEM resolution (2 m in CoSMoS, 10 m here).
- **CRS audit:** about 20 lower-risk places still assume lon/lat or a matching CRS; not listed or changed.
- **South Bay forcing nodes:** FES2022 M2 is 1.5-1.6 m south of 37.52 N (NOAA 0.92-0.95 m). Dumbarton and Coyote Creek are among the product's
  tide gauges (log ratio -0.39), but the 25 km median over 6-7 gauges gives factor 0.83-0.96 (needed 0.68). Leave-one-out at 1,506 gauges
  (straight-line 25 km): log-ratio MAE median 0.108, nearest 0.109, distance^-2 mean 0.102; at inlets where gauges disagree by > 0.3:
  0.243 / 0.247 / 0.230; Dumbarton 0.99 / 0.71 / 0.72 (true 0.68). Option: distance^-2 mean in `correction_factors`; it touches the 57,330 nodes
  with a gauge, needs the product's own leave-one-out (through water, levels) and a rebuild, and does nothing for the 13,905
  nodes with FES2022 > 1.5 x FES2014 that have no gauge within 25 km.

**Section 8 (SF Bay, Alameda County sample) - IN PROGRESS (2026-11-06):** SF Bay is
structurally like England/Wales, not Scotland - it swaps the DEM (NOAA 2025 SF Bay-Delta
LIDAR, NAVD88/GEOID18, EPSG:26910, 1m) while the boundary stays global COAST-RP
(`California/new_inputs/boundary_forcing/datasource.txt` = "CoastRP", already decided) - not
blocked by the boundary rework. User picked Alameda County for the first sample (a
per-county CoSMoS depth raster was already staged at
`California/alameda_flooding_slr000.zip`).

New `navd88_geoid18` vertical-datum bridge implemented in `src/vertical_datum.py`
(`DATUM_BRIDGES`, plus a new shared `_hybrid_minus_goco_grid`/`_hybrid_minus_goco_points`
helper the `odn_osgm15` branch now also uses) - via `pyproj`'s registered
`EPSG:6318+5703 -> EPSG:7912` transform (NAD83(2011)+NAVD88 height -> ITRF2014: GEOID18 +
the mandatory Helmert shift in one call), NOT a downloaded NOAA grid file as originally
assumed. Real correctness hazard found and designed around: pyproj's network defaults off,
under which PROJ silently substitutes a "ballpark" operation that omits GEOID18 entirely
(confirmed: -32.90 m with network on at a SF point vs -0.52 m with it off, only a
`UserWarning`) - the new one-off `preparation/compute_navd88_itrf2014_shift_raster.py`
hard-enables the network and hard-raises unless the real grid-based (accuracy=0.015m)
operation was selected. Ran for real over the Bay AOI: shift range [-34.98, -31.57] m (matches
the expected ~-32 to -34 m GEOID18 magnitude); combined with the existing GOCO06s-absolute
raster at a SF test point gives ~-1.7 m to add to H_NAVD88 - plausible (Helmert ~0.5-1m +
~1m geoid-model discrepancy, both already expected per the catalog's own notes). Cached to
`California/new_inputs/lidar_dem/navd88_itrf2014_shift.tif`; `sf_bay_lidar_dem`'s catalog
entry now sets `native_datum: navd88_geoid18` + `hybrid_grid_raster_path` accordingly.
`tests/vertical_datum_validation/validate_vertical_datum.py` updated (navd88_geoid18 no
longer asserted to raise; gained its own `test_navd88_geoid18_combines_hybrid_and_goco_grids_correctly`,
same formula shape as the odn_osgm15 test) - `pytest -m "not needs_data"`: 76 passed.

New `preparation/build_sf_bay_fine_tiles.py` (mirrors `build_wales_fine_tiles.py`; no
catalog `regions` dict exists for SF Bay, so Alameda's bbox comes from the staged CoSMoS
raster's own bounds, read directly via rasterio's `zip://` VFS - no extraction needed).
`_MAX_WATERLEVEL_M` derived from COAST-RP directly (not a local design-levels product, since
SF Bay's boundary stays global): max `storm_tide_rp_0250` among stations in the Bay Area
bbox is 1.725 m (queried this session) vs England/Wales's ~9.1-9.5 m - used a looser 5.0 m
ceiling rather than reusing 10.0 m by rote. Ran for real: 187 candidate 5km cells, 138
dropped (DEM's own AOI is a narrow flood-extent-clipped strip, not the whole county), 0
dropped on elevation, **49 tiles kept, hop 0: 36 / hop>=1: 13, 0 unreachable**.

`validation/validate_sf_bay.py` parameterized (`bbox`/`benchmark_path` optional, default
unchanged = full 9-county window; new `--native-merged-path` to read a local scenario's
native-CRS merged file directly, same "never reproject the big depth raster" pattern as
Wales's plotting script) - regression-safe, no behaviour change with no new flags.

New scenario config `sf_bay_local_input.yml` only (added to `materialize_configs.py`) -
**no `sf_bay_global_input.yml` and no separate global-input preprocess/run**: caught this
twice in the same session (first for Scotland, then started repeating the mistake here
before the user corrected it again) - production's own already-computed merged chunks
(global DeltaDTM + COAST-RP) are the global baseline as-is, read live by pointing
`validate_sf_bay.py` at `config.yml` with the Alameda bbox/benchmark overrides, never
rerun. A brief `sf_bay_global_input` preprocess was started, caught, and killed before any
real compute happened (`TaskStop`) - its few partial per-tile scratch files under
`{root}/sf_bay_global_input/` were left in place (small, harmless) after a recursive delete
of that tree was blocked by the sandbox; safe to remove by hand if it matters.

Preprocess (49 tiles, 2451 jobs), wave-by-wave simulate (RP100/SLR_0 only - no usable CoSMoS
RP250-equivalent, so this is the only RP in scope), and the native-CRS merge via
`merge_england_local_tiles.py` all completed cleanly (exit 0, no errors). One portability fix
made along the way: `src/step_runner.py`'s banner print uses a Unicode box-drawing
character, which crashes with `UnicodeEncodeError` under Windows' default `cp1252` console
encoding whenever stdout is piped (e.g. `| tail`) - worked around per-invocation with
`PYTHONUTF8=1 PYTHONIOENCODING=utf-8` rather than touching that shared file.

**`navd88_geoid18` bridge spot-checked against the real extracted tile** (not just the ad
hoc cross-check above): comparing one Alameda tile's `dem.tif` output against the raw local
LIDAR source gives a tightly-clustered applied offset of -1.57 m (range -1.64 to -1.51 m,
std 0.027 m) - consistent in sign and magnitude with the independent manual check, and
nowhere near the ~32 m the silent ballpark-fallback bug would have produced. Bridge is
correct.

**Four real bugs found and fixed while scoring (all in `validate_sf_bay.py`, none in the
model or the bridge) - in the order hit:**

1. **Production file overwrite.** The first scoring call (`--config config.yml` +
   custom `--bbox`/`--benchmark-path`, no `--out-dir`) silently wrote its Alameda-only
   results over `{validation.output_dir}/USA/agreement_USA_sf_bay_RP100_SLR_0.tif` and
   `depth_diff_..._.tif` - real full-9-county production outputs from 2026-10-18, since
   `OUTPUT_TAG` and the implicit default `out_dir` don't vary with `bbox`/`benchmark_path`.
   Caught via file mtimes (the `.png` renders stayed at their Oct-18 mtime while the `.tif`
   sources jumped to today). **Fixed forward**: re-ran `validate_sf_bay.py --config
   config.yml` with no overrides to regenerate the correct full-9-county files (the
   underlying merged-chunk data was never touched, so this is an exact, lossless redo) -
   confirmed restored (HT/FAR/CSI/bias printed matched the expected full-domain shape).
   **Fixed at the root**: `--out-dir` no longer has an implicit default at all - every
   invocation (production or sample) must now pass it explicitly, so a custom-scoped run can
   never again silently collide with production's path.
2. **OOM in the new `--native-merged-path` branch.** A 1m LIDAR merge over Alameda's
   49-tile footprint is a ~57000x47000 array - one `float64` copy of it alone is ~21 GiB,
   on a 32 GB machine, and the original implementation held several such arrays at once.
   **Fixed**: rewrote the native-merge scoring path (both grid directions) to iterate
   2048x2048-pixel windows and accumulate confusion-matrix counts + squared/absolute-error
   sums (`_Accumulator` - summing disjoint windows this way is exact, not approximate) -
   confirmed via live RSS (~6-7 GB, not 20+) across both runs. The plain chunks-based
   default path (DeltaDTM's own ~30m grid) was never touched; it was already small.
3. **Window-clamp bug** in the new windowed code: `_model_native_window`'s read window was
   sized from the *requested* bbox (Alameda's full CoSMoS benchmark extent, ~80km wide)
   without clamping to the merge file's *actual* extent (~47km wide - only the 49 simulated
   tiles' footprint). Sub-window reads near that edge came back narrower than the loop
   expected, raising a shape-mismatch `ValueError`. Fixed by intersecting with
   `Window(0, 0, src.width, src.height)`, the same pattern `validate_country.py` already
   uses for exactly this reason.
4. **Benchmark units bug.** USGS CoSMoS's per-county extract files (the Alameda zip) store
   depth as **int32 centimetres** (nodata -9999; sampled values ~133, 119, 134…); the full
   9-county production mosaic stores depth as **float32 metres** (same locations read
   ~1.33, 1.19, 1.34…) - confirmed by reading both at the same coordinates. Using the
   Alameda file as `--benchmark-path` without converting inflated every RMSE/MAE by ~100x
   (first symptom: `RMSE_flooded_m` ~87-98 m for *both* local and global at this bbox, vs
   ~0.35-0.8 m for the full 9-county baseline). Fixed with an explicit `--benchmark-scale-m`
   CLI flag/parameter (default 1.0, correct for the mosaic; 0.01 for a CoSMoS per-county
   file) - deliberately not auto-detected from dtype, so a future region's benchmark file
   can't silently misfire the same way.

**Final corrected metrics (Alameda bbox, `--benchmark-scale-m 0.01`, `primary_threshold_m` =
0.01 m), vs. the full-9-county production baseline for context:**

| | HT | FAR | CSI | bias | RMSE_flooded (m) | MAE_flooded (m) |
|---|---|---|---|---|---|---|
| Local (A, model-native 1m grid) | 1.000 | 0.934 | 0.066 | 15.07 | 11.80 | 11.79 |
| Local (B, CoSMoS 2m grid) | 1.000 | 0.932 | 0.068 | 14.64 | 11.78 | 11.77 |
| Global-at-Alameda-bbox (A) | 0.842 | 0.738 | 0.250 | 3.21 | 0.63 | 0.51 |
| Global-at-Alameda-bbox (B) | 0.921 | 0.774 | 0.222 | 4.07 | 0.59 | 0.47 |
| Global, full 9-county (A) | 0.685 | 0.579 | 0.353 | 1.62 | 0.77 | 0.64 |
| Global, full 9-county (B) | 0.721 | 0.628 | 0.325 | 1.94 | 0.78 | 0.65 |

**Real, understood methodological finding - not a further bug, and NOT yet a clean
local-vs-global comparison:** both local and global score far worse at the Alameda bbox than
the full 9-county baseline (FAR/bias both elevated), and the *local* run's RMSE/MAE stay an
order of magnitude worse than global's even after the units fix. Diagnosed by sampling
individual flooded cells directly (not guessed, and corrected once - see below): in the worst
windows, model depth is a near-uniform ~13 m while CoSMoS shows ~1-3 m at the same cells.

First hypothesis (**wrong, caught by the user**): that ~13 m was mis-read as real bed
bathymetry in a narrow tidal channel the global water mask fails to resolve. The user
objected on physical grounds - airborne topographic LIDAR cannot measure through water, so a
LIDAR-derived DEM showing "bathymetry" at a channel is implausible - and the objection was
right. Checked directly instead of re-asserting: the *raw, unbridged* local LIDAR source
value at the worst cell is -9.947 m, repeating almost identically across a wide block of
neighbouring pixels (-9.94685, -9.94685, -9.946846, ...) - the signature of **hydro-flattening
applied to a water-body polygon** (one representative elevation assigned across a detected
water surface), not a measured bed profile. The `deltadtm_mask` value at that exact pixel is
`0` (land), while a text-rendered map of the surrounding mask shows a small `2` (lake) patch
immediately next to a much larger area sitting at the same flat elevation and classified
`0`/`1` (land/ocean) by the global mask. So this is a **diked, below-sea-level pond or
basin** - visible to LIDAR either as dry ground behind a levee or as a shallow managed pond
whose flat surface was hydro-flattened - where the global-resolution mask only catches a
small core of it as "lake" and misclassifies the rest as ordinary land at the 1 m local
scale. The eikonal model then (correctly, given that classification) floods the misclassified
area to the full ~13-14 m implied by its elevation versus the RP100 boundary level, while
CoSMoS's benchmark does not treat it the same way there. The underlying issue - a global
water-classification product too coarse for a local-resolution comparison - is the same as
first suspected; the specific feature is a diked pond/basin, not channel bathymetry.

**Confirmed further, not just inferred:** the Alameda zip also ships a `waterelev` raster
(CoSMoS's internal water-surface elevation, alongside the `flddepth` raster scored above)
and the `sfb_fldhazd`/`sfb_lowfld` hazard-extent polygons. At the exact worst pixel,
`waterelev` is **valid (2.89 m)**, not nodata, and the point sits inside `sfb_fldhazd`
(DN=1) - so CoSMoS's own water level does reach this location; `flddepth` is nodata there
only because `depth = waterelev - ground` came out <=0, i.e. CoSMoS's own ground elevation
at this pixel is at/above 2.89 m. That is a ~12 m disagreement with our local LIDAR's -9.9 m
hydro-flattened reading at the same spot - not a benchmark-coverage gap. CoSMoS's terrain
model does not see this diked basin as a depression (consistent with a DEM that treats
leveed interior ponds/basins as filled/disconnected rather than open water), while our
global water mask fails to flag it as closed water, so the eikonal solver fills it to its
true floor elevation once the (wrongly "land"-classified) cells let the flood in. This is
real supporting evidence for the already-deferred "bathtub"/hydraulic-connectivity check
below, not a new, separate issue.

This hits the **local** run much harder than global because the local sample's domain is, by
construction, restricted to the 49 "likely-to-flood" near-shore tiles
(`build_sf_bay_fine_tiles.py`'s elevation filter) - i.e. the domain is concentrated on exactly
the shoreline zone where these diked/depressed features sit - while the global comparison's
domain spans the full bbox rectangle (ordinary dry land included), diluting the same
underlying issue to a much smaller aggregate effect.

**Net assessment:** the HT/FAR/CSI/bias and RMSE/MAE numbers above should **not** be read as
"the 1m local DEM is dramatically worse than the 30m global DEM at SF Bay" - they mostly
reflect a handful of misclassified diked/depressed water features near the shoreline, not a
DEM-quality difference. A genuine local-vs-global comparison here needs either a finer local
permanent-water mask (the NOAA LIDAR DEM is already hydro-flattened, so its own flat-water
signature could plausibly drive one - exactly the signature that exposed this issue) or a
domain/threshold choice that excludes implausibly-deep "flooded" cells before scoring. **Not
building either now** - out of scope for this sample; logged here as the next concrete step
if SF Bay is revisited. Per the usual discipline: **stopping here** - no full-9-county local
build, no local-vs-HPC call, and the cross-cutting bathtub-check/threshold-sweep work below
stays deferred until this caveat is resolved (scoring a flawed domain at three more
thresholds would just triple the noise, not add information).

**Follow-up (2026-11-08): local-input tiles now derive their own mask from the LIDAR itself,
not the global mask - implemented, confirmed correct at the original pixel, but made the
Alameda sample's aggregate score materially worse, not better.** User pushed back (correctly)
on two framings in a row before landing on the real design - see
`src/rasters.derive_local_water_mask`/`extract_local_dem_mask` (`extract_dem.py`/
`extract_dem_mask.py` branch on `dem_source`, gated by the already-existing per-tile
`_dem_source_for_tile` mechanism; global dem_source tiles are untouched):

1. Within a local dem_source tile, every valid (non-nodata) LIDAR cell is now land at its own
   true elevation, never zeroed by `effective_dem` regardless of what the global mask says -
   fixes the originally-diagnosed mechanism exactly: the small lake-coded corner that used to
   bridge the connected-component check into the misclassified "land" cells is gone (confirmed:
   the new `mask.tif` is uniformly land around the pond, elevation -11.72 m preserved).
2. An edge-touching nodata component (water the LIDAR did not survey) is classified ocean/
   lake/river by majority vote against the global mask - a coarse classification question,
   never a per-pixel boundary one - so a lake/river tile edge is never seeded with ocean
   forcing. Verified empirically before building: all 36 hop=0 Alameda tiles' edge-touching
   nodata samples 100%/92% ocean-coded; interior nodata negligible everywhere checked.
3. Unit tests added (`tests/rasters_encoding_validation/validate_rasters_encoding.py`,
   4 new cases); `ruff check` clean; full `pytest -m "not needs_data"` suite passes (80/80).

**But the specific worst-case pixel's own depth did not change** (~13.67 m before and after) -
traced directly: the straight-line DEM profile from that pixel to the nearest open-water cell
(110 m away) is flat at -11.72 m the entire way, no ridge/levee anywhere along it. The mask fix
removed the *mask-driven* bridge, but at this pixel that was never the limiting mechanism - the
real 1 m terrain itself shows no barrier to block, so the solver's physics (friction + the
production `obstacle_coupling` elevation barrier, confirmed `enabled: true` for this scenario)
floods it regardless, exactly as input. Global production shows 1.49 m at the same pixel, but
its coarse DEM almost certainly doesn't resolve the true -11.72 m floor at all, so that number
is not necessarily the correct one either.

**Re-scored the full 49-tile Alameda sample anyway (user's call) - aggregate result is worse:**

| | HT | FAR | CSI | bias | RMSE_flooded (m) | MAE_flooded (m) | model flooded px (tp+fp) |
|---|---|---|---|---|---|---|---|
| Local (A), before this fix | 0.9998 | 0.9337 | 0.0663 | 15.07 | 11.80 | 11.79 | 357,630,408 |
| Local (A), after this fix | 0.999999 | 0.9626 | 0.0374 | 26.75 | 11.73 | 11.73 | 634,736,009 |
| Local (B), before this fix | 1.000 | 0.9317 | 0.0683 | 14.64 | 11.78 | 11.77 | (not recomputed) |
| Local (B), after this fix | 1.000 | 0.9614 | 0.0386 | 25.92 | 11.73 | 11.73 | (not recomputed) |

The model's own flooded-cell count nearly **doubled** (+77%). Of the 881.8M wet cells in the
full 49-tile native merge, 542.2M (61.5%) exceed 10 m depth. RMSE/MAE *among already-flooded*
cells barely moved (~11.7 m both before and after) - this is not a small regression at the
margins, it is the same implausible-depth mechanism now firing across a much larger area.

**Leading hypothesis, not yet confirmed:** the South Bay margin historically held an extensive
network of diked salt ponds (real, physically below sea level, actively managed/pumped dry in
reality - some have since been deliberately breached for tidal-marsh restoration). The global
mask happened to code much of this complex as water, so `effective_dem` zeroed a large share of
it regardless of any one cell's true elevation - incidentally suppressing most of these basins'
depth even though the *reason* (treating them as tidally zeroed) was never correct either. This
fix makes every such cell trust its own (frequently very negative, apparently almost always
barrier-free within ~100 m at 1 m resolution) elevation instead, so the same no-resolvable-
barrier mechanism found at the one originally-diagnosed pixel appears to fire across most of
the historic salt-pond footprint, not just the one small mask-conflation case it was built to
fix. Whether these basins are genuinely barrier-free now (restored to tidal action) or the real
levees simply are not resolved/preserved by this LIDAR dataset's processing is unresolved.

**Not reverted, not taken further yet - open decision for the user:** keep the fix (it is
correct for the mechanism it targets and the small-conflation case), but the Alameda sample's
aggregate numbers above should not be read as "the fix works" until this bigger question is
resolved. Candidate next steps, none started: (a) check a real levee/imagery source for a
handful of the newly-deep-flooding basins to see whether a real crest is being lost; (b) check
whether South Bay Salt Pond Restoration Project breach records explain some of this directly;
(c) build the deferred bathtub/connectivity check above specifically to separate "no resolvable
barrier within the LIDAR" from "genuinely eikonal-connected" as a distinct diagnostic layer;
(d) accept this as a real, deeper DEM-resolution limitation and exclude diked-basin-like cells
from scoring explicitly rather than from the model. **Stopping here per usual discipline** - no
further code changes without the user's direction on which of these (if any) to pursue.

**Cross-cutting, deferred until SF Bay's local-input sample actually works (user,
2026-11-06, confirmed as specified):** add an upper-bound "bathtub" sanity check across
every local-input calibration area (Wales severn_estuary, England Scilly/Wash, SF Bay
Alameda, and Scotland Firth of Forth if/when it resumes) - NOT a naive global elevation
threshold, but an ocean-seeded, hydraulically-**connected** flood fill: a cell floods only
if its elevation is below the boundary water level AND it has a path of such cells back to
the sea (same connectivity principle `src/connectivity_tiling.py`/`compute_hop_distances`
already uses elsewhere in this pipeline, just applied as the flood criterion itself, not a
tiling decision). This is a genuine upper bound on inundation extent - it has no friction,
so it can only flood *more* than the eikonal solver, never less - making it a useful second
reference point alongside each benchmark: compare it against (a) each region's own local
benchmark and (b) the eikonal solver's own result, using the existing `validation.py`
confusion-matrix machinery (HR/FAR/CSI/bias), to see how much of the local-vs-global skill
gap is really coming from the eikonal solver's physics as opposed to just "is this cell
connected to the coast at all."

Also apply to **both** the local and the global analysis (user, 2026-11-06): score at
multiple critical depth thresholds - **0.05 m, 0.1 m, and 0.2 m** - not just the single
`validation.primary_threshold_m` (currently 0.01 m) production uses today. I.e. for every
region, report HR/FAR/CSI/bias at each of the three thresholds, for all three comparisons
(local-eikonal vs benchmark, global-eikonal vs benchmark, bathtub vs benchmark) plus
bathtub-vs-eikonal (both local and global) - a 3-threshold x multiple-comparison grid per
region, not a single number. Note: config.yml's own comment on `primary_threshold_m`
already records an earlier Wales/Scotland sweep at 0.10/0.05/0.01 m (CSI/HR improved
monotonically down to 0.01 m there) - this new sweep is for the bathtub/local/global
three-way comparison specifically, not a re-litigation of production's own default
threshold.

Not scoped or started - revisit once SF Bay's sample is scored.

**Section 8 follow-up (2026-11-08): DEM source corrected (NOAA 1m -> USGS 3DEP 10m), but the
nodata-edge mask mechanism does not transfer - stopped before any simulate/score run.** User
learned `sf_bay_lidar_dem` was pointed at the wrong source entirely - swapped in **USGS 3D
Elevation Program 1/3 arc-second (10 m) DEM**, distributed by OpenTopography (DOI
10.5069/G98K778D, US Government Public Domain), full replace of the NOAA 2025 1 m
hydro-flattened LIDAR. Done:
- `preparation/sf_bay_usgs10m_dem.py` (new, replaces `noaa_sfbay_lidar.py` in
  `run_preparation.py`'s opt-in step list) reprojects the hand-downloaded
  `output_USGS10m.tif` (NAD83 geographic, nodata -999999.0) to EPSG:26910 @ 10 m ->
  `sfbay_dem_usgs10m.tif`. Ran for real.
- `data_catalog_local_input.yml`'s `sf_bay_lidar_dem` entry updated in place (same key):
  new path, `pixel_size_m: 10`, `nodata: -999999`, citation/license as given by the user
  (US Government Public Domain, not `[ASSERTED]`), `native_datum: navd88_geoid18` kept
  unchanged - this product's 2021 vintage and the independently-downloaded
  `us_noaa_g2018u0.tif` (NGS GEOID18 CONUS grid, also in the same directory) both corroborate
  GEOID18, so this was not reopened as a question.
- `preparation/compute_navd88_itrf2014_shift_raster.py` rerun over the new DEM's actual
  (wider) extent (`-122.75 37.19 -121.70 38.31`) - the old cached `navd88_itrf2014_shift.tif`
  didn't reach the new DEM's southern/eastern edges. Shift range [-36.08, -31.46] m, same
  GEOID18 grid-based operation verified (accuracy 0.015 m) as before.
- `preparation/build_sf_bay_fine_tiles.py`'s hardcoded `sfbay_dem_m.tif` path replaced with a
  lookup of the catalog's own `sf_bay_lidar_dem` entry (was drifting from the catalog even
  before this session). Rebuilt Alameda: 187 candidates, 55 no-coverage, 77 above the 5 m
  max-waterlevel ceiling, **54 tiles kept (hop=0: 40, hop>=1: 13, 1 unreachable)** - vs. the
  old 49 tiles (hop=0 36/hop>=1 13, 0 unreachable). Different split is expected (seamless
  nationwide coverage vs. the old survey-limited footprint), not investigated further.

**Stopped here - a real blocker found before any preprocess/simulate run:** sampled 5 of the
40 new hop=0 tiles directly (clipped DEM window + `derive_local_water_mask`, the mechanism
built in this session's earlier mask-derivation fix). **All five have `frac_nodata = 0.0` -
zero nodata anywhere in the tile - so every pixel is classified `land`, zero `ocean`/`lake`/
`river` cells, in all five.** Checked why directly: the raw `output_USGS10m.tif` has **no
nodata at all** anywhere in its whole downloaded extent (checked via a decimated full-raster
read) - USGS 3DEP's seamless product fills open water with a valid elevation (confirmed: the
Bay Bridge/open-bay area reads exactly `0.0 m`, not nodata) rather than leaving a nodata gap
the way the old survey-limited NOAA LIDAR did.

This breaks the core assumption the nodata-edge-detection mask mechanism (this session's
earlier fix, `src/rasters.derive_local_water_mask`) depends on - "a nodata component touching
the tile edge is open water the source didn't survey" does not apply to a seamless DEM with no
nodata at all. Consequence if run as-is: every local-input SF Bay tile would classify entirely
as land, including the open Bay itself, so hop=0 tiles would have no `ocean`-coded cell for
`coastline_mask` to anchor direct boundary-station seeding on - a different, new failure mode
from anything diagnosed so far for England/Wales/the old NOAA DEM.

**Not resolved, no code changed beyond what's listed above - needs the user's direction.**
Candidate approaches, none started:
(a) For this source specifically, skip `derive_mask_from_dem` and fall back to the original
    global-mask-based `extract_dem_mask` path (same as `deltadtm` tiles use today) - simplest,
    but reintroduces the global mask's known land/water misclassification risk inside this
    DEM's footprint (the diked-pond-style problem this session's fix was built to avoid),
    just without the mitigating "trust real local elevation as land" step this source's
    elevation values would otherwise have earned it.
(b) Classify open water by elevation/flatness instead of nodata for this source (e.g. a
    near-zero, large, edge-connected flat region) - more heuristic, no precedent in this
    codebase, risk of misclassifying real low-lying flat land as water.
(c) Some hybrid: use the global mask only to seed direct (hop=0) boundary forcing (its one
    remaining, coarser job per this session's earlier plan), but still trust 3DEP's own
    elevation unconditionally as the land surface everywhere - effectively (a) restricted to
    the seeding step only, not the whole per-pixel classification.
Stopping here - no preprocess/simulate/score run attempted with the new DEM yet, so nothing
downstream (merged chunks, scored metrics) has been touched or needs reverting.

**Resolved (2026-11-08): user's direction was option (b), generalized** - classify open water
by a *flat-fill elevation* signal (not nodata) for this source, not by elevation/flatness
heuristics across the board. `derive_local_water_mask` gained `flat_fill_value: float | None`
(default `None`, so every other source's behaviour is unchanged): the water-candidate test
becomes `(dem_raw == nodata) | (dem_raw == flat_fill_value)`, same edge-component/majority-vote
classification logic as before either way. `sf_bay_lidar_dem`'s catalog meta sets
`flat_fill_value: 0.0`. Threaded through `extract_dem`/`extract_local_dem_mask` and the
`extract_dem`/`extract_dem_mask` Snakemake rules (new `flat_fill_value` param, sourced from the
catalog same as `native_datum`/`pixel_size_m`). One correctness fix needed inside `extract_dem`:
the vertical-datum offset is added to every valid cell *before* `derive_local_water_mask` was
being called, which would have shifted a flat-fill 0.0m cell away from exactly 0.0 - fixed by
capturing the DEM's raw (pre-offset) values specifically for the mask classification call.
4 new unit tests (edge-touching flat-fill -> ocean by vote; interior flat-fill -> land;
`flat_fill_value=None` leaves a real 0.0m cell untouched). `pytest -m "not needs_data"`: 83
passed (was 80).

Verified empirically on 8 sampled hop=0 Alameda tiles before running anything for real: 7/8
found >=1 edge-connected 0.0m component correctly classified as ocean (the 8th simply has no
literal 0.0m water within its own padded footprint - not every hop=0 tile needs to).

**Also found and fixed during the real run (both pre-existing, not caused by the DEM swap):**
- `sf_bay_local_input.yml` was missing the scenario-scope override every other local-input
  config already has (`wales_local_input.yml`, `england_local_input.yml`,
  `scotland_local_input.yml`, `calibration_500_tiles.yml`) - `boundary_conditions.return_periods`/
  `waterlevel_names` restricted to just what the benchmark scores (RP100/SLR_0,
  `validate_sf_bay.py`'s own `OUTPUT_TAG`), plus `adaptation.slr_intensities: []` (the
  Snakefile's `WATERLEVEL_NAMES` is the union of the two). Preprocess job count 2747 -> 327;
  `simulate` ~2430 -> 54. Saved as a standing feedback memory so this gets checked automatically
  on every future local-input config.
- A hop>=1 tile's `run_eikonal` can be scheduled by Snakemake before its hop<k neighbour's own
  job, even at `--cores 1` (no declared Snakemake edge for the implicit neighbour-seed read -
  same already-documented limitation as this file's "Known behaviour" section). Worked around
  by running `simulate` wave-by-wave in ascending `hop_distance` (same pattern as
  `run_delta_floodmaps.py`'s `run_simulate_stage`, reused for one-off local scenarios) rather
  than a flat `snakemake simulate` call.
- The standard `postprocess`/`merge_chunk` rule assumes every tile already shares the global
  EPSG:4326 chunk grid - SF Bay's tiles are native EPSG:26910, same as England's. Used
  `preparation/merge_england_local_tiles.py` (generic despite its name - takes any local-input
  `--config`) instead, matching England's own established pattern.

**Three-way comparison, full Alameda sample (`validate_sf_bay.py`, grid A = coarsen-to-model,
RP100/SLR000, 0.01 m threshold):**

| | HT | FAR | CSI | bias | RMSE_flooded (m) | MAE_flooded (m) | model flooded px (tp+fp) |
|---|---|---|---|---|---|---|---|
| NOAA 1m DEM, before mask fix | 0.9998 | 0.9337 | 0.0663 | 15.07 | 11.80 | 11.79 | 357,630,408 |
| NOAA 1m DEM, after mask fix | 0.999999 | 0.9626 | 0.0374 | 26.75 | 11.73 | 11.73 | 634,736,009 |
| **USGS 3DEP 10m DEM, flat-fill mask** | **0.6305** | **0.8633** | **0.1266** | **4.611** | **0.896** | **0.835** | **1,130,896** |

The pathological implausible-depth mechanism (11+ m RMSE among flooded cells, both NOAA-DEM
rows) is gone with the USGS10m source - RMSE/MAE among flooded cells drop to under 1 m, and
bias drops from 15-27 to 4.6 (still over-predicting, but not by an order of magnitude). The
trade-off: hit rate drops sharply (1.00 -> 0.63) - the coarser 10m DEM misses much more of the
benchmark's wet area than the 1m NOAA LIDAR did, consistent with this being a real resolution
loss, not a new artifact. FAR stays high (0.86) but improves over both NOAA-DEM rows. Not
investigated further this session (the resolution/HT trade-off itself, or whether a 0.05/0.1 m
threshold sweep - already planned below - changes this picture) - open for a follow-up pass.

## Git history rewrite (after the merge)

History holds ~1.2 GB of old files that are no longer tracked (209 MB packed): `sfincs_tiles/*.npy`
(tile306 / tile1669 arrays, up to 102 MB each), `batch_logs/`, `batch_logs_simulate_regions/`,
`run_timings.csv`, `run_postprocess.log`, `preparation/logs/`, `adaptation_validation_output/`,
`tests/*/output/`, `tests/*/plots/`. Rewriting changes every commit hash and needs a force push.

1. Merge `cleanup` into `main`, push, and make sure no clone has unpushed work (local repo,
   cluster `<code_root>`).
2. Install the tool: `pip install git-filter-repo`.
3. Work on a fresh mirror, not your working repo:
   ```
   git clone --mirror <repo_url> gfm-mirror.git
   cd gfm-mirror.git
   git filter-repo --invert-paths \
     --path-glob 'sfincs_tiles/*.npy' --path batch_logs/ --path batch_logs_simulate_regions/ \
     --path run_timings.csv --path run_postprocess.log --path preparation/logs/ \
     --path adaptation_validation_output/ --path-glob 'tests/*/output/*' --path-glob 'tests/*/plots/*'
   git count-objects -vH        # check size-pack dropped
   git log --oneline -5 main    # spot-check
   git push --force --mirror
   ```
4. Re-clone every working copy (copy the gitignored files across: `config_local.yml`,
   `*_materialized.yml`, `.cleanup_baseline/`), or `git fetch && git reset --hard origin/<branch>`.
5. Old hashes in docs and messages change; `.git/filter-repo/commit-map` in the mirror maps old to
   new (e.g. for AUDIT.md's `git show 89e130e:AUDIT.md`).

## SFINCS post job warnings (cal_post_sweep_298174.err)
- [ ] `ERROR 1: PROJ: proj_create_from_database: Open of .../envs/gfm/share/proj failed` in the post job after `unset PROJ_LIB PROJ_DATA GDAL_DATA`; outputs were still written. Find which plot script triggers it and whether any reprojection silently fell back.
- [ ] `constrained_layout not applied because axes sizes collapsed to zero` from `analysis/_figure_style.py:132` during `run_calibration_sweep_analysis.py`; identify the figure (stderr is not interleaved with stdout) and fix its layout.
- [ ] Tile 1359: `run_sfincs_tile.py postprocessing failed` (job 297351); SFINCS output exists, rescore it.

## SFINCS calibration vs production, remaining differences
- [ ] Calibration runs have no static two-component level (`sfincs_tiles/run_calibration_models.py:9-12`); at SLR_0 it is MDT + 0.049 m.
- [ ] `sfincs_tiles/run_final_tile.sh:55` copies `boundaries_RP100_SLR_0.gpkg` only when missing: after a product rebuild the calibration dir must be reset (plan step `reset_sfincs`) or the copies go stale.
- [ ] `build_line_forcing.py` drops forcing points > 55 km from any hydrograph station (tile 1082: 19 of 264); SFINCS fills those cells from the neighbouring points. Check how many tiles lose points after the rerun.
- [ ] Tile 891 (Cobequid Bay head, -63.8 to -63.6 E, 45.3-45.4 N): production eikonal seeds up to 19.15 m RP100 (product A; 467 C1 forcing points > 10 m). Check the station/coastline-node levels there after product B (`sfincs_tiles/findings_coast_boundary.md`, stage 1).
- [ ] Seeds stay local (`flood_model.flood_depth_dense` blocks the open sea): production and calibration eikonal outputs predate it and are not re-run by Snakemake (code edits are not a rerun trigger). Re-run production and the calibration sweep, then re-check friction_scale_factor (calibrated with levels crossing the sea). Tile 891 fsf0.35 vs R3 SFINCS: eikonal-only 150 -> 58 km2, CSI 0.734 -> 0.838; tiles 31/646 small gains, 978 unchanged.
- [ ] Tile 891 eikonal-only patch at -64.46 E, 45.12 N (after local seeds): fed over 6 km of land from an 8.87 m seed; product A's boundary points jump 4.46 -> 8.89 m within 2 km on the west shore of Minas Basin (points 938/939 of `boundaries_RP100_SLR_0.gpkg`, -64.377 E 45.126/45.146 N). Product B has 7.65/7.43 m there. Re-check once the calibration inputs are re-extracted from product B. Cobequid Bay head is still 19.10 m in product B.
- [ ] Local validation plan (`hpc/plans/local_validation.yml`): `solve_minutes` in the six `*_input.yml` `hpc.wave_packing` are estimates (1 m: 2 min, production tiles: 1 min, SF Bay 10 m: 0.5 min). After the first runs, refit them from `<model_outputs>/run_timings/*.json` (`elapsed_s`) and peak memory from `sacct -o MaxRSS`; a job over `simulate_packed`'s 8 h leaves missing triples for `gfm_hpc run simulate --resume`.
- [ ] Local validation plan: variants run at config.yml's parameters (fsf 0.35, rate 0.125), the capped ones not calibrated on their own; rematerialize with `--selection <variant_selection.json>` once the SFINCS post job writes it.
- [ ] Local scoring of all England (`rescore_floodzone3_local.py`, `rescore_1km_fp_buffer_local.py`) is one process looping 8192 px blocks over the VRT of ~300 chunks; runtime at that size unmeasured (validation profile: 2 days).
- [ ] `exposure_table` (`england_local_input.yml` validation.runs) has no SF Bay row although both SF Bay runs now exist (`exposure_validation_report.py --local-vs-global sf_bay ...`); TODO.md's "With the later global run" item above is out of date.
- [ ] Scotland and New Brunswick are scored from the production run (`validate_country.py --country GBR|CAN`); no plan step does it after `production_run` in `hpc/plans/hydrax_rerun.yml`.
- [ ] `snakemake_workflow/rules/simulation.smk:57` passes `raster_config` to run_eikonal.py, which no longer uses it (out-of-memory tiles fail instead of writing nodata); removing the param changes the rule's params, a rerun trigger for every run_eikonal output.
- [ ] `england_hop_test.yml` has a `dem_source_manifest` but no `postprocessing.native_chunk_m`/`native_merge_jobs`: its postprocess generation now fails until they are set (the hop test is out of the validation plan).
- [ ] hydrax_rerun state on Hydrax: `production_preprocess` done with 41/120 jobs not COMPLETED and PROJ errors (`Open of .../envs/gfm/share/proj failed`); `sfincs_duration` failed (no `variant_selection.json`). The global-input preprocess of the validation plan rebuilds missing inputs of its own tiles only.
- [ ] All-Wales local input (`wales_local_input.yml`, `--region wales`): the grid built locally into scratch has 346 tiles (hop 0-5: 244/60/25/9/5/3), sized to `n_nodes: 6` and `native_merge_jobs: 3`; the plan's `wales_tiles` step rebuilds it on Hydrax (~25 min locally over the share). The Severn Estuary sample's outputs stay unused under `{root}/wales_local_input/{model_outputs,merged_results,validation,processed_inputs}`.
- [ ] SFINCS forcing points take the eikonal seed level of their nearest coastline cell (`sfincs_tiles/build_line_forcing.py` `level_at_nearest_seed`); a point several km offshore can pick a seed on another stretch of coast, so its peak sits up to 6 cm below the nearest COAST-RP station (2 % of 739 stations > 2 cm low in tiles 796/927/1248/1972/2862; median 0). Small; consider the IDW of the stations at the point itself.
- [ ] 20-31 % of SFINCS waterlevel-boundary cells (msk 2) touch the active domain only diagonally, so SFINCS never updates them and their zs stays at zsini all run (tiles 796/927/1248/1972/2862). No effect on the solution; they show as stale zsmax in sfincs_map.nc, and `plot_sfincs_tile_diagnostics._zsmax_lonlat` can read one as a false 2 m dip.
- [ ] Exposure reduce jobs glob every `pass1_batch_*.json` / `pass2_batch_*.pkl` (`generate_hpc_exposure_jobs.py` `_add_reduce_shares`, `_add_reduce_write`): parts of an earlier dispatch with more batches would be added too; unchecked.
- [ ] Postprocess snakemake batches staged the tile grid with a fresh mtime and could run every rule, so each merge job re-preprocessed and re-solved all its tiles (`--rerun-triggers=mtime`), racing parallel batches over the same inputs. Fixed for new jobs (`src/hpc_common.py` `stage_tile_grid_lines`, `generate_hpc_postprocess_job.py` `--allowed-rules`); production merged chunks written by hydrax_rerun before the fix may hold tiles solved inside merge jobs.
- [ ] England local packing: wave-0 jobs of 216 solves took ~3 h on 4 cores (~3.3 core-min per solve vs `solve_minutes: 2.0`); refit with the run timings (see the `solve_minutes` item above).
- [ ] `boundary_test/review_diagnostics.py` and `docs/figure_scripts/plot_gauge_validation.py` still label the "all gauges within 25 km" tide rule "25 km (production)"; production uses the through-water (OSM) rule.
- [ ] The selected `friction_scale_factor` 0.35 / `uniform_attenuation_m_per_km` 0.125 rest on a 70 h window around the peak. SFINCS is rerun on the whole hydrographs for all 1,500 tiles (144 h; 240 h on 105 tiles; built 2026-11-30/12-01); as of 2026-12-02, 588 tiles have their variant runs and calibration_result.json, the rest are in the running batch. Then rerun the sweep and re-select (10-tile window test: area +20 %, uniform optimum 0.125 -> 0.1). The `_cap` runs and duration runs on the old SFINCS models raise (`sfincs_tiles/run_calibration_models.py` `sfincs_hydrographs`).
- [ ] 150 of the 1,500 calibration tiles blend ±72 h and ±120 h stations and simulate only ±72 h (`sfincs_tiles/build_line_forcing.py` `common_window`); a seam-free ±120 h needs the product to build ±120 h series for the neighbours of long-surge stations.
- [ ] Product hydrographs of 445 stations (RP100, north of 60 S) exceed the level at time 0 by > 1 cm elsewhere in their window (max 0.86 m over all RPs): the peak is off-centre, so `time_within_peak` and the common shape reference use that peak. Check the generator's high-water selection (`src/storm_tide_product.py:623`).
- [ ] After the tile-grid rebuild (`hpc/plans/sfincs_rerun.yml` `tiles_swap`): the global-input tile subsets under `processed_inputs/mask/{validation,calibration}` hold old tile ids; rebuild before any run of `*_global_input` (`local_validation.yml` `global_tiles`). Delete `model_outputs*.before_rebuild` by hand.
- [ ] `england_lidar_dem` (`data_catalog_local_input.yml`) now points at the EA 2m DTM
  (`preparation/ea_coastal_dtm.py`, `lidar_dem_2m/dtm_2m_2022_coastal.vrt`), swapped from the
  1m product to test whether the 2m-vs-undefended-benchmark DEM/benchmark mismatch
  (TODO.md ~line 138, "England's catastrophic full-country FZ3 score...") narrows the local-
  vs-global gap. Not yet run: needs `python preparation/run_preparation.py ea_coastal_dtm
  --config snakemake_workflow/config/config.yml` (fresh download, same WCS tile loop, new
  directory so the old 1m tiles under `lidar_dem/` are untouched), then re-running
  `england_local_input`. `preparation/convert_england_dtm_to_goco06s.py` still hardcodes
  `dtm_1m_2022_coastal.vrt` (line 156) and is now stale relative to the catalog - unused while
  `native_datum: native` (no GOCO06s bridging), but will break if that opt-in step is ever run;
  update its `vrt_path` first if so.
- [ ] **Wales's 2m-resampled-DEM test does NOT replicate England's defended/undefended-benchmark
  bias flip - and the comparison to the 1m baseline is confounded by two independent calibration
  changes, not (mainly) by DEM resolution (2026-12-02, thorough root-cause pass below).**
  `preparation/wales_resample_2m_dem.py`, full 346-tile all-Wales grid, `validate_wales_local_input`
  job 305287, `wales_nrw_floodzone_seas` benchmark: local (2m) country-wide RP100 HR=0.450/
  FAR=0.0067/bias=0.453, RP250 HR=0.502/FAR=0.0070/bias=0.506 - badly underflooding, and now scores
  WORSE than global-input (DeltaDTM ~25-30m) on the identical benchmark (global country-wide RP100
  HR=0.651/FAR=0.0226, RP250 HR=0.668/FAR=0.0260; sub-region severn_estuary 0.793/0.804, menai_strait
  0.835/0.849). Same-region check against the agreement-map panel's own annotations: severn_estuary
  local (2m) HR=0.49 (RP100)/0.58 (RP250), down from the 1m baseline's 0.775/0.80 (Section 6 above) -
  confirmed a real, same-footprint regression (see ID-reuse check below), not a scope artifact.
  **Investigation (several false leads corrected in sequence, root cause below) - picked the biggest
  visible under-prediction block in the severn_estuary panel (south/English bank, lon -3.09..-2.98,
  lat 51.51..51.58) and traced it down to 8 tiles (232, 236, 237, 240, 241, 294, 295, 297, found by
  scanning every tile's `inputs/model_bbox.json`):
  1. *Not a connectivity/seeding gap*: none of the 8 are in `skipped_tiles`; their
     `results/waterdepth_RP100_SLR_0.tif` have real, substantial wet fractions (0.4-46%) and
     plausible depths once the unit was read correctly (`src/rasters.py` `DEM_SCALE`/`src/merge.py`
     `WATERDEPTH_SCALE` = 100, i.e. int16 CENTIMETRES, not the mm I first assumed - real max depths
     are ~13-14 m, consistent with the Severn's extreme tidal range and a DEM min of -5 to -6 m there).
  2. *Not simply "real defended high ground" either*: per-tile wet-cell water surface (dem_m+depth_m)
     is tight and consistent (tile 241 median 8.10 m, p10-p90 7.68-8.23 m) - a real local design
     level. A large fraction of each tile's dry cells sit BELOW it (tile 232: 47% below the wet p10;
     tile 241: 73%) - the opposite of the defended-high-ground signature, which would put dry cells
     above the water surface. Tile 297 is the outlier (only 9.5%), so not uniform across the block.
  3. *Not the scoring script mis-flagging permanent water as a miss*: the single steepest-looking
     gateway cell I first sampled (dem=0 m, mask.tif ocean-class) WAS correctly excluded when I
     reproduced the real scoring call (`validation.window_scoring_domain`) end-to-end with the
     project's own catalogs - `domain_mask` was all-False there (correctly treated as permanent
     water). But reproducing the same call over the whole visually-flagged bbox shows the dominant
     category is genuinely UNDER/FN (40.7% of the box; AGREE only 2.1%, NODATA/water-excluded only
     19.2%) - so permanent-water misclassification explains only a minority of the area, not the
     defect. (Also noticed in passing: the panel's "Local input (EA LIDAR + EA boundary)" title is a
     hardcoded string in `plot_local_vs_global_agreement.py:328`, always shown regardless of which
     scenario's data is actually plotted - cosmetic, not a data bug.)
  4. *Not the 8-tile-connected-component "biggest blob" either* - that was the ocean mask itself
     (`mask.tif` ocean_code, `src/flood_model.py` `coastline_mask`/`open_sea_mask`: confirmed
     correctly edge-connected, not treated as inland "pond" speckle). Re-ran the connected-component
     search excluding ocean cells: the real land-only under-prediction blob in tile 241 is 1.83M
     cells, hop_distance 0 (self-seeded from boundary stations, not hop-dependent), `outcome: solved`
     with `outer_converged`/`inner_converged: true` throughout (`run_timings/241_RP100_SLR_0.json`) -
     the solver ran to completion, this isn't a truncated/non-converged solve. None of these 1.83M
     cells are themselves coastline cells (0 overlap) - they sit 0.5-2.6 km inland (min 513 px at
     2 m), relying on friction-attenuated propagation, not direct sea contact.
  5. *Not a 2m-averaging-creates-a-barrier artifact*: sampled 30 random cells in that land blob
     against the ORIGINAL 1m source COG (`wales_dtm_32bit_cog.tif`) at the identical location - 2m
     and 1m elevations agree closely (usually <0.1 m, worst ~0.4 m apart), real elevations 5.4-7.6 m,
     i.e. these cells sit only 0.1-2.3 m below the local ~7.7-8.1 m design level, not at some
     artificially-raised value. No averaging-created-barrier signature found.
  6. **Root cause (confirmed via `git log -p -- snakemake_workflow/config/config.yml`): the
     calibration itself changed between the two runs, independent of DEM resolution.** The 1m Severn
     Estuary baseline ran 2026-11-06 (Section 6 above). Commit `9f06459` ("local validation",
     2026-11-26) recalibrated `simulation.flooding.friction_scale_factor` from 0.25 to 0.35 (+40%
     attenuation per metre travelled - SFINCS-calibrated on a much larger 1500-tile sample,
     deliberate and documented, not an accident) and simultaneously toggled
     `duration_correction.enabled` true->false (further changed false->true->false and eventually
     removed from config entirely by Dec 1, so its net final state is murkier - flagged but not
     resolved). `friction_scale_factor: 0.35` is confirmed unchanged through this run's actual
     simulate step (wave jobs ran 2026-12-02 02:10-03:10, confirmed via `hpc_jobs/logs`; the next
     config.yml change to this area, commit `f46f502` "one-pass solver", landed at 07:53 the same
     day, AFTER simulation had already run - also explains why `run_timings` shows the "sweeps" +
     `obstacle_coupling` solver path, not today's new default `eikonal_solver: one_pass`). A 40%
     higher attenuation-per-metre directly reduces inland flood reach everywhere, which is exactly
     the mechanism in play here (land 0.5-2.6 km inland, 0.1-2.3 m below the local level, failing to
     flood). **This means the 0.775/0.80 (1m) vs 0.49/0.58 (2m) severn_estuary comparison is not a
     clean DEM-resolution test - it is confounded by a real, substantial, independently-motivated
     recalibration that happened in between**, and likely explains some or most of the apparent
     regression on its own.
  7. **Correction (user pushback, 2026-12-02): point 6 does NOT explain new-local-vs-new-global,
     only new-local-vs-old-local - retracted that broader implication.** User's objection is
     correct: the per-metre friction rate is applied along the real physical path length regardless
     of grid resolution (cost-distance integrates rate x metres travelled), `wales_global_input.yml`
     has no override, so it inherits the identical current `friction_scale_factor: 0.35` - so the
     SAME scalar change cannot, by itself, explain local scoring worse than global within today's
     run (it predicts a similar-sized regression on both sides, not an asymmetric one), and global's
     severn_estuary score barely moved (0.820->0.793) while local's cratered (0.775->0.49) is the
     tell. Checked instead whether today's "global" number is even a fresh 0.35-era result: it is
     NOT - `wales_global_input/merged_results/chunks/waterdepth_N50W005_RP100_SLR_0.tif` (the chunk
     covering severn_estuary) is dated 2026-11-29 03:46, with `provenance_N50W005_RP100_SLR_0.tif`
     showing production tile **2463** as the sole contributing tile there (confirmed real, non-
     nodata depth values, not an empty/placeholder merge). But production tile 2463 (bare
     `model_outputs/2463`, same for neighbours 2455/2457/2459/2461) currently has only an `inputs/`
     folder, rebuilt 2026-11-30 07:46-09:13 (AFTER that merge), and NO `results/` at all - i.e. its
     prior solve was wiped (presumably by the ongoing `hydrax_rerun` production controller re-
     prepping it for a fresh solve) and it has not been re-solved since. So the Nov-29 merged chunk
     our validation job actually read is an orphaned snapshot of whatever calibration was active
     when 2463 was last (really) solved - quite possibly still friction_scale_factor=0.25, same as
     the Nov-6 baseline - not a verified 0.35-era result. **Net: "global barely moved" is most likely
     because it's reading the same/similar stale data both times, not because attenuation is
     resolution-independent (which is still true in principle) - so neither "new local vs new
     global" nor "global is unaffected by the recalibration" should be trusted as a finding right
     now.** The one comparison that remains solid is old-1m-local (confirmed 0.25, 2026-11-06) vs
     new-2m-local (confirmed 0.35, this run) - a real, dated, same-scenario confound - but it says
     nothing about local vs global, and the global side of this whole validation needs the
     production rerun to actually finish (and be confirmed fresh-dated) before it means anything.
  Still open / not fully resolved: (a) whether the remaining gap (if any, after accounting for the
  calibration change) is pure friction-decay over distance - re-check on the fast-marching rerun,
  which has no obstacle-coupling cascade to rule out; (b) the cleanest fix for the open question itself: rerun
  the old 1m severn_estuary/menai_strait sample under the CURRENT config (friction_scale_factor=0.35)
  to isolate calibration-era effects from DEM-resolution effects, i.e. hold calibration fixed and
  vary only DEM resolution. **ID-reuse/renumbering ruled out** as a separate explanation: the old 1m
  run's own tile grid (`processed_inputs/mask/validation/wales_fine_tiles_severn_estuary.gpkg`, 21
  tiles, still on disk) has 8 tiles intersecting the SW block bbox at hop_distance 0-1, so that area
  was in-domain and scored back then too - not newly-scored territory. No Menai Strait local (2m)
  score or map exists at all this run (`--region wales` only, `wales_local_input.yml:66`) - needs
  its own rerun with `--region menai_strait` for a comparable number there.
  8. **Is 0.35 even locally optimal here? Checked against the SFINCS calibration sweep - no.**
     `domain_tiles_global.gpkg` tiles overlapping severn_estuary are 1852/1853/1854/1866, and Menai
     Strait 1848/1849/1865 (found by geometry intersection, not ID matching - an earlier ID-based
     match to `wales_global_input_tiles.gpkg`'s own scenario-local numbering was a false positive,
     same integers as unrelated tiles elsewhere; corrected). Of these, 1852/1853/1854 (Severn) and
     1865 (Menai) are in the ~1500-tile SFINCS calibration sample (`calibration_roughness_SFINCS/
     tile_ids.txt`, full per-tile dirs). The `eikonal_landcover_cap` variant sweep in
     `calibration_roughness_SFINCS/variant_runs_per_tile.csv` (the land-cover-friction x
     `friction_scale_factor` variant, matching production's friction source) covers parameter in
     {0.1,...,0.8} with per-tile CSI:
     | tile | 0.25 | 0.3 | 0.35 | 0.4 | 0.5 | 0.6 | 0.8 | CSI-peak |
     |---|---|---|---|---|---|---|---|---|
     | 1852 (Severn) | 0.760 | 0.775 | 0.783 | 0.795 | 0.813 | 0.836 | 0.852 | still rising at 0.8 |
     | 1853 (Severn) | 0.800 | 0.823 | 0.839 | 0.848 | 0.869 | 0.857 | 0.811 | peak ~0.5 |
     | 1854 (Severn) | 0.745 | 0.755 | 0.762 | 0.778 | 0.799 | 0.850 | 0.842 | peak ~0.6 |
     | 1865 (Menai)  | 0.903 | 0.911 | 0.915 | 0.918 | 0.912 | 0.897 | 0.854 | peak ~0.4 |
     For all four tiles, 0.35 is below the CSI peak - the better-fitting value locally is 0.4-0.8,
     i.e. MORE friction, not less. Bias also moves toward 1 (less under-prediction) as the factor
     rises on 1852-1854 - the opposite of the naive "more friction -> more attenuation -> more
     under-prediction" expectation, a real counter-intuitive finding worth investigating on its own,
     not yet explained. Caveat: this is tile-level SFINCS-vs-eikonal calibration data (point
     solves, not the production pipeline's merged/validated output), so it answers "is 0.35 locally
     optimal" (no) but does not by itself resolve the local-vs-global or DEM-resolution questions
     above.
  9. **Uniform-attenuation variant (`eikonal_uniform`/`eikonal_uniform_cap`) behaves intuitively -
     the counter-intuitive bias direction in point 8 is specific to the land-cover-friction
     variant.** `eikonal_uniform` applies a spatially constant rate (`src/flood_variants.py`,
     `sfincs_tiles/run_calibration_models.py:151`): `friction = full(dem.shape, rate_m_per_m)`,
     swept over `UNIFORM_RATES_M_PER_KM = (0.05,0.075,0.1,0.125,0.15,0.2,0.3,0.45)`
     (`sfincs_tiles/calibration_paths.py:18`) - a different axis than `friction_scale_factor`, not
     directly 1:1 comparable, but the analogous "how much attenuation" control. CSI/bias vs rate:
     | tile | 0.05 | 0.075 | 0.1 | 0.125 | 0.15 | 0.2 | 0.3 | 0.45 | CSI peak |
     |---|---|---|---|---|---|---|---|---|---|
     | 1852 | .741/1.33 | .755/1.27 | .789/1.20 | .805/1.15 | .841/1.08 | .867/1.02 | .846/.91 | .699/.72 | 0.2 |
     | 1853 | .765/1.30 | .766/1.13 | .841/.99 | .852/.94 | .849/.92 | .841/.90 | .804/.84 | .700/.71 | 0.125 |
     | 1854 | .610/1.63 | .616/1.52 | .648/1.42 | .680/1.33 | .720/1.24 | .805/1.07 | .835/.91 | .683/.70 | 0.3 |
     | 1865 | .874/1.12 | .890/1.09 | .902/1.07 | .909/1.05 | .913/1.03 | .914/.99 | .865/.92 | .804/.85 | 0.2 |
     (`eikonal_uniform_cap` tracks within ~0.01-0.03 CSI of these at every rate, same shape.) Here
     CSI rises then falls (interior peak at a moderate rate) and bias falls monotonically through
     1.0 as rate increases - more attenuation -> less flooding -> bias moves from over-prediction
     toward/through under-prediction, exactly as naively expected. This is the OPPOSITE bias
     direction from the land-cover variant in point 8, where bias moved toward 1 (less under-
     prediction) as the factor rose, with CSI still improving at the top of the sweep. So the
     counter-intuitive behaviour is a property of the land-cover-friction formulation specifically
     (e.g. how `friction_scale_factor` interacts with per-class rates or a cap), not of attenuation
     sweeps in general - narrows what needs explaining, still unexplained.
  10. **Mechanism found: it's `VolumeCap`, not a friction clamp, driven by the tiles' dominant
      land-use classes via volume generated vs. the storm's physical inflow budget.** `"cap"` in
      `eikonal_landcover_cap` toggles `volume_cap.enabled` -> `event_volume.VolumeCap`
      (`src/event_volume.py`): an independent POST-HOC correction, unrelated to friction encoding,
      that caps each coast-connected flood patch at the max volume that could physically enter
      through its boundary ring during the storm hydrograph at a fixed velocity, trimming the
      lowest-priority (most-attenuated) cells first when modelled volume exceeds that budget.
      Confirmed by pulling the UNCAPPED `eikonal_landcover` variant (not checked before): it is
      intuitive - bias falls monotonically through 1.0 as `friction_scale_factor` rises (tile 1852:
      1.28->1.24->1.16->1.12->1.04->0.99->0.91 at fsf 0.25->0.8). The CAPPED variant on the same
      tile instead rises then plateaus (0.87->0.89->0.92->0.94->0.93->0.93->0.91) - non-monotonic,
      inverted at low fsf. Same shape in 1853/1854; tile 1865 (Menai) shows almost no divergence
      between capped/uncapped (stays monotonic either way).
      **Land-cover link**: dominant classes (Copernicus LC100 via `lu_to_roughness_lookup.csv`) are
      overwhelmingly LOW-Manning's-n: 1852 Grassland 38.9% (n=0.034) + Cropland 9.9% (n=0.037);
      1853 Cropland 49.6% + Grassland 19%; 1854 Cropland 39.1% + Grassland 13.5%; 1865 is 76.6%
      open sea (n=0.02) + 15.4% grassland. At LOW `friction_scale_factor` these already-low base
      rates scale down further, letting the plume spread far across the flat Severn lowlands and
      generate volume that overshoots VolumeCap's storm-inflow budget for those coast-connected
      patches - so the cap trims real flooded area back, WORSENING under-prediction at low friction.
      As the factor rises, land-cover-scaled friction alone already limits spread/volume, so
      VolumeCap engages less and trims less - bias recovers toward 1. Menai barely shows this
      because its patches rarely exceed budget. **So yes - the counter-intuitive bias direction in
      point 8 is linked to the dominant (low-friction, flat, wide-open) land-use classes, but via
      volume generated against the storm's physical inflow budget, not via any friction ceiling.**
      Not yet verified against the production pipeline's actual merged Severn/Menai output (point
      7's stale-data caveat still applies there) - this is calibration-sample tile data only; also
      unconfirmed whether `volume_cap.enabled` is even on in the current production config.yml.
  11. **Population-level sweep (1483/1500 calibration tiles with complete sweep data) - current
      production `friction_scale_factor=0.35` is close to but not exactly the population mean's
      CSI peak; Severn/Menai tiles' 0.4-0.8 preference is above-average, not representative.**
      Full per-tile CSI tables written to
      `uniform_cap_csi_by_tile.csv` / `landcover_cap_csi_by_tile.csv` (session scratchpad; 17 tiles
      excluded for partial sweep data). Aggregate CSI, `eikonal_landcover_cap` (friction_scale_factor):
      mean peaks at fsf=0.3 (0.830), fsf=0.35 close behind (0.827); but PER-TILE argmax mode is
      fsf=0.1 by a wide margin (514/1483 tiles), secondary mode at fsf=0.8 (141 tiles) - population
      mean and per-tile mode disagree, i.e. a long tail of low-friction-preferring tiles pulls the
      mode down while a smaller high-friction-preferring group (incl. the Severn/Menai tiles from
      point 8) pulls the mean's peak higher. `eikonal_uniform_cap` (rate m/km): mean peaks at 0.1
      (0.830), per-tile mode also lower, at 0.05 rate (624/1483 tiles). Min/max are 0/1 at every
      sweep value for both variants (some tiles always perfect, some always fail - expected tail,
      not informative alone). Net: 0.35 is a reasonable population-average choice, not obviously
      wrong, but it is well below what the Severn/Menai calibration tiles specifically prefer
      (0.4-0.8) - consistent with point 10's VolumeCap/land-cover mechanism being more pronounced
      in flat, low-friction, wide-open coastal lowland tiles like these than in the sample at large.
  12. **RETRACTION (user caught it, 2026-12-02): `variant_runs_per_tile.csv` is stale; points 8, 10,
      11 above are unreliable for 2 of the 4 target tiles and for the whole population aggregate -
      do not cite points 8/10/11's exact numbers without re-pulling from live `calibration_result.json`
      first.** Real tracker (`check_calibration_progress.py --base-dir-name
      calibration_roughness_SFINCS`, counts a tile done only when `outputs/calibration_run.done`
      exists) shows stage-2 done=583/1500, running=16, pending=901 - NOT 1483 "complete" as point 11
      claimed. Cause: `variant_runs_per_tile.csv` is a snapshot written by `compute_variant_metrics.py`,
      last modified **2026-12-01 15:51**, aggregating whatever `calibration_result.json` files
      existed at that time - under the OLD `eikonal_solver` (sweeps), not current `one_pass`
      (config commit `f46f502`, landed 2026-12-02 07:53). The pipeline then reset and began
      re-running under `one_pass`: a reset event at **2026-12-02 08:01-08:03** removed prior eikonal
      result files for not-yet-rerun tiles (bathtub/straight_line variants, unaffected, were left
      alone). So the stale CSV's "1483 complete" mixes genuinely-done tiles with tiles whose old
      results were later deleted - it does not reflect what exists on disk right now.
      **Direct, on-disk check of the four target tiles today:**
      - **1852, 1854: WIPED, currently PENDING.** `outputs/` has only bathtub/straight_line files
        (Nov 30-Dec 1); no `calibration_result.json`, no eikonal_landcover* files at all. Point 8's
        and point 10's numbers for these two tiles are NOT reproducible on disk right now and came
        entirely from the stale Dec-1 CSV.
      - **1853, 1865: freshly re-run TODAY under `one_pass`**, `calibration_run.done` +
        `calibration_result.json` both dated 2026-12-02. Re-pulled fresh fsf=0.35 values directly:
        1853 CSI=0.851/bias=0.927 (stale CSV had 0.839); 1865 CSI=0.918/bias=0.997 (stale had
        0.915) - close to the old numbers, same bias-toward-1 shape, so qualitatively still
        consistent, but the exact figures quoted in points 8/10 for these two should be re-cited
        from the live file, not the Dec-1 CSV.
      **Net**: points 8 and 10's land-cover/VolumeCap mechanism is still plausible (corroborated by
      1853/1865's fresh re-run matching the stale numbers qualitatively) but is now evidenced by only
      2 of the 4 original tiles, and under the OLD sweeps solver, not current `one_pass` - needs
      re-confirming once 1852/1854 are rerun under `one_pass`. Point 11's 1483-tile population
      aggregate is withdrawn outright: it indiscriminately mixes old-solver (now partly deleted) and
      new-solver tiles and should not be used until the `one_pass` rerun (583/1500 so far) completes
      and a fresh aggregate is pulled.
  13. **VolumeCap mechanism (points 8/10) does NOT apply to production - dead end for explaining the
      2m-DEM under-prediction; reset does not affect these tiles either; still no apples-to-apples
      1m-vs-2m comparison exists on disk.** Scope correction: the SFINCS calibration tiles
      (1852/1853/1854/1865) use **DeltaDTM** (global DEM), confirmed via `sfincs_tiles/
      build_elevation.py` - not local LIDAR - so that study only speaks to `friction_scale_factor`/
      VolumeCap defaults shared by local+global production, never to the local-2m-DEM question
      directly. And: `volume_cap.enabled: false` in `config.yml:298`, confirmed identically in
      both `wales_local_input_materialized.yml:115` and `wales_global_input_materialized.yml:112`;
      `git log -p` on config.yml shows every historical occurrence of `volume_cap:` is `enabled:
      false` - it has never been on. Production's `friction_source: "landcover"` matches the
      UNCAPPED `eikonal_landcover` variant, not `_cap`. VolumeCap cannot be trimming tile 241 or any
      other Wales tile because it never runs in production at all - points 8/10's capped-variant
      finding is real for the calibration study but irrelevant to the actual under-prediction.
      Reset stability reconfirmed: `wales_local_input_materialized.yml:87` points `model_outputs` at
      its own scenario-specific tree, fully separate from the bare production root the Dec-2 reset
      wiped; tile 241's inputs/results (rebuilt/written 2026-12-01 23:59-2026-12-02 02:32) predate
      and are untouched by the 08:01-08:03 reset. No re-verification needed for 232/236/237/240/
      241/294/295/297.
      **Resolution-driven-volume hypothesis: still open, untestable from existing data.** No 1m-DEM
      run exists anywhere under the current calibration (fsf=0.35, current solver) to compare
      against - the old 1m baseline lived in this SAME `wales_local_input/all_wales/model_outputs/`
      tree and was overwritten when the 2m run's inputs were built (tile 241's `dem.tif` rebuilt
      2026-12-01 23:59:55 with 2m inputs, destroying whatever 1m inputs/results preceded it). **Net:
      back to open item (b) below** - a fresh 1m rerun under current config is the only way to
      settle whether resolution (not calibration) is driving the gap; nothing newly found today
      changes that requirement, but it does rule out VolumeCap and the solver reset as competing
      explanations.
  14. **Correction to point 13's "no 1m data exists" overclaim, and real per-tile 2m breakdown for
      the 8 Severn tiles.** The 1m-era 0.775/0.80 severn_estuary numbers (TODO.md:1431-1434) are
      region aggregates from a SEPARATE, smaller 21-tile sample (`wales_fine_tiles_severn_estuary.gpkg`,
      its own tile numbering, built 2026-11-06) - that artifact (metrics table + agreement maps
      dated 2026-11-06 16:17) genuinely still exists on disk, so "no 1m data exists anywhere" was
      wrong; what's actually true and unchanged is narrower: for THESE SPECIFIC 8 tiles
      (232/236/237/240/241/294/295/297, part of the 346-tile all-Wales grid), every `inputs/dem.tif`
      was rebuilt 2026-12-01 23:59-00:04 and every `results/waterdepth_*.tif` rewritten 2026-12-02
      02:21-02:46 (2m era) - confirmed by direct timestamp check, no older file survives for any of
      the 8 - so no PER-TILE 1m comparison is possible for this exact tile set, only a region-level
      one against the separate 21-tile sample.
      **Real per-tile 2m metrics**, reproduced directly from `src/validation.py`
      (`window_scoring_domain`, `confusion_counts_soft`) against `wales_nrw_floodzone_seas`, scored
      over each tile's own extent:
      | tile | RP | HR | FAR | CSI | bias | model_km2 | bench_km2 |
      |---|---|---|---|---|---|---|---|
      | 232 | 100 | 0.085 | 0.001 | 0.085 | 0.085 | 1.26 | 14.74 |
      | 232 | 250 | 0.566 | 0.001 | 0.565 | 0.566 | 8.35 | 14.74 |
      | 236 | 100 | 0.112 | 0.000 | 0.112 | 0.112 | 1.01 | 9.02 |
      | 236 | 250 | 0.113 | 0.000 | 0.113 | 0.113 | 1.02 | 9.02 |
      | 237 | 100 | 0.032 | 0.000 | 0.032 | 0.032 | 0.82 | 25.74 |
      | 237 | 250 | 0.032 | 0.000 | 0.032 | 0.032 | 0.82 | 25.74 |
      | 240 | 100 | 0.045 | 0.000 | 0.045 | 0.045 | 0.005 | 0.10 |
      | 240 | 250 | 0.047 | 0.000 | 0.047 | 0.047 | 0.005 | 0.10 |
      | 241 | 100 | 0.511 | 0.001 | 0.511 | 0.512 | 11.62 | 22.70 |
      | 241 | 250 | 0.521 | 0.001 | 0.520 | 0.521 | 11.83 | 22.70 |
      | 294 | 100 | 0.034 | 0.002 | 0.034 | 0.034 | 0.30 | 8.76 |
      | 294 | 250 | 0.734 | 0.000 | 0.734 | 0.734 | 6.43 | 8.76 |
      | 295 | 100 | 0.037 | 0.001 | 0.037 | 0.037 | 0.15 | 4.14 |
      | 295 | 250 | 0.038 | 0.001 | 0.038 | 0.038 | 0.16 | 4.14 |
      | 297 | 100 | 0.585 | 0.001 | 0.585 | 0.586 | 13.40 | 22.88 |
      | 297 | 250 | 0.648 | 0.001 | 0.648 | 0.649 | 14.85 | 22.88 |
      FAR is near-zero everywhere - this is a pure under-prediction (miss) problem throughout, not a
      false-positive one. Tile 241 (previously the main qualitative offender by cell count) is
      actually mid-pack by CSI; tiles 236/237/294(RP100)/295 are the worst (HR 0.03-0.11). **New,
      unexplained observation**: tile 294 jumps from HR=0.034 (RP100) to HR=0.734 (RP250) - a
      near-threshold flip, not a gradual change - likely a design-water-level or barrier threshold
      the RP250 surge clears but RP100 doesn't. Not yet investigated.
  15. **Fresh one_pass calibration check for the global tiles under the 8 local 2m tiles: only
      1853 is done so far.** The 8 local tiles' `model_bbox.json` extents intersect global tiles
      1852/1853/1854/1866; on disk 1852 is running, 1854 pending, 1866 has no `outputs/`, and only
      1853 has `calibration_run.done` (2026-12-02 15:24). Production defaults: `friction_source:
      landcover`, `friction_scale_factor: 0.35`, `uniform_attenuation_m_per_km: 0.125`
      (`config.yml:239,251,254`; uniform rate only backs `straight_line`). Tile 1853, uncapped
      `eikonal_landcover`: CSI peaks at fsf=0.5 (0.867, bias 0.91) vs 0.829 (bias 1.03) at 0.35.
      Uncapped `eikonal_uniform`: peak at 0.125 (0.852), i.e. the production rate. One tile only;
      re-check 1852/1854/1866 when their `calibration_run.done` appears.
  16. **DEM vs forcing is not the cause: resolved defences in the 2 m DEM cut benchmark land off
      from the sea.** Local levels (EA, ODN, `wales_local_input.yml:15`,
      `data_catalog_local_input.yml:63-69,103-111`) are 0.13-0.25 m above global (GFM storm tide,
      XGM2019e, `config.yml:23-28,118,132-139`); the local DEM is 0.15-0.4 m above DeltaDTM on
      benchmark FZ3 land. Net WL-DEM on benchmark land agrees within ~0.1 m; 75-100 % of benchmark
      cells lie below the level in both setups (WL-DEM peaks +2 to +3 m). But the 2 m DEM resolves
      a barrier crest at ~8.4-8.9 m ODN (0.2-0.6 m above local RP250); DeltaDTM does not.
      Sea-connected fraction of benchmark cells at the local level, local vs global: 237 0.20 vs
      0.91, 236 0.51 vs 0.96, 241 0.64 vs 0.87 - and the local wet fraction on benchmark cells
      (0.20/0.51/0.65) matches the local connected fraction, so the solver floods all it can reach.
      Hypothesis (unchecked against NRW method notes): FZ3 ignores defences, so a DEM that resolves
      them is penalised. Hop-1 tiles 294/295/297 have no sea cells and depend on hop-0 neighbours;
      294's RP100->RP250 flip likely follows 232 (wet fraction 0.36->0.69), not verified. Open: the
      per-tile wet fractions here (land, hard, 10 m subsample, no water exclusion) differ from
      point 14's HR (e.g. 232 0.36 vs 0.085) - not reconciled. Script/figure in session scratch.
  17. **Point 7 used the wrong tile.** `wales_global_input_tiles.gpkg` holds old-grid IDs
      (2463/2465/2485/2487); in the current `domain_tiles_global.gpkg` (2026-11-30) `model_outputs/
      2463` is a Caribbean tile and Wales is 1852/1853/1854/1866 (Nov-30 inputs, no results). The
      Nov-29 global chunk came from the old-grid Welsh tiles, so "wiped by the rerun" is wrong; and
      rerunning `wales_global_input` now would point at non-Welsh tile directories - its tile list
      must be rebuilt on the current grid first.
- [ ] Once the eikonal calibration rerun (`gfm_hpc.py sfincs rerun --part eikonal`) is in: recalibrate `friction_scale_factor` / `uniform_attenuation_m_per_km` (`snakemake_workflow/config/config.yml:239,248`) from its `variant_selection.json` and update the calibrated values in `docs/methods_02_flood_depth.md` §2.2.
- [ ] Production eikonal outputs predate the fast-marching solver (`src/eikonal.py`) and are not rerun by Snakemake (code/config edits are not a rerun trigger here): rerun production once the calibration is settled.

## Boundary forcing: found while checking the methods text against the code

- [ ] Rerun for the area-weighted AR6 global mean (`preparation/prepare_boundary_conditions.py` `area_mean`, fixed in code): every SLR fingerprint and the 2020 offset scale by 0.892 (global mean 2100 0.489 -> 0.548 m; median coastal rise at I = 1 m 1.019 -> 0.909 m). `run_preparation.py boundary_conditions` rebuilds the fingerprints (the cache now records the weighting), then all SLR > 0 simulations.
- [ ] Product rebuild for the tide-gauge data checks in `src/tide_correction.py` (dedup among usable fits, `EXCLUDED_RECORDS`): 2,373 -> 2,500 usable gauges; Gulf of Trieste factor 0.05 -> 1.03 (MHWS +0.41 m), Turks and Caicos 3.39 -> 1.0 (MHWS -0.79 m), Wadden Sea 1.0 -> 0.88 from recovered Dutch gauges; 408 station factors change > 1 %, 81 MHWS > 5 cm; LOO amplitude MAE 14.83 -> 14.74 %. Built with kriging into `<data_root>/processed_inputs/storm_tide_product_kriging` (`gfm_hpc.py product --build-dir`, no boundary conditions) and rescored at the 618 ratio gauges: RP100 MAE 0.215 -> 0.212 m, RP2 0.100 -> 0.096 m, better at every RP (90 % CI excludes 0), spring range > 4 m RP10 0.189 -> 0.165 m, 2-4 m 0.139 -> 0.144 m; hydrograph acceptance unchanged (15 of 20). Swapped in as `storm_tide_product` (the median-factor product is kept as `storm_tide_product_median`; delete by hand once no longer needed). Still to do: run `run_preparation.py boundary_conditions` (AR6 mean fix) and production preprocessing. A narrow-point (inlet width) rule was tested and rejected: every width 250-2000 m worsens the LOO amplitude MAE (+0.25 to +9.6 pp), mostly by isolating gauges in narrow water; several suspected cases are real (Laguna Madre stations lie in the lagoon; George River corrects a FES2022 artefact).
- Tide factor is now simple kriging of ln(gauge/FES) towards 0 (`src/tide_correction.py` `kriged_log_ratio`, `CORRELATION_KM` 22.6, exponential, no nugget; fitted to the gauge semivariogram with the sill at the variance about 0). Gauge LOO vs the median: +0.24 pp MAE (90 % CI -0.19..+0.76, neutral); stations with factor < 0.5 or > 2: 70 -> 29; single-gauge corrections > 0.5 m MHWS from gauges 15-24 km away shrink by ~40-60 % (George River 0.22 -> 0.48, Ile Haute 0.32 -> 0.6, Khepupara far stations 3.81 -> 1.7-1.8). A free-sill fit gave -0.47 pp LOO but an invalid model (sill 30x the variance, no shrinkage). Kriging on water-path distance (OSM 100 m grid, range refitted to 28.9 km) was tested and not adopted: +0.84 pp LOO vs great-circle kriging (90 % CI +0.50..+1.21), 50 instead of 29 extreme station factors; the water-path variogram is noisier at short range and coastline stations snapping into rivers shorten their paths (Moulmein 5.5 km straight, 0.4 km by water). Goes into the same product rebuild; then rerun `boundary_test/open_guesses.py tide_correction` (its radius test now runs on the kriged factor).
- [ ] `{figures_root}/input_forcing_qa` holds the methods-text figures from the kriging product, named by their number (`fig1_*`-`fig4_*`, `figS1_*`-`figS5_*`); its `other/` figures fig13, fig15-26, fig28, fig30, fig31 are still from the median-factor product (fig24 also from the pre-AR6-fix boundary conditions). Regenerate them after INPUT_ANALYSIS §10 step 21 on the kriging product (`level_product_qa.py`, `station_interpolation.py`, `open_guesses.py cap despike tc_mask fes_rule peaks long_record coastline_nodes tile_interpolation`), then `make_boundary_forcing_figures.py`. fig29 reused the 1979-2024 `long_record` table of the median-factor build.
- [ ] Tide correction radius: with kriging the gauge LOO tide-amplitude MAE no longer rises beyond 25 km (`open_guesses.py tide_correction`: 10 / 25 / 50 / 100 km 0.139 / 0.123 / 0.119 / 0.119 m). Decide whether `tide_correction.CORRECTION_KM` (25 km, also the through-water search limit) should grow; a physical reason is needed, not only the score. On the production path (stations corrected, then IDW to the gauge; `station IDW, stations corrected within <km> km`) the radius barely matters: all gauges 0.130 / 0.129 / 0.129 / 0.130 / 0.130 m at 10 / 25 / 50 / 100 / 200 km, macrotidal gauges 0.233 / 0.244 / 0.251 / 0.252 / 0.252 m, so a larger radius would not help and 10 km is best for macrotidal coasts.
- [ ] `gauge_validation_tide_neighbours` caption and INPUT_ANALYSIS §8.8 say the through-water rule makes no region worse; E. North America is 5 mm worse (0.352 vs 0.347 m RP100 MAE), as it was before kriging (0.353 vs 0.349).
- [ ] The remaining extreme tide factors after kriging (29 stations with factor < 0.5 or > 2; e.g. Khepupara 3.6 next to the gauge, Moulmein, Teknaf, Requa): check against official tidal datums (NOAA, CHS, BOM) and decide per site.
- [ ] Rerun for the local-MSL water surface (`src/local_msl.py`, `flood_model.local_msl_grid`): ocean/lake/river cells sit at the 2020 local MSL (MDT_conv + B) instead of 0 m in production and in the calibration's flood-model runs; SFINCS GEBCO is clamped relative to local MSL and lifted onto it, lakes/rivers floored at it (`sfincs_tiles/build_elevation.py`). Existing outputs are not rerun by mtime: rerun the simulations and the SFINCS calibration (elevation, build, SFINCS, model runs), then re-select the parameters.
- [ ] Calibration river representation: SFINCS lake/river pixels sit at the lowest land within +-250 m floored at local MSL, the flood-model variants flat at local MSL. Test: `sfincs_tiles/run_channel_test.py` (HPC job: `generate_channel_test_job.py`, output `calibration_channel_test`) (arms control / msl_wet: flat at local MSL, sea-connected ones started wet); decide from its pooled CSI and best parameters.
  Result (job 305560, 8 tiles, `<data_root>/calibration_channel_test`): best parameters move at most one grid step (eikonal_uniform 0.1 both, eikonal_landcover 0.35 -> 0.30, straight_line 0.15 -> 0.10; same under leave-one-tile-out); pooled area CSI flat (uniform 0.776 -> 0.761, landcover 0.762 -> 0.761) but tile 1451 is ~2/3 of the pooled area: without it msl_wet loses (uniform 0.850 -> 0.696, landcover 0.858 -> 0.712). Per tile, best eikonal_uniform CSI gains only on 1451 (+0.07) and drops on 914 (-0.24), 1855 (-0.21), 2058 (-0.06), 159, 4; 1875 (no sea-connected water) identical. The flood-model solves are identical in both arms (uncapped: 0 of 224 maps differ), so every change comes from SFINCS: msl_wet floods more land up the channels (1054 8 -> 103 km2, 1855 184 -> 313, 914 160 -> 255, 1451 +199), which the flood model does not reach. Two causes, confounded in one arm: (1) the beds drop by p50 0.5-11 m per tile (up to ~30 m on inland lakes/upper rivers), a flat MSL trench far inland; (2) the wet start: in 1054, 914, 1451, 2058 and 159, 15-35 % of the extra flooded land lies in SFINCS cells wet at t0 that the storm never raises > 5 cm (start water above the banks, not surge). 1855 (macro-tidal, storm 3.1-4.1 m) is the exception: its gain is real propagation up channels the control's bank-derived bed (p50 +2.3 m) blocks. Proposed: keep control; if pursued, add an `ARMS` "msl_dry" ("msl", False) to separate the bed from the start, and consider MSL only on sea-connected tidal reaches. Methods text (`docs/drafts/methods_sfincs_setup.md`:14, open question :60): the bank-full surface floods less than flat-MSL channels on every tile with sea-connected water, so the test does not support "overestimate along river networks" as an effect of the surface; only the no-discharge argument does. Stylized deltas through `build_combined_elevation` ("filled") show the surface is the lowest land within ~250 m, not bank-full: rivers up to ~250 m wide sit near the backswamp (0.5-0.75 m below 1 m levee crests, 3 m below a 3 m dike); 1 km wide rivers become a mound at bank level (with dikes ~2 m high) between ~250 m edge troughs, tilted across where the banks differ; sills (~2 m, blocking 6-7 km upstream) only where high ground extends > 250 m from both banks over > 500 m along the river; narrow dikes and short high stretches are bypassed. Alternatives on the same deltas: a width-adaptive window of half-size 1.5 x the local half-width flattens wide rivers (1 km diked: across-channel range 2.35 -> 0.08 m) but shrinks to 3x3 px on narrow ones, lifting them onto their banks (+0.55 m median; a narrow diked river gets a 1.2 m sill blocking 5.6 km); with a 250 m minimum half-size narrow rivers stay as now and wide ones are fixed; the narrow-river ridge sills (~2 m) remain. Mouth-anchored (current surface carved to never fall upstream, relaxed from local MSL at the mouth, e-folding L) removes every sill and mound but trails the land by about land slope x L (L 1/2/5 km: 0.3/0.5/1.0 m below the current surface on a 0.25 m/km plain); L has no physical basis yet. Any one-way relaxation lags by land slope x L: from the mouth below its target, from the heads above it (+0.41-0.52 m at L 2 km, i.e. above the bank crests on a bank-cell base). Lag-free: carve (min over everything upstream) and pull only the mouth to MSL with an offset decaying upstream; on the current window base that is today's surface minus sills and mounds (narrow rivers -0.08 m median, wide -0.6 to -1.5 m), on a bank-cell base (lowest bank cell within the local half-width + 1 px; alone bank-full with 2.6 m sills) a sill-free bank-full staircase 0.1-0.4 m below the lower crest (~1.1 m above the backswamp on diked rivers, where the anchor fails: MSL at the mouth pixel, 1.1-1.4 m within 300 m). Risk before using carving on real tiles: one low pixel upstream (lake/river pixels beyond the 6 km fill radius sit at the MSL floor) pulls every channel pixel downstream of it to that level.
  Channel-test arm `carved` (build_elevation "carved", L 2 km, started dry) added to `run_channel_test.py`, not yet run; submit from a checkout other than the one calibration_postprocessing runs from (`generate_channel_test_job.py --code-root <that checkout>`; it skips the finished control/msl_wet steps and rescores all three arms). Local preview of its elevation on the 8 tiles (`.cleanup_baseline/channel_test_carved_preview`): lake/river lowered p50 0.4-2.2 m, p90 1.3-4.4 m; in large connected networks the lowest value anywhere upstream is near MSL, so lake/river px at MSL rise 1855 12k -> 506k, 1054 195k -> 611k, 159 550k -> 1.8M (not the floor fallback: barring floor or near-MSL px as sources leaves the median lowering at 2.1-2.2 m in 1855). There the arm is close to a dry-start flat-MSL surface. Smoothing run downstream instead (exponential relaxation from the heads to the mouth, e-folding L, stylized deltas): a 2 km ridge sill (1.95 m) drops to 1.64/0.70/0.21 m only at L 0.5/2/5 km, while the channel is raised by about land slope x L (median +0.07/+0.37/+0.87 m; narrow channels above their bank crest at 5 km) and wide diked rivers get new sills (edge troughs filled, 0.4 m, 2.6-5.4 km blocked); capped at today's surface it no longer raises but leaves 1.2-1.7 m sills. Not pursued; next candidate: least-squares monotone fit along the channel network.
  Carve on 8 further calibration tiles of different type (`.cleanup_baseline/carve_real_tiles`: Sundarbans 723, Amazon mouth 543, Mekong 887, Rhine-Meuse 1266, Bohai coast 738, Lena delta 950, Lagoa dos Patos 598, lake-rich tile E of St Petersburg 1276): the median carved surface of sea-connected water sits at local MSL on every tile; 34-95 % of the pixels > 0.5 m above MSL today end within 5 cm of it (least on the Lena, whose main channel keeps 1.5-2.5 m upstream). Today the sea must rise p50 0.9-1.5 m (1276: 7.9 m) to reach these pixels through the channels, and 35-100 % of them sit behind a sill. In tidal deltas the carve is close to dry-start MSL channels; on 1276 it puts a lake 6.6 m above MSL at MSL (lowering p50 4.4 m, max 11.6 m).
  Least-squares monotone fit (tree isotonic regression on the in-channel shortest-path tree, equal pixel weights, same mouth anchor; exact against sklearn and a QP; `.cleanup_baseline/ls_real_tiles`, on the wide-lake-fixed surface) on the same 8 tiles: no sills, no pixel > 0.5 m above MSL pulled to MSL on any tile (carve: 34-95 % in the deltas); sea level needed to reach the network p50 0.38-0.98 m above MSL (today 0.87-1.45 m, carve 0.00 m); lowers p50 0.14-0.24 m (max 2.5-14 m where sills are cut) and raises the pixels behind sills (p90 0.34-0.66 m, max 2.2-5.6 m); 0.5-5 s per tile. Candidate for a channel-test arm. Adopted in production as `simulation.flooding.lake_river_surface: monotone` (`src/lake_river_surface.py`, rule `compute_lake_river_surface`); available to SFINCS as `build_elevation.py --lake-river-surface monotone`.
- [ ] Rerun the SFINCS calibration of the tiles with wide lakes. `lake_river_surface._level_unreached_water` levels lake/river pixels beyond the 200 px (~6 km) bank interpolation flat at the lowest interpolated value on their rim; they used to fall back to local MSL, leaving a lake wider than ~12 km an MSL pit inside a ring at shore level (1276: 11.9M lake px from MSL to p50 3.2 m above it; 598 Lagoa dos Patos: 1.5M px to 0.5 m). Mask scan (`.cleanup_baseline/wide_lakes/unreached_water_scan.csv`, 10x decimated, within 1-20 % of exact counts): 89 of 1500 tiles have such water, 26 with >= 100k px: 1276 487 6 598 1273 990 405 63 562 790 193 520 4 624 130 543 2041 1161 7 8 1017 234 556 388 921 323 (4 is a channel-test tile). Existing elevations are not rebuilt (build steps skip existing files): rebuild elevation, subgrid, SFINCS and model runs of these tiles (or fold into the local-MSL rerun above).
- [ ] NaN in the lake/river minimum filter (`lake_river_surface._bank_filled`, pre-existing, minor; production's surface too): open sea > 6 km from land is still NaN in the interpolated field, and scipy's minimum filter handles NaN inconsistently (skips a single NaN, propagates runs, up to the window length, 16-32 px), so lake/river pixels within one window of such sea (wide river mouths, e.g. tile 543) get a partly wrong window minimum. Seen on 598: 25 px 11-18 px from unreached water changed by 2-5 cm with the wide-lake fix.
- [ ] Rerun production on the monotone lake/river ground (`simulation.flooding.lake_river_surface`, `src/lake_river_surface.py`): every tile needs the new preprocessing output `inputs/lake_river_surface.tif` (rule `compute_lake_river_surface`, ~40 s on a 50M px tile; HPC preprocess targets include it) and every `run_eikonal` output is outdated (new input). Regenerate the materialized configs (`snakemake_workflow/scripts/materialize_configs.py`; the local ones are stale, without `eikonal_solver`) and the HPC resolved configs first: without the key preprocessing and runs stop on KeyError 'lake_river_surface'. Bangkok 1194 RP100 SLR_0 (`.cleanup_baseline/lake_river_surface_production`): `msl` reproduces HEAD bit for bit; monotone floods 1671.6 instead of 1682.9 km2 of land (-0.7 %), newly dry land within 0.3 / 0.7 km (p50 / p90) of water, no cell newly wet; `filled` would remove 35.7 km2. Dry run (Bangkok, --forceall): 1356 -> 1365 jobs, + 9 compute_lake_river_surface. `lake_river_surface.tif` has two bands (ground, distance from the sea); a hop>=1 tile's is built after its lower-hop neighbours' (Snakemake input; HPC job `preprocess_lake_river_surfaces`), same 1365 jobs.
- [ ] Lake/river sea connection between tiles of equal hop: a hop>=1 tile's channel crossing in from a lower-hop neighbour's sea-connected lake/river starts on its surface (`lake_river_surface._from_sea` entries on the tile's outermost cells; rule `compute_lake_river_surface` takes the neighbours' `lake_river_surface.tif`, band 2 = distance from the sea; HPC: job `preprocess_lake_river_surfaces` after the batches), but a hop-0 tile's river whose sea connection lies in another hop-0 tile keeps the filled surface. Bangkok (`.cleanup_baseline/hop_static`): the hop-1 tiles 3930/3933/3943 root 33k/140k/17k of 506k/814k/849k lake/river px; the rest is the water mask's fragmentation (4.8k-10.9k separate pieces per tile, only 65k/219k/100k px in pieces touching the tile edge; 3943's largest, 410k px, does not), and the hop-0 neighbours connect 19-88 % of theirs (1195: 19 %, 1194: 88 %). Quantify the equal-hop case on the grid before deciding.
- [ ] Calibration on production's ground: the calibration's flood-model runs stand on production's lake/river surface, resampled nearest onto the subgrid (`run_calibration_models.production_water_surface`); SFINCS still stands on `filled` (`build_elevation.py` default) and the channel test's flood-model runs follow production in every arm. Decide whether SFINCS builds use `--lake-river-surface monotone` (same bed as the eikonal) and fold that into the local-MSL / wide-lake rerun; `resolved_config.yml` of a calibration base dir needs `simulation.flooding.lake_river_surface`.
- [ ] Storm tide along statically inundated channels: `flood_model.static_inundation` lets the static level into lakes/rivers whose surface lies below it, and every static-wet cell takes the level of its nearest coastline seed, so the storm tide runs up those channels unattenuated (before: water friction, ~3 cm/km) and starts again from their banks. Bangkok 1194 RP100 SLR_1000 (`.cleanup_baseline/hop_static`, static level p50 1.09 m above the local MSL): 208k of 623k lake/river px static-wet, up to 38.7 km along the channel from the mouth (p50 2.7, p90 12.0 km); permanently inundated land 101 -> 185 km2; flooded land 2012 -> 2151 km2 (+139 km2, none newly dry, within 0.7 / 2.2 km of water p50 / p90); depth on land wet in both +0.31 m p50, +1.44 m p90 (1376 km2 change > 5 cm); channel water level p50 +0.25 m. The sea treatment of the new sea (eikonal: blocked between seeds, shoreline at its roughest inland neighbour's cost, its land use water) adds < 6 km2 of > 5 cm change; SLR_0 is unchanged (0 channel px static-wet, 0.1 km2 of > 5 cm change). Decide whether channel cells keep the nearest coastline seed's level or carry the storm tide attenuated at water friction.
- [ ] After the hop>=1 rooting and the static level in channels are rerun in production: in tidal channels between high banks the monotone ground follows the banks beyond about `mouth_efold_m` (2 km) from the mouth; the northern inlet of Bangkok 1194 sits about 2 m above the local MSL there (`.cleanup_baseline/lake_river_surface_production/tile1194_monotone_surface.png`). A tidal channel's bed is set by the tide, not the banks. Look at it with band 2 of `lake_river_surface.tif` (distance from the sea along the channel) before choosing a remedy.
- [ ] Two cell sizes for the same surface: `build_elevation._cell_size_m` (111320 cos(lat) / 110540 m per degree) for SFINCS, `rasters.grid_spacing_m` (geodesic WGS84) for the eikonal; the 500 m window (16-32 px) can differ by 1 px at some latitudes. Minor.
- [ ] Check: the calibration's volume cap (`run_calibration_models.py:351`) takes the SFINCS subgrid bed as ground in lake/river cells, production (`flood_model.py:514`) the tile dem.tif (lake/river flat-filled to 0 m), so the `_cap` twins depend on SFINCS's channel bed (they differ between the channel-test arms although the solves are identical).
- [ ] Mixed code in the full-window calibration batch (`calibration_roughness_SFINCS`, stage 2): `4a4d4bb` (local-MSL water surface) was pushed 2026-12-02 16:46 and pulled into the HPC checkout the batch runs from (pull time: `git -C /u/schlumbe/gfm_code reflog --date=iso`). SFINCS of every tile is old code; the flood-model runs of a tile whose `--- tile N: models HH:MM:SS` step started at or after the pull (`hpc_jobs_stage2/logs/final_*.out`) put ocean/lake/river cells at local MSL instead of 0 m. Land scores should differ little (water-cell levels are unchanged where wet; only levels between MSL and 0 m reach further along channels). Tiles whose models step started 16:46-16:55 (72; the first ~15, to 16:48, may still be old code): 178 246 316 562 949 1243 1496 1569 1585 1653 1957 1998 2231 2240 2254 2262 2269 2270 2295 2309 2322 2348 2359 2365 2369 2372 2375 2377 2382 2387 2388 2412 2417 2430 2435 2449 2461 2463 2465 2468 2469 2477 2479 2486 2489 2493 2517 2548 2554 2583 2584 2606 2623 2628 2634 2640 2657 2681 2684 2689 2706 2707 2714 2724 2749 2816 2822 2831 2833 2838 2845 2851. Every tile whose models step starts later while the checkout stays on main is affected too. Superseded by the full local-MSL calibration rerun; until then, read these tiles' scores with care.
- [ ] `calibration_roughness_SFINCS` is pinned to the sweep grid its tiles ran (`calibration_sweep` in its `resolved_config.yml`): uniform rates 0.05 0.075 0.1 0.125 0.15 0.2 0.3 0.45 m/km, friction scale factors 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.5 0.6 0.8; the full grids (`sfincs_tiles/calibration_paths.py:23`) are 0.05-1.0 in steps of 0.05. Decide whether the local-MSL rerun uses the full grid (40 eikonal solves per tile, 18 now; `rerun --part models` adds the missing runs) or a subset (`rerun --uniform-rates-m-per-km ... --friction-scale-factors ...`).
- [ ] Rescore the SFINCS calibration for the 0.01 m wet threshold and the 0.01-0.1 m depth class (`flood_agreement.WET_THRESHOLD_M`): `generate_calibration_jobs.py post --rescore --submit` (rebuilds every tile's `calibration_result.json` and histograms from the saved rasters, then runs the sweep analysis including `collect_solver_diagnostics.py`). The batch's own post jobs (2026-12-03 00:05) ran without it: 1,453 tiles were scored at 0.10 m (7 depth classes), the 47 finished after the pull at 0.01 m (8), so `variant_runs_per_tile.csv` / `variant_runs_pooled.csv` mix both and the depth-accuracy pooling failed on the class count; no figures. `calibration_roughness_SFINCS_dedup` is no longer written or read and can be removed.
- [ ] `calibration_results.run_tables` (`sfincs_tiles/calibration_results.py:92`) pools tiles whatever `settings.wet_threshold_m` they were scored with; fail with the offending tiles when it differs across `results`, instead of writing mixed tables and then failing on a histogram shape.
- [ ] `data_catalog_validation.yml` (protected) still says "Defences and wave run-up treatment not reviewed" for every benchmark; the publisher facts are now in `docs/methods_04b_MapsValidation.md` (Caveats). Update the catalog's `known_caveats` on approval.
- [ ] National-map scores carry new `*_majority` columns (Wing et al. 2017 50 % cover) only after `validate_country.py` / `rescore_england_fz3.py` are rerun.
- [ ] After the rescore and the new grid, set `config.yml` `simulation.flooding` (protected) to the area-CSI selection and update `docs/methods_02_flood_depth.md` (it still describes the population-CSI choice: fsf 0.35, 0.125 m/km).
- [ ] `docs/methods_02_flood_depth.md` §4.1 says coastline seeds use inverse-distance-squared weighting of the 15 nearest stations; config.yml `simulation.flooding` has `knn: 5`, `idw_power: 3`.
