# TODO

Open work only, one item per line with file:line where it applies. Closed studies, decisions and
their numbers: `docs/findings/`.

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

## Before and around the HPC rerun

- [ ] `sfincs_tiles/` reads production's per-scenario `inputs/boundaries_RP100_SLR_0.gpkg` (`run_final_tile.sh:59`, `build_line_forcing.py:96`, `run_calibration_models.py:263`, `compute_tile_drivers.py:158`, `boundary_lines_geometry.py:26`, `plot_sfincs_tile_diagnostics.py:291`, `select_calibration_tiles.py:121,127`); production writes one `boundaries.gpkg` per tile with an `RP100_SLR_0` column (`src/boundaries.py:29`, `read_scenario_boundaries` :266). Adapt with P4, before the SFINCS sweep.
- [ ] `snakemake_workflow/rules/simulation.smk:58` passes `raster_config`, which run_eikonal.py does not use; removing it changes the rule's params (a rerun trigger), so drop it before the rerun.
- [ ] Sweep grid of the rerun: `calibration_roughness_SFINCS` ran 8 uniform rates (0.05-0.45 m/km) and 10 friction factors (0.1-0.8); `sfincs_tiles/calibration_paths.py:20-21` holds 0.05-1.0 in steps of 0.05 (40 eikonal solves per tile instead of 18). Full grid or a subset (`rerun --uniform-rates-m-per-km ... --friction-scale-factors ...`)?
- [ ] choose_parameters (`hpc/plans/hydrax_rerun.yml:55-60`): best variant by pooled area CSI on the calibration group into `config.yml` `simulation.flooding` (protected: model, friction_source, parameter) and `docs/methods_02_flood_depth.md:80-84` (§2.2, still the population-CSI choice 0.35 / 0.125 m/km). The gate's "TODO.md, flood-model comparison steps 2 and 6" means this item.
- [ ] Local validation variants (`hpc/plans/local_validation.yml:29,45`): materialize with `--selection <variant_selection.json>` (`materialize_configs.py:50`) so each variant runs at its own calibrated parameter, not config.yml's.
- [ ] Scotland and New Brunswick are scored from the production run (`validate_country.py --country GBR|CAN`); no step of `hpc/plans/hydrax_rerun.yml` does it after `production_run` (:77).
- [ ] `snakemake_workflow/config/england_local_input.yml:81` `exposure_table` has no SF Bay row (`exposure_validation_report.py --local-vs-global sf_bay ...`) although both SF Bay runs exist.
- [ ] `hpc.wave_packing.solve_minutes` of the local configs are estimates (`england_local_input.yml:91`: 2.0; England's wave-0 jobs took ~3.3 core-min per solve): refit from `<model_outputs>/run_timings/*.json` (`elapsed_s`) and `sacct -o MaxRSS`; a job over `simulate_packed`'s 8 h leaves triples for `gfm_hpc run simulate --resume`.
- [ ] All-England local scoring (`rescore_floodzone3_local.py`, `rescore_1km_fp_buffer_local.py`) is one process looping 8,192 px blocks over a VRT of ~300 chunks; runtime unmeasured (validation profile: 2 days).
- [ ] After the rerun: count per tile the forcing points that `sfincs_tiles/build_line_forcing.py:42` (`MAX_MATCH_KM` 55) drops (tile 1082: 19 of 264; SFINCS fills those cells from the neighbouring points).
- [ ] After the rerun: tile 891 seeds 19.10 m RP100 at the Cobequid Bay head (-63.8..-63.6 E, 45.3-45.4 N) and fed an eikonal-only patch at -64.46 E, 45.12 N over 6 km of land from an 8.87 m seed; check the station and node levels there (`sfincs_tiles/findings_coast_boundary.md`, stage 1; FES head rule under Boundary forcing).
- [ ] PROJ: `proj_create_from_database: Open of .../envs/gfm/share/proj failed` after `unset PROJ_LIB PROJ_DATA GDAL_DATA` (SFINCS post job `cal_post_sweep_298174.err`; hydrax_rerun `production_preprocess`); find the script and whether a reprojection silently fell back.
- [ ] Harness (`hpc/harness.py`): `retry_on_timeout` for steps whose jobs hit their wall-clock limit (resubmit once with the step's resume command), and `status` showing each step's progress from the matching `gfm_hpc.py progress` monitor.
- [ ] Cluster `gfm` env: install the pinned test tools, `mamba install -n gfm pytest=8.4.2 ruff=0.12.0` (environment.yml:71-72).
- [ ] `<data_root>/sfincs_smoke_test/` is unused: add it to P6.

## Flood model and solver

- [ ] Skip dry hops: once every tile of a hop is dry for a scenario, all higher hops are dry (seeds come only from lower hops); write them with `write_zero_waterdepth` (src/eikonal_runner.py:329) instead of solving, e.g. in `run_simulation_batch.py` (hops >= 2 in one job). England RP100 / SLR_0: hops 9-13 (66 tiles) dry (docs/findings/eikonal_solver.md).
- [ ] Local multi-hop `snakemake simulate` can run a hop>=1 tile before its neighbours and fail (`run_eikonal` in `simulation.smk` declares no neighbour outputs); run wave by wave (`run_delta_floodmaps.py:43` `run_simulate_stage`) or declare the inputs.
- [ ] IJsselmeer and Markermeer are ocean-coded and joined to the North Sea in the native mask (tile 1677, `sfincs_tiles/findings_coast_boundary.md:114`), so their shores get storm-tide seeds (~3.6 m RP100); find the leak (diagonal across the dams or a sluice gap) and check other dammed water (Haringvliet, Zeeland, Thames barrier) before the production run.
- [ ] Lake/river sea connection between tiles of equal hop: a hop-0 tile's river whose sea connection lies in another hop-0 tile keeps the filled surface (`lake_river_surface._from_sea`, src/lake_river_surface.py:137); quantify on the grid before deciding (docs/findings/lake_river_surface.md).
- [ ] Storm tide along statically inundated channels (`static_inundation`, src/flood_model.py:212): do channel cells keep the nearest coastline seed's level, or carry the storm tide attenuated at water friction? Bangkok 1194 SLR_1000: +139 km2 flooded land (docs/findings/lake_river_surface.md).
- [ ] Tidal channels between high banks: the monotone ground follows the banks beyond `mouth_efold_m` (2 km) from the mouth (Bangkok 1194's northern inlet ~2 m above local MSL, `.cleanup_baseline/lake_river_surface_production/tile1194_monotone_surface.png`), but a tidal bed is set by the tide; look at band 2 of `lake_river_surface.tif` before choosing a remedy.
- [ ] `_bank_filled` (src/lake_river_surface.py:111): open sea > 6 km from land is NaN in the interpolated field and scipy's minimum filter handles NaN inconsistently, so lake/river pixels within one window (16-32 px) of such sea (wide river mouths, tile 543) get a partly wrong minimum (598: 25 px off by 2-5 cm).
- [ ] Two cell sizes for one surface: `_cell_size_m` (sfincs_tiles/build_elevation.py:43, 111320 cos(lat) / 110540 m per degree) vs `grid_spacing_m` (src/rasters.py:46, geodesic); the 500 m window can differ by 1 px. Minor.
- [ ] Permanent inundation in the EAI: anchor the exceedance curve at p = 1 with the static-flood extent (`n_static_wet_cells`, src/flood_model.py:531; EAI src/exposure_analysis.py:35) and report it separately (docs/findings/review_critiques.md).
- [ ] Tide in the static level: should S = MDT + SLR include a tidal high water (MHHW)? Needs a tide dataset (GTSM tide statistics or FES); COAST-RP cannot separate tide from surge.
- [ ] SLR fingerprints scale vertical land motion with global SLR: `compute_slr_fingerprints` (preparation/prepare_boundary_conditions.py:219) takes the nearest AR6 point within 1 deg (tide gauges included), whose 2100 relative SLR contains VLM, and scales it by T / GMSL (upper Gulf of Thailand 5.16 m at T = 1.5 m; global 0.1-99.9 % -3.9 / +4.3 m). Left as is so far.
- [ ] SLR fingerprint ratio: does station SLR / global-mean SLR change with time horizon or SSP? The fingerprints (2100 median) assume not.

## SFINCS calibration

- [ ] Calibration runs have no static (two-component) level (`sfincs_tiles/run_calibration_models.py:9-10`); at SLR_0 it is MDT + 0.049 m. docs/methods_04a_SFINCSvalidation.md does not say so.
- [ ] SFINCS builds stand on `filled` (`build_elevation.py` default), the calibration's flood-model runs on production's monotone ground (`production_water_surface`, run_calibration_models.py:117): should SFINCS use `--lake-river-surface monotone`? A calibration base dir's `resolved_config.yml` needs `simulation.flooding.lake_river_surface`.
- [ ] Volume-cap ground in lake/river cells: the calibration passes the SFINCS subgrid bed (`run_calibration_models.py:344`), production the tile dem.tif (`src/flood_model.py:511`), so the `_cap` runs depend on SFINCS's channel bed.
- [ ] `run_tables` (`sfincs_tiles/calibration_results.py:92`) pools tiles whatever `settings.wet_threshold_m` they were scored with; fail with the offending tiles when it differs.
- [ ] 150 of the 1,500 calibration tiles blend +-72 h and +-120 h stations and simulate only +-72 h (`common_window`, sfincs_tiles/build_line_forcing.py:69); a seam-free +-120 h needs the product to build +-120 h series for the neighbours of long-surge stations.
- [ ] Forcing points take the eikonal seed level of their nearest coastline cell (`level_at_nearest_seed`, build_line_forcing.py:112); an offshore point can pick another stretch of coast (up to 6 cm below the nearest station; 2 % of 739 stations > 2 cm low in tiles 796/927/1248/1972/2862). Small; consider the stations' IDW at the point.
- [ ] 20-31 % of the waterlevel-boundary cells (msk 2) touch the active domain only diagonally, so their zs stays at zsini all run (tiles 796/927/1248/1972/2862); no effect on the solution, but `plot_sfincs_tile_diagnostics._zsmax_lonlat` can read one as a false 2 m dip.
- [ ] `constrained_layout not applied because axes sizes collapsed to zero` during `run_calibration_sweep_analysis.py` (raised at the savefig of `analysis/_figure_style.py:149`): identify the figure and fix its layout.
- [ ] `docs/drafts/methods_sfincs_setup.md:14,60`: settle the open question with the channel test: the surface is the lowest land within ~250 m, not bank-full, and the river-network overestimate rests on the missing discharge only (docs/findings/lake_river_surface.md).

## Boundary forcing

- [ ] FES2022 at fjord and estuary heads: a detection rule for heads where neither atlas fits (Cobequid Bay MHWS 14.5 m, Bahia Lomas 15.5-16.3 m, a Colorado-delta node 15.4 m; too high at Juneau, the Salish Sea, Port Phillip; too low in the upper St Lawrence) before FES levels go into forcing (`boundary_test/INPUT_ANALYSIS.md` §3, §8).
- [ ] FES version rule (`consistent_version_flag`, src/tide_prediction.py:259): apply the gauge veto to the rule itself, not only to its growth (wrong flag at the Saguenay mouth, id_coast_glob_11746); 41 flagged stations have no gauge within 150 km.
- [ ] GTSM's tide is 7-8 % too large (S2 +20 %, M2 +6 % vs GESLA): check the GTSM v3 validation (radiational S2, SAL) and the tide run's MSL epoch (data suggest 1986-2005 plus ~2.6 mm/yr); decide how the surge part is treated before replacing only the tide (H1).
- [ ] TC stations: STORM-forced GTSM (test 10) for the cyclone tail and TC hydrograph shapes (the product has none: donor-gauge / Gaussian shapes); COAST-RP_TC stays ~0.10 m low at RP100; rerun `boundary_test/open_guesses.py tc_mask tc_scale` when test 10 replaces the TC part.
- [ ] Return periods above 250 y: flag RP250-1000 as extrapolated; extend `RPS` (`boundary_test/surge_correction.py:54`) to 1000 and compare the convolution's GPD tail with COAST-RP's.
- [ ] Per-station 5-95 % band above RP100 (review decision 1): not built.
- [ ] Coastline nodes have no hydrograph (the volume cap takes the nearest station's, which stays near its peak too long at estuary heads) and blend stations by distance across isthmuses (Chignecto: Fundy and Northumberland Strait): node hydrographs, node levels at the SFINCS boundary; test one Fundy tile against GeoNB.
- [ ] National design levels (WBI, CFB, Daigle 2020) in the level validation, if data are available.
- [ ] Along-water interpolation of station levels (`src/along_water.py`, used for the tide neighbours only): score it with the leave-one-out test at headlands and estuary heads before wiring it into the seeds.
- [ ] Tide correction radius (`CORRECTION_KM` 25 km, src/tide_correction.py:34, also the through-water search limit): grow it? Needs a physical reason; on the production path the radius barely matters and 10 km is best for macrotidal coasts (docs/findings/storm_tide_product.md).
- [ ] The 29 extreme tide factors after kriging (< 0.5 or > 2; Khepupara 3.6 next to the gauge, Moulmein, Teknaf, Requa): check against official tidal datums (NOAA, CHS, BOM) and decide per site.
- [ ] Product hydrographs of 445 stations (RP100, north of 60 S) exceed their time-0 level by > 1 cm elsewhere in the window (max 0.86 m over all RPs), so `time_within_peak` and the common shape reference use an off-centre peak; check the high-water selection of `station_hydrographs` (src/storm_tide_product.py:632).
- [ ] South Bay forcing nodes: FES2022 M2 is 1.5-1.6 m south of 37.52 N (NOAA 0.92-0.95 m); the 25 km median factor reached 0.83-0.96 (Dumbarton needs 0.68): check the kriged factor there; 13,905 nodes with FES2022 > 1.5 x FES2014 have no gauge within 25 km.
- [ ] `docs/gauge_validation_tide_neighbours.txt` and `boundary_test/INPUT_ANALYSIS.md` §8.8 say the through-water rule makes no region worse; E. North America is 5 mm worse (RP100 MAE 0.352 vs 0.347 m).
- [ ] "25 km (production)" labels the all-gauges-within-25 km tide rule, but production uses the through-water (OSM) rule: `docs/figure_scripts/plot_gauge_validation.py:38`, `boundary_test/review_diagnostics.py:438,521`.
- [ ] `boundary_test/sill_experiment.py:183` and `surge_tail_check.py:65` read the 1979-2024 generator profiles (`generator_*` without the `_1950` tag); fig31 needs the rebuilt product's durations.
- [ ] `boundary_test/INPUT_ANALYSIS.md` §8.4 (against COAST-RP, at the gauges) describes the 2026-11-07 build: refresh after the rebuild. Its open questions (§8): FES-tide recombination of COAST-RP, surge deficit, FES basin-head rule, TC hydrograph source; absolute MSL + MDT deferred.
- [ ] `boundary_test/site_sets.py:41-52` defines its own `GRID`/`INK`/`MUTED`/`_style`/`_save`, duplicating `analysis/_figure_style.py`; `msl_sensitivity.py:28` imports them.

## Local-input validation

- [ ] The EA and NRW flood zones ignore defences (docs/methods_04b_MapsValidation.md:179), the 1-2 m DEMs resolve them: decide the comparison (EA Risk of Flooding from Rivers and Sea, which accounts for defences, or a run with defences removed from the DEM); a spot check at 2-3 defended sites (Canvey Island, an Essex or Lincolnshire wall) would confirm.
- [ ] England's FAR is ~0.30-0.32 with local and with global input: unexplained (docs/findings/local_input_validation.md).
- [ ] DEM resolution vs calibration: the 1 m Severn sample (factor 0.25) and the 2 m all-Wales run (0.35) differ in both; rerun the 1 m Severn and Menai samples under the current config, and score menai_strait (`wales_local_input.yml:66` scores `--region wales` only). Tile 294's RP100 -> RP250 jump (HR 0.034 -> 0.734) is unexplained.
- [ ] England's 2 m DTM (`data_catalog_local_input.yml:15`): `preparation/convert_england_dtm_to_goco06s.py:156` hardcodes the 1 m VRT; set `vrt_path` before that opt-in step runs again.
- [ ] Hybrid datum bridges (`odn_osgm15`, `navd88_geoid18`) lead to GOCO06s' absolute geoid from `compute_single_geoid_grid` (src/vertical_datum.py:42), off by +0.44 m (U0), geocentric latitude and Taylor order 2 (docs/findings/vertical_reference.md); option: bridge to EGM2008 + the XGM2019e offset. Needed for `sf_bay_local_input.yml` and any Scotland local case.
- [ ] England and Wales local static level: MDT + 2020 offset in an ODN frame (`convert_conventions: false`, `england_local_input.yml:29`, `wales_local_input.yml:27`); if these scenarios overestimate systematically, check it first; `boundary_conditions.static_level_m` (`static_level_inputs`, src/boundaries.py:336) can set a local MSL.
- [ ] SF Bay local (`sf_bay_local_cosmos.yml`, plan `hpc/plans/sf_bay_local.yml`): the 54-tile solve gives CSI 0.468, FAR 0.47; the overprediction is unexplained; untested: levees, DEM resolution (2 m in CoSMoS, 10 m here).
- [ ] Scotland and New Brunswick local input: paused, no local source distinct from the global levels; resume or drop (`scotland_local_input.yml` rests on the EA-levels approach). New Brunswick's `[ASSERTED]` catalog entry (`data_catalog_local_input.yml:200-214`: path, CGVD2013, licence, version) has no extraction script yet.
- [ ] `ea_coastal_design_sea_levels` (`data_catalog_local_input.yml:79-81`): the "Copyright Associated British Ports 2010-2014" constraint may restrict redistribution of derived outputs; check.
- [ ] Bathtub upper bound and depth thresholds (decided, not built): score `bathtub_connected` next to the eikonal in every local-input area (`hpc/plans/local_validation.yml:29` runs only eikonal variants), and every comparison at 0.05 / 0.1 / 0.2 m besides `validation.primary_threshold_m` (0.01 m).
- [ ] `exposure.exceedance_threshold_m` 0.10 (config.yml:390) vs scoring at 0.01 m: does exposure accounting at 0.10 m miss the shallow flooding that carries part of the England and Wales scores?
- [ ] List-valued `hydromt_data_catalog`: every validation script except `run_multi_rp_summary.py` accepts it; ~14 preparation/analysis scripts (storm-tide product, DeltaDTM sync, exposure figures) take a single path.
- [ ] CRS audit: about 20 lower-risk places still assume lon/lat or a matching CRS; not listed.
- [ ] `validation/plot_local_vs_global_agreement.py:328` titles the local panel "Local input (EA LIDAR + EA boundary)" for every scenario.
- [ ] Code and config comments cite "TODO.md" (with D2/D4/D5) for local-input and datum decisions that live in docs/findings/local_input_validation.md (e.g. `src/merge.py:8`, `src/validation.py:191`, `data_catalog_local_input.yml:2,9,35`, `preparation/cache_local_waterlevel_stations.py:46`; `git grep -n "TODO.md"`): point them there.

## Exposure and adaptation

- [ ] `protection.default_rp: 5` (config.yml:383) for geogunits without FLOPROS values vs the RP2 minimum: keep 5?
- [ ] The flood-fraction rule never exposes saturated cells: where the design event floods the whole cell (ff = 1), no larger event or SLR exceeds it, so the cell stays protected (Bangkok: 33 % of the population in the design floodplain); the water-level rule has no such flaw.
- [ ] The water-level rule with a binary breach is harsh under SLR: the median RP100 standard fails every year by ~0.25 m SLR (RP1000 by ~0.4 m) and the defence then counts as fully breached (Bangkok: protecting at the +1 m design equals no adaptation from +1.5 m); add freeboard or an overtopping volume before adopting it.
- [ ] Exposure reduce jobs glob every part (`generate_hpc_exposure_jobs.py:84,86`: `--parts-glob .../pass1_batch_*.json`, `pass2_batch_*.pkl`), so parts of an earlier dispatch with more batches would be added too.
- [ ] `analysis/_common.py:75` names the old WorldPop grid's nodata (-3.4e38); the catalog's R2025A population uses -99999.

## Docs

- [ ] `docs/methods_02_flood_depth.md`: §4.1 (:262) seeds by IDW-squared of the 15 nearest stations, config has `knn: 5`, `idw_power: 3`; §4.5 (:417) says permanent open water is excluded, the code excludes only ocean (src/flood_model.py:560), lakes and rivers count.
- [ ] `docs/methods_01_tile_processing_and_waterlevels.md`: §3 (:103) seeds hop>=1 tiles "along their shared edge" (the code uses the whole overlap); §4 lacks the coastline nodes and the 2020 baseline offset.
- [ ] `snakemake_workflow/config/data_catalog_validation.yml` (protected) says "Defences and wave run-up treatment not reviewed" for every benchmark; the publisher facts are in `docs/methods_04b_MapsValidation.md:179`. Update `known_caveats` on approval.
- [ ] `generate_hpc_postprocess_job.py:131` and `run_bangkok_case_study.bat:67` pass `--rerun-triggers mtime`, overriding the profile's params and input triggers; `CLAUDE.md:50` describes only the profile.

## Figures

- [ ] `add_land` (project CLAUDE.md, Figures) does not exist in `analysis/_figure_style.py`; maps draw land by hand (`LAND_COLOR`, `draw_caption_box`).
- [ ] `MEASURE_COLORS` vs `MEASURE_PAIR_COLORS` (`analysis/_figure_style.py:73,84`) give one measure two hues ("avoid" green in one, blue in the other): merge the hues or accept two measure-colour identities for two figure families.

## Not planned

- [ ] SFINCS at +1 / +2 m SLR (benchmark for the two-component SLR propagation) and at RP10 / RP1000 on ~100 tiles (transferability; RP100 COAST-HG shape shifted to each RP peak).

## Git history rewrite

- [ ] History holds ~1.2 GB of untracked old files (209 MB packed): `sfincs_tiles/*.npy`, `batch_logs/`, `batch_logs_simulate_regions/`, `run_timings.csv`, `run_postprocess.log`, `preparation/logs/`, `adaptation_validation_output/`, `tests/*/output/`, `tests/*/plots/`.
  With no unpushed work in any clone: `git filter-repo --invert-paths` with those paths on a fresh `git clone --mirror`, check `git count-objects -vH`, `git push --force --mirror`, re-clone (copy `config_local.yml`, `*_materialized.yml`, `.cleanup_baseline/`). Hashes cited in docs change (`.git/filter-repo/commit-map`; AUDIT.md's 89e130e, docs/findings' 7d9ba17).
