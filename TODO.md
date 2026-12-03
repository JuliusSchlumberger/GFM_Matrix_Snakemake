# TODO

Open work only, one item per line with file:line where it applies. Closed studies, decisions and
their numbers: `docs/findings/`.

## Data-root cleanup and the full rerun

On the HPC, in this order and with nothing run in between: `hpc/plans/data_root_cleanup.yml`
(`--allow-destructive`; moves into the layout of docs/output_restructure_plan.md, deletes old-grid
runs, closed studies and superseded copies), then `hpc/plans/hydrax_rerun.yml` from a fresh state
(product -> production inputs -> SFINCS sweep -> choose_parameters -> local_validation.yml at its
gate -> production_run), then `hpc/plans/case_studies_rerun.yml` (deltas, Bangkok; the global-input
twins are local_validation.yml's).
- [ ] Before the cleanup: ask IT whether deleted data stays in snapshots (and is billed) until they expire.
- [ ] After production_preprocess: every tile under `processed_inputs/tiling/tile_inputs/` has
  `lake_river_surface.tif` and `boundaries.gpkg` (the moved inputs of 2026-11-30 have neither).
- [ ] After the product rebuild: delete the extracted GTSM copies (74 GB; the 94 zips stay). After the
  cleanup ran: delete `hpc/plans/data_root_cleanup.yml`.
- [ ] Local `.cleanup_baseline/` (81 GB): the study folders already copied to
  `<data_root>/investigations/` can go (`review_critiques`, `vertical_datum_check`, `exposure_depth`,
  `coast_boundary`, `channel_test_carved_preview`, `carve_real_tiles`, `ls_real_tiles`,
  `lake_river_surface_production`, `wide_lakes`, `hop_static`); most of the rest is the boundary-forcing
  working data (Boundary forcing, below); keep `dryrun_bangkok/` and the dry-run baselines.

## Decisions from the review

- [ ] Drop `sfincs.msk` / `sfincs.ind` from the SFINCS tile folders (~13 GB over 1,500 tiles) and read
  the mask from `sfincs_map.nc`? Needs its own scoring parity check (`sfincs_tiles/tile_steps.py`).
- [ ] `sfincs_comparison/_selection/` (stage-1 screening, boundary lines) and `tile_ids.txt` /
  `resolved_config.yml` at the top of `sfincs_comparison/`: keep this layout?
- [ ] Exposure/depth step of the SFINCS post job on the stratified subset (~95 tiles) or `--all-tiles`
  (1,500; risks the post job's 12 h limit)? `sfincs_tiles/generate_calibration_jobs.py:214`
- [ ] Before the sweep: zsmax with `dtmapout` = run span + 1 h on one HPC tile with the v2.4.0 container
  (checked with a local SFINCS v2.3.0 only).
- [ ] `validation.flood_totals_dir` is per run and the global-input twins write no flood totals, so their
  `validate_country.py` rows get NaN `model_total_wet_km2` (Wales global input): read production's flood
  totals for the twins, or leave the column empty there.

## Review leftovers

- [ ] Smoke tests of `analysis/compute_exposure_analysis.py` (needs a fixture of merged chunks and
  exposure grids) and of connectivity_tiling split/merge (needs DeltaDTM-like mask and DEM tiles);
  `tests/calibration_selection_validation` into `calibration_variants_validation`; `tmp_path` for the
  `mkdtemp` tests.
- [ ] Flood fraction in the merge pass (needs the exposure grid before the merge; 2.6 GB per job, within
  the 7 GB/core budget; saves one read per chunk) and one merge process per chunk (~3 s start-up x
  41,760 jobs, ~35 core-hours).
- [ ] Code moves (figure_style into src/, input builders into preparation/, monitors into hpc/monitor/,
  case_studies/{bangkok,deltas}/) and the CLI naming pass.
- [ ] SFINCS lanes: the memory budget covers the eikonal solve only; measure SFINCS and build memory
  under lanes (`sacct -o MaxRSS`) after the sweep. `sfincs_tiles/generate_calibration_jobs.py`
- [ ] `sfincs_tiles/boundary_lines_geometry.py:33` `MASK_VRT` is a literal path equal to the catalog's
  `deltadtm_mask`; read it from the catalog.
- [ ] `preparation/build_tile_subset_by_id.py` has no caller and no doc mention: keep as a CLI tool or delete.
- [ ] `review_critiques/calibration_experiments.py` stays until `boundary_test/fes_tide_stats.py:35,65-80`
  stops importing its `load_tile`.
- [ ] Worktree `wt_671e96b` (another session's scratchpad, one local change): remove when that session ends.

## Final sweep

Not yet checked systematically; report first, fix on approval.
- [ ] Dead code at function level: public functions, constants and CLI flags with no caller across
  scripts, `.smk` files, shell drivers and generated job text.
- [ ] Config keys no code reads, and `.get(..., default)` reads that hide a missing setting.
- [ ] Docs vs code: README.md, docs/hpc.md, docs/running.md, docs/methods_*.md (commands, file names,
  defaults, numbers).
- [ ] String literals: argparse help, print/log messages and generated sbatch text with stale names,
  history or wrong defaults.
- [ ] Duplication between `src/`, `sfincs_tiles/` (separate env: flag, do not merge across it) and scripts.
- [ ] Error handling: broad `except Exception` hiding failures, retries around non-transient errors,
  driver exit codes.
- [ ] Shell drivers (`sfincs_tiles/*.sh`, harness preambles): quoting, `set -euo pipefail`, cluster paths.
- [ ] Naming across scripts: CLI flags, output file patterns, `rp` / `return_period`, `slr` / `waterlevel_name`.

## Before and around the HPC rerun

- [ ] Sweep grid of the rerun: the last sweep (`sfincs_comparison/_archive/before_cleanup`) ran 8 uniform rates (0.05-0.45 m/km) and 10 friction factors (0.1-0.8); `sfincs_tiles/calibration_paths.py:20-21` holds 0.05-1.0 in steps of 0.05 (40 eikonal solves per tile instead of 18). Full grid or a subset (`rerun --uniform-rates-m-per-km ... --friction-scale-factors ...`)?
- [ ] choose_parameters (`hpc/plans/hydrax_rerun.yml:58`): best variant by pooled area CSI on the calibration group into `config.yml` `simulation.flooding` (protected: model, friction_source, parameter) and `docs/methods_02_flood_depth.md:80-84` (§2.2, still the population-CSI choice 0.35 / 0.125 m/km).
- [ ] Local validation variants (`hpc/plans/local_validation.yml:29,45`): materialize with `--selection <variant_selection.json>` (`materialize_configs.py:50`) so each variant runs at its own calibrated parameter, not config.yml's.
- [ ] Scotland and New Brunswick are scored from the production run (`validate_country.py --country GBR|CAN`); no step of `hpc/plans/hydrax_rerun.yml` does it after `production_run` (:80).
- [ ] `snakemake_workflow/config/england_local_input.yml:81` `exposure_table` has no SF Bay row (`exposure_validation_report.py --local-vs-global sf_bay ...`) although both SF Bay runs exist.
- [ ] `hpc.wave_packing.solve_minutes` of the local configs are estimates (`england_local_input.yml:91`: 2.0; England's wave-0 jobs took ~3.3 core-min per solve): refit from `<model_outputs>/run_timings/*.json` (`elapsed_s`) and `sacct -o MaxRSS`; a job over `simulate_packed`'s 8 h leaves triples for `gfm_hpc run simulate --resume`.
- [ ] All-England local scoring (`rescore_floodzone3_local.py`, `rescore_1km_fp_buffer_local.py`) is one process looping 8,192 px blocks over a VRT of ~300 chunks; runtime unmeasured (validation profile: 2 days).
- [ ] After the rerun: count per tile the forcing points that `sfincs_tiles/build_line_forcing.py:42` (`MAX_MATCH_KM` 55) drops (tile 1082: 19 of 264; SFINCS fills those cells from the neighbouring points).
- [ ] After the rerun: tile 891 seeds 19.10 m RP100 at the Cobequid Bay head (-63.8..-63.6 E, 45.3-45.4 N) and fed an eikonal-only patch at -64.46 E, 45.12 N over 6 km of land from an 8.87 m seed; check the station and node levels there (`docs/findings/sfincs_coast_boundary.md`, stage 1; FES head rule under Boundary forcing).
- [ ] PROJ: `proj_create_from_database: Open of .../envs/gfm/share/proj failed` after `unset PROJ_LIB PROJ_DATA GDAL_DATA` (SFINCS post job `cal_post_sweep_298174.err`; hydrax_rerun `production_preprocess`); find the script and whether a reprojection silently fell back.
- [ ] Harness (`hpc/harness.py`): `retry_on_timeout` for steps whose jobs hit their wall-clock limit (resubmit once with the step's resume command), and `status` showing each step's progress from the matching `gfm_hpc.py progress` monitor.
- [ ] Cluster `gfm` env: install the pinned test tools, `mamba install -n gfm pytest=8.4.2 ruff=0.12.0` (environment.yml:71-72).

## Flood model and solver

- [ ] Skip dry hops: once every tile of a hop is dry for a scenario, all higher hops are dry (seeds come only from lower hops); write them with `write_zero_waterdepth` (src/eikonal_runner.py:329) instead of solving, e.g. in `run_simulation_batch.py` (hops >= 2 in one job). England RP100 / SLR_0: hops 9-13 (66 tiles) dry (docs/findings/eikonal_solver.md).
- [ ] Local multi-hop `snakemake simulate` can run a hop>=1 tile before its neighbours and fail (`run_eikonal` in `simulation.smk` declares no neighbour outputs); run wave by wave (`run_delta_floodmaps.py:43` `run_simulate_stage`) or declare the inputs.
- [ ] IJsselmeer and Markermeer are ocean-coded and joined to the North Sea in the native mask (tile 1677, `docs/findings/sfincs_coast_boundary.md:113`), so their shores get storm-tide seeds (~3.6 m RP100); find the leak (diagonal across the dams or a sluice gap) and check other dammed water (Haringvliet, Zeeland, Thames barrier) before the production run.
- [ ] Lake/river sea connection between tiles of equal hop: a hop-0 tile's river whose sea connection lies in another hop-0 tile keeps the filled surface (`lake_river_surface._from_sea`, src/lake_river_surface.py:137); quantify on the grid before deciding (docs/findings/lake_river_surface.md).
- [ ] Storm tide along statically inundated channels (`static_inundation`, src/flood_model.py:212): do channel cells keep the nearest coastline seed's level, or carry the storm tide attenuated at water friction? Bangkok 1194 SLR_1000: +139 km2 flooded land (docs/findings/lake_river_surface.md).
- [ ] Tidal channels between high banks: the monotone ground follows the banks beyond `mouth_efold_m` (2 km) from the mouth (Bangkok 1194's northern inlet ~2 m above local MSL, `<data_root>/investigations/lake_river_surface/lake_river_surface_production/tile1194_monotone_surface.png`), but a tidal bed is set by the tide; look at band 2 of `lake_river_surface.tif` before choosing a remedy.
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
- [ ] Study layout: the code to `studies/boundary_forcing/`, its defaults from `.cleanup_baseline/` to `<data_root>/investigations/boundary_forcing/` (`git grep -n cleanup_baseline boundary_test`); `boundary_test/input_analysis_data/` (22 CSV) and `docs/gauge_validation_*` (listed in `boundary_test/INPUT_ANALYSIS.md`; the plot script writes `figS4_cyclone_raise`, not `tc_raise`) move there too, and `docs/figure_scripts/*` default to `figures/input_forcing_qa`. Of its local working data in `.cleanup_baseline/` (~78 GB: `level_product`, `level_sources`, `storm_tide_product`, `fes20*_cache`, `ibtracs*`, `phase*`) only figures and summary tables move; the rest is deleted.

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
- [ ] `generate_hpc_postprocess_job.py:131` and `run_bangkok_case_study.bat:67` pass `--rerun-triggers mtime`, overriding the profile's params and input triggers; CLAUDE.md (Commands) describes only the profile.

## Figures

- [ ] `add_land` (project CLAUDE.md, Figures) does not exist in `analysis/_figure_style.py`; maps draw land by hand (`LAND_COLOR`, `draw_caption_box`).
- [ ] `MEASURE_COLORS` vs `MEASURE_PAIR_COLORS` (`analysis/_figure_style.py:73,84`) give one measure two hues ("avoid" green in one, blue in the other): merge the hues or accept two measure-colour identities for two figure families.

## Not planned

- [ ] SFINCS at +1 / +2 m SLR (benchmark for the two-component SLR propagation) and at RP10 / RP1000 on ~100 tiles (transferability; RP100 COAST-HG shape shifted to each RP peak).

## Git history rewrite

- [ ] History holds ~1.2 GB of untracked old files (209 MB packed): `sfincs_tiles/*.npy`, `batch_logs/`, `batch_logs_simulate_regions/`, `run_timings.csv`, `run_postprocess.log`, `preparation/logs/`, `adaptation_validation_output/`, `tests/*/output/`, `tests/*/plots/`.
  With no unpushed work in any clone: `git filter-repo --invert-paths` with those paths on a fresh `git clone --mirror`, check `git count-objects -vH`, `git push --force --mirror`, re-clone (copy `config_local.yml`, `*_materialized.yml`, `.cleanup_baseline/`). Hashes cited in docs/findings change (`.git/filter-repo/commit-map`).
