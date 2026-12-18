# TODO

Open work only, one item per line with file:line where it applies. Closed studies, decisions and
their numbers: `docs/findings/`. Each item keeps its number (#1, #2, ...); a new item takes the next
free number and a closed item's number is not reused.

## Full rerun

On the HPC: `hpc/plans/full_rerun.yml` (`--allow-destructive`: tile grid and product -> production inputs,
checked -> rp_test.yml at its gate -> SFINCS sweep -> choose_parameters -> local_validation.yml at its gate ->
production_run), then `hpc/plans/case_studies_rerun.yml` (`--allow-destructive`; deltas, Bangkok; the
global-input twins are local_validation.yml's).

## Review leftovers

- [ ] **#3** SFINCS calibration lanes: a job runs several tiles at once, each on cpus/lanes cores and memory/lanes, and the lane count is sized for the eikonal solve and its inputs only (`lane_count`, sfincs_tiles/generate_calibration_jobs.py:281), not for SFINCS or the model build. Measure their peak memory (`sacct -o MaxRSS`) on the RP test's and the sweep's jobs before the next calibration.

## Before and around the HPC rerun

- [ ] **#146** Best-per-tile factors (`snakemake_workflow/scripts/write_tile_parameters.py`): fitted at RP100, SLR_0 and used
  for every RP and SLR; the factor jumps at tile sides, so check flood depth across the shared sides of tiles with
  very different factors; hop >= 1 tiles take the value of all tiles, not their lower-hop partner's.
- [ ] **#8** Production scores (`production__eikonal_landcover_best_per_tile`, 2026-12-17): the overview and published-comparison tables are in scratch (`.cleanup_baseline/validation_production/out/`); production's `validation.output_dir` does not exist on `<data_root>` yet: rerun the scoring scripts there with the production config (or copy the scratch outputs).
- [ ] **#9** `hpc.wave_packing.solve_minutes` of the local configs are estimates (`england_local_input.yml:85`: 2.0; England's wave-0 jobs took ~3.3 core-min per solve): refit from `<model_outputs>/run_timings/*.json` (`elapsed_s`) and `sacct -o MaxRSS`; a job over `simulate_packed`'s 8 h leaves triples for `gfm_hpc run simulate --resume`.
- [ ] **#10** All-England local scoring (`rescore_floodzone3_local.py`, `rescore_1km_fp_buffer_local.py`) is one process looping 8,192 px blocks over a VRT of ~300 chunks; runtime unmeasured (validation profile: 2 days).
- [ ] **#11** Bay-head forcing: on the rebuilt product the Cobequid Bay head (tile 116) peaks at 12.3 m RP100 and Frobisher Bay (839) at 10.9 m; 84 coastline nodes still have RP10 > 10 m (116: 25, 839: 43). Recheck the bay heads' SFINCS forcing and depths in the new RP test and sweep (`docs/findings/sfincs_coast_boundary.md`, stage 1; #33).
- [ ] **#12** Harness `status` (`hpc/harness.py:666`): each step's progress from the matching `gfm_hpc.py progress`
  monitor (needs a step -> pipeline/scenario mapping in the plan).
- [ ] **#13** Harness (`hpc/harness.py:521`): only TIMEOUT starts a step's `resume`; NODE_FAIL or PREEMPTED fail
  the step (`retry` resumes it). Should they resume too?
- [ ] **#101** Harness (`hpc/harness.py:410`): `apply_requests` sets a gate done at once, and the gate's dependants wait only on it (`full_rerun.yml`, `review_rp_test`), so marking a gate before the step it reviews has ended starts them early. Hold a gate's mark-done request until the gate's own `after` steps are done.
- [ ] **#103** Tile jobs read `sfincs_tiles/run_final_tile.sh` from the checkout on Hydrax's network home while they
  run: replacing it there (a `git pull` that changes it) ends every tile in progress at its next step, silently, with
  no done or failed marker (phase B: 30 runs). Run the tile body inside a function (bash parses it whole first) or
  have each job copy the script to node-local scratch; until then, pull a change to it only while no tile job runs.
- [ ] **#104** `check_calibration_progress.py:41-42` counts a tile whose script died mid-step (its `calibration_run.step` left behind) as running; compare it with its job's current tile from the job log and show it as stopped.
- [ ] **#14** HPC jobs that read the tile grid unstaged on a compute node: `snakemake_workflow/scripts/generate_hpc_preprocess_job.py:220` (dispatch -> `gfm_hpc run simulate`), `generate_hpc_simulation_jobs.py:265` (`check-run`); stage it (`stage_tile_grid_locally`) as the waves do.
- [ ] **#17** Cluster `gfm` env: install the pinned test tools, `mamba install -n gfm pytest=8.4.2 ruff=0.12.0` (environment.yml:71-72).
- [ ] **#96** `check_proj` (full_rerun.yml:38) runs in the harness's job wrapper (`hpc/harness.py:382`), which
  leaves out the site `job_env`: it passed with the submitting shell's `PROJ_DATA`, while every generated
  job unsets `PROJ_LIB PROJ_DATA GDAL_DATA` (config_hpc.example.yml:29). On the login node,
  `env -u PROJ_LIB -u PROJ_DATA -u GDAL_DATA python hpc/check_proj.py` checks the jobs' case. Separately, each
  pipeline process starts with two `PROJ: proj_create_from_database: Open of <env>/share/proj failed`
  lines (job and login logs since 2026-11-17); source unknown.
- [ ] **#18** figS1b (fig19) and figS5 (fig27) of `<data_root>/figures/input_forcing_qa/` still show the product before its rebuild: rerun `studies/boundary_forcing/open_guesses.py despike tide_correction` on the rebuilt product (missing `despike_removed_hours.parquet`; the tide-correction scores predate the station-IDW column), then `make_boundary_forcing_figures.py --only fig19 fig27`.

## Flood model and solver

- [ ] **#21** Storm tide along channels the static level floods (`static_inundation`, src/flood_model.py:220): the static level (MSL + SLR) runs up lakes and rivers whose surface lies below it without attenuation, as intended. The storm tide on top also arrives undiminished there: each static-wet cell takes its nearest coastline seed's full level, where other channels attenuate it at water friction (~3 cm/km). Bangkok 1194, RP100 / SLR_1000: channels static-wet up to 39 km inland, 139 km2 more flooded land, 84 km2 of it permanent (docs/findings/lake_river_surface.md). Alternative: only the static level passes through such channels and the storm tide above it attenuates along them. Decide after the RP test at SLR_1000 (#75), which shows which is closer.
- [ ] **#22** Tidal channels between high banks: the monotone ground follows the banks beyond `mouth_efold_m` (2 km) from the mouth (Bangkok 1194's northern inlet ~2 m above local MSL, `<data_root>/investigations/lake_river_surface/lake_river_surface_production/tile1194_monotone_surface.png`), but a tidal bed is set by the tide; look at band 2 of `lake_river_surface.tif` before choosing a remedy.
- [ ] **#78** Touching tiles with shared-side exchange (decided as D8: hop layers, one update each; built and in
  production; docs/methods_01_tile_processing_and_waterlevels.md, `studies/tile_exchange/`). Tests (not yet in docs/findings): Ganges, Bangladesh at 3": of the lake/river
  water one domain connects to the sea, 86 % without same-hop rounds, 98.9 % after one, 99.7 % after two;
  three regions (Bangladesh, Mekong, Chao Phraya): one update leaves <= 114 of 45,263 km2 dry that iterating
  floods, iterated tiles match the one-domain solve (CSI 1.000, levels within 6 cm). Open:
  - same-hop surfaces take two rounds: a channel crossing same-hop sides three times on its way to the sea keeps
    the bank surface (Ganges test: 0.3 % of the water one domain connects stays unconnected, among it 359 cells
    of the upper Meghna in tile 601, which runs along the 601/559 side: 601 -> 559 -> 601 -> 559 -> sea). Exact:
    repeat the rounds of a hop layer until nothing changes, one job per hop layer instead of per tile;
  - one region through the pipeline (rules and HPC jobs) against its one-domain solve;
  - methods_01 §3's validation table: refresh after the HPC grid build (`full_rerun.yml` step `tile_grid`);
  - first solves stay next to the finals (`results/solve/`), doubling the tile results on disk: delete
    them after a run, or mark them temp();
  - no edge files: partners read each other's rasters; a SFINCS comparison of shared sides would need them;
  - `gfm_hpc check-run` checks that the final depths exist, not that they are newer than the first solves
    they come from; only `run simulate --resume` compares them.

## SFINCS calibration

- [ ] **#112** (Numbers from the 2026-12 sweep before the 15 Dec rerun; recheck on it.) The worst model-over-predicting tiles of the sweep (`eikonal_landcover_cap_fsf0.25`) flood marsh
  and cropland basins 10-30 km inland: their model-only land is wetland or crop (n 0.035-0.037) on 65 (68 %), 113
  (60 %), 25 (66 % with grass), 270 (54 %), built-up on 717 (89 %); of it 74 100 %, 113 97 %, 65 89 %, 717 58 %,
  270 23 % connects to the seeds only through lake/river cells (the low route past higher ground). At fsf 0.25
  the eikonal loses 0.05 m/km on water and 0.09 m/km on marsh with no travel time or depth dependence; beyond
  5 km SFINCS wets 1-15 % of the lake/river area (eikonal 80-100 %); the volume cap removes nothing on 74, 65,
  717. Mirror image: SFINCS-only land on 65, 74, 25 is 69-99 % forest, on 270 85 % built (0.3 m/km in the
  eikonal even for short steps). One scale factor cannot fit both. 270, 74, 65 are mostly inland tiles whose
  only sea is a corner sliver (270: 1.5 km2 at Tianjin); estuaries and bays coded river (Cape Fear, Paranagua
  Bay, Amazon north channel) are forced in neither model. Sliver tiles weigh little in the pooled score: coast
  < 20 km (`tile_drivers.csv` coast_km) 155 tiles, 0.3 % of the pooled union, CSI 0.35; without them the best
  fsf stays 0.25 (+0.001 CSI). A non-land-share threshold (< 10 %: 120 tiles, 10 % of the union) would drop
  real coastal tiles (58, 25). In production they are fed by both already: 270's first solve from its sliver,
  its update from same-hop 202 and 215 (`eikonal_runner.py:633`). The comparison is an emulator test of
  the whole hop-0 coastline, so they stay (0.1 % of the coastline, 0.5 % of the SFINCS core-hours); an isolated
  sliver tile tests its first solve, not production's neighbour-fed hinterland. Decide: report them as their own
  stratum (scores, worst-tile panels), or force both models along the shared sides from the neighbours' runs as
  production's update does; and whether the attenuation model needs a change. Open: why SFINCS floods more on tile 58 (Lake Maracaibo), forced at the same
  coast.

- [ ] **#89** SFINCS overshoot with advection off (`sfincs.advection` 0, decided 2026-12-10, docs/findings/sfincs_instability.md): rescan the advection-off sweep's SFINCS runs for active cells > 0.5 m above their tile's boundary peak with `studies/sfincs_instability/scan_overshoot.py --base-dir-name sfincs_comparison` (four stages, then `compare_scans.py`; 373 of 1,500 tiles had such cells with advection on). Then decide whether `build_elevation.py`'s `MAX_SEABED_SLOPE`, added against the same overshoot, is still needed, and whether cliff-foot residue (local rerun: only 1117 Tahiti, 7 cells under a 25-30 m cliff, up to 1.46 m, extent unchanged) and 839's forcing (#11) need more than a mention. Fallback if overshoot remains: mask spike cells before downscaling.

- [ ] **#92** SFINCS walls off every tile side where land, a lake or a river reaches it (msk 1 next to the grid edge or
  no-data: no flux), and scoring covers that land (`sfincs_tiles/compute_calibration_result.py:114`). Three
  effects: missing inflow across the side (SFINCS and every connected model alike, cancels); retention, water that
  would leave pooling against the wall (SFINCS only: wetter and deeper near walls, pulls the calibration towards
  low friction); a channel cut by the side reflecting the surge (SFINCS only, not tested). On the new grid tiles
  touch (the 1 km pad is ocean only, `src/connectivity_tiling.py:870`), so the walls lie on the scored footprint.
  Pilot, Po delta (4 tiles, 3 overlaps of calibration_roughness_SFINCS's overlapping grid): every tile wets 10-19 km
  of land wall, p90 depth there 2.0-3.8 m; where two tiles solve the same place, the solve < 5 km from its wall
  (the other >= 5 km from its own) is 0.12-0.18 m deeper in SFINCS but 0.02-0.06 m shallower in
  eikonal_landcover_fsf0.35 (missing inflow only); tile 1453 against its neighbours' interior: +0.19 m at 0-2 km,
  +0.18 m at 2-5 km (extent bias 1.12), -0.01 m at 5-10 km. One region: no global number yet.
  Code (`studies/sfincs_domain_walls/`, read-only on a calibration run): `wall_effect.py` (per tile: wall cells,
  wet wall, every run's scores by distance to wall x distance to coast, split by flood patches reaching a wall;
  per overlap: nearer vs farther solve of SFINCS, eikonal and connected bathtub), `summarize_wall_effect.py`
  (pooled tables, re-selection of the fsf and rate sweeps under wall masks, quick look), `boundary_runs.py`
  (`prepare`: the tile's built model as wall / outflow msk 3 / neumann msk 6 variants sharing its subgrid;
  `compare`: against each other, the HPC run and the neighbours' interior solves, and the fsf sweep re-selected).
  Plan:
  1. `wall_effect.py` over `sfincs_comparison`'s 1,591 tiles, with the shared sides of touching tiles in
     place of calibration_roughness_SFINCS's overlaps (deleted; the script needs that change; HPC), outputs to `<data_root>/investigations/sfincs_domain_walls/`, then the summary: the share
     of tiles and of SFINCS flood a wall touches, the influence length (SFINCS minus eikonal near-far difference
     by distance), and whether wall masks move the selected fsf/rate (`selection_by_mask.csv`).
  2. `boundary_runs.py` on 3-5 tiles whose wet walls face a neighbour that floods across the side:
     which side condition reproduces the interior solve (~1 h per variant locally, 21 min on the HPC for 1453).
  3. Decide the new-grid calibration's treatment: (a) halo, SFINCS and the flood models on the tile plus H km of
     its partners' inputs (windows of one input set, as `studies/tile_exchange/run_exchange_test.py`), score
     the tile only, H from step 1; (b) open land walls with the condition step 2 picks; (c) bracket, a second
     (outflow) run only on tiles whose walls SFINCS wets, cells wet in one bracket only not scored, depth error
     to the interval; (d) score-side mask only, wall-reaching patches within d km dropped. A dry wall is exact
     (no water at the side, no retention), so a tile whose walls stay dry needs nothing.
  4. The RP test (#75) the same way: floods reach the sides more at RP500 (`edge_rp500_pct`), so unmasked RP
     shifts confound retention with the RP effect.


- [ ] **#75** Return-period test at SLR_0 done: the RP100 factor holds at RP10 and RP500 (docs/findings/sfincs_calibration.md, "Return-period test at SLR_0"). Open: RP100 at SLR_1000 (`gfm_hpc sfincs rp-test --slr-scenarios RP100_SLR_1000` on the same tiles; separates depth from duration, #21 waits on it); the tiles with known forcing problems (#11, #33, #45, #83) as an `rp-test --exclude-tiles` list; the product's levels file holds no MHWS, so the draw spreads over the RP10 hydrograph's range instead of the tidal regime; decide RP2.

- [ ] **#80** `sfincs_tiles/plot_worst_tiles_panel.py:103` `_mask_on_subgrid` repeats the nearest reprojection of mask.tif; use `subgrid_coast.native_mask_on_grid` as the calibration scoring does.
- [ ] **#91** `sfincs_tiles/adopt_sfincs_run.py` imports tile_steps' private `_settings`; make it public in `sfincs_tiles/tile_steps.py:316`.

## Boundary forcing

- [ ] **#32** Open from the study's implementation plan: TC Gaussian width (fixed 8 h HWHM or scaled by the TC/ETC RP100 ratio); CHS chart datum -> CGVD2013 at Saint John and the source of N_CGG2013; QA of FES MHWS at basin heads (see the FES2022 heads item); not yet on disk: the Daigle 2020 PDF, the CAN-EWLAT bundle, UK CFB 2018.
- [ ] **#33** FES2022 at fjord and estuary heads: the version rule decides each coastline node's atlas on its own MHWS (`node_atlas`, preparation/prepare_storm_tide_product.py:275). On the rebuilt product it fires at the SE Alaska and BC fjords (FES2022 / FES2014 nodes: 542 Lynn Canal 599 / 297, 505 647 / 101, 506 896 / 15, 509 956 / 44; RP100 maxima 5.5-6.7 m, none above 10 m at RP10). Open: rescan the sweep's SFINCS forcing with `studies/sfincs_instability/compare_scans.py` (with #89); heads not caught by any atlas: moderate errors (Juneau, the Salish Sea, Port Phillip too high; the upper St Lawrence too low), and heads where FES2014 may be low as well with no gauge to check it (Penzhina Bay, Incheon).
- [ ] **#34** FES version rule (`consistent_version_flag`, src/tide_prediction.py:262): apply the gauge veto to the rule itself, not only to its growth (wrong flag at the Saguenay mouth, id_coast_glob_11746); 41 flagged stations have no gauge within 150 km.
- [ ] **#35** GTSM's tide is 7-8 % too large (S2 +20 %, M2 +6 % vs GESLA): check the GTSM v3 validation (radiational S2, SAL) and the tide run's MSL epoch (data suggest 1986-2005 plus ~2.6 mm/yr); decide how the surge part is treated before replacing only the tide (H1).
- [ ] **#36** TC stations: STORM-forced GTSM (test 10) for the cyclone tail and TC hydrograph shapes (the product has none: donor-gauge / Gaussian shapes); COAST-RP_TC stays ~0.10 m low at RP100; rerun `studies/boundary_forcing/open_guesses.py tc_mask tc_scale` when test 10 replaces the TC part.
- [ ] **#37** Return periods above 250 y: flag RP250-1000 as extrapolated; extend `RPS` (`studies/boundary_forcing/surge_correction.py:57`) to 1000 and compare the convolution's GPD tail with COAST-RP's.
- [ ] **#38** Per-station 5-95 % band above RP100 (review decision 1): not built.
- [ ] **#40** National design levels (WBI, CFB, Daigle 2020) in the level validation, if data are available.
- [ ] **#41** Along-water interpolation of station levels (`src/along_water.py`): the tide neighbours and the coastline nodes' stations use it; the eikonal seeds still interpolate stations and nodes in a straight line within their ocean component. With nodes ~3 km apart a seed's nearest points are local except across isthmuses a few km wide: score it with the leave-one-out test at headlands and estuary heads before wiring it into the seeds.
- [ ] **#42** Tide correction radius (`CORRECTION_KM` 25 km, src/tide_correction.py:39, also the through-water search limit): grow it? Needs a physical reason; on the production path the radius barely matters and 10 km is best for macrotidal coasts (docs/findings/storm_tide_product.md).
- [ ] **#43** The 29 extreme tide factors after kriging (< 0.5 or > 2; Khepupara 3.6 next to the gauge, Moulmein, Teknaf, Requa): check against official tidal datums (NOAA, CHS, BOM) and decide per site.
- [ ] **#44** Product hydrographs whose maximum lies off time 0 by > 1 cm (445 stations at RP100 north of 60 S on the 2026-11 build; recount on the rebuilt product): `time_within_peak` and the common shape reference then use an off-centre peak; check the high-water selection of `station_hydrographs` (src/storm_tide_product.py:684).
- [ ] **#45** South Bay forcing nodes: FES2022 M2 is 1.5-1.6 m south of 37.52 N (NOAA 0.92-0.95 m); the 25 km median factor reached 0.83-0.96 (Dumbarton needs 0.68): check the kriged factor there; 13,905 nodes with FES2022 > 1.5 x FES2014 have no gauge within 25 km.
- [ ] **#46** `studies/boundary_forcing/sill_experiment.py:183` and `surge_tail_check.py:64` read the 1979-2024 generator profiles (`generator_*` without the `_1950` tag); regenerate fig31 from the rebuilt product's durations.
- [ ] **#47** `studies/boundary_forcing/INPUT_ANALYSIS.md` §8.4 (against COAST-RP, at the gauges) describes the 2026-11-07 build: refresh after the rebuild. Its open questions (§8): FES-tide recombination of COAST-RP, surge deficit, FES basin-head rule, TC hydrograph source; absolute MSL + MDT deferred.
- [ ] **#48** `studies/boundary_forcing/site_sets.py:40-58` defines its own `GRID`/`INK`/`MUTED`/`_style`/`_save`, duplicating `src/figure_style.py`; `msl_sensitivity.py:28` imports them.
- [ ] **#79** `preparation/prepare_boundary_conditions.py:306` names the base variable `SLR_ssp245_2100` whatever the SSP (no reader uses the name); name it after the SSP.
- [ ] **#85** Land motion (decided and built: climate-only fingerprint in production, AR6 1-degree VLM grid added in the analysis, `src/land_motion.py`; SLR_-1000 and SLR_2500 in the level set; production run). Open: the interpolation axis `slr_interp` (`config.yml:508-511`, 0-2000 mm) vs the modelled -1000-2500 mm; the population the end levels clamp (fingerprint < 0.1 next to the ice sheets: ~0.5 M people) on the production run's exposure.
- [ ] **#97** The stations' FES constants and MHWS (`prepare_storm_tide_product.py:186,194`, cache_dir `fes_constants.npz`, `fes_mhws.npz`) are reused whenever the files exist, while stations.csv is rebuilt on every forced build. A change to `stp.match_stations` would misalign them silently when the station count stays the same. Key them to the stations' lon/lat, as `coastline_node_constants` does for the nodes.
- [ ] **#143** Tide windows of neighbouring coastline nodes: the window rule (`TIDE_WINDOW_REFERENCE`, `high_water_window`) is in the rebuilt product. Open: re-measure §3.4 item 8 of docs/storm_tide_hydrographs.md:190 (3.2 %, 2.0 cm) on it. Switches remain where neighbours' targets straddle the band edge (~10 % of pairs); in mixed tides a switch moves to another spring tide and jumps by decimetres (Oregon outer coast > 25 cm 22 -> 15 % of neighbours, p90 unchanged at 0.35 m). Fewer switches would need a date shared over a region (e.g. per station), not per point.
- [ ] **#144** Station hydrographs are not reproducible across machines (src/storm_tide_product.py:525,
  src/storm_tide_hydrograph.py:121): GTSM surges sit on a 1 mm grid, so the 13-h running mean (`np.convolve`,
  summation order CPU-dependent) ties exactly at the peak of 1-4 of a station's 75 annual maxima, and
  `_centred_events`' `nanargmax` centres the event on whichever hour the last bit favours. Rebuilt on Windows
  with the product's own window rule, 13 of 26 sampled product stations differ from the Hydrax build of
  2026-12-11 at RP2-RP20 (up to 4.3 cm, shape up to 0.08 of the peak); g * (1 +- 1e-15) flips them back
  and forth and reproduces the stored file exactly at 3 of 4 stations. Levels are unaffected. Fix (changes
  results where ties exist): make the argmax exact, e.g. the running mean as integer-mm sums over the count.

## Local-input validation

- [ ] **#49** The EA and NRW flood zones ignore defences (docs/methods_04b_MapsValidation.md:204; docs/findings/local_input_validation.md:165,181), the 1-2 m DEMs resolve them: decide the comparison (EA Risk of Flooding from Rivers and Sea, which accounts for defences, or a run with defences removed from the DEM); a spot check at 2-3 defended sites (Canvey Island, an Essex or Lincolnshire wall) would confirm.
- [ ] **#50** England's FAR is ~0.30-0.32 with local and with global input: unexplained (docs/findings/local_input_validation.md).
- [ ] **#51** DEM resolution vs calibration: the 1 m Severn sample (factor 0.25) and the 2 m all-Wales run differ in both; compare against `hpc/plans/local_wales_sf_bay.yml`'s Wales run (2 m, production's per-tile factors), rerun the 1 m Severn and Menai samples under the current config, and score menai_strait (`wales_local_input.yml` scores `--region wales` only). Tile 294's RP100 -> RP250 jump (HR 0.034 -> 0.734) is unexplained.
- [ ] **#52** Hybrid datum bridges (`odn_osgm15`, `navd88_geoid18`) lead to GOCO06s' absolute geoid from `compute_single_geoid_grid` (src/vertical_datum.py:42), off by +0.44 m (U0), geocentric latitude and Taylor order 2 (docs/findings/vertical_reference.md); option: bridge to EGM2008 + the XGM2019e offset. Needed for `sf_bay_local_input.yml` (USGS DEM + global levels; stops at the datum check, partial preprocess outputs under `case_studies/san_francisco_bay/alameda/local_input/model_outputs/0`) and any Scotland local case.
- [ ] **#53** England and Wales local static level: MDT + 2020 offset in an ODN frame (`convert_conventions: false`, `england_local_input.yml:29`, `wales_local_input.yml:26`); if these scenarios overestimate systematically, check it first; `boundary_conditions.static_level_m` (`static_level_inputs`, src/boundaries.py:342) can set a local MSL.
- [ ] **#54** SF Bay local (`sf_bay_local_cosmos.yml`, whole bay, 19 tiles via `hpc/plans/local_wales_sf_bay.yml`): score it against CoSMoS once the HPC run is in (the HPC job scores with the pixel-weighted code: rescore with `validate_sf_bay.py`, km2-weighted, "HR" column) (the Alameda arm alone gave CSI 0.545 at 10 m vs production 0.542; the earlier 54-tile solve CSI 0.468, FAR 0.47, overprediction unexplained; untested: levees, DEM resolution 2 m in CoSMoS vs 10 m here). `hpc/plans/sf_bay_local.yml` still describes the 54-tile Alameda run and builds no tiling: align it with `local_wales_sf_bay.yml` or drop it.
- [ ] **#55** Scotland and New Brunswick local input: paused, no local source distinct from the global levels; resume or drop (`scotland_local_input.yml` rests on the EA-levels approach). New Brunswick's `[ASSERTED]` catalog entry (`data_catalog_local_input.yml:194-221`: path, CGVD2013, licence, version) has no extraction script yet.
- [ ] **#56** `ea_coastal_design_sea_levels` (`data_catalog_local_input.yml:76-78`): the "Copyright Associated British Ports 2010-2014" constraint may restrict redistribution of derived outputs; check.
- [ ] **#57** Bathtub upper bound (decided, not built into the plans): score `bathtub_connected` next to the eikonal in every local-input area (`hpc/plans/local_validation.yml:26` runs only eikonal variants); so far only as a diagnostic (Wales). Thresholds stay as they are (user): scoring at `validation.primary_threshold_m` 0.01 m, exposure at `exposure.exceedance_threshold_m` 0.10 m.
- [ ] **#58** CRS audit: about 20 lower-risk places still assume lon/lat or a matching CRS; not listed.
- [ ] **#59** `preparation/build_england_fine_tiles.py:91` reads `England/new_inputs/lidar_dem/`, which is no longer on the data root (the DTM is the catalog's `england_lidar_dem`, `lidar_dem_2m/`); reading it through the catalog needs England's config, but `--production-tile-id` (the one-off Isles of Scilly test) reads production's grid from the same config: drop that mode? Needs the user.
- [ ] **#61** `snakemake_workflow/config/data_catalog_local_input.yml:35,109,156,187` (protected): `pixel_size_m` is
  unread (extract_dem sizes the gap fill from the raster); drop it and the lookup note at :34, or keep it.

## Exposure and adaptation

- [ ] **#65** The protection rule (`protection.rule: water_level`) breaches fully at the smallest exceedance
  of the design level (exposure 0 -> ff x population), and SLR uses up a standard fast where the storm-tide curve is flat: RP100 lies above RP1 by 0.41 m (station median of the
  storm-tide product, RP1 extrapolated from RP2 and RP5; 0.30 m weighted by the people within 10 km; 5-95 % of
  stations 0.10-1.02 m), RP1000 by 0.58 m (0.48 m). Freeboard or an overtopping volume would soften it; decide
  whether the binary breach stays as a stated assumption.
- [ ] **#66** `analysis/compute_exposure_analysis.py:565-570,588` reads the SLR trajectories and the SSP growth factors only when present: a missing file goes unnoticed.
- [ ] **#67** The exposure passes still read chunks_dir/flood_frac_dir and `AnalysisContext.slr_scenarios` in `analysis/compute_exposure_analysis.py` `_load_chunk` (:211,220) and `analysis/_common.py:67-89`: switch to the merged root with src/output_paths and to `waterlevel_names`.
- [ ] **#68** Deltas (`deltas_ssp126.yml`, `deltas_ssp245.yml`) simulate RP100 only but compute exposure: their EAI is
  the trapezoid from the static flood (p = 1) to RP100, about half the RP100 exposure (before the p = 1
  anchor: the tail alone, 1 %). Neither is an annual figure: drop exposure for the deltas, give them more
  return periods, or keep it with a caveat. Needs the user.

## Docs

- [ ] **#69** `docs/methods_04a_SFINCSvalidation.md:26,50` give per-tile statistics of the 1,500-tile run (boundary cells, nearest-shape share, hydrograph windows); recount them on `sfincs_comparison`'s 1,591 tiles, and fix the tile count at :30.
- [ ] **#70** `snakemake_workflow/config/data_catalog_validation.yml` (protected) says "Defences and wave run-up treatment not reviewed" for every benchmark; the publisher facts are in `docs/methods_04b_MapsValidation.md:204`. Update `known_caveats` on approval.

## Figures

- [ ] **#71** Maps draw land their own way, not with `add_land` (`src/figure_style.py:247`, DeltaDTM land): cartopy Natural Earth `LAND` (`sfincs_tiles/plot_validation_results.py:110`, `case_studies/global_deltas/plot_delta_flood_map.py:64`, `studies/boundary_forcing/plot_gauge_validation.py:204`), a mask raster (`validation/plot_agreement_map.py:129`). Switching changes the land source, so it is a restyle: decide per figure. `preparation/plot_domain_maps.py:33` defines its own `LAND_COLOR` (#d8d8d4 vs #cfcfcf).
- [ ] **#72** Measure colours: `plot_timeseries.py` and `plot_extended_pathways.py` read `visualization.measure_colors` (protected `config.yml:616`), the same values as `MEASURE_COLORS` (`src/figure_style.py:76`, no code user); `MEASURE_PAIR_COLORS` (`:87`, `plot_custom_pathways.py`) gives one measure two hues ("avoid" green in one, blue in the other). Define them once in the style module, then merge the hues or accept two measure-colour identities for two figure families.
- [ ] **#73** `analysis/plot_custom_pathways.py` (a `run_analysis` step) deviates from the figure rules: 6.8 in per panel column (`:169,215`; ~476 mm for three countries, not 180 mm), a rotated bold SSP row label (`:230-231`). Restyle only on request.

- [ ] **#154** `analysis/plot_adaptation_potential_map.py` and `analysis/plot_exposure_change_figure.py` are not `run_analysis` steps: registering them needs `analysis.*` switches in protected `config.yml`. Their coastlines (`src/coastline_maps.py`) come from Natural Earth 10m via cartopy (downloaded on first use), not the data catalog.
- [ ] **#155** `analysis/plot_adaptation_potential_map.py`: a country's whole coastline carries its value, so long, sparsely exposed coasts (Russian/Canadian Arctic, Greenland) dominate the eye; the Caspian shore counts as coast. Option: draw only coast segments next to exposed cells.
- [ ] **#156** (Numbers from before the p = 1 static anchor of the EAI integral; recheck on the production run's figures.) 2020 baseline EAI (4.0 M/yr, `main_production__eikonal_landcover_best_per_tile`) is ~8x below DIVA-based estimates (31-34 M/yr); 2100 (57-133 M/yr) sits in the lower half of the published range. Unprotected EAI at SLR_0 with the pipeline's integration (`_trapezoid_eai`, `src/exposure_analysis.py:43`: RP2-1000 plus tail, nothing above p = 0.5) is 35.6 M/yr: FLOPROS removes 89 %, what a uniform RP25 standard would remove; the excluded sub-RP2 band is <= 31.8 M/yr. Open: (a) exact share of the 102.5 M RP100-floodplain population with a standard >= 100 (country bounds 6-48 % raw, 6-66 % as applied) needs flood totals per geogunit_107 (`compute_flood_totals.py` rerun); (b) `_snap_rp` (`analysis/compute_exposure_analysis.py:580`) rounds each standard up to the next modelled RP (median x1.34, 1,430 of 3,638 units >= x1.5): interpolate or state; (c) 1,857 units fall back to the riverine standard, 882 to default_rp 2; (d) IND/BGD: COAST-RP (probabilistic tide + surge, no wave setup) vs Kirezci et al. 2023 linear tide + surge with wave setup; (e) whether growth-factor maps (`plot_exposure_change_figure.py`) should depend on this denominator.
- [ ] **#74** `analysis/plot_extended_pathways.py:148` and `analysis/plot_timeseries.py:105,163` use `ax.set_title`; `sfincs_tiles/exposure_depth.py` X4/X5 are 9.5 in wide, X5 has a title and no caption .txt. Restyle on request. `docs/figure_scripts/generate_fast_marching_example.py:90` `_map_axes` repeats `generate_flood_variant_examples.py:291` `_hide_axes_frame`.
- [ ] **#81** `sfincs_tiles/plot_depth_accuracy.py` (`depth_accuracy_by_run.png`): at six swept variants the
  column headers fill the 180 mm width, so the column gaps are uneven (0.3-0.6 in) and one more variant or a
  longer header collapses the axes again (guarded by
  `tests/calibration_depth_accuracy_validation/validate_depth_accuracy.py`); the friction-factor tick labels
  overlap in panels (d) and (f). Restyle on request.
- [ ] **#149** Hit/miss/false-alarm maps (`validation/plot_agreement_map.py`): the background (`:133`) draws open sea
  without DeltaDTM tiles as land (grey rectangles off England's North Sea and Channel coasts, mask nodata -> not water);
  wide multi-panel figures leave a large gap above the legend (`:266`, fixed `bottom=0.17`); hit vs false alarm is
  green vs red (protected `config.yml` `validation.plots.agreement_colors`), against the colour rule; figures are
  not 180 mm. Restyle on request.
- [ ] **#151** Estuaries DeltaDTM codes as river (3) get no storm tide: `src/flood_model.py:241` seeds ocean-coded
  coastline only, so the level attenuates along the lake/river surface (Humber: 4.2 m at the mouth, ~1 m at 0.25 W,
  dry from 0.55 W). Misses reachable below the forcing peak and >10 km from the open sea
  (`validation/diagnose_disagreement.py`, attenuation too strong) are most of England's FZ3 miss area
  (Humber/Ouse/Trent, Fens, tidal Thames, Parrett) and of SF Bay's (Delta). Options: seed river-coded estuary banks with the IDW forcing
  up to a tidal limit, or recode tidal estuaries as ocean. Changes results globally; decide before a rerun.
- [ ] **#152** Benchmarks against the SFINCS-calibrated friction (`validation/sweep_forcing_friction.py`, RP250 vs EA
  FZ3): Humber tiles 795/804 run at 0.4/0.45 (CSI 0.19), but factor 0.1 gives CSI 0.67 at bias 1.01 (0.05: 0.68,
  bathtub 0.66); Somerset tiles 794/803 at 0.4/0.6 (CSI 0.50) peak at 0.2 (0.68, EB 0.93) and balance at 0.5 (0.60).
  Along-estuary attenuation (river cells n 0.02 -> 0.08 m/km at 0.4) drives it with #151. Decide whether long
  estuaries need a lower water rate than the hop-0 SFINCS calibration gives.
- [ ] **#153** Scoring scope at sub-national borders comes from the 30 arcsec WRI geogunit raster
  (`src/validation.py:296`); for New Brunswick (`score_beyond_border`) benchmark-flooded cells beyond it stay in
  scope, but model flooding beyond it is never scored, along a staircase (Missaguash marsh, New Brunswick - Nova Scotia, ~64.27-64.22 W). A vector province
  boundary would follow the border.
- [ ] **#157** Separate the causes of false alarms (attenuation too weak / forcing too high / protection missing),
  which `validation/diagnose_disagreement.py` leaves as one class, with data beyond model and benchmark extent:
  (a) England and Wales: the benchmarks' own design sea levels (EA coastal design sea levels, also used by
  `preparation/build_wales_fine_tiles.py:45`) against our forcing, and their DEM (EA/NRW LiDAR) elevation at the
  benchmark's flooded and dry edges; (b) high-resolution DEMs (Wales 2 m, England LiDAR, SF Bay USGS 10 m) for
  embankments next to false alarms and misses that DeltaDTM does not resolve.
  First pass (`validation/compare_local_inputs.py`, scratch `.cleanup_baseline/validation_production/local/`): Welsh
  false alarms sit on ground the lidar puts 3.8-7.2 m above DeltaDTM; English ones (Somerset, Wash, Humber, Thames)
  stay below the EA level and sea-connected even over the lidar's cell maxima, Lancashire's are cut by crests (68 %);
  SF Bay's half above the CoSMoS level or behind 10 m crests. Somerset's attenuation misses lie behind lidar crests (6 %
  reached on cell maxima). Open: lidar-resolved defences vs the defence-free benchmarks, and the English false alarms.
- [ ] **#158** SFINCS against the regulatory maps (`validation/diagnose_disagreement.py --sfincs-base`, RP100, scratch
  `.cleanup_baseline/validation_production/sfincs/`) points at three questions the flood models share or split on:
  (a) Humber: SFINCS also leaves ~770 km2 dry below the peak and connected to the sea (CSI 0.20 vs eikonal 0.18), so
  the miss is not the eikonal friction alone: forcing entry up the river-coded estuary (#151), hydrograph volume or the
  benchmark; (b) Wash: SFINCS leaves 633 km2 of fenland dry that the eikonal floods (CSI 0.56 vs 0.81): check the
  hydrograph duration/volume against the area; (c) Petitcodiac: SFINCS floods ~4.5 km2 above the IDW peak (CSI 0.67 vs
  0.44), consistent with funnelling up the estuary; check its water level against the station peaks.
- [ ] **#159** Snakemake `postprocess` merges local-input tiles with `merge_chunk`, which raises on their projected CRS
  (snakemake_workflow/rules/postprocessing.smk:38); locally they merge with `preparation/merge_england_local_tiles.py`
  by hand. Decide whether the rule should dispatch to the native merge when `dem_source_manifest` is set.
- [ ] **#160** `validation/plot_sf_bay.py` and `plot_agreement_map.py` label projected panels "Longitude"/"Latitude" and
  the SF Bay captions state EPSG:4326 (validation/plot_sf_bay.py:100, plot_agreement_map.py:208) for the local run's EPSG:26910 maps.

## Not planned

- [ ] **#107** Harness `release` (`hpc/harness.py:462`) counts every submitted job against the budget, also one waiting on others: a sweep's post jobs (afterany on all its tile jobs) stay QUEUED until tile jobs end, though they can never run alongside them. Kept: they lose no time.
- [ ] **#76** Flood fraction in the merge pass and one merge process per chunk: would save ~35 core-hours of process
  start-up and one read per chunk (~10 minutes on the 200-core budget), but needs the exposure grid before
  the merge and restructures the postprocess DAG.
- [ ] **#83** The IJsselmeer and Markermeer are ocean-coded (mask code 1) and 8-connected to the Wadden Sea and the North Sea in the old grid's masks (tiles 1270 and 1272; find their production-grid tiles), so the eikonal seeds and SFINCS forces them with North Sea storm tides behind the Afsluitdijk (docs/findings/sfincs_coast_boundary.md, stage 0). Other dammed water bodies coded as sea are likely. A fix would recode them as lake (a list, or a rule for sea cut off by a dam).
- [ ] **#86** Snow and ice south of the grid's 67 N limit: DeltaDTM's error there is 12.9 m (MAE; bias +12.2 m,
  terrain too high) against at most 1.2 m on other land cover (Pronk et al. 2024, Table 9), and the friction
  table gives LC100's snow-and-ice class (70) the lowest Manning's n, 0.010. Glaciers reach the coast in
  southern Greenland, Iceland, southern Alaska and Patagonia. A fix would make it non-floodable in the tile
  inputs (LC100 is already read per tile for the friction, src/rasters.py).
- [ ] **#88** Lake/river entries cross sides only (`rasters.read_lake_river_entry`, src/rasters.py:865), while the channels inside a tile are 8-connected (src/lake_river_surface.py:149,221): a channel one cell wide that steps diagonally across a tile side or corner keeps the bank surface beyond it. Also taking the ring cells diagonal to an outermost lake/river cell would close this; how often it happens is not measured.

## Git history rewrite

- [ ] **#77** History holds ~1.2 GB of untracked old files (209 MB packed): `sfincs_tiles/*.npy`, `batch_logs/`, `batch_logs_simulate_regions/`, `run_timings.csv`, `run_postprocess.log`, `preparation/logs/`, `adaptation_validation_output/`, `tests/*/output/`, `tests/*/plots/`.
  After the HPC reruns (a re-clone replaces the checkout their jobs run from), with no unpushed work in any clone: `git filter-repo --invert-paths` with those paths on a fresh `git clone --mirror`, check `git count-objects -vH`, `git push --force --mirror`, re-clone (copy `config_local.yml`, `*_materialized.yml`, `.cleanup_baseline/`). Hashes cited in docs/findings change (`.git/filter-repo/commit-map`).
- [ ] **#148** SFINCS comparison tile 148 (lon -91.75, lat 17.72): SFINCS floods 0 km2, PB floods 2,627 km2 (LAB nothing); still so in the 15 Dec sweep. Check whether SFINCS forcing reaches the tile or the bathtub floods disconnected lowland; it sets PB pooled CSI of the < 0.1 km2 group in `extent_csi` (0.00 with it, 0.27 without), global PB pooled unaffected (0.422 / 0.423).
