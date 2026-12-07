# TODO

Open work only, one item per line with file:line where it applies. Closed studies, decisions and
their numbers: `docs/findings/`. Each item keeps its number (#1, #2, ...); a new item takes the next
free number and a closed item's number is not reused.

## Data-root cleanup and the full rerun

On the HPC, in this order and with nothing run in between: `hpc/plans/data_root_cleanup.yml`
(`--allow-destructive`; moves into the layout of docs/layout.md, deletes old-grid
runs, closed studies and superseded copies), then `hpc/plans/full_rerun.yml` from a fresh state
(`--allow-destructive`: product -> production inputs, checked -> SFINCS sweep -> choose_parameters ->
local_validation.yml at its gate -> production_run), then `hpc/plans/case_studies_rerun.yml`
(`--allow-destructive`; deltas, Bangkok; the global-input twins are local_validation.yml's).
- [ ] **#1** After the product rebuild: delete the extracted GTSM copies (74 GB; the 94 zips stay). After the
  cleanup ran: delete `hpc/plans/data_root_cleanup.yml`.

## Review leftovers

- [ ] **#3** SFINCS calibration lanes: a job runs several tiles at once, each on cpus/lanes cores and memory/lanes, and
  the lane count is sized for the eikonal solve and its inputs only (`lane_count`,
  sfincs_tiles/generate_calibration_jobs.py:251), not for SFINCS or the model build. Measure their peak memory
  (`sacct -o MaxRSS`) on the RP test's runs (#75), before the full sweep.
- [ ] **#4** SF Bay reads raster windows its own way: `validation/validate_sf_bay.py:224,373,394` round a window's
  pixel offsets before clipping it to the raster (373 does not clip), where the other validations use
  `_scoring._bbox_window`. The shared helper can shift a window by a pixel and so change SF Bay's scores
  slightly. Kept; switch only when SF Bay is rescored anyway.

## Before and around the HPC rerun

- [ ] **#7** choose_parameters (`hpc/plans/full_rerun.yml:78`): best variant by pooled area CSI on the calibration group into `config.yml` `simulation.flooding` (protected: model, friction_source, parameter) and `docs/methods_02_flood_depth.md:80-84` (§2.2, still the population-CSI choice 0.35 / 0.125 m/km).
- [ ] **#8** After the production run, score it separately (validation stays outside the plans): Scotland and New Brunswick (`validate_country.py --country GBR|CAN`), the England FZ2 band (RP1000, `validate_england_fz2_band.py`), `run_multi_rp_summary.py`, `build_overview_table.py`, `compare_against_published.py`.
- [ ] **#9** `hpc.wave_packing.solve_minutes` of the local configs are estimates (`england_local_input.yml:91`: 2.0; England's wave-0 jobs took ~3.3 core-min per solve): refit from `<model_outputs>/run_timings/*.json` (`elapsed_s`) and `sacct -o MaxRSS`; a job over `simulate_packed`'s 8 h leaves triples for `gfm_hpc run simulate --resume`.
- [ ] **#10** All-England local scoring (`rescore_floodzone3_local.py`, `rescore_1km_fp_buffer_local.py`) is one process looping 8,192 px blocks over a VRT of ~300 chunks; runtime unmeasured (validation profile: 2 days).
- [ ] **#11** After the rerun: tile 891 seeds 19.10 m RP100 at the Cobequid Bay head (-63.8..-63.6 E, 45.3-45.4 N) and fed an eikonal-only patch at -64.46 E, 45.12 N over 6 km of land from an 8.87 m seed; check the station and node levels there (`docs/findings/sfincs_coast_boundary.md`, stage 1; FES head rule under Boundary forcing).
- [ ] **#12** Harness `status` (`hpc/harness.py:666`): each step's progress from the matching `gfm_hpc.py progress`
  monitor (needs a step -> pipeline/scenario mapping in the plan).
- [ ] **#13** Harness (`hpc/harness.py:521`): only TIMEOUT starts a step's `resume`; NODE_FAIL or PREEMPTED fail
  the step (`retry` resumes it). Should they resume too?
- [ ] **#14** HPC jobs that read the tile grid unstaged on a compute node:
  `snakemake_workflow/scripts/generate_hpc_preprocess_job.py:202` (dispatch -> `gfm_hpc run simulate`),
  `generate_hpc_simulation_jobs.py:226` (`check-run`); stage it (`stage_tile_grid_locally`) as the waves do.
- [ ] **#15** Production's tile DEMs (`processed_inputs/tiling/tile_inputs/*/inputs/dem.tif`), reused by the full
  rerun, keep the 30 m gap-fill thresholds; newly extracted tiles size them by the geodesic cell
  (`_gap_fill_thresholds`, src/rasters.py:249). Re-extract the tiles above ~19 deg, or accept the difference
  (tile 2624 at 65 N: 139 of 15.5 M cells go from the 99 m hard fill to 1.2-2.8 m ground; 1 of 12 tiles at
  0-52 deg: 17 cells). Needs the user.
- [ ] **#16** After the full rerun: `src/boundaries.py:291,312` fall back to the legacy MDT-convention and source
  markers ("as_released", "coast_rp") when a station file has none; every rebuilt file has both, so
  require them then.
- [ ] **#17** Cluster `gfm` env: install the pinned test tools, `mamba install -n gfm pytest=8.4.2 ruff=0.12.0` (environment.yml:71-72).
- [ ] **#18** Rebuild the storm-tide product (`run_preparation.py storm_tide_product`, HPC) for the dropped r cap: r rises at the 1,190 stations where 2.0 bound (987 power law, 203 IDW up to 3.7, mostly Ecuador-northern Chile); then regenerate the input_forcing_qa figures (S2 and fig12 captions no longer mention a cap).

## Flood model and solver

- [ ] **#21** Storm tide along channels the static level floods (`static_inundation`, src/flood_model.py:212): the
  static level (MSL + SLR) runs up lakes and rivers whose surface lies below it without attenuation, as
  intended. The storm tide on top also arrives undiminished there: each static-wet cell takes its nearest
  coastline seed's full level, where other channels attenuate it at water friction (~3 cm/km). Bangkok 1194,
  RP100 / SLR_1000: channels static-wet up to 39 km inland, 139 km2 more flooded land, 84 km2 of it permanent
  (docs/findings/lake_river_surface.md). Alternative: only the static level passes through such channels and
  the storm tide above it attenuates along them. Decide after the SLR run of #75 (SFINCS at SLR_1000), which
  shows which is closer.
- [ ] **#22** Tidal channels between high banks: the monotone ground follows the banks beyond `mouth_efold_m` (2 km) from the mouth (Bangkok 1194's northern inlet ~2 m above local MSL, `<data_root>/investigations/lake_river_surface/lake_river_surface_production/tile1194_monotone_surface.png`), but a tidal bed is set by the tide; look at band 2 of `lake_river_surface.tif` before choosing a remedy.
- [ ] **#25** `src/connectivity_tiling.py` turns km into degrees at 111.32 km/deg on both axes, so east-west
  lengths shrink with cos(lat). It matters for the forced-split overlap (`overlap_target_km` 20, :507): each
  side of a forced cut is solved 0.18 deg past it, 20 km north-south but 10 km east-west at 60 N and 7 km at
  70 N; a flood from a coast on the other side that runs further past the cut is cut off when both sides have
  the same hop (they do not seed each other). At least 113 of the grid's 812 forced-split tiles lie above
  60 deg. The coarse cell (:142, also `min_split_gap_coarse_cells`) has the same slip without consequence. The
  hop-0 pad is converted per axis, never dropped for size and stops at +-180 deg; the grid on `<data_root>`
  keeps the old pad until the next tile-grid rebuild (the full rerun reuses it): rebuilt with 20 km it holds
  122.7 instead of 114.6 G native cells and 6 hop-0 tiles over the 100 M-cell ceiling (largest 110.5 M).
  After the full rerun: check whether floods reach the outer edge of the overlap at forced cuts above ~55 deg;
  if they do, convert it per axis with the next tile-grid rebuild (changing the builder alone desyncs code
  and grid).
- [ ] **#78** Tiles as a partition with edge exchange instead of overlaps. Mock
  (`studies/tile_partition/build_partition_mock.py`, from the build's split pieces): forced cuts split at the
  middle, a merged tile owns only its pieces, a 1 km sea margin instead of the 20 km pad. Its rectangles hold
  91.7 instead of 145.9 G native cells (-37 %), it solves 73.1 G (-50 %); 27 tiles lie inside others; 4,719
  edges (880,000 km) join tiles of one component, 3,611 of them between equal-hop tiles that exchange nothing
  today; 688 tiles have none. Needs: halo seeds across every edge both ways (`collect_neighbor_wave_seeds`
  on a one-cell ring), a warm-start solve so a revisit costs only the cells that rise, the same exchange for
  the static flood and the lake/river surfaces (settles the 1,174 hop-0 tiles whose lake/river water reaches
  the sea only through an equal-hop tile, docs/findings/lake_river_surface.md, and #25), edge files per
  scenario, a mosaic merge, and calibration domains with a land halo (SFINCS has no pass-through land edge:
  a wall by default, msk 3 drains, msk 6 acts as a wall). First: three test regions solved as one domain vs
  partitioned. Decide: D1 partition of the current tiling or 1-degree blocks; D2 sea margin; D3 warm start;
  D4 exchange tolerance; D5 calibration halo or the current tiles for calibration; D6 keep round 0 too;
  D7 after the full rerun; D8 the order (decided): hop layers with one update each, no iteration, seeds
  carrying the neighbour's water level (not volume). Solve
  hop 0 from the coast and record each tile's wet shared sides; update once every tile with a wet side from
  its equal-hop neighbours' edge levels (both ways); then hop 1 from the updated edges, its equal-hop update
  (not back into hop 0), and so on. Levels only rise, so an update cannot flow back; one update misses a
  flood crossing a whole tile to a third one and water a hop>=1 tile passes into another hop-0 tile (measure
  in the three-region test). Warm start without a solver change: seed a one-cell halo of the neighbour's
  edge cells where they stand higher by more than D4 and solve on max(ground, current level), cost ~ newly
  flooded area. Edge files per side and scenario carry the levels and the wet sides (also for the SFINCS
  comparison). Grid without overlaps: 2,477 shared sides within components, 1,930 between hop-0 tiles.
  It cannot run before the exchange exists: hop>=1 seeds come from the overlap. Three-region test
  (`studies/tile_exchange/run_exchange_test.py`: Bangladesh, Mekong, Chao Phraya at 3", one set of inputs):
  one update leaves 0-0.6 % of the flood dry that iterating floods (RP100 present day <= 72 of 21,630 km2;
  RP1000 + 1 m with attenuated SLR <= 241 of 40,511 km2) and iterated tiles match the one-domain solve
  (CSI 1.000, levels within 6 cm) after 1-8 further rounds (Bangladesh: most of it in the first, 3.3-3.8x
  the solve time of one update). Two-component propagation now seeds from the coastline only (the
  static zone is crossed at the water rate and floored at the static level after the solve); the
  nearest-coast seeding it replaced did not pass sides (Bangladesh RP1000 + 1 m: 3,936 km2 missed and
  536 km2 extra even iterated). With it the tiles match one domain: one update leaves <= 114 km2 dry
  (Bangladesh RP1000 + 1 m, 45,263 km2), iterating 0.4 km2. Left: in Chao Phraya at + 1 m the tiles
  flood 82-147 km2 more than one domain, because the floor is post-solve in one domain but the
  floored levels cross sides as seeds, and the static level is uneven (2.2-4.5 m there, #84). Exchanging
  the unfloored levels, with the static zone given per component and the floor applied last, removes it
  (Chao Phraya extra 0; Bangladesh one update 51 km2, iterated 0.08 km2; scratch test): decide before
  D8 (edge files carry unfloored levels; the event solve takes the static zone from the static flood).
  The builder also makes the grid itself without overlaps
  (`tile_generation.allow_overlap: false`); with `coastal_buffer_km: 1` it gives 2,371 tiles (2,153 hop-0)
  instead of 3,354, 59.0 instead of 114.6 G native cells and no overlapping pair, and drops 111 domains as
  unreachable (110 now).
- [ ] **#83** The IJsselmeer and Markermeer are ocean-coded (mask code 1) and 8-connected to the Wadden Sea
  and the North Sea in the production masks (tiles 1270 and 1272), so the eikonal seeds and SFINCS forces
  them with North Sea storm tides behind the Afsluitdijk (docs/findings/sfincs_coast_boundary.md, stage 0).
  Other dammed water bodies coded as sea are likely. A fix recodes them as lake before the next tile-input
  build (a list, or a rule for sea cut off by a dam); decide whether to.

## SFINCS calibration

- [ ] **#27** 150 of the 1,500 calibration tiles blend +-72 h and +-120 h stations and simulate only +-72 h (`common_window`, sfincs_tiles/build_coast_forcing.py:157); a seam-free +-120 h needs the product to build +-120 h series for the neighbours of long-surge stations.

- [ ] **#30** `docs/methods_02_flood_depth.md:78`: "optima are the same with and without the volume cap" comes from
  the six-ring cap's calibration runs; recheck after the sweep with the entry-cell cap.

- [ ] **#75** Does the RP100 calibration hold at other RPs? `gfm_hpc sfincs rp-test` (docs/hpc.md) runs a seeded,
  stratified sample of hop-0 tiles at RP10, RP100 and RP500 (a calibration per RP with its own levels and
  hydrographs, every flood-model variant) and `compare_return_periods.py` compares them. Criterion fixed
  beforehand: per RP, the factor where the pooled area bias crosses 1 (500-tile resamples of the RP100 runs:
  land cover 0.30-0.35, uniform 0.096-0.113 m/km, 5-95 %), and the CSI lost at RP10 and RP500 with the RP100
  factor; the argmax of CSI is too flat to compare (0.784 / 0.789 / 0.781 at 0.25 / 0.30 / 0.35). Pilot first:
  50 tiles in 4 jobs of 4 cores, on the current scenario NetCDFs and product. Then 500 tiles (~1,500 SFINCS
  runs, ~2,400 core-h; median 26 min on 4 threads) as a full_rerun.yml step before the SFINCS sweep, followed
  by a gate (not in the plan yet). Decide: add RP100 at SLR_1000 on the same tiles (tests the SLR propagation
  and #21).

- [ ] **#80** `sfincs_tiles/plot_worst_tiles_panel.py:97` `_mask_on_subgrid` repeats the nearest reprojection
  of mask.tif; use `subgrid_coast.native_mask_on_grid` as the calibration scoring does.

## Boundary forcing

- [ ] **#32** Open from the study's implementation plan: TC Gaussian width (fixed 8 h HWHM or scaled by the TC/ETC RP100 ratio); CHS chart datum -> CGVD2013 at Saint John and the source of N_CGG2013; QA of FES MHWS at basin heads (see the FES2022 heads item); not yet on disk: the Daigle 2020 PDF, the CAN-EWLAT bundle, UK CFB 2018.
- [ ] **#33** FES2022 at fjord and estuary heads: a detection rule for heads where neither atlas fits (Cobequid Bay MHWS 14.5 m, Bahia Lomas 15.5-16.3 m, a Colorado-delta node 15.4 m; too high at Juneau, the Salish Sea, Port Phillip; too low in the upper St Lawrence) before FES levels go into forcing (`studies/boundary_forcing/INPUT_ANALYSIS.md` §3, §8).
- [ ] **#34** FES version rule (`consistent_version_flag`, src/tide_prediction.py:259): apply the gauge veto to the rule itself, not only to its growth (wrong flag at the Saguenay mouth, id_coast_glob_11746); 41 flagged stations have no gauge within 150 km.
- [ ] **#35** GTSM's tide is 7-8 % too large (S2 +20 %, M2 +6 % vs GESLA): check the GTSM v3 validation (radiational S2, SAL) and the tide run's MSL epoch (data suggest 1986-2005 plus ~2.6 mm/yr); decide how the surge part is treated before replacing only the tide (H1).
- [ ] **#36** TC stations: STORM-forced GTSM (test 10) for the cyclone tail and TC hydrograph shapes (the product has none: donor-gauge / Gaussian shapes); COAST-RP_TC stays ~0.10 m low at RP100; rerun `studies/boundary_forcing/open_guesses.py tc_mask tc_scale` when test 10 replaces the TC part.
- [ ] **#37** Return periods above 250 y: flag RP250-1000 as extrapolated; extend `RPS` (`studies/boundary_forcing/surge_correction.py:54`) to 1000 and compare the convolution's GPD tail with COAST-RP's.
- [ ] **#38** Per-station 5-95 % band above RP100 (review decision 1): not built.
- [ ] **#39** Coastline nodes have no hydrograph (the volume cap takes the nearest station's, which stays near its peak too long at estuary heads) and blend stations by distance across isthmuses (Chignecto: Fundy and Northumberland Strait): node hydrographs, node levels at the SFINCS boundary; test one Fundy tile against GeoNB.
- [ ] **#40** National design levels (WBI, CFB, Daigle 2020) in the level validation, if data are available.
- [ ] **#41** Along-water interpolation of station levels (`src/along_water.py`, used for the tide neighbours only): score it with the leave-one-out test at headlands and estuary heads before wiring it into the seeds.
- [ ] **#42** Tide correction radius (`CORRECTION_KM` 25 km, src/tide_correction.py:34, also the through-water search limit): grow it? Needs a physical reason; on the production path the radius barely matters and 10 km is best for macrotidal coasts (docs/findings/storm_tide_product.md).
- [ ] **#43** The 29 extreme tide factors after kriging (< 0.5 or > 2; Khepupara 3.6 next to the gauge, Moulmein, Teknaf, Requa): check against official tidal datums (NOAA, CHS, BOM) and decide per site.
- [ ] **#44** Product hydrographs of 445 stations (RP100, north of 60 S) exceed their time-0 level by > 1 cm elsewhere in the window (max 0.86 m over all RPs), so `time_within_peak` and the common shape reference use an off-centre peak; check the high-water selection of `station_hydrographs` (src/storm_tide_product.py:632).
- [ ] **#45** South Bay forcing nodes: FES2022 M2 is 1.5-1.6 m south of 37.52 N (NOAA 0.92-0.95 m); the 25 km median factor reached 0.83-0.96 (Dumbarton needs 0.68): check the kriged factor there; 13,905 nodes with FES2022 > 1.5 x FES2014 have no gauge within 25 km.
- [ ] **#46** `studies/boundary_forcing/sill_experiment.py:183` and `surge_tail_check.py:65` read the 1979-2024 generator profiles (`generator_*` without the `_1950` tag); fig31 needs the rebuilt product's durations.
- [ ] **#47** `studies/boundary_forcing/INPUT_ANALYSIS.md` §8.4 (against COAST-RP, at the gauges) describes the 2026-11-07 build: refresh after the rebuild. Its open questions (§8): FES-tide recombination of COAST-RP, surge deficit, FES basin-head rule, TC hydrograph source; absolute MSL + MDT deferred.
- [ ] **#48** `studies/boundary_forcing/site_sets.py:41-52` defines its own `GRID`/`INK`/`MUTED`/`_style`/`_save`, duplicating `src/figure_style.py`; `msl_sensitivity.py:28` imports them.
- [ ] **#79** `preparation/prepare_boundary_conditions.py:279` names the base variable `SLR_ssp245_2100`
  whatever the SSP (no reader uses the name); name it after the SSP.
- [ ] **#84** The SLR fingerprints (`compute_slr_fingerprints`, preparation/prepare_boundary_conditions.py:218)
  scale AR6 total relative SLR, vertical land motion included, by target / global mean, from the nearest
  AR6 location within 1 deg (one of 1,030 tide gauges for a third of the 477,695 stations). For a 1 m
  global rise they span -5.2 to 4.8 m (161,617 stations outside 0.5-1.5 m; steps up to 4.2 m between
  neighbouring stations): Bangkok coast 3.44 m, Mongla 2.16 m. They enter the storm-tide seeds and the
  static level alike; the MSL part (MDT + offset) is smooth. AR6 total minus its verticallandmotion
  component: -3.7 to 1.3 m (high-latitude ice fingerprints), steps p99 0.02 m, Bangkok 1.02, Mongla 0.94
  (gauges or grid alike). The ssp245 2100 total, land motion included, is scaled with the global rise (Bangkok
  gauge: 1.11 m of its 1.68 m is land motion, 11.7 mm/yr; 2.03 of the 3.07 m per m of rise). Along ssp245
  that tracks the land motion's timing (+8 % at 0.91 m in 2150; ssp585 reaches 0.98 m by 2120: +47 %); the
  steps come from the nearest AR6 point being a gauge for some stations and a grid point for their
  neighbours (Bangkok 3.07 vs 0.97 m per m). ssp126/ssp585 2100 patterns differ from ssp245 by a median
  3 cm per m of rise without land motion (p95 17 cm), 5 cm with it (p95 30 cm); per extra SSP, 32 more
  scenarios per tile. IDW between AR6 points (k 8, power 2, 2 deg) cuts the steps (p99 0.09 -> 0.03 m per m)
  but spreads the Bangkok gauge's subsidence along ~100 km of coast (+0.3 m per m at 50 km, +0.1 at 100 km).
  Decide the fingerprint; a change needs `run_preparation.py boundary_conditions` and the
  forcing rebuilt. The fingerprint file on P: (2026-11-30) predates the area-weighted global mean (425a129,
  0.488 -> 0.548 m): any rebuild lowers every fingerprint by 11 %.

## Local-input validation

- [ ] **#49** The EA and NRW flood zones ignore defences (docs/methods_04b_MapsValidation.md:179), the 1-2 m DEMs resolve them: decide the comparison (EA Risk of Flooding from Rivers and Sea, which accounts for defences, or a run with defences removed from the DEM); a spot check at 2-3 defended sites (Canvey Island, an Essex or Lincolnshire wall) would confirm.
- [ ] **#50** England's FAR is ~0.30-0.32 with local and with global input: unexplained (docs/findings/local_input_validation.md).
- [ ] **#51** DEM resolution vs calibration: the 1 m Severn sample (factor 0.25) and the 2 m all-Wales run (0.35) differ in both; rerun the 1 m Severn and Menai samples under the current config, and score menai_strait (`wales_local_input.yml:66` scores `--region wales` only). Tile 294's RP100 -> RP250 jump (HR 0.034 -> 0.734) is unexplained.
- [ ] **#52** Hybrid datum bridges (`odn_osgm15`, `navd88_geoid18`) lead to GOCO06s' absolute geoid from `compute_single_geoid_grid` (src/vertical_datum.py:42), off by +0.44 m (U0), geocentric latitude and Taylor order 2 (docs/findings/vertical_reference.md); option: bridge to EGM2008 + the XGM2019e offset. Needed for `sf_bay_local_input.yml` and any Scotland local case.
- [ ] **#53** England and Wales local static level: MDT + 2020 offset in an ODN frame (`convert_conventions: false`, `england_local_input.yml:29`, `wales_local_input.yml:27`); if these scenarios overestimate systematically, check it first; `boundary_conditions.static_level_m` (`static_level_inputs`, src/boundaries.py:336) can set a local MSL.
- [ ] **#54** SF Bay local (`sf_bay_local_cosmos.yml`, plan `hpc/plans/sf_bay_local.yml`): the 54-tile solve gives CSI 0.468, FAR 0.47; the overprediction is unexplained; untested: levees, DEM resolution (2 m in CoSMoS, 10 m here).
- [ ] **#55** Scotland and New Brunswick local input: paused, no local source distinct from the global levels; resume or drop (`scotland_local_input.yml` rests on the EA-levels approach). New Brunswick's `[ASSERTED]` catalog entry (`data_catalog_local_input.yml:200-214`: path, CGVD2013, licence, version) has no extraction script yet.
- [ ] **#56** `ea_coastal_design_sea_levels` (`data_catalog_local_input.yml:79-81`): the "Copyright Associated British Ports 2010-2014" constraint may restrict redistribution of derived outputs; check.
- [ ] **#57** Bathtub upper bound (decided, not built): score `bathtub_connected` next to the eikonal in every
  local-input area (`hpc/plans/local_validation.yml:26` runs only eikonal variants). Thresholds stay as they
  are (user): scoring at `validation.primary_threshold_m` 0.01 m, exposure at
  `exposure.exceedance_threshold_m` 0.10 m.
- [ ] **#58** CRS audit: about 20 lower-risk places still assume lon/lat or a matching CRS; not listed.
- [ ] **#59** `preparation/build_england_fine_tiles.py:116` reads `England/new_inputs/lidar_dem/`, which is no longer
  on the data root (the DTM is the catalog's `england_lidar_dem`, `lidar_dem_2m/`); reading it through the
  catalog needs England's config, but `--production-tile-id` (the one-off Isles of Scilly test) reads
  production's grid from the same config: drop that mode? Needs the user.
- [ ] **#60** `preparation/build_wales_fine_tiles.py:63` reads the 1 m COG by a literal path; no catalog entry.
- [ ] **#61** `snakemake_workflow/config/data_catalog_local_input.yml:35,109,156,187` (protected): `pixel_size_m` is
  unread (extract_dem sizes the gap fill from the raster); drop it and the lookup note at :34, or keep it.
- [ ] **#62** T4's SF Bay rows (`validation/validate_sf_bay.py`, row A): the primary area CSI counts model-grid pixels,
  England and Wales weight by km2 (equal on the local run's projected grid; 0.219931 vs 0.219921 on the
  global run). Weight row A by `pixel_area_km2_grid`, or accept.
- [ ] **#63** `validation/validate_sf_bay.py:154,414` name the hit-rate column "HT" (HR elsewhere); renaming it
  touches `build_overview_table.py:103`, `compare_against_published.py:133`, `exposure_validation_report.py:29`,
  `plot_sf_bay.py:79` and needs a rescore. Decide.

## Exposure and adaptation

- [ ] **#64** The flood-fraction rule never exposes saturated cells: a defence holds where an event's flood fraction
  does not exceed the design event's (`protect_exposure_grid`, src/exposure_analysis.py:247); where the design
  event floods the whole cell (ff = 1) nothing can exceed it, so the cell stays protected at any RP and SLR
  (Bangkok: 33 % of the population in the design floodplain). Fix options: compare the flood volume per cell
  (ff x mean depth, which keeps growing after the extent saturates; needs a per-cell volume raster next to the
  flood fraction), or use the water-level rule (exists; see #65). Decide.
- [ ] **#65** The water-level rule with a binary breach is harsh under SLR: the median RP100 standard fails every year by ~0.25 m SLR (RP1000 by ~0.4 m) and the defence then counts as fully breached (Bangkok: protecting at the +1 m design equals no adaptation from +1.5 m); add freeboard or an overtopping volume before adopting it.
- [ ] **#66** `analysis/compute_exposure_analysis.py:~470-489` reads the SLR trajectories and the SSP growth factors
  only when present: a missing file goes unnoticed.
- [ ] **#67** The exposure passes take chunks_dir/flood_frac_dir and `AnalysisContext.slr_scenarios`
  (`analysis/compute_exposure_analysis.py` `_load_chunk`, `analysis/_common.py:67,85`): switch to the merged
  root with src/output_paths and to `waterlevel_names`, with `run_exposure_pass1.py:39`, `run_exposure_pass2.py:47`
  and `generate_hpc_exposure_jobs.py:161`.
- [ ] **#68** Deltas (`deltas_ssp126.yml`, `deltas_ssp245.yml`) simulate RP100 only but compute exposure: their EAI is
  the trapezoid from the static flood (p = 1) to RP100, about half the RP100 exposure (before the p = 1
  anchor: the tail alone, 1 %). Neither is an annual figure: drop exposure for the deltas, give them more
  return periods, or keep it with a caveat. Needs the user.

## Docs

- [ ] **#69** After the SFINCS rerun: `docs/methods_04a_SFINCSvalidation.md:26,50,53` give per-tile statistics of the 1,500-tile run (boundary cells, nearest-shape share, hydrograph windows); recount them on the 2,860 tiles.
- [ ] **#70** `snakemake_workflow/config/data_catalog_validation.yml` (protected) says "Defences and wave run-up treatment not reviewed" for every benchmark; the publisher facts are in `docs/methods_04b_MapsValidation.md:179`. Update `known_caveats` on approval.

## Figures

- [ ] **#71** Maps draw land their own way, not with `add_land` (`src/figure_style.py:235`, DeltaDTM land): cartopy Natural Earth `LAND` (`sfincs_tiles/plot_validation_results.py:106`, `case_studies/global_deltas/plot_delta_flood_map.py:64`, `studies/boundary_forcing/plot_gauge_validation.py:204`), a mask raster (`validation/plot_agreement_map.py:127`). Switching changes the land source, so it is a restyle: decide per figure. `preparation/plot_domain_maps.py:33` defines its own `LAND_COLOR` (#d8d8d4 vs #cfcfcf).
- [ ] **#72** Measure colours: `plot_timeseries.py` and `plot_extended_pathways.py` read `visualization.measure_colors` (protected `config.yml:571`), the same values as `MEASURE_COLORS` (`src/figure_style.py:72`, no code user); `MEASURE_PAIR_COLORS` (`:83`, `plot_custom_pathways.py`) gives one measure two hues ("avoid" green in one, blue in the other). Define them once in the style module, then merge the hues or accept two measure-colour identities for two figure families.
- [ ] **#73** `analysis/plot_custom_pathways.py` (a `run_analysis` step) deviates from the figure rules: 6.8 in per panel column (`:169,215`; ~476 mm for three countries, not 180 mm), a rotated bold SSP row label (`:230-231`). Restyle only on request.

- [ ] **#74** `analysis/plot_extended_pathways.py:142` and `analysis/plot_timeseries.py:105,163` use `ax.set_title`;
  `sfincs_tiles/exposure_depth.py:107,135` (X4/X5) are 14 in wide, X5 has a title and no caption .txt.
  Restyle on request. `docs/figure_scripts/generate_fast_marching_example.py:90` `_map_axes` repeats
  `generate_flood_variant_examples.py:291` `_hide_axes_frame`.
- [ ] **#81** `sfincs_tiles/plot_depth_accuracy.py` (`depth_accuracy_by_run.png`): at six swept variants the
  column headers fill the 180 mm width, so the column gaps are uneven (0.3-0.6 in) and one more variant or a
  longer header collapses the axes again (guarded by
  `tests/calibration_depth_accuracy_validation/validate_depth_accuracy.py`); the friction-factor tick labels
  overlap in panels (d) and (f). Restyle on request.

## Not planned

- [ ] **#76** Flood fraction in the merge pass and one merge process per chunk: would save ~35 core-hours of process
  start-up and one read per chunk (~10 minutes on the 200-core budget), but needs the exposure grid before
  the merge and restructures the postprocess DAG.

## Git history rewrite

- [ ] **#77** History holds ~1.2 GB of untracked old files (209 MB packed): `sfincs_tiles/*.npy`, `batch_logs/`, `batch_logs_simulate_regions/`, `run_timings.csv`, `run_postprocess.log`, `preparation/logs/`, `adaptation_validation_output/`, `tests/*/output/`, `tests/*/plots/`.
  With no unpushed work in any clone: `git filter-repo --invert-paths` with those paths on a fresh `git clone --mirror`, check `git count-objects -vH`, `git push --force --mirror`, re-clone (copy `config_local.yml`, `*_materialized.yml`, `.cleanup_baseline/`). Hashes cited in docs/findings change (`.git/filter-repo/commit-map`).
