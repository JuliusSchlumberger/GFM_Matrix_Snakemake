# TODO

Open work only, one item per line with file:line where it applies. Closed studies, decisions and
their numbers: `docs/findings/`. Each item keeps its number (#1, #2, ...); a new item takes the next
free number and a closed item's number is not reused.

## Data-root cleanup and the full rerun

On the HPC, in this order and with nothing run in between: `hpc/plans/data_root_cleanup.yml`
(`--allow-destructive`; moves into the layout of docs/layout.md, deletes old-grid
runs, closed studies and superseded copies), then `hpc/plans/full_rerun.yml` from a fresh state
(`--allow-destructive`: tile grid and product -> production inputs, checked -> rp_test.yml at its gate ->
SFINCS sweep -> choose_parameters -> local_validation.yml at its gate -> production_run), then `hpc/plans/case_studies_rerun.yml`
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

- [ ] **#7** Before `hpc/plans/local_validation.yml` (its `materialize` stops otherwise; production does not read these values): the calibrated all-tiles parameter of `eikonal_landcover` (`variant_selection.json`) into `config.yml` `simulation.flooding` (protected: model, friction_source, parameter) and `docs/methods_02_flood_depth.md:80-84` (§2.2, still the population-CSI choice 0.35 / 0.125 m/km).
- [ ] **#146** Best-per-tile factors (`snakemake_workflow/scripts/write_tile_parameters.py`): fitted at RP100, SLR_0 and used
  for every RP and SLR; the factor jumps at tile sides, so check flood depth across the shared sides of tiles with
  very different factors; hop >= 1 tiles take the value of all tiles, not their lower-hop partner's.
- [ ] **#8** After the production run, score it separately (validation stays outside the plans), each script with `--config snakemake_workflow/config/production__eikonal_landcover_best_per_tile_materialized.yml`: Scotland and New Brunswick (`validate_country.py --country GBR|CAN`), the England FZ2 band (RP1000, `validate_england_fz2_band.py`), `run_multi_rp_summary.py`, `build_overview_table.py`, `compare_against_published.py`.
- [ ] **#9** `hpc.wave_packing.solve_minutes` of the local configs are estimates (`england_local_input.yml:91`: 2.0; England's wave-0 jobs took ~3.3 core-min per solve): refit from `<model_outputs>/run_timings/*.json` (`elapsed_s`) and `sacct -o MaxRSS`; a job over `simulate_packed`'s 8 h leaves triples for `gfm_hpc run simulate --resume`.
- [ ] **#10** All-England local scoring (`rescore_floodzone3_local.py`, `rescore_1km_fp_buffer_local.py`) is one process looping 8,192 px blocks over a VRT of ~300 chunks; runtime unmeasured (validation profile: 2 days).
- [ ] **#11** After the rerun: tile 891 seeds 19.10 m RP100 at the Cobequid Bay head (-63.8..-63.6 E, 45.3-45.4 N) and fed an eikonal-only patch at -64.46 E, 45.12 N over 6 km of land from an 8.87 m seed; check the station and node levels there (`docs/findings/sfincs_coast_boundary.md`, stage 1; FES head rule under Boundary forcing). The RP test shows it on the current grid: SFINCS forcing peaks of 10-20 m at RP10 at a few bay-head boundary points of 11 tiles (116 and 178 Cobequid Bay 18.4 m, 839 Frobisher Bay 19.8 m, 905 Penzhina 15.2 m; 771, 506, 80, 845, 297, 392, 782), the series swinging up to 17.5 m within one tide while the tiles' median point peaks at 1-7 m; 10 of them also overshoot in SFINCS (#110).
- [ ] **#12** Harness `status` (`hpc/harness.py:666`): each step's progress from the matching `gfm_hpc.py progress`
  monitor (needs a step -> pipeline/scenario mapping in the plan).
- [ ] **#13** Harness (`hpc/harness.py:521`): only TIMEOUT starts a step's `resume`; NODE_FAIL or PREEMPTED fail
  the step (`retry` resumes it). Should they resume too?
- [ ] **#101** Harness (`hpc/harness.py:416`): `apply_requests` sets a gate done at once, and the gate's dependants
  wait only on it (`full_rerun.yml`, `review_rp_test`), so marking a gate before the step it reviews has ended starts them
  early. Hold a gate's mark-done request until the gate's own `after` steps are done.
- [ ] **#103** Tile jobs read `sfincs_tiles/run_final_tile.sh` from the checkout on Hydrax's network home while they
  run: replacing it there (a `git pull` that changes it) ends every tile in progress at its next step, silently, with
  no done or failed marker (phase B: 30 runs). Run the tile body inside a function (bash parses it whole first) or
  have each job copy the script to node-local scratch; until then, pull a change to it only while no tile job runs.
- [ ] **#104** `check_calibration_progress.py` counts a tile whose script died mid-step (its `calibration_run.step` left
  behind) as running; compare it with its job's current tile from the job log and show it as stopped.
- [ ] **#110** SFINCS advection off (`advection = 0`, `theta` stays 1) in every SFINCS run, decided 2026-12-10
  (`docs/findings/sfincs_instability.md`: with advection on, 182 of the RP test's 1,500 runs overshoot their forcing).
  Built: config `sfincs.advection`, written into sfincs.inp by `sfincs_tiles/build_sfincs_tile.py` and a build key
  in `sfincs_tiles/tile_steps.py`, so every tile's build and SFINCS run go stale and adoption of advection-on runs
  stops. Do not pull it on Hydrax while sweep tile jobs run: tiles that build after the pull would mix both settings.
  Then: rerun the RP test's SFINCS runs and the sweep, and rescan the new runs with
  `studies/sfincs_instability/scan_overshoot.py`. Open: whether `build_elevation.py`'s `MAX_SEABED_SLOPE`, added
  against the same overshoot, is still needed; 839's 20 m forcing (8 cells left with advection off) waits for the
  #33 rebuild. Fallback if overshoot remains: mask spike cells before downscaling.
- [ ] **#109** Once the running sweep's 12 post shard jobs have run (they call both): delete `--shard` and the part
  files from `sfincs_tiles/compute_tile_drivers.py` (`_part_paths`, `_part_with_new_rows`, the parts in
  `read_drivers`) and `--shard` from `sfincs_tiles/compute_calibration_result.py:206`; no generated job uses them.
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
- [ ] **#96** `check_proj` (full_rerun.yml:38) runs in the harness's job wrapper (`hpc/harness.py:382`), which
  leaves out the site `job_env`: it passed with the submitting shell's `PROJ_DATA`, while every generated
  job unsets `PROJ_LIB PROJ_DATA GDAL_DATA` (config_hpc.example.yml:29). On the login node,
  `env -u PROJ_LIB -u PROJ_DATA -u GDAL_DATA python hpc/check_proj.py` checks the jobs' case. Separately, each
  pipeline process starts with two `PROJ: proj_create_from_database: Open of <env>/share/proj failed`
  lines (job and login logs since 2026-11-17); source unknown.
- [ ] **#18** Rebuild the storm-tide product (`run_preparation.py storm_tide_product`, HPC) for the dropped r cap: r rises at the 1,190 stations where 2.0 bound (987 power law, 203 IDW up to 3.7, mostly Ecuador-northern Chile), and for the +-72 h hydrograph window at every station (4,281 stations, Baltic/North Sea and Mediterranean, lose their +-120 h tails; the SFINCS forcing and volume caps follow); then regenerate the input_forcing_qa figures (S2 and fig12 captions no longer mention a cap).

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
- [ ] **#78** Tiles touch instead of overlapping and exchange water across the sides they share within a
  component (`tiles.hop_partners`). The builder makes 1,930 tiles at `coastal_buffer_km: 1` (cut to 37.5 M
  cells and merged under 30 M up to 45 M, from the coast inland; 1,825 hop 0, the solver's coastline with
  GEBCO-resolved gaps; 100 merged domains unreachable; scratch build) instead of 3,354, 61.4 instead of
  114.6 G native cells. Per hop, every tile event is first solved (hop 0 from the coast under the
  volume cap, hop >= 1 from its lower partners' final depths), then updated once from its same-hop partners'
  first solves where they stand more than `exchange_tolerance_m` (1 cm) above its own side (decided as D8:
  hop layers, one update each, no iteration, seeds carrying the partner's water level); the static flood
  and the lake/river entries cross the same sides, a channel with no other way to the sea starting on a
  same-hop partner's surface in two rounds (`compute_first_lake_river_surface` ->
  `compute_second_lake_river_surface` -> `compute_lake_river_surface`; the SFINCS calibration links the
  partners' second surfaces; Ganges test `studies/tile_exchange/run_surface_exchange_test.py`, Bangladesh at 3":
  of the lake/river water the one domain connects to the sea, 86 % without same-hop rounds, 98.9 % after one,
  99.7 % after two; flooded land changes by <= 0.35 km2, by the second round not at all). Snakemake:
  `solve_eikonal` -> `run_eikonal`
  (`solve_static_inundation` -> `run_static_inundation`); HPC: a solve wave and an update wave each for
  hops 0 and 1, both stages hop by hop in the one hop >= 2 job (update waves sized like solve waves:
  refit with #9 once `run_timings/update/` has data).
  Three-region test (`studies/tile_exchange/run_exchange_test.py`: Bangladesh, Mekong, Chao Phraya at 3",
  one set of inputs): one update leaves <= 114 of 45,263 km2 dry that iterating floods (Bangladesh RP1000
  + 1 m; 0.4 km2 after iterating; iterated tiles match the one-domain solve, CSI 1.000, levels within
  6 cm); the Chao Phraya tiles flood 0.5-0.8 km2 more than one domain at + 1 m, where one domain floods
  183-238 km2 more beside the Bangkok gauge's higher static level (#85). Open:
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

- [ ] **#112** The worst model-over-predicting tiles of the sweep (`eikonal_landcover_cap_fsf0.25`) flood marsh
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
  its update from same-hop 202 and 215 (`eikonal_runner.py:605-656`). The comparison is an emulator test of
  the whole hop-0 coastline, so they stay (0.1 % of the coastline, 0.5 % of the SFINCS core-hours); an isolated
  sliver tile tests its first solve, not production's neighbour-fed hinterland. Decide: report them as their own
  stratum (scores, worst-tile panels), or force both models along the shared sides from the neighbours' runs as
  production's update does; and whether the attenuation model needs a change. Open: why SFINCS floods more on tile 58 (Lake Maracaibo), forced at the same
  coast.

- [ ] **#89** Rescan the next calibration sweep's SFINCS runs for active cells > 0.5 m above their tile's boundary peak: the seabed floor and 1:50 slope (docs/findings/sfincs_calibration.md) were tested on 3 tiles; 373 of 1,500 tiles had such cells before. With advection off (#110) rescan with `studies/sfincs_instability/scan_overshoot.py --base-dir-name sfincs_comparison` (four stages, then `compare_scans.py`) and count the cliff-foot residue: in the local rerun advection off leaves over-limit cells only on 1117 (Tahiti), 7 cells at the head of two inlets under a 25-30 m cliff, up to 1.46 m, flood extent unchanged (docs/findings/sfincs_instability.md, "Microtidal runs"). Decide whether such cells need more than a mention.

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
  1. `wall_effect.py` over all 1,500 tiles and 1,306 overlaps of calibration_roughness_SFINCS (~5 h on 3 local
     workers; HPC better), outputs to `<data_root>/investigations/sfincs_domain_walls/`, then the summary: the share
     of tiles and of SFINCS flood a wall touches, the influence length (SFINCS minus eikonal near-far difference
     by distance), and whether wall masks move the selected fsf/rate (`selection_by_mask.csv`).
  2. `boundary_runs.py` on 3-5 tiles whose wet walls lie inside a neighbour's interior (1453 first, then 1452):
     which side condition reproduces the interior solve (~1 h per variant locally, 21 min on the HPC for 1453).
  3. Decide the new-grid calibration's treatment: (a) halo, SFINCS and the flood models on the tile plus H km of
     its partners' inputs (windows of one input set, as `studies/tile_exchange/run_exchange_test.py`), score
     the tile only, H from step 1; (b) open land walls with the condition step 2 picks; (c) bracket, a second
     (outflow) run only on tiles whose walls SFINCS wets, cells wet in one bracket only not scored, depth error
     to the interval; (d) score-side mask only, wall-reaching patches within d km dropped. A dry wall is exact
     (no water at the side, no retention), so a tile whose walls stay dry needs nothing.
  4. The RP test (#75) the same way: floods reach the sides more at RP500 (`edge_rp500_pct`), so unmasked RP
     shifts confound retention with the RP effect.
  5. The overlapping run as it stands: score each place by the tile where it lies farthest from a wall
     instead of 1 / n (`sfincs_tiles/sfincs_grid.py:90` `coverage_weight`); no reruns.
  Steps 1, 2 and 5 read calibration_roughness_SFINCS, which `hpc/plans/data_root_cleanup.yml:110` deletes.

- [ ] **#30** `docs/methods_02_flood_depth.md:78`: "optima are the same with and without the volume cap" comes from
  the six-ring cap's calibration runs; recheck after the sweep with the entry-cell cap.

- [ ] **#75** Does the RP100 calibration hold at other RPs? `hpc/plans/rp_test.yml` runs the return-period test
  (docs/hpc.md: `gfm_hpc sfincs rp-characteristics`, `rp-test`): 500 hop-0 tiles drawn from their
  characteristics (`rp_test_characteristics.py`, `rp_test_sample.py`), a calibration per scenario at RP10,
  RP100 and RP500 at SLR_0, each with its own levels and hydrographs (SFINCS, straight_line, eikonal_uniform,
  eikonal_landcover; no volume cap), all 500 in one pass of 50 four-core jobs after `reset_rp_test` empties the
  scenario folders (the draw's balanced phase A of 100 is not run separately); full_rerun.yml holds the SFINCS
  sweep at its `review_rp_test` gate for the test.
  An RP100 tile at SLR_0 takes the SFINCS calibration's run of the same tile where its stamps match
  (`adopt_sfincs_run.py`). Criterion fixed beforehand: per RP, the
  factor where the pooled area bias crosses 1 (500-tile resamples of the RP100 runs: land cover 0.30-0.35,
  uniform 0.096-0.113 m/km, 5-95 %), and the CSI lost at RP10 and RP500 with the RP100 factor; the argmax of
  CSI is too flat to compare (0.784 / 0.789 / 0.781 at 0.25 / 0.30 / 0.35). Pooled numbers carry the draw's
  design weights. Cost ~1.6 core-h per SFINCS run (median 26 min on 4 threads).
  Why the factor could move with RP: deeper water loses less level per km in SFINCS (factor falls); on flat
  land the storage outgrows what the hydrograph carries over the coast (factor rises); weir flow over sills;
  channels; the land cover of the band RP500 adds. Both first two act on flat tiles with opposite signs, so a
  pooled null can hide them.
  Open:
  - RP100 at SLR_1000, left out of `rp_test.yml` (a later `rp-test --slr-scenarios RP100_SLR_1000` adds it on the
    same tiles): SFINCS starts at the 2020 local MSL with its boundary hydrograph lifted to the SLR_1000 seed
    levels, and the eikonal takes production's two-component static level, which the SLR_0 runs do not (#94);
    SLR lifts the whole hydrograph, an RP only its surge part, so it separates depth from duration (#21 waits
    on it);
  - the tiles with known forcing problems (#33, #45, #83) as an `rp-test --exclude-tiles` list on the new grid;
  - the product's levels file holds no MHWS: the draw spreads over the RP10 hydrograph's range (tide plus
    surge) instead of the tidal regime;
  - decide: RP2.

- [ ] **#80** `sfincs_tiles/plot_worst_tiles_panel.py:97` `_mask_on_subgrid` repeats the nearest reprojection
  of mask.tif; use `subgrid_coast.native_mask_on_grid` as the calibration scoring does.
- [ ] **#90** `tests/tile_drivers_validation` (slow) `test_shard_reruns_keep_their_part_and_together_cover_every_scored_tile`
  fails at HEAD: `compute_tile_drivers.main()` loads the config for its return period and passes it to `_one`,
  which the test neither patches (FileNotFoundError 'c.yml') nor stubs with two arguments.
- [ ] **#91** `sfincs_tiles/adopt_sfincs_run.py` imports tile_steps' private `_settings`; make it public in
  `sfincs_tiles/tile_steps.py:312`.
- [ ] **#94** At SLR_0 the calibration's eikonal runs have no static level (`run_calibration_models.py:281`, applied
  away from SLR_0 only; methods_04a:71-73), while production with `slr_propagation: two_component` floods the
  land below MDT + 2020 offset at every SLR level, SLR_0 included (`eikonal_runner._static_stations`): the
  calibrated factor comes from runs that differ from production there; size the difference, decide before the
  sweep (the RP test runs SLR_0 only, #75). SFINCS starts its land dry and fills it during the event
  (`build_sfincs_tile.py:267`). Applying the static level at SLR_0 also needs the calibration's post-hoc volume
  cap to take the static-wet cells as sources, as production's in-solver cap does (src/flood_model.py:499-509);
  the capped variants refuse the static level now (`run_calibration_models.py:282`).

## Boundary forcing

- [ ] **#32** Open from the study's implementation plan: TC Gaussian width (fixed 8 h HWHM or scaled by the TC/ETC RP100 ratio); CHS chart datum -> CGVD2013 at Saint John and the source of N_CGG2013; QA of FES MHWS at basin heads (see the FES2022 heads item); not yet on disk: the Daigle 2020 PDF, the CAN-EWLAT bundle, UK CFB 2018.
- [ ] **#33** FES2022 at fjord and estuary heads (Cobequid Bay MHWS 14.5 m, Bahia Lomas 15.5-16.3 m, a Colorado-delta node 15.4 m; `studies/boundary_forcing/INPUT_ANALYSIS.md` §3, §8.1 test 6). The version rule now decides each coastline node's atlas on the node's own MHWS (`node_atlas`, `preparation/prepare_storm_tide_product.py`), where the nodes took their nearest station's atlas (FES2022 at every head, its station 14-50 km away) and the gauge correction did not reach them (`tide_factor` 1.00; only 13 % of nodes have a usable GESLA gauge within 25 km through water). At the RP test's bay heads it fires at 21-66 nodes per head: MHWS FES2022 -> FES2014 14.5 -> 7.2 m (Cobequid Bay), 15.6 -> 4.6 (southern Baffin Island), 10.3 -> 5.0 (Ungava Bay), 11.0 -> 3.8 (Penzhina Bay), 14.1 -> 3.5 (Incheon). Open: rebuild the product on Hydrax (`gfm_hpc product --skip-existing`: the stations' levels and the nodes again; the nodes' MHWS, cached, adds ~1.5-2.5 h on 16 cores the first time), then the boundary conditions and the tiles they force (eikonal seeds, SFINCS forcing, #11, #110). Not caught by any atlas: moderate errors (too high at Juneau, the Salish Sea, Port Phillip; too low in the upper St Lawrence), and heads where FES2014 may be low as well with no gauge to check it (Penzhina Bay, Incheon). The calibration sweep's SFINCS forcing swings more than 10 m above local MSL on 21 tiles (`docs/findings/sfincs_instability.md`, `high_forcing_tiles.csv`), 11 of them outside the RP test, including SE Alaska and northern BC fjords (542 Lynn Canal 15.8 m, 505, 509, 506), where the RP test had only 506; after the rebuild, check the version rule fires there too and rerun `studies/sfincs_instability/compare_scans.py`.
- [ ] **#34** FES version rule (`consistent_version_flag`, src/tide_prediction.py:259): apply the gauge veto to the rule itself, not only to its growth (wrong flag at the Saguenay mouth, id_coast_glob_11746); 41 flagged stations have no gauge within 150 km.
- [ ] **#35** GTSM's tide is 7-8 % too large (S2 +20 %, M2 +6 % vs GESLA): check the GTSM v3 validation (radiational S2, SAL) and the tide run's MSL epoch (data suggest 1986-2005 plus ~2.6 mm/yr); decide how the surge part is treated before replacing only the tide (H1).
- [ ] **#36** TC stations: STORM-forced GTSM (test 10) for the cyclone tail and TC hydrograph shapes (the product has none: donor-gauge / Gaussian shapes); COAST-RP_TC stays ~0.10 m low at RP100; rerun `studies/boundary_forcing/open_guesses.py tc_mask tc_scale` when test 10 replaces the TC part.
- [ ] **#37** Return periods above 250 y: flag RP250-1000 as extrapolated; extend `RPS` (`studies/boundary_forcing/surge_correction.py:54`) to 1000 and compare the convolution's GPD tail with COAST-RP's.
- [ ] **#38** Per-station 5-95 % band above RP100 (review decision 1): not built.
- [ ] **#39** Coastline nodes now get hydrographs (`storm_tide_product.node_hydrographs`): a station's method on the node's own tide, with the surge shape, negative surge and tide-at-peak share of MHWS IDW-blended from the node's stations; they follow the stations in the hydrograph file (int16 mm, ~5-7 GB), and the SFINCS coast forcing (`hydrograph_rows`) and the volume cap take the nearest point. At the Cobequid Bay head (node 107409, with #33) the RP100 hydrograph rides its own tide from -5.5 m to a 9.96 m peak, where today's SFINCS forcing stands at 16-19 m for six days. The nodes take their stations through water within 150 km (`storm_tide_product.water_neighbours`): across the Chignecto isthmus the Fundy heads had blended Northumberland Strait stations, +0.15-0.44 m at RP100 (Cobequid Bay head 9.96 -> 9.62 m, Cumberland Basin 8.26 -> 7.82 m, Hopewell Cape 9.86 -> 9.71 m). Open: rebuild the product on Hydrax (with #33; the nodes' stations through water ~30 min on 16 cores, cached); then score New Brunswick against GeoNB, whose Cumberland Basin and Petitcodiac CSI (0.007, 0.021) came from the earlier COAST-RP forcing capped near 4.8 m. The SFINCS coast forcing takes its shapes the same way (`build_coast_forcing.blended_shapes`, straight-line, within 55 km): the RP test's tile 116 forces the Cobequid Bay head with a Northumberland Strait station's tide (-0.7 to +2.4 m), the only one within reach, so its series ramps to ~17 m and stays near it for six days. The surge models a node blends (gauge ratio r, pooled GPD shape, cyclone mask) come by straight-line distance too.
- [ ] **#40** National design levels (WBI, CFB, Daigle 2020) in the level validation, if data are available.
- [ ] **#41** Along-water interpolation of station levels (`src/along_water.py`): the tide neighbours and the coastline nodes' stations use it; the eikonal seeds still interpolate stations and nodes in a straight line within their ocean component. With nodes ~3 km apart a seed's nearest points are local except across isthmuses a few km wide: score it with the leave-one-out test at headlands and estuary heads before wiring it into the seeds.
- [ ] **#42** Tide correction radius (`CORRECTION_KM` 25 km, src/tide_correction.py:34, also the through-water search limit): grow it? Needs a physical reason; on the production path the radius barely matters and 10 km is best for macrotidal coasts (docs/findings/storm_tide_product.md).
- [ ] **#43** The 29 extreme tide factors after kriging (< 0.5 or > 2; Khepupara 3.6 next to the gauge, Moulmein, Teknaf, Requa): check against official tidal datums (NOAA, CHS, BOM) and decide per site.
- [ ] **#44** Product hydrographs of 445 stations (RP100, north of 60 S) exceed their time-0 level by > 1 cm elsewhere in the window (max 0.86 m over all RPs), so `time_within_peak` and the common shape reference use an off-centre peak; check the high-water selection of `station_hydrographs` (src/storm_tide_product.py:632).
- [ ] **#45** South Bay forcing nodes: FES2022 M2 is 1.5-1.6 m south of 37.52 N (NOAA 0.92-0.95 m); the 25 km median factor reached 0.83-0.96 (Dumbarton needs 0.68): check the kriged factor there; 13,905 nodes with FES2022 > 1.5 x FES2014 have no gauge within 25 km.
- [ ] **#46** `studies/boundary_forcing/sill_experiment.py:183` and `surge_tail_check.py:65` read the 1979-2024 generator profiles (`generator_*` without the `_1950` tag); fig31 needs the rebuilt product's durations.
- [ ] **#47** `studies/boundary_forcing/INPUT_ANALYSIS.md` §8.4 (against COAST-RP, at the gauges) describes the 2026-11-07 build: refresh after the rebuild. Its open questions (§8): FES-tide recombination of COAST-RP, surge deficit, FES basin-head rule, TC hydrograph source; absolute MSL + MDT deferred.
- [ ] **#48** `studies/boundary_forcing/site_sets.py:41-52` defines its own `GRID`/`INK`/`MUTED`/`_style`/`_save`, duplicating `src/figure_style.py`; `msl_sensitivity.py:28` imports them.
- [ ] **#79** `preparation/prepare_boundary_conditions.py:279` names the base variable `SLR_ssp245_2100`
  whatever the SSP (no reader uses the name); name it after the SSP.
- [ ] **#85** Land subsidence is added to the water level (the SLR fingerprints are AR6 totals,
  `compute_slr_fingerprints`, preparation/prepare_boundary_conditions.py:218) instead of lowering the DEM.
  So the static level steps where a station takes a sinking tide gauge (Bangkok coast 3.07 m per m of global
  rise, 0.97 m at the neighbouring grid point), and the permanent water, which starts at that level, floods
  the land beside it. Lowering the DEM by the land motion (AR6 verticallandmotion or a subsidence map, to the
  year each SLR level stands for) would keep the sea level smooth. The fingerprints stay as they are for now.
  AR6 verticallandmotion (Kopp et al. 2014 background rate, + = sinking) is the same in every SSP and linear
  from 2005 (within 2 mm to 2300): only the year a level is reached depends on the SSP. The fingerprint
  scales it as if 1 m took 173 years; the pathways (SSP1-5, p17-p83) reach 0.5 m in 2073-2126, 1.0 m in
  2103-2137, 1.5 m in 2131-2144, 2.0 m not by 2150, so at 1 / 1.5 / 2 m the land motion is off by > 5 cm
  for 23 / 45 / 69 % of the population within 25 km of a station (WorldPop 2020; SSP5 median 2150: 91 years
  too many). Proposal: climate-only fingerprint (total - VLM; neighbour steps p99 2 cm per m, larger ones
  at |lat| > 55) plus the AR6 1-degree grid's VLM rate (AR6's own interpolation of the gauges, bilinear)
  times (year of the level - 2020), one year per level (2095 / 2125 / 2140 / 2150): > 5 cm off along the
  SSP medians for <= 6 % of that population to 2150 (SSP1 2150: 9 %), below AR6's own VLM uncertainty
  (17-83 % half range 11 cm in 2100, population median); per-SSP runs not needed. The grid rate changes
  < 3 cm across 30 km by 2125 for 95 % of that population, so it can stay in the water level; lowering the
  DEM matters only for a local subsidence map. The grid drops single-gauge rates (Bangkok 11.7 -> -0.4
  mm/yr, Osaka 5.2 -> -0.5; Manila 5.3, Houston 4.7, Stockholm -5.1 kept): Bangkok's subsidence needs a
  local product (Nicholls et al. 2021, Zenodo 4621313; Ohenhen et al. 2026, 40 deltas, 75 m InSAR; the
  model Aqueduct Floods used). Decided: the AR6 1-degree grid field. For SSP2 and SSP5, one year per level
  (2091 / 2125 / 2135 / 2150) is > 5 cm off for <= 4 % of that population along both medians to 2120
  and 4-7 % in 2150, <= 10 % on the p17-p83 bands. Level pairs on each SSP's median years (0.5 m: 2099 /
  2083; 1.0 m: 2168 / 2126) make the medians exact but the p83 bands worse (12 % in 2150), for 2-4 more
  levels per tile. Several land-motion years per level (SSP2/SSP5 p17-p83, horizon 2150; 1.5 m and 2.0 m
  are reached or bracketed only by the upper paths): 5 = the six paths' crossing years (SSP5 p50 and SSP2
  p83 cross within a year of each other) -> 126 solves per tile (x2.8, x4.2 untrimmed); 3 -> x2.0; 2 -> x1.6;
  interpolating between nodes at one level spans 7 / 12 / 24 cm of water level (coastal population p95)
  against 50 cm along the SLR axis, and the analysis has to change either way. Decided: production runs
  the climate-only fingerprint (year-agnostic), and the analysis adds land motion at each pathway's own year
  by reading every exposure pixel at its shifted level (per country and land-motion class). Rising land
  takes the local sea below 2020 for 8.0 M people (0.39 %) on some SSP2/SSP5 p17-p83 path by 2150 (6.65 M
  on the Swedish/Finnish/Baltic coast; up to ~1 m below, climate fingerprint ~1 there): decided, add
  SLR_-1000, and SLR_2500 for sinking land above 2.0 m (4.6 % of the population on SSP5 p83 in 2150);
  Bangkok inherits both (dry run 2078 jobs). Production side done (climate-only fingerprint, 7 levels);
  needs `run_preparation.py boundary_conditions` and the full rerun. Analysis side built (src/land_motion.py):
  each flooded cell takes its nearest station's AR6 grid rate / climate fingerprint, binned to 0.25 mm/yr;
  per country and class, exposure_*_growth_matrix_land_motion.csv; the *_ssp.csv files, the pathway and
  tipping-point CSVs, the extended pathways, the SLR-vs-population split and the Bangkok time series read
  each class at its shifted level. File 1, File 2 and the static files stay on the levels without land
  motion. Decided: the p17 / p83 outputs (tipping points, SLR-vs-population) add AR6's land-motion likely
  range (symmetric, linear in time; median coastal resident +-1.2 mm/yr) to the climate one in quadrature;
  *_ssp.csv and the Bangkok series stay on the median. The deltas take the station nearest each delta's
  centroid (land_motion_mm_per_yr in delta_flood_extent.csv; all 49 stay within 0-2.0 m on the medians to
  2150). Adaptation designs are levels on the same axis: land motion counts against them (methods_01).
  A resumed boundary_conditions run is refused over water levels from another AR6 component
  (slr_component.txt). Bangkok tile 1026, first solves at SLR_-1000 / 0 / 2500 (scratch run): RP100 wet
  cells 0.70 / 1.64 / 3.74 M, static 59 / 2,542 / 3.09 M, every cell monotonic in the level. The ember
  backgrounds and the
  tipping-point contour stay on the levels without land motion, their SLR axes labelled so; the pathway
  markers drawn on them carry it. Open: slr_interp axis (0-2000 mm) vs the modelled -1000-2500 mm; the
  population the end levels clamp (fingerprint < 0.1 next to the ice sheets: 0.5 M people) once the rerun
  is in.
- [ ] **#97** The stations' FES constants and MHWS (`prepare_storm_tide_product.py:169,177`, cache_dir
  `fes_constants.npz`, `fes_mhws.npz`) are reused whenever the files exist, while stations.csv is rebuilt on
  every forced build. A change to `stp.match_stations` would misalign them silently when the station count
  stays the same. Key them to the stations' lon/lat, as `coastline_node_constants` does for the nodes.
- [ ] **#143** Neighbouring coastline nodes got unrelated tide windows (product of 2026-12-11, RP100,
  514,820 node pairs <= 5 km): peaks smooth (|dpeak| median 2 mm), shapes not. Among the 82 % of pairs with
  the same atlas and MHWS within 1 cm, the peak-relative hydrograph differed by > 10 cm RMS within +-24 h in
  25 % of pairs, > 25 cm in 5 % (pointwise up to 6.8 m in mixed tides), because the closest high water in
  height is a draw among a median 117 within 1 cm of the target. The tide window now takes, of the high waters
  within `TIDE_WINDOW_TOLERANCE_M` (5 cm) of the target, the one nearest `TIDE_WINDOW_REFERENCE` (2011-02-13;
  `storm_tide_product`, `high_water_window`), at stations and nodes. On 3,227 nodes rebuilt with it (all
  RPs): peaks unchanged (<= 0.5 mm); near-identical-tide pairs > 10 cm 26 -> 2.2 %, > 25 cm 4.8 -> 0.5 %,
  volume above peak - 0.5 m p90 difference 20 -> 2.2 %; Dutch coast > 10 cm 89 -> 22 %; each node's own
  RP100 shape moves by 10 cm RMS (median, p90 32 cm); maxima off the centre by > 1 cm 1.5 -> 2.1 % (largest
  0.68 -> 0.28 m). Open: (a) rebuild the product's hydrographs on Hydrax, levels kept
  (`hpc/plans/storm_tide_hydrographs.yml`, `gfm_hpc product --hydrographs-only`), while no SFINCS or eikonal
  batch reads the product: the new file reruns the SFINCS coast forcing (stamped input) and every eikonal run
  whose volume cap reads it (with the RP test and the SFINCS sweep after it: `hpc/plans/hydrographs_rp_test_sweep.yml`); then re-measure §3.4 item 8 of docs/storm_tide_hydrographs.md (3.2 %, 2.0 cm). (b) Switches remain where
  neighbours' targets straddle the band edge (~10 % of pairs); in mixed tides a switch moves to another
  spring tide and jumps by decimetres (Oregon outer coast > 25 cm 22 -> 15 % of neighbours, p90 unchanged
  at 0.35 m). Fewer switches would need a date shared over a region (e.g. per station), not per point.
- [ ] **#144** Station hydrographs are not reproducible across machines (src/storm_tide_product.py:525,
  src/storm_tide_hydrograph.py:121): GTSM surges sit on a 1 mm grid, so the 13-h running mean (`np.convolve`,
  summation order CPU-dependent) ties exactly at the peak of 1-4 of a station's 75 annual maxima, and
  `_centred_events`' `nanargmax` centres the event on whichever hour the last bit favours. Rebuilt on Windows
  with the product's own window rule, 13 of 26 sampled product stations differ from the Hydrax build of
  2026-12-11 at RP2-RP20 (up to 4.3 cm, shape up to 0.08 of the peak); g * (1 +- 1e-15) flips them back
  and forth and reproduces the stored file exactly at 3 of 4 stations. Levels are unaffected. Fix (changes
  results where ties exist): make the argmax exact, e.g. the running mean as integer-mm sums over the count.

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

- [ ] **#65** The protection rule (`protection.rule: water_level`) breaches fully at the smallest exceedance
  of the design level (exposure 0 -> ff x population), and SLR uses up a standard fast where the storm-tide curve is flat: RP100 lies above RP1 by 0.41 m (station median of the
  storm-tide product, RP1 extrapolated from RP2 and RP5; 0.30 m weighted by the people within 10 km; 5-95 % of
  stations 0.10-1.02 m), RP1000 by 0.58 m (0.48 m). Freeboard or an overtopping volume would soften it; decide
  whether the binary breach stays as a stated assumption.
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

- [ ] **#154** `analysis/plot_adaptation_potential_map.py` and `analysis/plot_exposure_change_figure.py` are not `run_analysis` steps: registering them needs `analysis.*` switches in protected `config.yml`. Their coastlines (`src/coastline_maps.py`) come from Natural Earth 10m via cartopy (downloaded on first use), not the data catalog.
- [ ] **#155** `analysis/plot_adaptation_potential_map.py`: a country's whole coastline carries its value, so long, sparsely exposed coasts (Russian/Canadian Arctic, Greenland) dominate the eye; the Caspian shore counts as coast. Option: draw only coast segments next to exposed cells.
- [ ] **#156** 2020 baseline EAI (4.0 M/yr, `main_production__eikonal_landcover_best_per_tile`) is ~8x below DIVA-based estimates (31-34 M/yr); 2100 (57-133 M/yr) sits in the lower half of the published range. Unprotected EAI at SLR_0 with the pipeline's integration (`_trapezoid_eai`, `src/exposure_analysis.py:43`: RP2-1000 plus tail, nothing above p = 0.5) is 35.6 M/yr: FLOPROS removes 89 %, what a uniform RP25 standard would remove; the excluded sub-RP2 band is <= 31.8 M/yr. Open: (a) exact share of the 102.5 M RP100-floodplain population with a standard >= 100 (country bounds 6-48 % raw, 6-66 % as applied) needs flood totals per geogunit_107 (`compute_flood_totals.py` rerun); (b) `_snap_rp` (`analysis/compute_exposure_analysis.py:580`) rounds each standard up to the next modelled RP (median x1.34, 1,430 of 3,638 units >= x1.5): interpolate or state; (c) 1,857 units fall back to the riverine standard, 882 to default_rp 2; (d) IND/BGD: COAST-RP (probabilistic tide + surge, no wave setup) vs Kirezci et al. 2023 linear tide + surge with wave setup; (e) whether growth-factor maps (`plot_exposure_change_figure.py`) should depend on this denominator.
- [ ] **#74** `analysis/plot_extended_pathways.py:142` and `analysis/plot_timeseries.py:105,163` use `ax.set_title`;
  `sfincs_tiles/exposure_depth.py:107,135` (X4/X5) are 14 in wide, X5 has a title and no caption .txt.
  Restyle on request. `docs/figure_scripts/generate_fast_marching_example.py:90` `_map_axes` repeats
  `generate_flood_variant_examples.py:291` `_hide_axes_frame`.
- [ ] **#81** `sfincs_tiles/plot_depth_accuracy.py` (`depth_accuracy_by_run.png`): at six swept variants the
  column headers fill the 180 mm width, so the column gaps are uneven (0.3-0.6 in) and one more variant or a
  longer header collapses the axes again (guarded by
  `tests/calibration_depth_accuracy_validation/validate_depth_accuracy.py`); the friction-factor tick labels
  overlap in panels (d) and (f). Restyle on request.
- [ ] **#149** Hit/miss/false-alarm maps (`validation/plot_agreement_map.py`): the background (`:112`) draws open sea
  without DeltaDTM tiles as land (grey rectangles off England's North Sea and Channel coasts, mask nodata -> not water);
  wide multi-panel figures leave a large gap above the legend (`:257`, fixed `bottom=0.17`); hit vs false alarm is
  green vs red (protected `config.yml` `validation.plots.agreement_colors`), against the colour rule; figures are
  not 180 mm. Restyle on request.
- [ ] **#150** `docs/methods_04b_MapsValidation.md:177` says the Bay of Fundy head shows severe under-prediction; the
  production run (best-per-tile land-cover friction, RP100) under-predicts Cumberland Basin (HR 0.74, FAR 0.02) and
  is balanced at Petitcodiac (window 45.42-46.13 N: HR 0.70, FAR 0.27, EB 0.46; false alarms in the Memramcook
  dykelands, misses >3 m above the forcing at the head of the tidal river). Revise the caveat.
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
  (`src/validation.py:292`); for New Brunswick (`score_beyond_border`) benchmark-flooded cells beyond it stay in
  scope, but model flooding beyond it is never scored, along a staircase (Missaguash marsh, New Brunswick - Nova Scotia, ~64.27-64.22 W). A vector province
  boundary would follow the border.
- [ ] **#157** Separate the causes of false alarms (attenuation too weak / forcing too high / protection missing),
  which `validation/diagnose_disagreement.py` leaves as one class, with data beyond model and benchmark extent:
  (a) England and Wales: the benchmarks' own design sea levels (EA coastal design sea levels, also used by
  `preparation/build_wales_fine_tiles.py:44`) against our forcing, and their DEM (EA/NRW LiDAR) elevation at the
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
  the SF Bay captions state EPSG:4326 (validation/plot_sf_bay.py:100) for the local run's EPSG:26910 maps.
- [ ] **#161** `sf_bay_local_input` (USGS DEM + global levels) stops at the datum check (DEM bridged to GOCO06s, levels in
  XGM2019e; #52); its partial preprocess outputs sit under `case_studies/san_francisco_bay/alameda/local_input/model_outputs/0`.
  `sf_bay_local_cosmos` (DEM and CoSMoS levels both NAVD88) is the run scored.
- [ ] **#162** `hpc/plans/sf_bay_local.yml` describes the 54-tile Alameda run, while `sf_bay_local_cosmos` now covers
  the whole bay (`build_sf_bay_fine_tiles.py --region bay`) and the plan builds no tiling. Align it with
  `hpc/plans/local_wales_sf_bay.yml` (production model) or drop it.

## Not planned

- [ ] **#107** Harness `release` (`hpc/harness.py:464`) counts every submitted job against the budget, also one
  waiting on others: a sweep's post jobs (afterany on all its tile jobs) stay QUEUED until tile jobs end, though
  they can never run alongside them. Kept: they lose no time.
- [ ] **#76** Flood fraction in the merge pass and one merge process per chunk: would save ~35 core-hours of process
  start-up and one read per chunk (~10 minutes on the 200-core budget), but needs the exposure grid before
  the merge and restructures the postprocess DAG.
- [ ] **#83** The IJsselmeer and Markermeer are ocean-coded (mask code 1) and 8-connected to the Wadden Sea
  and the North Sea in the production masks (tiles 1270 and 1272), so the eikonal seeds and SFINCS forces
  them with North Sea storm tides behind the Afsluitdijk (docs/findings/sfincs_coast_boundary.md, stage 0).
  Other dammed water bodies coded as sea are likely. A fix would recode them as lake (a list, or a rule for
  sea cut off by a dam).
- [ ] **#86** Snow and ice south of the grid's 67 N limit: DeltaDTM's error there is 12.9 m (MAE; bias +12.2 m,
  terrain too high) against at most 1.2 m on other land cover (Pronk et al. 2024, Table 9), and the friction
  table gives LC100's snow-and-ice class (70) the lowest Manning's n, 0.010. Glaciers reach the coast in
  southern Greenland, Iceland, southern Alaska and Patagonia. A fix would make it non-floodable in the tile
  inputs (LC100 is already read per tile for the friction, src/rasters.py).
- [ ] **#88** Lake/river entries cross sides only (`rasters.read_lake_river_entry`, src/rasters.py:817), while the
  channels inside a tile are 8-connected (src/lake_river_surface.py:152): a channel one cell wide that steps
  diagonally across a tile side or corner keeps the bank surface beyond it. Also taking the ring cells
  diagonal to an outermost lake/river cell would close this; how often it happens is not measured.

## Git history rewrite

- [ ] **#77** History holds ~1.2 GB of untracked old files (209 MB packed): `sfincs_tiles/*.npy`, `batch_logs/`, `batch_logs_simulate_regions/`, `run_timings.csv`, `run_postprocess.log`, `preparation/logs/`, `adaptation_validation_output/`, `tests/*/output/`, `tests/*/plots/`.
  After the HPC reruns (a re-clone replaces the checkout their jobs run from), with no unpushed work in any clone: `git filter-repo --invert-paths` with those paths on a fresh `git clone --mirror`, check `git count-objects -vH`, `git push --force --mirror`, re-clone (copy `config_local.yml`, `*_materialized.yml`, `.cleanup_baseline/`). Hashes cited in docs/findings change (`.git/filter-repo/commit-map`).
- [ ] **#147** `tests/tile_drivers_validation/validate_tile_drivers.py::test_shard_reruns_keep_their_part_and_together_cover_every_scored_tile` fails at HEAD (6b28fcb), under `pytest -m ""` (deselected by default).
- [ ] **#148** SFINCS comparison tile 148 (lon -91.75, lat 17.72): SFINCS floods 0 km2, PB floods 2,627 km2 (LAB nothing). Check whether SFINCS forcing reaches the tile or the bathtub floods disconnected lowland; it sets PB pooled CSI of the < 0.1 km2 group in `extent_csi` (0.00 with it, 0.27 without), global PB pooled unaffected (0.422 / 0.423).
