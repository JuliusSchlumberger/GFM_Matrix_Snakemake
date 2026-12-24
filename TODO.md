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


## Before and around the HPC rerun

- [ ] **#10** All-England local scoring (`rescore_floodzone3_local.py`, `rescore_1km_fp_buffer_local.py`): one process
  looping 8,192 px blocks. Wales (180 blocks, 12,300 km2 of tiles) took 48 min for FZ3 at RP100+RP250; England
  has 1,476 blocks and 94,500 km2 (x8), so ~6.5 h for FZ3. Add the 1 km buffer scorer's time from job 316234.
- [ ] **#11** Bay-head forcing: on the rebuilt product the Cobequid Bay head (tile 116) peaks at 12.3 m RP100 and Frobisher Bay (839) at 10.9 m; 84 coastline nodes still have RP10 > 10 m (116: 25, 839: 43). Recheck the bay heads' SFINCS forcing and depths in the new RP test and sweep (`docs/findings/sfincs_coast_boundary.md`, stage 1; #33).
- [ ] **#96** Check after the next pull: a job's log has no `PROJ: proj_create_from_database: Open of <env>/share/proj
  failed` lines (`src/hpc_common.py` ENV_DATA_LINES give each interpreter its env's PROJ_DATA and GDAL_DATA).

## Flood model and solver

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
- [ ] **#163** Suisun Marsh (SF Bay tile 137) stays dry in production at RP100 SLR_0 (RP1000: 37 % wet), ~23 km2 CoSMoS
  flood: the static level (0.24 m) sits just below the monotone lake/river surface of Suisun Bay (0.27-0.5 m,
  `src/lake_river_surface.py:48`), so the static zone stops at the bay; at 0.3 m 99.5 % of the marsh connects, and
  SLR_500 floods all of it. Holding low-bank water at the local MSL (tried, not kept) floods 0.1 of the 23 km2:
  the RP100 storm tide attenuates across ~30 km of river/lake-coded estuary at the water rate (1.84 m at
  Carquinez, 0.29 m by -122.0); no station, node or gauge lies east of -122.27.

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

- [ ] **#89** SFINCS overshoot with advection off: the sweep's rescan leaves 18 of 1,591 runs flagged, none above 0.6 % of its flood (docs/findings/sfincs_instability.md, "Advection-off sweep"). Open: whether `MAX_SEABED_SLOPE` (sfincs_tiles/build_elevation.py:39) is still needed (a sweep subset without it); single-cell boundary spikes on the 10-13 m swing tiles (779 8.8 m, 844, 784, 296) only mentioned.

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
  4. The RP test (`sfincs_rp_test`) the same way: floods reach the sides more at RP500 (`edge_rp500_pct`), so unmasked RP
     shifts confound retention with the RP effect.




## Boundary forcing

- [ ] **#33** FES2022 at fjord and estuary heads: the version rule decides each coastline node's atlas on its own MHWS (`node_atlas`, preparation/prepare_storm_tide_product.py:275). On the rebuilt product it fires at the SE Alaska and BC fjords (FES2022 / FES2014 nodes: 542 Lynn Canal 599 / 297, 505 647 / 101, 506 896 / 15, 509 956 / 44; RP100 maxima 5.5-6.7 m, none above 10 m at RP10). Open: heads not caught by any atlas: moderate errors (Juneau, the Salish Sea, Port Phillip too high; the upper St Lawrence too low), and heads where FES2014 may be low as well with no gauge to check it (Penzhina Bay, Incheon).
- [ ] **#42** Tide correction radius (`CORRECTION_KM` 25 km, src/tide_correction.py:39, also the through-water search limit): grow it? Needs a physical reason; on the production path the radius barely matters and 10 km is best for macrotidal coasts (docs/findings/storm_tide_product.md).
- [ ] **#43** The 29 extreme tide factors after kriging (< 0.5 or > 2; Khepupara 3.6 next to the gauge, Moulmein, Teknaf, Requa): check against official tidal datums (NOAA, CHS, BOM) and decide per site.
- [ ] **#44** Product hydrographs whose maximum lies off time 0 by > 1 cm (445 stations at RP100 north of 60 S on the 2026-11 build; recount on the rebuilt product): `time_within_peak` and the common shape reference then use an off-centre peak; check the high-water selection of `station_hydrographs` (src/storm_tide_product.py:684).
- [ ] **#45** South Bay forcing nodes: FES2022 M2 is 1.5-1.6 m south of 37.52 N (NOAA 0.92-0.95 m); the 25 km median factor reached 0.83-0.96 (Dumbarton needs 0.68): check the kriged factor there; 13,905 nodes with FES2022 > 1.5 x FES2014 have no gauge within 25 km.
- [ ] **#46** `studies/boundary_forcing/sill_experiment.py:183` and `surge_tail_check.py:64` read the 1979-2024 generator profiles (`generator_*` without the `_1950` tag); regenerate fig31 from the rebuilt product's durations.
- [ ] **#47** `studies/boundary_forcing/INPUT_ANALYSIS.md` §8.4 (against COAST-RP, at the gauges) describes the 2026-11-07 build: refresh after the rebuild. Its open questions (§8): FES-tide recombination of COAST-RP, surge deficit, FES basin-head rule, TC hydrograph source; absolute MSL + MDT deferred.
- [ ] **#143** Tide windows of neighbouring coastline nodes: the window rule (`TIDE_WINDOW_REFERENCE`, `high_water_window`) is in the rebuilt product. Open: re-measure §3.4 item 8 of docs/storm_tide_hydrographs.md:190 (3.2 %, 2.0 cm) on it. Switches remain where neighbours' targets straddle the band edge (~10 % of pairs); in mixed tides a switch moves to another spring tide and jumps by decimetres (Oregon outer coast > 25 cm 22 -> 15 % of neighbours, p90 unchanged at 0.35 m). Fewer switches would need a date shared over a region (e.g. per station), not per point.
- [ ] **#144** Station hydrographs are not reproducible across machines (src/storm_tide_product.py:525,
  src/storm_tide_hydrograph.py:121): GTSM surges sit on a 1 mm grid, so the 13-h running mean (`np.convolve`,
  summation order CPU-dependent) ties exactly at the peak of 1-4 of a station's 75 annual maxima, and
  `_centred_events`' `nanargmax` centres the event on whichever hour the last bit favours. Rebuilt on Windows
  with the product's own window rule, 13 of 26 sampled product stations differ from the Hydrax build of
  2026-12-11 at RP2-RP20 (up to 4.3 cm, shape up to 0.08 of the peak); g * (1 +- 1e-15) flips them back
  and forth and reproduces the stored file exactly at 3 of 4 stations. Levels are unaffected. Fix (changes
  results where ties exist): make the argmax exact, e.g. the running mean as integer-mm sums over the count.
- [ ] **#169** Wave setup (built, `src/wave_setup.py`, `stp.WAVE_SETUP` on): all 6,073 ERA5 wave cells are downloaded; the 1,493 stations with no wave cell within the download's 100 km snap get no setup. Exposure e = Σ over 10° directions of the Hs-weighted share of tail storms from that direction (ERA5 mwd) × min(fetch / 50 km, 1) on that ray (fetch 50 km as Collings et al. 2024). Open: check the setup against data that see it (CoSMoS, the EA zones), not harbour gauges.
- [ ] **#186** After the product rebuild, rerun `open_guesses.py long_record` (studies/boundary_forcing/open_guesses.py:325; its 1979-2024 shapes now pool over sea within 400 km as production) and then `boundary_uncertainty.py`, whose `record` component reads it; the long_record output on `<data_root>` pairs a 300 km great-circle product with great-circle pools.
- [ ] **#179** RFA v2 datum (`studies/coastal_rfa/rfa_data.py` `PRIMARY`): as published its EGM08 levels lie
  ~0.45 m above single-site gauge levels at every RP; with `mdt_convention_shift` added the bias is < 0.1 m
  outside cyclone areas. Confirm with the authors whether their MDT kept the T/P level surface and mean tide.
  Ask also why 0.4 % of curves fall with RP (only from RP50 up, 95 % GTSM regions, 86 of 6704 1° regions, up to
  3.9 m; likely the per-RP RBF blending of regional curves). The `coastal_rfa` source continues a falling tail
  with the RP-to-RP growth of the nearest rising curve of the same setup class and record type within 100 km
  (`src/coastal_rfa.py` `repair_falling_tails`); `smoothed_levels.py` still uses the running maximum.
- [ ] **#181** RFA v2 setup-class switches step by 0.6 m (median, RP100) between points 1 km apart; seeding
  SFINCS and the eikonal solver needs them smoothed: straight-line Gaussian, sigma 2 km (decided). Any 2 km kernel,
  straight-line or along-coast, lifts sheltered points by ~0.1 m (+0.23 m at TC gauges without setup): 69 % of sheltered stations have an
  exposed RFA point within 3 km (`studies/coastal_rfa/smoothed_levels.py`, tables/smoothed_*.csv, fig07).
  Ask the authors for both RFA runs (with and without setup) at every point, to blend by a continuous exposure
  as production does (`wave_setup.exposure`) instead of smoothing a binary class.
- [ ] **#187** Adopting RFA v2 drops RP25 and RP250 (not in the dataset; decided, no interpolation): change the
  return-period lists in config.yml and check every scenario that names them, on go-ahead.
- [ ] **#192** RFA v2 as published has implausible tails in the northern Gulf of Mexico: GESLA-region curves at
  Atchafalaya Bay reach ~11 m at RP100 and ~44 m at RP1000 (production RP100 2.3 m); 2963 RFA points exceed 25 m
  at RP1000, most of those above 15 m in the Louisiana/Mississippi delta. On our points: 41 beyond the hydrograph
  file's int16 range (so the `rfa` step of `hpc/plans/boundary_forcing_rfa.yml` failed), 1216 with RP1000 > 15 m.
  Not from the falling-tail repair. For now the coastal_rfa source keeps them as published (its hydrograph file
  takes the finest int16 step that holds them, `storm_tide_product.hydrograph_scale_m`: 2 mm); open which
  dataset to use and how to compensate (ask the authors; likely river stage in delta gauges).
- [ ] **#188** Coastline nodes without an RFA v2 point within 6 km (small islands, atolls, reefs; fig08a): no tile
  loses its forcing (the one tile whose search box has no RFA level is hop 2, forced by its neighbours); 691 nodes
  take the inverse-distance fallback within 25 km (33,600 people within 5 km), 62 beyond 25 km get none (2 people);
  271 offshore COAST-RP stations (wind farms, platforms) also get none. Proposed: keep the fallback, leave the rest.
- [ ] **#193** Wave setup overshoots the gauges and was never scored: `GaugeCheck` rebuilds without it (no
  `wave_row`, studies/boundary_forcing/level_product_gauges.py:113-117), so the recorded RP100 MAE 0.212 m is the
  no-setup product. With production's setup (src/storm_tide_product.py:24) at 614 gauges, r left out: RP100
  median / MAE +0.170 / 0.336 m against -0.000 / 0.207 m without; +0.15 m even at sheltered gauges (station
  exposure 0.20), +0.31 m at open non-TC ones. Setup adds a median 0.13 m (p90 0.64 m) at RP100. Not through r:
  r from sheltered gauges only differs by 0.02 and scores the same. r = 1 with setup scores better (0.298 m) only
  by cancelling. Open: whether gauges (harbours) can judge setup at all, and which reference can.
- [ ] **#194** Rebuild the product with `stp.SURGE_RATIO = False` (src/storm_tide_product.py:107; `hpc/gfm_hpc.py
  product --submit`, the TC shift refits with r = 1), then rescore it at the gauges with setup and replace the
  return-level table of docs/storm_tide_hydrographs.md:418 (scored with r on, no setup). `GaugeCheck`
  (studies/boundary_forcing/level_product_gauges.py:113) still rebuilds with r and without setup: make it follow
  production's switches.

## Local-input validation

- [ ] **#49** The EA and NRW flood zones ignore defences (docs/methods_04b_MapsValidation.md:204; docs/findings/local_input_validation.md:165,181), the 1-2 m DEMs resolve them: decide the comparison (EA Risk of Flooding from Rivers and Sea, which accounts for defences, or a run with defences removed from the DEM); a spot check at 2-3 defended sites (Canvey Island, an Essex or Lincolnshire wall) would confirm.
- [ ] **#50** England's FAR is ~0.30-0.32 with local and with global input: unexplained (docs/findings/local_input_validation.md).
- [ ] **#51** DEM resolution vs calibration: the 1 m Severn sample (factor 0.25) and the 2 m all-Wales run differ in both; compare against `hpc/plans/local_wales_sf_bay.yml`'s Wales run (2 m, production's per-tile factors), rerun the 1 m Severn and Menai samples under the current config, and score menai_strait (`wales_local_input.yml` scores `--region wales` only). Tile 294's RP100 -> RP250 jump (HR 0.034 -> 0.734) is unexplained.
- [ ] **#52** Hybrid datum bridges (`odn_osgm15`, `navd88_geoid18`) lead to GOCO06s' absolute geoid from `compute_single_geoid_grid` (src/vertical_datum.py:42), off by +0.44 m (U0), geocentric latitude and Taylor order 2 (docs/findings/vertical_reference.md); option: bridge to EGM2008 + the XGM2019e offset. Needed for `sf_bay_local_input.yml` (USGS DEM + global levels; stops at the datum check, partial preprocess outputs under `case_studies/san_francisco_bay/alameda/local_input/model_outputs/0`) and any Scotland local case.
- [ ] **#53** England and Wales local static level: MDT + 2020 offset in an ODN frame (`convert_conventions: false`, `england_local_input.yml:29`, `wales_local_input.yml:26`); if these scenarios overestimate systematically, check it first; `boundary_conditions.static_level_m` (`static_level_inputs`, src/boundaries.py:342) can set a local MSL.
- [ ] **#54** SF Bay local (`sf_bay_local_cosmos.yml`, whole bay, 19 tiles, job 316235): CSI 0.534 on the model grid (HR 0.83, FAR 0.40, bias 1.38) and 0.515 at 2 m, against production's 0.340 / 0.307 (`case_studies/san_francisco_bay/bay/local_input__cosmos__eikonal_landcover_best_per_tile/validation/USA/`). Scored on the HPC with the pixel-count code; the rescore with the current `validate_sf_bay.py` (km2-weighted, "HR" column; CSI 0.534 / 0.515 unchanged at 3 decimals) is in `.cleanup_baseline/sfbay_local_rescore/out/`: copy it over the run's `validation/USA/` or rescore there after the pull. Open: the remaining overprediction (FAR 0.40; untested: levees, DEM resolution 2 m in CoSMoS vs 10 m here). `hpc/plans/sf_bay_local.yml` still describes the 54-tile Alameda run and builds no tiling: align it with `local_wales_sf_bay.yml` or drop it.
- [ ] **#55** Scotland and New Brunswick local input: paused, no local source distinct from the global levels; resume or drop (`scotland_local_input.yml` rests on the EA-levels approach). New Brunswick's `[ASSERTED]` catalog entry (`data_catalog_local_input.yml:194-221`: path, CGVD2013, licence, version) has no extraction script yet.
- [ ] **#56** `ea_coastal_design_sea_levels` (`data_catalog_local_input.yml:76-78`): the "Copyright Associated British Ports 2010-2014" constraint may restrict redistribution of derived outputs; check.
- [ ] **#57** Bathtub upper bound (decided, not built into the plans): score `bathtub_connected` next to the eikonal in every local-input area (`hpc/plans/local_validation.yml:26` runs only eikonal variants); so far only as a diagnostic (Wales). Thresholds stay as they are (user): scoring at `validation.primary_threshold_m` 0.01 m, exposure at `exposure.exceedance_threshold_m` 0.10 m.
- [ ] **#58** CRS audit: about 20 lower-risk places still assume lon/lat or a matching CRS; not listed.
- [ ] **#59** `preparation/build_england_fine_tiles.py:91` reads `England/new_inputs/lidar_dem/`, which is no longer on the data root (the DTM is the catalog's `england_lidar_dem`, `lidar_dem_2m/`); reading it through the catalog needs England's config, but `--production-tile-id` (the one-off Isles of Scilly test) reads production's grid from the same config: drop that mode? Needs the user.
- [ ] **#61** `snakemake_workflow/config/data_catalog_local_input.yml:35,109,156,187` (protected): `pixel_size_m` is
  unread (extract_dem sizes the gap fill from the raster); drop it and the lookup note at :34, or keep it.
- [ ] **#164** SF Bay false alarms in both global and local input (south-east, Alviso/Coyote Creek, ~13 km2 in
  576-600 km E, 4138-4166 km N, EPSG:26910): ground ~1.5 m connects at 2.2 m on the USGS 10 m DEM, below the
  ~3.0 m forcing; CoSMoS keeps it dry, 35 % as low-lying disconnected. Suspected: levees under-resolved at
  10-30 m. Unverified: which terrain CoSMoS v2.1 used (rasters posted at 2 m; ScienceBase metadata not read). Its
  implied ground (water elevation - depth) in that box hardly correlates with the USGS 10 m DEM (r 0.03-0.10,
  difference p10/p90 -1.4/+1.9 m), which also bears on the depth RMSE/MAE.

## Exposure and adaptation

- [ ] **#65** Decided: the breach stays binary per 30 m pixel (exposed once its event depth exceeds the design
  depth); state it as an assumption in the methods. Background: SLR uses up a standard fast where the storm-tide curve is flat: RP100 lies above RP1 by 0.41 m (station median of the
  storm-tide product, RP1 extrapolated from RP2 and RP5; 0.30 m weighted by the people within 10 km; 5-95 % of
  stations 0.10-1.02 m), RP1000 by 0.58 m (0.48 m). Freeboard or an overtopping volume would soften it.
- [ ] **#190** `<run_root>/merged_results/chunks/flood_fraction/` on `<data_root>` is orphaned by the 30 m exposure rules: delete it with a harness step after the postprocess rerun has written `chunks/exposure_fractions/`, `chunks/design/` and `chunks/land/`.
- [ ] **#191** `sfincs_tiles/exposure_depth_pass.py:8` docstring names `rasters.average_pool_to_grid`, which no longer exists; reword when sfincs_tiles/ is free (no HPC batch running).
- [ ] **#68** Deltas (`deltas_ssp126.yml`, `deltas_ssp245.yml`) simulate RP100 only but compute exposure: their EAI is
  the trapezoid from the static flood (p = 1) to RP100, about half the RP100 exposure (before the p = 1
  anchor: the tail alone, 1 %). Neither is an annual figure: drop exposure for the deltas, give them more
  return periods, or keep it with a caveat. Needs the user.

## Docs

- [ ] **#69** `docs/methods_04a_SFINCSvalidation.md:26,50` give per-tile statistics of the 1,500-tile run (boundary cells, nearest-shape share, hydrograph windows); recount them on `sfincs_comparison`'s 1,591 tiles, and fix the tile count at :30.
- [ ] **#70** `snakemake_workflow/config/data_catalog_validation.yml` (protected) says "Defences and wave run-up treatment not reviewed" for every benchmark; the publisher facts are in `docs/methods_04b_MapsValidation.md:204`. Update `known_caveats` on approval.
- [ ] **#165** 1 km false-alarm buffer: `docs/methods_04b_MapsValidation.md:63` calls the strict CSI the result and the buffered one comparison-only; `docs/findings/local_input_validation.md:65` calls the buffer the project standard. Decide which, then align both.
- [ ] **#174** `docs/findings/storm_tide_product.md:237-247` says the SLR fingerprint keeps AR6 vertical land motion ("Both stay: VLM scales with the fingerprint"); production builds it without (`SLR_COMPONENT`, preparation/prepare_boundary_conditions.py:53; climate-only fingerprint in production, AR6 VLM grid added in the analysis, `src/land_motion.py`): mark it as superseded by that decision or move it.
- [ ] **#166** `validation/run_validation.py` scores GBR at RP100 twice (`validate_country.py`, then `run_multi_rp_summary.py`); let the multi-RP step reuse the RP100 metrics if the local run time matters.
- [ ] **#167** `analysis/plot_protection_failure_map.py` (countries where 2020 FLOPROS defences fail by 2100 per SSP, p50): Failure = 2100 defended EAI >= 2020 undefended EAI (both 2020 population). `flood_totals/` has no static flood, so the script sums the undefended static flood at SLR_0 from the chunk rasters (~14 min, cached in the out dir); adding it to `compute_flood_totals.py` (RP1 rows) would remove that and give the 2020 undefended baseline of #156 directly.
- [ ] **#168** Continent pathways (`compute_custom_pathways.py`, `compute_adaptation_pathways.py`, `compute_tipping_points_summary.py`: `--continent-eai-threshold` default 5,000,000, not in config) use one absolute threshold for every continent. Under the water-level protection rule (`protection.rule`, since 6b28fcb) baseline EAI in 2100 (SSP2, p50) is Asia 62 M, Africa 18 M, North America 2.6 M, South America 1.8 M, Europe 1.8 M, Oceania 0.55 M, so Europe, the Americas and Oceania show "no adaptation needed by 2150". Decide: per-continent or relative thresholds (e.g. a multiple of 2020 EAI), and move the value to `visualization.tipping_points`.

## Figures

- [ ] **#167** Production validation figures without the deliverable trimmings: `diagnose_disagreement.py` and `compare_local_inputs.py` maps (`<figures_root>/<run>/validation/causes/`, `local_inputs/`, 22 PNGs) and `plot_agreement_map.py`'s `tile_coverage_*.png` have no caption `.txt`, no PDF and carry titles; none of the validation maps writes a PDF. Restyle through `src/figure_style` if they go into the paper.
- [ ] **#71** Maps draw land their own way, not with `add_land` (`src/figure_style.py:247`, DeltaDTM land): cartopy Natural Earth `LAND` (`sfincs_tiles/plot_validation_results.py:110`, `case_studies/global_deltas/plot_delta_flood_map.py:64`, `studies/boundary_forcing/plot_gauge_validation.py:204`), a mask raster (`validation/plot_agreement_map.py:129`). Switching changes the land source, so it is a restyle: decide per figure. `preparation/plot_domain_maps.py:33` defines its own `LAND_COLOR` (#d8d8d4 vs #cfcfcf).
- [ ] **#72** Measure colours: `plot_timeseries.py` and `plot_extended_pathways.py` read `visualization.measure_colors` (protected `config.yml:616`), the same values as `MEASURE_COLORS` (`src/figure_style.py:76`, no code user); `MEASURE_PAIR_COLORS` (`:87`, `plot_custom_pathways.py`) gives one measure two hues ("avoid" green in one, blue in the other). Define them once in the style module, then merge the hues or accept two measure-colour identities for two figure families.
- [ ] **#73** `analysis/plot_custom_pathways.py` (a `run_analysis` step) deviates from the figure rules: 6.8 in per panel column (`:169,215`; ~476 mm for three countries, not 180 mm), a rotated bold SSP row label (`:230-231`). Restyle only on request.

- [ ] **#154** The coastline figures (`plot_exposure_change_figure.py`, `plot_adaptation_potential_map.py`, `plot_protection_failure_map.py`; `analysis.plot_*` switches, off in the case-study overlays) take their coastlines from Natural Earth 10m via cartopy, not the data catalog: the first run downloads them unless `country_coastlines_ne10m_simplified.gpkg` is already in the figures dir (it is for main_production).
- [ ] **#155** `analysis/plot_adaptation_potential_map.py`: a country's whole coastline carries its value, so long, sparsely exposed coasts (Russian/Canadian Arctic, Greenland) dominate the eye; the Caspian shore counts as coast. Option: draw only coast segments next to exposed cells.
- [ ] **#156** (Numbers from before the p = 1 static anchor of the EAI integral; recheck on the production run's figures.) 2020 baseline EAI (4.0 M/yr, `main_production__eikonal_landcover_best_per_tile`) is ~8x below DIVA-based estimates (31-34 M/yr); 2100 (57-133 M/yr) sits in the lower half of the published range. Unprotected EAI at SLR_0 with the pipeline's integration (`_trapezoid_eai`, `src/exposure_analysis.py:43`: RP2-1000 plus tail, nothing above p = 0.5) is 35.6 M/yr: FLOPROS removes 89 %, what a uniform RP25 standard would remove; the excluded sub-RP2 band is <= 31.8 M/yr. Open: (a) exact share of the 102.5 M RP100-floodplain population with a standard >= 100 (country bounds 6-48 % raw, 6-66 % as applied) needs flood totals per geogunit_107 (`compute_flood_totals.py` rerun); (b) `_snap_rp` (`analysis/compute_exposure_analysis.py:580`) rounds each standard up to the next modelled RP (median x1.34, 1,430 of 3,638 units >= x1.5): interpolate or state; (c) 1,857 units fall back to the riverine standard, 882 to default_rp 2; (d) IND/BGD: COAST-RP (probabilistic tide + surge, no wave setup) vs Kirezci et al. 2023 linear tide + surge with wave setup; (e) whether growth-factor maps (`plot_exposure_change_figure.py`) should depend on this denominator. Recomputed from p = 1 (static anchor, as the 4.04 M): undefended EAI at SLR_0 is 51.5 M/yr with the defended static flood (0) and 53.4 M/yr with the undefended one (7.6 M people, summed from the chunk rasters); FLOPROS removes 92 %, not 89 %; the 35.6 M and 31.8 M above leave the p 0.5-1 band out.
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
  A ready rule (Collings et al. 2026, Suppl. S1): rivers within 500 km of the ocean kept where an erode/dilate at
  30 m width leaves them connected to it; lakes kept where the GOAS ocean mask covers them (lagoons).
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
  First pass (`validation/compare_local_inputs.py`, `<run_root>/validation/local_inputs/` of production): Welsh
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

## Not planned

- [ ] **#107** Harness `release` (`hpc/harness.py:462`) counts every submitted job against the budget, also one waiting on others: a sweep's post jobs (afterany on all its tile jobs) stay QUEUED until tile jobs end, though they can never run alongside them. Kept: they lose no time.
- [ ] **#76** Exposure fractions in the merge pass and one merge process per chunk: would save ~35 core-hours of process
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
