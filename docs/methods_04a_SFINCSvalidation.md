# SFINCS calibration and validation of the eikonal flood model

## Purpose

The GFM production pipeline estimates coastal inundation with an eikonal-equation solver: a friction-cost attenuation model that propagates storm-tide water levels inland from the coast, trading physical completeness for global-scale runtime. This pipeline compares it against SFINCS, a hydrodynamic (shallow-water) model, on every hop-0 tile of the production tile grid (2,860). It does two things at once:

- **calibrates** each flood-model variant's parameter (friction factor, uniform rate) picking the value with the best area CSI against SFINCS pooled over all tiles;
- **scores** every variant at its selected value over the same tiles. These are in-sample fits; a spatially blocked cross-validation gives their out-of-sample counterpart, and the regional hazard maps (`methods_04b_MapsValidation.md`) are the independent test.

The variants (bathtub, connected bathtub, straight-line attenuation, eikonal with a uniform or a land-cover rate; all but the plain bathtub with or without the storm-volume cap) are listed under [Flood-model variants](#flood-model-variants). All run directly on SFINCS's own subgrid DEM/roughness to isolate physics/numerics differences from any grid/projection/elevation-source difference; SFINCS itself is the reference.

The run lives in `{root}/sfincs_comparison`: one folder per tile, beside `_jobs/` (job scripts and logs), `_analysis/` (tile selection, run tables, `variant_selection.json`, exposure/depth) and `_archive/` (earlier sweeps); `tile_ids.txt` and `resolved_config.yml` sit at its top. All scripts are in `sfincs_tiles/`.

## SFINCS boundary: the coast boundary

SFINCS is forced close to the coast, on cells that follow the eikonal model's own coastline (`build_coast_forcing.py`, `build_sfincs_tile.py`). Forcing along the open-sea tile edge instead amplifies the tide on its way to the coast: offshore bathymetry is floored at -10 m (`build_elevation.py`'s `MIN_BATHYMETRY_M`), and over such a shallow, flat sea quarter-wavelength resonance raises SFINCS water levels at the coast well above the forcing.

**Placement** (`coast_msk`), on the 120 m SFINCS grid:
1. The native mask is reprojected (nearest) onto the 30 m subgrid and coarsened: a cell is ocean where at least half of its subgrid pixels are, otherwise it takes their most frequent other class.
2. The coastline is the eikonal's rule (`subgrid_coast.subgrid_coastline_mask`): ocean within one cell of land, lake or river, in an ocean body that reaches the domain edge.
3. Waterlevel-boundary cells (msk 2) are the open-sea cells **3 cells (360 m) seaward** of the coastline (chessboard distance, `sfincs.coast_offset_cells`). Sea closer to the coast is active, and is boundary too where it meets the domain edge or no-data, which would otherwise act as a wall.
4. Open sea beyond the boundary is inactive. Everything else is active, including ocean bodies that do not reach the domain edge (unresolved lagoons), which are not forced, as in the eikonal.

**Offset.** With the boundary on the coastline cells themselves, SFINCS overshoots next to it: on tile 3758, active cells peak at up to 13.5 m under a highest forcing of 2.0 m. From 2 cells seaward the overshoot next to the boundary is gone, and at 3 cells the flood extent matches that of a station boundary line offshore (CSI 0.995, same tile). The offset is tested on that one tile only ([findings](findings/sfincs_coast_boundary.md)).

In the 1,500-tile calibration run a tile has a median of 3,198 boundary cells and 800 forcing points; the mean distance of the boundary cells to the nearest land cell is 0.55 km for the median tile (5-95 % of tiles: 0.51-0.62 km; a few tiles much farther, up to 21 km).

## Tile selection

The calibration runs every production tile with `hop_distance == 0` (an own ocean boundary) but those crossing the antimeridian, whose SFINCS domain reprojected to EPSG:4326 spans the globe: 2,860 of the grid's 3,354 tiles (2,873 hop-0, 13 of them crossing). `select_calibration_tiles.py` writes the selection when `run` starts a calibration. No size, river-fraction, ocean-fraction or latitude filter is applied and no sample is drawn; a tile without production inputs or without an RP100_SLR_0 station fails in its own job and is listed as failed. Tiles overlap: the buffered tiles overlap their neighbours by a median 26 % of their area. The overlap correction (Comparison) scores each place once instead. The selection is recorded in `tile_ids.txt`, `_analysis/tile_selection.gpkg` (footprints) and `_analysis/tile_selection_metadata.csv` (tile centres); `{figures_root}/sfincs_runs/<base_dir_name>/tile_selection_map.png` maps it.

## Building each tile's SFINCS model

Inputs are hardlinks to production's per-tile inputs (`dem.tif`, `mask.tif`, `friction.tif`, `tile_geometry.gpkg`, `boundaries.gpkg`, of which the RP100_SLR_0 levels are used), copies where linking fails. Production writes each of them to a temp file and renames it, so a regenerated input is a new file and a link never changes under a running tile. The model is built, run and downscaled on node-local scratch; the tile folder keeps only what a later step reads (`tile_steps.py`): `sfincs.inp`, `.bnd`, `.bzs.gz`, `.msk`, `.ind`, the forcing points and hydrographs (`corrected_hydrographs.npz`), `subgrid/dep_subgrid.tif` and `manning_subgrid.tif` (written without overviews), `sfincs_map.nc` and `hmax_subgrid.tif`. The subgrid tables (`sfincs_subgrid.nc`), `sfincs.ini` and the prep rasters stay on scratch.

### Elevation

SFINCS needs a genuine offshore bathymetric surface (the eikonal model sets every non-land cell to a water surface instead). `build_elevation.py` combines DeltaDTM land elevation with GEBCO bathymetry (MDT-corrected to DeltaDTM's vertical reference) on ocean cells, clipped to roughly -10 m to 0 m (deeper water is never reached by the storm-tide forcing; GEBCO's coarse native resolution produces implausible above-sea-level spikes near the DeltaDTM/GEBCO transition otherwise). Lake/river cells stand on `src/lake_river_surface.py`'s surface instead of DeltaDTM's flat 0 m fill (trivially easy to flood with no channel resistance), the one the eikonal model stands on (`simulation.flooding.lake_river_surface`, `monotone`): land elevation interpolated into the water plus a local spatial minimum filter, floored at local MSL, and in channels connected to the sea the least-squares fit that never falls going upstream, its mouth at local MSL. A channel the tile's side cuts off from the sea, flowing out through one or two neighbouring hop-0 tiles, starts on the neighbour's second surface where it crosses the side, as in production (`tile_steps.py link-same-hop` links the same-hop partners' `second/lake_river_surface.tif` into the tile's `inputs/same_hop/`). No cell lies below local MSL - 10 m, the ocean floor: DeltaDTM land below it is submerged reef that the mask calls land, and the floor keeps every cell clear of `hydromt_sfincs`'s hardcoded -20 m subgrid volume-table clamp (a cell below -20 m otherwise produces a spurious flood from the mismatch between the model's clamped dry-state reference and the true elevation used for reported depth). The seabed (ocean cells, and land cells below local MSL that reach the ocean through other cells below MSL) rises to the shore no steeper than 1:50 from local MSL (`MAX_SEABED_SLOPE`): deep water against steep land or rock made the advection term of SFINCS's momentum equation unstable, with cells oscillating metres above the forced level. Land below MSL behind higher ground (polders) keeps its elevation.

Coverage gaps in the DeltaDTM validity mask default to land - correct for a data-sparse inland gap, wrong for one that is simply offshore. A gap cell is reclassified as ocean when GEBCO independently reads negative there and it is connected, through other such cells, to confirmed ocean in the same tile - guarding isolated below-sea-level inland basins from misclassification.

### Roughness

`build_roughness.py` decodes the eikonal model's friction raster (Manning's n / 100, int16-scaled) back into a Manning's n GeoTIFF, checked against a physical plausibility envelope.

### Boundary forcing

`build_coast_forcing.py` gives every boundary cell its own water-level series:
- **Peak:** the eikonal model's seed level at its nearest coastline cell (`production_seed_levels`): production's rule, IDW over every station and coastline node of the tile's boundaries file, k = 5, power 3, by distance through the water outside the OSM land polygons. SFINCS and the eikonal models are thus forced with the same levels.
- **Shape:** the IDW blend (same k and power) of the RP100 hydrographs of the nearest hydrograph stations within 55 km, each taken relative to its own peak. Neighbouring cells get nearly the same shape instead of jumping where the nearest station changes. The blend is shifted, not scaled, so that its maximum is the cell's peak. A cell with no station within 55 km takes the nearest station's shape: in the 1,500-tile calibration run 5.3 % of all boundary cells, in 329 tiles, and every boundary cell of 93 of them.
- **Forcing points:** SFINCS builds each boundary cell's series from its two nearest forcing points, by straight-line distance and without a land or connectivity check. The points start at one per 4 × 4 block of cells and are densified until that interpolation reproduces every cell's own series within 5 cm at any time of the window (`choose_points`).

Levels and hydrographs follow `boundary_conditions.storm_tide_source`: the storm-tide product's levels and per-RP hydrographs (`gfm_product`, used by this run), or COAST-RP's levels with COAST-HG's average-tide hydrograph (`coast_rp`). The simulation covers the whole hydrographs: ±72 h around the storm peak. The points and series are written to `matched_boundary_points.gpkg` and `corrected_hydrographs.npz`.

### Model assembly

`build_sfincs_tile.py` builds a 120 m grid with a 30 m subgrid table:
- **Grid:** a rotated UTM grid - hydromt's minimum rotated rectangle around the tile polygon. The rotation (typically a fraction of a degree) is the meridian convergence of the lon/lat tile in UTM; the rectangle's corners outside the tile have no data and are inactive.
- **Mask:** the coast boundary's msk (above), set directly: `create_boundary` only takes cells on the edge of the active area.
- **Elevation/roughness** are pre-reprojected with nearest-neighbour resampling before being handed to `hydromt_sfincs` (which otherwise forces bilinear resampling regardless of the method requested).
- **Forcing points** are passed in the model's UTM CRS: `water_level.create()` selects them with the polygonized boundary cells, and reprojecting those to lon/lat produced invalid geometry for tiles near ±180°. The selection buffer is derived from the points' distance to the grid (+ 25 km).
- **Initial water levels** (`zsini`): every active ocean cell (boundary cells, the open sea inside them, unresolved lagoons) starts at the 2020 local MSL, production's interpolation of the MDT stations; land, lakes and rivers start dry (lakes and rivers stand on production's lake/river surface, and MSL on a mixed 120 m cell would wet its land pixels below MSL). Over its first `sfincs.start_ramp_hr` (12 h, 72 to 60 h before the peak) each boundary series is blended in from its cell's local MSL, MSL + w (hydrograph - MSL) with w rising from 0 to 1 as a half-cosine: the run starts at rest and meets the hydrograph with its own slope, and the level never leaves the range between MSL and the hydrograph, so there is no jump, kink or overshoot.
- **Momentum:** `advection = 0` (`sfincs.advection`): SFINCS solves the local-inertia equations (Bates et al. 2010), which keep local acceleration, the water-surface slope and bed friction but not the transport of momentum with the flow. With advection on (hydromt-sfincs's default), cells overshoot the forcing by metres where the tide is large ([findings/sfincs_instability.md](findings/sfincs_instability.md)). The other numerics keep hydromt-sfincs's defaults (`theta` 1, viscosity on).

SFINCS v2.4.0 then runs in its container on node-local scratch, writing the peak water level (`zsmax`, `dtmaxout` the whole run + 1 h) and the water level once (`dtmapout` likewise: no step reads the snapshots), and `run_sfincs_tile.py` downscales the peak water level onto the 30 m subgrid (`hmax_subgrid.tif`, land only).

## Eikonal and bathtub on the SFINCS subgrid

`run_calibration_models.py` runs the variants on SFINCS's own 30 m subgrid (`dep_subgrid.tif`, `manning_subgrid.tif`), with the native mask reprojected onto it:
- **Coastline and seeds as in production:** the coastline is `flood_model.coastline_mask`'s rule (the open-sea cells next to land, lake or river cells: ocean in an ocean body reaching the domain edge - on the rotated grid also the no-data corners outside the tile - within 1 cell of them, so a lake touching the sea takes the storm tide like a river mouth), and each coastline cell gets the inverse-distance average (`knn`, `idw_power` of `simulation.flooding`) of its nearest **ocean-connected** stations (`flood_model.idw_seed_values_at`, the function production uses). Every variant starts from these seeds.
- **Solver settings from the main config** (`simulation.flooding`): the fast-marching eikonal of `methods_02_flood_depth.md` §4.3, and `waterlevel_epsilon_m` for `straight_line`. Land-cover friction = subgrid Manning's n / 100 × friction_scale_factor × the subgrid cell size; uniform friction = rate × cell size. Outputs: `<run key>_waterdepth_RP100_SLR_0.tif` (`flood_variants.run_key`, e.g. `eikonal_landcover_fsf0.25`), run settings and solver diagnostics in `model_runs.json`.
- **No static level:** the runs have no two-component (static) level, as SFINCS has no separate SLR part;
  at SLR_0 production's static level is MDT + `slr_baseline_offset_m` (0.049 m), so production seeds the
  same storm tide on a static level of that height.
- **Volume cap** (correction C, `flood_model.apply_volume_cap`, as in production): a coast-connected flood patch keeps at most the largest volume it stores at any time of the storm-tide hydrograph. Water enters and leaves through the patch's entry cells only (the patch cells next to a seed). Storage and flow depths count above the surface the eikonal solved on: land at its subgrid elevation, lakes and rivers at their lake/river surface, so water standing in a channel is no room for the surge. The hydrographs are those SFINCS was forced with (`corrected_hydrographs.npz` at `matched_boundary_points.gpkg`), over exactly the time SFINCS simulates; a mismatch with `sfincs.inp` raises. Production uses each station's whole product series.

## Comparison

`compute_calibration_result.py` compares every model with SFINCS on the 30 m subgrid and writes one file per tile, `outputs/calibration_result.json`: domain areas, SFINCS flooded area and depth stats, and for the bathtub and every fsf the flooded area, depth stats, agreement with SFINCS and (eikonal) the solver diagnostics.

- **Scoring area:** land in the native mask that is **active in SFINCS**. Land that is inactive there (no-data, or in a grid cell that is open sea beyond the boundary) is left out for every model; the model rasters themselves are not masked.
- **Extent:** a cell is wet above `WET_THRESHOLD_M` = 0.01 m, the DEM's 1 cm resolution and SFINCS's default `twet_threshold` (the fast-marching eikonal solver has no convergence tolerance to stay above); per tile, three areas - matched (both wet), model-only, SFINCS-only. HR/FAR/CSI/bias are only ever computed from areas summed across tiles (`flood_agreement.metrics_from_counts`), never as per-tile ratios averaged afterwards, which would let a small, lightly flooded tile weigh as much as a large, heavily flooded one.
- **Depth:** on the cells both models flood, the error is the model's depth minus SFINCS's. Per tile and weight (area, WorldPop population) the result records the summed weight, the weighted absolute, squared and signed errors, and the weight of the cells where the model is deeper (`flood_agreement.depth_error_sums`); summed across tiles they give MAE, RMSE, the mean error (positive: the model floods deeper) and the share of the both-flooded weight the model floods deeper, exactly (`flood_agreement.depth_errors`). Extent disagreement is left to HR/FAR/CSI.

**Overlap weighting.** Neighbouring production tiles overlap (the deliberate boundary-condition buffer, a median 26 % of tile area), so plain pooled sums would count an overlap zone once per tile. Every count and sum is weighted by the cell's coverage share (`sfincs_grid.coverage_weight`): 1 divided by the number of selected tiles whose footprint (`tile_selection.gpkg`, all selected tiles) covers the cell centre, 0 outside the tile's own footprint. Each tile keeps its own SFINCS and flood-model depths, and summed over the tiles every covered place weighs exactly 1. `domain.scored_land_km2` is the tile's weighted scoring area.

## Flood-model variants

The variants (`src/flood_variants.py`) are run on the same seeds, coastline, solver settings
and subgrid, and scored as written:

| Variant | Propagation | Parameter |
|---|---|---|
| `bathtub` | IDW of the seed levels against the DEM | - |
| `bathtub_connected` | the same, kept where connected to the coastline | - |
| `straight_line` | max over seeds of level - rate x straight-line distance, connected | uniform rate (m/km) |
| `eikonal_uniform` | eikonal (fast marching, dry cells stop the water), uniform rate | uniform rate (m/km) |
| `eikonal_landcover` | eikonal (fast marching, dry cells stop the water), land-cover rate | friction_scale_factor (per m) |
| `*_cap` | the connected bathtub, straight-line and eikonal variants above, limited by the storm-volume cap | the base variant's parameter |

`run_calibration_models.py` runs, on every tile, the bathtubs, `straight_line` and `eikonal_uniform` over the uniform rates and
`eikonal_landcover` over the friction factors (`calibration_paths`), each capped too.

Afterwards a post job (`generate_calibration_jobs.py run`) runs `compute_variant_metrics.py`,
which pools every run over all tiles and writes `variant_selection.json`: per variant the run with
the best pooled area CSI (`--select-by CSI_pop` for population-weighted CSI, `bias` for
|bias - 1|), its scores, and the best variant. The same tiles select and score, so these are
in-sample fits. `variant_blocked_cv.csv` repeats the selection without each of five folds of
tiles and scores it on the fold held out: the tiles' 15° lon/lat blocks are shuffled (seed 0) and
dealt into the folds, so overlapping and neighbouring tiles stay
on one side of the split (Roberts et al., 2017). It reports the out-of-sample CSI pooled over the
folds and how often a fold picks the all-tile parameter.

## Analysis

`run_calibration_sweep_analysis.py` is the single entry point; it reads only the per-tile result files (`calibration_results.py`), so it can be rerun at any time on whatever tiles have finished:

1. `compute_variant_metrics.py` - every run vs SFINCS per tile and pooled over all tiles (`variant_runs_per_tile.csv`, `variant_runs_pooled.csv`, extent area- and population-weighted) `variant_selection.json` and the blocked cross-validation (`variant_blocked_cv{,_folds}.csv`); `variant_runs_depth_accuracy.csv` reports each run's depth MAE, RMSE, mean error and share deeper (area- and population-weighted, `_pop`), which do not enter the selection, and `variant_runs_per_tile.csv` each tile's. A tile scored without depth errors is left out of them and listed. `variant_pooled_global_value.csv` and `variant_pooled_best_per_tile.csv` pool each variant without volume cap over all tiles at its selected run and at its best run per tile (highest area CSI on the tile; ties keep the selected run), with the volume cap's effect on CSI (the capped twin, chosen the same way, minus the variant) and the depth MAE and RMSE. `plot_depth_accuracy.py` draws the MAE and RMSE, with CSI, against each swept variant's parameter (`{figures_root}/sfincs_runs/<base_dir_name>/depth_accuracy_by_run.png`) and, for the selected capped eikonal runs and the connected bathtub, the confidence of resolving an SLR increment from their RMSE combined with DeltaDTM's own (`slr_confidence.png`). `collect_solver_diagnostics.py` tabulates each run's wet cells and solve time (`variant_runs_solver.csv`).
2. The best variant's selected run is plotted. Runs are selected by area CSI pooled over all tiles (`--select-by CSI`, the default: propagation skill; the production values follow it); `CSI_pop` uses population-weighted CSI, `bias` |bias - 1| closest to 0. Population-weighted scores are reported alongside.
3. `plot_worst_tiles_panel.py` - the 6 lowest-CSI tiles of that run (`--n-panel-tiles`; union area ≥ 10 km², `--min-union-km2`), in rows of 3 panels, one figure per over-predicting model (for the flood model also a model-only area ≥ 50 km²), mapped over SFINCS-active land.
4. `plot_validation_results.py` - the run against the selected connected bathtub: CSI histogram (per-tile and pooled), global agreement map, and `metrics_overview_table_<run>.csv` (every selected run vs SFINCS, extent + depth).
5. `compute_tile_drivers.py` and `plot_tile_plausibility.py` - the tile characteristics and, against them, the distributions of each variant's extent and depth scores (`metric_distributions.png`, with the core-seconds of simulating and writing the result, without reading inputs, in its table), what a value per tile and the volume cap add (`choice_gains.png`), the scores over each swept parameter (`sweep_metrics.png`) and the attenuation each tile needs.
6. **Forcing checks** for every tile (`plot_sfincs_tile_diagnostics.py`, into `{figures_root}/sfincs_runs/<base_dir_name>/forcing_checks/`, named `{overprediction,underprediction,agreement}_<tile>_...` from the run's point of view): the boundary cells, forcing points and hydrographs (`_boundary_forcing.png`), and the COAST-RP forcing comparison (`_forcing_comparison.png`). The latter maps the station levels and the eikonal coastline seeds, and plots - for each station inside the tile with ocean within 2 km - the station level, the eikonal seed at the coastline cell nearest the station (if within 10 km), and SFINCS's highest peak water level within 1.5 km of that cell. Boundary cells without an active face are left out: they keep their initial level. By default only the tiles of the worst-tile panels (`worst_tiles_selection_<run>.csv`) get these; `--forcing-checks-all` does every scored tile.

The analysis writes its CSVs and tables into `_analysis/` and its figures under `{figures_root}/sfincs_runs/<base_dir_name>/`. The post job then assesses the exposure and depth reliability of the best variant's run on every tile (`exposure_depth_pass.py select`, which writes each tile's population density, then `pass` and `exposure_depth.py report`, both with `--all-tiles`) into `_analysis/exposure_depth/`, pooled tables and figures in its `full/`: the extent agreement by population density, the exposed population per tile and the depth MAE and RMSE. The population counts of `variant_runs_per_tile.csv`, each tile at production's own friction value, give the flood-model range of the exposure uncertainty budget (`methods_01_tile_processing_and_waterlevels.md` §5).

## HPC pipeline

One stage on Slurm (`gfm_hpc.py sfincs run`, [hpc.md](hpc.md#sfincs-calibration)), with the resources of the `sfincs_*` profiles in `config_hpc.yml`: 50 jobs over the tiles, balanced by estimated runtime (`generate_calibration_jobs.tile_cost`: minutes per million subgrid cells for the build, the SFINCS run, each flood-model solve and the scores, fitted on the step timestamps of a full run; before a tile's build its subgrid is estimated from its area), plus one post job. A job runs up to one tile per core side by side (`--max-lanes`), each on its share of the cores (SFINCS threads too) and memory, as far as the tile's subgrid fits. Per tile, `run_final_tile.sh`: link inputs → elevation, roughness and SFINCS model build on scratch (mask and forcing included), kept files into the tile folder → flood-model runs → SFINCS run on scratch → downscaling → `calibration_result.json`.

Each step records what it was made from in `outputs/stamps/<step>.json` (its inputs' sizes and modification times, its settings and config entries) and runs again when that changes, so a resubmitted tile resumes where it stopped and a changed input or setting is never silently kept; a step that needs the whole model (the SFINCS run) rebuilds it on scratch first. A tile records its current step in `outputs/calibration_run.step`, its success in `calibration_run.done` and failures in `calibration_run.failed`; a job fails after its tile loop when one of its tiles is not done, and `check_calibration_progress.py` reports the tiles per job.

`gfm_hpc.py sfincs rerun` redoes part of the run in place after a code change: per selected tile it deletes the done/failed/step markers (which re-queues the tile; within it each step reruns where its inputs or settings changed) plus the artefacts to be redone, then writes and submits the tile jobs (`generate_calibration_jobs.py`). `--part models` (model-side changes) redoes the flood-model runs; existing runs are kept unless `--reset-runs` deletes every `*_waterdepth_RP100_SLR_0*.tif`, `model_runs.json` and `calibration_result.json` first; a post job (after all tile jobs) then computes the tile characteristics and runs the analysis (`post --rescore` first rewrites every tile's `calibration_result.json` from the saved rasters). `--part sfincs` (forcing/mask changes) deletes the stamps of the SFINCS steps, so SFINCS model build (mask and forcing included) → SFINCS run → downscaling → `calibration_result.json` are redone, the flood-model runs where the rebuilt model changed their inputs, followed by the post job. Cancel the calibration's queued jobs first: `rerun` rewrites the tile lists they read, and prints the command that cancels them; a tile job whose list is missing or empty fails before running a tile. Two conda environments are called by full interpreter path: `gfm` (flood models, selection) and `hydromt-sfincs-dev` (SFINCS build/postprocessing, comparison); their specs are `environment.yml` and `environment_sfincs.yml`.

## Structural limitations (not bugs)

- **Flat, low-relief floodplains:** eikonal's friction-cost model charges a toll per cell traversed regardless of terrain flatness, so it caps out a few km from the coast on a wide, flat, low-gradient plain, while SFINCS's hydrodynamics fill the same connected low-lying basin over the storm duration with near-zero head loss. Gaps of 10 km+ between the two models' flood extent on a single tile are possible this way; a single global fsf cannot fix this without over-flooding tiles where friction does real work.
- **Sea beyond the boundary is not modelled:** it is inactive, and so is the land in the same grid cells. Inactive land is 0.014 % of the land of all tiles together and at most 2.1 % for 99 % of the tiles, but 40 % in the worst one.
- **Forcing levels away from the stations:** a boundary cell takes the seed level of its nearest coastline cell by straight-line distance, which can lie on another stretch of coast. In five inspected tiles, 2 % of 739 stations lie more than 2 cm above the forcing (up to 6 cm).
- **Boundary cells without an active face:** boundary cells that touch the active area only diagonally keep their initial level all run (20-31 % of them in the five inspected tiles). They impose nothing on the solution.
