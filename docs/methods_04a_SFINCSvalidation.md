# SFINCS calibration and validation of the eikonal flood model

## Purpose

The GFM production pipeline estimates coastal inundation with an eikonal-equation solver: a friction-cost attenuation model that propagates storm-tide water levels inland from the coast, trading physical completeness for global-scale runtime. This pipeline compares it against SFINCS, a hydrodynamic (shallow-water) model, on 1,500 tiles of the production tile grid. It does two things at once:

- **calibrates** each flood-model variant's parameter (friction factor, uniform rate, duration exponent) picking the value with the best population-weighted agreement with SFINCS pooled over all tiles;
- **validates** every variant at its selected value, scored per tile group and over all tiles. The selection uses all tiles, so no group's score is out of sample.

The variants (bathtub, connected bathtub, straight-line attenuation, eikonal with a uniform or a land-cover rate; all but the plain bathtub with or without the storm-volume cap, each eikonal with or without the duration correction) are listed under [Flood-model variants](#flood-model-variants). All run directly on SFINCS's own subgrid DEM/roughness to isolate physics/numerics differences from any grid/projection/elevation-source difference; SFINCS itself is the reference.

The run lives in `{root}/calibration_roughness_SFINCS` (overlap-corrected results in `{root}/calibration_roughness_SFINCS_dedup`, see Comparison); all scripts are in `sfincs_tiles/`.

## SFINCS boundary: the coast boundary

SFINCS is forced close to the coast, on cells that follow the eikonal model's own coastline (`build_coast_forcing.py`, `build_sfincs_tile.py --boundary-mode coast`). Forcing along the open-sea tile edge instead amplifies the tide on its way to the coast: offshore bathymetry is floored at -10 m (`build_elevation.py`'s `MIN_BATHYMETRY_M`), and over such a shallow, flat sea quarter-wavelength resonance raises SFINCS water levels at the coast well above the forcing.

**Placement** (`coast_msk`), on the 120 m SFINCS grid:
1. The native mask is reprojected (nearest) onto the 30 m subgrid and coarsened: a cell is ocean where at least half of its subgrid pixels are, otherwise it takes their most frequent other class.
2. The coastline is the eikonal's rule (`subgrid_coast.subgrid_coastline_mask`): ocean within one cell of land or river, in an ocean body that reaches the domain edge.
3. Waterlevel-boundary cells (msk 2) are the open-sea cells **3 cells (360 m) seaward** of the coastline (chessboard distance, `SFINCS_COAST_OFFSET_CELLS`). Sea closer to the coast is active, and is boundary too where it meets the domain edge or no-data, which would otherwise act as a wall.
4. Open sea beyond the boundary is inactive. Everything else is active, including ocean bodies that do not reach the domain edge (unresolved lagoons), which are not forced, as in the eikonal.

**Offset.** With the boundary on the coastline cells themselves, SFINCS overshoots next to it: on tile 3758, active cells peak at up to 13.5 m under a highest forcing of 2.0 m. From 2 cells seaward the overshoot next to the boundary is gone, and at 3 cells the flood extent matches that of a station boundary line offshore (CSI 0.995, same tile). The offset is tested on that one tile only ([findings_coast_boundary.md](../sfincs_tiles/findings_coast_boundary.md)).

Over the 1,500 tiles a tile has a median of 3,198 boundary cells and 800 forcing points; the mean distance of the boundary cells to the nearest land cell is 0.55 km for the median tile (5-95 % of tiles: 0.51-0.62 km; a few tiles much farther, up to 21 km).

**Alternative.** `--boundary-mode line` forces SFINCS along a line ~1 km offshore through the tile's COAST-RP stations (`build_station_boundary_lines.py`, `build_line_forcing.py`). It needs a suitable line per tile, which restricts the eligible tiles, and is not used by this run.

## Tile selection

Selection runs on the HPC as stage 1 of the pipeline (`select_calibration_tiles.py`), as a funnel:

| step | criterion | tiles |
|---|---|---|
| pool | production grid tiles with `hop_distance == 0` (an own ocean boundary), not crossing the antimeridian | 3,748 of 4,504 |
| screen | production inputs present in `model_outputs/` (`mask.tif`, `tile_geometry.gpkg`) and ≥ 1 COAST-RP station | 3,741 |
| sample | spatially stratified: round-robin over shuffled 15° lon/lat bins, seed 0 | **1,500** |

Every screened tile is eligible: the coast boundary needs no station line and no pre-flight. No size, river-fraction, ocean-fraction or latitude filter is applied. Selected tiles may overlap: the buffered tiles overlap their neighbours by a median 26 % of their area. The overlap correction (Comparison) scores each place once instead. The funnel is recorded per candidate in `candidates/candidate_funnel.csv`; the selection in `tile_ids.txt`, `tile_selection_metadata.csv` and `tile_selection.gpkg`; `{figures_root}/sfincs_runs/<base_dir_name>/tile_selection_map.png` maps every candidate by funnel stage and the sibling `tile_selection_histograms.png` compares the selected, eligible and screened populations.

## Building each tile's SFINCS model

Inputs are copied (not linked) from `model_outputs/<tile>/inputs/`; `regenerate_dem_mask.py` then rebuilds `dem.tif`/`mask.tif` with the current extraction code.

### Elevation

SFINCS needs a genuine offshore bathymetric surface (the eikonal model's own DEM zero-fills every non-land cell). `build_elevation.py` combines DeltaDTM land elevation with GEBCO bathymetry (MDT-corrected to DeltaDTM's vertical reference) on ocean cells, clipped to roughly -10 m to 0 m (deeper water is never reached by the storm-tide forcing; GEBCO's coarse native resolution produces implausible above-sea-level spikes near the DeltaDTM/GEBCO transition otherwise). Lake/river cells get elevation re-derived from nearby land via nearest-neighbour interpolation plus a local spatial minimum filter, instead of DeltaDTM's flat 0 m fill (trivially easy to flood with no channel resistance). Land elevation is floored at -15 m, 5 m above `hydromt_sfincs`'s hardcoded -20 m subgrid volume-table clamp (a land cell below -20 m otherwise produces a spurious flood from the mismatch between the model's clamped dry-state reference and the true elevation used for reported depth).

Coverage gaps in the DeltaDTM validity mask default to land - correct for a data-sparse inland gap, wrong for one that is simply offshore. A gap cell is reclassified as ocean when GEBCO independently reads negative there and it is connected, through other such cells, to confirmed ocean in the same tile - guarding isolated below-sea-level inland basins from misclassification.

### Roughness

`build_roughness.py` decodes the eikonal model's friction raster (Manning's n / 100, int16-scaled) back into a Manning's n GeoTIFF, checked against a physical plausibility envelope.

### Boundary forcing

`build_coast_forcing.py` gives every boundary cell its own water-level series:
- **Peak:** the eikonal model's seed level at its nearest coastline cell (`production_seed_levels`): production's rule, IDW over every station and coastline node of the tile's boundaries file, k = 5, power 3, per ocean component of the native mask. SFINCS and the eikonal models are thus forced with the same levels.
- **Shape:** the IDW blend (same k and power) of the RP100 hydrographs of the nearest hydrograph stations within 55 km, each taken relative to its own peak. Neighbouring cells get nearly the same shape instead of jumping where the nearest station changes. The blend is shifted, not scaled, so that its maximum is the cell's peak. A cell with no station within 55 km takes the nearest station's shape: 5.3 % of all boundary cells, in 329 of the 1,500 tiles, and every boundary cell of 93 of them.
- **Forcing points:** SFINCS builds each boundary cell's series from its two nearest forcing points, by straight-line distance and without a land or connectivity check. The points start at one per 4 × 4 block of cells and are densified until that interpolation reproduces every cell's own series within 5 cm at any time of the window (`choose_points`).

Levels and hydrographs follow `boundary_conditions.storm_tide_source`: the storm-tide product's levels and per-RP hydrographs (`gfm_product`, used by this run), or COAST-RP's levels with COAST-HG's average-tide hydrograph (`coast_rp`). The simulation covers the whole hydrographs: ±72 h around the storm peak, or ±120 h where the surge lasts long (1,231 and 119 of the 1,500 tiles). In the 150 tiles whose forcing blends both kinds it covers the ±72 h they share: the shorter series has no levels outside, and holding its end level would flood the land below it for days. The points and series are written to `matched_boundary_points.gpkg` and `corrected_hydrographs.csv`.

### Model assembly

`build_sfincs_tile.py` builds a 120 m grid with a 30 m subgrid table:
- **Grid:** a rotated UTM grid - hydromt's minimum rotated rectangle around the tile polygon. The rotation (typically a fraction of a degree) is the meridian convergence of the lon/lat tile in UTM; the rectangle's corners outside the tile have no data and are inactive.
- **Mask:** the coast boundary's msk (above), set directly: `create_boundary` only takes cells on the edge of the active area.
- **Elevation/roughness** are pre-reprojected with nearest-neighbour resampling before being handed to `hydromt_sfincs` (which otherwise forces bilinear resampling regardless of the method requested).
- **Forcing points** are passed in the model's UTM CRS: `water_level.create()` selects them with the polygonized boundary cells, and reprojecting those to lon/lat produced invalid geometry for tiles near ±180°. The selection buffer is derived from the points' distance to the grid (+ 25 km).
- **Initial water levels** (`zsini`): each boundary cell and each cell of the active open sea inside the boundary starts at the first value, in the simulated window, of the series built for it as above; every other cell starts dry.

SFINCS v2.4.0 then runs in its container on node-local scratch, and `run_sfincs_tile.py --skip-run` downscales the peak water level onto the 30 m subgrid (`hmax_subgrid.tif`, land only).

## Eikonal and bathtub on the SFINCS subgrid

`run_calibration_models.py` runs the variants on SFINCS's own 30 m subgrid (`dep_subgrid.tif`, `manning_subgrid.tif`), with the native mask reprojected onto it:
- **Coastline and seeds as in production:** the coastline is `flood_model.coastline_mask`'s rule (ocean within 1 cell of land/river, in an ocean body reaching the domain edge - on the rotated grid also the no-data corners outside the tile), and each coastline cell gets the inverse-distance average (`knn`, `idw_power` of `simulation.flooding`) of its nearest **ocean-connected** stations (`flood_model.idw_seed_values_at`, the function production uses). Every variant starts from these seeds.
- **Solver settings from the main config** (`simulation.flooding`): `max_rounds`, `waterlevel_epsilon_m`, obstacle coupling with `max_outer_iterations`. Land-cover friction = subgrid Manning's n / 100 × friction_scale_factor × the subgrid cell size; uniform friction = rate × cell size. Outputs: `<run key>_waterdepth_RP100_SLR_0.tif` (`flood_variants.run_key`, e.g. `eikonal_landcover_fsf0.25`), run settings and solver diagnostics in `model_runs.json`.
- **Duration correction and volume cap:** from the hydrographs SFINCS was forced with (`corrected_hydrographs.csv` at `matched_boundary_points.gpkg`), over exactly the time SFINCS simulates; a mismatch with `sfincs.inp` raises. Production uses each station's whole product series.

## Comparison

`compute_calibration_result.py` compares every model with SFINCS on the 30 m subgrid and writes one file per tile, `outputs/calibration_result.json`: domain areas, SFINCS flooded area and depth stats, and for the bathtub and every fsf the flooded area, depth stats, agreement with SFINCS and (eikonal) the solver diagnostics.

- **Scoring area:** land in the native mask that is **active in SFINCS**. Land that is inactive there (no-data, or in a grid cell that is open sea beyond the boundary) is left out for every model; the model rasters themselves are not masked.
- **Extent:** a cell is wet above `WET_THRESHOLD_M` = 0.10 m; per tile, three areas - matched (both wet), model-only, SFINCS-only. HT/FAR/CSI/bias are only ever computed from areas summed across tiles (`flood_agreement.metrics_from_counts`), never as per-tile ratios averaged afterwards, which would let a small, lightly flooded tile weigh as much as a large, heavily flooded one.
- **Depth:** at every mutually wet cell, pooled the same way: `r`, `bias_m`, `rmse_m` from summed sufficient statistics; `median_error_m` and `pct_within_0.2m` (share of cells with |error| ≤ 0.2 m; the key is built as `pct_within_{band}m` with the default band 0.2 m) from a pooled 2D histogram (`flood_agreement.depth_error_metrics_from_pooled`) - robust to the long tail of a few very deep cells that bias/RMSE are sensitive to.

**Overlap correction.** Neighbouring production tiles overlap (the deliberate boundary-condition buffer), so pooling the per-tile areas counts any (mis)agreement in an overlap zone once per overlapping tile; `compute_calibration_result_dedup.py` re-derives every `calibration_result.json` with the scoring area restricted to the land the tile **owns**: a place covered by several selected tiles belongs to the **largest** of them (area in EPSG:6933, ties to the lower tile id; footprints from `tile_selection.gpkg`; all selected tiles take part, so a tile without a result still claims its overlaps). Every covered place thus counts exactly once, scored with the SFINCS and flood-model depths of the tile that owns it; tiles that share an overlap may belong to either group. The results go to a separate base directory, `calibration_roughness_SFINCS_dedup`, in the same `<tile>/outputs/calibration_result.json` layout (with `core_fraction_of_active_land` added to the domain stats); the raw directory is not touched.

## Flood-model variants

The variants (`src/flood_variants.py`) are run on the same seeds, coastline, solver settings
and subgrid, and scored as written:

| Variant | Propagation | Parameter |
|---|---|---|
| `bathtub` | IDW of the seed levels against the DEM | - |
| `bathtub_connected` | the same, kept where connected to the coastline | - |
| `straight_line` | max over seeds of level - rate x straight-line distance, connected | uniform rate (m/km) |
| `eikonal_uniform` | eikonal with obstacle coupling, uniform rate | uniform rate (m/km) |
| `eikonal_landcover` | eikonal with obstacle coupling, land-cover rate | friction_scale_factor (per m) |
| `*_cap` | the connected bathtub, straight-line and eikonal variants above, limited by the storm-volume cap | the base variant's parameter |
| `eikonal_*_duration` | the above plus the duration correction, from the SFINCS run's own boundary hydrographs | the base variant's parameter, alpha |

The tiles are split by a hash of the tile id into a **calibration** group (30 %) and a
**validation** group (70 %), `calibration_split.py`; a tile never changes group when tiles are
added, and `calibration_split_balance.csv` compares the groups by latitude band, size, ocean and
river share and SFINCS flood area. `run_calibration_models.py` runs in two phases, each on every
tile of both groups:

1. `sweep` - the bathtubs, `straight_line` and `eikonal_uniform` over the uniform rates and
   `eikonal_landcover` over the friction factors (`calibration_paths`), each capped too.
2. `duration` - both duration variants over the alphas, each at the parameter its base variant
   was selected with.

After each phase a post job (`generate_calibration_jobs.py stage2`) runs `compute_variant_metrics.py`,
which pools every run per group and writes `variant_selection.json`: per variant the run with the
best population-weighted CSI pooled over all tiles (`--select-by` for area CSI or |bias - 1|), its
score in each group, and the best variant. Both groups take part in the selection, so the
validation-group score is not out of sample; the groups show how far the sweeps agree between two
disjoint sets of tiles.

## Analysis

`run_calibration_sweep_analysis.py` is the single entry point; it reads only the per-tile result files (`calibration_results.py`), so it can be rerun at any time on whatever tiles have finished:

1. `compute_variant_metrics.py` - every run vs SFINCS per tile and pooled per group (`variant_runs_per_tile.csv`, `variant_runs_pooled.csv`, extent area- and population-weighted) and `variant_selection.json`; `variant_runs_depth_accuracy.csv` reports each run's depth agreement, which does not enter the selection. It is pooled from exact 1 cm histograms of eikonal minus SFINCS depth (`calibration_depth_accuracy.npz` per tile, area and WorldPop population weights, per SFINCS depth class): the share within 10/20/30/50 cm, bias, MAE, RMSE and quantiles of the absolute error, on three sets of cells - both models wet, every SFINCS-wet cell (a model-dry cell at its own sub-threshold depth) and every cell either model floods. `plot_depth_accuracy.py` draws these, with CSI, against each swept variant's parameter (`{figures_root}/sfincs_runs/<base_dir_name>/depth_accuracy_by_run.png`).
2. The best variant's selected run is plotted. Runs are selected by population-weighted CSI pooled over all tiles, calibration and validation together (`--select-by CSI_pop`, the default; the production values follow it); `CSI` uses area CSI, `bias` |bias - 1| closest to 0.
3. `plot_worst_tiles_panel.py` - 3×3 panels of the lowest-CSI tiles of that run (union area ≥ 50 km²), split by which model over-predicts, mapped over SFINCS-active land.
4. `plot_validation_results.py` - the run against the selected connected bathtub: CSI histogram (per-tile and pooled), global agreement map, and `metrics_overview_table_<run>.csv` (every selected run vs SFINCS, extent + depth); `--group calibration|validation` restricts to one group.
5. **Forcing checks** for every tile (`plot_sfincs_tile_diagnostics.py`, into `{figures_root}/sfincs_runs/<base_dir_name>/forcing_checks/`, named `{overprediction,underprediction,agreement}_<tile>_...` from the run's point of view): the boundary cells, forcing points and hydrographs (`_boundary_forcing.png`), and the COAST-RP forcing comparison (`_forcing_comparison.png`). The latter maps the station levels and the eikonal coastline seeds, and plots - for each station inside the tile with ocean within 2 km - the station level, the eikonal seed at the coastline cell nearest the station (if within 10 km), and SFINCS's highest peak water level within 1.5 km of that cell. Boundary cells without an active face are left out: they keep their initial level. By default only the tiles of the worst-tile panels (`worst_tiles_selection_<run>.csv`) get these; `--forcing-checks-all` does every scored tile.

The analysis is run twice, once per base directory, and each run writes its CSVs and tables into its own base directory, and its figures under `{figures_root}/sfincs_runs/<base_dir_name>/`. On `calibration_roughness_SFINCS` all metrics count the overlap zones once per tile; on `calibration_roughness_SFINCS_dedup` (with `--raster-base-dir-name calibration_roughness_SFINCS`) the per-tile and pooled metrics, the variant selection (which the duration phase and the local comparisons use), the validation figures and the overview table are overlap-merged, while the map-based figures (worst-tile panels, forcing checks) read their rasters and inputs from the raw directory, which is the only one that holds them.

## HPC pipeline

Two stages, chained on Slurm (`gfm_hpc.py sfincs`, [hpc.md](hpc.md#sfincs-calibration-and-solver-studies)), with the resources of the `sfincs_*` profiles in `config_hpc.yml`:

- **Stage 1** - 10 jobs, each screening one interleaved shard of the candidate pool.
- **Bridge** - one job that starts when every stage-1 job has ended: runs the tile selection (+ maps) and submits stage 2.
- **Stage 2** - 20 jobs over the 1,500 tiles, balanced by estimated runtime; without a mask pre-flight (line mode only) every tile counts with the same default cell number. Per tile, `run_final_tile.sh`: copy inputs → DEM/mask, elevation, roughness → SFINCS model build (mask and forcing included) → flood-model runs of one phase (`CAL_PHASE`) → SFINCS run → postprocessing → `calibration_result.json`.

Every step is skipped when its output exists, so a resubmitted tile resumes where it stopped. A tile records its current step in `outputs/calibration_run.step`, its success in `calibration_run.done` and failures in `calibration_run.failed`; `check_calibration_progress.py` reports both stages per job.

`gfm_hpc.py sfincs rerun` redoes part of the run in place after a code change, relying on this skip logic: per selected tile it deletes the done/failed/step markers (which re-queues the tile) plus the artefacts to be redone, then write and submit the stage-2 jobs via `generate_calibration_jobs.py stage2`. `--part models` (model-side changes) runs one phase (`--phase`); existing runs are kept unless `--reset-runs` deletes every `*_waterdepth_RP100_SLR_0*.tif`, `model_runs.json` and `calibration_result.json` first; a post job (after all stage-2 jobs) then runs `compute_calibration_result_dedup.py` and the analysis on both base directories, which writes the selection the next phase needs. `--part sfincs` (forcing/mask changes) deletes `sfincs.inp`, so SFINCS model build (mask and forcing included) → SFINCS run → postprocessing → `calibration_result.json` are redone, followed by the sweep phase and its post job. Two conda environments are called by full interpreter path: `gfm` (flood models, selection) and `hydromt-sfincs-dev` (SFINCS build/postprocessing, comparison); their specs are `environment.yml` and `environment_sfincs.yml`.

## Structural limitations (not bugs)

- **Flat, low-relief floodplains:** eikonal's friction-cost model charges a toll per cell traversed regardless of terrain flatness, so it caps out a few km from the coast on a wide, flat, low-gradient plain, while SFINCS's hydrodynamics fill the same connected low-lying basin over the storm duration with near-zero head loss. Gaps of 10 km+ between the two models' flood extent on a single tile are possible this way; a single global fsf cannot fix this without over-flooding tiles where friction does real work.
- **Sea beyond the boundary is not modelled:** it is inactive, and so is the land in the same grid cells. Inactive land is 0.014 % of the land of all tiles together and at most 2.1 % for 99 % of the tiles, but 40 % in the worst one.
- **Forcing levels away from the stations:** a boundary cell takes the seed level of its nearest coastline cell by straight-line distance, which can lie on another stretch of coast. In five inspected tiles, 2 % of 739 stations lie more than 2 cm above the forcing (up to 6 cm).
- **Boundary cells without an active face:** boundary cells that touch the active area only diagonally keep their initial level all run (20-31 % of them in the five inspected tiles). They impose nothing on the solution.
- **Eikonal convergence at low friction:** at fsf 3 a quarter of the solves stop at the 40-round cap before converging (at fsf ≥ 12, ≥ 95 % converge), so the low-friction end of the sweep is less reliable than the region around the optimum.
