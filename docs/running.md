# Running the pipeline

Commands run from `<code_root>` in the `gfm` env ([install.md](install.md)).
Preparation, the Snakemake DAG, analysis and validation are separate runs; none triggers the next.
The full global grid runs on SLURM ([hpc.md](hpc.md)); this page covers the local entry points.

## 1. Preparation

Run once before the DAG, and again whenever DeltaDTM or boundary inputs change:

```
python preparation/run_preparation.py [STEP ...] [--config <config.yml>] [--skip-existing] [--fail-fast]
```

Steps, in order (also the names of the `preparation.*` switches in `config.yml`):

| Step | Does |
|---|---|
| `sync_deltadtm` | download the DeltaDTM DEM and mask tiles |
| `fix_ocean_mask` | reclassify ocean cells inside OSM land polygons, in place |
| `build_deltadtm_vrt` | build the DEM and mask VRT mosaics |
| `tile_generation` | build the connectivity-first tile grid (`tile_grid.path`), scenario-independent |
| `storm_tide_product` | build the storm-tide levels and hydrographs from GESLA, GTSM, FES and COAST-RP (~6 h); from the switches only with `boundary_conditions.storm_tide_source: gfm_product` |
| `boundary_conditions` | write the scenario water-level NetCDFs: storm-tide levels of `boundary_conditions.storm_tide_source` + SLR |

Without a STEP it runs the steps switched on under `preparation.*`, one switch per step (a missing or
unknown switch is refused); naming steps runs exactly those.
Five more steps are switched off in `config.yml` and run only when named or switched on: `sync_gtsm` (download the raw hourly GTSM water levels), `ea_coastal_dtm` and `scotland_lidar_dem` (download lidar DTM tiles), `sf_bay_usgs10m_dem` (reproject the USGS 10 m DEM for SF Bay) and `wales_resample_2m_dem` (resample the Wales 1 m lidar composite to 2 m).
A failed step is reported and the rest continue unless `--fail-fast`.

Two builders run by hand, outside `run_preparation.py`:

| Script | Writes |
|---|---|
| `preparation/extract_slr_trajectories.py [--config <config.yml>] [--out <csv>]` | the AR6 global-mean SLR trajectories per SSP that the analysis reads (`visualization.slr_trajectories_csv`) |
| `preparation/make_population_scenario_maps.py [--config <config.yml>] --out-dir <dir> [--quicklook]` | SSP population maps: WorldPop 2020 counts x per-country SSP growth factors |

## 2. Scenario configs

A scenario is an override file `snakemake_workflow/config/<scenario>.yml` layered on `config.yml` + `config_local.yml`; it sets only its tile set, output locations, scenario scope and deliverables, so every scenario runs the model as `config.yml` sets it.
Build the merged config, then point `GFM_CONFIG_PATH` at it:

```
python snakemake_workflow/scripts/materialize_configs.py [<scenario> ...]
export GFM_CONFIG_PATH=snakemake_workflow/config/<scenario>_materialized.yml
```
```
python snakemake_workflow/scripts/materialize_configs.py bangkok_chao_phraya
export GFM_CONFIG_PATH=snakemake_workflow/config/bangkok_chao_phraya_materialized.yml
```

Without arguments it rebuilds every scenario in its `SCENARIOS` list: Bangkok, the two delta runs and the local- and global-input validation cases.
`*_materialized.yml` are generated: rerun the script after editing `config.yml`, `config_local.yml` or the override, never hand-edit them.
Only Snakemake reads `GFM_CONFIG_PATH`; without it, Snakemake uses `config.yml` + `config_local.yml`, and the Python scripts take the config as `--config <config.yml>`.
A scenario writes its outputs below its run root `<data_root>/<paths.run>` and its figures to `<data_root>/figures/<paths.run>`; its override sets `paths.run` and `tile_grid.path` ([layout](layout.md)).

## 3. Snakemake DAG

| Target | Runs |
|---|---|
| `preprocess` | per-tile DEM, mask, friction and boundary inputs |
| `simulate` | the flood solve per (tile, return period, SLR scenario) and per (tile, SLR scenario) static flood |
| `postprocess` | merge to chunks, exposure grid, design depths, exposure fractions, plots |
| `all` | all three |

```
snakemake <target> --cores 4 --resources mem_mb=8000
```

Set `mem_mb` to about 80% of the machine's RAM; Snakemake uses it to limit how many tiles solve at once.
A tile that runs out of memory fails the run and is listed in `<model_outputs>/oom_tiles/<tile_id>.txt`; its other scenarios fail at once until that marker is removed.

`profiles/default/config.yaml` (loaded automatically) limits rerun triggers to `mtime, params, input, software-env`: editing code never reruns finished outputs, so after a logic change delete the affected outputs or force them (`--forcerun <rule>`).

### Scenario names

A tile event's final depth is `<model_outputs>/<tile_id>/results/waterdepth_<return_period>_<waterlevel_name>.tif`, its first solve the same name under `results/solve/`.
`return_period` is `RP<years>` for each entry of `boundary_conditions.return_periods` (default `RP2` ... `RP1000`).
`waterlevel_name` is `SLR_<mm>` for each entry of `boundary_conditions.waterlevel_names` plus `adaptation.slr_intensities` (default `SLR_-1000`, `SLR_0`, `SLR_500`, `SLR_1000`, `SLR_1500`, `SLR_2000`, `SLR_2500`).

### Tile order

Tiles exchange water with their partners: the tiles of their component sharing a side with them (`tiles.hop_partners`).
Each tile event runs in two jobs: `solve_eikonal` solves it on its own, a hop-0 tile from its coast and a hop-1 tile from its hop-0 partners' final depths, and so on; `run_eikonal` updates that first solve once from its same-hop partners' first solves and writes the final depth (`solve_static_inundation` and `run_static_inundation` do the same for the static flood).
These dependencies are in the DAG, so `simulate` runs the hops in order.
To run some tiles only, request their final depths as targets:

```
snakemake --cores <N> <model_outputs>/{<tile_id>,...}/results/waterdepth_RP{<years>,...}_SLR_{<mm>,...}.tif
```

### Dry runs

Never dry-run the full grid locally (it does not finish); use a subset config:

```
GFM_CONFIG_PATH=snakemake_workflow/config/bangkok_chao_phraya_materialized.yml snakemake -n all --cores 1
```

### Progress monitors

Read-only, safe to run any time (locally or on the cluster):

```
python hpc/monitor/check_preprocess_progress.py [--config <config.yml>] [--watch SECONDS]
python hpc/monitor/check_simulation_progress.py [--config <config.yml>] [--watch SECONDS]
python hpc/monitor/check_postprocess_progress.py [--config <config.yml>] [--watch SECONDS]
python sfincs_tiles/check_calibration_progress.py [--list-failed] [--watch SECONDS]
python sfincs_tiles/check_calibration_progress.py --base-dir-name sfincs_rp_test [--list-failed] [--watch SECONDS]
```

The last one reports the return-period test: its tile jobs, then its runs per scenario (RP10, RP100, ...).

## 4. Bangkok / Chao Phraya case study

The tiles covering the case polygon and the partner tiles their final depths need; 9 return periods x 7 SLR levels each.
Outputs go to its run root `<run_root>` = `<data_root>/case_studies/bangkok/chao_phraya/global_input` (`python hpc/gfm_hpc.py config bangkok_chao_phraya --key paths.run_root`), figures to `<data_root>/figures/case_studies/bangkok/chao_phraya/global_input`.
Runtime, memory and disk figures for this case are not documented; ask the project maintainers (`<issue_tracker>`, see [data.md](data.md)).

1. Run the preparation once with the default config (no `--config`): its steps are global, and Bangkok overrides none of their settings.
   ```
   python preparation/run_preparation.py
   ```
2. Build the tile subset from the global tile grid (`tile_grid.path` of `config.yml` + `config_local.yml`): the tiles covering the case polygon plus the partners their final depths need (`tiles.exchange_closure`), written to the `tile_grid.path` that `bangkok_chao_phraya.yml` sets:
   ```
   python preparation/select_country_tiles.py --footprint <run_root>/bangkok_chao_phraya_domain.gpkg --out <data_root>/processed_inputs/tiling/subsets/bangkok_chao_phraya.gpkg
   ```
3. Materialize the config and preprocess:
   ```
   python snakemake_workflow/scripts/materialize_configs.py bangkok_chao_phraya
   export GFM_CONFIG_PATH=snakemake_workflow/config/bangkok_chao_phraya_materialized.yml
   snakemake preprocess --cores 3 --resources mem_mb=8000
   ```
4. Simulate:
   ```
   snakemake simulate --cores 3 --resources mem_mb=8000
   ```
   `python hpc/monitor/check_simulation_progress.py --config $GFM_CONFIG_PATH` then reports every tile's 50 first solves and final depths (45 events, 5 static floods).
5. Postprocess, case-polygon exposure and plots:
   ```
   snakemake postprocess --cores 3
   python case_studies/bangkok/compute_bangkok_case_exposure.py --config $GFM_CONFIG_PATH \
       --case-polygon-gpkg <run_root>/bangkok_chao_phraya_domain.gpkg --case-polygon-layer bangkok_tile
   python case_studies/bangkok/plot_bangkok_exposure_vs_rp.py \
       --exposure-csv <run_root>/merged_results/exposure/bangkok_case_exposure.csv \
       --out-dir <data_root>/figures/case_studies/bangkok/chao_phraya/global_input
   python case_studies/bangkok/plot_bangkok_case_flood_map.py --config $GFM_CONFIG_PATH \
       --case-polygon-gpkg <run_root>/bangkok_chao_phraya_domain.gpkg --case-polygon-layer bangkok_tile \
       --return-period RP100
   python case_studies/bangkok/plot_bangkok_eai_timeseries.py --config $GFM_CONFIG_PATH \
       --exposure-csv <run_root>/merged_results/exposure/bangkok_case_exposure.csv \
       --case-polygon-gpkg <run_root>/bangkok_chao_phraya_domain.gpkg --case-polygon-layer bangkok_tile
   ```

No step writes the case polygon `<run_root>/bangkok_chao_phraya_domain.gpkg` (layer `bangkok_tile`, one polygon in EPSG:4326 spanning lon 99.79-101.23, lat 13.03-14.77); obtain it from the project maintainers or supply your own single-polygon layer.

On the HPC, `hpc/plans/case_studies_rerun.yml` runs the whole case study behind its `bangkok` gate ([hpc.md](hpc.md)).

## 5. Analysis

Exposure and adaptation analysis and figures, after `postprocess`; the steps run are the `analysis.*` switches in the config:

```
python analysis/run_analysis.py [--config <config.yml>] [--exposure-dir <dir>] [--out-dir <dir>] \
    [--only-exposure | --only-plots] [--skip-exposure] [--skip-flood-totals] [--skip-world-maps] [--fail-fast]
```

## 6. Validation

Soft-scored HR/FAR/CSI against the national hazard maps of Wales, Scotland, England (GBR) and New Brunswick (CAN), and depth against CoSMoS in SF Bay (USA), after `postprocess`; then the disagreement diagnostics of `validation.diagnostics`.
It needs model output over the benchmark regions, which no subset scenario covers, so it runs on the global grid's outputs; `--config` is the production run's, `snakemake_workflow/config/production__eikonal_landcover_best_per_tile_materialized.yml`:

```
python validation/run_validation.py [--config <config.yml>] [--cases gbr can england sf_bay tables] [--skip-plots] [--skip-diagnostics] [--diagnostics NAME ...] [--fail-fast]
```

It writes to `validation.output_dir` (`<run_root>/validation/`: per-country folders, `causes/`, `local_inputs/`, the summary and overview CSVs) and copies the figures to `<figures_root>/<run>/validation/`. The cases can run as separate jobs, `tables` last (`hpc/plans/production_validation.yml`); locally the whole chain takes several hours, and `--diagnostics` reruns single regions.

The scripts it runs, and the ones it does not (fetching, mosaicking, redrawing, sweeps), all taking `--config <config.yml>`:

| Script | Does |
|---|---|
| `validation/fetch_england_flood_zones.py` | download the EA Flood Zones 2/3 benchmark (modelled coastal sources) |
| `validation/build_sf_bay_benchmark_mosaic.py` | mosaic the CoSMoS county depth rasters for SF Bay ([data.md](data.md#inputs-outside-the-catalogs)) |
| `validation/validate_sf_bay.py` | score SF Bay depth against CoSMoS (RP100, no SLR); only with `--out-dir <validation.output_dir>/USA` does it write the rasters, metrics CSV and maps (agreement, depth difference) that `build_overview_table.py` reads, otherwise it prints the metrics |
| `validation/plot_sf_bay.py` | redraw the SF Bay agreement and depth-difference maps from an earlier run |
| `validation/rescore_england_fz3.py` | score England Flood Zone 3 in bounded memory and map hits, misses and false alarms |
| `validation/diagnose_disagreement.py` | split a region's misses into forcing too low and attenuation too strong; map and stack them with the false alarms; `--sfincs-base` does the same for the SFINCS calibration runs |
| `validation/compare_local_inputs.py` | per disagreement class, compare a region's lidar DEM and local design levels with DeltaDTM and the global forcing (ground, level, freeboard, reach over the lidar) |
| `validation/sweep_forcing_friction.py` | re-solve a region with shifted forcing, scaled friction or the connected bathtub and score each run |
| `validation/validate_england_fz2_band.py` | score England Flood Zone 2 against the model's RP100-RP1000 band and map it |
| `validation/compare_against_published.py` | tabulate our metrics next to published studies |
| `validation/build_overview_table.py` | build the overview tables from the CSVs above |

## 7. Global deltas

RP100 flood maps for the global deltas under ssp126 and ssp245, from the delta polygons of `paths.deltas_shapefile` ([data.md](data.md#inputs-outside-the-catalogs)); runs boundary conditions, preprocess, wave-by-wave simulate and postprocess per scenario. The Lena and Mackenzie deltas lie north of the grid's 67° N limit (`tile_generation.lat_max_deg`) and get no tiles: the subset builder warns about them, and the flood-extent table lists them at 0 % coverage.

```
python preparation/build_delta_tile_subset.py
python case_studies/global_deltas/run_delta_floodmaps.py [--slr-projections ssp126 ssp245] [--stages ...] [--cores 4] [--mem-mb <MB>] [--skip-boundary-conditions]
```

The delta results are flood hazard only: no protection standards are applied. From the simulated tiles, per delta, scenario and SLR level (all RP100):

```
python case_studies/global_deltas/compute_delta_flood_extent.py [--slr-projections ssp126 ssp245] [--variant eikonal_landcover_best_per_tile] [--delta-ids <id> ...] [--out <csv>]
python case_studies/global_deltas/add_slr_year_column.py [--csv <csv>]
python case_studies/global_deltas/plot_delta_affected_fraction_timeseries.py [--csv <csv>] [--out <png>]
python case_studies/global_deltas/plot_delta_flood_map.py [--csv <csv>] [--out-dir <dir>]
```

The runs' roots are `<data_root>/case_studies/global_deltas/ssp126` and `.../ssp245`; by default the table goes one level above them and the figures to `<data_root>/figures/case_studies/global_deltas/`:

| Script | Writes |
|---|---|
| `compute_delta_flood_extent.py` | `<data_root>/case_studies/global_deltas/delta_flood_extent.csv`: `flooded_area_km2` (merged depth > 0 inside the delta polygon) and `pct_flooded_of_modeled_area` (of the tile-covered part of the polygon, `delta_area_km2_modeled`); `land_motion_mm_per_yr`, the AR6 land motion at the delta in global-mean SLR units |
| `add_slr_year_column.py` | adds `year_slr_reached_median` to the CSV in place: the median AR6 trajectory plus the delta's land motion (NaN beyond 2150) |
| `plot_delta_affected_fraction_timeseries.py` | `delta_affected_fraction_timeseries.png`: % flooded over time on the median AR6 SLR trajectory plus each delta's land motion |
| `plot_delta_flood_map.py` | `delta_flood_pct_<ssp>.png`: world maps of % flooded per SLR level |
