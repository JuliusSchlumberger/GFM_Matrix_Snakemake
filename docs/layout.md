# Data root layout

Where inputs, runs and figures sit under `<data_root>` (`paths.root`). Every location derives from
`snakemake_workflow/config/config.yml` and the scenario overrides; the code holds no data-root
path of its own.

```
<data_root>/
├── inputs/                      raw downloads (data.md)
├── references/                  papers, plans, correspondence; no code reads it
├── processed_inputs/            derived inputs shared by runs (paths.processed_inputs_dir)
│   ├── *.nc, *.csv, WL_scenarios/, WL_scenarios_cache/, storm_tide_product/
│   ├── tiling/                  the global tiling
│   │   ├── tile_grid.gpkg               tile_grid.path
│   │   ├── build/                       tile_generation's per-phase GeoPackages, checkpoint, maps
│   │   ├── subsets/<name>.gpkg          case-study tile subsets; benchmark regions in subsets/calibration/
│   │   └── tile_inputs/<tid>/inputs/    per-tile inputs of every run on these tiles; first/, second/: the
│   │                                    lake/river surface after none and one of its two same-hop rounds
│   └── tilings_fine/<case>_<domain>/    local-input fine tilings: tile_grid.gpkg, dem_source_manifest.csv
├── main_production__eikonal_landcover_best_per_tile/   the production run (hpc/plans/production_eikonal.yml)
├── main_production/             run root of config.yml itself: the base flood model's global-input tiles
├── case_studies/<case>/<domain>/<input>/   case-study run roots
├── sfincs_comparison/           SFINCS calibration (sfincs_tiles/)
├── sfincs_rp_test/              its return-period test: RP<rp>/ per return period, _analysis/, _jobs/
├── investigations/<topic>/      study data and figures (paths.investigations_root)
├── figures/<run>/               a run's deliverable figures (visualization.output_dir)
└── hpc_harness/<plan>/          harness state (hpc/plans/*.yml state_dir); configs/: HPC-view configs
```

## Run roots

A run writes below its run root `paths.run_root` = `<data_root>/<paths.run>`:

```
<run_root>/
├── model_outputs/<tid>/results/     simulation.model_outputs; run_timings/, skipped_tiles/, oom_tiles/
├── model_outputs/<tid>/results/solve/  first solves, before the update from the tile's partners
├── model_outputs/<tid>/inputs/      runs that build their own inputs (simulation.preprocessing_inputs_dir: null)
├── merged_results/                  postprocessing.merged_outputs: chunks/, exposure/flood_totals/, local_native/, plots/
├── validation/                      validation.output_dir
├── hpc_jobs/                        hpc.jobs_dir: job scripts, resolved_config.yml, logs/
└── processed_inputs/                the run's own water levels and station caches
```

config.yml names the production run (`paths.production_run: main_production`) and runs it
(`paths.run: "{production_run}"`); a scenario override sets its own `paths.run` and `tile_grid.path`,
and `simulation.preprocessing_inputs_dir: null` when it builds its own tile inputs.

| Scenario | `paths.run` | Tile grid (under `processed_inputs/`) |
|---|---|---|
| production (config.yml) | `main_production` | `tiling/tile_grid.gpkg` |
| `bangkok_chao_phraya` | `case_studies/bangkok/chao_phraya/global_input` | `tiling/subsets/bangkok_chao_phraya.gpkg` |
| `deltas_ssp126`, `deltas_ssp245` | `case_studies/global_deltas/ssp126`, `.../ssp245` | `tiling/subsets/deltas_global.gpkg` |
| `england_local_input`, `england_global_input` | `case_studies/england/all_england/{local,global}_input` | `tilings_fine/england_all_england/`, `tiling/subsets/england_global_input.gpkg` |
| `wales_local_input`, `wales_global_input` | `case_studies/wales/all_wales/{local,global}_input` | `tilings_fine/wales_all_wales/`, `tiling/subsets/wales_global_input.gpkg` |
| `scotland_local_input` | `case_studies/scotland/firth_of_forth/local_input` | `tiling/subsets/calibration/scotland_sepa_coastal_m_firth_of_forth.gpkg` |
| `sf_bay_local_input`, `sf_bay_global_input` | `case_studies/san_francisco_bay/alameda/{local,global}_input` | `tilings_fine/san_francisco_bay_alameda/`, `tiling/subsets/sf_bay_global_input.gpkg` |
| `sf_bay_local_cosmos` | `case_studies/san_francisco_bay/alameda/local_input__cosmos` | `tilings_fine/san_francisco_bay_alameda/` |

- **Global-input runs** use production's tile inputs and write their tile results into production's
  `model_outputs` (`{production_run_root}{variant}/model_outputs`): as `eikonal_landcover_best_per_tile`
  they only merge the production run's tiles. Their merges, scores and job files stay in their own run root.
- **Flood-model variants** (`materialize_configs.py --variants`) append `__<variant>` to `paths.run`:
  outputs move to `<run_root>__<variant>/`, tile inputs and station caches stay the base run's
  (`flood_variants.variant_config`).
  A best-per-tile run also holds its tiles' parameters, `<run_root>/tile_parameters.csv`.
- **Countries without an SSP population projection** keep their 2020 population: `population_growth` is
  `constant_2020` for them (`ssp` for the others) in `merged_results/exposure/population_growth_coverage.csv`
  and in every country table of the figures folder; captions name the plotted ones.
- **Cross-run outputs**: the global-deltas table `delta_flood_extent.csv` sits one level above the
  two deltas run roots, its figures one level above their figure folders; the England-Wales
  local-vs-global exposure table in `<england local_input run root>/validation/local_vs_global_exposure/`.
- `studies/adaptation_measures/validate_adaptation_measures.py` writes to `investigations/adaptation_measures/`.

## Placeholders

`{root}`, `{run}`, `{production_run}`, `{processed_inputs_dir}`, `{figures_root}`,
`{investigations_root}`, `{run_root}`, `{production_run_root}` and `{variant}` (empty in a base config,
`__<variant>` in a variant's) expand in every config value (`config_utils.path_substitutions`, used by
`load_config` and the Snakefile). In `validation.runs`, `hpc/gfm_hpc.py validate` also expands
`{config}`, `{config:NAME}` and `{run_root:NAME}` (scenario NAME's run root).

## Tile subsets

Each subset is cut from the current `tiling/tile_grid.gpkg` with production's config and keeps its
tile ids and hop distances; `hpc/plans/case_studies_rerun.yml` rebuilds them per case study.

| Subset | Command | Needs |
|---|---|---|
| deltas | `preparation/build_delta_tile_subset.py` | `paths.deltas_shapefile` |
| Bangkok | `preparation/select_country_tiles.py --footprint <run_root>/bangkok_chao_phraya_domain.gpkg --out <data_root>/processed_inputs/tiling/subsets/bangkok_chao_phraya.gpkg` | the case polygon in the Bangkok run root ([data.md](data.md#inputs-outside-the-catalogs)) |
| England, Wales, SF Bay global input | `preparation/select_country_tiles.py --footprint <fine tile_grid.gpkg> --out <data_root>/processed_inputs/tiling/subsets/<case>_global_input.gpkg` | the fine tiling (`build_{england,wales,sf_bay}_fine_tiles.py`) |
| Scotland | `preparation/select_country_tiles.py --benchmark-key scotland_sepa_coastal_m --region firth_of_forth` | the SEPA benchmark (`data_catalog_validation.yml`) |

A fine tiling has its own tile ids and does not depend on the global grid.
