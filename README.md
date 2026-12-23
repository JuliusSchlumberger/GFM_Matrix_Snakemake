# GFM - Global Flood Model

GFM maps coastal flood hazard and exposure worldwide. It extends the Aqueduct coastal-flooding
method (Deltares) to a global tile grid: for each coastal DeltaDTM tile it prepares elevation,
land/water mask, friction and storm-tide boundary inputs, solves a friction-weighted eikonal
equation (fast marching, water stopping at dry ground) for flood depth per return period and
sea-level-rise level, merges the tiles into 5-degree chunks, and derives population exposure,
adaptation pathways and validation scores against national flood maps. A separate sub-pipeline calibrates the eikonal
friction against the hydrodynamic model SFINCS.

![Fast-marching eikonal solver: water spreads highest level first and stops at the first dry cell](docs/eikonal_example_fast_marching.png)

## What it produces

| Output | Resolution | Location (`<run_root>` = `<data_root>/main_production__eikonal_landcover_best_per_tile`; all: [layout](docs/layout.md)) |
|---|---|---|
| Flood depth per tile and per 5° chunk | ~30 m (1 arcsec, DeltaDTM grid) | `<run_root>/model_outputs/`, `<run_root>/merged_results/chunks/` |
| Exposure fractions (shares of each cell's 30 m land pixels flooded, beyond the defence, outside the design floodplain) | ~1 km (30 arcsec) | `<run_root>/merged_results/chunks/exposure_fractions/` |
| Exposed population and expected annual impact | country / WRI geographic unit | `<run_root>/merged_results/exposure/` |
| Adaptation pathways, tipping points, figures | country / continent / global | `<data_root>/figures/main_production__eikonal_landcover_best_per_tile/` |
| Validation scores (HR, FAR, CSI, bias) | per benchmark region | `<run_root>/validation/` |

Flood depth rasters store int16 centimetres (nodata 32767, band scale 0.01, so GIS shows metres);
in code, read them in metres with `merge.open_depth`.

Scenarios: return periods 2, 5, 10, 25, 50, 100, 250, 500 and 1000 years; sea-level-rise levels
-1.0, 0, 0.5, 1.0, 1.5, 2.0 and 2.5 m on top of present-day storm tide (`boundary_conditions.storm_tide_source`:
the gauge-corrected GTSM-ERA5 + FES product, or COAST-RP), with spatial fingerprints
from the IPCC AR6 projections (`boundary_conditions.slr_projection`, default SSP2-4.5) without
vertical land motion. The analysis adds AR6 land motion at each SSP pathway's year (`land_motion`).
Population change follows the SSP projections to 2100.

## Quick start

The pipeline reads the input datasets listed in [docs/data.md](docs/data.md) from one data root
(several TB for the global grid, needed in full even for the smallest scenario). There is no
bundled sample data; the unit tests run without data. Commands are bash (Git Bash on Windows,
see [docs/install.md](docs/install.md)).

```
git clone <repo_url> gfm && cd gfm
conda env create -f environment.yml          # creates the `gfm` env
conda activate gfm
cp snakemake_workflow/config/config_local.yml.example snakemake_workflow/config/config_local.yml
#   set paths.root (<data_root>) and paths.code_root (this checkout)
pytest                                       # checks the install, no data needed
```

With the data in place, the smallest real scenario is the Bangkok / Chao Phraya case study
(9 tiles, all return periods and sea-level-rise levels). The sequence, with the hop-by-hop
simulate commands and the exposure and plot scripts, is
[docs/running.md §4](docs/running.md#4-bangkok--chao-phraya-case-study):

```
python preparation/run_preparation.py        # global inputs, once
python snakemake_workflow/scripts/materialize_configs.py bangkok_chao_phraya
export GFM_CONFIG_PATH=snakemake_workflow/config/bangkok_chao_phraya_materialized.yml
CASE=<data_root>/case_studies/bangkok/chao_phraya/global_input/bangkok_chao_phraya_domain.gpkg
SUBSET=<data_root>/processed_inputs/tiling/subsets/bangkok_chao_phraya.gpkg
python preparation/select_country_tiles.py --footprint $CASE --out $SUBSET   # tile subset
snakemake preprocess --cores 3 --resources mem_mb=8000
snakemake simulate --cores 3
snakemake postprocess --cores 3
python case_studies/bangkok/compute_bangkok_case_exposure.py --config $GFM_CONFIG_PATH --case-polygon-gpkg $CASE
```

The full global grid runs on a SLURM cluster: [docs/hpc.md](docs/hpc.md).

## Repository layout

| Directory | Contents |
|---|---|
| `src/` | shared library: tiling, eikonal solver, merging, exposure, validation |
| `preparation/` | global inputs: tile grid, boundary conditions, DeltaDTM mosaics |
| `snakemake_workflow/` | Snakemake rules and scripts, configs, HPC job generators |
| `analysis/` | exposure, adaptation pathways, figures |
| `case_studies/` | Bangkok / Chao Phraya and global deltas ([docs/running.md](docs/running.md)) |
| `studies/` | research outside the pipeline (boundary forcing, adaptation measures); data under `<data_root>/investigations/` |
| `validation/` | comparison with national flood maps and the SF Bay benchmark |
| `sfincs_tiles/` | SFINCS calibration of the eikonal friction (cluster) |
| `hpc/` | cluster front door `gfm_hpc.py`, core-budget harness and its plans, progress monitors `monitor/` ([docs/hpc.md](docs/hpc.md)) |
| `tests/` | pytest suites |
| `docs/` | methods, data, install, running and HPC guides |
| `profiles/` | Snakemake profile loaded by default |

## Configuration

Settings are layered; later files override earlier ones:

1. `snakemake_workflow/config/config.yml`: every pipeline setting (tracked).
2. `config_local.yml`: this machine's `paths.root` and `paths.code_root` (gitignored; copy the
   `.example`).
3. `<scenario>.yml` (tile set, outputs, scenario scope; the model follows `config.yml`),
   merged into `<scenario>_materialized.yml` by
   `snakemake_workflow/scripts/materialize_configs.py` and selected with `GFM_CONFIG_PATH`.
4. On a cluster: `config_hpc.yml` (gitignored; copy `config_hpc.example.yml`) holds every site
   value: cluster paths, interpreters, container, account and job resource profiles. Jobs are
   written and submitted through `hpc/gfm_hpc.py`. See [docs/hpc.md](docs/hpc.md).

`profiles/default/config.yaml` makes Snakemake re-run a job only when its inputs, parameters or
software environment change, not when a script is edited.

## Documentation

- [docs/install.md](docs/install.md): environments (`gfm`, `hydromt-sfincs-dev`) and tests
- [docs/data.md](docs/data.md): input datasets, versions, sources, licences and access
- [docs/layout.md](docs/layout.md): the data root layout, run roots and tile subsets
- [docs/running.md](docs/running.md): preparation, the Snakemake DAG, analysis, validation
- [docs/hpc.md](docs/hpc.md): running on a SLURM cluster
- Methods: [tile processing and water levels](docs/methods_01_tile_processing_and_waterlevels.md),
  [flood depth](docs/methods_02_flood_depth.md),
  [SFINCS validation](docs/methods_04a_SFINCSvalidation.md),
  [national map validation](docs/methods_04b_MapsValidation.md)
- [CONTRIBUTING.md](CONTRIBUTING.md), [CITATION.cff](CITATION.cff), [LICENSE](LICENSE)

## Citation and licence

Cite the software with [CITATION.cff](CITATION.cff); a DOI will be added at the first release.

The code is released under the [MIT licence](LICENSE). Documentation, figures and model outputs
are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Input datasets
keep their own licences ([docs/data.md](docs/data.md)).
