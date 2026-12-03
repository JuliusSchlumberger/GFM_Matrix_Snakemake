# SFINCS calibration: window length and the Welsh calibration tiles

The calibration itself (tile selection, SFINCS setup, scoring) is described in
docs/methods_04a_SFINCSvalidation.md; the coast boundary and exposure-depth studies are in
`sfincs_tiles/findings_coast_boundary.md` and `sfincs_tiles/findings_exposure_depth.md`.

## Window test: simulated window around the peak

**Outcome:** SFINCS simulates the whole hydrographs (144 h; 240 h on 105 tiles whose stations
carry +-120 h series), not a 70 h window around the peak.

Finished calibration tiles were rerun over four windows (hours around the peak, `WINDOWS_HR`):
control -34.5..35.5 (the calibration's own), late_end -34.5..72, early_start -72..35.5, full
-72..72, and every flood-model run was scored against each. On 10 tiles the full window floods
20 % more area in SFINCS, and the optimum uniform rate is 0.1 instead of 0.125 m/km. Scripts:
`sfincs_tiles/run_window_test_tile.sh`, `generate_window_test_jobs.py`, `compare_window_test.py`
(removed; in git at 7d9ba17). Outputs: `<data_root>/calibration_window_test`
(`window_test_tiles.csv`, `window_test_runs.csv`, `window_test_pooled.csv`).

## Welsh calibration tiles (Severn Estuary, Menai Strait)

The SFINCS calibration tiles under the Severn Estuary (1852, 1853, 1854; 1866 is not a calibration
tile) and the Menai Strait (1865) were read to see whether the land-cover factor 0.35 suits the
Welsh coast. They run on DeltaDTM, not on the local lidar, so they say nothing about the local-input
DEM question (local_input_validation.md). Basis: `calibration_roughness_SFINCS/variant_runs_per_tile.csv`
from the 70 h window and the sweeps solver. The rows of 1852 and 1854 cannot be reproduced from
disk; for 1853 and 1865 the fast-marching solver gives values within ~0.01.

CSI of `eikonal_landcover_cap` by friction factor:

| tile | 0.25 | 0.3 | 0.35 | 0.4 | 0.5 | 0.6 | 0.8 |
|---|---|---|---|---|---|---|---|
| 1852 (Severn) | 0.760 | 0.775 | 0.783 | 0.795 | 0.813 | 0.836 | 0.852 |
| 1853 (Severn) | 0.800 | 0.823 | 0.839 | 0.848 | 0.869 | 0.857 | 0.811 |
| 1854 (Severn) | 0.745 | 0.755 | 0.762 | 0.778 | 0.799 | 0.850 | 0.842 |
| 1865 (Menai) | 0.903 | 0.911 | 0.915 | 0.918 | 0.912 | 0.897 | 0.854 |

On all four the CSI peaks above 0.35 (0.4-0.8). With the uniform rate (`eikonal_uniform`, CSI /
bias) the CSI rises and falls and the bias falls monotonically through 1 as the rate grows, as
expected: peaks at 0.2 m/km (1852: 0.867 / 1.02), 0.125 (1853: 0.852 / 0.94), 0.3 (1854: 0.835 /
0.91) and 0.2 (1865: 0.914 / 0.99); `eikonal_uniform_cap` stays within 0.01-0.03 CSI of these.

The capped land-cover variant's bias instead rises with the factor (1852: 0.87, 0.89, 0.92, 0.94,
0.93, 0.93, 0.91 for 0.25-0.8), while the uncapped `eikonal_landcover` falls monotonically (1.28,
1.24, 1.16, 1.12, 1.04, 0.99, 0.91); 1853 and 1854 behave like 1852, 1865 shows almost no
difference. Mechanism: the storm-volume cap (`event_volume.VolumeCap`) trims each coast-connected
patch to the volume that can enter through its boundary ring during the hydrograph, dropping the
most attenuated cells first. These tiles are mostly low-roughness land (Copernicus LC100 via
`lu_to_roughness_lookup.csv`: 1852 grassland 38.9 % (n 0.034) and cropland 9.9 % (n 0.037); 1853
cropland 49.6 % and grassland 19 %; 1854 cropland 39.1 % and grassland 13.5 %; 1865 open sea
76.6 % (n 0.02) and grassland 15.4 %). At a low factor the plume spreads far over the flat Severn
lowlands and exceeds the inflow budget, so the cap trims flooded area; at a higher factor friction
already limits the volume and the cap trims less. Production never enables the cap
(`simulation.flooding.volume_cap.enabled: false`) and runs the uncapped land-cover variant.

Tile 1853 under the fast-marching solver: uncapped `eikonal_landcover` peaks at factor 0.5 (CSI
0.867, bias 0.91) against 0.829 (bias 1.03) at 0.35; uncapped `eikonal_uniform` peaks at the
production rate 0.125 m/km (0.852). A population-level aggregate from the same CSV mixed solvers
and deleted tiles and is not usable.
