# SFINCS calibration: window length, the Welsh calibration tiles, the advection overshoot and the return-period test

The calibration itself (tile selection, SFINCS setup, scoring) is described in
docs/methods_04a_SFINCSvalidation.md; the coast boundary and exposure-depth studies are in
sfincs_coast_boundary.md and exposure_depth.md.

## Window test: simulated window around the peak

**Outcome:** SFINCS simulates the whole hydrographs (144 h), not a 70 h window around the peak.

Finished calibration tiles were rerun over four windows (hours around the peak, `WINDOWS_HR`):
control -34.5..35.5 (the calibration's own), late_end -34.5..72, early_start -72..35.5, full
-72..72, and every flood-model run was scored against each. On 10 tiles the full window floods
20 % more area in SFINCS, and the optimum uniform rate is 0.1 instead of 0.125 m/km. Scripts:
`sfincs_tiles/run_window_test_tile.sh`, `generate_window_test_jobs.py`, `compare_window_test.py`
(removed; in git at 7d9ba17). Outputs: `<data_root>/investigations/sfincs_window_test`
(`window_test_tiles.csv`, `window_test_runs.csv`, `window_test_pooled.csv`).

## Welsh calibration tiles (Severn Estuary, Menai Strait)

The SFINCS calibration tiles under the Severn Estuary (1852, 1853, 1854; 1866 is not a calibration
tile) and the Menai Strait (1865) were read to see whether the land-cover factor 0.35 suits the
Welsh coast. They run on DeltaDTM, not on the local lidar, so they say nothing about the local-input
DEM question (local_input_validation.md). Basis: `sfincs_comparison/_archive/before_cleanup/variant_runs_per_tile.csv`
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

## Advection overshoot: deep water against steep land

**Outcome:** SFINCS's advection term goes unstable where deep water meets steep land or rock: flow
in a pocket grows to 7.7 m/s within 30 min and single cells swing metres above and below their
neighbours. `build_elevation.py` therefore floors every pixel at local MSL - 10 m and lets the seabed
rise to the shore no steeper than 1:50 (commit 9479a49); advection stays on. Superseded for the
numerics: with the coast boundary the overshoot remains in 12 % of the return-period test's runs, and
every SFINCS run switches advection off ([sfincs_instability.md](sfincs_instability.md)).

In the finished `calibration_roughness_SFINCS` run 373 of 1,500 tiles (25 %) have active cells
peaking more than 0.5 m above the tile's highest boundary level (33,585 cells; excess p50 2.1 m,
max 11.8 m; 83 % of the cells outside island pockets). Tested on tiles 2451 (Penobscot Bay), 2238
(Pohnpei) and 2548 (6.8 m RP100 level) with the local SFINCS v2.3.0, RP100, SLR_0:

| run | cells > 0.5 m above the boundary peak, 2451 / 2238 / 2548 | stable wet cells on 2548, zsmax change p1 / p99 |
|---|---|---|
| as built | 52 / 127 / 16 (2451: 7.51 m against 2.50 m) | - |
| advection off | 0 / 2 / 0 | -0.38 / +0.20 m |
| momentum smoothing (theta 0.9) | 0 / 79 / 3 | -0.31 / +0.19 m |
| seabed floor + 1:50 slope | 6 / 6 / 0 | -0.21 / +0.05 m |

Not the cause: the start of the run (no ramp, prepended ramp and blended start all reach 7.2-7.5 m in
2451's pocket), corners of the boundary line (made boundary: 52 -> 48 cells) or the ring of boundary
cells around 2451's island (flattening the island with the mask unchanged gives 2.46 m). The deep
water was the GEBCO floor at -10 m next to rock (2451), and on 2238 DeltaDTM land pixels at -11 to
-15.8 m (a submerged reef slope the mask calls land) below a +30 m slope. With the new seabed the
flooded land changes by -2 / -235 / -10 of 5,453 / 56,989 / 2,799 pixels; the cells left over are a
small island inside a boundary-ring pocket (2451, up to 4.8 m) and cells holding a cliff shoreline
(2238, 0.5-0.8 m above the boundary peak).

## Return-period test at SLR_0

**Outcome:** the RP100 calibration holds at RP10 and RP500; the attenuation parameters stay one
value for every return period.

500 hop-0 tiles drawn from their characteristics (`rp_test_sample.py`, 12 cells of level rise x
bathtub growth x sill share) were calibrated at RP10, RP100 and RP500 at SLR_0, each with its own
levels and hydrographs, SFINCS with advection off, no volume cap. Criterion fixed beforehand: per RP
the parameter at which the pooled area bias crosses 1 (design-weighted, bootstrapped within the
cells, 5-95 %), and the CSI lost at RP10 and RP500 with the RP100 optimum.

| Variant | RP10 | RP100 | RP500 | CSI lost at RP10 / RP500 |
|---|---|---|---|---|
| eikonal_landcover (factor) | 0.319 (0.284-0.357) | 0.309 (0.277-0.348) | 0.295 (0.267-0.330) | 0 / 0 |
| eikonal_uniform (m/km) | 0.113 (0.101-0.126) | 0.109 (0.098-0.120) | 0.104 (0.096-0.115) | 0 / 0 |
| straight_line (m/km) | 0.136 (0.123-0.149) | 0.127 (0.115-0.140) | 0.120 (0.108-0.132) | 0 / 0 |

The crossing falls slightly with RP (land cover +0.010 at RP10, -0.014 at RP500 against RP100; only
the RP500 shift excludes 0), consistent with deeper water losing less level per km; the CSI-optimal
grid value (0.25, 0.1, 0.1) is the same at all three. Not tested: RP100 at SLR_1000 (TODO #75).
Outputs: `<data_root>/sfincs_rp_test/_analysis/` (`rp_factor_summary.csv`, `rp_per_tile_factors.csv`,
`rp_tile_changes.csv`, `rp_factor_comparison.png`); analysis `sfincs_tiles/compare_return_periods.py`.
