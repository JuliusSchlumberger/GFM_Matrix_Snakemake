# SFINCS instability: peak water above the boundary forcing, and advection off

**Outcome (decided 2026-12-10):** every SFINCS run uses `advection = 0`, the local-inertia equations,
with `theta` left at 1. With advection on, 182 of the return-period test's 1,500 runs (12 %) have wet
cells more than 0.5 m above the highest water level the tile is forced with, up to 10.7 m. Most are
single-cell spikes within about 1 km of the boundary, and they become more frequent the larger and
faster the forcing's tidal swing. In a local rerun of 16 tiles, advection off removes all of them on
10 of the 11 overshooting tiles where it was tested alone. On the 11th (1117, Tahiti) it leaves 7 cells
at the foot of a cliff, up to 1.46 m above the forcing, with the flood extent unchanged
([Microtidal runs](#microtidal-runs-swing--2-m)). On a tile without overshoot it changes the flood by
+0.8 % wet cells and the median peak level by +2 mm. The advection-off sweep confirms it: 18 of 1,591
runs (1.1 %) keep an over-limit cell, against 12.4 % with advection on, none with more than 0.6 % of its
flood affected ([Advection-off sweep](#advection-off-sweep-1591-tiles-rp100)).

This revisits the advection section of [sfincs_calibration.md](sfincs_calibration.md#advection-overshoot-deep-water-against-steep-land).
There, a gentler seabed (floor at local MSL - 10 m, at most 1:50 to the shore) was chosen instead and
advection stayed on. With the coast boundary ([sfincs_coast_boundary.md](sfincs_coast_boundary.md),
offset R3) the seabed rule is in every run here, and the overshoot remains.

Data: `<data_root>/investigations/sfincs_instability/`
- `rp_test_scan/`: the scan of all RP-test runs, with `summary.txt` holding every count below and
  `quicklook/` holding one figure per inspected run;
- `local_runs/`: `results.csv`, the 518 quick-look, the logs, and each local run's `sfincs.inp`,
  `sfincs.log`, `run.json` and `sfincs_map.nc`;
- `sfincs_comparison_scan/`: the same scan over the calibration sweep, plus `comparison.txt` (the
  sweep against the RP test) and `high_forcing_tiles.csv` (tiles whose forcing swing exceeds 8 m);
- `sfincs_comparison_advection_off_scan/`: the same scan over the advection-off sweep, with
  `comparison.txt` against the advection-on RP test;
- `microtidal/`: `cells.csv` and `runs.csv` (the over-limit cells of the 27 microtidal sweep runs
  against wet cells near the boundary), the local V0 and V1b runs of 7 of them laid out as
  `local_runs/`, and their quick-looks.

Code: `studies/sfincs_instability/`. Each file's docstring gives its command, and the commands are
listed under [Reproduce](#reproduce).

## Labels

- **Wet cell:** an active cell whose peak level (zsmax) lies more than 0.01 m (`huthresh`) above both
  its bed and its level at t = 0. A cell dry at t = 0 has no start level.
- **Excess:** zsmax minus the larger of the tile's highest forcing peak (over all boundary points)
  and the cell's start level.
- **Over-limit cell:** a wet cell whose excess is above 0.5 m. A **flagged run** has at least one.
- **Spike:** a cell whose zsmax differs by more than 0.3 m from the median zsmax of its wet 8
  neighbours. A single-cell or checkerboard oscillation stands out this way, while a bay that funnels
  the surge rises smoothly.
- **Kind of a flagged run:**
  - *boundary spikes*: the median |spike| at its over-limit cells is at least 0.1 m, and all of them
    lie within 1 km of a boundary point;
  - *spikes, >1 km*: spiky, but some lie farther from the boundary;
  - *smooth rise*: not spiky.
- **Forcing swing:** a boundary point's forcing peak minus its start level (local MSL), largest
  over the tile. **Rise:** the steepest forcing change per 10 min. **Peak jump:** the largest
  difference in forcing peak between neighbouring boundary points.
- **Local variants:** all at RP100, rebuilt from the RP-test tile folders.
  - **V0:** the HPC setup (theta 1, advection 1).
  - **V1a:** theta 0.9.
  - **V1b:** advection 0.
  - **V1c:** both changes.
  - **V3:** each boundary point's seed level capped at the level of its blended station hydrograph,
    with HPC numerics.
  - **V3c:** V3 with V1c's numerics.
  - **V4:** advection 0 on a seabed without `build_elevation.py`'s 1:50 slope cap (raw GEBCO below
    the MSL-10 m floor), against V0 = the sweep setup (advection 0, capped seabed).

## Return-period test scan (1,500 runs, SFINCS 2.4.0 on the HPC)

All 1,500 runs end with SFINCS status 0, and none of their logs carries a warning.
- **Flagged runs:** 182 (RP10 57, RP100 62, RP500 63) on 72 tiles. 48 of these tiles are flagged at
  all three return periods and 10 at one only.
- **Kinds of flagged run:** 127 have boundary spikes, 32 spikes reaching beyond 1 km, and 23 a smooth rise.
  - 8 tiles only ever rise smoothly: 54, 119, 243, 297, 417, 583, 771 and 796.
  - These are funnel bays or macrotidal heads, such as 583 (Mont-Saint-Michel) and 297 (Incheon).
- **Size:** a median of 14 over-limit cells per flagged run, at a median distance of 0.36 km from the
  nearest boundary point. In 130 runs all of them lie within 1 km.
  - 70 % of them are on land (bed at or above 0 m).
  - That land is a median 0.04 % of the tile's SFINCS flood area, and above 1 % in 23 runs, on tiles
    297, 517, 583, 771, 782, 824, 905, 996 and 1048. The maximum is 11.4 %, on tile 583.

**Share of runs flagged at RP100, by the tile's highest forcing peak:**

| Forcing peak (m) | ≤ 1 | 1-2 | 2-4 | 4-8 | > 8 |
|---|---|---|---|---|---|
| Runs | 33 | 157 | 214 | 79 | 17 |
| Flagged | 9 % | 1 % | 10 % | 32 % | 65 % |

**What goes with spike runs** (177 runs have over-limit spike cells, on 68 tiles):

| Forcing swing (m) | ≤ 1 | 1-2 | 2-4 | 4-8 | > 8 |
|---|---|---|---|---|---|
| Runs with spike cells | 2 % | 5 % | 11 % | 35 % | 69 % |

| Rise (m per 10 min) | ≤ 0.02 | 0.02-0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.4 | > 0.4 |
|---|---|---|---|---|---|---|
| Runs with spike cells | 1 % | 1 % | 6 % | 15 % | 25 % | 46 % |

- **Peak jumps go with spike runs, but don't place the spikes.** The share of runs with spikes rises
  with the largest peak jump: 3 % at up to 0.05 m, 97 % above 1 m. But only in 46 of the 177 runs do
  at least half the spike cells sit next to a boundary point whose peak jumps by more than 0.25 m.
  Large jumps come with large tides, so they share a cause with the spikes rather than causing them.
- **Shallow or dry boundary cells are not the cause.** The share of spike runs shows no consistent
  trend with the share of boundary cells dry at t = 0 (0-18 % across bins), nor with their
  shallowest start depth (0-15 %).
- **Same pattern as C1.** This is the overshoot found next to the boundary when the coastline cells
  themselves were forced (C1, [sfincs_coast_boundary.md](sfincs_coast_boundary.md)). The 3-cell offset
  of R3 removed that overshoot on tile 3758, which is microtidal.

## Calibration sweep (1,591 tiles, RP100)

The sweep (`sfincs_comparison`) runs SFINCS on every hop-0 calibration tile. For the 500 RP-test
tiles it adopted the RP test's RP100 runs, and their scan results are identical. The other **1,091
tiles show the same pattern** as the RP-test tiles (`compare_scans.py`):

| | RP test, RP100 | Sweep: other tiles |
|---|---|---|
| Runs flagged | 62 of 500 (12.4 %) | 100 of 1,091 (9.2 %) |
| Kinds: boundary spikes / spikes, >1 km / smooth rise | 69 / 18 / 13 % | 66 / 21 / 13 % |
| Distance of over-limit cells to the boundary, median | 0.37 km | 0.43 km |
| Flagged runs with all over-limit cells within 1 km | 71 % | 67 % |
| Flagged runs with over-limit land above 1 % of the flood | 7 (1.4 % of runs) | 16 (1.5 % of runs) |

**Share of runs flagged, by forcing swing** (runs in brackets):

| Forcing swing (m) | ≤ 1 | 1-2 | 2-4 | 4-8 | > 8 |
|---|---|---|---|---|---|
| RP test, RP100 | 1 % (84) | 5 % (190) | 13 % (152) | 36 % (58) | 69 % (16) |
| Sweep: other tiles | 0 % (244) | 3 % (499) | 13 % (239) | 40 % (91) | 83 % (18) |

By rise rate and peak jump the shares agree as closely.
- **The flagged share is lower** among the other tiles because fewer of them have energetic forcing:
  10 % of their runs swing above 4 m, against 15 % of the RP-test runs. The RP test's sample
  over-represents tiles whose level rises steeply with return period.
- **Over the whole sweep**, 162 of 1,591 runs are flagged. Their over-limit land is 201 km², 0.04 % of
  the sweep's 449,568 km² SFINCS flood area.

**Three regimes by forcing swing** (all 162 flagged sweep runs):

| Forcing swing | Flagged runs | Over-limit cells per run, median | On land | Over-limit land | Typical location |
|---|---|---|---|---|---|
| ≤ 2 m | 27 | 13 | 23 % | 2 km² | water near the boundary at the foot of steep land |
| 2-8 m | 109 | 12 | 71 % | 84 km² | channel edges near the boundary |
| > 8 m | 26 | 288 | 65 % | 114 km² | channels, often reaching beyond 1 km |

- **Microtidal (swing ≤ 2 m).** A few cells, mostly in water near the boundary where it meets steep
  land, on large domains. Advection off removes them on 6 of the 7 tiles rerun locally
  ([Microtidal runs](#microtidal-runs-swing--2-m)).
- **Moderate tides (swing 2-8 m).** The common case: checkerboard spikes where the flood front
  meets the edges of narrow channels near the boundary.
- **Macrotidal (swing above 8 m).** Overshoot on 26 of the 34 tiles. Over half the over-limit land of
  the sweep is here, and in 13 of the 20 flagged runs above 10 m it reaches beyond 1 km. On these tiles
  the forcing itself is implausible (below).

**Implausible forcing.** No real storm tide reaches 10 m above MSL; the highest, at the heads of the
Bay of Fundy and Ungava Bay, are about 9-10 m at RP100. Yet 21 sweep tiles have a forcing swing above
10 m, up to 24.1 m (tile 784, Ungava Bay). 11 of them are not in the RP test (marked new below).

| Region | Tiles, swing above 10 m |
|---|---|
| Hudson Strait, Ungava Bay, Baffin Island | 784 (new), 839, 779 (new), 771, 776 (new), 843 (new), 840 (new), 844 (new), 845, 952 (new), 782 |
| SE Alaska and northern BC fjords | 542 (new), 506, 505 (new), 509 (new) |
| Bay of Fundy | 116, 178 |
| Patagonia | 101 (new), 80 |
| Penzhina Bay | 905 |
| Korean west coast | 297 |

- **Within-tile spread.** The forcing peak varies hugely inside a tile: 1.2 to 23.7 m on 784. On 178, whose
  coast is mostly Northumberland Strait, the 47 points above 5 m all sit at the Cobequid Bay head.
- **Cause.** This is the FES2022 tide at fjord and estuary heads (TODO #33), and the product rebuild
  that fixes it is pending.
- **New ground.** The SE Alaska and BC fjords are mostly new tiles (542: Lynn Canal at 15.8 m). The
  RP test held only 506 there.
- **Between 8 and 10 m** (13 tiles) some swings are plausible: 583 (Gulf of Saint-Malo), 803 (Severn),
  529 (Cook Inlet), and 392 and 416 (King Sound, with tropical cyclones). Others need checking: 544
  (Seine), 519 (Valdez), 172 (Beagle Channel), 503 and 523 (SE Alaska), 956 and 957 (Penzhina area).
  The full list is in `sfincs_comparison_scan/high_forcing_tiles.csv`.

**What the sweep adds to the decision.** Every overshoot regime the sweep shows was in the local
rerun's test set:
- microtidal pockets: 595 and 996, and 7 more microtidal tiles rerun for this regime;
- moderate tides: 54 and 221;
- implausible macrotidal forcing: 116, 771 and 839.

Advection off removes the first two, apart from cliff-foot cells on one microtidal tile (1117). The
third needs the #33 forcing rebuild as well (839: V1c leaves 8 cells, V3c none).

## Advection-off sweep (1,591 tiles, RP100)

The sweep rerun with advection off (`sfincs_comparison`, December 2026) scanned with the same four
stages and `compare_scans.py`. Every run has SFINCS status 0 and no log warning.

| | RP test, RP100, advection on | Sweep, advection off: RP-test tiles | Sweep, advection off: other tiles |
|---|---|---|---|
| Runs flagged | 62 of 500 (12.4 %) | 7 of 500 (1.4 %) | 11 of 1,091 (1.0 %) |
| Over-limit cells per flagged run, median | 13 | 1 | 1 |
| Over-limit cells on land | 75 % | 27 % | 43 % |
| Flagged runs with over-limit land above 1 % of the flood | 7 | 0 | 0 |
| Largest excess | 10.31 m | 1.59 m | 8.82 m |

- **What remains:** 18 runs, 13 of them boundary spikes (median 0.60 km from a boundary point) and 5
  spikes more than 1 km inland, among them 1117 (Tahiti, the cliff-foot cells of the local rerun, 1.46 m)
  and 373 (9 cells, 0.97 m). Over-limit land is at most 0.54 % of a run's flood (median 0).
- **Where:** the flagged share still rises with the forcing: 13 % of the 23 runs whose forcing peaks
  above 8 m, 1-2 % below. The largest excesses sit on Labrador and Baffin Island tiles with 10-13 m
  swings: 779 (8.82 m, 2 cells), 844 (4.43 m), 784 (2.23 m); 296 has 3.23 m at one cell. The bay heads
  116, 839 and 771 (10-12 m swings) are no longer flagged.
- **Consequence:** the overshoot no longer moves the flood extent the calibration scores. The
  remaining spikes are single cells at the forcing boundary of the highest-swing tiles.

## Local rerun (9 tiles, RP100, SFINCS 2.3.0)

The models were rebuilt from the tile folders, which keep everything but the subgrid tables and
`sfincs.ini`; both are rebuilt the way the HPC build makes them. V0 reproduces the HPC runs to within
21 wet cells. 518 and 926 are controls without overshoot.

**Over-limit cells:**

| Tile | Forcing peak (m) | HPC run | V0 | V1a | V1b | V1c | V3 | V3c |
|---|---|---|---|---|---|---|---|---|
| 54 | 4.6 | 149 | 138 | 144 | **0** | 0 | | |
| 221 | 6.5 | 102 | 115 | 73 | **0** | 0 | | |
| 595 | 0.5 | 36 | 57 | 0 | **0** | 0 | | |
| 996 | 0.7 | 82 | 93 | 0 | **0** | 0 | | |
| 116 | 18.8 | 92 | 91 | | | 0 | | |
| 771 | 13.6 | 225 | 223 | | | 0 | 16 (8.2 m forcing) | 0 |
| 839 | 20.1 | 305 | 328 | | | 8 | 396 (8.9 m forcing) | 0 |
| 518, 926 | 4.6, 1.4 | 0 | 0 | 0 | 0 | 0 | | |

**Change against V0 on the tiles where it was tested alone** (wet cells, and the zsmax change on
cells wet in both runs):

| Tile | V1a: wet cells | V1a: median zsmax | V1b: wet cells | V1b: median zsmax | V1b: \|zsmax change\| p99 |
|---|---|---|---|---|---|
| 518 | -2,809 (-1.6 %) | -7.8 mm (83 % of cells lower) | **+1,324 (+0.8 %)** | **+1.7 mm** | 0.06 m |
| 221 | -311 (-0.3 %) | -4.1 mm | +245 (+0.2 %) | 0.0 mm | 0.37 m |
| 54 | -923 (-1.4 %) | -3.0 mm | -13 (0.0 %) | 0.0 mm | 0.52 m |
| 996 | -96 (-0.1 %) | 0.0 mm | -31 (0.0 %) | 0.0 mm | 0.02 m |
| 595 | -37 (-0.1 %) | 0.0 mm | +14 (0.0 %) | 0.0 mm | 0.01 m |
| 926 | -1 | 0.0 mm | 0 | 0.0 mm | 0.01 m |

- **Where V1b adds flooding on 518:** 58 % of its 1,330 added cells border the V0 flood (8
  neighbours). The largest added patch is 106 cells along one creek
  (`local_runs/quicklook_518_numerics.png`). Why water reaches further up creeks without advection is
  not explained.
- **Run time:** V1b runs 6-12 % faster than V0 on the five larger tiles. Two runs shared the PC at a
  time, so the timings are rough.
- **Tile 839 needs two fixes.** Its 8 cells left in V1c sit under a 20 m forcing, and the forcing cap
  removes them (V3c). Capping alone, with advection on, leaves overshoot on the macrotidal tiles: V3
  has 16 cells on 771 and 396 on 839, up to 4.3 and 3.7 m above the forcing.

## Microtidal runs (swing ≤ 2 m)

27 of the sweep's 1,017 runs with a forcing swing up to 2 m are flagged.

**The same mechanism, with fewer chances.** Over-limit cells per 10,000 boundary cells, over all
1,591 sweep runs, rise smoothly with the forcing swing:

| Forcing swing (m) | ≤ 1 | 1-2 | 2-4 | 4-8 | > 8 |
|---|---|---|---|---|---|
| Over-limit cells per 10,000 boundary cells | 0.4 | 2.4 | 5.2 | 42 | 210 |

- **Long boundaries.** Microtidal runs are flagged mainly where the boundary is long. Flagged ones have a
  median of 12,200 boundary cells, unflagged ones 2,000. Among the 1-2 m runs the flagged share is:

  | Boundary cells | ≤ 2,000 | 2,000-5,000 | 5,000-10,000 | > 10,000 |
  |---|---|---|---|---|
  | Flagged share (runs) | 0.9 % (322) | 1.1 % (177) | 4.5 % (112) | 19 % (78) |

- **The forcing is smooth.** Medians are a rise of 0.08 m per 10 min and a peak jump of 0.035 m between
  neighbouring boundary points, so the #33 rebuild does not touch these runs.

**Where the cells are** (`describe_overlimit_cells.py`): the 719 over-limit cells against the 52,168
wet cells no further from the boundary than the run's furthest over-limit cell (up to 2,000 sampled
per run).

| | Over-limit cells | Wet cells near the boundary |
|---|---|---|
| Wet at t = 0 | 66 % | 80 % |
| Distance to the boundary ring, median | 3.6 cells | 2.0 cells |
| Within 2 cells of an inactive cell | 1 % | 20 % |
| A neighbour more than 3 m higher | 57 % | 43 % |
| Relief of the 30 m elevation inside the cell above 5 m | 27 % | 12 % |
| Lowest subgrid level below -9.5 m (the seabed floor) | 2.8 % | 3.2 % |

The over-limit cells lie at steeper beds than their surroundings. The deep floor of the seabed rule is
not the cause. They fall into three kinds:
- **Water near the boundary** (18 runs, 560 cells). Mostly wet at t = 0, 2-4 cells from the boundary,
  at the foot of steep land; 157 (Laguna Madre) and 581 (Baltic) are exceptions on gentle beds. The
  largest single excesses, 4.6-6.1 m, sit one cell from the boundary (157, 1029, 996, 684). Examples:
  1029 Aleutians, 996 Kerguelen, 595 Croatia, 574 Norway, 980 New Caledonia.
- **A pit dry at t = 0** (1034, Pohnpei; 110 cells). A basin down to -9 m, 4-16 cells from the
  boundary, that fills during the event and stands up to 1.73 m above a flat 2.04 m forcing. Pohnpei
  was also the reef-slope case of the earlier test (tile 2238 on the old grid).
- **Cliff foot inland** (8 runs, 49 cells: 373, 1141, 1048, 1117, 336, 310, 423, 368). Dry at t = 0,
  5-10 cells from the boundary, with a neighbour 5-30 m higher, along narrow creeks or at the head of
  inlets.

**Local rerun of 7 of them** (V0 and V1b, as in [Local rerun](#local-rerun-9-tiles-rp100-sfincs-230)).
All seven are steep islands:

| Tile | Place | Kind | HPC run | V0 | V1b | Largest excess, V0 → V1b | Wet cells, V1b against V0 |
|---|---|---|---|---|---|---|---|
| 1029 | Aleutians | water near the boundary | 89 | 86 | **0** | 6.45 → 0.00 m | +7 / -20 |
| 980 | New Caledonia | water near the boundary | 33 | 30 | **0** | 3.96 → 0.01 m | +34 / -5 |
| 1018 | Amami Islands | water near the boundary | 19 | 27 | **0** | 3.80 → 0.00 m | +2 / -5 |
| 1034 | Pohnpei | pit | 110 | 110 | **0** | 1.73 → 0.30 m | +3 / -11 |
| 1141 | Macquarie Island | cliff foot | 10 | 10 | **0** | 1.13 → 0.48 m | 0 / -2 |
| 1048 | Tokara Islands | cliff foot | 3 | 3 | **0** | 1.19 → 0.06 m | 0 / -1 |
| 1117 | Tahiti | cliff foot | 3 | 3 | **7** | 0.91 → 1.46 m | 0 / 0 |

The numbers in the HPC run, V0 and V1b columns are over-limit cells.

- **Water near the boundary and the pit: removed.** With advection on, water entering a pocket or pit
  carries its momentum on and lifts the level above the forcing. With local inertia it settles at the
  forcing level: in V1b the 1034 pit peaks at 2.02 m (a few cells at its cliff edge up to 2.33 m),
  against 2.5-3.8 m in V0
  (`microtidal/quicklook/quicklook_variant_overshoot.png`). 595 and 996 in the earlier rerun behave
  the same way.
- **Cliff foot: mostly removed, not on 1117.** On 1141 the same kind of cell stays 0.48 m above the
  forcing with advection off, just under the limit. On 1117 advection off raises 7 cells over the
  limit, against 3 with it on. These cells sit at the head of two inlets under a 25-30 m cliff, 9-17
  cells from the boundary.
  - SFINCS reads a cell's level from its water volume through a 20-step table, and these cells are
    mostly cliff: the table's first step spans 0.4-5.7 m of level.
  - In V1b they hold 0.1-0.7 m more water (as depth over the cell) than at the forcing level, and that
    water stands up to 1.5 m higher.
  - The flood extent does not change, because the cells lie below the forcing peak and are wet either
    way. Over-limit area: 0.1 km².
  - Why local inertia piles water into them is not resolved: the map output holds only the peak.
  - The earlier test left the same kind of cell on Pohnpei with advection off: 2 cells, 0.5-0.8 m above
    the forcing ([sfincs_calibration.md](sfincs_calibration.md#advection-overshoot-deep-water-against-steep-land)).

## Seabed slope cap (23 tiles, RP100, advection off)

The 1:50 cap on the seabed (`MAX_SEABED_SLOPE`, sfincs_tiles/build_elevation.py:39) was added against
the advection overshoot. With advection off, the test asks whether it still does anything. Tiles: the 18
flagged in the advection-off sweep plus 5 controls, rebuilt from `sfincs_comparison` and run on the HPC
(SFINCS 2.4.0). Without the cap the seabed is 2.6-3.0 m lower at the median subgrid pixel and up to
9.3 m lower near the shore; ~100,000 seabed pixels per tile were raised by the cap.

- **Reproduction:** every rebuilt capped subgrid matches the kept one to 0.0 mm, and V0 matches the
  HPC sweep run on every tile (median dz 0, p99 below 2e-6 m).
- **Flood:** unchanged. Gained plus lost wet cells are at most 10 per tile, except 845 (+49/-17 of
  171,205); median dz is 0 on every tile and p99 at most 0.025 m. The wet-on-land count drops on some
  tiles (1093 -4.6 %, 1117 -5.4 %) only because "land" is bed level ≥ 0 and the uncapped bed is lower;
  the wet cells themselves are the same.
- **Overshoot, all 23 tiles:** over-limit cells 39 (V0) to 103 (V4), over-limit spike cells 27 to 57.
  - *Better (4):* 373 (9 cells, max 0.97 m to 2 cells, 0.63 m), 779 (max 8.8 to 7.2 m), 784 (2.2 to
    1.7 m), 844 (4.4 to 3.5 m): the 10-13 m swing tiles; the peak excess drops, but the count of
    over-limit cells does not change.
  - *Worse (8):* 845 (max 1.6 to 8.3 m), 930 (1 to 41 cells), 635 (1 to 13), 1117 (7 to 21, max 1.5 to
    1.8 m), 996 (0 to 2, 1.25 m), 985 (0.8 to 1.3 m), 1093 (1 to 2, spikes 5 to 18), 601 (1 to 3).
  - *Mixed (1):* 368 (4 to 2 cells, max 0.69 to 0.83 m).
  - *Unchanged (10):* 54, 221, 296, 310, 423, 518, 541, 926, 986, 1054 (excess changes ≤ 0.06 m,
    same count).
- **Verdict:** keep the cap. Without advection it no longer prevents a systematic instability, but
  removing it adds more spikes than it takes away and leaves the flood the SFINCS comparison scores
  unchanged. It stays as a stabilising choice for the steep, poorly resolved GEBCO shelf, not as a fit.

## Why advection, and why off

- **What advection does.** The advection term carries momentum along with the flow. Where a fast,
  large tidal rise drives water through narrow channels and across wet/dry fronts near the boundary,
  this term grows and the levels oscillate. Overshoot rises with forcing swing and rise rate, and is
  absent on tiles with a small tide, which fits this mechanism.
- **What local inertia keeps.** Advection 0 keeps local acceleration, the water-surface slope and bed
  friction (Bates et al. 2010). This is the regime of a storm tide rising over hours and spreading
  over floodplains on 120 m cells: subcritical, gradually varied flow. de Almeida & Bates (2013) found
  the approximation accurate below Froude numbers of about 0.5.
- **What it loses.** Momentum-driven reach such as run-up, jets through inlets and overtopping. At
  120 m these features are not resolved anyway. The eikonal model calibrated against SFINCS has no
  momentum at all, so local inertia is the closer reference.
- **Why not theta.** Theta 0.9 is numerical damping of the momentum flux (de Almeida et al. 2012),
  with no physical meaning. Here it leaves the overshoot on 54 and 221, and on a clean tile it
  removes 1.6 % of the flooded area.
- **Why not `advlim` or viscosity.** `advlim`, a cap on the advection term, would need a value
  without a physical basis. Raising viscosity to damp spikes would be a fitting device.
- **A departure from the default.** hydromt-sfincs writes `advection = 1` by default, so the methods
  state the choice.

References:
- Bates, P. D., Horritt, M. S. and Fewtrell, T. J. (2010), *J. Hydrol.* 387, 33-45.
- de Almeida, G. A. M., Bates, P., Freer, J. E. and Souvignet, M. (2012), *Water Resour. Res.* 48, W05528.
- de Almeida, G. A. M. and Bates, P. (2013), *Water Resour. Res.* 49, 4833-4844.

## Limits

- **Coverage:** RP100 only and 16 tiles (9, plus 7 microtidal). V1b alone was not run on 116, 771 and
  839; there only V1c and V3c were, so "advection off is enough" is inferred.
- **Cliff-foot residue:** with advection off, 5 of 1,591 sweep runs have over-limit cells more than
  1 km from the boundary (1117 among them); none affects more than 0.6 % of its flood.
- **Seabed slope:** the cap was tested on 23 tiles at RP100 only, all with advection off.
- **SFINCS version:** the local runs used SFINCS 2.3.0 and the HPC uses 2.4.0. V0 matches the HPC to
  within 21 wet cells, so the versions agree on this setup.
- **Spike measure:** a spike stands out from its wet neighbours. A level cell at a sharp terrain step
  can count as one too, so V1b still has spike cells, though none over the limit.
- **Before release:** the eikonal comparison has to be rerun on the new SFINCS runs.

## Reproduce

Commands run from `studies/sfincs_instability/`.

Scan, in the gfm env (`--out-dir` defaults to `<study>/rp_test_scan`):

```bash
python scan_overshoot.py scan --workers 8
python scan_overshoot.py flagged
python scan_overshoot.py features
python scan_overshoot.py summarize
python plot_overshoot_run.py RP100/839 RP100/583 RP100/595 RP500/297 RP500/119 RP100/996 RP100/116 RP10/116
```

The sweep: the same four stages with `--base-dir-name sfincs_comparison` (output defaults to
`<study>/sfincs_comparison_scan`), then:

```bash
python compare_scans.py --base-dir-name sfincs_comparison
# advection-off sweep: the four stages and compare_scans.py with --out-dir / --scan-dir
#   <study>/sfincs_comparison_advection_off_scan
python plot_overshoot_run.py RP100/784 RP100/503 RP100/1029 RP100/157 --base-dir-name sfincs_comparison
```

Local rerun, with models in scratch (about 0.4 GB per tile):

```bash
python rebuild_local_models.py RP100/54 RP100/221 ... --models-dir <scratch>/models   # hydromt-sfincs-dev
python local_numerics_test.py variants RP100/54:V0,V1a,V1b,V1c ... RP100/839:V0,V1c,V3,V3c --models-dir <scratch>/models
python local_numerics_test.py run <scratch>/models/RP100_*/V* --models-dir <scratch>/models --sfincs-exe <sfincs.exe>
python local_numerics_test.py evaluate --models-dir <scratch>/models
python plot_numerics_difference.py RP100/518 --models-dir <scratch>/models
```

Microtidal runs (`--scan-dir` defaults to `<study>/sfincs_comparison_scan`). The local steps are as
above: `rebuild`, `variants` and `evaluate` take `--base-dir-name sfincs_comparison`, and `evaluate` takes
`--out-dir <study>/microtidal`:

```bash
python describe_overlimit_cells.py --base-dir-name sfincs_comparison --max-swing-m 2 --out-dir <study>/microtidal
python rebuild_local_models.py RP100/1141 RP100/1048 RP100/1034 RP100/1018 RP100/1117 RP100/1029 RP100/980 --base-dir-name sfincs_comparison --models-dir <scratch>/models
python local_numerics_test.py variants RP100/1141:V0,V1b ... RP100/980:V0,V1b --base-dir-name sfincs_comparison --models-dir <scratch>/models
python plot_variant_overshoot.py RP100/1117 RP100/1034 RP100/1029 RP100/1141 --models-dir <scratch>/models --out-dir <study>/microtidal/quicklook
```

Seabed without the slope cap (V4 against V0, both advection off): the 18 tiles flagged in the
advection-off sweep and the controls 518, 926, 54, 221 and 996. On the HPC,
`python hpc/harness.py run --plan hpc/plans/seabed_slope_test.yml` runs them (`seabed_slope_jobs.py`:
models in `<study>/seabed_slope/models`, `<study>/seabed_slope/results.csv`). Locally, `rebuild` and
`variants` run in hydromt-sfincs-dev, `evaluate` with `--out-dir <study>/seabed_slope`:

```bash
TILES="779 844 296 784 845 1117 373 985 423 368 541 635 986 1093 601 310 1054 930 518 926 54 221 996"
python rebuild_local_models.py $(for t in $TILES; do echo RP100/$t; done) --base-dir-name sfincs_comparison --models-dir <scratch>/models
python local_numerics_test.py variants $(for t in $TILES; do echo RP100/$t:V0,V4; done) --base-dir-name sfincs_comparison --models-dir <scratch>/models
python local_numerics_test.py run <scratch>/models/RP100_*/V0 <scratch>/models/RP100_*/V4 --models-dir <scratch>/models --sfincs-exe <sfincs.exe>
```

V3 rebuilds the forcing from the storm-tide product named in the test's resolved config. It stops if
the rebuild differs from the kept `sfincs.bzs` by more than 2 mm, which happens once the product or
`build_coast_forcing` has changed.
