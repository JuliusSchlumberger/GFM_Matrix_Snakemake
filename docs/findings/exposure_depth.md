# Findings: exposure and depth reliability of the eikonal against SFINCS

Assessment on the existing 1000-tile SFINCS calibration
(RP100, earlier storm-tide forcing, COAST-RP seeding with knn 15 / power 2). Friction factors are the
effective factors of those runs (12 = 0.4 per metre x 30 m). No damage curves: the depth question is
how reliably the eikonal depth matches SFINCS within 10, 20 and 50 cm, per depth class, which bounds
the resolution of a depth-damage curve the model can support (user, 2026-11-09).

Terms:
- **both-wet cells:** 30 m subgrid cells on SFINCS-active land that both models flood (> 0.10 m,
  `exposure.exceedance_threshold_m`); the Voronoi core of each tile (dedup), so overlaps count once.
- **within tau:** share of both-wet cells with |eikonal depth - SFINCS depth| <= tau.
- **same-bin share:** share of both-wet cells whose two depths fall in the same depth bin of a given
  width; it depends on where the bin edges fall, which the tolerance form does not.
- **depth class:** the SFINCS depth of the cell, the reference.

## Stage 0: from the result files only

`exposure_depth.py stage0` (removed; in git at 75ab7af); tables and figures in
`<data_root>/investigations/exposure_depth/stage0/`.
Depths are stored as a 0.1 m joint histogram, so a cell pair's difference is known only to within a
bin. The estimate assumes depths uniform within their bins (checked against Monte Carlo); the
brackets are the bounds the binning allows. Exact values come from stage 1.

Pooled, friction factor 12 (189 M both-wet cells, 969 tiles with any):

| tolerance | within (estimate) | bounds |
|---|---|---|
| 10 cm | 0.31 | 0.18-0.43 |
| 20 cm | 0.52 | 0.43-0.60 |
| 30 cm | 0.66 | 0.60-0.72 |
| 50 cm | 0.83 | 0.80-0.86 |

Bias (eikonal - SFINCS) +0.03 m, RMSE 0.52 m (exact, from the sufficient statistics). Same-bin
shares: 0.18 (0.1 m bins), 0.48 (0.2 m classes), 0.40 (0.3 m), 0.55 (0.5 m bins).

By SFINCS depth class (within 20 / 50 cm; bias and MAE from bin centres):

| SFINCS depth | share of cells | bias | MAE | within 20 cm | within 50 cm |
|---|---|---|---|---|---|
| 0.1-0.3 m | 8 % | +0.34 m | 0.35 m | 0.50 | 0.75 |
| 0.3-0.5 m | 10 % | +0.20 m | 0.29 m | 0.56 | 0.83 |
| 0.5-1 m | 27 % | +0.05 m | 0.28 m | 0.51 | 0.84 |
| 1-1.5 m | 22 % | -0.07 m | 0.28 m | 0.51 | 0.82 |
| 1.5-2 m | 15 % | -0.13 m | 0.27 m | 0.51 | 0.83 |
| 2-3 m | 14 % | -0.19 m | 0.26 m | 0.51 | 0.85 |
| > 3 m | 4 % | not resolved by the histogram | | | |

Reading:
- The error is about 0.27 m MAE in every class: an absolute error, not one proportional to depth.
  Relative to depth it is largest in the shallow classes, which matter most for damage curves.
- The bias turns with depth: the eikonal is too deep where SFINCS is shallow (+0.34 m at 0.1-0.3 m)
  and too shallow where SFINCS is deep (-0.19 m at 2-3 m), a compression of the depth range.
- Tile medians are better than the pooled curve (tile median within 20 cm ~0.72 against 0.52
  pooled): the large, heavily flooded tiles agree less (X1).
- The tolerance shares peak at friction factor 9, not 12 (within 20 cm 0.53 vs 0.52; within 50 cm
  0.83 vs 0.83): the depth-optimal factor is close to the extent-optimal one. Not re-tuned.

Gate 0: pooled within 50 cm is 0.83 (> 0.6), so the depth question stays open and stage 1 runs.
Dropped for the next stage: nothing. Not answerable from the result files: the 10 cm share
(the bins are as wide as the tolerance) and where the disagreement sits (fringe vs deep, handoff
0.4: the files hold depths only for both-wet cells). Both come from the stage-1 raster pass.

## Stage 1: population-weighted agreement, one raster pass (friction factor 12)

`exposure_depth_pass.py select | pass`, `exposure_depth.py report`; outputs in
`<data_root>/investigations/exposure_depth/stage1/`. Subset: 92 tiles with SFINCS flooding, 25 per tile
density class (people per km2 of tile land), all 14 tiles above 1000/km2, plus two SF Bay
tiles (728, 817) and one Bay of Fundy tile (891); no calibration tile covers the Severn. Population per subgrid pixel = WorldPop count x pixel
area / cell area (a full cell sums to its count within 1 %, test). Density classes below are those
of the WorldPop cell each pixel lies in. Depth differences are exact (1 cm bins).

Extent, pooled over the subset (HR = hit rate, FAR = false-alarm ratio, exposure bias = eikonal /
SFINCS flooded area or population):

| cell density | CSI area | CSI population | HR population | FAR population | exposure bias population |
|---|---|---|---|---|---|
| < 10 /km2 | 0.80 | 0.77 | 0.88 | 0.13 | 1.01 |
| 10-100 | 0.74 | 0.74 | 0.85 | 0.14 | 0.98 |
| 100-1000 | 0.73 | 0.73 | 0.78 | 0.09 | 0.85 |
| > 1000 | 0.71 | 0.60 | 0.74 | 0.24 | 0.97 |
| all | 0.77 | 0.64 | 0.75 | 0.19 | 0.93 |

- Population weights agree with area weights up to 1000 people/km2. In the densest class the
  population-weighted CSI drops to 0.60 (area 0.71): the eikonal floods densely populated cells
  SFINCS keeps dry (FAR 0.24) and misses others (HR 0.74); the two errors nearly cancel in the
  total (exposure bias 0.97), so totals hide them.
- Exposed population per tile is within a factor 2 of SFINCS for 84 % of the 83 tiles with any
  exposure (X5); the misses are mostly overestimates on tiles with little exposure, the largest
  tiles lie close to 1:1.
- Disagreement is not fringe-dominated: a third of the eikonal-only area (33 %; 25 % of its
  population) has eikonal depth < 0.3 m, and 36 % of the SFINCS-only area (34 %) SFINCS depth
  < 0.3 m. The 100 m population check (handoff 1.4) is dropped.

Depth on both-wet cells, exact (area-weighted / population-weighted):

| SFINCS depth | bias | MAE | within 10 cm | within 20 cm | within 50 cm | P90 abs |
|---|---|---|---|---|---|---|
| 0.1-0.3 m | +0.29 / +0.32 m | 0.31 / 0.35 m | 0.37 / 0.44 | 0.55 / 0.62 | 0.76 / 0.80 | 0.88 / 1.08 m |
| 0.3-0.5 m | +0.13 / +0.15 | 0.25 / 0.29 | 0.36 / 0.37 | 0.61 / 0.63 | 0.85 / 0.88 | 0.72 / 0.77 |
| 0.5-1 m | -0.03 / -0.08 | 0.24 / 0.30 | 0.33 / 0.27 | 0.54 / 0.45 | 0.88 / 0.85 | 0.54 / 0.60 |
| 1-1.5 m | -0.16 / -0.28 | 0.29 / 0.37 | 0.30 / 0.20 | 0.49 / 0.34 | 0.81 / 0.69 | 0.70 / 0.78 |
| 1.5-2 m | -0.21 / -0.28 | 0.29 / 0.35 | 0.31 / 0.23 | 0.49 / 0.39 | 0.81 / 0.74 | 0.69 / 0.76 |
| 2-3 m | -0.22 / -0.25 | 0.29 / 0.30 | 0.31 / 0.24 | 0.52 / 0.47 | 0.82 / 0.80 | 0.69 / 0.67 |
| > 3 m | -0.34 / -0.23 | 0.41 / 0.26 | 0.23 / 0.20 | 0.38 / 0.45 | 0.68 / 0.91 | 0.96 / 0.49 |
| all | -0.10 / -0.15 | 0.28 / 0.33 | 0.32 / 0.26 | 0.52 / 0.44 | 0.82 / 0.79 | 0.69 / 0.72 |

80 % of both-wet cells agree within 0.47 m (population: 0.53 m), 90 % within 0.69 m (0.72 m).

Reading for depth-damage curves:
- 10 cm: not supported; a quarter to a third of cells agree that closely, in every class.
- 20 cm: about half the cells (44 % of the population), and only a third of the population at
  1-2 m SFINCS depth.
- 50 cm: about 80 % of cells and population in every class from 0.3 m up; the 0.1-0.3 m class and
  the 1-2 m class of populated cells are lower (0.69-0.80).
- The errors are systematic, not just noise: the eikonal is too deep in shallow water (+0.3 m at
  0.1-0.3 m) and too shallow in deep water (-0.2 to -0.3 m from 1 m up), worse where people live.
  Depth classes with steps of about 0.5 m (e.g. < 0.5, 0.5-1, 1-1.5, 1.5-2, > 2 m) are what the
  model supports; curves resolved at 10-20 cm are not.
- This is accuracy relative to SFINCS on the same DEM and forcing; DEM error against reality adds
  to it. The SFINCS set is RP100 only.

Gate 1: Q1 answered on the subset. Population- and area-weighted metrics agree within noise up to
1000 people/km2; the > 1000/km2 class is the weakest (CSI 0.60, FAR 0.24) and every tile of that
class is already in the subset. 84 % of tiles are within a factor 2 (handoff target 90 %); the
full pass (1b, below) gives 88 %.
Dropped: the 100 m population check (1.4), stage 2 damage curves (user, 2026-11-09).

### Which cells count: the denominator of "within tau"

The shares above count only cells both models flood. Against the question "of all cells where
the reference gives a depth, what share does the eikonal match within tau", a cell the reference
floods and the eikonal leaves dry counts as eikonal depth 0 (reference-wet), and a cell only the
eikonal floods can be counted against reference depth 0 (either-wet). One-sided cells are known
from the stage-1 pass in 0.1 m depth bins against the other side's sub-threshold depth (0-0.10 m),
so their shares are bounds; SF Bay comes from the full difference raster and is exact.
Figure X1c (`exposure_depth.py cdf`, last in 11be0f7): cumulative curves, area solid, population dashed.

| within | SFINCS, both-wet | SFINCS, SFINCS-wet | SFINCS, either-wet | CoSMoS, both-wet | CoSMoS, CoSMoS-wet | CoSMoS, either-wet |
|---|---|---|---|---|---|---|
| 10 cm | 0.32 / 0.26 | 0.27-0.30 / 0.19-0.24 | 0.24-0.29 / 0.16-0.22 | 0.07 / 0.15 | 0.05 / 0.07 | 0.03 / 0.03 |
| 20 cm | 0.52 / 0.44 | 0.47-0.49 / 0.38-0.42 | 0.44-0.48 / 0.34-0.39 | 0.14 / 0.27 | 0.11 / 0.15 | 0.08 / 0.12 |
| 30 cm | 0.66 / 0.59 | 0.61-0.63 / 0.53-0.56 | 0.59-0.62 / 0.48-0.53 | 0.23 / 0.38 | 0.18 / 0.24 | 0.14 / 0.21 |
| 50 cm | 0.82 / 0.79 | 0.79-0.80 / 0.74-0.77 | 0.77-0.79 / 0.70-0.73 | 0.46 / 0.56 | 0.41 / 0.42 | 0.29 / 0.43 |

(area / population.) Against SFINCS, counting the eikonal's misses lowers the shares by 3-6
points (area) and 4-7 points (population); the conclusion holds: about half of SFINCS's flooded
area within 20 cm, three quarters within 50 cm. Against CoSMoS in SF Bay, with DEM and forcing
differences included, under half of CoSMoS's flooded area is within 50 cm.

### Stage 1b: the full 1000-tile pass

`exposure_depth_pass.py pass --all-tiles`, `exposure_depth.py report|cdf --all-tiles`; outputs in
`<data_root>/investigations/exposure_depth/stage1/full/`. 997 of 1000 tiles; three fail in the pass (1359:
window outside the subgrid; 2059, 3164: subgrid stored south-up, which the nesting check rejects).

| cell density | CSI area | CSI population | HR population | FAR population | exposure bias population |
|---|---|---|---|---|---|
| < 10 /km2 | 0.76 | 0.73 | 0.88 | 0.19 | 1.09 |
| 10-100 | 0.72 | 0.72 | 0.85 | 0.17 | 1.02 |
| 100-1000 | 0.72 | 0.73 | 0.81 | 0.12 | 0.92 |
| > 1000 | 0.72 | 0.67 | 0.80 | 0.20 | 1.00 |
| all | 0.75 | 0.68 | 0.80 | 0.18 | 0.98 |

- The subset's picture holds, slightly better: population CSI 0.68 (subset 0.64), the densest
  class 0.67 (0.60), again with compensating misses and false alarms (HR 0.80, FAR 0.20, bias
  1.00). The subset over-represents dense tiles with poor agreement; the full set is the
  population-representative figure.
- Exposed population per tile within a factor 2 of SFINCS: 88 % of the 798 tiles with exposure.
- Fringe share: 25 % of the eikonal-only area (28 % of its population) is shallower than 0.3 m,
  45 % of the SFINCS-only area (43 %).

Depth, exact, both-wet (area / population): within 10 cm 0.31 / 0.27, 20 cm 0.51 / 0.47, 30 cm
0.65 / 0.61, 50 cm 0.81 / 0.80; bias +0.34 / +0.28 m at 0.1-0.3 m SFINCS depth, -0.05 to -0.12 m
(area) and -0.16 to -0.19 m (population) from 1 m up. Of all SFINCS-wet cells (X1c): 10 cm
0.27-0.31 / 0.22-0.27, 20 cm 0.48-0.50 / 0.42-0.46, 30 cm 0.62-0.64 / 0.58-0.61, 50 cm
0.80-0.81 / 0.78-0.79 (depth-class tables and X1c last in 11be0f7). Same reading as the subset: about 0.5 m depth classes are supported,
10-20 cm are not.

## Stage 3: national flood maps (exposure) and SF Bay (depth)

`validate_country.py` gained soft counts at the exposure threshold (0.10 m) and population-weighted
(WorldPop people per model pixel, `exposure_grid.population_per_pixel`); it was rerun on the
production merged chunks the saved scores used (`merged_results`), output local
(`<data_root>/investigations/exposure_depth/stage3/`). `exposure_validation_report.py`: table T3, X8, X9 (a mode last in 9d6e7a2).
Replication of the saved area counts: exact for New Brunswick, Scotland and Wales (Severn hits
+1.7 %); England does NOT reproduce (FZ3 hits +130 %, misses +270 %): the England flood-zone
files were rewritten some hours after the saved scores, so the saved run likely used an earlier
download. The England numbers below use the current files but are kept out of the conclusions
until that is confirmed.

CSI (area at 0.01 m / population at 0.10 m) and population bias (model / benchmark exposed):

| benchmark, region | RP100 CSI area / pop | RP250 CSI area / pop | pop bias RP100 / RP250 |
|---|---|---|---|
| Wales NRW flood zones, all | 0.64 / 0.42 | 0.66 / 0.45 | 0.43 / 0.47 |
| Wales, Severn estuary | 0.81 / 0.51 | 0.83 / 0.56 | 0.52 / 0.57 |
| Wales, Menai Strait | 0.77 / 0.52 | 0.78 / 0.53 | 0.52 / 0.54 |
| Scotland SEPA coastal (M), all | 0.43 / 0.24 | 0.45 / 0.26 | 0.38 / 0.42 |
| Scotland, Firth of Forth | 0.48 / 0.25 | 0.52 / 0.30 | 0.28 / 0.35 |
| England EA FZ3 (not reproduced) | 0.50 / 0.31 | 0.50 / 0.32 | 0.53 / 0.57 |
| New Brunswick 1-in-100 | 0.01 / 0.00 | - | 0.00 |

- Against every national map the population-weighted CSI is well below the area one (Wales
  0.64 -> 0.42, Scotland 0.43 -> 0.24): the model's misses sit where people live. The bias says
  how: the eikonal floods only 30-55 % of the population the maps put in the flood zone, while its
  area bias is 0.5-0.8. X9 (Firth of Forth) shows it: the flood zone in the dense Leith/Portobello
  area east of Edinburgh is benchmark-only.
- The exposure threshold (0.10 vs 0.01 m) changes the scores by 0.01-0.03: the depth threshold is
  not what separates the two.
- The flood zones are ~RP200 design extents with defences ignored or represented differently;
  the comparison brackets them with RP100 and RP250 and both give the same picture.
- New Brunswick scores near zero at both weights, as in the saved run: the benchmark and the model
  barely overlap there (known from the main validation, not an exposure effect).
- England FZ2 is a band (RP200-1000), not a cumulative extent; its cumulative scores here are not
  meaningful and the band score stays in `validate_england_fz2_band.py`.

SF Bay (CoSMoS, depth; `validation/sf_bay_depth_reliability.py`, last in commit 6bf25f5): see "Which
cells count" above. Against CoSMoS, with DEM and forcing
differences included, under half the flooded area agrees within 50 cm (0.41 area, 0.42 population
of CoSMoS-wet cells); 5-7 % within 10 cm.

## Answers

Q1, exposure: against SFINCS on the same DEM and forcing (997 tiles), the eikonal reproduces
exposed population per tile within a factor 2 for 88 % of tiles and pooled within 2 % (exposure
bias 0.98), population-weighted CSI 0.68 (area 0.75); above 1000 people/km2 it drops to 0.67 with
compensating misses and false alarms. Against national flood maps the eikonal places
too little of the population in the flood zone (30-55 % of the benchmark's exposed population,
population CSI 0.24-0.56): usable for exposure where SFINCS-like hydrodynamics are the reference,
with an underestimate of exposed population against the national design maps.

Q2, depth: against SFINCS (997 tiles), of all SFINCS-flooded cells 27-31 % agree within 10 cm,
48-50 % within 20 cm, 62-64 % within 30 cm, 80-81 % within 50 cm (population-weighted 22-27 /
42-46 / 58-61 / 78-79 %), with a systematic compression (+0.3 m in shallow water, -0.1 to -0.2 m
from 1 m depth up).
Depth-damage curves with classes of about 0.5 m are supported, 10-20 cm resolution is not.
Against CoSMoS in SF Bay (DEM and forcing differences included) even 50 cm holds for under half
the flooded area.
