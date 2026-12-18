# Lake and river surface: channel test and the monotone ground

**Outcome:** production's lake/river ground is a least-squares monotone fit along the channel
network (`simulation.flooding.lake_river_surface: monotone`, `src/lake_river_surface.py`, rule
`compute_lake_river_surface`). SFINCS builds compute it with production's function and setting
(`sfincs_tiles/build_elevation.py`), so SFINCS and the flood models it calibrates stand on one surface.

## Channel test (SFINCS)

Arms: control (SFINCS lake/river pixels at the lowest land within +-250 m, floored at the local
MSL) and msl_wet (flat at the local MSL, sea-connected ones started wet); the bathtub and eikonal
variants stand flat at the local MSL in both. Job 305560, 8 tiles, `<data_root>/calibration_channel_test`.
Scripts: `sfincs_tiles/run_channel_test.py`, `generate_channel_test_job.py`, `plot_channel_test.py`
(removed; in git at 7d9ba17); a third arm, `carved`, was written but never run.

- Best parameters move at most one grid step from control to msl_wet (eikonal_uniform 0.1 in both,
  eikonal_landcover 0.35 -> 0.30, straight_line 0.15 -> 0.10), also under leave-one-tile-out.
- Pooled area CSI is flat (uniform 0.776 -> 0.761, land cover 0.762 -> 0.761), but tile 1451 holds
  ~2/3 of the pooled area; without it msl_wet loses (uniform 0.850 -> 0.696, land cover 0.858 ->
  0.712). Per tile the best eikonal_uniform CSI gains only on 1451 (+0.07) and drops on 914 (-0.24),
  1855 (-0.21), 2058 (-0.06), 159 and 4; 1875 (no sea-connected water) is identical.
- The flood-model solves are identical in both arms (0 of 224 uncapped maps differ), so every change
  comes from SFINCS: msl_wet floods more land up the channels (1054: 8 -> 103 km2, 1855: 184 -> 313,
  914: 160 -> 255, 1451: +199), which the flood model does not reach. Two causes, confounded in one
  arm: the beds drop by p50 0.5-11 m per tile (up to ~30 m on inland lakes and upper rivers), and
  the wet start: in 1054, 914, 1451, 2058 and 159, 15-35 % of the extra flooded land lies in SFINCS
  cells wet at t0 that the storm never raises by more than 5 cm. 1855 (macrotidal, storm 3.1-4.1 m)
  is the exception: real propagation up channels that the control's bank-derived bed (p50 +2.3 m)
  blocks.
- Kept: control. The bank-derived surface floods less than flat-MSL channels on every tile with
  sea-connected water, so the test does not support "overestimate along river networks" as an effect
  of the surface; only the missing river discharge does (docs/drafts/methods_sfincs_setup.md:14, 60).

## What the bank-derived surface does (stylized deltas)

Through `build_combined_elevation` ("filled") the surface is the lowest land within ~250 m, not
bank-full. Rivers up to ~250 m wide sit near the backswamp (0.5-0.75 m below 1 m levee crests, 3 m
below a 3 m dike). A 1 km wide river becomes a mound at bank level (~2 m with dikes) between ~250 m
edge troughs, tilted across where the banks differ. Sills (~2 m, blocking 6-7 km upstream) form only
where high ground reaches more than 250 m from both banks over more than 500 m along the river;
narrow dikes and short high stretches are bypassed.

Alternatives on the same deltas:

- Width-adaptive window (half-size 1.5 x the local half-width): flattens wide rivers (1 km diked:
  across-channel range 2.35 -> 0.08 m) but shrinks to 3 x 3 px on narrow ones and lifts them onto
  their banks (+0.55 m median; a narrow diked river gets a 1.2 m sill blocking 5.6 km). With a 250 m
  minimum half-size narrow rivers stay as they are and wide ones are flattened; the ~2 m ridge sills
  of narrow rivers remain.
- Mouth-anchored relaxation (the surface carved never to fall upstream, relaxed from the local MSL
  at the mouth with e-folding length L): removes every sill and mound but trails the land by about
  land slope x L (L 1 / 2 / 5 km: 0.3 / 0.5 / 1.0 m below the bank-derived surface on a 0.25 m/km
  plain). Any one-way relaxation lags by land slope x L: from the mouth below its target, from the
  heads above it (+0.41-0.52 m at L 2 km, above the bank crests on a bank-cell base). L has no
  physical basis.
- Carve without lag (minimum over everything upstream; only the mouth pulled to MSL, with an offset
  decaying upstream): on the window base this is the bank-derived surface without sills and mounds
  (narrow rivers -0.08 m median, wide -0.6 to -1.5 m); on a bank-cell base (lowest bank cell within
  the local half-width + 1 px; alone bank-full with 2.6 m sills) a sill-free bank-full staircase
  0.1-0.4 m below the lower crest (~1.1 m above the backswamp on diked rivers, where the anchor
  fails: MSL at the mouth pixel, 1.1-1.4 m within 300 m). Risk: one low pixel upstream pulls every
  channel pixel downstream of it to its level.
- Downstream smoothing (exponential relaxation from the heads to the mouth): a 2 km ridge sill
  (1.95 m) drops to 1.64 / 0.70 / 0.21 m only at L 0.5 / 2 / 5 km, while the channel rises by about
  land slope x L (median +0.07 / +0.37 / +0.87 m; narrow channels above their bank crest at 5 km)
  and wide diked rivers get new sills (edge troughs filled, 0.4 m, 2.6-5.4 km blocked). Capped at
  the bank-derived surface it leaves 1.2-1.7 m sills. Not pursued.

## Carve and monotone fit on real tiles

- Carve on the 8 channel-test tiles (`<data_root>/investigations/lake_river_surface/channel_test_carved_preview`): lake/river
  pixels lowered p50 0.4-2.2 m, p90 1.3-4.4 m. In large connected networks the lowest value upstream
  is near MSL, so the lake/river pixels at MSL go from 12k to 506k (1855), 195k to 611k (1054) and
  550k to 1.8M (159); barring floor or near-MSL pixels as sources still lowers 1855 by a median
  2.1-2.2 m. There the carve is close to a dry-start flat-MSL surface.
- Carve on 8 further calibration tiles of different type (`<data_root>/investigations/lake_river_surface/carve_real_tiles`:
  Sundarbans 723, Amazon mouth 543, Mekong 887, Rhine-Meuse 1266, Bohai coast 738, Lena delta 950,
  Lagoa dos Patos 598, a lake-rich tile east of St Petersburg 1276): the median carved surface of
  sea-connected water sits at the local MSL on every tile; 34-95 % of the pixels more than 0.5 m
  above MSL on the bank-derived surface end within 5 cm of it (least on the Lena, whose main channel
  keeps 1.5-2.5 m upstream). On the bank-derived surface the sea must rise p50 0.9-1.5 m (1276:
  7.9 m) to reach these pixels through the channels, and 35-100 % of them sit behind a sill. On 1276
  the carve puts a lake 6.6 m above MSL at MSL (lowering p50 4.4 m, max 11.6 m).
- Least-squares monotone fit on the same 8 further tiles (tree isotonic regression on the in-channel shortest-path tree, equal
  pixel weights, the same mouth anchor; exact against sklearn and a QP; `<data_root>/investigations/lake_river_surface/ls_real_tiles`):
  no sills, and no pixel more than 0.5 m above MSL is pulled to MSL on any tile. The sea level needed
  to reach the network is p50 0.38-0.98 m above MSL (bank-derived 0.87-1.45 m, carve 0.00 m). It
  lowers p50 0.14-0.24 m (max 2.5-14 m where sills are cut) and raises the pixels behind sills (p90
  0.34-0.66 m, max 2.2-5.6 m); 0.5-5 s per tile. Adopted.

## Effect in production

Bangkok tile 1194, RP100 SLR_0 (`<data_root>/investigations/lake_river_surface/lake_river_surface_production`): `msl` reproduces
the flat local-MSL surface bit for bit; `monotone` floods 1,671.6 instead of 1,682.9 km2 of land
(-0.7 %), the newly dry land lies within 0.3 / 0.7 km (p50 / p90) of water, and no cell is newly
wet; `filled` would remove 35.7 km2. `lake_river_surface.tif` has two bands (ground; distance from
the sea along the channel). A hop>=1 tile's surface is built after its lower-hop neighbours' and
starts a channel that crosses in from a neighbour's sea-connected water on that neighbour's surface
(`lake_river_surface._from_sea`, src/lake_river_surface.py:137). Bangkok dry run with --forceall:
9 more jobs (compute_lake_river_surface).

## Wide lakes

`lake_river_surface._level_unreached_water` (src/lake_river_surface.py:121) levels lake/river pixels
beyond the 200 px (~6 km) bank interpolation flat at the lowest interpolated value on their rim. A
fallback to the local MSL leaves a lake wider than ~12 km as an MSL pit inside a ring at shore level
(1276: 11.9M lake px between MSL and p50 3.2 m above it; 598 Lagoa dos Patos: 1.5M px, 0.5 m). Mask
scan (`<data_root>/investigations/lake_river_surface/wide_lakes/unreached_water_scan.csv`, 10x decimated, within 1-20 % of exact
counts): 89 of the 1,500 calibration tiles have such water, 26 with >= 100k px: 1276 487 6 598 1273
990 405 63 562 790 193 520 4 624 130 543 2041 1161 7 8 1017 234 556 388 921 323.

## Evidence for the open channel questions (TODO.md)

- Sea connection between tiles of equal hop: in Bangkok (`<data_root>/investigations/lake_river_surface/hop_static`) the hop-1
  tiles 3930 / 3933 / 3943 root 33k / 140k / 17k of their 506k / 814k / 849k lake/river px in a
  lower-hop neighbour. The rest is the water mask's fragmentation: 4.8k-10.9k separate pieces per
  tile, only 65k / 219k / 100k px in pieces touching the tile edge (3943's largest piece, 410k px,
  does not). The hop-0 neighbours connect 19-88 % of theirs (1195: 19 %, 1194: 88 %).
  Whole grid (masks; surfaces and RP100 floods on 19 sampled tiles): 1,174 of 2,873 hop-0 tiles hold
  lake/river water whose only sea connection lies in an equal-hop tile (5,405 components, 86.5 M px,
  5.9 % of hop-0 lake/river px; 95 % through a direct neighbour), the largest being inland lakes that
  drain through another tile (Lake Nicaragua, Lagoa Mirim, Alaska Peninsula). Rooting that water at
  the sea moves its surface little (sample: p10 / p50 / p90 -0.80 / 0.00 / +0.32 m), as it lies far up
  the network (filled surface p50 8.2 m above the local MSL) and the neighbour's surface at the tile
  edge is already above MSL; flooded land at RP100 changed by at most 0.05 km2 (tiles 115, 405, 925,
  974, 1194, 1995). Letting hop-0 tiles take entries from hop-0 neighbours in one round re-roots
  channels already linked to the sea and floors them at the neighbour's level: tile 115 floods 17 km2
  less at SLR_0 and 207 km2 (3.5 %) less at SLR_1000. At hop >= 1 the same gap holds 122 M px in 176
  of 481 tiles (graph only), led by the lower Amazon (3278, 3306, 3310, 3327, 3336), where no water is
  sea-connected.
- Storm tide along statically inundated channels: `flood_model.static_inundation`
  (src/flood_model.py:220) lets the static level into lakes and rivers whose surface lies below it.
  The numbers below measure a variant in which every static-wet cell took the level of its nearest
  coastline seed, so the storm tide ran up those channels unattenuated. The solve instead starts
  static-wet cells at the static level and attenuates the storm tide across them at the water rate
  from the coastline seeds (methods_02 §2.3, two-component propagation). Bangkok 1194, RP100 SLR_1000 (static
  level p50 1.09 m above the local MSL): 208k of 623k lake/river px are static-wet, up to 38.7 km
  along the channel from the mouth (p50 2.7, p90 12.0 km); permanently inundated land 185 instead of
  101 km2; flooded land 2,151 instead of 2,012 km2 (+139 km2, none newly dry, within 0.7 / 2.2 km of
  water p50 / p90); depth on land wet in both +0.31 m p50, +1.44 m p90 (1,376 km2 change by more than
  5 cm); channel water level p50 +0.25 m. Treating the new sea like the sea (blocked between seeds,
  shoreline at its roughest inland neighbour's cost, land use water) adds < 6 km2 of change above
  5 cm. At SLR_0 no channel pixel is static-wet (0.1 km2 change above 5 cm).
