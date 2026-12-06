# Eikonal solver: grid geometry, reach and high-latitude behaviour

## Rectangular cells on degree grids

Each tile solves on its geodesic cell size in x and y (`rasters.grid_spacing_m`, src/rasters.py:46);
`flood_model.straight_line_level` takes the same `cell_dx_m` / `cell_dy_m`. Degree-grid tiles
solved as 30 m squares misplace the flood extent north of ~55 deg: tile 2711 (66 deg, uniform
0.1 m/km) floods 9 % more area with rectangular cells, and its CSI against the same tile on a UTM
grid is 0.912 instead of 0.845. The SFINCS calibration runs on UTM (dx = dy) and is unaffected
(parity: <= 0.07 % of wet cells), so the calibrated friction factor and uniform rate stand.

## DeltaDTM resolution and domain sizes

DeltaDTM's x-resolution coarsens with latitude: 1 arcsec below 50 deg, 1.5 arcsec at 55-58 N and
2 arcsec at 60 N (`<data_root>/inputs/DeltaDTM/*.tif` transforms). The connectivity tiling counts a
domain's native cells per latitude row (`connectivity_tiling._native_pixel_size_deg`, looked up
from an indexed tile and cached; the equatorial constant where nothing is indexed), threaded
through `split_component_to_budget`, `merge_small_domains_tiered`, `pad_hop0_domains_bbox` and
`preparation/build_tile_manifest.py`. A constant 3600 x 3600 px per degree tile overestimates domain
cell counts at >= 50 deg by 1.5-2x in the budget split, merge and pad steps. This sets domain
granularity only: tile rasters are read with their own transforms. The tile grid
`processed_inputs/tiling/tile_grid.gpkg` (written 2026-11-30 02:52) postdates the commit
that introduced the lookup (7e535e8, 2026-11-30 01:27). Test:
`tests/connectivity_tiling_validation/validate_native_cells.py`.

## Fast marching against fast sweeping

On the 24 SFINCS calibration tiles at the selected parameters, the fast-marching solver's pooled
CSI lies within ±0.008 of a Fast Sweeping solve (Zhao, 2005) with an outer loop that blocks cells
whose level falls below their ground and re-solves (paired bootstrap 90 % intervals include zero),
with 0-3 % less flooded area: the dry-cell stop reproduces that loop's blocking in a single pass.
The Fast Sweeping solver is last in the code at be72d51 (`src/eikonal.py`).

Zhao, H. (2005). A fast sweeping method for eikonal equations. Mathematics of Computation, 74(250),
603-627. https://doi.org/10.1090/S0025-5718-04-01678-3

## Seeds stay on their own shore

`flood_model.flood_depth_dense` blocks the open sea between seeds, so a seed level does not cross
the sea to another shore. Tile 891 (Minas Basin, Cobequid Bay), land-cover factor 0.35 against
SFINCS (R3 boundary): the area flooded by the eikonal only is 58 km2 with blocked sea and 150 km2
without; CSI 0.838 against 0.734. Tiles 31 and 646 gain a little, 978 is unchanged. Friction
factors fitted with levels crossing the sea are not comparable with later fits.

## Reach limit of hop waves

A hop-N tile is seeded only from the wet cells of its lower-hop neighbours inside their bbox
overlap (`boundaries.collect_neighbor_wave_seeds`, src/boundaries.py:417). Where the neighbour is dry
in the overlap the tile is written dry (`skipped_tiles/*.txt`: "no non-zero water level found in
any available overlapping earlier-wave tile"), and the dryness carries to the next hop. This is the
intended behaviour, a reach limit of independent per-tile solves, not a seam bug: the overlaps are
several km2, and across 14 sampled tile edges the depth jumps 0.006 m at equal hop and 0.059 m
across one hop, with DEM jumps of ~0 m (the merge copies pixels, no resampling).

Share of tiles written dry, local-input England and Wales, RP100 / SLR_0 (hop distances from
`processed_inputs/tilings_fine/england_all_england/tile_grid.gpkg` and
`tilings_fine/wales_all_wales/tile_grid.gpkg`):

| hop | England (tiles) | Wales (tiles) |
|---|---|---|
| 0 | 0 % (967) | 0 % (244) |
| 1 | 66 % (279) | 38 % (60) |
| 2 | 80 % (165) | 36 % (25) |
| 3 | 92 % (121) | 56 % (9) |
| 4 | 95 % (87) | 100 % (5) |
| 5-8 | 92-97 % | 100 % (3, hop 5) |
| 9-13 | 100 % (66) | - |

Wales's mean wet depth among the solved tiles is 5.04 m at hop 0, ~1.5-2.0 m at hops 1-3 and 0 at
hops 4-5. England has 53 % of its 1,836 tiles at hop 0, Wales 95 % at hops 0-2, so the limit costs
England most (local_input_validation.md). The flood-model variant (`eikonal_landcover_cap`,
`eikonal_uniform`, `eikonal_uniform_cap`) changes Wales's whole-country bias by < 0.01, as expected
of a reach limit rather than a friction effect. Once a whole hop is dry for a scenario, every
higher hop is dry too (seeds come only from strictly lower hops). Such a tile writes a zero raster
without solving (src/eikonal_runner.py:531); skipping the higher hops' jobs and their reads of the
neighbours' outputs as well would save little (England RP100 / SLR_0: hops 9-13, 66 tiles).

## High-latitude underprediction: long storm-tide peaks on flat plains

From the SFINCS calibration with the 70 h window: `eikonal_uniform_cap` at 0.1 m/km against SFINCS
at >= 65 deg has pooled HR 0.82 and bias 0.86 (0.94 / 1.09 below 60 deg), carried by the Arctic
coastal lowlands (Kolyma, Pechora, Mackenzie, Lena, Gyda; reach 1-4.6 km vs 0.13). The missed cells
are the inland fringe, 7-30 km from the sea, ground 1.6-1.8 m, SFINCS depth 0.3-0.9 m. The forcing
stays within 0.5 m of its peak for 8.8 h at 65-75 deg against 3.3-4.5 h elsewhere. Among flat tiles
(reach > 0.3) every region underpredicts where that time exceeds 8 h (land cover, factor 0.3: bias
0.90 Arctic, 0.92 elsewhere) and overpredicts where it is under 4 h (1.14). An attenuation rate
per unit distance carries no storm duration (docs/methods_04a_SFINCSvalidation.md, Structural
limitations).
