# Local-input validation: England, Wales, SF Bay

**Outcome:** with local inputs (1-2 m lidar, EA design sea levels) the eikonal scores better than
with global inputs on the Isles of Scilly but worse at country scale in England and Wales. Two
causes: the lidar resolves defences and small barriers that the EA and NRW flood zones ignore, and
hop waves run dry inland (eikonal_solver.md). The SF Bay local runs overpredict for reasons not yet
explained. Scotland and New Brunswick have no local case. Open items: TODO.md, Local-input
validation.

The local seeds and static level of every run below interpolated the stations at grid metres read
as degrees (Static level and seeds), so their numbers are indicative; the rerun on the current tile
grid replaces them.

## Design

- Each local scenario has a global-input twin on the same tiles (`tile_grid.path`), so differences
  come from the inputs only ("D5" in code comments). The deliverable is each run scored against the
  national map (HR / FAR / CSI / bias at 0.01 m), not a model-vs-model difference.
- Present-day only ("D4"): the EA design sea levels have no SLR scenario, so the local configs set
  `boundary_conditions.waterlevel_names: ["SLR_0"]` and `adaptation.slr_intensities: []` (the
  Snakefile's `WATERLEVEL_NAMES` is their union) and restrict the return periods to those the
  benchmark scores. Without that scope a config pulls in every RP x SLR (SF Bay: 2,747 instead of
  327 preprocess jobs).
- Fine tiles, not production tiles ("D2"): a production tile (sized for 30 m DeltaDTM, ~25M cells)
  is 50-190 GB at 1 m (`extract_dem` on tile 1750: `ArrayMemoryError`, 68.7 GiB) and 1-1.6 billion
  solver cells. `preparation/build_england_fine_tiles.py` (and `build_wales_fine_tiles.py`,
  `build_sf_bay_fine_tiles.py`) tiles 5 km cores as touching squares in the DEM's own CRS
  (EPSG:27700; SF Bay EPSG:26910), each cut exactly from the DEM (`extract_dem`), so neighbouring
  tiles share the DEM's lattice and exchange water across their sides as production tiles do.
  England's cores are the EA's own 5 km squares; Wales and SF Bay use a uniform 5 km grid over the
  region's bbox. A square holding the DeltaDTM coastline is hop 0 and hop distances pass across
  shared sides; all tiles form one component; no budget split or merge. One pass over all of
  England's cores gives each core one tile. Wales and SF Bay take `--max-cells-m N`: the kept cores
  group into blocks of k x k cores (k the most whose square holds N M DEM pixels), laid from the
  `--anchor` corner (default sw) of the kept cores' bbox, and a tile is the bbox of its block's
  kept cores. At 100 M: Wales (2 m) 4 x 4 cores, 53 tiles, 43 at hop 0; SF Bay Alameda (10 m) one tile.
- An elevation pre-filter drops cores whose exact minimum elevation (GDAL `ComputeStatistics(0)`;
  approximate statistics under-sample small low spots: -4.17 vs -5.25 m on one tile) lies above the
  highest level of the scored RPs: England and Wales the EA t250 maximum 9.12 m (upper bound 9.54 m)
  rounded to 10.0 m; SF Bay 5.0 m (COAST-RP RP250 maximum in the Bay Area 1.725 m). The 5 km core,
  not a larger one, keeps the filter meaningful: it keys on a cell's minimum.
- Per-tile DEM source: `tile_grid.dem_source_manifest` (CSV tile_id, dem_source); the Snakefile reads
  `native_datum`, `hybrid_grid_raster_path` and `flat_fill_value` from the source's catalog entry, so
  they cannot drift apart; a source other than deltadtm must declare `native_datum`, and the
  manifest must list every tile. A local tile derives its own water mask
  (`rasters.derive_local_water_mask`, src/rasters.py:373): every valid DEM cell is land at its own
  elevation; a nodata (or `flat_fill_value`) component touching the tile edge is ocean, lake or river
  by majority vote of the global mask. Checked on the 36 hop-0 Alameda tiles of the 1 m DEM: their
  edge-touching nodata is 92-100 % ocean-coded. Two refinements in a projected tile: such a component's
  cells the global mask calls land, farther than 60 m from its water, stay land (unsurveyed English
  ground beside the Wales lidar was river at 0 m otherwise); and an enclosed component of at least
  1 km2 that is mostly global-mask water is water too. The USGS DEM's 0 m fill splits the bay at
  bridges and causeways into pieces (North and South Bay ~340 km2 each) that touch no edge of a tile
  holding the whole bay, so without that rule the bay would be land at 0 m.
- Tiles in a projected CRS merge at native resolution (`merge.merge_native_chunk`, src/merge.py:297;
  `preparation/merge_england_local_tiles.py` takes any local config); `merge_tile_rasters_chunk`
  raises on tiles not in EPSG:4326, so a local Snakemake run stops at `simulate` and merges with that
  script (per event, then `--vrt`). Chunk sides snap to the tiles' pixel edges: the SF Bay 10 m grid
  sits 1.9 / 0.69 m off whole metres. Scoring reprojects only the benchmark vector
  (`validation/rescore_floodzone3_local.py`, `rescore_1km_fp_buffer_local.py`,
  `plot_local_vs_global_agreement.py`; blocks of 8,192 px); reprojecting a 1 m mosaic (~479M px for
  15 tiles) is too heavy. Catalog reads per block are padded by `_READ_PAD_DEG` 0.02 deg
  (src/validation.py:189): unpadded, nearest-neighbour reprojection of the coarse masks leaves a
  false excluded strip at every block edge of a 1 m grid (Severn: ~+0.004 on HR, CSI and bias).
- The project standard counts false positives only within 1 km of the benchmark's extent (Bates et
  al. 2021, after Wing et al. 2017; `rescore_1km_fp_buffer.py`, `rescore_1km_fp_buffer_local.py`);
  `validate_country.py` has no buffer. HR does not depend on it.

## Vertical datums

- England and Wales: the lidar and the EA design levels are both in ODN, so both stay native
  (`native_datum: native`, a zero offset in `vertical_datum.DATUM_BRIDGES`). Bridging both legs to
  GOCO06s applies the same `odn_osgm15` term (DEM difference raster mean -1.027 m, range
  -1.781..-0.373 m, from convert_england_dtm_to_goco06s.py, last in 2d0e7d8; boundary points mean
  -1.046 m) and cancels in freeboard: on the 6 Scilly tiles
  with robust overlap, freeboard (level minus ground) local minus global is -0.36..+0.08 m against
  ~-1 m in each leg alone. Bridged to GOCO06s, the EA design levels lie below COAST-RP everywhere
  in England (1,250 points matched within ~11 km: -3.01..-0.30 m, median -1.13 m; smallest on the Solway coast,
  largest at the Thames, likely an estuary effect on top); AVISO MDT there is only 0.03-0.11 m.
  Rule: `native` only when every input of one freeboard (DEM and levels) shares the un-bridged datum;
  a mix needs the bridge on the leg that differs. EA groups on local chart datums are excluded
  (OUTER HEBRIDES, Shetland, St. Mary's (Scilly): 442 of 3,873 points).
- SF Bay, `navd88_geoid18`: PROJ's `EPSG:6318+5703 -> EPSG:7912` (GEOID18 and the NAD83(2011) ->
  ITRF2014 Helmert shift in one call). With network access off PROJ silently takes a ballpark
  operation without GEOID18 (-0.52 m instead of -32.90 m at an SF point, only a UserWarning);
  `preparation/compute_navd88_itrf2014_shift_raster.py` enables the network and raises unless the
  grid-based operation (accuracy 0.015 m) is selected. On an Alameda tile the applied offset is
  -1.57 m (-1.64..-1.51, sd 0.027). The GOCO06s geoid behind the bridge is biased
  (vertical_reference.md). `sf_bay_local_cosmos.yml` avoids geoids: the USGS 10 m DEM and the CoSMoS
  water levels are both in NAVD88 (Kasmalkar et al., 2024).
- Static level and seeds: seeds and the static level interpolate the stations at each cell's
  lon/lat (`flood_model.cell_lonlat(transform, rows, cols, crs)`, src/flood_model.py:72). Grid metres
  read as degrees put the seed levels off by 0.8 m (England, Wales) and 0.25 m (SF Bay) on average in
  a sample. England and Wales take MDT + the 2020 offset as their static level in ODN
  (`convert_conventions: false`; `boundary_conditions.static_level_m` would set it).

## Results

### Isles of Scilly (production tile 3263: 15 fine tiles, all hop 0; RP100 / RP250, SLR_0)

DeltaDTM reads the islands as flat water (0.0-1.11 m, mean 0.002 m) or caps them at its 30.27-30.28 m
validity ceiling; the lidar shows -6.47..18.89 m on tile 0 and summits of 43-49 m elsewhere. The
global fine tiles match production's merged chunks within ~1 % of wet cells and 1-2 cm of mean depth
(tile 5: +9 %, -0.09 m), so tile geometry does not matter here. Buffered scores (HR / FAR / CSI /
bias):

| | local (EA lidar + EA levels) | global (DeltaDTM + COAST-RP) |
|---|---|---|
| RP100 | 0.884 / 0.347 / 0.602 / 1.353 | 0.721 / 0.386 / 0.496 / 1.174 |
| RP250 | 0.899 / 0.350 / 0.606 / 1.385 | 0.734 / 0.385 / 0.503 / 1.192 |

Unbuffered FAR: local 0.386 / 0.389, global 0.422 / 0.420. These scores used unpadded block reads.

### The Wash hop test (51 England tiles, hop 0-5; RP100 / SLR_0)

`snakemake_workflow/config/england_hop_test.yml` and `preparation/run_simulate_waves.py` (removed;
in git at 7d9ba17; `run_delta_floodmaps.run_simulate_stage` runs any config wave by wave). Hop
distances recomputed for the subset equal the all-England ones (13 / 10 / 11 / 6 / 6 / 5). All six
waves ran: 13 hop>=1 tiles flooded from lower-hop neighbours (wet 0.06-96 %, 0.01-7.9 m), 7 came out
dry with a logged reason. On 4 local cores preprocess took ~49 min and simulate ~15.7 min; scaled to
all England, ~29 h preprocess and ~9.4 h per RP.

### Severn Estuary sample (21 Wales fine tiles, hop 0-3; 1 m lidar, friction factor 0.25)

| | RP100 HR / FAR / CSI / bias | RP250 |
|---|---|---|
| global (`validate_country.py`) | 0.820 / 0.012 / 0.811 / 0.830 | 0.834 / 0.014 / 0.825 / 0.846 |
| local (`rescore_floodzone3_local.py`) | 0.775 / 0.001 / 0.774 / 0.776 | 0.801 / 0.001 / 0.800 / 0.802 |

The 1 km buffer changes nothing (FAR near 0). Local misses more benchmark area but adds almost no
false area. The agreement maps render both panels at ~5-7 m per displayed pixel (one 10 x 10 in
figure per panel at 300 dpi), so the 1 m vs ~28 m difference does not show.

### All Wales, 1 m lidar (346 tiles, hop 0-5: 244 / 60 / 25 / 9 / 5 / 3)

The whole country misses 21.2 % of the benchmark area, the severn_estuary and menai_strait regions
14.4 % and 16.6 %. There, missed cells sit higher than hits at every hop (median +2.8 m at hop 0,
+3.3 m at hop 1, +1.5 m at hop 2): the 1 m relief resolves small barriers, with no hop involved at
hop 0. Share of benchmark-wet area missed by hop: 11.5 % at hop 0, 13.2 % at hop 1, 54.1 % at hop 2,
99.1 % at hop 3 (hop decay); hops >= 2 hold 5.6 % of the benchmark area of the two regions.

### All Wales, 2 m DEM (the same 346 tiles; friction factor 0.35)

`preparation/wales_resample_2m_dem.py`, job 305287, `wales_nrw_floodzone_seas`. Local RP100 HR 0.450,
FAR 0.0067, bias 0.453; RP250 0.502 / 0.0070 / 0.506. Global RP100 HR 0.651, FAR 0.0226; RP250
0.668 / 0.0260 (severn_estuary 0.793 / 0.804, menai_strait 0.835 / 0.849). Local severn_estuary HR
0.49 / 0.58.

- The main miss block (lon -3.09..-2.98, lat 51.51..51.58; tiles 232, 236, 237, 240, 241, 294, 295,
  297): solved and converged, wet 0.4-46 %, depths up to ~13-14 m (int16 centimetres). Per-tile HR
  at RP100 / RP250: 232 0.085 / 0.566, 236 0.112 / 0.113, 237 0.032 / 0.032, 240 0.045 / 0.047,
  241 0.511 / 0.521, 294 0.034 / 0.734, 295 0.037 / 0.038, 297 0.585 / 0.648; FAR <= 0.002
  everywhere, a pure miss problem. Tile 294's jump at RP250 likely follows 232 (wet fraction 0.36 ->
  0.69); not verified.
- Not the cause: seeding or connectivity (no tile skipped), permanent-water exclusion (19 % of the
  block), 2 m averaging (1 m and 2 m elevations within ~0.1 m, at most 0.4 m), the volume cap (off in
  production), tile renumbering (the 1 m sample covered the block at hop 0-1).
- Cause: the 2 m DEM resolves a barrier crest at ~8.4-8.9 m ODN, 0.2-0.6 m above the local RP250
  level; DeltaDTM does not. The local levels are 0.13-0.25 m above the global ones and the local DEM
  0.15-0.4 m above DeltaDTM on benchmark land, so level minus ground agrees within ~0.1 m, and
  75-100 % of the benchmark cells lie below the level in both setups. Sea-connected share of the
  benchmark cells at the local level, local vs global: 237 0.20 vs 0.91, 236 0.51 vs 0.96, 241 0.64
  vs 0.87; the local wet share of benchmark cells (0.20 / 0.51 / 0.65) equals the connected share, so
  the solver floods all it can reach. NRW's flood zones ignore defences
  (docs/methods_04b_MapsValidation.md:179). These wet shares (land, 10 m subsample, no water
  exclusion) differ from the HR above (232: 0.36 vs 0.085); not reconciled.
- The 1 m sample (factor 0.25) and the 2 m run (factor 0.35) differ in calibration as well, so they
  do not isolate the DEM resolution. The global chunk read by this validation came from the old-grid
  Welsh production tiles (2463 / 2465 / 2485 / 2487 in `wales_global_input_tiles.gpkg`); on the
  current grid Wales is 1852 / 1853 / 1854 / 1866. The SFINCS calibration tiles there prefer more
  friction than 0.35 (sfincs_calibration.md).

### All England (1,836 tiles, hop 0-13; 1 m lidar)

`validate_country.py`, unbuffered, benchmark `england_ea_floodzone3_sea` (5,208.67 km2): local RP100
HR 0.225, FAR 0.301, CSI 0.205, bias 0.322; RP250 HR 0.238, bias 0.345. Global input against the same
polygon (`wales_global_input/validation/GBR/metrics_GBR_RP{100,250}_SLR_0.csv`, region england):
RP100 HR 0.694, FAR 0.309, bias 1.006; RP250 0.717 / 0.319 / 1.052.

- Hop decay: England has 53 % of its tiles at hop 0 and hops 9-13 dry entirely (eikonal_solver.md).
- Defences: the EA Flood Zone 3 ignores defences (docs/methods_04b_MapsValidation.md:179). The 1 m
  lidar resolves sea walls and embankments as terrain, DeltaDTM does not; that DEM difference is the
  only plausible cause of the bias going from 0.33 to ~1.0 against the same polygon. Wales's coast
  is less engineered than England's (Thames, Essex, Humber, Wash), matching its smaller miss.
- Return period is not the driver: the catalog scores RP100 and RP250 against the same FZ3 polygon
  (`comparison_return_periods: [100, 250]`, ~200-year zone bracketed), and both miss alike.
- FAR is ~0.30-0.32 with both local and global input: resolution-independent and unexplained
  (benchmark generalisation or coverage, or edge mismatch within 1 km; the buffered rescoring of the
  rerun separates the last).
- The benchmark's `england` region bbox (`[-6.37, 49.88, 1.77, 55.82]`) cuts off the west of Scilly
  (tiles reach -6.48 deg).

### SF Bay, Alameda County (RP100 / SLR_0; CoSMoS benchmark)

Grid A scores (coarsened to the model; HR / FAR / CSI / bias, RMSE / MAE among flooded cells):

| run | HR | FAR | CSI | bias | RMSE / MAE (m) |
|---|---|---|---|---|---|
| NOAA 1 m lidar, global water mask | 1.000 | 0.934 | 0.066 | 15.07 | 11.80 / 11.79 |
| NOAA 1 m lidar, mask from the lidar | 1.000 | 0.963 | 0.037 | 26.75 | 11.73 / 11.73 |
| USGS 3DEP 10 m, flat-fill mask | 0.631 | 0.863 | 0.127 | 4.611 | 0.896 / 0.835 |
| global input at the Alameda bbox | 0.842 | 0.738 | 0.250 | 3.21 | 0.63 / 0.51 |
| global input, all 9 counties | 0.685 | 0.579 | 0.353 | 1.62 | 0.77 / 0.64 |

- NOAA 2025 1 m lidar (hydro-flattened): diked salt ponds below sea level sit at a flat ~-9.9 to
  -11.7 m, coded land by the global mask, and the eikonal fills them to ~13-14 m. CoSMoS's own
  terrain sees them at or above its water level (`waterelev` 2.89 m valid at the worst pixel, inside
  `sfb_fldhazd`; depth nodata because ground >= level). With the mask derived from the lidar the
  flooded cells grow by 77 % and 61.5 % of the wet cells are deeper than 10 m: no levee within
  ~100 m is resolvable in the lidar. The local domain (the 49 near-shore tiles) concentrates these
  basins; the global domain dilutes them.
- USGS 3DEP 1/3 arc-second DEM (OpenTopography, DOI 10.5069/G98K778D;
  `preparation/sf_bay_usgs10m_dem.py`, EPSG:26910 at 10 m): seamless, no nodata, open water at
  exactly 0.0 m, so water candidates are nodata or `flat_fill_value` (0.0 for this source; 7 of 8
  sampled hop-0 tiles find an edge-connected 0.0 m component). 54 tiles (hop 0: 40, hop>=1: 13,
  1 unreachable). The implausible depths go; HR drops with the coarser DEM.
- CoSMoS-forced local run (`sf_bay_local_cosmos.yml`, 54 tiles): CSI 0.468, FAR 0.47; a shifted or
  peak-scaled hydrograph for the volume cap gives the same. The overprediction is unexplained.
- CoSMoS per-county extracts store depth as int32 centimetres (nodata -9999), the 9-county mosaic as
  float32 metres: `validate_sf_bay.py --benchmark-scale-m 0.01` for extracts. `--out-dir` has no
  default, so a sample run cannot write production's paths; the native-merge branch scores
  2,048 px windows with exact accumulators (`_Accumulator`), read windows clamped to the merge extent.

### Scotland and New Brunswick

Scotland's local case would swap only the boundary (EA design levels bridged ODN -> GOCO06s) on the
global DEM. The Firth of Forth region (`select_country_tiles.py --benchmark-key --region`: 4
production tiles, all hop 0) has no EA station inside the estuary: the nearest is ~55 km from its
centre, and the ~91 nearest lie on the open coast outside the firth's mouth. With global levels the
local case has nothing local left; New Brunswick is the same. `scotland_local_input.yml` rests on
the EA-levels approach.

## Input data

- The EA WCS answers a 5 km square without survey coverage with an all-zero raster and no nodata tag;
  `preparation/ea_coastal_dtm.py` `mosaic()` drops tiles without a nodata value (1 m VRT: 3,661 real
  tiles kept, 1,944 dropped, ~35 % of the coastal squares). 686 candidate squares (604 inside the 28
  England production tiles) return HTTP 500 reproducibly: a ring at the edge of the 30 km buffer,
  15-30 km from the coast; not needed. All England: 3,660 real cores, 1,837 after the elevation
  filter, 1 unreachable, 1,836 tiles; without the filter hop chains reached 20 (982 tiles at hop 0)
  and the hop check took 736 s (141 s with the filter and the open-file cache of
  `connectivity_tiling._cached_open`).
- DEM-derived masks: DeltaDTM caps at 30.27-30.28 m and reads small islands as water; a lidar's
  nodata cannot mark the sea on its own (it also marks unsurveyed inland water), so the global mask
  classifies edge-touching nodata.
- HydroMT's `get_rasterdataset(bbox=...)` reads `bbox` as EPSG:4326; projected DEM bounds go through
  `rasters.dem_bounds_4326` (src/rasters.py:180).
- `src/step_runner.py`'s banner fails under Windows' cp1252 console when piped; run with
  `PYTHONUTF8=1 PYTHONIOENCODING=utf-8`.
