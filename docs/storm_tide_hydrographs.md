# Storm-tide boundary forcing: return levels and per-RP hydrographs

Review brief for the coastal boundary conditions of the Global Flood Model (GFM). It covers how
the production storm-tide product is built from FES2022, FES2014b, GESLA-4.1, GTSM-ERA5 and
COAST-RP, how it is used by the flood models, and the code that implements it. Section 7 lists
the points we would most like reviewed.

## 1. Summary

For every COAST-RP station (23,226 points along the global coast; 22,670 north of 60°S are
used) and every return period RP ∈ {2, 5, 10, 25, 50, 100, 250, 500, 1000} years, the product
gives:

1. a **storm-tide return level** (m above local mean sea level), and
2. a **storm-tide hydrograph**: a 10-min time series around the peak whose maximum equals that
   return level.

The levels come from a joint-probability (skew surge ⊗ tide) analysis: GTSM-ERA5 skew surges,
corrected towards tide gauges, convolved with the FES astronomical tide; the tropical-cyclone
(TC) contribution is added as an exceedance rate from COAST-RP's TC component. The hydrographs
are synthetic: an FES tide window around a representative high water plus a normalised surge
shape taken from the station's own GTSM annual-maximum events of matching empirical RP, scaled
so that the combined peak equals the return level.

| Role in the flood models | What is used |
|---|---|
| Eikonal solver: coastline seed levels and static sea level | return levels (stations + coastline nodes), + MDT + 2020 offset + SLR fingerprint |
| Storm-volume cap ("correction C") | per-RP hydrograph of the nearest station or coastline node, only its shape relative to the peak |
| SFINCS (calibration/validation of the eikonal solver) | RP100 hydrograph, shifted so its peak equals the tile boundary's RP100 level |

## 2. Data sources and their roles

| Dataset | Version / period | Used for |
|---|---|---|
| **GTSM-ERA5** storm-surge residual (Copernicus CDS, hourly, ~43,000 output points) | v3 reanalysis, 1950-2024 (1979-2024 used, §3.2) | surge time series at each station (nearest output point, all within 0.8 km): skew surges for the return levels; annual-maximum events for the hydrograph shapes. GTSM's own tide is **not** used (it is 7-8% too high on average, §5). |
| **FES2022b** ocean tide (extrapolated grids) | - | default astronomical tide at stations, coastline nodes and gauges (34 constituents via pyTMD; Sa/Ssa removed, they belong to the surge). |
| **FES2014b** ocean tide (extrapolated grids) | - | replaces FES2022 where FES2022 has a known artefact (version rule, §3.1): 66 stations and the coastline nodes the rule flags on their own MHWS. |
| **GESLA-4.1** tide gauges | coastal, "no obvious issues", deduplicated at 1 km (for (b): among the usable fits; five records excluded, `tide_correction.EXCLUDED_RECORDS`) | (a) amplitude correction of the FES tide; (b) TC surge shapes; (c) veto on the FES version rule; (d) validation (reference levels at the gauges). |
| **COAST-RP** (Dullaart et al., 2021) total, `_ETC`, `_TC` | - | station locations, order and IDs (the product keeps COAST-RP's layout); TC component as an exceedance rate; fallback levels at 15 stations with a broken GTSM series; classification of gauges as TC-dominated. |
| **IBTrACS** | v04r01, all tracks | cyclone mask on the ETC fit; cyclone basin of each TC station. |
| **ERA5** waves (Copernicus CDS, hourly Hs and mean wave direction, 0.5° wave grid) | 1950-2024 | wave setup (§3.5a): Hs at each high water and the storms' direction, from the wave cell nearest the station. |
| **OSM land polygons** | land-polygons-split | water for the through-water paths (shape pool, nodes) and the wave exposure's fetch (§3.5a). |
| **COAST-HG** (Dullaart et al., 2023) | RP100 | only in the fallback source `coast_rp` (§3.8), not in production. |

## 3. Conceptual method

All levels are relative to local (model) mean sea level. MDT, the 2020 sea-level offset and SLR
are added downstream (§3.7).

### 3.1 Tide

1. **Atlas choice.** FES2022 everywhere, except where FES2022's MHWS exceeds FES2014's by both a
   factor 1.5 and 1.25 m. The flag then grows to neighbours within 25 km that pass the factor and
   a 0.25 m difference (so that stations a few km apart on the same FES artefact do not take
   different atlases), but never within 50 km of a gauge where FES2022 matches the gauge MHWS
   within 0.25 m. Where gauges exist, the rule picks the atlas that matches the gauge (Juneau,
   Skagway, Port Alberni; one wrong flag at the Saguenay mouth). The rule runs on the MHWS of every
   station and every coastline node (§3.5) separately: FES2022's artefacts sit at fjord and estuary
   heads tens of kilometres from the nearest station, so a node does not take its station's atlas.
2. **Seasonal constituents.** Sa and Ssa are zeroed: in FES2022 they come from altimetry and
   represent seasonal sea level, which the GTSM surge residual already carries.
3. **Gauge correction of the tide amplitude.** Each coastal GESLA record gets a short harmonic
   fit (first two years; M2, S2, N2, K1, O1, M4). The tide amplitude is the sum of the M2, S2, N2,
   K1 and O1 amplitudes. A station or node takes the usable gauges within 25 km that reach it
   through water and krigs their log(gauge / FES amplitude) towards 0 (simple kriging,
   correlation exp(-d / 22.6 km) on great-circle distance, no nugget; range fitted to the
   semivariogram of the gauge pairs with the sill at the variance about 0). One gauge at 1 / 10 /
   20 km thus contributes 96 / 64 / 41 % of its log ratio, and clustered gauges share their weight;
   without a gauge the factor is 1. The factor scales all FES constants (amplitude only, phases
   kept), and MHWS with them. Records that dry at low water, have < 70% coverage, or a range
   > 20 m (feet) are not used. Records within 1 km are one site, which keeps its best usable fit,
   so a preferred record that fails the checks does not drop the site. Three records GESLA rates
   "no obvious issues" are excluded: both Koper records (a daily, non-tidal signal) and South
   Caicos (values in feet).
4. **Prediction.** Tide is predicted as a matrix product of a cached (time × constituent) basis
   with pyTMD nodal corrections and inferred minors (checked against pyTMD to 1e-8 m): hourly over
   the 1979-2024 record (aligned with GTSM) and at 10 min over one nodal cycle (18.61 y from 1996)
   for the convolution and the hydrograph tide windows.

### 3.2 Surge

- The hourly GTSM-ERA5 non-tidal residual (tide+surge run minus tide-only run) at the station's
  nearest output point, 1979-2024 (46 years). The record starts where IBTrACS, which masks the
  cyclones (§4 step 2), is complete: in 1950-1965 it has half the later tracks per year in the East
  Pacific and two thirds in the North Atlantic, so the mask would leave those cyclones' surges in the
  ETC fit (Dullaart et al., 2021 start in 1980 for the same reason).
- Each calendar year's mean is removed from the residual (`DEMEAN_GTSM`), as from the gauge records
  of the validation: skew surges are measured above that year's mean sea level, whose variation is not
  part of the extremes.
  `tide_prediction.RECORD_START = 1950-01-01` joins GTSM's 1950-1978 store on.
- **Despiking**: hours more than 2 m from their 5-h running median are dropped. A station with
  ≥ 5 such jumps (15 stations, Arafura coast, jumps up to 13 m) keeps COAST-RP's levels and gets a
  Gaussian surge shape (`level_source = coast_rp`).

### 3.3 Return levels

The hydrograph peak *is* the return level, so the level method is part of the hydrograph.

1. **Skew surges.** Per tidal cycle: highest total level (GTSM surge + FES tide) minus the
   predicted high water (Williams et al., 2016), cycles bounded halfway between predicted high
   waters. Low-water bumps of shallow-water tides (a maximum in the lowest quarter of the 25-h
   range with prominence < 10% of the range) are not high waters; without this rule the next real
   high water reads as a skew surge of metres (Ungava Bay 4.5 → 0.8 m). Nor is a maximum within
   6 h of a higher one that lies below the middle of the range (neap-tide bumps) or is separated
   from it by a dip < 20% of the range (double high waters). This one definition of a high water
   (`tide_statistics.high_waters`) also gives the convolution's tide peaks, MHWS/MLWS (the atlas
   version rule, the hydrograph tide target) and the hydrograph's tide windows. Years with < 80% of
   cycles observed are dropped.
2. **Cyclone mask** (stations with a COAST-RP TC part only): the cycles of TC-induced surges leave the
   ETC fit, so cyclones are not counted twice (ERA5 record and COAST-RP_TC). The rule is the one COAST-RP
   removes them from its own ETC part with (Dullaart et al., 2021, Methods): from the first point of an
   IBTrACS track within 250 km of the station (5 × the point's radius of maximum wind where that exceeds
   50 km) until 48 h after the track's last point, whatever its wind. The mask is a small share of cycles
   (0.3 % at the median TC station) but holds a TC station's extremes.
3. **Tail model.** Empirical distribution below the 99.5% quantile; GPD above it, on cluster
   maxima (clusters separated by > 72 h between high waters, GTSM-ERA5-E's own window, Aleksandrova
   et al., 2026; extremal index θ = clusters / exceedances). The GPD
   **shape is pooled**: each station takes the shape that maximises the summed profile
   likelihood of all stations within 400 km over sea (scale fitted per station), the pooling radius
   of Collings et al. (2024). Pooling halves the change of a station's shape between 1979-2024 and
   1950-2024 relative to a per-station fit; gauge scores are insensitive to the radius.
4. **Convolution** (skew surge assumed independent of the tide):
   λ_ETC(z) = N_cycles/yr · θ · Σ_k w_k · P(S > z − t_k),
   with t_k the FES high-water heights over a nodal cycle binned to 1 cm and w_k their frequencies.
5. **TC component.** COAST-RP_TC levels as published, which its authors bias-corrected against GTSM
   forced with the observed IBTrACS tracks (Dullaart et al., 2021, Methods), become an annual exceedance
   rate λ_TC(z) (log-linear in the rate between COAST-RP's RPs, extrapolated beyond), with wave setup
   added at exposed points (§3.5a). Adding the TC part as a rate is how COAST-RP combines its own parts
   (Dullaart et al., 2021, Eq. 1).
6. **Return level**: solve λ_ETC(z) + λ_TC(z) = −ln(1 − 1/RP) by bisection. This is the same
   combination COAST-RP uses for its own ETC and TC parts.
7. **Flags** in the levels file: `flag_tail_uncertain` (pooled shape > 0.2), `flag_tc_coast` (a
   COAST-RP TC part) and `flag_no_setup` (no wave setup: a station without an ERA5 wave cell, a node
   none of whose stations has one). RP250-1000 extrapolate a 46-year record (1979-2024).

### 3.4 Hydrograph generator

Per station and RP (`station_product`, `rp_hydrograph`). Validated as the "generator, smoothed
surge" variant of `studies/boundary_forcing/INPUT_ANALYSIS.md` §8.3.

1. **Events.** Annual maxima of the hourly total level (despiked GTSM surge + station FES tide),
   1979-2024; a year counts with ≥ 80% data, its maximum with a ≥ 90% complete window. Empirical
   RP = (n + 1) / rank. At least 10 events are needed, else the station has no hydrograph.
2. **Event selection per RP.** Events with empirical RP in (RP/2, 2·RP]; for an RP above the
   record's largest empirical RP (n + 1), the 2 largest events (their shape is used and only the
   amplitude follows the RP). Fewer than 2 selected: all events. On the 46-year record RP25 still
   has its own window; RP50-1000 take the 2 largest events.
3. **Window length.** ±72 h at every station (865 10-min steps). On surge-dominated microtidal
   coasts (Baltic, Mediterranean) a quarter or more of the annual maxima still stand above MSL at
   ±72 h (18% of stations); their hydrographs end above MSL.
4. **Tide window.** The tide level during extremes is the median FES tide at the peaks of the
   selected events (≈ 1.2 × MHWS in the median). From the 10-min nodal-cycle tide, of the high
   waters within 5 cm of that level the one nearest 2011-02-13 is the window centre (the closest in
   height where none is that close). Taking the closest in height would draw among a median 117 high
   waters within 1 cm of the level, years apart: coastline nodes ~2 km apart took different dates in
   77 % of pairs, with high waters around the peak differing by decimetres and up to metres in mixed
   tides. The nearest-to-date choice gives neighbours with near-equal tides the same date (90 % of
   pairs); 5 cm lies within the spread of the level itself, a median over as few as 2 events. On
   2011-02-13 the lunar node is at 270°, where the M2, K1 and O1 nodal factors are ≈ 1. The
   validation (§5) took the closest high water. If the window already exceeds the RP level anywhere,
   only high waters whose whole window stays below the RP level qualify.
   Using the tide level of observed extremes rather than an MHWS spring tide is the main
   difference to HGRAPHER / COAST-HG, whose neighbouring high waters are 0.1-0.15 of the peak too
   low (§5).
5. **Surge shape.** The GTSM surge of each selected event over the window, smoothed
   by a 13-h running mean over the available hours (one semidiurnal period, removing the
   tide-surge interaction ripple of the residual; missing hours leave the mean rather than counting
   as zero), each event shifted so its surge maximum within ±12 h of the water-level peak sits
   at t = 0. Its positive part is normalised to 1 there and its negative part kept in metres; median
   over events of each, interpolated to 10 min. The negative part is never scaled: a rarer storm raises
   the water, it does not deepen the lows around it (normalised, the background of events with a surge
   peak of millimetres would become drops of metres at tide-dominated stations). Events are cut 18 h
   longer than the window (the shift plus half the running mean), gaps are bridged linearly and
   hours beyond the record take its end value, so every event enters the median at every hour and
   the shape has no jumps.
6. **Tropical cyclones.** No separate shape: the same construction serves RPs where the TC rate
   dominates. The annual maxima keep the ERA5 cyclones (the IBTrACS mask acts on the level fit
   only). Where ERA5 holds no strong cyclone the shape is extratropical although the level includes
   COAST-RP_TC.
7. **Fallbacks.** A Gaussian with half width at half maximum 8 h (the gauges' surges last a median of
   15-18 h above half their maximum), with the station's own tide window and no negative surge, at
   GTSM-QA stations (§3.2, `gtsm_qa_gaussian`), where no selected event has a positive surge at its
   peak (`no_surge_gaussian`), and where the slope of the scaled
   surge changes by more than 0.05 m and by more than 5% of the surge peak between 10-min steps
   (`kink_gaussian`, 950 of 208,989 hydrographs): a visible kink that rests on events with almost no surge (down to millimetres,
   the resolution of the GTSM series), which define no shape. The limit relative to the peak lets a
   large real surge keep its shape.
8. **Scaling.** Hydrograph = tide window + negative surge + a · positive shape, with a found by bisection so that the maximum
   of the sum equals the RP level exactly (all 208,989 peaks within 5e-7 m). The surge peak is
   placed on the high water (no tide-surge phase). The maximum can sit on a neighbouring high
   water (3.7% of hydrographs, median 3.7 cm above the centre), which leaves the peak value intact.

The shape is independent of SLR: the same hydrograph serves every SLR scenario of an RP.

### 3.5 Coastline nodes

To carry tide gradients between stations (estuaries, macrotidal bays), the levels file also holds
one node per FES2022 grid cell on the DeltaDTM coastline, that of the eikonal seeds: the open-sea
cells next to any land, lake or river cell (docs/methods_02 §4.1). A node blends the corrected skew-surge
models of the 5 product stations nearest it through water (shortest path outside the OSM land
polygons on 500 m cells, within 150 km; inverse water distance, power 3; quantiles and GPD parameters
averaged; in a straight line where no station lies within 150 km by water), so a Fundy head does not
take the Northumberland Strait's surge across the Chignecto isthmus and convolves them with its **own** gauge-corrected FES tide, in the atlas the version
rule picks on the node's own MHWS (§3.1). TC levels are blended the same way if the nearest station has a TC part.

A node's **hydrograph** is built as a station's (§3.4) on the node's own 10-min tide. What a node has no
record for comes from the same 5 stations at the same weights: the surge shape and negative surge each
station's hydrograph used, and the tide at its events' peaks as a share of its MHWS, applied to the node's
own MHWS. So at a macrotidal head the hydrograph rides the head's own tidal range, with the surge scaled
to the node's RP level. Stations without a hydrograph at an RP are left out; where none is left, the
Gaussian shape and the median share of all stations stand in.

### 3.5a Wave setup

Setup is 20 % of the deep-water significant wave height Hs at each high water (Dean and Walton, 2010; the
rule of Collings et al., 2024), with no de-shoaling (`src/wave_setup.py`, switch `stp.WAVE_SETUP`, on).

- **Setup model.** At a station with an ERA5 wave cell (nearest cell with waves, within 100 km), a second
  skew-surge series is S + 0.2 × Hs, Hs of the hour of each high water. It is fitted as the
  surge series is (threshold, declustering, GPD), its shape pooled over sea within 400 km from the setup
  series' own profiles.
- **Exposure e** in [0, 1] per station and coastline node, from where the storms come and how far the
  open water reaches that way. Fetch factor per direction: along 36 bearings (10° apart), the open-water
  fetch to the first land (OSM land polygons on 100 m cells) as min(fetch / 50 km, 1) (50 km as Collings
  et al., 2024), averaged per bearing over the points within 15 km along the water (Gaussian, σ 5 km); a
  point with no water within 1 km has none. Storm directions: ERA5's mean wave direction at the high waters
  above the GPD threshold of the station's setup series, weighted by their Hs; the storm directions are the
  bearings with the largest shares that together hold 90 % of it. e = the largest fetch factor over the
  storm directions, after spreading the fetch factors over direction with cos²⁰(Δθ/2) (~±25°, the
  directional spread of wind sea), so that a single open or blocked 10° bearing does not set e. A node takes
  its stations' storm directions at their blend weights and its own fetch factors. A coast open to any of
  the storm directions gets full setup; a coast in their lee, an estuary or a lagoon little or none; a
  point without storm directions (no ERA5 wave cell within 100 km, mostly under winter sea ice) none.
- **Blend.** A station's model is the quantile blend (1 − e) × surge model + e × setup model; a node blends
  its stations' surge and setup models alike at its own e. The setup is thus part of the surge: it lifts the
  RP levels and the surge part of the hydrograph (§3.4 scales the surge to the level), and decays inland with
  it in the eikonal model, not with the static level. The levels without setup stay in `rp{RP}_no_setup_m`.
- The band (§3.3) bootstraps both models (the setup series rebuilt for each resample) and blends their
  offsets by e.
- **TC part.** COAST-RP has no wave setup. Its level at each RP gains e × 0.2 × the ERA5 cyclone Hs of
  that RP (`tc_hs_at_rps`). Each run of the station's cyclone hours (§4 step 2) is one cyclone with its
  peak Hs (runs < 72 h apart merge, as skew-surge clusters do); the k-th largest of the record's peaks
  has the RP record years / k and RPs more frequent than the most frequent cyclone get none. Above the
  station's median peak a GPD gives the Hs, also beyond the record: its shape pooled over 400 km over
  sea from the stations with ≥ 3 excesses (as the surge shape, §3.2 step 3), its scale the station's
  own. A station with fewer excesses interpolates its peaks on log RP and keeps the largest beyond the
  record. A node takes its stations' weighted Hs per RP and its own e. ERA5 underestimates Hs in
  cyclones, so this is a lower bound.

### 3.6 Station-to-tile interpolation

Coastline seeds and the static level of each tile are the inverse-distance mean (k = 5, power 3)
over stations and nodes in the same ocean component. Leave-one-out at 22,670 stations: RP100 MAE
5.7 cm, p90 14.3 cm; the error grows with station spacing (2 cm within 5 km, ~20 cm beyond 50 km).

### 3.7 Downstream use

- **Scenario levels** (`prepare_boundary_conditions.py`):
  total(RP, SLR) = storm tide(RP) + MDT + 2020 offset + SLR fingerprint, where MDT (AVISO
  CNES-CLS22) re-references local MSL to the geoid of the DEM, the 2020 offset is the AR6
  global-mean rise from the MDT epoch to 2020 (0.049 m, regionalised) and the fingerprint is the
  AR6 regional pattern without vertical land motion scaled to the target global-mean SLR. Both
  divide the station's AR6 2100 value (total - verticallandmotion) by the area-weighted (cos
  latitude) mean of the AR6 grid, 0.556 m for SSP2-4.5 (AR6's global mean).
- **Volume cap** (correction C): each coast-connected flood patch holds at most what it can store
  during the hydrograph of the nearest station or coastline node at that RP (docs/methods_02 §2.4).
- **SFINCS** (`sfincs_tiles/build_coast_forcing.py`, docs/methods_04a): every waterlevel-boundary
  cell, 3 cells (360 m) seaward of the eikonal's coastline, gets its own series: the IDW blend
  (k = 5, power 3) of the RP100 hydrographs of the stations and coastline nodes within 55 km (the nearest
  nodes, ~3 km apart), each relative to its own
  peak (the nearest station's shape where none is that close), shifted so its maximum equals the
  eikonal seed level at the nearest coastline cell (stations + coastline nodes, RP100 SLR_0 incl.
  MDT and 2020 offset). SFINCS builds each boundary cell's series from its two nearest forcing
  points; the points start at one per 4 × 4 block of cells and are densified until that
  reproduces every cell's series within 5 cm (`choose_points`). The series span the whole
  hydrographs (±72 h), their first 12 h blended in from local MSL, where every ocean cell starts
  (`sfincs.start_ramp_hr`).

### 3.8 Fallback source

`boundary_conditions.storm_tide_source: coast_rp` uses COAST-RP levels and the COAST-HG RP100
hydrograph for every RP. A marker file next to the scenario NetCDFs records the source they hold;
a config asking for the other source stops instead of mixing them.

## 4. Code implementation

### 4.1 Entry point and data flow

```
python preparation/run_preparation.py storm_tide_product   # then: boundary_conditions
```

[prepare_storm_tide_product.run](../preparation/prepare_storm_tide_product.py) runs, in order:

| Step | Function | Output |
|---|---|---|
| FES2022 decompressed, tide bases (hourly 1979-2024 for the gauges' harmonic fits and the record, 10-min nodal cycle) | `tide_prediction.ensure_local_fes`, `_bases` | cache |
| GESLA records, gauge-GTSM pairs, gauge harmonic fits, gauge/FES MHWS | [gauge_pairs](../preparation/prepare_storm_tide_product.py) | `gauges/gauges.parquet`, `gauges/gauge_constants.npz` |
| COAST-RP stations matched to GTSM points | `stp.match_stations` | `stations.csv` |
| GTSM series at stations (1979-2024; the 1950-1978 store with a 1950 record start) | `gtsm_series.extract_series` | cache (int16 mm, station-major) |
| Tide-correction gauges | [tide_gauge_table](../preparation/prepare_storm_tide_product.py), [tide_correction.gauge_table](../src/tide_correction.py) | `gauges/tide_gauges.parquet` |
| Atlas choice and tide factor per station | [station_atlas](../preparation/prepare_storm_tide_product.py) | cache (`fes_constants.npz`, `fes_mhws.npz`) |
| TC levels, IBTrACS mask and basin | `stp.tc_hours`, `station_basins` | in memory |
| GPD profile likelihoods, pooled shape | `stp.build_profiles`, [pooled_shapes](../src/storm_tide_product.py) | `shape_profiles.parquet` |
| Levels and hydrographs per station | `stp.build_stations` → [station_product](../src/storm_tide_product.py) | `levels.parquet`, `hydrographs.npy`, `hydrograph_info.parquet`, `surge_models.npy` |
| Coastline nodes | [node_levels](../preparation/prepare_storm_tide_product.py), `stp.build_nodes` | `node_levels.parquet` |
| Product files | [export_levels](../src/storm_tide_product.py), [export_hydrographs](../src/storm_tide_product.py) | `GFM_storm_tide_levels.nc`, `GFM_storm_tide_hydrographs.nc` |

Stations are processed in chunks of 25 in a process pool (`storm_tide_product.workers`). The
cache (~30-45 GB) holds derived copies of raw inputs only and is reused across runs; `force=True`
recomputes everything else. Run time is dominated by the GTSM extraction (900 monthly files read
in full) and two passes over the stations.

`run_preparation.py storm_tide_product --hydrographs-only` ([run_hydrographs](../preparation/prepare_storm_tide_product.py);
on the HPC `gfm_hpc.py product --hydrographs-only`, plan `hpc/plans/storm_tide_hydrographs.yml`) rebuilds
`hydrographs.npy`, `surge_parts.npy`, `hydrograph_info.parquet`, `node_hydrographs.npy` and the hydrograph
file of a complete build on its levels, for a change to the hydrograph generator (§3.4). It takes each
station's and node's tide and stations from the caches through the build's own code (`station_tides`,
`node_inputs`) and stops, replacing nothing, where they no longer give the levels' atlas, MHWS, tide factor
or stations, or the stations' tide at the event peaks.

### 4.2 Module map

| Module | Content |
|---|---|
| [src/storm_tide_product.py](../src/storm_tide_product.py) | constants, TC mask, basins and setup, pooled shape, [rp_levels](../src/storm_tide_product.py), [station_surge_model](../src/storm_tide_product.py), [station_product](../src/storm_tide_product.py), nodes, export |
| [src/wave_setup.py](../src/wave_setup.py) | fetch factors per direction (smoothed along water), storm directions, exposure, ERA5 wave store |
| [src/skew_surge.py](../src/skew_surge.py) | high waters, skew surges, declustering, GPD fit and profile likelihood, exceedance, convolution |
| [src/storm_tide_hydrograph.py](../src/storm_tide_hydrograph.py) | [annual_maximum_events](../src/storm_tide_hydrograph.py), [rp_event_selection](../src/storm_tide_hydrograph.py), [median_surge_parts](../src/storm_tide_hydrograph.py), [high_water_window](../src/storm_tide_hydrograph.py), [rp_hydrograph](../src/storm_tide_hydrograph.py) / [scale_to_peak](../src/storm_tide_hydrograph.py). The HGRAPHER port (`cell_hydrograph`) is in studies/boundary_forcing/cell_hydrograph.py. |
| [src/tide_prediction.py](../src/tide_prediction.py) | FES models via pyTMD, constant extraction (20 km extrapolation), basis prediction, harmonic fit, MHWS, [version rule](../src/tide_prediction.py) |
| [src/tide_correction.py](../src/tide_correction.py) | GESLA short harmonic fits, [correction_factors](../src/tide_correction.py) |
| [src/gesla.py](../src/gesla.py), [src/gtsm_series.py](../src/gtsm_series.py) | GESLA metadata, deduplication, record extraction (UTC, QC 1-2); GTSM station-major store |
| [src/boundaries.py](../src/boundaries.py) | product file names, `storm_tide_levels_path`, [storm_tide_hydrograph_path](../src/boundaries.py), static level |
| [preparation/prepare_boundary_conditions.py](../preparation/prepare_boundary_conditions.py) | MDT, 2020 offset, SLR fingerprints → scenario NetCDFs |
| [src/event_volume.py](../src/event_volume.py) | `VolumeCap`, [load_coast_hg](../src/event_volume.py) (reads both COAST-HG and the product) |
| [src/eikonal_runner.py](../src/eikonal_runner.py) | `build_volume_cap`: hydrograph at the scenario RP |
| [sfincs_tiles/build_coast_forcing.py](../sfincs_tiles/build_coast_forcing.py) | RP100 series per coast-boundary cell (IDW of the stations' peak-relative hydrographs, shifted to the eikonal seed level) and its forcing points (`choose_points`) |

### 4.3 Configuration

`snakemake_workflow/config/config.yml`:
- `boundary_conditions.storm_tide_source` (`gfm_product` | `coast_rp`), `storm_tide_product_dir`;
- `storm_tide_product`: `cache_dir`, `workers`; the raw inputs come from the data catalog (`coast_rp`,
  `fes2014_ocean_tide`, `fes2022_ocean_tide`, `gesla`, `gtsm_era5_surge`, `ibtracs`, `land_polygons`);
- `simulation.flooding.knn` / `idw_power` (station interpolation) and `simulation.flooding.volume_cap`.

Method constants are module-level in the source, not config, so that the product is defined by
the code version:

| Constant | Value | Meaning |
|---|---|---|
| `skew_surge.THRESHOLD_Q` / `DECLUSTER_HR` | 0.995 / 72 h | GPD threshold quantile; declustering window |
| `tide_statistics.HW_PROMINENCE` / `LOW_WATER_BAND` | 0.1 / 0.25 | low-water-bump rule (fractions of the 25-h range) |
| `tide_statistics.DOUBLE_HW_HR` / `DOUBLE_HW_PROMINENCE` / `DOUBLE_HW_BAND` | 6 / 0.2 / 0.5 | maxima next to a higher one that are not high waters |
| `skew_surge.SPIKE_M` / `storm_tide_product.GTSM_QA_JUMPS` | 2.0 m / 5 | despike threshold; jumps that send a station to COAST-RP |
| `POOL_KM` / `TAIL_UNCERTAIN_SHAPE` | 400 km / 0.2 | GPD shape pooling radius; tail flag |
| `GAUGE_GTSM_KM`, `MIN_YEARS` | 10 km, 15 | gauge-pair criteria (`MIN_YEARS` also the GESLA record span) |
| `DEMEAN_GTSM` | True | GTSM residual without its annual means |
| `SPREAD_OVER_SEA`; `SEA_CELL_M`, `SEA_SUPERSAMPLE`, `SEA_BLOCK_DEG` | True; 2 km, 4, 2° | the shape pool counts distance along the shortest path over sea (water outside the OSM land polygons, channels ≥ 500 m open) \| False: great circle |
| `TC_MASK_KM`, `TC_MASK_RMAX_FACTOR`, `TC_MASK_RMAX_KM`, `TC_MASK_AFTER_HR` | 250 km, 5, 50 km, 48 h | cyclone mask (COAST-RP's rule) |
| `TC_HS_THRESHOLD_Q`, `MIN_TC_HS_EXCESSES` | 0.5, 3 | cyclone Hs GPD threshold (quantile of the cyclone peaks) and the excesses it needs |
| `GAUGE_STATION_KM` | 25 km | gauge-to-station match in the gauge scores |
| `HALF_WINDOW_HR` | 72 h | hydrograph half window |
| `MAX_KINK_M` / `MAX_SHAPE_KINK` | 0.05 m / 0.05 of the peak per 10-min step | kink of the surge; above both the Gaussian |
| `SMOOTH_HR`, `MIN_EVENTS` | 13 h, 10 | surge smoothing; minimum annual maxima |
| `GAUSSIAN_HALF_WIDTH_HR` | 8 h | fallback surge shape |
| `TIDE_WINDOW_TOLERANCE_M`, `TIDE_WINDOW_REFERENCE` | 0.05 m, 2011-02-13 | tide window: the high water within the tolerance of the target nearest the reference date |
| `storm_tide_hydrograph.RP_WINDOW_FACTOR`, `LARGEST_EVENTS` | 2, 2 | event selection per RP |
| `tide_correction.CORRECTION_KM` | 25 km | tide correction radius |
| `storm_tide_product.NODE_WATER_KM`, `NODE_WATER_CELL_M`, `NODE_WATER_SUPERSAMPLE`, `NODE_BLOCK_DEG` | 150 km, 500 m, 4, 1° | a node's stations through water (sub-cells keep 125 m channels open; one window per block) |
| `tide_prediction.VERSION_*`, `FES2022_OK_M` | 1.5, 1.25 m, 25 km, 0.25 m, 50 km; 0.25 m | FES version rule |

### 4.4 Output format

- `GFM_storm_tide_levels.nc`: COAST-RP layout (`stations`, `station_id`, `station_x/y_coordinate`,
  `storm_tide_rp_XXXX`, m above local MSL), plus `level_source` (`product` | `coast_rp` |
  `failed` | `coastline_node`; `failed` stations raised during the build, carry COAST-RP's levels
  and no hydrograph, and are counted in the run log), `atlas`, `gpd_shape` and the two flags; coastline nodes appended as
  `node_<n>`.
- `GFM_storm_tide_hydrographs.nc`: `storm_tide_hydrograph(stations, return_period, time)`, 10-min
  steps over ±72 h around the peak at time 0 (all NaN at a station without hydrographs), m above
  local MSL, stored as int16 millimetres (`scale_factor` 0.001, ±32.767 m); coastline nodes appended as
  `node_<n>`, one chunk per 128 points and return period.

## 5. Validation evidence

Main sources: `studies/boundary_forcing/INPUT_ANALYSIS.md` §3-8 and
`studies/boundary_forcing/boundary_forcing_input_analysis.md` (figures fig01-fig31).

**Tide.** GTSM's tide is 7-8% too high against gauges; FES matches better. Gauge correction of the
FES amplitude (2,500 usable gauges, own site left out, FES2022): mean relative amplitude error
27 % (FES at the gauge) → 18 % (kriged factor; median factor 17.8 %, difference within the
bootstrap 90 % interval); gauges off by more than 25 %: 423 → 268. Kriging halves the stations with a factor < 0.5 or > 2 (70 → 29), mainly
by weighting single gauges 15-24 km away less. Water-path distances in the kriging score worse
(+0.8 percentage points) because of the 100 m water grid and coastline stations snapping into
rivers.

**Return levels** at 618 gauges with a station within 25 km; reference = the gauge's own skew-surge
convolution; scored with a gauge surge ratio r (r rebuilt without the gauge; decision 3 of
`docs/findings/storm_tide_product.md`) and without wave setup. Station − gauge,
median / MAE (m):

| | RP10 COAST-RP | RP10 product | RP100 COAST-RP | RP100 product |
|---|---|---|---|---|
| ETC-dominated (451) | −0.017 / 0.179 | +0.014 / 0.108 | −0.068 / 0.244 | −0.000 / 0.160 |
| TC-dominated (167) | −0.192 / 0.239 | −0.006 / 0.119 | −0.247 / 0.443 | +0.007 / 0.353 |

Large regional departures from COAST-RP are on the gauges' side: southern North Sea 0.6-1.0 m
lower (COAST-RP exceeds the gauge GEV by 0.9-1.1 m), western Baltic 0.3-0.9 m higher, macrotidal
basins 2-4 m higher (GTSM's tide too small).

**Hydrographs** at 698 quality GESLA sites, RP 2-100, against the gauge's own annual maxima of the
same RP window; production's 1950-2024 record; cells = 4 tidal-range classes × 5 RPs:

| Variant | Cells within ±15% on T(0.25), T(0.5), nb24 | Median deviation T(0.25) / T(0.5) / nb24 |
|---|---|---|
| generator, smoothed surge (on COAST-RP's levels) | 14 of 20 | 7% / 4% / 3% |
| the production file's hydrographs (695 gauges) | 15 of 20 | 12% / 3% / 2% |
| HGRAPHER port | 0 of 20 | 54% / 18% / 16% |
| COAST-HG (RP100 only) | 0 of 4 | 57% / 31% / 11% |

T(x) = hours within x × peak of the peak, i.e. above (1 − x) × peak; nb24 = level of the next-day high water relative to the peak. Flood
impact (SFINCS 1-D sill experiments, 2,910 runs, generator on the 1979-2024 record): the generator's flood volume is within 10% of the
median of real gauge events at RP2 and RP10, inside their own 16-22% event-to-event spread. Median
T(0.25) at RP100 is 12 h against COAST-HG's 6 h over all stations north of 60°S.

**Caveat.** COAST-RP_TC is used as published. At the 167 TC-dominated gauges the masked ETC fit plus
COAST-RP_TC sits 0.13 m below the gauges' RP100 reference at the median (MAE 0.369 m; 2026-12-01
build, before the mask took COAST-RP's rule); the gauge references rest on 15-20 years with one or two
hurricanes.

## 6. Assumptions

- Skew surge is independent of the tide (convolution); the hydrograph places the surge peak on a
  high water.
- The ETC hydrograph shape at RP ≥ 50 is that of the largest observed events; its width falls with
  RP only through the growing surge share of the peak.
- Tide and hydrograph shape are unchanged under SLR.
- The TC component is COAST-RP_TC (synthetic STORM tracks) as published; its hydrograph shape is that
  of the station's GTSM events, and its wave setup uses ERA5's cyclone Hs.
- Wave setup is 20 % of the deep-water Hs of the nearest ERA5 wave cell, scaled by the fetch the storms see
  (§3.5a); runup is not included. Gauges in harbours cannot validate the setup.
- The GTSM residual is barotropic: it carries the wind- and pressure-driven seasonal cycle but not
  the steric one, and Sa/Ssa are removed from the tide.

## 7. Points for review

Conceptual:
1. **Joint probability and TC handling**: ETC fit masked as COAST-RP masks its own ETC part, plus
   COAST-RP_TC as published, rates added. Without the mask the TC-dominated gauges score better
   (RP100 median / MAE −0.03 / 0.328 m against −0.13 / 0.369 m) because the observed cyclones then
   count in both parts; the product keeps COAST-RP's separation and reports the gap.
2. **GPD shape pooling at 400 km** (TC and non-TC stations pooled together) and RP250-1000 from a
   46-year record.
3. **Hydrograph construction**: tide level of observed extremes, 13-h smoothing, median shape,
   surge peak on high water. Known misses of the production file: RP2 and RP10 T(0.25) 15-24% short
   below a 2 m spring range, RP25 22% long below 1 m; overflow above 0.9 × peak 14-35% short on
   ranges above 1 m (the mild direction of error for flood volume).
4. **TC hydrographs**: no TC shape; at strongly cyclone-dominated stations the overflow above 0.75-0.9 ×
   peak is 26-32% high (50 gauges, RP10-100), unverified beyond RP100 and in the North Indian Ocean.
5. **Coastline node stations**: a node takes its stations through water within 150 km; deeper in a fjord or
   estuary, or behind a channel narrower than 125 m, it falls back to the nearest in a straight line.
6. **SLR invariance** of the hydrograph and tide.
7. **SFINCS forced at RP100 only** for the calibration of the eikonal friction; the volume cap uses
   the per-RP hydrographs at all RPs.

Implementation:
8. **Generator validation set-up.** The generator is validated with hydrographs scaled to
   COAST-RP and without the high-water ceiling; production scales to the product's levels.

## 8. References

- Aleksandrova, N., Veenstra, J., and Muis, S. (2026). Global dataset of storm surges and extreme sea
  levels for 1950-2024 based on the ERA5 climate reanalysis. *ESSD* 18, 5759-5771.
- Collings, T. P., et al. (2024). Global application of a regional frequency analysis to extreme sea
  levels. *NHESS* 24, 2403-2423.
- Dean, R. G., and Walton, T. L. (2010). Wave setup. In: Kim, Y. C. (ed.), *Handbook of Coastal and
  Ocean Engineering*, World Scientific, 1-24.
- Dullaart, J. C. M., et al. (2021). Accounting for tropical cyclones more than doubles the global
  population exposed to low-probability coastal flooding. *Commun. Earth Environ.* 2, 135 (COAST-RP).
- Dullaart, J. C. M., et al. (2023). Enabling dynamic modelling of global coastal flooding by
  defining storm tide hydrographs. *NHESS* 23, 1847-1862 (HGRAPHER, COAST-HG).
- Haigh, I. D., et al. (2020). The tides they are a-changin'. *Rev. Geophys.* 58, e2018RG000636.
- Haigh, I., et al. (2026). GESLA Version 4: Further enhancements to the global higher-frequency
  sea-level dataset. *Earth Syst. Sci. Data Discuss.* [preprint], https://doi.org/10.5194/essd-2026-809.
- Horsburgh, K. J., and Wilson, C. (2007). Tide-surge interaction and its role in the distribution
  of surge residuals in the North Sea. *J. Geophys. Res.* 112, C08003.
- Lyard, F. H., et al. (2021). FES2014 global ocean tide atlas. *Ocean Sci.* 17, 615-649; FES2022b
  (AVISO+).
- Muis, S., et al. (2020). A high-resolution global dataset of extreme sea levels, tides, and storm
  surges, including future projections. *Front. Mar. Sci.* 7, 263 (GTSM).
- Knapp, K. R., et al. (2010). The International Best Track Archive for Climate Stewardship
  (IBTrACS). *Bull. Amer. Meteor. Soc.* 91, 363-376.
- Williams, J., et al. (2016). Tidal modulation of storm surges. *Geophys. Res. Lett.* 43, 9277-9283
  (skew-surge independence).
