# Storm-tide product: decisions of the external review and the gauge checks

**Outcome:** the production product (`src/storm_tide_product.py`, `preparation/prepare_storm_tide_product.py`,
`boundary_conditions.storm_tide_source: gfm_product`) fits each station on the 1979-2024 record with
the IBTrACS mask at stations with a COAST-RP TC part (COAST-RP's own rule for its ETC part), a GPD shape
pooled over sea within 400 km without a cap, COAST-RP_TC as published with wave setup from ERA5's cyclone Hs
(the COAST-RP_TC shift of decisions 2 and below is not used),
no gauge surge ratio r (decision 3), wave setup, a kriged gauge correction of the FES tide with through-water (OSM) neighbours, and
coastline nodes. Method and gauge validation: `studies/boundary_forcing/INPUT_ANALYSIS.md` §8 (§8.7 for
the production levels); figures `gauge_validation_{regions,tide_neighbours}` (`<data_root>/investigations/boundary_forcing/figures/`). Study data:
`<data_root>/investigations/boundary_forcing/`. Review brief:
`<data_root>/inputs/Storm-tide product review.md`. Open questions: TODO.md, Boundary forcing.

Scores are at the GESLA gauges, gauge left out of the tide factor and, in builds with r, of r; "TC-dominated" are the
gauges whose COAST-RP station has a dominant TC part.

## Review decisions 1-6

1. GPD shape: the heavy station shapes are not noise. Stations with a TC part have 753 MLE shapes
   > 0.35 against 6 expected from a light tail at their storm counts (91 separate 5-deg cells);
   without a TC part 70 against 15 (`open_guesses.py shape_noise`).
2. Cyclone mask (`tc_scale`, `tc_jumps`): the masked fit plus COAST-RP_TC shifted by 0.24 m (fitted
   per basin, basin left out; 0.18 m WP) gives TC-dominated RP100 MAE 0.363 against 0.361 m, 10-90 %
   -0.64..+0.42 against -0.59..+0.51 m; shapes > 0.35 753 -> 69; RP1000 - COAST-RP p99 1.16 instead
   of 2.06 m (max 3.2 instead of 8.4 m); neighbour jumps unchanged; RP2 MAE (all gauges) 0.104
   instead of 0.088 m, because the shift also lifts COAST-RP_TC's flat tide floor. Scaling instead of
   shifting is worse (MAE 0.413 m). No tapered shift or other device that only improves the fit.
   Masked without a shift: TC-dominated RP100 median -0.165 m, MAE 0.391 m (unmasked double count
   -0.027 / 0.361 m); non-TC-dominated gauges unchanged (0.164 / 0.163 m).
3. Gauge ratio r (`r_variants`): covariate fallback r = 1.03 x S10^-0.32 (S10 = GTSM RP10 skew surge,
   m; cap 2) where fewer than 3 gauges lie within 500 km, fitted on all calibration gauges
   (`storm_tide_product.ratio_covariate`). Sparse gauges RP100 MAE 0.194 instead of 0.226 m, bias
   -0.03 instead of -0.11 m; all 451 gauges 0.157 instead of 0.163 m. A fallback of 1 is worse;
   dropping gauges with S10 < 0.2 m changes nothing; an additive offset leaves +3 cm RP10 bias. The
   high ratios are open-ocean islands and Peru-Chile (S10 ~0.1 m), not estuaries. Leave-one-out r
   MAE at the 197 sparse gauges 15 % instead of 23 % (fig30c). It overshoots on calm coasts where
   GTSM is right: East Africa (Zanzibar r 0.79, Lamu 1.08, S10 ~0.24 m) gets r ~1.6, a surge-signal
   uncertainty of 0.59 m (fig29). Closed: production applies no r; the code of this study (`r_variants`,
   the ratio fallback, `boundary_uncertainty.py`'s surge-signal component, fig30) was last in commit 9466950.
4. Record length (`long_record`; all 23,211 stations rebuilt on 1950-2024, method unchanged; store
   and FES basis in `<data_root>/investigations/boundary_forcing/product_checks/open_guesses/long_record`): the cyclone
   tail stays. TC-part shapes > 0.35: 737 instead of 753, the 75-year median at those stations still
   0.40; 245 drop out and 229 enter, so single storms set the shape (Hangzhou Bay, Pilbara RP1000 up
   to +3.2 m from 1950-1978 storms). Without a TC part 33 instead of 70 (heavy ETC shapes are mostly
   noise). Gauge RP100 MAE 0.202 m (75 years) against 0.195 m (46 years), TC-dominated 0.364 against
   0.361 m. Early/late RP10 skew-surge ratio median 1.00 (TC part 1.04, no TC part 0.985): no
   pre-1979 storm deficit in ERA5. Production uses 1979-2024 (`tide_prediction.RECORD_START`): IBTrACS,
   which masks the cyclones, has half the later tracks per year in the East Pacific of 1950-1965 and two
   thirds in the North Atlantic (the data catalog's `ibtracs` is the full `ibtracs.ALL.list.v04r01.csv`).
5. Tile interpolation (`tile_interpolation`, `coastline_nodes`): coastline seeds interpolating
   total levels never exceed their nearest stations in an estuary (Fundy: Cape Enrage MHWS 5.0 m
   forces Shepody Bay and Cumberland Basin). FES2022 at coastline points is plausible in places
   (Hopewell Cape MHWS 7.6 m, Joggins 6.2 m) but not in narrow estuaries: Petitcodiac / Amherst Point
   12.8 / 11.5 m (spring range 22-23 m, above Fundy's ~16 m maximum), Rosyth 1.55 m below Leith
   2.51 m. Native cells do not help (`inputs/fes2022b/mask_fes2022B.nc` marks Amherst Point and
   Rosyth native). GESLA records (first 2 years, M2 by least squares, 2,717 gauges with coverage
   >= 70 %; `open_guesses/fes_check/fes_vs_gesla_all.parquet`): FES M2 MAE 0.12 m, 385 gauges off by
   > 25 % in both directions (St Lawrence: Quebec, Ile aux Coudres FES 0.8 vs 1.8-2.0 m; Bangladesh:
   Khepupara 0.06 vs 0.87 m; Alaska/BC fjords, Ungava, the Fundy tidal rivers: Hantsport 13.8 m
   observed vs 19.3 m, Moncton 8.3 vs 21 m). A gauge correction (median log gauge/FES M2 ratio of
   the other gauges within R) gives MAE 0.099 / 0.089 / 0.095 / 0.103 / 0.116 m for R 10 / 25 / 50 /
   100 / 200 km (0.121 m uncorrected). With the corrected tides at the 618 scored gauges, the
   decomposition (skew surge interpolated, convolved with the local tide) scores as the total-level
   IDW (RP100 0.195 vs 0.194 m); where the tide correction exceeds 10 % (72 gauges) RP100 0.332 m
   with corrected station tides and 0.350 m with the corrected local tide, against 0.377 m. Built
   into the tiles: coastline nodes (`src/coastline_nodes.py`, one per FES2022 grid cell of DeltaDTM
   coastline) appended to the product levels; each node blends its knn nearest stations' corrected
   skew-surge models by distance and convolves them with its own gauge-corrected FES tide; the seeds
   take IDW over stations and nodes together. Nodes take their own shape and TC part.
6. Pooled shape (`open_guesses.py pooled_shape`, last in commit 3d7a449): on 1950-2024 with the mask, each station's shape maximises the
   summed profile likelihood of the stations within 100 / 300 / 1000 km (scale per station). Shapes
   > 0.35 at TC-part stations: 753 in the unpooled 46-year fit, 6 per station on 75 masked years, 0
   pooled at any radius; without a TC part 32 -> 3 (100-300 km). Change of a station's shape from
   1979-2024 to 1950-2024 (|full - late| p50 / p90): 0.06 / 0.16 alone, 0.04 / 0.11 at 100 km,
   0.02 / 0.08 at 300 km, 0.02 / 0.05 at 1000 km. Cap and no cap score the same (<= 3 mm), and
   pooling does not change the gauge scores (RP10-100 MAE within 3 mm), so the radius rests on
   stability: pooled at 300 km over all stations except the GTSM-QA ones (TC and non-TC together),
   no cap. The mask also covers IBTrACS storms without any wind on record (most pre-1979 SI/SP/NI
   tracks); the wind-only run is in `open_guesses/pooled_shape_wind_only`.

Flags in `levels.parquet` and the levels file: `flag_tail_uncertain` (pooled shape > 0.2),
`flag_tc_coast` (a COAST-RP TC part; `tc_dominant_rp*` is also stored), `flag_no_setup` (no wave setup model).

## First production build against the gauges

618 gauges (levels) and 698 (hydrographs), `<data_root>/investigations/boundary_forcing/builds/phase1_build_a`; `level_product_gauges.GaugeCheck`
builds from production's inputs (in-sample parity with `levels.parquet`: 0.00 m).

- RP100 MAE 0.219 m (build of 2026-11-07: 0.217, COAST-RP 0.298), RP2 0.099 (0.088); TC-dominated
  RP100 bias -0.044 (COAST-RP -0.247). Better in ENA, NPO, EPO, WNA, SPO; worse in NWN (RP100 0.339
  vs 0.252), EAS (0.209 vs 0.172), NEU (0.181 vs 0.155), WCE and SEA (bias +0.145).
- One ingredient out at a time (`open_guesses.py ingredients`): the TC shift raises RP2 at stations
  with a TC part (MAE 0.080 without it, 0.102 with; SEA, SPO, EPO) but is needed at RP100
  (TC-dominated bias -0.134 without, -0.044 with); the tide factor costs NWN (RP100 0.279 without,
  0.339 with) and WCE (0.115 / 0.149) and helps WNA (0.172 with, 0.244 without), ENA, NZ, SAU; the
  IBTrACS mask costs EAS (0.173 without, 0.209 with); the 1950 record costs NEU 1 cm; the pooled
  shape < 1 cm everywhere. NEU's remaining gap to the 2026-11-07 build is none of the four.
- Hydrographs (`generator_validation.py --record-cache`): the 1950-2024 record changes the
  generator_smooth overflow ratios by <= 0.09 and no tidal class's pass_overflow except (0,1] m RP10
  (0.89 instead of 0.90, at the tolerance); 1-20 m coasts stay 15-25 % short. The event selection
  relative to the record scores all 698 sites at RP25-100.

## Diagnostics and the production choices

`studies/boundary_forcing/review_diagnostics.py`, `<data_root>/investigations/boundary_forcing/builds/phase2`, gauge left out:

- Basin shift: own-basin fits differ (WP 0.26, NA 0.09, SP 0.26, SI 0.13, NI 0.03 m); with the basin
  left out each basin gets the others' (WP 0.14, NA 0.25). Bootstrap 90 %: WP own 0.20-0.29, NA own
  0-0.31.
- TC raise, scored with every TC-dominated gauge within 300 km of the scored gauge left out of the
  fit (`basin_fit_cv`; TC-dominated RP100 bias / MAE): no raise -0.131 / 0.362; basin shift, basin
  left out -0.032 / 0.353; own basin 0.017 / 0.354 (in sample 0.336: the gain is overfit); one value
  over all basins (0.22 m) -0.005 / 0.353; surge scale 0.016 / 0.393 own basin, -0.008 / 0.436 all
  basins. A scale of COAST-RP_TC above its RP2 floor leaves RP2-10 unchanged but widens RP50-100 MAE.
  Chosen: one shift over all basins.
- Mask: ET track points are 0.1 % of the masked annual maxima in EAS (12 % ENA); a mask without them
  changes no score. The mask drops 23 % of EAS's annual maxima; EAS's gap is the left-out shift.
- Tide neighbours along water: through GEBCO water (15") NWN RP100 0.236 m and WCE 0.124 m, but GEBCO
  disconnects inlets (Bamfield +0.83 m, WNA 0.212 m); through water outside the OSM land polygons
  (100 m cells, 25 m sub-cells): amplitude error over 2,373 gauges 15.5 % (the 25 km rule 15.5 %,
  GEBCO 16.2 %), RP100 MAE all gauges 0.216 m (25 km rule 0.219), NWN 0.277, WNA 0.158, WCE 0.139.
  Chosen: OSM.
- r: r_rp50 / r_rp10 median 1.01-1.04, r_rp2 / r_rp10 0.97-0.99 (p10-p90 at >= 40 years 0.92-1.11).
  Independent covariates are weak (|Spearman| <= 0.15 for depth, shelf width, tidal range; S10
  -0.58); fallback at the 98 isolated gauges (ln r MAE): power law on S10 0.26, with covariates 0.24,
  median r 0.45, r = 1 0.56 (decision 3).
- Surge-tide independence: q99.9 skew surge top / bottom high-water tertile 0.92-0.96 at gauges
  (GTSM on FES 0.80-0.94); level bias by tidal-range class within +-4 cm.
- Seasonal gap (gauge minus GTSM monthly cycle in the annual-maximum months): median +2.8 cm, p90
  +8 cm; EAS +7, WNA +7, SEA +5 cm; FES Sa+Ssa there is ~0. Not corrected: a few cm against an RP100
  MAE of 0.22 m.
- Despike: 0 hours dropped within the IBTrACS mask hours at 9,232 TC-part stations.

The production build with both choices (`<data_root>/investigations/boundary_forcing/builds/phase3_build_b`): RP100 MAE 0.215 m
(0.219 before the two choices), TC-dominated bias -0.001 (-0.044), EAS RP100 bias -0.020 (-0.082),
NWN 0.278 (0.339); RP2 at TC-part stations +0.048 (+0.040), EAS RP2 MAE 0.075 (0.060), SEA 0.199
(0.170). Tables in `<data_root>/investigations/boundary_forcing/tables/gauge_validation/`.

## Tide-gauge data checks and the kriged tide factor

- Data checks in `src/tide_correction.py` (deduplication among usable fits, `EXCLUDED_RECORDS`):
  2,500 usable gauges instead of 2,373; Gulf of Trieste factor 1.03 instead of 0.05 (MHWS +0.41 m),
  Turks and Caicos 1.0 instead of 3.39 (MHWS -0.79 m), Wadden Sea 0.88 instead of 1.0 from recovered
  Dutch gauges; 408 station factors change by > 1 %, 81 MHWS by > 5 cm; LOO amplitude MAE 14.74 %
  instead of 14.83 %.
- Kriging: the tide factor is simple kriging of ln(gauge/FES) towards 0 (`kriged_log_ratio`,
  src/tide_correction.py:208; `CORRELATION_KM` 22.6, exponential, no nugget, sill at the variance
  about 0). Against the median: gauge LOO +0.24 pp MAE (90 % CI -0.19..+0.76, neutral); stations
  with a factor < 0.5 or > 2: 29 instead of 70; single-gauge corrections of > 0.5 m MHWS from gauges
  15-24 km away shrink by ~40-60 % (George River 0.48 instead of 0.22, Ile Haute 0.6 instead of 0.32,
  Khepupara's far stations 1.7-1.8 instead of 3.81). A free-sill fit gave -0.47 pp LOO but an invalid
  model (sill 30x the variance, no shrinkage). Kriging on water-path distance (OSM 100 m grid, range
  28.9 km) is worse: +0.84 pp LOO against great-circle kriging (90 % CI +0.50..+1.21), 50 extreme
  station factors instead of 29; its variogram is noisier at short range, and coastline stations
  that snap into rivers shorten their paths (Moulmein 5.5 km straight, 0.4 km by water).
- Rescored at the 618 scored gauges (`<data_root>/processed_inputs/storm_tide_product_kriging`):
  RP100 MAE 0.212 m (median factor 0.215), RP2 0.096 (0.100), better at every RP (90 % CI excludes
  0); spring range > 4 m RP10 0.165 (0.189), 2-4 m 0.144 (0.139); hydrograph acceptance unchanged
  (15 of 20).
- A narrow-point (inlet width) rule worsens the LOO amplitude MAE at every width from 250 to 2,000 m
  (+0.25 to +9.6 pp), mostly by isolating gauges in narrow water; several suspected cases are real
  (the Laguna Madre stations lie in the lagoon; George River corrects a FES2022 artefact).
- Correction radius with kriging (`open_guesses.py tide_correction`): gauge LOO amplitude MAE 0.139 /
  0.123 / 0.119 / 0.119 m at 10 / 25 / 50 / 100 km. On the production path (stations corrected,
  then IDW to the gauge) the radius barely matters: all gauges 0.130 / 0.129 / 0.129 / 0.130 /
  0.130 m at 10 / 25 / 50 / 100 / 200 km, macrotidal gauges 0.233 / 0.244 / 0.251 / 0.252 / 0.252 m.

## Rules taken as estimates (INPUT_ANALYSIS.md §8.6, fig19-fig23)

- Interpolation: `knn` 5, `idw_power` 3 (leave-one-out RP100 MAE 5.7 cm against 7.0 cm for k 15 /
  power 2, fewest stations off by > 0.5 m). The test predicts a station from neighbours farther away
  than a coastline cell's, so it overstates the error; the ranking holds. Most of the 73 stations
  more than 1 m off sit across headlands, at estuary heads or in sparse macrotidal basins.
- High waters (`skew_surge.high_waters`, src/skew_surge.py:29): a maximum in the lowest quarter of
  the 25-h range with a prominence < 10 % of it is a low-water bump (Ungava: largest skew surge 0.8
  instead of 4.5 m). Dropping every weak maximum scores 5 mm better at RP100 (MAE 0.168 vs 0.174 m,
  451 gauges) but also drops real lesser high waters of mixed tides; the low-band rule changes 26
  gauge ratios by > 0.05, the all-maxima rule 77. Weak maxima in mixed / diurnal tides (Sandakan,
  Kapingamarangi) carry part of GTSM's largest skew surges: GTSM's RP10 skew surge at Sandakan halves
  with either rule, the gauge's does not.
- GPD cap: the gauges cannot tell caps apart (RP100 MAE 0.215-0.217 m from none to 0.2); above
  RP100 nothing checks the tail.
- GTSM despike (|residual - 5-h median| > 2 m; >= 5 jumps > 2 m -> COAST-RP levels, 15 Arafura
  stations): 3-5 jumps give the same 15 stations; a 1 m threshold would catch real North Sea surges.
- FES version rule (`tide_prediction.version_flag` / `consistent_version_flag`, src/tide_prediction.py:254,259):
  FES2014 replaces FES2022 where the two atlases' MHWS differ by the ratio and minimum difference of
  `version_flag`; it reaches production through the product's levels and grows to neighbours with a
  gauge veto. It is right wherever a gauge checks it (Juneau, Skagway, Port Alberni, Vardo, Le
  Crouesty, Karachi, Kukup, Port Stanley; Sao Marcos: Ponta da Madeira 2.62 m inside the bay supports
  FES2014 at the outer stations). One wrong flag: id_coast_glob_11746 at the Saguenay mouth
  (Tadoussac gauge 2.18 m, FES2022 2.65 m, FES2014 1.38 m). 41 flagged stations have no gauge within
  150 km; Khambhat and Incheon are real macrotidal gulfs where neither atlas is checked. How far a
  gauge value reaches is undefined; moderate inlet errors (0.25-1 m) stay uncaught.
- Tide factor ratio: leave-one-out at 943 gauges with a FES2022 station within 10 km, MHWS against the
  long-record gauge MHWS: the 5-constituent amplitude ratio (production) MAE 0.0386 m and 13 gauges above
  0.25 m (uncorrected 0.0445 m, 23); M2+S2 0.0396 m / 16, M2 alone 0.0400 m / 15. M2+S2 fixes
  Saint-Francois (-1.03 -> +0.26 m) and loses at Fulford Harbour (+0.20 -> +0.41 m). No ratio fixes the
  Severn (+0.4 to +0.6 m): its gauges' short fits put FES's main constituents 6 % low (not the nodal
  modulation: windows at M2 nodal factors 0.98 and 1.03 agree) while their long-record MHWS matches FES,
  likely the shallow-water constituents the factor scales too. Juneau's gauge lies 25.1 km through water
  from its station, beyond CORRECTION_KM. Unchecked heads: Penzhina Bay, Incheon.
- Tide correction radius, same leave-one-out with kriging: 25 km MAE 0.0386 m / 13 gauges > 0.25 m,
  50 km 0.0388 m / 14 (550 gauges corrected against 398); the kriged weight of a gauge beyond 25 km
  (< exp(-25/22.6) = 0.33) adds nothing, so CORRECTION_KM stays 25 km.
- Hydrograph ties: GTSM surges sit on a 1 mm grid, so the 13-h running mean ties at the peak of some annual
  maxima and the float summation order picked the centre hour (13 of 26 product stations differed between
  Windows and the HPC at RP2-RP20). `running_mean` sums exact integer micrometres, so equal sums give equal
  means and `nanargmax` takes the first. On 60 stations the levels are unchanged; 6 stations' RP2-RP10
  hydrographs move by 1.0-4.8 cm, 4 by under 0.5 mm, the RP25+ hydrographs not at all.
- Extreme tide factors (< 0.5 or > 2; 29 stations, 650 nodes): right or harmless where the station shares its
  gauge's damped water (Pamlico/Core Sound, Laguna Madre, Aransas/Copano, Sargent, Matanzas River, Requa,
  Wainwright, George River, Jackos Point; water path <= 1.5 x straight), in the Bothnian Bay (MHWS 2-4 cm) and at
  Khepupara (2.85-3.6; FES has almost no tide in the Meghna delta). Wrong at open-coast stations damped by gauges
  behind a barrier: id_coast_glob_15220 at Ocean City (0.46 from the Chincoteague Bay gauges, path 2-5 x straight)
  and likely id_coast_glob_15206 at Barnegat (0.39). Suspect records: Westport and West Narrows (Brier Island) fit
  M2 ~1.1 m against Lighthouse Cove's 2.24 m, giving id_coast_glob_10755 0.49. Barrier rules, leave-one-out at the
  943 gauges: kriging on water-path distance MAE 0.0392 m / 15 gauges > 0.25 m, dropping gauges with a path more than
  2 x straight 0.0388 m / 14, production 0.0386 m / 13. Water-path kriging lifts Ocean City to 0.72 and
  Barnegat to 0.65 but loses in the Salish Sea (Fulford Harbour +0.20 -> +0.41 m), so production keeps
  straight-line kriging and these stations stay known limits.
- Hydrograph maxima off time 0: 4.5 % of all hydrographs (median 2.7 cm above the centre), 3.1 % by more than 1 cm.
  More than 1 cm, north of 60 S: RP2 1,387, RP10 548, RP100 654, RP1000 644 of 22,670 stations; almost all lie on another
  high water 12-49 h away. Two causes: a broad surge lifting a
  higher spring high water next to the centred one (mostly RP2-25), and a 2-event median shape above 1 off the
  centre where one event's surge was larger a day after its water-level peak (RP50+; 258 of the 325 RP100 cases
  above 5 cm). Every hydrograph still peaks at its return level (`scale_to_peak`) and its users (volume cap, SFINCS
  forcing) take time and volume above a level, not the peak time; a peak within 12 h of the window edge, where
  the rise or fall is cut, occurs at 11 stations at RP100 and 15 at RP1000.
- Tide windows of neighbouring nodes (`TIDE_WINDOW_REFERENCE`, `high_water_window`): switches remain where the
  neighbours' targets straddle the tolerance band (~10 % of pairs); in mixed tides a switch moves to another spring
  tide and jumps by decimetres (Oregon outer coast: neighbours > 25 cm apart 22 -> 15 %, p90 unchanged at 0.35 m).
  Fewer switches would need one date shared over a region (e.g. per station) instead of per point.
- South San Francisco Bay: FES2022's tide amplitude is 43-48 % too high south of 37.52 N; the kriged factor
  (0.69-0.92, median 0.73 at the nodes there, from Coyote Creek and Dumbarton at 0.68-0.71) brings the nodes
  within 2.5 km of a gauge to within 1-3 % (in sample).
- No gauge overrides the levels; the gauges reach them only through the tide factor. The
  hydrographs of the 15 COAST-RP-fallback stations are Gaussian on the FES tide.

## Per-RP hydrograph generator

`storm_tide_hydrograph.rp_hydrograph` (generator_smooth; INPUT_ANALYSIS.md §8.3): its flood volume
behind the test-11 sills is within 10 % of real events at RP 2 and 10, although it falls short on
overflow above 0.9 x peak (-20 to -40 % on 2-4 m and > 4 m coasts, never over). Known, not pursued:
RP 2 T(0.25) is ~30 % short (1-9 % flood volume); the low microtidal troughs belong to GTSM's surge
deficit (test 9). Against COAST-HG (fig18) its peaks are 2-4x wider (median T(0.25) 12 vs 6 h at
RP100).

## Other input findings

- FES MHWS matches GESLA within 0.05 m MAE at 698 gauges but misses by > 0.25 m at 20, all at fjord
  or estuary heads or narrow entrances (too high in Juneau, the Salish Sea, Port Phillip; too low in
  the upper St Lawrence). Without gauges a few head nodes are implausible: Cobequid Bay (MHWS 14.5 m
  above MSL, about the observed spring range), Bahia Lomas (15.5-16.3 m), one Colorado-delta node
  (15.4 m); elsewhere in Minas Basin, the Strait of Magellan and the upper Gulf of California FES
  matches published ranges.
- GTSM's tide is 7-8 % too large: S2 +20 % and M2 +6 % against GESLA (FES ~0 %). COAST-RP inherits
  the excess, but its surge part is about 0.1 m too low against GESLA GEV fits, so the two partly
  cancel.
- COAST-RP at TC-dominated stations is 0.2-0.25 m below GESLA GEV even with its TC component
  (Japan / E Asia, US Atlantic and Gulf); GESLA records may undersample TCs. The skew-surge ratio
  correction (test 9) halves the RP10 bias there but leaves RP100 at -0.10 m (MAE 0.32 m).
- Return periods above 250 years: COAST-RP grows by 0.11 m per decade of RP up to RP100 and by
  0.083 m from RP500 to RP1000 (median of 22,670 stations); RP1000 - RP100 is 0.79 x (RP100 - RP10)
  (0.72 above 30 deg latitude, 0.94 below; < 0.5 at 16 % of the stations). The ETC tail extrapolates
  ~40 years of ERA5 by 25x, and the surge correction is validated to RP100 only.
- AR6 global mean: the fingerprints divide by the area-weighted AR6 global mean
  (`prepare_boundary_conditions.area_mean`, preparation/prepare_boundary_conditions.py:191). Against
  an unweighted mean every SLR fingerprint and the 2020 offset scale by 0.892 (relative field with
  VLM: global mean 2100 0.548 instead of 0.489 m; median coastal rise at I = 1 m 0.909 instead of
  1.019 m).
- Vertical land motion (VLM): the SLR fingerprint scales the nearest AR6 point's 2100 SLR without
  VLM (AR6 total - verticallandmotion, `SLR_COMPONENT`, preparation/prepare_boundary_conditions.py:53)
  by I / GMSL; the exposure analysis adds AR6's 1-degree grid VLM at each pathway's year
  (`src/land_motion.py`, docs/methods_01 "Sea-level rise"). The reasons: without VLM the 2100 ratio
  holds across horizons and SSPs below 50 N (change at I = 1 m: median 0.01 m, 5-95 % within about
  +-0.1 to 0.25 m) and drifts only near melting ice in the Arctic, while scaling VLM by I / GMSL
  overstates it by 10-20 % along the SSP2-4.5 median and 37-76 % along SSP5-8.5 and understates it by
  14-21 % along SSP1-2.6. 13 % of the stations take an AR6 tide-gauge point, whose VLM extends a
  straight line through the gauge record by 150-290 years, so with VLM in the fingerprint neighbouring
  stations differ by ~3 m (Chao Phraya gauge 4.60 m at I = 1.5 m, the 202 other upper-Gulf stations
  1.48-1.51 m); the analysis
  reads VLM from the grid only, which misses such single-gauge subsidence.
- VLM in global-mean units (rate / fingerprint) reaches -809 to +120 mm/yr where the fingerprint is
  near zero (Greenland, Iceland, Alaska); those classes leave the modelled levels -1.0 to 2.5 m and are
  read at the end level. On the production run that holds 12 people/yr of EAI at -1.0 m and < 1 at
  2.5 m (SSP2 and SSP5 median, 2100 and 2150) against 80-190 M; classes faster than 5 mm/yr carry
  11,000 people/yr at SLR_0 (Canada, Fennoscandia, Greenland, Iceland, USA). `compute_exposure_analysis.py`
  prints the held EAI per scenario.
- Land-motion-equivalent level of a pathway (ember and tipping-point figures): global level plus
  the EAI-weighted mean shift of a country's classes (`pathways.CountryEAI.equivalent_level`). In 2100
  on the SSP2 median: USA +176 mm, Netherlands +20, Egypt +13, Nigeria -8, Bangladesh -21, Indonesia
  -23, China and Vietnam -29, Japan -31, Thailand -35; all countries together +2 mm.
- FES extraction: pyTMD alters a cached atlas grid in place, so later extraction groups come back
  NaN (never wrong values); `tide_prediction.extract_constants` guards against
  it. Without the guard
  `levels_tides.py` lost 15 gauges / 6 GTSM stations (2 tide-set sites) and part of the ~13,600
  "invalid" FES nodes in `<data_root>/investigations/boundary_forcing/inventory/fes_nodes.parquet` are NaN from it.
