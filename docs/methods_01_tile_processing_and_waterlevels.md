# Model preparation pipeline

Description of the full data-preparation pipeline that runs
before flood simulation: (1) acquiring the source elevation and coastal
water-mask data and correcting the mask's ocean class, (2) mosaicking it for efficient access, (3) dividing the
global coastline into individual simulation domains, and (4) deriving and
correcting the water levels used to force those domains.

## 1. Source elevation and coastal-mask data acquisition

The elevation data underlying the model is DeltaDTM v1.1 (Pronk et al.,
2024, 4TU.ResearchData), a global, ~30m resolution coastal digital terrain
model built specifically for near-coast flood applications, together with
its accompanying land/ocean/lake/river classification mask. Both are
distributed as a global set of 1°×1° tiles and are downloaded once from
their public repository (the elevation tiles per continent, the mask tiles
as one archive), then unpacked into a local
tile archive that the rest of the pipeline reads from directly.

DeltaDTM codes some inland water as ocean (river confluences, aquaculture
ponds, thermokarst lakes). Before the mosaics are built, every ocean cell
inside an OpenStreetMap land polygon is recoded as river, in place in the
mask tiles (`preparation.fix_ocean_mask`, `preparation/fix_ocean_mask_with_osm_land.py`).

## 2. Mosaic construction

The individual 1°×1° elevation and mask tiles are combined into two
virtual, globally-seamless mosaics, so that any later processing step can
read an arbitrary geographic window directly, without needing to know in
advance which individual tile(s) it falls in or to open more files than
necessary. This is a lightweight indexing step: it copies no data, it only
records where each tile sits within the global mosaic. Both mosaics share one
1″ grid, so a read resamples every tile onto it (bilinear for the elevation,
nearest for the mask), which upsamples the coarser high-latitude tiles.

## 3. Simulation domains

The model does not simulate the whole global coastline in one run. It is
divided into a large number of separate rectangular simulation domains,
each covering a stretch of coast or an inland floodplain, which are run
individually and later combined.

Dividing the coastline this way is not a purely geometric problem. The
flood propagates inland along any physically
connected low-lying path from its forcing boundary at the coast.
If a domain boundary bisects such a path without compensation, flood
extent on either side of that boundary can be artificially truncated. A valid partitioning scheme must therefore
satisfy three requirements at once: every domain stays under a fixed
computational cell budget; every domain is expressible as a rectangle (the
solver's own grid requirement); no physically connected flood path is
silently severed by a domain boundary.

**Base grid.** The starting unit is the same global 1°×1° tile grid used
by the elevation data (section 1) - no geometric merging or trimming
happens at this stage, it is simply the finest unit the rest of the method
operates on. Base tiles south of 60° S and north of 67° N are left out
(`tile_generation.lat_min_deg` / `lat_max_deg`). South of 60° S the land cover
behind the friction ends and no one lives. In the Arctic, DeltaDTM's authors
advise against its use: CopernicusDEM, which it corrects, errs most there,
with a mean absolute error of 12.9 m on snow and ice (Pronk et al., 2024). The
limits are whole degrees, so the grid ends 50 km north of the Arctic Circle,
and a connected lowland that crosses 67° N is cut there; only the coastal
buffer of a hop-0 domain (below) reaches up to ~0.01° beyond either limit.

**Hydraulic-connectivity graph.** A graph is built with one node per base
tile. An edge is added between two laterally adjacent tiles only if real,
physically floodable land (valid elevation below `elev_threshold_m`, 30 m)
lies within a thin strip (0.02°, ~2 km, sampled at 500 m) on each side of
their shared border; the land on the two sides need not meet. Open ocean is deliberately never treated as a connector: two tiles
sharing only open sea at their border are not linked, even though they are
geographically adjacent. A tile's exposure to the open ocean is already
fully represented through its own direct coastal boundary forcing.

**Connected components.** A standard connected-components pass over that
graph partitions the full set of base tiles into disjoint clusters, giving
the method its central structural guarantee: every tile within one
component is reachable from every other tile in the *same* component via
an unbroken, physically floodable overland path, and tiles in *different*
components are never connected by any physically plausible overland flood
path. 

**Building domains.** A connected component may still be too large to
simulate as one domain. Each component is reduced to one or more rectangular domains,
each within the computational budget, in a strict preference order. If the
component's bounding box - trimmed to its real floodable extent - already
fits the budget, it becomes a single domain with no internal seam. The
trimming rule is deliberately conservative: a row or column of the
bounding box is only ever dropped if it is *entirely* nodata or water
across every sample taken along it. If the
budget is exceeded, the method next searches for a genuine internal gap: a
contiguous band of entirely non-floodable cells running fully across the
component's extent, and splits there. Only when a component is
large and continuously floodable that no such gap exists anywhere
does the method fall back to a forced geometric cut through the middle of the
component's longer axis - the one case a synthetic domain boundary is introduced
through real floodable content. Where that cut would leave one piece without
coast (land beside the sea on the coarse grid) while a cut through the shorter
axis leaves coast in both, the shorter axis is cut instead, as long as the
pieces stay within 4:1 in length to width (`max_cut_aspect`): a domain then
reaches inland from its own coast and is solved from it, instead of waiting for
a coastal neighbour's flood. The two pieces share the cut line.
Domains never overlap; they only touch. The splitting works on a grid of whole coarse cells
per degree (223 at 500 m), so every coarse cell lies in one base tile, and a
domain is also cut (`component_cut`) where its box would reach over another
component's base tiles.
Each domain's record of which of these cases produced it, or `merged`
(below), is kept alongside it (`split_reason`), so the provenance of every
domain boundary is traceable.
Undersized domains (below 30 M cells; the split target is 37.5 M) are subsequently
merged, smallest first, to keep the total number of domains manageable: with the
nearest same-component domain (by bounding-box gap) whose union stays within 45 M
cells - a touching one of the other kind first, with coast for a domain without
and the reverse, so that the union reaches inland from the coast and no inland
domain is left to merge with another - or, where there is none, with the one giving
the smallest union within the 100 M-cell hard ceiling, in both cases only if the
union covers no other domain. Merging only ever happens within one connected
component, never across one.

**Simulation order and boundary forcing.** Once domains are finalised,
each is assigned a "distance from the ocean" in terms of the number of
domains that must be crossed to reach open water (hop distance: 0 for a
domain with its own coastline, 1 for a domain adjacent to one of
those, and so on; domains link only where they share a side, as no water
crosses a corner). A coastline is what the solver seeds from: sea reaching
the domain's edge next to land, lake or river, on the coarse mask with the
cells outside DeltaDTM resolved as the tile masks are (sea where GEBCO lies
below zero and connects them to mapped sea, land elsewhere); a water body
coded as sea but enclosed by land is none. Domains are then simulated in that order, one hop at a
time: ocean-fronting (hop 0) domains first, using the water levels described in section 4;
inland ("hinterland") domains afterward, each seeded with the final flood levels of its
partners one hop lower along their shared sides; within a hop, every domain is solved on its
own first and then updated once from its same-hop partners (see section 4's final paragraph).
This lets flooding propagate inland from the coast through a sequence of domain-level
simulations without one single simulation spanning the whole domain chain at once. A domain with no path at all back to an ocean-fronting
domain within its own component - i.e. one that could never receive
boundary forcing of any kind - is dropped from the final domain set.

**Coastal buffer.** Every hop-0 domain's bbox is padded outward by a fixed
margin after the hop-distance assignment above, also where that takes it past
the 100 M-cell hard ceiling of the merge, and never past ±180° longitude: tiles
are not linked across the date line and hold no data beyond it, so the land it
crosses (Chukotka, Wrangel Island, Vanua Levu and Taveuni) is split there into
domains that exchange no water. The margin is `coastal_buffer_km` (1 km)
on every side: 1 km over 111.32 km per degree (about 0.009°) north-south, and
east-west that divided by the cosine of the padded box's most poleward
latitude (0.018° at 60°), so that the east and west sides get 1 km too. A pad
stops where it would reach into another domain: two pads meet halfway, a pad
ends at an unpadded neighbour. The
trimming step earlier already gives an *implicit* buffer around a coastal
nose or headland for free (water within the land's own row/column bounding
extent survives, since domains are rectangles, not per-pixel masks), but
not an *explicit* minimum-ocean-margin guarantee - this pad restores that
guarantee specifically for hop-0 domains, the ones self-forced directly
from the open coast, where a headland cutting too close to the domain edge
would otherwise matter. Hinterland (hop >= 1) domains are forced from their
partners' flood levels along shared sides rather than from direct coastline
geometry, so they have no analogous need and are left untouched.

**Validation.** The method is tested on two structurally different
coastal regions - Southeast Asia (complex multi-delta coastline, 127 base
tiles) and Europe (a more linear coastline with fewer deltaic features, 96
base tiles) - and on the full global set of 7,105 base tiles, all using a
20-30 million cell target domain size (hard ceiling 100 million):

| | Southeast Asia | Europe | Global |
|---|---|---|---|
| Base tiles | 127 | 96 | 7,105 |
| Connected components | 18 | 11 | 802 |
| Final domains | 102 | 63 | 3,354 |
| hop = 0 (direct ocean forcing) | 77 (75%) | 55 (87%) | 2,873 (86%) |
| hop 1-3 | 22 (22%) | 7 (11%) | 432 (13%) |
| hop >= 4 | 0 | 0 | 49 (1%) |
| Maximum hop-chain length | 2 | 1 | 10 |
| Dropped as unreachable | 3 | 1 | 110 (3%) |
| Median domain size | 25.0 M cells | 26.0 M cells | 24.7 M cells |
| p25 / p75 domain size | - | - | 20.6 / 30.7 M cells |
| Domains exceeding the hard ceiling | 0% | 0% | 0% |

Domain sizes are before the coastal buffer, which grows the hop-0 domains to a median
41.6 M cells (p25 / p75 34.6 / 50.2 M) and the largest to 110.5 M; six exceed the hard ceiling.

A meaningful fraction of domains in every test require relayed (hop >= 1)
ocean forcing. Every domain dropped as
"unreachable" that was checked was independently confirmed to be a
genuinely isolated, sub-km²-scale fragment of floodable land (e.g. a
single small islet).


## 4. Water-level boundary conditions

**Extreme water levels.** The water levels used to force the coastal
domains are storm-tide extreme water levels at the ~23,000 coastal stations
of COAST-RP, for return periods of 2 to 1000 years, from one of two sources
(`boundary_conditions.storm_tide_source`):

- the storm-tide product (default), built by the preparation step from raw
  data: skew surges of the GTSM-ERA5 surge reanalysis laid on the FES tide
  atlas, plus wave setup, combined with COAST-RP's tropical-cyclone part, with one storm-tide
  hydrograph per station and return period;
- COAST-RP itself, with the COAST-HG 100-year hydrograph shape for every
  return period.

**Coastline nodes.** The storm-tide product also gives levels at one node per FES2022 grid cell
(1/30°) holding DeltaDTM coastline (`src/coastline_nodes.py`). The coastline is that of the eikonal
seeds: the open-sea cells (8-connected ocean touching the edge of the 1° mask tile) adjacent
(8-neighbour) to any land, lake or river cell, so where a lake or river meets the open sea, the sea
cells there are coastline. The nodes carry the local tide between the stations: the inverse-distance blend of the nearest
stations' skew-surge models and tropical-cyclone levels, combined with the node's own gauge-corrected
FES tide. Its levels file lists the nodes after the stations (`station_id` `node_<n>`), so every later
step uses them as stations: the scenario files, each tile's station search and the inverse-distance
weighting onto the eikonal seeds. Their hydrographs ride the node's own tide with their stations' surge
shape (docs/storm_tide_hydrographs.md §3.5); the volume cap and the SFINCS forcing take the nearest point's.
With `storm_tide_source: coast_rp` there are no nodes.

The method and its validation against the gauges are in
`studies/boundary_forcing/INPUT_ANALYSIS.md` §8. Antarctic stations are excluded, since
the underlying storm-tide estimates are considered unreliable there and the
coastline is not populated.

**Vertical reference correction.** The elevation data and the water-level
data are not natively expressed relative to the same reference surface,
and this is corrected before the two are combined:

- The elevation data is referenced to the EGM2008 geoid on release. It is
  converted to the XGM2019e geoid (Zingerle et al., 2020) via a globally-computed
  correction surface, applied once and reused for every location.
- The water-level data is referenced to local mean sea level. To bring it
  onto the same reference as the elevation data, the mean dynamic
  topography (MDT) is added at each station - a satellite-altimetry-based
  estimate (the AVISO CNES-CLS22 product) of the persistent difference
  between the ocean surface and the reference geoid caused by ocean
  currents and water-density variations. Adding this correction converts
  a storm-tide level measured relative to the local sea surface into the
  same absolute reference frame the elevation model uses, so the two can
  be compared and combined directly.

**Why land and sea do not share a zero, and how the difference is derived.** Three surfaces are involved, all
measured as heights above the same ellipsoid: the land surface h_land, the mean sea surface h_sea (altimetry), and geoids N.

1. The elevation model is a height above the EGM2008 geoid: H = h_land − N_DEM.
2. The MDT is the height of the sea above the geoid its producer subtracted: MDT = h_sea − N_MDT.
3. A flood model needs the sea in the elevation's own heights: S = h_sea − N_DEM.

Substituting (2) into (3), S = MDT + (N_MDT − N_DEM). Using the MDT as it is, S = MDT, assumes that the two geoids are
the same surface. The bracket is the misalignment. It has three parts:

| Part of N_MDT − N_DEM | Varies | Where its value comes from |
|---|---|---|
| Level surface | no: one number for the globe | potentials of the two reference surfaces (published) |
| Permanent tide | with latitude only | tide systems of the two surfaces (published) |
| Shape of the geoid (GOCO06s against EGM2008) | regionally | two gravity models; the only regional part |

It does not have to be assumed. Because S = h_sea − N_DEM can be computed wherever there is altimetry (mean sea
surface minus the published EGM2008 grid), the misalignment MDT − S is **measured at every ocean cell of the globe**,
without any land data, gauge or geoid of ours, and the published parts are compared with it
(`vertical_datum_misalignment`, panels a-c):

| Ocean | Measured (m) | Predicted: level surface + tide (m) | Standard deviation of the rest (m) |
|---|---|---|---|
| South-east Asian seas | 0.168 | 0.179 | 0.053 |
| North Indian Ocean | 0.176 | 0.177 | 0.022 |
| Western Pacific | 0.176 | 0.180 | 0.027 |
| South Atlantic | 0.251 | 0.252 | 0.012 |
| North Atlantic | 0.279 | 0.280 | 0.015 |
| South-east Pacific | 0.265 | 0.265 | 0.010 |
| Southern Indian Ocean | 0.288 | 0.287 | 0.018 |

h_sea is the CNES-CLS22 mean sea surface (Schaeffer et al., AVISO+), from which the MDT was made: satellite altimetry
averaged over 1993-2012, converted from its TOPEX/Poseidon ellipsoid to WGS84. No tide gauge enters it. Close to the coast it
is the least certain, so the constants are tested offshore.
The first two parts explain the mean of every ocean to within 4 mm (South-east Asian seas 11 mm). They are small at the equator (0.17 m) and grow
poleward (0.46 m at 60°), so the misalignment looks regional only because regions lie at different latitudes. What is
left is the shape of the geoid; it is largest in the South-east Asian seas, and is the reason for the next step.
Figure and numbers: [findings/vertical_reference.md](findings/vertical_reference.md).

*Which geoid did the producer subtract?* The CNES-CLS22 mean sea surface is the one the MDT was made from (Jousset
et al., 2026; same ellipsoid and period, 1993-2012). Sea surface minus MDT therefore gives back the subtracted geoid
itself, and it can be compared with GOCO06s in every combination of level surface and tide system
(`vertical_datum_candidates`; open ocean, smoothed over 150 km; root mean square, m):

| Level surface (m² s⁻²) | mean tide | zero tide | tide free |
|---|---|---|---|
| **TOPEX/Poseidon ellipsoid, 62 636 858.57** | **0.016** | 0.074 | 0.095 |
| IERS, 62 636 856.0 | 0.263 | 0.248 | 0.247 |
| EGM2008 grid, 62 636 855.69 (assumed when the MDT is used as released) | 0.295 | 0.278 | 0.277 |
| IHRS 2015, 62 636 853.4 | 0.528 | 0.508 | 0.504 |
| WGS84 ellipsoid, 62 636 851.71 | 0.701 | 0.679 | 0.674 |

Only the TOPEX/Poseidon level surface in the mean-tide system fits: mean difference below 1 mm, 1.6 cm root mean square (1.0 cm
with XGM2019e in place of GOCO06s). Its tide system is thus established although no document states it: the other
two leave a latitude pattern of 0.20-0.26 m. Maps: `vertical_datum_candidate_maps`.

Along the coast (80,126 stations) sea level is too high by 0.325 m in the median with the MDT as released and off by −0.013 m
as used; more than 0.5 m off at 23 % and 6 % of them (`vertical_datum_coast_errors`). Every region's bias disappears (as released
0.16-0.46 m, as used −0.05..+0.05 m). The MDT was made from this sea surface, so the coast is not an independent check of the
MDT; the tide gauges are.

**Geoid.** The MDT is the altimetric sea surface minus the satellite-only geoid
GOCO06s, filtered to its effective resolution of 100-125 km (Jousset et al., 2026).
EGM2008's long wavelengths rest on older satellite data, and where surface gravity is sparse they are
wrong by decimetres. Replacing EGM2008 by GOCO06s itself would import GOCO06s' noise at the short
wavelengths, which the filtered MDT does not contain: its formal error exceeds EGM2008's from degree 202
(about 100 km half wavelength; cumulative 1.5 cm to degree 200, 14.6 cm to degree 300). The
elevation is therefore converted to XGM2019e, which combines GOCO06s with surface
gravity (over the ocean derived from altimetry) in one least-squares solution, by the offset N_EGM2008 − N_XGM2019e (tide free,
degrees 2 to 2190, on the WGS84 ellipsoid at geodetic latitudes; `vertical_datum.compute_geoid_offset_grid`). The
offset changes the geoid's shape, not its level surface or tide system. Woodworth et al. (2012) find the
same at tide gauges: a satellite geoid extended by EGM2008 at high degrees leaves considerably less
scatter than the satellite geoid alone. Sea level in the elevation's frame against the mean sea surface minus EGM2008 (below),
robust standard deviation (m) with the MDT converted as below:

| Geoid of the converted elevation | coast (80,126 points) | South-east Asia | South Asia | 104 tide gauges |
|---|---|---|---|---|
| no conversion (EGM2008) | 0.176 | 0.197 | 0.250 | 0.106 |
| GOCO06s to degree 300, EGM2008 above | 0.252 | 0.239 | 0.221 | 0.196 |
| GOCO06s to degree 300, nothing above | 0.351 | 0.346 | 0.346 | 0.498 |
| XGM2019e to degree 719, EGM2008 above | 0.145 | 0.137 | 0.172 | 0.109 |
| XGM2019e, degree 2190 (used) | 0.145 | 0.135 | 0.169 | 0.119 |

The gain over EGM2008 lies where surface gravity is sparse (95 % block bootstrap of the change in scatter:
South-east Asia −0.079..−0.046 m, Philippines −0.101..−0.064, South Asia −0.108..−0.050, East Africa and Arabia
−0.099..−0.051, West Africa −0.038..−0.005); in Europe and on the US Atlantic coast, and at the gauges, which lie mostly in such
well-surveyed regions (+0.014 [−0.017, 0.036] m), the two models cannot be told apart. The offset must not
stop at the MDT's resolution: the sea surface follows the geoid at every wavelength, so restoring
GOCO06s alone leaves out real geoid that the elevation carries (row "nothing above").

Cutting the geoids at each degree separates the two errors (`vertical_datum_short_wavelengths`; robust standard deviation, m,
95 % block bootstrap for degree 300 in brackets). The reference is the measured height of the sea above the ellipsoid, from
altimetry and, independently, from tide gauges with GNSS; no geoid enters it.

| Geoid added to the MDT | coast, altimetry | 104 tide gauges |
|---|---|---|
| GOCO06s to degree 200, nothing above | 0.440 | 0.524 |
| GOCO06s to degree 300, nothing above | 0.351 [0.331, 0.369] | 0.498 [0.343, 0.649] |
| XGM2019e to degree 300, nothing above | 0.292 | 0.396 |
| GOCO06s to degree 300, XGM2019e above | 0.259 | 0.229 |
| GOCO06s to degree 200, XGM2019e above | 0.145 | 0.117 |
| XGM2019e to degree 2190 (used) | 0.145 | 0.119 |

To degree 200 GOCO06s is as good as XGM2019e. Two things go wrong when it is used alone: it ends at degree 300 (half
wavelength 67 km), and its degrees 200-300 are noisy. The geoid above degree 300 is 0.21 m (robust standard deviation) at
the coastal stations and exceeds 0.83 m at 5 % of them.
Altimetry enters XGM2019e's short wavelengths over the ocean, so the gauges are the independent evidence. They are
mostly in well-surveyed regions and cannot tell XGM2019e from EGM2008.

*Comparison with Seeger & Minderhoud (2026).* They convert DEMs from EGM2008 to GOCO06s and subtract the same MDT. By their
addendum, the geoids are height anomalies from the ICGEM service: EGM2008 to degree 2190, GOCO06s to degree 300, both tide free, with
the zero-degree term, on WGS84, unfiltered. The two geoids are thus consistent with each other in level surface and tide system (global means
differ by 1 mm), but not in degree, and the MDT's own level surface and tide system are not converted (no Δ). Paper, supplement and
addendum do not discuss the geoid above degree 300, the noise of GOCO06s or the conventions of the MDT. The
formula, MDT + (N_GOCO06s − N_EGM2008), evaluated with these degrees at the coastal stations, against their regional statistics
(Supplementary Data 2, 90 m; mean / standard deviation of sea level above EGM2008, m; the regions are boxes
that approximate theirs):

| Region | published | their formula | both geoids to degree 300 | their formula plus Δ | measured | as used here |
|---|---|---|---|---|---|---|
| South-east Asia | 0.89 / 0.60 | 0.89 / 0.60 | 1.01 / 0.31 | 0.72 / 0.60 | 0.88 / 0.34 | 0.89 / 0.20 |
| East Africa | 0.56 / 0.55 | 0.62 / 0.54 | 0.79 / 0.25 | 0.43 / 0.54 | 0.66 / 0.27 | 0.65 / 0.19 |
| Central America, Caribbean | 0.43 / 0.56 | 0.37 / 0.60 | 0.57 / 0.31 | 0.17 / 0.60 | 0.35 / 0.33 | 0.40 / 0.21 |
| Australia | 0.91 / 0.32 | 0.88 / 0.32 | 0.89 / 0.27 | 0.66 / 0.34 | 0.68 / 0.32 | 0.65 / 0.25 |
| Northern and western Europe | 0.04 / 0.32 | 0.07 / 0.26 | 0.05 / 0.18 | −0.36 / 0.26 | −0.35 / 0.20 | −0.39 / 0.11 |
| USA, Canada | 0.08 / 0.37 | 0.21 / 0.42 | 0.18 / 0.33 | −0.21 / 0.43 | −0.22 / 0.37 | −0.23 / 0.28 |
| Global without Antarctica | 0.24 / 0.52 | 0.38 / 0.58 | 0.45 / 0.47 | 0.07 / 0.63 | 0.16 / 0.58 | 0.16 / 0.53 |

Their formula gives their regional spread where the missing detail is large (first three rows), which cutting both
geoids at degree 300 does not, and their level in Europe, which Δ would lower by 0.4 m. The USA and the global mean do not match as well; the
coastal samples differ (90 m along the coastline against one station in four of the MDT station file). Where GOCO06s' missing
geoid happens to offset Δ, as in South-east Asia, the mean is right and only the spread is wrong; in Europe, Australia and North America
the mean is 0.2-0.4 m too high. Errors of sea level at all 80,126 stations (m; ordinary standard deviation, which outliers
raise above the robust one used elsewhere):

| Sea level | mean error | standard deviation | more than 0.5 m off |
|---|---|---|---|
| their formula | +0.23 | 0.55 | 36 % |
| their formula plus Δ | −0.09 | 0.52 | 22 % |
| XGM2019e without Δ | +0.32 | 0.29 | 18 % |
| as used here (XGM2019e and Δ) | 0.00 | 0.27 | 6 % |

Measured sea level is altimetry, from which the MDT was made; at the 104 gauges the scatter (with Δ) is 0.498 m for GOCO06s to degree
300 and 0.119 m as used. Their values on GOCO2025s and EGM-DIR R4 (Supplementary Fig. 9, Extended Data Fig. 9) come from 1° grids, which
resolve degree 180 of the 300 and 260 in the models, and are not compared. They give the MDT's period as 1993-2021; the
product file states 1993-2012. Tables: `published_levels.csv`, `published_errors.csv` ([findings/vertical_reference.md](findings/vertical_reference.md)).

**Conventions of the two references** (`boundary_conditions.mdt_correction.convert_conventions`).
A gravity model fixes the shape of a geoid, not its absolute height. Two
conventions remain, and the sea surface, the geoid and the elevation data must
share them before they are combined:

- *Level surface.* Infinitely many level surfaces are parallel, and the geoid
  is one of them by convention, named by its potential W0 (Sánchez et al.,
  2016). Choosing another shifts every height by the potential difference over
  gravity (Hughes & Bingham, 2008, §6.2).
- *Permanent tide.* The time-mean attraction of Moon and Sun is kept (mean
  tide), kept only through the Earth's deformation (zero tide) or removed
  altogether (tide free). Altimetric sea surfaces are mean tide; global
  gravity models and GNSS coordinates are zero tide or tide free (Woodworth et
  al., 2012; Mäkinen, 2021).

| | MDT (CNES-CLS22) | Corrected elevation |
|---|---|---|
| Level surface (m² s⁻²) | 62 636 858.57, the potential of the TOPEX/Poseidon ellipsoid (6 378 136.3 m, 1/298.257, named in the product file) | 62 636 855.69, that of the EGM2008 grid DeltaDTM is released in (its zero-degree term, −0.410 m on WGS84, computed from the coefficients) |
| Permanent tide | mean tide | tide free (EGM2008's) |

The MDT is converted by the height Δ of its reference surface above that of the corrected elevation
(`mdt_conventions.mdt_convention_shift`).

*The conversion in the sea level equation.* A geoid height is the sum of a shape (the gravity model), a level
surface and a tide system. Δ holds the last two, so that N_MDT − N_DEM = Δ(φ) + (N_GOCO06s − N_EGM2008), where the
bracket is taken in one set of conventions and is the shape alone:

| | Sea level above the zero of the DEM as released |
|---|---|
| Geoid shape only | MDT + (N_GOCO06s − N_EGM2008) |
| With the producer's geoid in full | MDT + Δ(φ) + (N_GOCO06s − N_EGM2008) |
| As used | MDT + Δ(φ) + (N_XGM2019e − N_EGM2008) |

The last row is split over the two sides: Δ is added to the MDT, and N_EGM2008 − N_XGM2019e to the elevation. XGM2019e
in place of GOCO06s is a choice (see Geoid), not part of the conversion.

*Level surface.* The level surfaces of potentials W_MDT and W_DEM lie −(W_MDT − W_DEM) / g apart (Bruns' formula; the
higher potential is the lower surface).

- W_MDT is the potential on the level ellipsoid with semi-axes a and b, GM and rotation ω,
  W = (GM/E) arctan(e′) + ω²a²/3, with E = √(a² − b²) and e′ = E/b. With the ellipsoid named in the MDT file it is
  62 636 858.57 m² s⁻².
- W_DEM follows from the zero-degree term ζ₀ = −0.410 m of the EGM2008 grid on the WGS84 ellipsoid (potential
  U0 = 62 636 851.71 m² s⁻²): ζ₀ = (GM − GM_WGS84) / (r g) − (W_DEM − U0) / g, which gives 62 636 855.69 m² s⁻²
  (1 mm of ζ₀ is 0.01 m² s⁻²).

With g = 9.7976 m s⁻², −(62 636 858.57 − 62 636 855.69) / 9.7976 = −0.294 m.

*Permanent tide.* With P2(sin φ) = 3/2 sin²φ − 1/2, the step from tide free to mean tide is the sum of two:

| Step | What is added to the geoid | Height (m) | Equator (cm) | Pole (cm) |
|---|---|---|---|---|
| tide free to zero tide | potential of the permanently deformed Earth | k × (−0.1985 P2), k = 0.3 | +3.0 | −6.0 |
| zero tide to mean tide | tidal potential of Moon and Sun itself | −0.1985 P2 | +9.9 | −19.9 |
| tide free to mean tide | both | (1 + k) × (−0.1985 P2) = −0.258 P2 | +12.9 | −25.8 |

All are zero at 35.3°. The second step is the 19.8 (1/2 − 3/2 sin²φ) cm of Hughes & Bingham (2008, §2.1), because the
bracket is −P2; 0.1985 m is the amplitude of the IERS Conventions (2010), and the rounding changes the
conversion by at most 0.7 mm. Their formula corrects a dynamic topography of a mean-tide sea surface and a
zero-tide geoid; here the target is the tide-free EGM2008 grid, so the factor 1 + k is needed. A zero-tide
elevation would need it without the factor, which changes Δ by 3 cm at the equator and 6 cm at the poles.

*Result.*

Δ(φ) = −(W_MDT − W_DEM) / g − (1 + k) × 0.1985 P2(sin φ) = −0.294 − 0.258 P2(sin φ) m,

that is −0.165 m at the equator, −0.294 m at 35.3°, −0.405 m at 52° and −0.552 m at the poles. It is negative everywhere:
the MDT as released puts the sea too high. The numbers are published constants or computed from
them; nothing is fitted. The MDT's tide system is stated neither in the product file nor in its paper (Jousset et al.,
2026); it is chosen among the three by the test of the producer's geoid above.

*Check over the open ocean.* DeltaDTM is ellipsoidal height minus EGM2008, so
sea level in its own frame is the mean sea surface minus EGM2008, whatever the
errors of either geoid. Against it (more than 200 km offshore,
|φ| < 60°, smoothed over 150 km) the MDT is higher by
0.2952 [0.2945, 0.2959] + 0.2647 [0.2632, 0.2667] P2 m (least squares, 95 % block
bootstrap), residual 0.016 m, the three oceans within 4 mm and no latitude pattern.
Predicted: 0.294 + 0.258 P2 m. The IHRS value
62 636 853.4 m² s⁻², 2.6 below the IERS value (Sánchez et al., 2016), would make
the MDT 0.234 m too low instead of too high and is ruled out.
The constant is estimated over the open ocean because at the coast errors of the
geoid and of the altimetric sea surface cannot be told apart (Filmer et al., 2018); the tide gauges are the check.
The fit itself is not a published recipe; aligning an MDT by one free
constant is (Woodworth et al., 2012, remove it as an offset of zero-degree and model origin).

*Check at tide gauges.* At 104 gauges tied to GNSS (ellipsoidal mean sea level 1993-2012 minus EGM2008)
the MDT is 0.344 m above measured sea level as released; converted, and with the XGM2019e offset, 0.023 m.

*Check of the land worldwide.* The argument rests on DeltaDTM being in the published EGM2008 frame everywhere.
DeltaDTM plus EGM2008 minus ICESat-2 ground heights above the ellipsoid (ATL08 segments without canopy, flat land
of 0.5-6 m, January-June 2020) is −0.04 m in the median of 65 coastal lowlands on every inhabited continent
(standard deviation between sites 0.05 m; Southeast Asia, 17 sites, −0.05 ± 0.03 m; range −0.22..+0.09 m). DeltaDTM
was calibrated with ICESat-2, so this tests its reference, not its accuracy. Sea level at the coast
of the same sites is too high by 0.25 m with the MDT as released (Southeast Asia 0.20 m); as used the error is 0.00 m
(Southeast Asia −0.05 m). Single sites stay off: of 65, the largest are the US Pacific sites (+0.2 and +0.5 m) and the Amazon (−0.3 m).
Land height above mean sea level against lidar and gauges is −0.07 m at 125 US gauges and +0.10 m in
England (53 tiles).

Tables and figures: `<data_root>/investigations/vertical_reference/`, figures in its `figures/`; the script that
makes them, from public data: [findings/vertical_reference.md](findings/vertical_reference.md).

*Not included.*

- The permanent deformation of the land. GNSS and ICESat-2 heights are tide free; the mean crust lies
  −0.1206 P2(sin φ) m above it (IERS Conventions 2010: +0.06 m at the equator, −0.12 m at the poles).
  The sign is easily reversed: Hughes & Bingham (2008) put tide-free land higher at the equator, and
  Woodworth et al. (2012) report a sign error in Ekman (1989) for this conversion. DeltaDTM carries the
  tide-free crust of ICESat-2: its level is set by ATL08 ellipsoidal ground heights taken to EGM2008 with
  PROJ, with no tide-system step, through a bias correction per 0.5° quarter-tile and by burning in the
  ground points (Pronk et al., 2024, pp. 4-7), fine enough to follow the P2 term. Land and gauge GNSS heights
  thus share one convention, and the ICESat-2 check of the land above cannot see the term. At the gauges, the
  P2 slope of the residual is 0.09 [−0.08, 0.27] without the term (XGM2019e offset: 0.03 [−0.12, 0.19]); the term would
  add +0.12, so the data do not support adding it.
- Beyond degree 719 XGM2019e rests on topographic forward modelling over land and its authors advise that
  EGM2008 is better there in well-surveyed areas; the full model is used all the same (no difference at the
  coast, 0.01 m at the gauges).

References: Ekman (1989) Bull. Géod. 63, 281-296; Filmer et al. (2018) J. Geod. 92, 1413-1437;
Hughes & Bingham (2008) Ocean Sci. 4, 15-29; IERS Conventions (2010) IERS Technical Note 36; Jousset et al. (2026) Earth Syst. Sci. Data 18, 2285-2303;
Mäkinen (2021) J. Geod. 95, 106; Pronk et al. (2024) Sci. Data 11, 273; Sánchez et al. (2016) J. Geod. 90, 815-835;
Seeger & Minderhoud (2026) Nature 652, 667-674, addendum Nature 657, E8-E14; Woodworth et al. (2012) J. Geod. Sci. 2, 302-318; Zingerle et al. (2020) J. Geod. 94, 66.

**Sea-level rise.** Regional sea-level-rise projections (IPCC AR6,
SSP2-4.5 scenario, medium confidence, median estimate for the year 2100)
provide a spatial pattern of expected sea-level change that varies by
location, reflecting regional differences from ocean dynamics and
ice-sheet gravitational effects. AR6's vertical land motion (`verticallandmotion`,
the same in every SSP and linear in time) is subtracted from its total: land
motion depends on the year a level is reached, which differs between SSPs,
while the levels do not. This spatial pattern is scaled to a set of
prescribed global-mean sea-level-rise levels (-1.0, 0, 0.5, 1.0, 1.5, 2.0
and 2.5 m), so each scenario keeps the same regional pattern while
representing a different amount of global-mean rise. The exposure analysis
adds the land motion back at each pathway's year: it reads every place at the
global level plus its land motion since 2020, AR6's 1° grid rate (bilinear)
divided by the station's pattern value and binned to 0.25 mm/yr
(`src/land_motion.py`). The grid is AR6's smooth interpolation of tide-gauge
and GNSS rates: it carries glacial isostatic adjustment and regional trends but
not the local subsidence of deltas and cities (groundwater extraction, sediment
compaction), which reaches centimetres per year. Around the upper Gulf of
Thailand, the Mekong and Red River deltas and Jakarta it even gives slight
uplift (by 2100 on the SSP2-4.5 median: Thailand -35 mm, Vietnam -29 mm,
Indonesia -23 mm of global-mean equivalent), so exposure there is
underestimated and its growth placed too late. The outputs with a likely range (p17 / p83: tipping
points, the split of the EAI change, the range of global exposure growth) add
AR6's likely range of land motion, symmetric and linear in time, to the climate
one in quadrature, as independent: about 1.2 mm/yr for the median coastal
resident, so ±35 mm by 2050 and ±95 mm by 2100, and 2.5 mm/yr weighted by
expected annual impact (±200 mm by 2100, more than the climate range below the
SSP2-4.5 median, -115 mm): it widens the global 2100 exposure range for
SSP2-4.5 from 68-113 M to 56-120 M people per year. Within a bound every place
stands at its own upper (or lower) land-motion value at once, before exposure
is summed over a country or the globe: the land-motion ranges are taken as
fully correlated in space. That is exact for the climate part, one global
trajectory, but overstates the aggregate land-motion range where its errors are
local and independent. Adaptation designs (`adaptation.slr_intensities`) are levels on the
same axis: a place's protection holds until its own level, land motion
included, passes the design, so sinking land reaches a design earlier and
rising land later. The levels below 0 and above 2.0 m hold the places that
rising and sinking land shift below or above the global level; beyond them a
place is read at the end level (next to the ice sheets, where the pattern is
near zero: 12 people/yr of expected annual impact on the production run). The
impact-matrix figures keep the global level without land motion on their axis
and draw each pathway at its land-motion-equivalent level: the global level
plus the mean land-motion shift of the country's places, weighted by their
expected annual impact. The pattern is divided by its area-weighted global mean (cos
latitude on the 1° AR6 grid; 0.556 m in 2100, AR6's global mean). Where no reliable regional projection is available near a station,
the global-mean value is applied uniformly instead, so every station
always has a usable estimate.

**Combined water level.** For each return period and sea-level-rise
scenario, the water level used at a station is the sum of the storm-tide
extreme value, the vertical reference (MDT) correction, the rise to 2020,
and the sea-level-rise increment for that scenario. The rise to 2020 is
AR6's global-mean rise from its 1995-2014 baseline to 2020 (0.049 m,
`boundary_conditions.slr_baseline_offset_m`), regionalised with the same
pattern, so the 0 m scenario is the sea level of 2020, where the analysis's
sea-level-rise axis starts. Land motion before 2020 is not added: over the
17 years from the MDT epoch it is about 3 cm or less for 95 % of the
population within 25 km of a station. The land surface is the DEM's
(Copernicus DEM, TanDEM-X 2011-2015), so the land motion it misses by 2020
spans 5-9 years, under half of that.

**Assigning stations to a domain.** For each ocean-fronting simulation
domain, candidate stations are drawn from within the domain's own
footprint plus a surrounding search margin (with a minimum search area
enforced for small domains, so a very small domain is never left with too
few candidate stations). Candidates are then checked for ocean
connectivity to the domain: a station that falls within the search area
by straight-line distance but is separated from the domain by land (for
example, on the far shore of a narrow strait or isthmus) is excluded.
The water levels of the remaining, ocean-connected stations are
interpolated onto the domain's own coastline cells (as defined under Coastline nodes, with the
domain's edge in place of the mask tile's) to produce its boundary
forcing, by inverse-distance weighting over the nearest stations
(`simulation.flooding.knn` and `idw_power`; the same setting interpolates the
static sea level). An ocean-fronting domain that finds no ocean-connected station
at all within its search area (a short or sparsely-gauged stretch of
coast) is not dropped from the simulation set - it is instead assigned an
explicitly empty boundary forcing, which is a known limitation for the
small number of domains this affects.

**Exchange between domains.** Water passes between two domains of one component only
across a side they share; a corner carries none. Domains with no ocean edge of their own
take no storm-tide levels from the stations (they still interpolate the stations' local
mean sea level and static sea level). Per scenario and hop, every domain is first solved
on its own: a hop-0 domain from its coast, a hinterland domain from the final levels of its
partners one hop lower. Each wet partner cell along a shared side seeds the domain's cell
next to it at that cell's water level (the partner's ground plus depth, the ground being the
water surface on ocean, lake and river cells; the highest where several fall on one cell).
Once every domain of the hop is solved, each is updated once from its same-hop partners'
solves, seeded only where their level stands more than
`simulation.flooding.exchange_tolerance_m` (1 cm) above its own level next to that cell;
its final depth is the higher of its first solve and the update. The next hop starts from
these final depths. This lets a storm surge or sea-level-rise signal propagate
progressively further inland, one domain at a time, following the "distance from ocean"
simulation order; water that would need a second crossing within one hop (from a partner
back into the domain it came from, or on to a third domain of the same hop) is not passed on.

## 5. Uncertainty of the exposure estimates

`analysis/compute_uncertainty_budget.py` (run-analysis step `compute_uncertainty_budget`, config
`uncertainty`) gives the range of the no-adaptation expected annual exposed population (EAI) that
each source of uncertainty alone causes, per country and globally, for SSP2-4.5 and SSP5-8.5 in
2050 and 2100 (`uncertainty_budget.csv`; the figure `uncertainty_budget.png` shows each range as
change from the median EAI). The sources are kept apart and not added into one total: their
correlations with each other are unknown.

**Sea-level rise and land motion.** p17-p83 of the AR6 global-mean trajectory, with AR6's
land-motion likely range added in quadrature (§4, Sea-level rise). One global trajectory, so the
country ranges add up to the global one. On the production run it spans 56-120 M people per year
around a median of 87 M for SSP2-4.5 in 2100.

**Regional DEM bias.** A systematic error of the ground height over a region, 1 sigma from two
comparisons (`uncertainty.dem_bias_m`), each the RMS of regional biases, sqrt(median^2 + spread^2):

- DeltaDTM minus airborne lidar DTMs in the seven validation areas of Pronk et al. (2024,
  Table 7, DEM only): -0.02, 0.12, 0.04, 0.61, 0.25, -0.08 and -0.52 m, so 0.32 m (0.27 m without
  the Marshall Islands, 8,939 cells);
- ground above the modelled sea, pipeline minus lidar and tide-gauge mean sea level, DEM and vertical
  reference together (`docs/findings/vertical_reference.md`): 53 England tiles +0.10 m (robust sd
  0.19 m), 125 US gauges -0.07 m (0.22 m), so 0.23 m. ICESat-2 is not used as a reference: DeltaDTM
  is corrected with it.

A ground error delta moves the sea against the ground at every return period. The design depth of
the 2020 defences comes from the same DEM, so the defences move with it: the EAI under the error is
the median trajectory plus delta, read with the defences designed at delta. The protect matrices of
the design levels give this exactly at delta = -1, 0, +0.5 and +1 m
(`protection.extra_design_waterlevel_names` adds the -1 m design, which is not an adaptation option);
in between the EAI is linear in delta, beyond ±1 m it is held. Read as a plain level shift, the error
would instead overtop the defences: with the defences designed at today's level the global EAI at
2020 population rises from 4 M people per year at 0 m to 82 M at +0.5 m, and a +0.5 m error would
add 85 M instead of 19 M for SSP2-4.5 in 2050. The climate pattern is taken as 1: its median at the
coastal stations is about 0.9, so the shift is about 10 % too small. The bias is ±1 sigma in every
year, fully correlated within a country and independent between countries, so the global range is
the quadrature sum of the country deviations, each side on its own.

**Random DEM error (sensitivity).** Independent per-pixel error of the ground height, the residual of
DeltaDTM against lidar once the regional bias of 0.32 m is removed in quadrature
(`uncertainty.dem_noise_m`): 0.67 m from the RMSE of 0.74 m, 0.46 m from the MAE of 0.45 m (sigma =
1.25 MAE = 0.56 m for normal errors; Pronk et al., 2024, p. 10). Each pixel's flooding is read as a
bathtub, so the noise only smooths the EAI curve: the expected EAI over ground errors N(0, sigma),
read as for the bias (nine-node Gauss-Hermite quadrature). Errors in connectivity and in the
spatial correlation of the noise are not represented. It is not a range but a shift of the expected
value, upward where the EAI curve is convex.

**Flood model.** The eikonal model against SFINCS taken as truth (`docs/methods_04a_SFINCSvalidation.md`),
on the 1,591 hop-0 tiles at RP100 and today's sea level, each tile at its own friction value of the
run (`tile_parameters.csv`): the ratio of the population SFINCS floods to the population the model
floods, pooled over tiles, is 0.976 (the model exposes 2.4 % more). Resampling the tiles 2,000 times
(`uncertainty.method_bootstrap_samples`, seed `method_bootstrap_seed`) gives its p17-p83, 0.961-0.989,
which scales the median EAI: 83-86 M around 87 M for SSP2-4.5 in 2100. The ratio is assumed to hold at
every return period, sea level and year, and the range is not centred on the median where the model
is biased. A country pools the tiles by their share of its land area (Natural Earth admin-0 map
subunits); the 72 countries on one or two tiles (1.7 % of the EAI) get too narrow a range.
