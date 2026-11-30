# Model preparation pipeline

Description of the full data-preparation pipeline that runs
before flood simulation: (1) acquiring the source elevation and coastal
water-mask data, (2) mosaicking it for efficient access, (3) dividing the
global coastline into individual simulation domains, and (4) deriving and
correcting the water levels used to force those domains.

## 1. Source elevation and coastal-mask data acquisition

The elevation data underlying the model is DeltaDTM v1.1 (Pronk et al.,
2024, 4TU.ResearchData), a global, ~30m resolution coastal digital terrain
model built specifically for near-coast flood applications, together with
its accompanying land/ocean/lake/river classification mask. Both are
distributed as a global set of 1°×1° tiles and are downloaded once,
per continent, from their public repository, then unpacked into a local
tile archive that the rest of the pipeline reads from directly.

## 2. Mosaic construction

The individual 1°×1° elevation and mask tiles are combined into two
virtual, globally-seamless mosaics, so that any later processing step can
read an arbitrary geographic window directly, without needing to know in
advance which individual tile(s) it falls in or to open more files than
necessary. This is a lightweight indexing step: it does not resample or
duplicate the underlying data, it only records where each tile sits within
the global mosaic.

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
operates on. Base tiles south of 60° S and north of 80° N are left out
(`tile_generation.lat_min_deg` / `lat_max_deg`): the land cover behind the
friction stops at both limits, and the population grid holds no people
beyond them. A connected lowland that crosses 80° N is cut there, with no
overlap.

**Hydraulic-connectivity graph.** A graph is built with one node per base
tile. An edge is added between two laterally adjacent tiles only if real,
physically floodable land is present and touching across their shared
border, checked by sampling a thin strip of cells on each side of the
border. Open ocean is deliberately never treated as a connector: two tiles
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
does the method fall back to a forced geometric cut along the component's
longer axis - the one case a synthetic domain boundary is introduced
through real floodable content, and it is compensated by a
bounded overlap margin, so that flood connectivity which would, in
reality, cross that line is still represented in both resulting domains.
Each domain's record of which of these three cases produced it is kept
alongside it, so the provenance of every domain boundary is traceable.
Undersized domains are subsequently merged with a same-component neighbour
where that keeps the result near the target band, to keep the total number
of domains manageable - merging, like the forced-split overlap above, only
ever happens within one connected component, never across one.

**Simulation order and boundary forcing.** Once domains are finalised,
each is assigned a "distance from the ocean" in terms of the number of
domains that must be crossed to reach open water (hop distance: 0 for a
domain with its own direct ocean edge, 1 for a domain adjacent to one of
those, and so on). Domains are then simulated in that order: ocean-fronting
(hop 0) domains first, using the water levels described in section 4;
inland ("hinterland") domains afterward, each using the flood levels
already computed for its lower-hop neighbour(s) along their shared edge as
its own boundary condition (see section 4's final paragraph) - this lets
flooding propagate inland from the coast through a sequence of domain-
level simulations without one single simulation spanning the whole domain
chain at once. A domain with no path at all back to an ocean-fronting
domain within its own component - i.e. one that could never receive
boundary forcing of any kind - is dropped from the final domain set.

**Coastal buffer.** Every hop-0 domain's bbox is padded outward by a fixed
margin (20 km on each side) after the hop-distance assignment above. The
trimming step earlier already gives an *implicit* buffer around a coastal
nose or headland for free (water within the land's own row/column bounding
extent survives, since domains are rectangles, not per-pixel masks), but
not an *explicit* minimum-ocean-margin guarantee - this pad restores that
guarantee specifically for hop-0 domains, the ones self-forced directly
from the open coast, where a headland cutting too close to the domain edge
would otherwise matter. Hinterland (hop >= 1) domains are forced from an
already-simulated neighbour's wave rather than from direct coastline
geometry, so they have no analogous need and are left untouched.

**Validation.** The method was first tested on two structurally different
coastal regions - Southeast Asia (complex multi-delta coastline, 127 base
tiles) and Europe (a more linear coastline with fewer deltaic features, 96
base tiles) - then on the full global set of 7,417 base tiles, all using a
20-30 million cell target domain size (hard ceiling 100 million):

| | Southeast Asia | Europe | Global |
|---|---|---|---|
| Base tiles | 127 | 96 | 7,417 |
| Connected components | 18 | 11 | 1,002 |
| Final domains | 102 | 63 | 4,504 |
| hop = 0 (direct ocean forcing) | 77 (75%) | 55 (87%) | 3,761 (81%) |
| hop 1-3 | 22 (22%) | 7 (11%) | 658 (15%) |
| hop >= 4 | 0 | 0 | 85 (2%) |
| Maximum hop-chain length | 2 | 1 | 10 |
| Dropped as unreachable | 3 | 1 | 114 (3%) |
| Median domain size | 25.0 M cells | 26.0 M cells | 24.8 M cells |
| p25 / p75 domain size | - | - | 21.2 / 30.7 M cells |
| Domains exceeding the hard ceiling | 0% | 0% | 0% |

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
  atlas, scaled by the ratio of gauge to model surge at nearby GESLA tide
  gauges, combined with COAST-RP's tropical-cyclone part, with one storm-tide
  hydrograph per station and return period;
- COAST-RP itself, with the COAST-HG 100-year hydrograph shape for every
  return period.

The method and its validation against the gauges are in
`boundary_test/INPUT_ANALYSIS.md` §8. Antarctic stations are excluded, since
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

**Geoid.** The MDT is the altimetric sea surface minus the satellite-only geoid
GOCO06s, filtered to its effective resolution of 100-125 km (Jousset et al., 2026).
EGM2008's long wavelengths rest on older satellite data, and where surface gravity is sparse they are
wrong by decimetres. Replacing EGM2008 by GOCO06s itself would import GOCO06s' noise at the short
wavelengths, which the filtered MDT does not contain: its formal error exceeds EGM2008's from degree 202
(about 100 km half wavelength; cumulative 1.5 cm to degree 200, 14.6 cm to degree 300). The
elevation is therefore converted to XGM2019e, which combines GOCO06s with surface
gravity in one least-squares solution, by the offset N_EGM2008 − N_XGM2019e (tide free,
degrees 2 to 2190, on the WGS84 ellipsoid at geodetic latitudes; `vertical_datum.compute_geoid_offset_grid`). The
offset changes the geoid's shape, not its level surface or tide system. Woodworth et al. (2012) find the
same at tide gauges: a satellite geoid extended by EGM2008 at high degrees leaves considerably less
scatter than the satellite geoid alone. Sea level in the elevation's frame against the mean sea surface minus EGM2008 (below),
robust standard deviation (m) with the MDT converted as below:

| Elevation converted to | coast (80,109 points) | South-east Asia | South Asia | 104 tide gauges |
|---|---|---|---|---|
| no conversion (EGM2008) | 0.194 | 0.242 | 0.227 | 0.106 |
| GOCO06s, degree 300 | 0.269 | 0.285 | 0.223 | 0.196 |
| XGM2019e, degree 719 | 0.164 | 0.178 | 0.162 | 0.109 |
| sea level = MDT + GOCO06s (degree 300) only, against the full EGM2008 | 0.363 | 0.364 | 0.321 | 0.447 |
| XGM2019e, degree 2190 (used) | 0.163 | 0.177 | 0.158 | 0.119 |

The gain over EGM2008 lies where surface gravity is sparse (95 % block bootstrap of the change in scatter:
South-east Asia −0.084..−0.049 m, South Asia −0.097..−0.031, East Africa and Arabia −0.095..−0.043, West
Africa −0.042..−0.005); in Europe and on the US Atlantic coast, and at the gauges, which lie mostly in such
well-surveyed regions (+0.014 [−0.017, 0.036] m), the two models cannot be told apart. The offset must not
stop at the MDT's resolution: the sea surface follows the geoid at every wavelength, so restoring the filtered
GOCO06s alone leaves out real geoid that the elevation carries (second last row).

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
  al., 2012; Mäkinen, 2021). The mean-tide geoid lies 0.198 (1/2 − 3/2 sin²φ) m =
  −0.198 P2(sin φ) m above the zero-tide one, and (1 + k), k = 0.3, times that above the
  tide-free one, with P2(x) = (3x² − 1)/2: higher at the equator, zero at
  35.3°, lower at the poles. A dynamic topography from a mean-tide sea surface and a
  zero-tide geoid is corrected by subtracting this term (Hughes & Bingham, 2008, §2.1 and §6.1).

| | MDT (CNES-CLS22) | Corrected elevation |
|---|---|---|
| Level surface (m² s⁻²) | 62 636 858.57, the potential of the TOPEX/Poseidon ellipsoid (6 378 136.3 m, 1/298.257, named in the product file) | 62 636 855.69, that of the EGM2008 grid DeltaDTM is released in (its zero-degree term, −0.410 m on WGS84, computed from the coefficients) |
| Permanent tide | mean tide | tide free (EGM2008's) |

The MDT is converted by the height of its reference surface above that of the
corrected elevation (`mdt_conventions.mdt_convention_shift`):

Δ(φ) = −(W_MDT − W_DEM) / g − 1.3 × 0.1985 P2(sin φ) = −0.294 − 0.258 P2(sin φ) m,

that is −0.165 m at the equator, −0.294 m at 35°, −0.405 m at 52° and −0.552 m at the poles.
The numbers are the published constants; nothing is fitted. Only the MDT's tide system is inferred,
from the check below: neither the product file nor its paper (Jousset et al., 2026) states it.

*Check over the open ocean.* DeltaDTM is ellipsoidal height minus EGM2008, so
sea level in its own frame is the mean sea surface minus EGM2008, whatever the
errors of either geoid. Against the DTU21 mean sea surface (more than 200 km offshore,
|φ| < 60°, smoothed over 150 km) the MDT is higher by
0.2962 [0.295, 0.297] + 0.2644 [0.262, 0.267] P2 m (least squares, 95 % block
bootstrap), residual 0.018 m, the three oceans within 6 mm and no latitude pattern.
Predicted: 0.294 + 0.258 P2 m. The IHRS value
62 636 853.4 m² s⁻², 2.6 below the IERS value (Sánchez et al., 2016), would make
the MDT 0.234 m too low instead of too high and is ruled out.
The constant is estimated over the open ocean because at the coast errors of the
geoid and of the altimetric sea surface cannot be told apart (Filmer et al., 2018); the tide gauges are the check.
The fit itself is not a published recipe; aligning an MDT by one free
constant is (Woodworth et al., 2012, remove it as an offset of zero-degree and model origin).

*Check at tide gauges.* At 104 gauges tied to GNSS (ellipsoidal mean sea level 1993-2012 minus EGM2008)
the MDT is 0.344 m above measured sea level as released; converted, and with the XGM2019e offset, 0.023 m.
Land height above mean sea level, DeltaDTM against lidar and gauges, is −0.05 m at 113 US gauges and
+0.07 m in England (54 tiles; DeltaDTM itself is +0.11 m against that lidar).

*Not included.*

- The permanent deformation of the land. GNSS and ICESat-2 heights are tide free; the mean crust lies
  −0.1206 P2(sin φ) m above it (IERS Conventions 2010: +0.06 m at the equator, −0.12 m at the poles).
  The sign is easily reversed: Hughes & Bingham (2008) put tide-free land higher at the equator, and
  Woodworth et al. (2012) report a sign error in Ekman (1989) for this conversion. Whether DeltaDTM
  carries it through its ICESat-2 calibration is not established. At the gauges, whose GNSS heights do, the
  P2 slope of the residual is 0.08 [−0.09, 0.26] without the term and 0.20 [0.04, 0.39] with it, so the
  data do not support adding it.
- Beyond degree 719 XGM2019e rests on topographic forward modelling over land and its authors advise that
  EGM2008 is better there in well-surveyed areas; the full model is used all the same (no difference at the
  coast, 0.01 m at the gauges).

References: Ekman (1989) Bull. Géod. 63, 281-296; Filmer et al. (2018) J. Geod. 92, 1413-1437;
Hughes & Bingham (2008) Ocean Sci. 4, 15-29; Jousset et al. (2026) Earth Syst. Sci. Data 18, 2285-2303;
Mäkinen (2021) J. Geod. 95, 106; Sánchez et al. (2016) J. Geod. 90, 815-835;
Woodworth et al. (2012) J. Geod. Sci. 2, 302-318; Zingerle et al. (2020) J. Geod. 94, 66.

**Sea-level rise.** Regional sea-level-rise projections (IPCC AR6,
SSP2-4.5 scenario, medium confidence, median estimate for the year 2100)
provide a spatial pattern of expected relative sea-level change that
varies by location, reflecting regional differences from ocean dynamics,
ice-sheet gravitational effects, and vertical land motion. This spatial
pattern is scaled to a set of prescribed global-mean sea-level-rise
levels (0, 0.5, 1.0, 1.5 and 2.0m), so each scenario keeps the same
regional pattern while representing a different amount of global-mean
rise. Where no reliable regional projection is available near a station,
the global-mean value is applied uniformly instead, so every station
always has a usable estimate.

**Combined water level.** For each return period and sea-level-rise
scenario, the water level used at a station is the sum of the storm-tide
extreme value, the vertical reference (MDT) correction, and the
sea-level-rise increment for that scenario.

**Assigning stations to a domain.** For each ocean-fronting simulation
domain, candidate stations are drawn from within the domain's own
footprint plus a surrounding search margin (with a minimum search area
enforced for small domains, so a very small domain is never left with too
few candidate stations). Candidates are then checked for ocean
connectivity to the domain: a station that falls within the search area
by straight-line distance but is separated from the domain by land (for
example, on the far shore of a narrow strait or isthmus) is excluded.
The water levels of the remaining, ocean-connected stations are
interpolated onto the domain's own coastal cells to produce its boundary
forcing, by inverse-distance weighting over the nearest stations
(`simulation.flooding.knn` and `idw_power`; the same setting interpolates the
static sea level). An ocean-fronting domain that finds no ocean-connected station
at all within its search area (a short or sparsely-gauged stretch of
coast) is not dropped from the simulation set - it is instead assigned an
explicitly empty boundary forcing, which is a known limitation for the
small number of domains this affects.

**Hinterland domains.** Domains with no ocean edge of their own do not
draw on storm-tide stations at all. Instead, once their lower-distance
neighbour domain(s) (section 3) have already been simulated for a given
scenario, the flood water levels those neighbours produced along the
shared domain edge are used directly as the boundary condition for the
next domain inland, for that same scenario. This lets a storm surge or
sea-level-rise signal propagate progressively further inland, one domain
at a time, following the "distance from ocean" simulation order.