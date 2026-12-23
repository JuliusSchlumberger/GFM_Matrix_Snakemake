# Method: Friction-Weighted Eikonal Propagation for Coastal Flood Depth Estimation

## 1. Overview

Coastal flood hazard (extent and depth) is estimated for each raster tile and
scenario (a return period of extreme still water level, optionally combined
with a sea-level-rise increment) from four static raster inputs — a digital
elevation model (DEM), a land/ocean/lake/river mask, a land-cover-indexed
attenuation rate and the lake/river water surface (§4.1) — together with a set of discrete
boundary water-level points describing the offshore forcing for that
scenario. Rather than solving the full time-dependent shallow-water equations
at every grid cell, the model treats inland flood propagation as a
**static, boundary-value problem governed by the eikonal equation**, with the
land-cover-indexed attenuation rate acting as a spatially varying
propagation cost. This formulation is solved numerically by fast marching
(Sethian, 1996) in which water stops at the first dry cell, giving a flood
water level (and hence depth) at every cell in a single pass over the grid per
scenario. Simpler models from the same seeds - a bathtub, a connected
bathtub and a straight-line attenuation - and a uniform instead of a
land-cover rate are selectable for comparison (`simulation.flooding.model`,
`friction_source`; `src/flood_variants.py`, calibrated against SFINCS in
methods_04a). 

## 2. Conceptual basis

### 2.1 The eikonal-propagation analogy

The model reframes inland flood propagation as an anisotropic
**cost-distance / geodesic-distance problem**, formally identical to the
eikonal equation used to describe wavefront propagation in geometric optics
and seismic first-arrival travel-time computation:

$$
|\nabla T(x)| = v(x), \qquad x \in \Omega
$$

with $T$ prescribed on a seed set $\Gamma$ (the coastline). Here $v(x) > 0$
is a spatially varying "slowness" field — in this application, the
land-cover-indexed attenuation rate (§2.2) — and $T(x)$ is
interpreted as the (negative) water level rather than a physical travel
time (see §4.3). The physical intuition is direct: floodwater advancing
inland preferentially follows the path of least resistance, and the
water level attained at any point is controlled by the *cumulative
frictional head loss* along the least-resistive connected path from the
coast, not by straight-line (Euclidean) distance or by elevation alone.

### 2.2 A land-cover-indexed attenuation rate

$v(x)$ is an empirical attenuation rate: the water-level loss per metre of
inland travel, indexed by land cover. It is not a hydraulic roughness, and
the model never evaluates a Manning-type flow law. "Friction" in the code
and config names means this rate. Its relative values per land-cover class
(Copernicus Global Land Cover LC100, 100 m) are taken from a land-cover
roughness table: $v(x) = n(x)/100$ with $n$ the table's Manning's
coefficient. The table only orders and spaces the classes; the absolute
rate is set by calibration against SFINCS (`friction_scale_factor`, below).
Cells with no assigned land-cover class get `default_friction: 0.002`
($n = 0.2$ in table terms).

Whether the land-cover indexing earns its complexity was tested against a
single uniform rate (review_critiques/calibration_experiments.py, in git at 804b11a). On 498
random SFINCS tiles (RP100), each at its best rate, the two are within 0.005
pooled CSI; the land-cover
index is kept for its spatial realism.

**Units.** $v(x) = n(x)/100$ is a per-metre attenuation rate (head loss per
metre travelled), and the solver works in metres: each tile's cell width and
height come from its own grid, as tile means (`rasters.grid_spacing_m`). On
DeltaDTM's 1″ grid a cell is ~30.9 m tall and $30.9\cos\varphi$ m wide at
latitude $\varphi$ (15 m at 61°), so a degree grid is solved on rectangular
cells (§4.3) and the rate needs no grid correction.

`simulation.flooding.friction_scale_factor` multiplies the land-cover rate at
runtime (`src/eikonal_runner.py`), so it can be calibrated without
recomputing the land-cover raster. It is fitted against SFINCS (RP100, SLR_0) on the
1,591 hop-0 tiles of the touching-tile grid, with the eikonal solved on SFINCS's 30 m UTM
subgrid, and chosen by pooled area CSI (`select_by: CSI` in
`<data_root>/sfincs_comparison/_analysis/variant_selection.json`; every factor's scores in
`variant_runs_pooled.csv`): **`friction_scale_factor = 0.25`** (area CSI 0.818, bias 1.07;
population CSI 0.737, against 0.738 at 0.30). The volume-capped variant has the same optimum
(area CSI 0.829). The uniform rate peaks at `uniform_attenuation_m_per_km = 0.1` (area CSI
0.815). The runs take these values from the selection file (`materialize_configs.py
--calibrated`), not from `config.yml`. Production runs `eikonal_landcover_best_per_tile`:
each calibrated tile at its own best factor against SFINCS, every other tile (no SFINCS run,
hop >= 1) at 0.25 (`write_tile_parameters.py`). The calibration holds across return periods:
on 500 hop-0 tiles the factor at which the pooled area bias crosses 1 is 0.319 / 0.309 /
0.295 at RP10 / RP100 / RP500, and the RP100 optimum loses no CSI at RP10 or RP500
(`<data_root>/sfincs_rp_test/_analysis/rp_factor_summary.csv`). The resulting base
attenuation rate is `n(x) × 2.5` m/km, against the ~0.1-1.2 m/km reported for comparable
land cover by Vafeidis et al. (2019).

### 2.3 Two-component sea-level propagation

`simulation.flooding.slr_propagation: two_component` (default). A static sea level
$S$ = MDT + 2020 offset + SLR fingerprint (the 2020 local mean sea level plus the scenario's
regional rise; no tide) is permanent: every land, lake and
river cell below $S$ that connects to the coastline (or the hop>=1 seeds) through
such cells is permanently inundated, a new shallow sea. Lakes and rivers
are compared on their surface (§4.1), which rises upstream from the local mean
sea level at a mouth, so $S$ runs up a channel as far as that surface stays below
it, and from there over the land below $S$ beside it. The storm tide still starts
at the present coastline seeds. It crosses the new sea at the rate of the
land-cover table's water classes, whatever the land cover there:
`simulation.flooding.water_friction` (Manning's $n$ 0.02 as $n/100$ per metre)
times `friction_scale_factor`, 7 cm/km, or the uniform rate under
`friction_source: uniform`. The new sea holds at least $S$, since an event's peak
cannot fall below the permanent water; a small storm tide loses its surplus over $S$
within a few tens of km of a wide new sea (RP2 in Bangladesh: 1.7-2.8 m at the coast,
gone after 24-40 km). Its cells start the solve at $S$, so their water flows on like the
storm tide wherever $S$ stands above the land beside them: $S$ varies between stations,
as the SLR fingerprints and the MDT do. The permanent inundation
(rule `run_static_inundation`, p = 1 of the EAI) is the same solve without the storm tide,
the sea standing at $S$ along the coastline. Flood depth is reported there, so the
exposure analysis counts it over the original land use. `attenuated` attenuates the total level
(storm tide + MDT + 2020 offset + SLR fingerprint) from the present coastline at the
land-cover rate everywhere, as Aqueduct.
Implementation: `flood_model.static_inundation`,
`flood_depth_dense(static_level=, water_friction_m_per_m=)`, station values from
`boundaries.static_station_levels`.

### 2.4 Storm-volume cap

`simulation.flooding.volume_cap` (default off) limits each coast-connected flood patch to the
largest volume it can store at any time of the storm-tide hydrograph. The patch's water
balance starts dry. Water depths are counted above the effective elevation the solver uses
(§4.1): the DEM on land, and on lakes and rivers their filled surface, which never lies below the
local mean sea level; the water already standing in a channel is thus no room for the surge. The
water inside is at rest: its surface is, at each cell, the higher of the modelled level and the
level of the nearest source cell (a coastline seed or a cell of §2.3's new sea at its solved level),
lowered by one common amount $\delta \ge 0$; with $d_i$ the depth of cell $i$ below the
undisturbed surface and $A$ the cell area, it stores $V(\delta) = A \sum_i \max(0, d_i - \delta)$.
A resting surface has the lowest coastal level for a given volume, hence lets the most water in
and keeps the budget an upper limit. Water passes only through the patch's entry cells, the
patch cells adjacent to a source: at every step it enters where the sea stands above that
surface and leaves where it stands below, $q_i = \pm u\, w \max(0, z^{*} - z_i)$, with
$u$ = 1 m/s, $w = \sqrt{\Delta x\, \Delta y}$ (the flow direction is unknown), $z_i$ the entry
cell's effective elevation and $z^{*}$ the higher of the two levels; a step ends early where in- and outflow
balance. Tidal water thus leaves again at ebb, also from land the sea never falls below, and $V$
stays between 0 and the patch's resting volume at the peak. A
patch holding more keeps the cells its water reaches first (highest modelled level first; for the
connected bathtub, fewest steps from the coast), at their full depth: the surface is not lowered.
One surface per patch assumes the
whole patch exchanges water at once. The cap bounds only a hop-0 tile's solve from its coast: the
water a tile takes from its partners across shared sides (methods_01 §4) was bounded where it came
ashore. The SFINCS calibration (methods_04a) applies the cap in the same way.
Implementation: `event_volume.VolumeCap`.

### 2.5 Illustrative comparison of the flood-model variants

Figure 1 runs every entry of `FLOOD_MODELS` on one synthetic scenario
(`docs/figure_scripts/generate_flood_variant_examples.py`), plus `eikonal` a second and
third time at a land-cover-derived rate and at that same rate with the storm-volume cap
(`event_volume.VolumeCap`, correction C, §2.4). It is arranged as a single column of
three static-input panels (a)-(c) beside a 3-row-by-2-column grid of six result panels
(d)-(i), styled per the general CLAUDE.md's section 9 via `src/figure_style.py`:
no titles, each panel numbered (a)-(i) just outside its top-left corner
(`panel_letters`), a 180 mm final width set once and never rescaled, and the full
description - what each panel, colour and marker means - lives in the companion
`flood_variant_comparison.txt` (`write_caption`), not on the image itself. Saved as both
PNG (300 dpi) and PDF (fonts embedded) via `figure_style.save_figure`. Elevation (a)
uses Greens and flood depth (d)-(i) uses Blues - single-hue, colour-blind-safe
sequential ramps, one fixed per variable in `figure_style.py` (section 9 allows these
alongside viridis/cividis/Crameri/cmocean for a single magnitude variable per panel).
Land cover (b) instead uses conventional land-use-map colours (`LANDCOVER_COLORS`): tan
for tidal flat, khaki for grassland/cropland, ochre for shrubland, forest green for
forest - qualitative, not a scale, and chosen to read like an ordinary land-use map
rather than this project's abstract categorical palette. Friction (c) recolours those
same four classes on the Oranges ramp instead, but by rank (`_friction_class_cmap`),
not by (b)'s land-use colours: evenly spaced light-to-dark samples, so the lightest
class (tidal flat) to the darkest (forest) reads as a strictly increasing attenuation
order even though the underlying friction values themselves are unevenly spaced (an
11.7x range across 4 classes - mapping them to their own raw fractional position on the
ramp would instead bunch the two higher classes together at the dark end). Land/water
context colours (not part of any scale) reuse `figure_style.LAND_COLOR`/`WATER_COLOR`,
the same convention as the flood-extent agreement maps. `SHOW_COLORBARS` is an explicit,
documented override (`False` here) of
section 9's default of one shared colour bar per panel group: depth is read off
discrete 0.20 m colour bands plus three annotated sample points instead, which already
give exact numbers without crowding nine small panels; setting it `True` restores the
default. Point labels are black text on a white box, close to their marker; "near"/"far"
sit far enough apart, and their labels offset in opposite directions (above/below),
that they never collide despite sharing a row.

A filled light-grey box (no label, no edge) lies behind each of the two groups: panels (a)-(c),
the scenario's static inputs, on the left; panels (d)-(i), every flood-depth result on
that scenario, on the right - with deliberately more horizontal gap between the two
groups than between panels within a group. Three input panels against six results
arranged two per row both need exactly three rows, so every cell in both boxes is used.
Within each box, panels (a)-(c) are lettered top to bottom and (d)-(i) left to right,
top to bottom - the usual reading order. A red line in every panel marks the offshore
boundary-forcing column, at elevation 0.

Panel (a) elevation is the scenario's shared terrain: a floodplain sloping from 0 m at
the coast to 2.3 m at the domain's far inland edge, a pond below sea level (-1 m) walled
off on three sides by a closed ring at 3 m (above the surge peak everywhere around it)
and open on the fourth, where the domain's own upper edge already closes it - it has no
coastline anywhere in the domain, not merely none nearby - and a sill, at the same 3 m,
blocking every direct route to the far side of the domain except around a gap at one
end, so the real connected path to a point there is longer than the straight-line
distance to it. (A sill closer to the surge peak itself, e.g. ~1.2-1.7 m above the
sloping background rather than safely above it, does not reliably force the detour this
figure needs - see `build_variant_scenario`'s docstring.)

Panels (b)/(c) are the figure's other static inputs: a synthetic four-class land cover
(`build_landcover`, not real land-cover data, loosely following a real coastal-to-inland
progression) and the friction it gives each cell. (b) is a tidal-flat fringe immediately
inland of the coast, grassland/cropland as the open background, and a shrubland and a
forest patch placed further inland, clear of both the pond and the sill. (c) is each
class's friction: 0.3x/0.8x/1.8x/3.5x `RATE_M_PER_CELL` (0.003/0.008/0.018/0.035 m/cell)
for tidal flat/grassland/shrubland/forest respectively - grassland, the dominant
background class, sits just below the uniform rate every other panel needing a flat
attenuation uses (`RATE_M_PER_CELL`, 0.01 m/cell, used by (f)/(g) but not itself
plotted), so land cover is not simply "more friction everywhere" - (h) below floods
*more* overall than the uniform baseline (g), not less.

Panels (d)/(e)/(f)/(g) compare the four `FLOOD_MODELS` at the uniform rate
(`RATE_M_PER_CELL`), with no land-cover or volume-cap correction. `straight_line` and
`eikonal` share the exact same uniform attenuation rate - only the distance metric they
attenuate by differs:

- `bathtub` (d) checks only (IDW-interpolated) level against elevation, with no
  connectivity check, and floods the walled-off pond anyway (3.50 m);
  `bathtub_connected` (e)'s coast-connectivity filter (§4.4) excludes it (0.00 m).
- `straight_line` (f) attenuates the boundary level by the straight-line distance
  through the sill's gap (0.59 m near the gap, 0.00 m far from it); `eikonal` (g)
  attenuates by the true, longer, connectivity-respecting path around the sill, and
  comes out noticeably drier near the gap (0.14 m) - the real path costs more
  attenuation than the straight-line shortcut gives it credit for.

Panel (h) reruns `eikonal` with (c)'s land-cover-derived rate instead of the uniform
one, everything else unchanged. Because grassland (the background, 80% of land cells)
attenuates less than the uniform rate, (h) wets *more* cells overall than (g) (5,006 vs
4,405) and comes out wetter at the "near" sample point too (0.43 m, up from (g)'s
0.14 m) - the shrubland and forest patches raise the cost locally, but don't cover
enough of the domain to outweigh the lower-friction background and tidal fringe.

Panel (i) applies the storm-volume cap on top of (h): the one coast-connected wet patch
(h) produces holds more water than it can store at any time of the synthetic 24 h storm
(`build_hydrograph`) at `VOLUME_CAP_VELOCITY_M_S`, so the cap keeps only the
highest-level cells, at their full depth, until the budget its entry cells admit is spent and
dries the rest - 1,862 of (h)'s 5,006 wet cells survive (3,644 of 5,959 m³, a 39% volume
and 63% area reduction: the dried inland cells are the shallow ones), visibly pulling the flooded area back toward the coast; (i)'s
depth is never more than (h)'s anywhere. `VOLUME_CAP_VELOCITY_M_S` (0.0007 m/s) is set for this
1 m/cell synthetic domain, not production's default: at config.yml's 1.0 m/s the entry cells
fill the patch's whole storage and nothing is capped - see that constant's own comment.

![Nine flood-model panels on one scenario: static inputs, the four FLOOD_MODELS variants at a uniform rate, and eikonal with land-cover-derived friction and the storm-volume cap](flood_variant_comparison.png)

## 3. Data inputs

| Symbol | Description | Source |
|---|---|---|
| $z(x)$ | Land surface elevation | DEM, land cells only (see §4.1) |
| $\mathrm{mask}(x)$ | Land / ocean / lake / river classification | Land-water mask raster |
| $v(x)$ | Land-cover-indexed attenuation rate (water-level loss per metre) | Copernicus LC100 land cover; class values from a land-cover roughness table, scaled by calibration |
| $\{(p_i, H_i)\}$ | Discrete boundary water levels at offshore/coastal points $p_i$, for the scenario (return period × SLR) being run | Offshore/coastal boundary-condition model output |

## 4. Mathematical formulation

### 4.1 Pre-processing

- **Effective elevation**: non-land cells stand on a water surface instead of
  the DEM. Ocean cells sit at the 2020 local mean sea level. Lake and river
  cells sit on their own surface (`src/lake_river_surface.py`, config
  `simulation.flooding.lake_river_surface`, written per tile by the rule
  `compute_lake_river_surface`): land elevation interpolated into the water
  and its minimum over a 500 m window, then fitted by least squares so it
  never falls going upstream along channels connected to the sea, with the
  mouth at the local mean sea level. A channel of a `hop_distance >= 1` tile
  connects to the sea through its partners one hop lower: where it crosses a
  shared side from their sea-connected lakes/rivers it starts on their surface,
  and is fitted by the tile itself from there. A channel connected to the sea
  neither within the tile nor through a lower-hop partner starts in the same way
  on the surface of a partner of the same hop, in two rounds: every tile's first
  surface is built from its sea and lower partners only, its second also from its
  same-hop partners' first surfaces, its final one from their second surfaces
  (rules `compute_first_lake_river_surface`, `compute_second_lake_river_surface`),
  so a channel reaching the sea through up to two same-hop partners is connected;
  a channel already connected keeps its own start. A
  storm tide thus runs up a channel only as far as the channel surface stays
  below it. Lakes and rivers connected to the sea through none of these keep the
  interpolated surface.
- **Coastline seed set** $\Gamma$: the open-sea cells (8-connected ocean that
  touches the tile edge) adjacent (8-neighbour) to any land, lake or river cell
  — i.e. the immediate offshore fringe from which inland propagation is seeded. Lakes
  count like rivers: where a lake or river meets the open sea, the sea cells there are
  seeds. Each seed's level is the inverse-distance weighted
  (distance$^{-3}$) mean of its 5 nearest stations and coastline nodes through the water
  outside the OSM land polygons (catalog `land_polygons`; shortest path on 500 m cells,
  never shorter than the great circle, within 50 km; `flood_model.seed_water_neighbours`),
  so a station across a peninsula or spit counts by the way round it. A seed with no station
  within 50 km through water takes the 5 nearest in a straight line within its own ocean
  component (all stations where that component has none; `simulation.flooding.knn`, `idw_power`).
- **Friction floor**: cells without a positive rate (the water classes) get 1 mm per
  30 m (`MIN_FRICTION_M_PER_M`), negligible next to any land rate, to avoid
  degenerate (zero-cost, infinite-speed) propagation.

### 4.2 Governing equation

Define the state variable $T(x) = -H(x)$, the negative of the (to be
determined) flood water level. $T$ satisfies the eikonal equation

$$
|\nabla T(x)| = v(x), \qquad x \in \Omega \setminus \Gamma
$$

$$
T(x_c) = -H_0(x_c), \qquad x_c \in \Gamma
$$

solved over the **entire** raster domain $\Omega$ (land, ocean, lake and river
cells alike — see §4.5 for how the open sea is treated).

The viscosity solution of this equation is not a plain distance transform
from $\Gamma$ (which would be zero on $\Gamma$ itself); each seed point
carries its own prescribed value $T(\gamma(0))$, generally nonzero and
different from seed to seed, and $T(x)$ is the minimum, over every seed and
every path from it, of that seed's own value plus the friction-weighted
geodesic (cost) distance from it to $x$:

$$
T(x) = \min_{\gamma:\, \Gamma \to x} \left[ T\big(\gamma(0)\big) +
\int_{\gamma} v(s)\, ds \right]
$$

i.e., in terms of the physical water level,

$$
H(x) = \max_{\gamma:\, \Gamma \to x} \left[ H_0\big(\gamma(0)\big) -
\int_{\gamma} v(s)\, ds \right]
$$

**the propagated water level at any point equals the boundary water level
at the best-connected coastline seed, minus the minimal cumulative
frictional head loss along the least-resistive path connecting them.**
This is the precise sense in which floodwater is modelled as following the
path of least resistance, and in which land-cover-driven resistance
attenuates inland water levels with (friction-weighted) distance from the
coast.

Water cannot travel over ground it does not cover, so the admissible paths
are restricted to wet ones: every cell a path passes through before $x$ must
have a water level above its own effective elevation $z$,

$$
H(x) = \max_{\gamma \in \mathcal{W}(x)} \left[ H_0\big(\gamma(0)\big) -
\int_{\gamma} v(s)\, ds \right], \qquad
\mathcal{W}(x) = \{\gamma:\, \Gamma \to x \;\mid\; H(\gamma(s)) > z(\gamma(s))
\ \text{for every cell before } x\}.
$$

Without this restriction a friction-cheap route across terrain higher than
the attenuated water level (a paved dyke crest, a road on an embankment)
would carry a spuriously high level to the land behind it - the structural
weakness of cost-distance flood models identified by Kasmalkar et al. (2024).
With it, the model is their wet-only "Flow-tub" propagation with least-cost
(eikonal) instead of step-count ordering.

### 4.3 Numerical solution: fast marching with dry cells stopping the water

The constrained problem of §4.2 is solved in one pass by the fast marching
method (Sethian, 1996): cells are finalised ("accepted") in order of
decreasing water level, so every cell's level is final before any cell it
can feed is accepted (`src/eikonal.py`, `solve_eikonal`).

**Grid.** $T = -H$ lives on cell centres, the same grid as elevation and
friction; a cell is $\Delta x$ wide (along a row) and $\Delta y$ tall (along a
column), the tile means of §2.2.

**Local update.** A cell's tentative $T$ is computed from its accepted wet
4-neighbours: $t_a$, the smaller of the two along its column ($\Delta y$
away), and $t_b$, the smaller of the two along its row ($\Delta x$ away), or
$+\infty$ where neither neighbour on that axis is accepted and wet. With the
cell's own friction $f$ (per metre), the first-order upwind (Godunov)
discretisation of the eikonal equation is

$$
\left(\frac{t - t_a}{\Delta y}\right)^2 + \left(\frac{t - t_b}{\Delta x}\right)^2 = f^2 .
$$

With $v = f\,\Delta y$ and $r = \Delta y / \Delta x$ its causal solution is

$$
t = \frac{t_a + r^2 t_b + \sqrt{(1 + r^2)\,v^2 - r^2 (t_a - t_b)^2}}{1 + r^2},
$$

accepted only when the discriminant is non-negative and $t > \max(t_a, t_b)$;
otherwise the update falls back to the one-sided
$t = \min(t_a + f\,\Delta y,\; t_b + f\,\Delta x)$. On square cells ($r = 1$)
this is the familiar $t = \tfrac12\big(t_a + t_b + \sqrt{2v^2 - (t_a - t_b)^2}\big)$.
The discriminant is written as a difference of two small terms rather than of
two large squares, which keeps the float32 solve accurate.

**Marching.** All seed cells start in a binary min-heap keyed on $T$ (the
highest level first); where several seeds share a cell the highest level
counts. The solver repeatedly takes the cell with the smallest tentative $T$
from the heap and accepts it:

1. If it is a seed, or its level $-T$ exceeds its effective elevation, it is
   **wet**: each 4-neighbour not yet accepted gets the local update above,
   and is pushed onto the heap whenever its tentative $T$ improves (a stale,
   superseded heap entry is skipped when popped).
2. Otherwise it is **dry**: it keeps the level the water arrived with but
   updates none of its neighbours. A dry cell can never become wet later,
   since every level still on the heap is lower.

Every cell is accepted at most once, so a solve costs $O(N \log N)$ for $N$
cells, with no convergence tolerance and no iteration cap: the result is
exact for the discrete equations. Cells the water never reaches keep
$T = 99$ (water level $-99$ m), below any real ground, so they are never
counted as flooded - an unreached cell at $T = 0$ would read as flooded
wherever the ground lies below the datum.

Only 4-neighbours exchange water, so two wet cells touching at a corner do
not pass water through a one-cell-wide diagonal barrier.

**Seeds stay local.** The open sea (ocean components that reach the tile edge
or hold a seed) is given a prohibitive friction, so water does not travel
along the sea: at the water class's low friction a basin's highest seed would
otherwise cross the sea and raise the lower coast and the land behind it (Bay
of Fundy: without the block, 19 m seeds reach the 4.5 m shore 60-80 km away at 12 m).
Coastline (seed) cells stay passable at the friction of their roughest
land, lake or river neighbour, so a seed enters land, and travels along the coast, at
land cost.

**Illustrative example.** Figure 2 is generated by the production solver
(`docs/figure_scripts/generate_fast_marching_example.py`) on a synthetic coast
(not a real tile) with a 3 m dyke whose paved crest has almost zero friction -
the cheapest route inland, but above every water level - breached in one
place, a 2.5 m hill in front of it, and a rough patch behind it. Panels (a)-(c)
show the march: the front (cells queued next to a wet cell) advances highest
level first, parts around the hill, and stops at the dyke, whose seaward cells
are reached but stay dry. Water enters the basin behind the dyke only through
the breach (d); along a transect across the dyke (e) the level behind it is
the one that arrived around it, lower than it would have been over the crest.

![Fast marching: water spreads highest level first and stops at the first dry cell](eikonal_example_fast_marching.png)

### 4.4 Flood classification and depth

A cell is classified as flooded if the propagated water level exceeds its
ground (for a lake or river cell, its water surface) and it is not ocean:

$$
\mathrm{flood}(x) = \big[ H(x) > z(x) \big] \ \wedge\ \big[\mathrm{mask}(x) \ne \text{ocean}\big]
$$

An additional **hydraulic connectivity filter** is then applied: only
8-connected components of $\mathrm{flood}(x)$ that touch the (dilated)
coastline are retained; any flooded region not reachable via a
continuously-flooded path back to the sea is discarded. This removes
elevation/propagation artefacts — cells that numerically satisfy the
threshold in isolation but have no physically connected inundation pathway
to the coast (e.g. below-threshold interior depressions).

Final flood depth is

$$
d(x) = \begin{cases} H(x) - z(x), & \mathrm{flood}(x) = \text{true} \\ 0, & \text{otherwise} \end{cases}
$$

### 4.5 Domain completeness

The eikonal equation is solved over the entire tile - land, ocean, lake and
river cells together - rather than a restricted candidate subset. Ocean, lake
and river cells stand on their water surface (§4.1), so they pass water on
wherever the propagated level is above that surface; only the open sea is
blocked (§4.3), so a coast does not take its level from a distant stretch of
coastline across the sea, while each coastline seed still enters the land at
land cost.

## 5. Implementation and validation

The solver is covered by unit tests on synthetic grids
(`tests/eikonal_validation`): from a point source with uniform friction on
cells half as wide as tall, the solution equals $f$ times the metric distance
along both axes and is within the first-order scheme's few percent of it
off-axis; on square cells the update reduces to the classic two-sided formula
and stays accurate in float32; a ridge above the water level stops the water
and a gap in it lets the water through; a zero-friction route over a dry hill
carries no water; cells touching only at a corner pass none; unreached cells
keep the never-flooded sentinel.

---

*
Kasmalkar, I., Wagenaar, D., Bill-Weilandt, A., Choong, J., Manimaran, S., Lim, T. N., ... & Lallemant, D. (2024). Flow-tub model: A modified bathtub flood model with hydraulic connectivity and path-based attenuation. MethodsX, 12, 102524. https://doi.org/10.1016/j.mex.2023.102524

Sethian, J. A. (1996). A fast marching level set method for monotonically advancing fronts. Proceedings of the National Academy of Sciences, 93(4), 1591-1595. https://doi.org/10.1073/pnas.93.4.1591

Vafeidis, Athanasios T., Mark Schuerch, Claudia Wolff, Tom Spencer, Jan L. Merkens, Jochen Hinkel, Daniel Lincke, Sally Brown, and Robert J. Nicholls. "Water-level attenuation in global-scale assessments of exposure to coastal flooding: a sensitivity analysis." Natural Hazards and Earth System Sciences 19, no. 5 (2019): 973-984. https://doi.org/10.5194/nhess-19-973-2019
*
