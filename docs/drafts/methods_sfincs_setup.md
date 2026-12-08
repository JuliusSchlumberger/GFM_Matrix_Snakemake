# SFINCS set-up (methods text, draft)

For the calibration, we compare the flood extents and flood depths computed by the bathtub variants against floods modelled with SFINCS. SFINCS is a reduced-physics 2D hydrodynamic model (Leijnse et al., 2021) that has been applied from local up to global scale (Benito et al., 2025). We chose SFINCS over other fully 2D hydrodynamic models for two main reasons. It is open-source software with tools for setting up models rapidly and reproducibly (Eilander et al., 2023), and its reduced-physics solver produces realistic results much faster. SFINCS has been shown to reproduce observed coastal flooding with good skill (Leijnse et al., 2021; Grimley et al., 2025).

**Elevation.** SFINCS uses the same elevation and boundary forcing data as described in Section 2.2, with three additions. First, DeltaDTM provides no elevation in permanent water bodies. The surface of lakes and rivers is therefore derived from the surrounding land:

$$z_w(\mathbf{x}) = \max\Big(\min_{\mathbf{x}' \in W(\mathbf{x})} \tilde z(\mathbf{x}'),\ z_{MSL}(\mathbf{x})\Big)$$

where
- $\tilde z$ is the DeltaDTM land elevation extended into lake and river pixels by inverse-distance-weighted interpolation from the nearest valid land pixels (GDAL FillNodata, search radius 200 pixels, about 6 km); pixels beyond that radius take $z_{MSL}$;
- $W(\mathbf{x})$ is a 500 m × 500 m window centred on pixel $\mathbf{x}$;
- $z_{MSL}$ is the 2020 local mean sea level in the DEM datum (defined below).

The minimum filter stops a single high bank pixel from bridging a channel and blocking flood propagation. The floor at local mean sea level stops channels from lying below the sea surface, where they would first have to fill before water spills onto land. In lakes and rivers connected to the sea, $z_w$ is replaced by its least-squares fit along the channel network that never falls going upstream, with the mouth at $z_{MSL}$, so a storm tide runs up a channel only as far as the channel surface stays below it. The water surface thus lies at the lowest land near each pixel, not at bank-full level; SFINCS and every flood-model variant stand on it. We prescribe no river discharge, so river flow against the direction of the storm surge is neglected. This likely makes SFINCS overestimate flood extent and depth along river networks.

Second, nearshore bathymetry comes from GEBCO 2026, a global grid at 15 arc-second resolution that is updated every year (GEBCO Bathymetric Compilation Group, 2026; Weatherall et al., 2020). GEBCO is compiled from many sources of varying accuracy, but in many places it is the only bathymetry available (Monteys et al., 2015). GEBCO is bilinearly resampled to the DeltaDTM grid, clamped relative to local mean sea level and placed on the 2020 local mean sea level in the vertical datum of the DEM (Section 2.2):

$$z_b(\mathbf{x}) = \min\big(\max(z_G(\mathbf{x}),\ -10\ \mathrm{m}),\ 0\ \mathrm{m}\big) + z_{MSL}(\mathbf{x}), \qquad \eta^{MSL}_i = \mathrm{MDT}_i + \Delta(\varphi_i) + B_i$$

where
- $z_G$ is the GEBCO elevation relative to local mean sea level (negative below it);
- $z_{MSL}(\mathbf{x})$ is the inverse-distance average ($k = 5$, $p = 3$, as for the storm-tide levels) of the station values $\eta^{MSL}_i$. It is the same local mean sea level from which every storm-tide level is counted, and the bathtub variants use it too;
- $\mathrm{MDT}_i$ is the CNES-CLS22 mean dynamic topography (Jousset et al., 2026) at station $i$ (latitude $\varphi_i$);
- $\Delta(\varphi) = -0.294\ \mathrm{m} - 0.258\ \mathrm{m}\cdot P_2(\sin\varphi)$, with $P_2(x) = (3x^2-1)/2$, converts the MDT from its own reference surface (the TOPEX/Poseidon ellipsoid) and mean-tide system to the level surface and tide-free system of the DEM;
- $B_i$ is the regionalised sea-level rise from the MDT epoch (1993–2012) to 2020 ($-0.26$ to $+0.24$ m).

The lower bound of −10 m is used because storm surges are not affected by deeper bathymetry, while deeper water shortens SFINCS's CFL-limited time step. The upper bound (the sea surface) removes positive values at sea. These are artefacts of GEBCO's coarse resolution (about 450 m) where it meets DeltaDTM.

Third, the GEBCO value nearest the shore may already sit at −10 m, which would create a step at the shoreline. Ocean pixels within 200 m of land, lake or river pixels are therefore discarded and refilled by inverse-distance-weighted interpolation (GDAL FillNodata) between the neighbouring land elevation and the GEBCO values beyond 200 m. This gives a gradual transition from land to sea. The clamp is not applied again, so next to high coasts this transition zone can lie above the sea surface.

Fourth, no pixel lies below the lower bound, and the seabed may not drop faster than 1:50 from the shore. The seabed here comprises the ocean pixels and the land pixels below the local mean sea level that reach the ocean through other such pixels: submerged reef flats and slopes that the DeltaDTM mask labels as land. Land below sea level behind higher ground, such as polders, keeps its elevation. Without these limits, deep water next to steep land or rock made the advection term of SFINCS's momentum equation unstable.

**Model grid.** Each tile is modelled on a UTM grid rotated to fit the tile. Computational cells are 120 m wide, and each cell has a subgrid of 4 × 4 pixels (30 m, DeltaDTM's native resolution). Elevation and Manning's roughness are resampled onto the 30 m subgrid by nearest neighbour, so that every subgrid pixel is an actual DEM value. From these, SFINCS computes its subgrid tables with 20 levels per cell. To reduce sources of difference between the models, the bathtub variants in the calibration run on the same 30 m subgrid elevation and roughness, with lake and river pixels at the water surface $z_w$ and sea pixels at $z_{MSL}$, as in the production runs.

**Boundary.** SFINCS is forced at a water-level boundary that follows the coastline. The tile's land–sea mask is resampled to the 30 m subgrid. A 120 m cell counts as ocean if at least half of its 16 subgrid pixels are ocean; otherwise it takes the most frequent other class. Coastline cells are ocean cells next to a land, lake or river cell (8-neighbourhood) that belong to an ocean body reaching the edge of the domain. This is the same definition as the bathtub coastline. The boundary cells are the open-sea cells three cells (chessboard distance) seaward of the nearest coastline cell. That is 360 m along the grid axes and up to about 510 m diagonally. Where this band meets the domain edge, its edge cells are boundary cells too, so the band does not end in a closed wall. The sea between the boundary and the coast is modelled; the sea beyond it is inactive. Enclosed ocean bodies that do not reach the domain edge (e.g. lagoons the grid does not resolve) stay active but are not forced, as in the bathtub variants.

**Forcing.** The forcing is the 100-year storm tide at present-day sea level. The peak level of boundary cell $b$ is the level of the nearest coastline cell $c^*(b)$ on the native-resolution tile mask, $\eta_b = \eta_{c^*(b)}$, where

$$\eta_c = \frac{\sum_{i \in N(c)} d_{ci}^{-p}\,\eta_i}{\sum_{i \in N(c)} d_{ci}^{-p}}$$

and
- $N(c)$ is the set of the $k = 5$ points with storm-tide levels (stations and coastline nodes, Section 2.2) nearest to $c$ within the same 8-connected ocean body of the tile mask. If that body contains no such points, all points are used;
- $d_{ci}$ is the great-circle distance between cell $c$ and point $i$;
- $\eta_i$ is the 100-year storm-tide level at point $i$, and $p = 3$.

The bathtub variants are seeded with the same rule, so both models share the same peak forcing.

Each hydrograph station's 100-year storm-tide hydrograph $h_j(t)$ is first shifted so that its peak is at zero, $s_j(t) = h_j(t) - \max_{t'} h_j(t')$. The shifted shapes are then blended and shifted to the peak level:

$$S_b(t) = \sum_{j \in M(b)} w_{bj}\, s_j(t), \qquad w_{bj} = \frac{d_{bj}^{-p}}{\sum_{j' \in M(b)} d_{bj'}^{-p}}, \qquad \zeta_b(t) = \eta_b + S_b(t) - \max_{t'} S_b(t')$$

Here $M(b)$ is the set of stations among the five nearest to $b$ that lie within 55 km (the nearest station alone if none does), and $p = 3$. The last term is needed because stations peaking at slightly different times blend into a shape whose maximum is below zero.

SFINCS does not take a series for every boundary cell. It interpolates between forcing points: cell $b$ receives $\hat\zeta_b(t) = \big(d_{b2}\,\zeta_1(t) + d_{b1}\,\zeta_2(t)\big)/(d_{b1} + d_{b2})$ from its two nearest forcing points 1 and 2, at distances $d_{b1}$ and $d_{b2}$. We start with one forcing point per block of 4 × 4 boundary cells. We then add as forcing points all cells where $\max_t |\hat\zeta_b(t) - \zeta_b(t)| > 0.05$ m, and repeat until no cell exceeds 0.05 m.

Every ocean cell in the model domain, including lagoons not resolved as open sea at 120 m, starts at the local mean sea level; land, lakes and rivers start dry. Each boundary series follows the whole 144 h of its hydrograph, centred on the peak; over the first 12 h it is blended in from the local mean sea level with a weight rising from 0 to 1 as a half-cosine, so the simulation starts at rest and joins the hydrograph smoothly without exceeding it. No wind, precipitation, river discharge or atmospheric pressure is applied. The maximum water level over the whole simulation is downscaled onto the 30 m subgrid, and pixels with less than 0.05 m depth are counted as dry.

---

## Open questions (not part of the text)

- Width-adaptive window (proposed, not implemented): $r(\mathbf{x}) = t(\mathbf{x})/2 + \delta$, with $t$ the local water-body width (local thickness) and $\delta$ a 1–2 pixel margin. This raises narrow channels to bank level and lowers wide ones; it does not remove sills along the channel. Decide after the 0 m question above.
- Narrow channels on the 120 m grid: a channel passes a cell face only if it has pixels in both half-cells next to that face (hydromt-sfincs `subgrid_q_table`); diagonal channels through cell corners can be cut off.
