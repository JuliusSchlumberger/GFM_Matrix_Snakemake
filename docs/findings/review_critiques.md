# Reviewer critiques: SLR propagation, land-cover friction, event volume

**Outcome:** the static sea level spreads without attenuation (two-component SLR propagation);
land-cover friction stays, described as a land-cover-indexed attenuation rate; of the event-volume
corrections only the storm-volume cap (C) is in the code, off by default; the protection rule is
configurable. Permanent inundation enters the EAI at p = 1 and is reported on its own.

Scripts: `review_critiques/` (removed; in git at 7d9ba17, `calibration_experiments.py` at 804b11a).
Results, figures R1-R3 and the summary page: `<data_root>/investigations/review_critiques/`.

The experiments scored eikonal variants against the SFINCS RP100 calibration tiles on SFINCS's 30 m
subgrid (land and SFINCS-active cells, wet > 0.10 m). Friction factors below are effective factors
on 30 m cells; the config value `simulation.flooding.friction_scale_factor` is the per-metre rate,
effective / 30 (7.5 = 0.25).

## 1a. SLR propagation

`simulation.flooding.slr_propagation: two_component` (config.yml): the static level S = MDT + SLR
fingerprint spreads over coast-connected land below it without attenuation and acts as sea; only
the storm tide on top attenuates. On the Bangkok / Chao Phraya tiles this floods 1.8-2.7x the
attenuated area from +0.5 m SLR, and the same area at SLR 0. S is the local mean sea level, not
mean higher high water: the events carry the tide (storm tide = tide + surge), so land between the
two enters the EAI through the events, not as permanently flooded at p = 1.

## 1b. Transferability across return periods and SLR

Not run: SFINCS at +1 / +2 m SLR (a benchmark for 1a) and at RP10 / RP1000 on ~100 tiles (the RP100
COAST-HG shape shifted to each RP peak).

## 2. Land-cover friction

Kept and described as a land-cover-indexed attenuation rate (docs/methods_02_flood_depth.md §2.2;
config keys and file names unchanged). Land-cover and uniform attenuation agree within 0.005 pooled
CSI on 498 random tiles, with and without correction B.

## 3. Event volume

- A, weir cap (`event_volume.basin_volume_cap`; not in the code, in git at 804b11a): the volume
  entering each enclosed basin over its sill (broad-crested weir) caps the basin's fill. It changes
  nothing.
- B, duration correction (`event_volume.DurationCorrection`; not in the code, in git at b5e1d8f~1):
  where the first solve's water stands above the spill level for only T hours of the COAST-HG peak,
  the attenuation rate is multiplied by (t_ref / T)^alpha (alpha 1, t_ref 12 h, clipped to [1, 10])
  and the tile is solved again (~2x runtime). CSI is insensitive to t_ref between 6 and 24 h.
- C, storm-volume cap (`event_volume.VolumeCap`): kept; `simulation.flooding.volume_cap.enabled`
  is false in config.yml.

## Friction factor with B

498 random RP100 tiles: pooled CSI 0.763 (bias 1.08) at 7.5 and 0.757 (bias 0.98) at 9.0; the bias
crosses 1 near 8.7. Without B the optimum is 12.0 (CSI 0.742). Results in
`<data_root>/investigations/review_critiques/calibration/representative/`, figures R1/R2.

## Straight-line baseline

Level = nearest seed level - rate x Euclidean distance, no solver (`calibration_experiments.py
--stage distance`). Best pooled CSI 0.713 coast-connected (0.10 m/km) and 0.668 without
connectivity, against 0.739 for the uniform eikonal and 0.763 for the eikonal with B. The median
tile is within 0.006 CSI; 3-4 % of the tiles are worse by more than 0.2 (sills, basins, ridges).
Figure R3.

## Protection rule

`protection.rule: flood_fraction | water_level` (default water_level); `protection.minimum_rp`
(2) applies to the water-level rule only. Under both rules a failed
defence exposes the whole flooded share. The flood-fraction rule never exposes a cell its design event
floods completely (Bangkok: 33 % of the population in the design floodplain), so the water-level rule
is the default; its full breach at the smallest exceedance is TODO #65.

## Permanent inundation

The exceedance curve starts at p = 1 with the permanently inundated exposure, so that it enters
the EAI, and that exposure is a separate metric. Each tile writes its static flood per SLR
scenario (`TileScenarioRunner.run_static`: the static seeds of the two-component solve, nested
in every event's flood), merged and turned into a flood fraction like an event
(`compute_static_flood_fraction_chunk`). The EAI integrates from it at return period 1
(`exposure_analysis.STATIC_RETURN_PERIOD`, `eai_return_periods`); the separate metric is
`exposure_<label>_static.csv` (people per country and SLR scenario, under each base strategy).
