# Vertical reference of the global levels and the geoid grids

**Outcome:** the global levels bring the MDT to DeltaDTM's frame: the MDT is converted from its own
level surface and tide system (`boundary_conditions.mdt_correction.convert_conventions: true`), and
the geoid offset is EGM2008 - XGM2019e (`inputs/ICGM/geoid_offset_egm2008_xgm2019e.tif`, rule
`compute_geoid_offset_raster`); the SFINCS runs read the same converted station levels
(`src/local_msl.msl_station_levels`). The hybrid bridges of
the local inputs (`odn_osgm15`, `navd88_geoid18`) still lead to GOCO06s' absolute geoid (TODO.md).

Script: `input_analysis/vertical_datum_check.py`, with a land check against ICESat-2 at 65 lowlands
worldwide (in git at 7d9ba17): `fetch`, then `run` (public data, about 2 h of downloads and 10 minutes;
outputs in `<data_root>/investigations/vertical_reference/`). Its mean sea surface, `mss_cnes_cls22`
(snakemake_workflow/config/data_catalog_gfm.yml:578), has no other reader.

## The MDT reads ~0.35 m too high in the DEM's datum

- At 104 gauges tied to GNSS (PSMSL ellipsoidal links, MSL 1993-2012 minus published EGM2008),
  CNES-CLS22 is +0.34 m too high [0.30, 0.37] and DTU22MDT +0.36 m (positive at 92 % of the gauges);
  the two MDTs agree (0.003 m). DeltaDTM sits in published EGM2008 (+0.11 m median against EA lidar
  on flat land, 54 England tiles).
- The T/P ellipsoid's potential (U0 = 62636858.57 m2/s2 against EGM2008's 62636856.0) explains
  0.262 m; the mean-tide / tide-free term (-0.07..+0.09 m by latitude) narrows the scatter; about
  0.08 m is left. The geoid the MDT's producer subtracted (MSS - MDT) is GOCO06s at the T/P
  ellipsoid's level surface, mean tide: rms 0.016 m, against 0.074 m for the next best of 15
  combinations. MDT - (MSS - EGM2008) over the open ocean is 0.2952 + 0.2647 P2 m (predicted
  0.294 + 0.258 P2).
- At 80,126 coastal points the offset is +0.325 m median as released and -0.013 m as used. Scatter by
  geoid offset: EGM2008 0.176 m, GOCO06s to degree 300 with EGM2008 above 0.252 m, GOCO06s alone
  0.351 m, XGM2019e 0.145 m (SE Asia 0.197 / 0.239 / 0.346 / 0.135 m). At the 104 gauges +0.344 m as
  released, +0.023 m as used. A crust (tide-free land) term makes the gauges worse and is left out.
  Land (DeltaDTM + EGM2008 - ICESat-2) is -0.04 m at 65 lowlands worldwide.
- Geoid-free check, land above mean sea level from the global pipeline minus lidar and gauge MSL:
  -0.34 m in England (54 tiles, p10-p90 -0.73..0.02), -0.31 m on grass and -0.05 m in built-up areas
  of SF Bay. At 113 US gauges against 3DEP lidar: -0.41 m with the EGM2008 - GOCO06s offset, -0.32 m
  without; scatter 0.29 / 0.24 m (bootstrap difference -0.11..+0.02), 0.32 m with the latitude
  corrected. England (54 tiles): -0.36 / -0.35 m, scatter 0.32 / 0.20 m. The EGM2008 - GOCO06s offset
  keeps the bias (0.339 m) and raises the gauge scatter from 0.13 to 0.29 m (0.27 m with the latitude
  corrected).
- Global re-solves with the MDT 0.34 m lower: SF Bay CSI 0.509 instead of 0.454, bias 1.90 instead
  of 2.17; England RP100 flooded area -8.6 % (24 tiles).

## GOCO06s absolute geoid grid

`vertical_datum.compute_single_geoid_grid` (src/vertical_datum.py:42), checked against the published
EGM2008 grid (PROJ `us_nga_egm08_25`):

1. It references the WGS84 normal potential (U0 = 62636851.7) instead of EGM2008's 62636856.0:
   +0.44 m everywhere.
2. The pyshtools grid is in geocentric latitude and is read as geodetic (up to 0.19 deg): scatter
   0.46 m, 0.22 m once converted.
3. Taylor order 2: -0.10 m at 60 deg, -0.24 m at the pole (order 3 returns NaN rows).

GOCO06s also stops at degree 300 and misses decimetres of local geoid. In an EGM2008 - GOCO06s
offset error 1 cancels and error 2 does not: > 0.1 m on 23 % and > 0.2 m on 5 % of the coast below
60 deg (max 0.58 m; Rotterdam 0.35 -> 0.20 m). The hybrid bridges carry all of it: SF Bay's
lidar is shifted -1.66 m instead of about -0.9 m. England and Wales local inputs (`native_datum:
native`) are unaffected; `rasters.check_vertical_datum` (src/rasters.py:961) refuses a DEM on the
GOCO06s bridge together with global levels.
