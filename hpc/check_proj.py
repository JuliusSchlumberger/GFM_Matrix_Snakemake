"""Fail unless GDAL (rasterio) and pyproj both apply the datum shift WGS84 -> British National Grid.

Run in a job's environment (hpc/plans/full_rerun.yml, check_proj). A PROJ that cannot read its
database fails on the EPSG lookup, or transforms without the OSGB36 datum shift (~115 m off here).
"""

import sys

from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.warp import transform

LONLAT = (-1.25, 51.75)
# EPSG:27700 easting, northing of LONLAT through the OSGB36 Helmert shift (EPSG:1314); the OSTN15
# grid, where installed, moves it by about 1 m.
EXPECTED_EN = (451872.1, 205966.5)
MAX_ERROR_M = 10.0


def main() -> None:
    (x_gdal,), (y_gdal,) = transform(CRS.from_epsg(4326), CRS.from_epsg(27700), [LONLAT[0]], [LONLAT[1]])
    x_proj, y_proj = Transformer.from_crs(4326, 27700, always_xy=True).transform(*LONLAT)
    errors = {name: ((x - EXPECTED_EN[0]) ** 2 + (y - EXPECTED_EN[1]) ** 2) ** 0.5
              for name, x, y in (("GDAL", x_gdal, y_gdal), ("pyproj", x_proj, y_proj))}
    bad = {name: error for name, error in errors.items() if error > MAX_ERROR_M}
    if bad:
        sys.exit(f"EPSG:4326 -> EPSG:27700 off by {bad} m: PROJ cannot use its database "
                 "(set PROJ_DATA to the env's share/proj)")
    print("PROJ ok: " + ", ".join(f"{name} within {error:.2f} m" for name, error in errors.items()))


if __name__ == "__main__":
    main()
