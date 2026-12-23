"""WRI geogunit ids and FLOPROS design return periods for the GFM exposure pipeline."""

import hydromt
import numpy as np
import pandas as pd
import xarray as xr

# Geogunit raster nodata sentinel (in addition to NaN from CF decoding).
_GEOGUNIT_NODATA_VALUES = (-9999.0,)

# Sentinel for cells with no resolvable WRI geogunit; always < 0, so callers
# can test validity with `geo_ids >= 0`.
GEOGUNIT_INVALID = -1


def snap_return_period(standard_rp: float, return_periods: list[int]) -> int:
    """Return the smallest modelled RP at or above `standard_rp` (years), else the largest modelled RP."""
    above = [rp for rp in sorted(return_periods) if rp >= standard_rp]
    return int(above[0]) if above else int(max(return_periods))


def design_return_periods(flopros: pd.DataFrame, return_periods: list[int], default_rp: float) -> dict[int, int]:
    """Return each geogunit's design RP: its FLOPROS standard snapped up to a modelled RP.

    `flopros` is indexed by geogunit id; the coastal standard is used, else the riverine one, else
    `default_rp` (years).
    """
    standard = flopros["Coastal"].fillna(flopros["Riverine"]).fillna(default_rp)
    return {int(gid): snap_return_period(float(rp), return_periods) for gid, rp in standard.items()}


def load_geogunit_ids(
    data_catalog: hydromt.DataCatalog,
    geogunit_source: str,
    reference: xr.DataArray,
) -> np.ndarray:
    """Nearest-neighbour reproject WRI geogunit IDs (categorical) onto `reference`.

    `geogunit_source` must expose a "Geogunits" variable. Returns int32; unresolvable
    cells are `GEOGUNIT_INVALID` (-1).
    """
    bbox = list(reference.raster.bounds)
    da_geo = data_catalog.get_rasterdataset(geogunit_source, bbox=bbox, variables=["Geogunits"])
    da_geo_repr = da_geo.raster.reproject_like(reference, method="nearest")
    geo_ids = da_geo_repr.values.squeeze().astype("float64")

    valid = np.isfinite(geo_ids) & ~np.isin(geo_ids, _GEOGUNIT_NODATA_VALUES) & (geo_ids >= 0)
    out = np.full(geo_ids.shape, GEOGUNIT_INVALID, dtype="int32")
    out[valid] = geo_ids[valid].astype("int32")
    return out
