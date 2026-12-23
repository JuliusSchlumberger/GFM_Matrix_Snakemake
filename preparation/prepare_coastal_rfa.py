"""Build the coastal_rfa storm-tide source: RFA v2 levels and hydrographs in the storm-tide product's layout.

Entry: `run` (`run_hydrographs` with --hydrographs-only), via `run_preparation.py storm_tide_product` with
boundary_conditions.storm_tide_source coastal_rfa. Reads a complete storm_tide_product build (stations, coastline nodes, tides, surge records)
and the MDT station file the boundary_conditions step wrote for that layout; writes only to
boundary_conditions.coastal_rfa.product_dir.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import rasterio
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import coastal_rfa as cr  # noqa: E402
from boundaries import PRODUCT_HYDROGRAPHS_FILENAME, PRODUCT_LEVELS_FILENAME  # noqa: E402
from config_utils import catalog_source_path  # noqa: E402
from local_msl import MDT_STATIONS_FILENAME  # noqa: E402
from prepare_storm_tide_product import rebuild_hydrographs  # noqa: E402

logger = logging.getLogger(__name__)
RFA_SOURCE = "coastal_rfa_v2"


def sample_raster(path: Path, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Nearest-cell value of a single-band lon/lat raster at each point."""
    with rasterio.open(path) as src:
        band = src.read(1).astype(np.float64)
        rows, cols = rasterio.transform.rowcol(src.transform, lon, lat)
    rows = np.clip(np.asarray(rows), 0, band.shape[0] - 1)
    cols = np.clip(np.asarray(cols), 0, band.shape[1] - 1)
    return band[rows, cols]


def mdt_terms(mdt_path: Path, lon: np.ndarray, lat: np.ndarray, min_lat: float) -> tuple[np.ndarray, np.ndarray]:
    """MDT (as released) and 2020 offset per product point; NaN at or south of min_lat (no scenario level).

    The station file holds the product's points north of min_lat in order (preprocess_coastrp).
    """
    north = lat > min_lat
    with xr.open_dataset(mdt_path) as ds:
        x, y = ds.station_x_coordinate.values, ds.station_y_coordinate.values
        if len(x) != north.sum() or not (np.allclose(x, lon[north]) and np.allclose(y, lat[north])):
            raise ValueError(f"{mdt_path} holds other points than the storm-tide product: run "
                             "`run_preparation.py boundary_conditions` with storm_tide_source gfm_product first")
        mdt, offset = np.full(len(lon), np.nan), np.full(len(lon), np.nan)
        mdt[north], offset[north] = ds["MDT"].values, ds["SLR_baseline_offset"].values
    return mdt, offset


def write_levels(product_levels: Path, dest: Path, levels: np.ndarray, source: np.ndarray, attrs: dict) -> None:
    """Write `levels` (points, RFA_RPS; local MSL) in the product file's layout."""
    with xr.open_dataset(product_levels) as prod:
        coords = {k: ("stations", prod[k].values) for k in ("station_id", "station_x_coordinate", "station_y_coordinate")}
    data = {f"storm_tide_rp_{rp:04d}": ("stations", levels[:, j],
                                        {"units": "m", "long_name": f"storm tide, return period {rp} y",
                                         "vertical_reference": "local mean sea level"})
            for j, rp in enumerate(cr.RFA_RPS)}
    data["level_source"] = ("stations", source.astype(str))
    ds = xr.Dataset(data, coords=coords, attrs={**attrs, "return_periods_y": list(cr.RFA_RPS)})
    tmp = dest.with_suffix(".nc.part")
    ds.to_netcdf(tmp)
    tmp.replace(dest)


def _product_points(config: dict) -> tuple[Path, np.ndarray, np.ndarray, int]:
    """Return the gfm product's levels file, point coordinates and number of stations (the nodes follow)."""
    product_dir = Path(config["boundary_conditions"]["storm_tide_product_dir"])
    product_levels = product_dir / PRODUCT_LEVELS_FILENAME
    station_table, node_table = product_dir / "levels.parquet", product_dir / "node_levels.parquet"
    missing = [str(p) for p in (product_levels, station_table, node_table) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"the coastal_rfa source needs a complete storm_tide_product build; missing: {missing}")
    with xr.open_dataset(product_levels) as ds:
        lon = ds.station_x_coordinate.values.astype(np.float64)
        lat = ds.station_y_coordinate.values.astype(np.float64)
    n_stations, n_nodes = (pq.ParquetFile(path).metadata.num_rows for path in (station_table, node_table))
    if n_stations + n_nodes != len(lon):
        raise ValueError(f"{product_levels} has {len(lon)} points, its tables {n_stations} stations + {n_nodes} nodes")
    return product_levels, lon, lat, n_stations


def _out_dir(config: dict) -> Path:
    bc = config["boundary_conditions"]
    out_dir = Path(bc["coastal_rfa"]["product_dir"])
    if out_dir.resolve() == Path(bc["storm_tide_product_dir"]).resolve():
        raise ValueError("boundary_conditions.coastal_rfa.product_dir must differ from storm_tide_product_dir")
    return out_dir


def run(config: dict) -> None:
    """Write the RFA v2 level file and hydrographs (product layout) to coastal_rfa.product_dir.

    Deletes both files before anything else and writes the levels last, so both in place means a
    finished build (`gfm_hpc.py product --skip-existing` relies on it).
    """
    bc = config["boundary_conditions"]
    rcfg = bc["coastal_rfa"]
    out_dir = _out_dir(config)
    for name in (PRODUCT_LEVELS_FILENAME, PRODUCT_HYDROGRAPHS_FILENAME):
        (out_dir / name).unlink(missing_ok=True)
    product_levels, lon, lat, n_stations = _product_points(config)

    rfa_path = catalog_source_path(config, RFA_SOURCE)
    points, rfa_levels = cr.read_rfa(rfa_path)
    egm2008, source, counts = cr.support_levels(
        points, rfa_levels, lon, lat, sigma_km=float(rcfg["smoothing_sigma_km"]), coast_km=float(rcfg["coast_km"]),
        fallback_km=float(rcfg["fallback_km"]), donor_km=float(rcfg["tail_donor_km"]),
        outlier_km=float(rcfg["outlier_km"]), outlier_m=float(rcfg["outlier_m"]),
        outlier_neighbours=int(rcfg["outlier_neighbours"]))
    logger.info("RFA v2: %s", counts)

    geoid = sample_raster(Path(config["vertical_datum_correction"]["offset_raster_path"]), lon, lat)
    mdt, offset = mdt_terms(Path(bc["station_inputs_dir"]) / MDT_STATIONS_FILENAME, lon, lat,
                            float(bc["coastrp_min_lat"]))
    levels = cr.local_msl_levels(egm2008, geoid, mdt, offset)
    source = np.where(np.isfinite(levels).any(axis=1), source, "none")
    absent = [rp for rp in bc["return_periods"] if int(rp) not in cr.RFA_RPS]
    if absent:
        logger.warning("RFA v2 has no RP %s (boundary_conditions.return_periods): the scenario build will refuse them",
                       absent)

    out_dir.mkdir(parents=True, exist_ok=True)
    rebuild_hydrographs(config, dest=out_dir, station_levels=levels[:n_stations], node_levels=levels[n_stations:],
                        rps=cr.RFA_RPS)
    attrs = {"title": "Global coastal RFA v2 storm-tide return levels on the GFM storm-tide product's points",
             "source": f"{rfa_path} (Collings et al., 2026, Coastal Engineering 208, 105007); src/coastal_rfa.py",
             "storm_tide_product": str(product_levels),
             **{f"setting_{k}": str(v) for k, v in rcfg.items() if k != "product_dir"},
             **{f"count_{k}": v for k, v in counts.items()}}
    write_levels(product_levels, out_dir / PRODUCT_LEVELS_FILENAME, levels, source, attrs)
    logger.info("coastal_rfa source written to %s: %d of %d points with a level", out_dir,
                int((source != "none").sum()), len(source))


def run_hydrographs(config: dict) -> None:
    """Rebuild the coastal_rfa hydrographs on its current level file; the levels stay."""
    out_dir = _out_dir(config)
    _, lon, _, n_stations = _product_points(config)
    levels_path = out_dir / PRODUCT_LEVELS_FILENAME
    if not levels_path.exists():
        raise FileNotFoundError(f"{levels_path} is missing: run the storm_tide_product step without --hydrographs-only")
    with xr.open_dataset(levels_path) as ds:
        if ds.sizes["stations"] != len(lon) or not np.allclose(ds.station_x_coordinate.values, lon):
            raise ValueError(f"{levels_path} holds other points than the storm-tide product: run the full step")
        missing = [rp for rp in cr.RFA_RPS if f"storm_tide_rp_{rp:04d}" not in ds]
        if missing:
            raise ValueError(f"{levels_path} has no RP {missing}: run the full step")
        levels = np.column_stack([ds[f"storm_tide_rp_{rp:04d}"].values for rp in cr.RFA_RPS])
    rebuild_hydrographs(config, dest=out_dir, station_levels=levels[:n_stations], node_levels=levels[n_stations:],
                        rps=cr.RFA_RPS)
    logger.info("coastal_rfa hydrographs rebuilt in %s on %s", out_dir, levels_path)


if __name__ == "__main__":
    sys.exit("prepare_coastal_rfa.py is not a standalone entry point: run "
             "`run_preparation.py storm_tide_product` with boundary_conditions.storm_tide_source coastal_rfa")
