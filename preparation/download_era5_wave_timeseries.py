"""Download hourly ERA5 wave time series (Hs, mean wave direction) at the COAST-RP stations.

Dataset reanalysis-era5-single-levels-timeseries returns one point per request, from the grid point
nearest the requested location, land cells included. Waves are on a 0.5 deg grid that is masked over
land, so each station is first snapped to its nearest grid cell with wave data (one hour of the
gridded dataset gives the mask), and every distinct cell is requested once, at its exact grid
coordinates. Writes into --out-dir: wave_mask.nc, station_cells.csv (station, cell, snap distance)
and cells/<cell_id>.nc. Resumable: a cell whose file exists is skipped. A failed cell is logged and
the run exits non-zero at the end, listing them.

Needs CDS API credentials (~/.cdsapirc, https://cds.climate.copernicus.eu/how-to-api).

Usage:
    python preparation/download_era5_wave_timeseries.py --out-dir <data_root>/inputs/ERA5_waves \\
        [--start 1950-01-01] [--end 2024-12-31] [--workers 4] [--max-snap-km 100]
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import zipfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import cdsapi
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.neighbors import BallTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config_utils import catalog_source_path, load_config  # noqa: E402

TIMESERIES_DATASET = "reanalysis-era5-single-levels-timeseries"
GRIDDED_DATASET = "reanalysis-era5-single-levels"
WAVE_VARIABLES = ["significant_height_of_combined_wind_waves_and_swell", "mean_wave_direction"]
MASK_HOUR = {"year": ["2020"], "month": ["01"], "day": ["01"], "time": ["00:00"]}
WAVE_GRID_DEG = 0.5
EARTH_RADIUS_KM = 6371.0
CONFIG = Path(__file__).resolve().parent.parent / "snakemake_workflow" / "config" / "config.yml"

logger = logging.getLogger(__name__)


def _unpack(path: Path) -> None:
    """Replace a zip download by the single NetCDF inside it."""
    if not zipfile.is_zipfile(path):
        return
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".nc")]
        if len(names) != 1:
            raise ValueError(f"{path}: expected one NetCDF in the archive, found {names}")
        data = z.read(names[0])
    path.write_bytes(data)


def wave_cells(mask_path: Path) -> pd.DataFrame:
    """Return the grid cells with wave data (lon -180..180, lat) from one hour of gridded Hs."""
    with xr.open_dataset(mask_path) as ds:
        hs = ds["swh"].squeeze(drop=True)
        lat_name = next(d for d in hs.dims if "lat" in d)
        lon_name = next(d for d in hs.dims if "lon" in d)
        hs = hs.transpose(lat_name, lon_name)
        lat, lon = np.meshgrid(hs[lat_name].values, hs[lon_name].values, indexing="ij")
        ok = np.isfinite(hs.values)
    lon = ((lon + 180.0) % 360.0) - 180.0
    return pd.DataFrame({"lon": lon[ok], "lat": lat[ok]})


def snap_stations(stations: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    """Assign each station its nearest wave cell (great circle); cell_id is lat/lon in hundredths of a degree."""
    tree = BallTree(np.radians(cells[["lat", "lon"]].to_numpy()), metric="haversine")
    dist, idx = tree.query(np.radians(stations[["lat", "lon"]].to_numpy()), k=1)
    cell = cells.iloc[idx[:, 0]].reset_index(drop=True)
    out = stations.reset_index(drop=True).assign(cell_lon=cell.lon, cell_lat=cell.lat,
                                                 snap_km=dist[:, 0] * EARTH_RADIUS_KM)
    out["cell_id"] = [f"lat{round(a * 100):+06d}_lon{round(o * 100):+06d}" for a, o in zip(out.cell_lat, out.cell_lon)]
    return out


def _download_cell(client: cdsapi.Client, cell: pd.Series, dates: str, dest: Path) -> None:
    tmp = dest.with_suffix(".part")
    request = {"variable": WAVE_VARIABLES,
               "location": {"longitude": float(cell.cell_lon), "latitude": float(cell.cell_lat)},
               "date": [dates], "data_format": "netcdf"}
    client.retrieve(TIMESERIES_DATASET, request).download(str(tmp))
    _unpack(tmp)
    with xr.open_dataset(tmp) as ds:
        if "swh" not in ds:
            raise ValueError(f"{cell.cell_id}: no swh in the download (variables {list(ds.data_vars)})")
    tmp.replace(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--start", default="1950-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--workers", type=int, default=4, help="concurrent CDS requests")
    parser.add_argument("--max-snap-km", type=float, default=100.0,
                        help="stations farther than this from any wave cell get none")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout,
                        force=True)

    out = Path(args.out_dir)
    (out / "cells").mkdir(parents=True, exist_ok=True)
    # quiet / progress: no request-state messages or download bars between the per-cell progress lines
    client = cdsapi.Client(quiet=True, progress=False)

    mask_path = out / "wave_mask.nc"
    if not mask_path.exists():
        logger.info("Downloading one hour of gridded Hs for the wave mask")
        tmp = mask_path.with_suffix(".part")
        client.retrieve(GRIDDED_DATASET, {"product_type": ["reanalysis"], "variable": [WAVE_VARIABLES[0]],
                                          **MASK_HOUR, "data_format": "netcdf",
                                          "download_format": "unarchived"}).download(str(tmp))
        _unpack(tmp)
        tmp.replace(mask_path)
    cells = wave_cells(mask_path)
    spacing = np.diff(np.unique(cells.lat)).min()
    if not np.isclose(spacing, WAVE_GRID_DEG):
        raise ValueError(f"{mask_path}: wave grid spacing {spacing} deg, expected {WAVE_GRID_DEG}")

    cfg = load_config(args.config)
    with xr.open_dataset(catalog_source_path(cfg, "coast_rp")) as coast:
        stations = pd.DataFrame({"station_id": coast.station_id.values.astype(str),
                                 "lon": coast.station_x_coordinate.values.astype(float),
                                 "lat": coast.station_y_coordinate.values.astype(float)})
    snapped = snap_stations(stations, cells)
    snapped["has_cell"] = snapped.snap_km <= args.max_snap_km
    snapped.to_csv(out / "station_cells.csv", index=False)
    todo = snapped[snapped.has_cell].drop_duplicates("cell_id")
    todo = todo[[not (out / "cells" / f"{c}.nc").exists() for c in todo.cell_id]]
    logger.info("%d stations, %d without a wave cell within %g km, %d distinct cells, %d to download",
                len(snapped), int((~snapped.has_cell).sum()), args.max_snap_km,
                snapped[snapped.has_cell].cell_id.nunique(), len(todo))

    dates = f"{args.start}/{args.end}"
    failed = []
    t0 = time.monotonic()
    pool = ThreadPoolExecutor(max_workers=args.workers)
    futures = {pool.submit(_download_cell, client, cell, dates, out / "cells" / f"{cell.cell_id}.nc"): cell.cell_id
               for cell in todo.itertuples()}
    pending = set(futures)
    k = 0
    try:
        while pending:
            # a finite timeout keeps the main thread responsive to Ctrl+C on Windows
            done, pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
            for fut in done:
                k += 1
                try:
                    fut.result()
                except Exception as err:  # noqa: BLE001 - every cell is attempted; failures are listed at the end
                    failed.append(futures[fut])
                    logger.error("%s failed: %s", futures[fut], err)
                elapsed = time.monotonic() - t0
                eta_h = elapsed / k * (len(todo) - k) / 3600
                logger.info("%d / %d cells (%.1f %%), %d failed, %.1f h elapsed, ~%.1f h left", k, len(todo),
                            100 * k / len(todo), len(failed), elapsed / 3600, eta_h)
    except KeyboardInterrupt:
        pool.shutdown(wait=False, cancel_futures=True)
        logger.warning("Interrupted after %d cells; unfinished cells are retried on the next run", k)
        # in-flight requests cannot be cancelled and would block a normal exit; their .part files are discarded
        os._exit(130)
    pool.shutdown()
    if failed:
        raise SystemExit(f"{len(failed)} cells failed, re-run to retry: {', '.join(sorted(failed)[:20])}"
                         + (" ..." if len(failed) > 20 else ""))


if __name__ == "__main__":
    main()
