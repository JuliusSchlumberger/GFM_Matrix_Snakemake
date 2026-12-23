"""Summarise the hourly ERA5 significant wave height per wave cell into a wave-climate index.

Per cell of <era5_waves_dir>/cells: mean annual maximum Hs and the 99th percentile of hourly Hs,
1979-2024 (the GTSM-ERA5 record of the comparison). Writes <study>/data/wave_climate.parquet.

Usage:
    python studies/coastal_rfa/wave_climate.py [--workers 8]
"""

import argparse
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfa_paths as sp  # noqa: E402

log = logging.getLogger(__name__)
START, END = "1979-01-01", "2024-12-31T23:00"
MIN_YEAR_COVERAGE = 0.8


def cell_summary(path: Path) -> dict:
    with xr.open_dataset(path) as ds:
        hs = ds["swh"].sel(valid_time=slice(START, END)).load()
        lon, lat = float(ds.longitude), float(ds.latitude)
    s = hs.to_series().dropna()
    if s.empty:
        return {"cell_id": path.stem, "lon": lon, "lat": lat, "hs_am_mean_m": np.nan, "hs_p99_m": np.nan, "n_years": 0}
    years = s.groupby(s.index.year)
    full = years.size() >= MIN_YEAR_COVERAGE * 365 * 24
    am = years.max()[full]
    return {"cell_id": path.stem, "lon": (lon + 180.0) % 360.0 - 180.0, "lat": lat,
            "hs_am_mean_m": float(am.mean()) if len(am) else np.nan, "hs_p99_m": float(s.quantile(0.99)),
            "n_years": int(full.sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    files = sorted((sp.era5_waves_dir() / "cells").glob("*.nc"))
    if not files:
        sys.exit(f"no wave cells under {sp.era5_waves_dir() / 'cells'}")
    log.info("%d wave cells", len(files))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(cell_summary, files, chunksize=16))
    out = sp.data_dir() / "wave_climate.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out)
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
