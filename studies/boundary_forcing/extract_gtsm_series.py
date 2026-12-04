"""Extract GTSM reanalysis series (surge residual hourly, tide 10-min) at the stations of --stations-csv.

Monthly files hold all ~43,000 stations in chunks of 8,000-22,000 stations, so a subset needs
every file read in full; contiguous station runs are read as one hyperslab (as GCFM_UUdev
workflow/src/gtsm.py). Stations: the GTSM indices in --stations-csv (column gtsm_index); the files
are read from config storm_tide_product.gtsm_dir.
Series are stored station-major as int16 mm (`load_series`), so one station reads contiguously:
10,000 stations x 19 y of 10-min tide is ~22 GB, which does not fit in memory as float32.

Writes <out-dir>/gtsm_<variable>/{series.npy, time.npy, stations.parquet}.

Usage:
    python studies/boundary_forcing/extract_gtsm_series.py --out-dir <study>/level_sources \
        --stations-csv <study>/level_sources/gtsm_stations.csv --variable surge
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from logs import configure_logging  # noqa: E402
from gtsm_series import FOLDERS, extract_series, station_series  # noqa: E402, F401 (re-exported)
from gtsm_series import load_series as _load_series  # noqa: E402
from study_paths import config_input  # noqa: E402


def load_series(out: Path, variable: str) -> tuple[pd.DataFrame, pd.DatetimeIndex, np.ndarray]:
    """Return the stations table, the time axis and the (station, time) int16 mm memmap."""
    return _load_series(out / f"gtsm_{variable}")


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--stations-csv", required=True)
    parser.add_argument("--variable", choices=list(FOLDERS), default="surge")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    out = Path(args.out_dir)
    stations = pd.read_csv(args.stations_csv)
    extract_series(config_input("storm_tide_product", "gtsm_dir"), stations.gtsm_index.to_numpy(),
                   out / f"gtsm_{args.variable}", args.workers, args.variable)


if __name__ == "__main__":
    main()
