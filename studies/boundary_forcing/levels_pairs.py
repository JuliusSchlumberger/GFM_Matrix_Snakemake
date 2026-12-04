"""Step 1: pair every GESLA site with its nearest GTSM, COAST-RP and COAST-HG station.

GTSM stations are all ~43,000 output points of the tide files; COAST-RP and COAST-HG each have
their own station rows (not aligned with each other). Distances are great-circle, in km. Inputs:
the GTSM tide file under config storm_tide_product.gtsm_dir, data-catalog entry coast_rp and
config boundary_conditions.coast_hg_path.

Writes <out-dir>/pairs.parquet and <out-dir>/gtsm_stations.csv (the GTSM indices to extract).

Usage:
    python studies/boundary_forcing/levels_pairs.py --out-dir <study>/level_sources \
        --gesla-sites <study>/inventory/gesla_sites.parquet
"""

import argparse
import sys
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from study_paths import catalog_path, config_input  # noqa: E402
from earth import EARTH_RADIUS_KM  # noqa: E402

GTSM_TIDE_FILE = Path("tidal_elevation") / "historical_tide_2000_01_v1.nc"  # in storm_tide_product.gtsm_dir


def station_lonlat(path: Path) -> np.ndarray:
    with netCDF4.Dataset(path) as ds:
        return np.column_stack([ds["station_x_coordinate"][:], ds["station_y_coordinate"][:]]).astype(float)


def nearest(src_lonlat: np.ndarray, query_lonlat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(src_lonlat).all(axis=1)
    idx = np.flatnonzero(ok)
    d, i = BallTree(np.radians(src_lonlat[ok][:, ::-1]), metric="haversine").query(np.radians(query_lonlat[:, ::-1]), k=1)
    return idx[i[:, 0]], d[:, 0] * EARTH_RADIUS_KM


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--gesla-sites", required=True)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sites = pd.read_parquet(args.gesla_sites).reset_index(drop=True)
    q = sites[["lon", "lat"]].to_numpy(dtype=float)
    pairs = sites[["file_name", "site_name", "country", "lon", "lat", "n_years", "datum_information"]].copy()
    inputs = (("gtsm", config_input("storm_tide_product", "gtsm_dir") / GTSM_TIDE_FILE),
              ("coast_rp", catalog_path("coast_rp")), ("coast_hg", config_input("boundary_conditions", "coast_hg_path")))
    for name, path in inputs:
        ll = station_lonlat(path)
        i, d = nearest(ll, q)
        pairs[f"{name}_index"], pairs[f"{name}_dist_km"] = i, d
        pairs[f"{name}_lon"], pairs[f"{name}_lat"] = ll[i, 0], ll[i, 1]
        print(f"{name}: {len(ll)} stations; distance to GESLA median {np.median(d):.1f} km, "
              f"p90 {np.quantile(d, 0.9):.1f} km, max {d.max():.1f} km")
    pairs.to_parquet(out / "pairs.parquet")
    pd.DataFrame({"gtsm_index": np.unique(pairs.gtsm_index)}).to_csv(out / "gtsm_stations.csv", index=False)
    print(f"{len(pairs)} GESLA sites, {pairs.gtsm_index.nunique()} distinct GTSM stations")


if __name__ == "__main__":
    main()
