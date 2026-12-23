"""Read the RFA points and join them once to the production support, COAST-RP, datum terms and cyclones.

Writes into <study>/data:
- points.parquet: every RFA point (EGM2008 levels as published), flags (levels falling with RP,
  RP100 more than OUTLIER_M from the median of its same-setup-class neighbours), the EGM2008 - XGM2019e geoid offset,
  and its nearest production support point.
- support.parquet: the pipeline's scenario layout (product stations and coastline nodes north of
  60S): production storm tide (local MSL) and scenario levels (DEM datum, SLR_0), MDT terms, COAST-RP
  total/ETC/TC at stations, and the RFA median within MATCH_KM with its setup share and record type.
- stations_tc.parquet: IBTrACS basin and cyclones per year within TC_KM (1979-2024) per product station.

Usage:
    python studies/coastal_rfa/ingest.py
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "boundary_forcing"))
import rfa  # noqa: E402
import rfa_paths as sp  # noqa: E402
from regions import ar6_regions  # noqa: E402
from storm_tide_product import station_basins  # noqa: E402

log = logging.getLogger(__name__)
PRODUCT_RPS = (2, 5, 10, 25, 50, 100, 250, 500, 1000)
COAST_RP_RPS = (1, 2, 5, 10, 25, 50, 100, 250, 500, 1000)
MATCH_KM = 2.0  # half the coastline-node spacing; the RFA points lie ~1 km apart
OUTLIER_KM = 5.0
OUTLIER_M = 1.0
OUTLIER_NEIGHBOURS = 10
TC_KM = 300.0  # the product's cyclone mask radius (storm_tide_product.TC_MASK_KM)
TC_MIN_WIND_KT = 34.0
TC_YEARS = (1979, 2024)


def rp_col(prefix: str, rp: int) -> str:
    return f"{prefix}_rp{rp}_m"


def sample_raster(path: Path, lon, lat) -> np.ndarray:
    """Nearest-cell value of a global single-band raster at each point."""
    with rasterio.open(path) as src:
        band = src.read(1)
        rows, cols = rasterio.transform.rowcol(src.transform, np.asarray(lon), np.asarray(lat))
    rows = np.clip(np.asarray(rows), 0, band.shape[0] - 1)
    cols = np.clip(np.asarray(cols), 0, band.shape[1] - 1)
    return band[rows, cols].astype(np.float64)


def read_rfa() -> pd.DataFrame:
    with xr.open_dataset(sp.rfa_path()) as ds:
        if tuple(int(r) for r in ds.return_period.values) != rfa.RFA_RPS:
            raise ValueError(f"{sp.rfa_path()}: return periods {ds.return_period.values}, expected {rfa.RFA_RPS}")
        levels = ds.local_ewl.values.astype(np.float64)
        out = pd.DataFrame({"bc_point": ds.bc_point.values, "lon": ds.lon.values, "lat": ds.lat.values,
                            "setup": ds.setup_classification.values.astype(np.int8),
                            "record_type": ds.record_type.values.astype(str), "region_tile": ds.tile_name.values.astype(str)})
    for k, rp in enumerate(rfa.RFA_RPS):
        out[rp_col("rfa", rp)] = levels[:, k]
    return out


def flag_points(points: pd.DataFrame) -> pd.DataFrame:
    levels = points[[rp_col("rfa", rp) for rp in rfa.RFA_RPS]].to_numpy()
    points["decreasing"] = rfa.decreasing_rows(levels)
    tree = rfa.ball_tree(points.lon, points.lat)
    dist, idx = tree.query(rfa.query_radians(points.lon, points.lat), k=OUTLIER_NEIGHBOURS + 1)
    rp100 = points[rp_col("rfa", 100)].to_numpy()
    setup = points.setup.to_numpy()
    # Setup-class switches step by metres on exposed coasts; they are compared in smoothness.py.
    same = (dist[:, 1:] * rfa.EARTH_RADIUS_KM <= OUTLIER_KM) & (setup[idx[:, 1:]] == setup[:, None])
    others = np.where(same, rp100[idx[:, 1:]], np.nan)
    points["neighbour_median_rp100_m"] = np.nanmedian(others, axis=1)
    points["outlier"] = np.abs(rp100 - points.neighbour_median_rp100_m) > OUTLIER_M
    points["geoid_offset_m"] = sample_raster(sp.geoid_offset_path(), points.lon, points.lat)
    return points


def station_key(ds: xr.Dataset) -> pd.Index:
    """station_id + coordinates: COAST-RP repeats a few ids (currents_*) at different places."""
    return pd.Index([f"{s}@{x:.5f},{y:.5f}" for s, x, y in zip(ds.station_id.values.astype(str),
                                                             ds.station_x_coordinate.values, ds.station_y_coordinate.values)])


def read_support() -> pd.DataFrame:
    """Scenario-layout support with production storm tide, DEM-datum levels and MDT terms."""
    with xr.open_dataset(sp.mdt_stations_path()) as ds:
        support = pd.DataFrame({"station_id": ds.station_id.values.astype(str), "lon": ds.station_x_coordinate.values,
                                "lat": ds.station_y_coordinate.values, "mdt_m": ds.MDT.values,
                                "baseline_offset_m": ds.SLR_baseline_offset.values,
                                "mdt_convention_shift_m": ds.MDT_convention_shift.values})
        support["key"] = station_key(ds)
    for rp in PRODUCT_RPS:
        path, var = sp.scenario_path(rp)
        with xr.open_dataset(path) as ds:
            if not np.allclose(ds.station_x_coordinate.values, support.lon) or not np.allclose(
                    ds.station_y_coordinate.values, support.lat):
                raise ValueError(f"{path}: station order differs from {sp.mdt_stations_path()}")
            support[rp_col("prod_dem", rp)] = ds[var].values
    with xr.open_dataset(sp.production_levels_path()) as ds:
        prod = pd.DataFrame({rp_col("prod", rp): ds[f"storm_tide_rp_{rp:04d}"].values for rp in PRODUCT_RPS},
                            index=station_key(ds))
        prod["level_source"] = ds.level_source.values.astype(str) if "level_source" in ds else "product"
        for flag in ("flag_tc_coast", "flag_tail_uncertain", "flag_fallback_r"):
            prod[flag] = ds[flag].values
    if prod.index.duplicated().any() or support.key.duplicated().any():
        raise ValueError("station keys are not unique")
    missing = ~support.key.isin(prod.index)
    if missing.any():
        raise ValueError(f"{missing.sum()} scenario stations missing from {sp.production_levels_path()}")
    support = support.join(prod, on="key")
    support["is_node"] = support.station_id.str.startswith("node_")
    for part, path in sp.coast_rp_paths().items():
        with xr.open_dataset(path) as ds:
            crp = pd.DataFrame({rp_col(f"coastrp_{part}", rp): ds[f"storm_tide_rp_{rp:04d}"].values for rp in COAST_RP_RPS},
                               index=station_key(ds))
        support = support.join(crp, on="key")
    support["geoid_offset_m"] = sample_raster(sp.geoid_offset_path(), support.lon, support.lat)
    return support


def match_rfa(support: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    ok = ~points.outlier.to_numpy()
    pts = points[ok]
    tree = rfa.ball_tree(pts.lon, pts.lat)
    cols = [rp_col("rfa", rp) for rp in rfa.RFA_RPS]
    values = np.column_stack([pts[cols].to_numpy(), pts.setup.to_numpy(), (pts.record_type == "gesla").to_numpy(),
                              (pts.record_type == "gtsm").to_numpy(), pts.geoid_offset_m.to_numpy()])
    med, count = rfa.match_within(tree, values.astype(np.float64), support.lon, support.lat, MATCH_KM)
    support[cols] = med[:, : len(cols)]
    support["rfa_setup_share"] = med[:, len(cols)]
    support["rfa_record_type"] = np.select([med[:, len(cols) + 1] > 0.5, med[:, len(cols) + 2] > 0.5, count > 0],
                                           ["gesla", "gtsm", "non_r"], default="")
    support["rfa_n"] = count
    _, support["rfa_nearest_km"] = rfa.nearest(tree, support.lon, support.lat)
    full = rfa.ball_tree(support.lon, support.lat)
    points["support_index"], points["support_km"] = rfa.nearest(full, points.lon, points.lat)
    return support


def stations_tc(support: pd.DataFrame) -> pd.DataFrame:
    st = support[~support.is_node].reset_index(names="support_index")
    tracks = pd.read_csv(sp.ibtracs_path(), usecols=["SID", "SEASON", "LAT", "LON", "WMO_WIND", "USA_WIND"],
                         skiprows=[1], na_values=[" "], low_memory=False)
    wind = tracks[["WMO_WIND", "USA_WIND"]].apply(pd.to_numeric, errors="coerce").max(axis=1)
    season = pd.to_numeric(tracks.SEASON, errors="coerce")
    tracks = tracks[(wind >= TC_MIN_WIND_KT) & season.between(*TC_YEARS)]
    tree = rfa.ball_tree(tracks.LON.to_numpy(float), tracks.LAT.to_numpy(float))
    near = tree.query_radius(rfa.query_radians(st.lon, st.lat), r=TC_KM / rfa.EARTH_RADIUS_KM)
    sid = tracks.SID.to_numpy()
    n_years = TC_YEARS[1] - TC_YEARS[0] + 1
    st["tc_per_year"] = [len(np.unique(sid[n])) / n_years if len(n) else 0.0 for n in near]
    st["basin"] = station_basins(st[["lon", "lat"]].to_numpy(), sp.ibtracs_path())
    regions = ar6_regions(st.lon.to_numpy(), st.lat.to_numpy())
    st[["region", "continent"]] = regions[["region", "continent"]].to_numpy()
    return st[["support_index", "station_id", "tc_per_year", "basin", "region", "continent"]]


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = sp.data_dir()
    out.mkdir(parents=True, exist_ok=True)
    log.info("production build: %s", sp.production_stamp())
    points = flag_points(read_rfa())
    log.info("%d RFA points; %d with levels falling with RP; %d RP100 outliers", len(points), points.decreasing.sum(),
             points.outlier.sum())
    support = match_rfa(read_support(), points)
    log.info("%d support points, %d with an RFA point within %.0f km", len(support), (support.rfa_n > 0).sum(), MATCH_KM)
    points.to_parquet(out / "points.parquet")
    support.to_parquet(out / "support.parquet")
    stations_tc(support).to_parquet(out / "stations_tc.parquet")
    (out / "production_build.txt").write_text(sp.production_stamp() + "\n", encoding="utf-8")
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
