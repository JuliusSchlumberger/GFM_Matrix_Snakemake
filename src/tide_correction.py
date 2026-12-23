"""Gauge correction of the FES tide: GESLA/FES amplitude ratios spread to points within CORRECTION_KM.

Entry points: `gauge_table` (short harmonic fits of the GESLA sites and their ratio to FES),
`water_links` (which gauges a point reaches through water) and `correction_factors`. A point
takes only the gauges it reaches through water within CORRECTION_KM, so a gauge in the next fjord
or across a peninsula does not correct it. The tide amplitude is the sum of the TIDE_SPEEDS constituent amplitudes, so
semidiurnal and diurnal regimes are both measured; the factor scales every FES constant alike
(amplitude only, phases kept). Method and the radius test: input analysis, `open_guesses.py
tide_correction`; the water rule: `review_diagnostics.py tide_neighbours`.
"""

import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from shapely import STRtree, box, unary_union
from sklearn.neighbors import BallTree

import tide_prediction as tp
from along_water import along_water_distances, land_water_window, window_bounds
from config_utils import retry_transient_io
from process_pool import process_pool

from earth import EARTH_RADIUS_KM
from gesla import GOOD_QC, deduplicate, read_metadata

logger = logging.getLogger(__name__)

TIDE_SPEEDS = {"m2": 28.9841042, "s2": 30.0, "n2": 28.4397295, "k1": 15.0410686, "o1": 13.9430356}
FIT_SPEEDS = {**TIDE_SPEEDS, "m4": 57.9682084}  # M4 is fitted so shallow-water distortion does not leak into M2
FIT_DAYS = 2 * 366  # the first two years of a record; nodal modulation (M2 +-4%, K1/O1 +-11%) is left in
MIN_DAYS = 28  # separates M2 from N2 (Rayleigh period 27.6 d)
MIN_COVER = 0.7  # samples per hour of record span
MAX_FLOOR_SHARE = 0.03  # a gauge that dries at low water records a flat floor and fits too small a tide
MAX_RANGE_M = 20.0  # above the largest tidal range observed (~16 m, Bay of Fundy): a record in feet
CORRECTION_KM = 25.0  # leave-one-out best of 10 / 25 / 50 / 100 / 200 km over the GESLA gauges
# Exponential range of the correlation of ln(gauge / FES2022) between gauges linked through water,
# fitted to their semivariogram (1-25 km) with the sill fixed at the variance about 0; no nugget.
CORRELATION_KM = 22.6
# water outside the OSM land polygons: 100 m cells keep the graph small, 25 m sub-cells keep
# fjord and inlet channels open (GEBCO's ~460 m cells cut them)
WATER_CELL_M, WATER_SUPERSAMPLE = 100.0, 4
WATER_MARGIN_KM = 5.0
CHUNK = 8
LINK_CHUNK = 16
READ_CHUNK_ROWS = 200_000
# Records GESLA classes as having no obvious issues whose values are not the tide at the site.
EXCLUDED_RECORDS = {
    # one cycle per day with its low at 08-10 h on every day (a tide drifts ~50 min a day): fitted
    # M2 2-3 mm against 0.26 m at Trieste-829, 13 km away in the same gulf
    "koper_10minute-kop-svn-cmems": "non-tidal daily signal",
    "koper_60minute-kop-svn-cmems": "non-tidal daily signal",
    # 3.4 x FES (1 ft = 3.28 x 1 m) and a standard deviation of 0.70 m on a microtidal Caribbean coast
    "south_caicos-720a-gbr-uhslc_rq": "values in feet",
    # 0.32 x FES (1 / 3.28) in the outer Minas Channel; x 3.28 gives M2 4.29 m against 4.32 m at
    # Herring Cove and 4.60 m at Spencers Island, 25-36 km away
    "ile_haute-312-can-meds": "values in feet converted twice",
    # behind the Avon River causeway: the headpond's 1.0 m against FES 6-12 m in the Minas Basin it
    # reaches through water (Hantsport, 10 km downstream, records 0.66 x FES)
    "windsor-280-can-meds": "behind a tidal barrier",
}


def tide_sites(gesla_dir: Path) -> pd.DataFrame:
    """Coastal GESLA records with no obvious issues, any record length, without EXCLUDED_RECORDS.

    Records of one site are all kept; `gauge_table` keeps one usable fit per DEDUP_KM.
    """
    df = read_metadata(gesla_dir)
    ok = (df.gauge_type == "Coastal") & (df.overall_quality == "No obvious issues") & ~df.file_name.isin(
        list(EXCLUDED_RECORDS))
    return df[ok].reset_index(drop=True)


class MalformedRecord(ValueError):
    """A GESLA file whose rows do not parse as date, time and numbers."""


def _valid_chunks(path: Path, days: float) -> tuple[list[pd.Series], list[np.ndarray]]:
    times, levels = [], []
    with pd.read_csv(path, comment="#", sep=r"\s+", header=None, names=["date", "time", "z", "qc", "use"],
                     dtype={"date": str, "time": str}, chunksize=READ_CHUNK_ROWS) as chunks:
        for df in chunks:
            df = df[(df.use == 1) & df.qc.isin(GOOD_QC)]
            if not len(df):
                continue
            times.append(pd.to_datetime(df.date + " " + df.time, format="%Y/%m/%d %H:%M:%S"))
            levels.append(df.z.to_numpy(float))
            if (times[-1].iloc[-1] - times[0].iloc[0]) / pd.Timedelta(days=1) > days:
                break
    return times, levels


def first_valid_days(path: Path, days: float) -> tuple[pd.Series, np.ndarray] | None:
    """Times and levels of the valid samples (use 1, GOOD_QC) in the first `days` after the first one.

    Read in chunks until that span is covered, so the span does not depend on the sampling step.
    None without a valid sample. Rows that do not parse raise MalformedRecord; a read error that
    outlasts `retry_transient_io`'s retries raises.
    """
    try:
        times, levels = retry_transient_io(_valid_chunks, path, days)
    except ValueError as err:  # pandas' ParserError is a ValueError
        raise MalformedRecord(f"{path}: {err}") from err
    if not times:
        return None
    t, z = pd.concat(times, ignore_index=True), np.concatenate(levels)
    keep = ((t - t.iloc[0]) / pd.Timedelta(days=1)).to_numpy() <= days
    return t[keep].reset_index(drop=True), z[keep]


def fit_record(path: Path) -> dict | None:
    """Constituent amplitudes (m) and record checks of the first FIT_DAYS of one GESLA file."""
    record = first_valid_days(path, FIT_DAYS)
    if record is None or len(record[0]) < 2:
        return None
    t, z = record
    hours = ((t - t.iloc[0]) / pd.Timedelta(hours=1)).to_numpy()
    span = float(np.ptp(hours))
    if span < MIN_DAYS * 24:
        return None
    t0 = (t.iloc[0] - pd.Timestamp("1900-01-01")) / pd.Timedelta(hours=1)
    cols = [np.ones_like(hours)]
    for w in FIT_SPEEDS.values():
        a = np.radians(w) * (hours + t0)
        cols += [np.cos(a), np.sin(a)]
    coef, *_ = np.linalg.lstsq(np.column_stack(cols), z - z.mean(), rcond=None)
    amp = {f"amp_{k}_m": float(np.hypot(coef[1 + 2 * i], coef[2 + 2 * i])) for i, k in enumerate(FIT_SPEEDS)}
    floor = np.quantile(z, 0.01)
    return {**amp, "days": span / 24.0, "cover": len(z) / max(span, 1.0),
            "floor_share": float(np.mean(z < floor + 0.05)), "range_m": float(np.ptp(np.quantile(z, [0.001, 0.999])))}


def _fit_task(args) -> tuple[list, list[str]]:
    gesla_dir, names = args
    fits, malformed = [], []
    for n in names:
        try:
            fits.append(fit_record(Path(gesla_dir) / n))
        except MalformedRecord:
            fits.append(None)
            malformed.append(n)
    return fits, malformed


def gauge_tides(gesla_dir: Path, sites: pd.DataFrame, workers: int) -> pd.DataFrame:
    """One row per site with a fit: file_name, lon, lat, amp_<constituent>_m and the record checks.

    A MalformedRecord is left out and counted in a logged warning.
    """
    names = sites.file_name.tolist()
    tasks = [(str(gesla_dir), names[i:i + CHUNK]) for i in range(0, len(names), CHUNK)]
    with process_pool(workers) as pool:
        results = list(pool.map(_fit_task, tasks))
    fits = [f for chunk, _ in results for f in chunk]
    malformed = [n for _, bad in results for n in bad]
    if malformed:
        logger.warning("%d GESLA record(s) do not parse and are left out of the tide fits: %s%s", len(malformed),
                       malformed[:20], " ..." if len(malformed) > 20 else "")
    rows = [{"file_name": n, "lon": float(s.lon), "lat": float(s.lat), "n_years": s.n_years, **f}
            for n, (_, s), f in zip(names, sites.iterrows(), fits) if f is not None]
    return pd.DataFrame(rows)


def tide_amplitude(amps: pd.DataFrame) -> np.ndarray:
    return amps[[f"amp_{k}_m" for k in TIDE_SPEEDS]].sum(axis=1).to_numpy()


def fes_amplitude(hc: np.ndarray, constituents: list[str]) -> np.ndarray:
    """Sum of the TIDE_SPEEDS amplitudes (m) of FES constants (point, constituent)."""
    return np.abs(hc[:, [constituents.index(k) for k in TIDE_SPEEDS]]).sum(axis=1)


def usable(gt: pd.DataFrame) -> np.ndarray:
    return ((gt.cover >= MIN_COVER) & (gt.floor_share < MAX_FLOOR_SHARE) & (gt.range_m <= MAX_RANGE_M)).to_numpy()


def usable_sites(gt: pd.DataFrame) -> np.ndarray:
    """`usable`, then one record per DEDUP_KM among the usable ones."""
    ok = usable(gt)
    return gt.index.isin(deduplicate(gt[ok]).index)


def log_ratios(gt: pd.DataFrame, fes_amp: np.ndarray) -> np.ndarray:
    """log(gauge / FES tide amplitude); NaN where either is missing or zero."""
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.log(tide_amplitude(gt) / fes_amp)
    return np.where(np.isfinite(lr), lr, np.nan)


def gauge_table(gesla_dir: Path, models: dict, workers: int) -> pd.DataFrame:
    """Fits of the coastal GESLA records, `usable`, and per atlas (name -> pyTMD model) amp_<atlas>_m
    and log_ratio_<atlas> (NaN where the gauge is not usable).

    Records within DEDUP_KM of each other are one site, which keeps its best usable fit
    (`deduplicate` order), so a preferred record that fails the checks does not drop the site.
    """
    gt = gauge_tides(Path(gesla_dir), tide_sites(Path(gesla_dir)), workers)
    gt["usable"] = usable_sites(gt)
    lonlat = gt[["lon", "lat"]].to_numpy(dtype=float)
    for a, model in models.items():
        hc = tp.fill_masked(tp.grouped_constants(model, lonlat), lonlat)
        gt[f"amp_{a}_m"] = fes_amplitude(hc, list(model.constituents))
        gt[f"log_ratio_{a}"] = np.where(gt.usable, log_ratios(gt, gt[f"amp_{a}_m"].to_numpy()), np.nan)
    return gt


def _links_task(args) -> list[tuple[int, np.ndarray]]:
    out = []
    for g, lonlat, cand, cand_lonlat, land in args:
        water, rc = land_water_window(land, lonlat[0], lonlat[1], CORRECTION_KM + WATER_MARGIN_KM,
                                      WATER_CELL_M, WATER_SUPERSAMPLE)
        if water.any():
            d = along_water_distances(water, WATER_CELL_M, rc(lonlat[None, :]), rc(cand_lonlat),
                                      limit_m=CORRECTION_KM * 1000.0)[0]
            out.append((g, cand[np.isfinite(d)]))
    return out


def water_links(points_lonlat: np.ndarray, gauge_lonlat: np.ndarray, land_path: Path, workers: int) -> csr_matrix:
    """(point, gauge) True where the gauge reaches the point within CORRECTION_KM through water.

    Water lies outside the polygons of `land_path` (OSM land polygons, lon/lat) on WATER_CELL_M
    cells; both ends snap to their nearest water cell. One shortest-path search per gauge.
    """
    tree = BallTree(np.radians(points_lonlat[:, ::-1]), metric="haversine")
    near = tree.query_radius(np.radians(gauge_lonlat[:, ::-1]), r=CORRECTION_KM / EARTH_RADIUS_KM)
    gauges = [g for g in range(len(gauge_lonlat)) if len(near[g])]
    half_km = CORRECTION_KM + WATER_MARGIN_KM
    windows = [box(*window_bounds(*gauge_lonlat[g], half_km)) for g in gauges]
    land = gpd.read_file(land_path, mask=unary_union(windows)).geometry.to_numpy() if gauges else np.array([])
    land_tree = STRtree(land)
    items = [(g, gauge_lonlat[g], near[g], points_lonlat[near[g]], land[land_tree.query(w)])
             for g, w in zip(gauges, windows)]
    tasks = [items[i:i + LINK_CHUNK] for i in range(0, len(items), LINK_CHUNK)]
    with process_pool(workers) as pool:
        found = [r for chunk in pool.map(_links_task, tasks) for r in chunk]
    rows = np.concatenate([p for _, p in found]) if found else np.zeros(0, int)
    cols = np.concatenate([np.full(len(p), g) for g, p in found]) if found else np.zeros(0, int)
    return csr_matrix((np.ones(len(rows), bool), (rows, cols)), shape=(len(points_lonlat), len(gauge_lonlat)))


def kriged_log_ratio(point_lonlat: np.ndarray, gauge_lonlat: np.ndarray, log_ratio: np.ndarray,
                     correlation_km: float = CORRELATION_KM) -> float:
    """Simple kriging of the gauges' log ratio at a point, towards 0 (FES unbiased).

    Exponential correlation exp(-d / correlation_km) on great-circle distance, no nugget: one
    gauge at distance d contributes exp(-d / correlation_km) of its log ratio, and gauges
    clustered on one side share their weight.
    """
    g = np.radians(gauge_lonlat[:, ::-1])
    corr = np.exp(-_haversine_km(g, g) / correlation_km)
    to_point = np.exp(-_haversine_km(np.radians(point_lonlat[None, ::-1]), g)[0] / correlation_km)
    return float(np.linalg.solve(corr, to_point) @ log_ratio)


def _haversine_km(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dlat, dlon = a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1]
    h = np.sin(dlat / 2) ** 2 + np.cos(a[:, None, 0]) * np.cos(b[None, :, 0]) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def correction_factors(points_lonlat: np.ndarray, gauge_lonlat: np.ndarray, log_ratio: np.ndarray,
                       radius_km: float = CORRECTION_KM, exclude_km: float = 0.0,
                       links: csr_matrix | None = None,
                       correlation_km: float | None = CORRELATION_KM) -> tuple[np.ndarray, np.ndarray]:
    """Tide factor (1 without a gauge) and gauge count from the gauges within radius_km.

    The factor is exp of the gauges' log ratio kriged to the point (`kriged_log_ratio`), or with
    `correlation_km` None the plain median of their log ratios. `exclude_km` > 0 leaves out
    gauges that close to the point (leave-one-out at a gauge: DEDUP_KM, which also drops records
    of the same site). `links` (point, gauge; `water_links`) keeps only the gauges that reach the
    point through water.
    """
    ok = np.isfinite(log_ratio)
    gauge_rows = np.flatnonzero(ok)
    glonlat, lr = gauge_lonlat[ok], log_ratio[ok]
    factor, count = np.ones(len(points_lonlat)), np.zeros(len(points_lonlat), dtype=int)
    if not len(lr):
        return factor, count
    tree = BallTree(np.radians(glonlat[:, ::-1]), metric="haversine")
    idx, dist = tree.query_radius(np.radians(points_lonlat[:, ::-1]), r=radius_km / EARTH_RADIUS_KM,
                                  return_distance=True)
    for j, (i, d) in enumerate(zip(idx, dist)):
        keep = i[d * EARTH_RADIUS_KM > exclude_km] if exclude_km > 0 else i
        if links is not None:
            keep = keep[links[j, gauge_rows[keep]].toarray()[0]]
        if len(keep):
            est = (np.median(lr[keep]) if correlation_km is None
                   else kriged_log_ratio(points_lonlat[j], glonlat[keep], lr[keep], correlation_km))
            factor[j], count[j] = float(np.exp(est)), len(keep)
    return factor, count
