"""Storm-tide RP levels and per-RP hydrographs at the COAST-RP stations from GTSM-ERA5, FES and gauges.

ETC levels: skew surges of the GTSM-ERA5 surge residual (RECORD_START-2024) on the hourly FES
tide, a GPD on their declustered tail, positive skew surges scaled by the gauge ratio r,
convolved with the FES high waters of one nodal cycle (`skew_surge`). The GPD shape is pooled:
each station takes the shape that maximises the summed profile likelihood of the stations within
POOL_KM (`pooled_shapes`), the scale is its own. At stations with a COAST-RP_TC part, cycles
within TC_MASK_KM / TC_MASK_HR of an IBTrACS tropical storm leave the ETC fit (`tc_hours`).
r is the inverse-distance mean, within IDW_RADIUS_KM, of the GESLA gauges' ratio of gauge to
GTSM-on-FES skew surge at RATIO_RP (1979-2024; non-TC-dominated gauges, at least
MIN_NEIGHBOURS); with fewer, the gauges' power law of r in the station's own GTSM-on-FES skew
surge at RATIO_RP (`ratio_covariate`: r falls as the surge grows, the large ratios sit where
GTSM's surge is a decimetre). Atlas: FES2022, FES2014 where
`tide_prediction.consistent_version_flag` fires.
TC: COAST-RP_TC's levels, raised by one shift fitted over the TC-dominated gauges of all basins
(COAST-RP_TC is low at the gauges; `loo_basin_fit` gives the out-of-basin check), become an annual exceedance rate added to the ETC rate, as COAST-RP
combines its own two parts. RP levels solve rate(z) = -ln(1 - 1/RP), m above local MSL.
Flags (`station_flags`): tail_uncertain (GPD shape > TAIL_UNCERTAIN_SHAPE), tc_coast (a COAST-RP_TC
part), fallback_r (r from the covariate fallback).
Hydrographs: the FES tide around the high water nearest the median tide-at-peak of the
station's annual maxima of the RP window, plus their median 13-h smoothed surge, scaled so the
peak is the RP level (`storm_tide_hydrograph.rp_hydrograph`), also where the TC rate dominates: the
annual maxima keep the ERA5 cyclones, which the mask takes out of the level fit only.
Coastline nodes (`coastline_nodes`, one per FES2022 grid cell of DeltaDTM coastline) carry the
local tide between the stations: the inverse-distance blend of the corrected skew-surge models
(quantiles and GPD parameters averaged) and TC levels of the stations nearest them through water
(`water_neighbours`; in a straight line where none lies within NODE_WATER_KM), convolved with the
node's own gauge-corrected FES tide. Their hydrographs (`node_hydrographs`) are built as the
stations' on the node's own tide, with the surge shape and the tide-at-peak share of MHWS blended
from the same stations.
Method and validation: studies/boundary_forcing/INPUT_ANALYSIS.md §8.3-8.5,
studies/boundary_forcing/boundary_forcing_input_analysis.md §9. Stages are run by
preparation/prepare_storm_tide_product.py.
"""

import logging
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import FitError
from shapely import STRtree, box
from sklearn.neighbors import BallTree

from along_water import k_nearest_through_water, land_water_window, window_bounds
from event_volume import GENERATOR_VARIABLE
from gesla import extract_record
from gtsm_series import load_series, station_series
from process_pool import process_pool
from skew_surge import (
    HW_PROMINENCE, SPIKE_M, annual_rate, cluster_excesses, despike, exceedance, high_waters, profile_loglik, scaled,
    shifted, skew_level, skew_surges, surge_model, tide_peaks, total_level)
from storm_tide_hydrograph import (
    STEPS_PER_HR, SURGE_SEARCH_HR, annual_maximum_events, gaussian_shape, high_water_indices, high_water_window,
    median_surge_parts, rp_event_selection, rp_hydrograph, shape_kink, window_maxima)
from tide_prediction import (
    FES2022_OK_M, HOURLY_END, HOURLY_START, NODAL_START, STEP_MIN, fit_constants, hour_years, levels, on_hourly_grid,
    predict, remove_annual_means)
from earth import EARTH_RADIUS_KM, KM_PER_DEG

logger = logging.getLogger(__name__)

RPS = (2, 5, 10, 25, 50, 100, 250, 500, 1000)
# Gauges
GAUGE_GOOD_YEARS = 20  # complete years since 1979 for a ratio gauge
GAUGE_GTSM_KM = 10.0  # gauge to its GTSM station
SAME_STATION_KM = 0.1  # COAST-RP / COAST-RP_TC rows of one station
YEAR_COVERAGE = 0.8  # share of a year's cycles observed for the year to count
MIN_YEARS = 15  # common gauge / GTSM years for a ratio
RATIO_RP = 10
# Stations
IDW_RADIUS_KM = 500.0
MIN_NEIGHBOURS = 3
GTSM_QA_JUMPS = 5  # hourly residual jumps > SPIKE_M that mark a station's GTSM series unusable
# Station record: GTSM-ERA5 1950-2024; the main store starts in 1979 (gtsm_series.FOLDERS)
RECORD_START = np.datetime64("1950-01-01T00:00")
EARLY_YEARS = (1950, 1978)
# GPD shape pooling (studies/boundary_forcing/open_guesses.py pooled_shape): 300 km halves the change of a
# station's shape between 1979-2024 and 1950-2024 against the station alone
SHAPE_GRID = np.round(np.arange(-0.5, 0.805, 0.01), 2)
POOL_KM = 300.0
TAIL_UNCERTAIN_SHAPE = 0.2
FLAG_COLUMNS = ("flag_tail_uncertain", "flag_tc_coast", "flag_fallback_r")
# Cyclone mask: a storm counts where its wind is >= TC_MIN_WIND_KT, and along its whole track where
# no wind is on record (most pre-1979 South Indian, South Pacific and North Indian tracks)
TC_MASK_KM, TC_MASK_HR, TC_MIN_WIND_KT = 300.0, 24, 34.0
BASIN_KM = 300.0  # a station's basin: the most frequent IBTrACS basin of the track points this close
# COAST-RP_TC shift fit: trial shifts (m) scored at the TC-dominated gauges against the gauge's
# own skew-surge convolution at REFERENCE_RP; a gauge takes the nearest station within GAUGE_STATION_KM
TC_TRIAL_SHIFTS_M = (0.0, 0.1, 0.2, 0.3, 0.4)
REFERENCE_RP = 100
GAUGE_STATION_KM = 25.0
# Hydrographs (accepted generator, INPUT_ANALYSIS.md §8.3)
HALF_WINDOW_HR = 72  # every station; a surge that outlasts the window is cut at its ends
SMOOTH_HR = 13  # one semidiurnal period: removes the tide-surge interaction ripple of the residual
MIN_EVENTS = 10
GAUSSIAN_HALF_WIDTH_HR = 8.0  # surge shape where GTSM gives none (half width at half maximum)
# Tide window: of the nodal cycle's high waters within TIDE_WINDOW_TOLERANCE_M of the target tide level,
# the one nearest TIDE_WINDOW_REFERENCE, so that neighbouring stations and nodes with near-equal tides take the
# same date (the closest in height is a draw among a median 117 high waters within 1 cm, a different date for
# 77 % of node pairs ~2 km apart). 5 cm lies within the spread of the target, the median tide at the peaks of
# as few as 2 events. At the reference the lunar node is at 270 deg: M2, K1 and O1 nodal factors ~1.
TIDE_WINDOW_TOLERANCE_M = 0.05
TIDE_WINDOW_REFERENCE = np.datetime64("2011-02-13T00:00")
TIDE_WINDOW_REFERENCE_IDX = int((TIDE_WINDOW_REFERENCE - NODAL_START) / np.timedelta64(STEP_MIN, "m"))
# A kink larger than both limits (per 10-min step) is visible in the hydrograph and rests on events
# with almost no surge (down to millimetres, the resolution of the GTSM series): the Gaussian replaces
# the shape. The limit relative to the peak lets a large real surge keep its shape.
MAX_KINK_M = 0.05
MAX_SHAPE_KINK = 0.05
N_STEPS = 2 * HALF_WINDOW_HR * STEPS_PER_HR + 1
# Coastline nodes blend the stations nearest them through water, so a node does not take a surge from across
# an isthmus (Chignecto: Fundy heads +0.15-0.44 m at RP100 from Northumberland Strait stations).
NODE_WATER_KM = 150.0
NODE_WATER_CELL_M, NODE_WATER_SUPERSAMPLE = 500.0, 4
NODE_BLOCK_DEG = 1.0  # one water window per block: 6,186 blocks, ~50 nodes each
NODE_LAND_SIMPLIFY_DEG = 0.001  # ~100 m, below the 125 m sub-cell
# The hydrograph file stores millimetres as int16 (+-32.767 m); a node per coastline cell makes float32 ~14 GB.
HYDROGRAPH_SCALE_M = 0.001
HYDROGRAPH_FILL = -32768
TASK_SIZE = 25
# Coastline nodes
BLEND_QUANTILES = np.linspace(0.0, 1.0, 2001)
MODEL_FIELDS = ("u", "p_u", "shape", "scale", "theta")
NODE_LEVEL_SOURCE = "coastline_node"
FAILED_LEVEL_SOURCE = "failed"  # the station's build raised; the levels file carries COAST-RP's levels
# A station's or gauge's own numbers failing (too few cycles or events, a degenerate GPD fit; numpy's
# LinAlgError is a ValueError): it is reported and left out. Read errors and any other exception
# stop the stage.
_STATION_ERRORS = (ValueError, IndexError, ArithmeticError, FitError)


def coast_rp_levels(path: Path) -> pd.DataFrame:
    """RP levels (station row, RP) of a COAST-RP file, indexed by station_id."""
    with xr.open_dataset(path) as ds:
        return pd.DataFrame({rp: ds[f"storm_tide_rp_{rp:04d}"].values for rp in RPS},
                            index=ds.station_id.values.astype(str))


def nearest(src_lonlat: np.ndarray, query_lonlat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Index into `src_lonlat` (finite rows only) and great-circle distance (km) of the nearest."""
    ok = np.isfinite(src_lonlat).all(axis=1)
    idx = np.flatnonzero(ok)
    d, i = BallTree(np.radians(src_lonlat[ok][:, ::-1]), metric="haversine").query(np.radians(query_lonlat[:, ::-1]), k=1)
    return idx[i[:, 0]], d[:, 0] * EARTH_RADIUS_KM


def match_stations(coast_rp_path: Path, gtsm_lonlat: np.ndarray) -> pd.DataFrame:
    """COAST-RP stations (row order) with their nearest GTSM output point."""
    with xr.open_dataset(coast_rp_path) as c:
        ll = np.column_stack([c.station_x_coordinate.values, c.station_y_coordinate.values]).astype(float)
        ids = c.station_id.values.astype(str)
    i, d = nearest(gtsm_lonlat, ll)
    return pd.DataFrame({"station_id": ids, "lon": ll[:, 0], "lat": ll[:, 1], "gtsm_index": i, "match_km": d},
                        index=pd.RangeIndex(len(ll), name="station"))


def pair_gauges(sites: pd.DataFrame, gtsm_lonlat: np.ndarray, coast_rp_path: Path) -> pd.DataFrame:
    """GESLA sites with their nearest GTSM output point and COAST-RP station."""
    q = sites[["lon", "lat"]].to_numpy(dtype=float)
    pairs = sites[["file_name", "site_name", "country", "lon", "lat"]].copy()
    pairs["time_zone_hr"] = pd.to_numeric(sites.time_zone_hr, errors="coerce").fillna(0.0).to_numpy()
    pairs["gtsm_index"], pairs["gtsm_dist_km"] = nearest(gtsm_lonlat, q)
    with netCDF4.Dataset(coast_rp_path) as ds:
        ll = np.column_stack([ds["station_x_coordinate"][:], ds["station_y_coordinate"][:]]).astype(float)
    i, _ = nearest(ll, q)
    pairs["coast_rp_lon"], pairs["coast_rp_lat"] = ll[i, 0], ll[i, 1]
    return pairs.reset_index(drop=True)


def _record_task(args) -> dict:
    gesla_dir, file_name, tz_hr, target = args
    return extract_record(Path(gesla_dir), file_name, tz_hr, Path(target))


def extract_gauge_records(gesla_dir: Path, pairs: pd.DataFrame, dest: Path, workers: int) -> pd.DataFrame:
    """Write every gauge's record to dest/<file_name>.npz; return good_years per gauge."""
    dest.mkdir(parents=True, exist_ok=True)
    tasks = [(str(gesla_dir), f, tz, str(dest / f"{f}.npz")) for f, tz in zip(pairs.file_name, pairs.time_zone_hr)]
    with process_pool(workers) as pool:
        return pd.DataFrame(list(pool.map(_record_task, tasks))).set_index("file_name")


def _gauge_fit_task(args) -> list:
    records, names, hourly = args
    b_re, b_im = (np.load(p, mmap_mode="r") for p in hourly)
    out = []
    for f in names:
        data = np.load(Path(records) / f"{f}.npz")
        out.append(fit_constants(*on_hourly_grid(data["t"], data["z"]), b_re, b_im)[0])
    return out


def _mhws_task(args) -> list:
    paths, hc = args
    b_re, b_im = (np.load(p, mmap_mode="r") for p in paths)
    tide = predict(b_re, b_im, np.nan_to_num(hc))
    ok = np.isfinite(hc).all(axis=1)
    return [levels(tide[:, j], STEP_MIN * 60.0)["mhws_m"] if ok[j] else np.nan for j in range(len(hc))]


def nodal_mhws(paths: tuple[Path, Path], hc: np.ndarray, workers: int) -> np.ndarray:
    """MHWS (m) of constants (point, constituent) over the 10-min nodal-cycle basis `paths`."""
    tasks = [(paths, hc[i:i + TASK_SIZE]) for i in range(0, len(hc), TASK_SIZE)]
    with process_pool(workers) as pool:
        return np.array([m for chunk in pool.map(_mhws_task, tasks) for m in chunk])


def fit_gauge_tides(pairs: pd.DataFrame, records: Path, hourly: tuple[Path, Path], workers: int) -> np.ndarray:
    """Harmonic constants (gauge, constituent) fitted to each record on the hourly FES2022 basis."""
    names = pairs.file_name.tolist()
    chunks = [(str(records), names[i:i + TASK_SIZE], hourly) for i in range(0, len(names), TASK_SIZE)]
    with process_pool(workers) as pool:
        return np.vstack([h for chunk in pool.map(_gauge_fit_task, chunks) for h in chunk])


def gauge_station_class(pairs: pd.DataFrame, coast_rp_dir: Path) -> pd.Series:
    """tc_dominated / etc_with_tc / no_tc from COAST-RP's ETC and TC RP100 at each gauge's station."""
    target = np.radians(pairs[["coast_rp_lat", "coast_rp_lon"]].to_numpy(dtype=float))
    rp100 = {}
    for name in ("COAST-RP_ETC.nc", "COAST-RP_TC.nc"):
        with netCDF4.Dataset(Path(coast_rp_dir) / name) as ds:
            ll = np.column_stack([ds["station_y_coordinate"][:], ds["station_x_coordinate"][:]]).astype(float)
            d, i = BallTree(np.radians(ll), metric="haversine").query(target, k=1)
            same = d[:, 0] * EARTH_RADIUS_KM <= SAME_STATION_KM
            rp100[name] = np.where(same, np.ma.filled(ds["storm_tide_rp_0100"][:], np.nan)[i[:, 0]], np.nan)
    etc, tc = rp100["COAST-RP_ETC.nc"], rp100["COAST-RP_TC.nc"]
    return pd.Series(np.select([np.isfinite(tc) & (tc > etc), np.isfinite(tc)], ["tc_dominated", "etc_with_tc"],
                               "no_tc"), index=pairs.file_name)


def _ratio_site(site: dict, records: Path, surge, surge_idx: np.ndarray, pos: dict, b_re, b_im) -> dict | None:
    data = np.load(records / f"{site['file_name']}.npz")
    idx, z = on_hourly_grid(data["t"], data["z"])
    if len(idx) == 0:
        return None
    n_hours = b_re.shape[0]
    tg, tf = predict(b_re, b_im, site["hc_gauge"]), predict(b_re, b_im, site["hc_fes"])
    obs = np.full(n_hours, np.nan)
    obs[idx] = remove_annual_means(idx, z)
    gtsm = np.full(n_hours, np.nan)
    gtsm[surge_idx] = station_series(surge, pos[site["gtsm_index"]])
    year = hour_years(np.arange(n_hours))
    skew, years = {}, {}
    for name, total, tide in (("gauge", obs, tg), ("gtsmfes", gtsm + tf, tf)):
        hw, height = high_waters(tide, HW_PROMINENCE)
        skew[name] = skew_surges(total, hw, height)
        yr = pd.Series(np.isfinite(skew[name])).groupby(year[hw]).mean()
        years[name] = (year[hw], set(yr.index[yr >= YEAR_COVERAGE]))
    common = sorted(years["gauge"][1] & years["gtsmfes"][1])
    if len(common) < MIN_YEARS:
        return None
    model, level = {}, {}
    for name in ("gauge", "gtsmfes"):
        yr, s = years[name][0], skew[name]
        model[name] = surge_model(s[np.isin(yr, common) & np.isfinite(s)], len(common))
        level[name] = skew_level(model[name], RATIO_RP)
    reference = total_level(model["gauge"], *tide_peaks(tg, 1.0, HW_PROMINENCE), REFERENCE_RP)
    return {"file_name": site["file_name"], "n_years": len(common), "first_year": common[0], "last_year": common[-1],
            "skew_gauge_m": level["gauge"], "skew_gtsmfes_m": level["gtsmfes"],
            "ratio_fes": level["gauge"] / level["gtsmfes"], f"gauge_rp{REFERENCE_RP}_m": reference}


def _error_text(err: Exception) -> str:
    return f"{type(err).__name__}: {err}"


def _report_failures(failed: list[tuple], what: str, consequence: str) -> None:
    for item, err in failed:
        logger.warning("  failed %s %s: %s", what, item, err)
    if failed:
        ids = [item for item, _ in failed]
        logger.warning("%d %s(s) failed and %s: %s%s", len(ids), what, consequence, ids[:20],
                       " ..." if len(ids) > 20 else "")


def _ratio_task(args) -> tuple[list[dict], list[tuple]]:
    sites, records, store, hourly = args
    b_re, b_im = (np.load(p, mmap_mode="r") for p in hourly)
    surge_st, surge_time, surge = load_series(Path(store))
    pos = dict(zip(surge_st.gtsm_index, range(len(surge_st))))
    surge_idx, _ = on_hourly_grid(surge_time.to_numpy(), np.zeros(len(surge_time)))
    rows, failed = [], []
    for site in sites:
        try:
            r = _ratio_site(site, Path(records), surge, surge_idx, pos, b_re, b_im)
        except _STATION_ERRORS as err:
            failed.append((site["file_name"], _error_text(err)))
            continue
        if r is not None:
            rows.append(r)
    return rows, failed


def gauge_ratios(sites: list[dict], records: Path, store: Path, hourly: tuple[Path, Path], workers: int) -> pd.DataFrame:
    """ratio_fes = gauge / GTSM-on-FES skew surge at RATIO_RP per gauge (dicts: file_name,
    gtsm_index, hc_gauge, hc_fes, the latter two without Sa/Ssa). A gauge whose numbers fail
    (_STATION_ERRORS) is logged and left out."""
    chunks = [(sites[i:i + TASK_SIZE // 2], str(records), str(store), hourly)
              for i in range(0, len(sites), TASK_SIZE // 2)]
    rows, failed = [], []
    with process_pool(workers) as pool:
        for k, (r, f) in enumerate(pool.map(_ratio_task, chunks)):
            rows += r
            failed += f
            logger.info("  %d/%d gauges", min((k + 1) * (TASK_SIZE // 2), len(sites)), len(sites))
    _report_failures(failed, "gauge", "have no ratio")
    return pd.DataFrame(rows).set_index("file_name")


def station_ratios(stations: pd.DataFrame, gauges: pd.DataFrame) -> pd.DataFrame:
    """IDW gauge ratio per station within IDW_RADIUS_KM; NaN below MIN_NEIGHBOURS gauges."""
    cal = gauges[gauges.calibrate & np.isfinite(gauges.ratio_fes)]
    tree = BallTree(np.radians(cal[["lat", "lon"]].to_numpy()), metric="haversine")
    idx, dist = tree.query_radius(np.radians(stations[["lat", "lon"]].to_numpy()), r=IDW_RADIUS_KM / EARTH_RADIUS_KM,
                                  return_distance=True)
    ratio = cal.ratio_fes.to_numpy()
    r, n = np.full(len(stations), np.nan), np.zeros(len(stations), dtype=int)
    for k, (i, d) in enumerate(zip(idx, dist)):
        n[k] = len(i)
        if len(i) >= MIN_NEIGHBOURS:
            w = 1.0 / np.maximum(d * EARTH_RADIUS_KM, 1.0)
            r[k] = float(np.sum(w * ratio[i]) / w.sum())
    return pd.DataFrame({"r_idw": r, "r_neighbours": n}, index=stations.index)


def ratio_covariate(gauges: pd.DataFrame) -> tuple[float, float]:
    """(slope, intercept) of ln r against ln S10 over the calibration gauges.

    S10: the gauge's GTSM-on-FES skew surge at RATIO_RP (m). Least squares in log-log space.
    """
    cal = gauges[gauges.calibrate & np.isfinite(gauges.ratio_fes) & (gauges.skew_gtsmfes_m > 0)]
    slope, intercept = np.polyfit(np.log(cal.skew_gtsmfes_m), np.log(cal.ratio_fes), 1)
    return float(slope), float(intercept)


def station_ratio(st: dict, model: dict) -> float:
    """r of a station: st["r_idw"], else st["r_covariate"] at the model's RATIO_RP skew surge."""
    if np.isfinite(st["r_idw"]):
        return st["r_idw"]
    slope, intercept = st["r_covariate"]
    return float(np.exp(intercept + slope * np.log(skew_level(model, RATIO_RP))))


def tc_hours(stations: pd.DataFrame, n_hours: int, ibtracs_path: Path, start: np.datetime64,
             radius_km: float = TC_MASK_KM, half_hr: int = TC_MASK_HR, min_wind_kt: float = TC_MIN_WIND_KT) -> dict:
    """Station -> hourly indices (from `start`) within half_hr of a tropical storm passing within radius_km."""
    tracks = pd.read_csv(ibtracs_path, usecols=["SID", "ISO_TIME", "LAT", "LON", "WMO_WIND", "USA_WIND"],
                         skiprows=[1], na_values=[" "], low_memory=False)
    wind = tracks[["WMO_WIND", "USA_WIND"]].apply(pd.to_numeric, errors="coerce").max(axis=1)
    no_wind = ~wind.notna().groupby(tracks.SID).transform("any")
    tracks = tracks[(wind >= min_wind_kt) | no_wind]
    hour = ((pd.to_datetime(tracks.ISO_TIME).to_numpy() - np.datetime64(start)) // np.timedelta64(1, "h")).astype(int)
    tree = BallTree(np.radians(tracks[["LAT", "LON"]].to_numpy(dtype=float)), metric="haversine")
    near = tree.query_radius(np.radians(stations[["lat", "lon"]].to_numpy()), r=radius_km / EARTH_RADIUS_KM)
    spread = np.arange(-half_hr, half_hr + 1)
    out = {}
    for st, idx in zip(stations.index, near):
        if len(idx):
            h = np.unique((hour[idx][:, None] + spread).ravel())
            out[st] = h[(h >= 0) & (h < n_hours)]
    return out


def station_basins(lonlat: np.ndarray, ibtracs_path: Path) -> np.ndarray:
    """Most frequent IBTrACS basin of the track points within BASIN_KM of each point; "none" if none."""
    # keep_default_na=False: the North Atlantic's code "NA" is not a missing value
    tracks = pd.read_csv(ibtracs_path, usecols=["BASIN", "LAT", "LON"], skiprows=[1], keep_default_na=False,
                         low_memory=False)
    tree = BallTree(np.radians(tracks[["LAT", "LON"]].to_numpy(dtype=float)), metric="haversine")
    near = tree.query_radius(np.radians(np.asarray(lonlat, dtype=float)[:, ::-1]), r=BASIN_KM / EARTH_RADIUS_KM)
    basin = tracks.BASIN.to_numpy()
    out = []
    for i in near:
        if not len(i):
            out.append("none")
            continue
        values, counts = np.unique(basin[i], return_counts=True)
        out.append(str(values[np.argmax(counts)]))
    return np.array(out, dtype=object)


def trial_root(trials: np.ndarray, bias: np.ndarray) -> float:
    """Trial value where `bias` (one per trial) crosses zero.

    Linear interpolation where the bias rises strictly with the trial (clamped to the trial range),
    else the trial with the smallest |bias|.
    """
    if np.all(np.diff(bias) > 0):
        return float(np.interp(0.0, bias, trials))
    return float(trials[np.argmin(np.abs(bias))])


def loo_basin_fit(trials, err: np.ndarray, basin: np.ndarray) -> tuple[dict, float]:
    """Per basin, the trial value zeroing the median error of the other basins' gauges; and over all gauges.

    `err`: (trial, gauge) level - gauge reference (m); `basin`: per gauge. A basin with no other
    basin's gauges takes the all-gauge value, as does any basin without gauges (dict.get default).
    """
    trials, err, basin = np.asarray(trials, dtype=float), np.asarray(err, dtype=float), np.asarray(basin)
    all_value = trial_root(trials, np.median(err, axis=1))
    per = {}
    for b in np.unique(basin):
        other = basin != b
        per[str(b)] = trial_root(trials, np.median(err[:, other], axis=1)) if other.any() else all_value
    return per, all_value


def _trial_task(args) -> tuple[list, list[tuple]]:
    chunk, stores, bases, start, trials = args
    out, failed = [], []
    for st, g, th, t10, years in station_records(chunk, stores, bases, start):
        try:
            row, _, corrected, _ = station_surge_model(st, g, th, years)
            if row["gtsm_jumps"] >= GTSM_QA_JUMPS:
                z = [float(st["coast_rp"][RPS.index(REFERENCE_RP)])] * len(trials)
            else:
                z = [rp_levels(None, corrected, t10, tc_input_levels({**st, "tc_shift_m": v}))[f"rp{REFERENCE_RP}_m"]
                     for v in trials]
            out.append((st["station"], z))
        except _STATION_ERRORS as err:
            failed.append((st["station"], _error_text(err)))
    return out, failed


def trial_levels(todo: list[dict], stores, bases: dict, workers: int, trials=TC_TRIAL_SHIFTS_M,
                 start: np.datetime64 = HOURLY_START) -> pd.DataFrame:
    """REFERENCE_RP level (m) per station input (rows, by "station") and trial COAST-RP_TC shift (columns).

    Each trial replaces the input's own "tc_shift_m"; GTSM-QA stations keep COAST-RP's level.
    A station whose numbers fail (_STATION_ERRORS) is logged and has no row.
    """
    tasks = [(todo[i:i + TASK_SIZE], _stores(stores), bases, start, tuple(trials))
             for i in range(0, len(todo), TASK_SIZE)]
    rows, failed = {}, []
    with process_pool(workers) as pool:
        for res, f in pool.map(_trial_task, tasks):
            rows.update(dict(res))
            failed += f
    _report_failures(failed, "station", "have no trial levels")
    return pd.DataFrame.from_dict(rows, orient="index", columns=list(trials)).sort_index()


def tc_input_levels(st: dict) -> np.ndarray | None:
    """COAST-RP_TC levels at RPS (m above MSL) of a station input, with its "tc_scale" / "tc_shift_m"."""
    if st["tc"] is None:
        return None
    return st["tc"] * st.get("tc_scale", 1.0) + st.get("tc_shift_m", 0.0)


def pooled_shapes(lonlat: np.ndarray, profiles: np.ndarray, query: np.ndarray, radius_km: float = POOL_KM) -> np.ndarray:
    """GPD shape (SHAPE_GRID) maximising the summed `profiles` of the points within radius_km of each query.

    `profiles`: (point, SHAPE_GRID) profile log-likelihoods (`shape_profile`). NaN where no point is near.
    """
    near = BallTree(np.radians(lonlat[:, ::-1]), metric="haversine").query_radius(
        np.radians(query[:, ::-1]), r=radius_km / EARTH_RADIUS_KM)
    return np.array([SHAPE_GRID[np.argmax(profiles[j].sum(axis=0))] if len(j) else np.nan for j in near])


def station_flags(gpd_shape, has_tc, fallback_r) -> pd.DataFrame:
    """FLAG_COLUMNS (bool) from the GPD shape, a COAST-RP_TC part and r from the covariate fallback."""
    return pd.DataFrame(dict(zip(FLAG_COLUMNS, (np.asarray(gpd_shape, dtype=float) > TAIL_UNCERTAIN_SHAPE,
                                                np.asarray(has_tc, dtype=bool), np.asarray(fallback_r, dtype=bool)))))


def record_times() -> np.ndarray:
    """Hourly axis of the station record, RECORD_START to the end of the tide basis."""
    return np.arange(RECORD_START, HOURLY_END, np.timedelta64(1, "h"))


def _axis_years(start: np.datetime64, n_hours: int) -> np.ndarray:
    return (np.datetime64(start, "h") + np.arange(n_hours).astype("timedelta64[h]")).astype("datetime64[Y]").astype(int) \
        + 1970


def _load_stores(stores, start: np.datetime64) -> list:
    loaded = []
    for store in stores:
        st_tab, time, series = load_series(Path(store))
        t = time.to_numpy().astype("datetime64[s]")
        idx = (t - np.datetime64(start, "s")) // np.timedelta64(3600, "s")
        idx = np.where(t.astype(np.int64) % 3600 == 0, idx, -1)
        loaded.append((dict(zip(st_tab.gtsm_index, range(len(st_tab)))), idx.astype(int), series))
    return loaded


def station_records(chunk: list[dict], stores, bases: dict, start: np.datetime64 = HOURLY_START, nodal: bool = True):
    """Yield (station input, surge, hourly tide, 10-min tide, years) per station of `chunk`.

    `stores`: GTSM surge stores (`gtsm_series`) joined on the hourly axis from `start`, whose length
    is the hourly basis's in `bases` (atlas -> hourly re, hourly im, 10-min re, 10-min im). The
    10-min tide is None with nodal=False.
    """
    loaded = _load_stores(stores, start)
    for atlas in bases:
        sts = [s for s in chunk if s["atlas"] == atlas]
        if not sts:
            continue
        hc = np.vstack([s["hc"] for s in sts])
        b = [np.load(p, mmap_mode="r") for p in bases[atlas]]
        th_all = predict(b[0], b[1], hc)
        t10_all = predict(b[2], b[3], hc) if nodal else None
        n_hours = th_all.shape[0]
        years = _axis_years(start, n_hours)
        for j, st in enumerate(sts):
            g = np.full(n_hours, np.nan)
            for pos, idx, series in loaded:
                keep = (idx >= 0) & (idx < n_hours)
                g[idx[keep]] = station_series(series, pos[st["gtsm_index"]])[keep]
            yield st, g, th_all[:, j], None if t10_all is None else t10_all[:, j], years


def running_mean(windows: np.ndarray, width_hr: int) -> np.ndarray:
    """Centred running mean over the finite hours of each row; NaN where the kernel holds none.

    Missing hours and the hours beyond the row ends leave the mean instead of counting as zero.
    """
    kernel = np.ones(width_hr)
    out = []
    for w in windows:
        finite = np.isfinite(w)
        total = np.convolve(np.where(finite, w, 0.0), kernel, mode="same")
        count = np.convolve(finite.astype(float), kernel, mode="same")
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(np.where(count > 0, total / count, np.nan))
    return np.vstack(out)


def smoothed_surge_parts(g: np.ndarray, centres: np.ndarray, half_window_hr: int) -> tuple[np.ndarray, np.ndarray]:
    """`median_surge_parts` (+-half_window_hr) of the SMOOTH_HR running mean of hourly surge `g` (m) around `centres`.

    Events are cut longer than the shape by the search for their maximum and the running mean's
    half width, so that neither meets a window end inside the shape.
    """
    reach = half_window_hr + SURGE_SEARCH_HR + SMOOTH_HR // 2
    idx = np.asarray(centres)[:, None] + np.arange(-reach, reach + 1)
    inside = (idx >= 0) & (idx < len(g))
    windows = np.where(inside, g[np.clip(idx, 0, len(g) - 1)], np.nan)
    return median_surge_parts(running_mean(windows, SMOOTH_HR), half_window_hr=half_window_hr)


def kinked(shape: np.ndarray, amplitude_m: float) -> bool:
    """Whether the kink of a surge shape exceeds MAX_SHAPE_KINK and, scaled by `amplitude_m`, MAX_KINK_M."""
    kink = shape_kink(shape)
    return kink > MAX_SHAPE_KINK and kink * amplitude_m > MAX_KINK_M


def _tc_rate(levels_tc: np.ndarray):
    lr = np.log(annual_rate(RPS))
    z = np.maximum.accumulate(levels_tc) + np.arange(len(RPS)) * 1e-6

    def rate(x: float) -> float:
        if x < z[0]:
            slope = (lr[1] - lr[0]) / (z[1] - z[0])
            return float(np.exp(min(lr[0] + (x - z[0]) * slope, 50.0)))
        if x > z[-1]:
            return float(np.exp(lr[-1] + (x - z[-1]) * (lr[-1] - lr[-2]) / (z[-1] - z[-2])))
        return float(np.exp(np.interp(x, z, lr)))
    return rate


def _solve(rate, target: float, lo: float, hi: float) -> float:
    for _ in range(50):
        z = 0.5 * (lo + hi)
        lo, hi = (z, hi) if rate(z) > target else (lo, z)
    return 0.5 * (lo + hi)


def model_vector(model: dict) -> np.ndarray:
    """A skew-surge model as the BLEND_QUANTILES of its sample followed by MODEL_FIELDS."""
    return np.concatenate([np.quantile(model["sorted"], BLEND_QUANTILES), [model[k] for k in MODEL_FIELDS]])


def blended_model(vectors: np.ndarray, w: np.ndarray) -> dict:
    """The weighted quantile average of `model_vector` rows, GPD parameters averaged (w sums to 1)."""
    v = np.asarray(w, dtype=np.float64) @ np.asarray(vectors, dtype=np.float64)
    q = len(BLEND_QUANTILES)
    return {"sorted": v[:q], **{k: float(x) for k, x in zip(MODEL_FIELDS, v[q:])}}


def gtsm_jumps(g: np.ndarray) -> int:
    """Number of hourly jumps > SPIKE_M in a raw GTSM surge series (GTSM_QA_JUMPS marks it unusable)."""
    return int(np.sum(np.abs(np.diff(g)) > SPIKE_M))


def etc_sample(st: dict, g: np.ndarray, th: np.ndarray, years: np.ndarray) -> tuple[np.ndarray, int, dict, np.ndarray]:
    """Skew surges of the ETC fit, their number of years, QA fields and the despiked surge of one station.

    Cycles in years observed below YEAR_COVERAGE and, where `st` sets "tc_hours", cycles whose high
    water falls in those hours (the cyclone mask) are left out.
    """
    jumps = gtsm_jumps(g)
    g = despike(g)
    hw, h = high_waters(th, HW_PROMINENCE)
    skew = skew_surges(g + th, hw, h)
    cover = pd.Series(np.isfinite(skew)).groupby(years[hw]).mean()
    keep_years = cover.index[cover >= YEAR_COVERAGE]
    ok = np.isin(years[hw], keep_years) & np.isfinite(skew)
    tc_cycles = np.isin(hw, st["tc_hours"]) if st.get("tc_hours") is not None else np.zeros(len(hw), bool)
    qa = {"gtsm_jumps": jumps, "tc_masked_share": float(tc_cycles[ok].mean())}
    return skew[ok & ~tc_cycles], len(keep_years), qa, g


def shape_profile(st: dict, g: np.ndarray, th: np.ndarray, years: np.ndarray) -> tuple[int, np.ndarray]:
    """GTSM jump count and SHAPE_GRID profile log-likelihood of a station's declustered ETC excesses."""
    sample, _, qa, _ = etc_sample(st, g, th, years)
    return qa["gtsm_jumps"], profile_loglik(cluster_excesses(sample)[1], SHAPE_GRID)


def station_surge_model(st: dict, g: np.ndarray, th: np.ndarray, years: np.ndarray) -> tuple[dict, dict, dict, np.ndarray]:
    """Row fields, raw and gauge-corrected skew-surge models and the despiked surge of one station.

    `g`: hourly GTSM surge residual (m, NaN missing); `th`: the station's hourly FES tide on the same
    axis. `st` may set "tc_hours" (`etc_sample`), "pooled_shape" as a fixed GPD shape,
    "shape_cap" as an upper bound on the shape, "r" as a fixed ratio in place of `station_ratio`
    ("r_idw", "r_covariate"), and "surge_offset_m" adds a gauge offset to the positive skew surges
    in place of the ratio.
    """
    row = {"station": st["station"], "atlas": st["atlas"], "mhws_m": st["mhws_m"]}
    sample, n_years, qa, g = etc_sample(st, g, th, years)
    row.update(qa)
    pooled = st.get("pooled_shape")
    model = surge_model(sample, n_years, max_shape=st.get("shape_cap"),
                        shape=pooled if pooled is not None and np.isfinite(pooled) else None)
    if "surge_offset_m" in st:
        corrected = shifted(model, st["surge_offset_m"])
    else:
        row["r"] = st["r"] if "r" in st else station_ratio(st, model)
        corrected = scaled(model, row["r"])
    row.update({"n_years": n_years, "gpd_shape": model["shape"], "gpd_shape_mle": model["shape_mle"],
                "gpd_scale": model["scale"], "theta": model["theta"]})
    return row, model, corrected, g


def rp_levels(model: dict | None, corrected: dict, t10: np.ndarray, tc_levels: np.ndarray | None) -> dict:
    """ETC (raw and corrected) and total RP levels (m) of skew-surge models on the 10-min tide t10.

    `tc_levels`: COAST-RP_TC levels at RPS (m above MSL), added as a rate; None for no TC part.
    `model` None leaves out the raw ETC levels.
    """
    v, w, cyc = tide_peaks(t10, STEP_MIN / 60.0, HW_PROMINENCE)

    def etc_rate(m):
        return lambda z: cyc * m["theta"] * float(np.sum(w * exceedance(m, z - v)))
    tc = _tc_rate(tc_levels) if tc_levels is not None else (lambda z: 0.0)
    lo, hi = float(v.min()), float(v.max()) + 20.0
    out = {}
    for rp, target in zip(RPS, annual_rate(RPS)):
        if model is not None:
            out[f"etc_raw_rp{rp}_m"] = _solve(etc_rate(model), target, lo, hi)
        out[f"etc_rp{rp}_m"] = _solve(etc_rate(corrected), target, lo, hi)
        out[f"rp{rp}_m"] = z = _solve(lambda x: etc_rate(corrected)(x) + tc(x), target, lo, hi)
        out[f"tc_dominant_rp{rp}"] = bool(tc(z) > etc_rate(corrected)(z))
    return out


def station_product(st: dict, g: np.ndarray, th: np.ndarray, t10: np.ndarray,
                    years: np.ndarray) -> tuple[dict, np.ndarray, list, np.ndarray]:
    """RP levels (row), hydrographs (RP, N_STEPS), their sources, the corrected `model_vector` and the
    surge parts the hydrographs use (`station_hydrographs`).

    `t10`: the station's FES tide, 10-min over one nodal cycle; `g`, `th`, `years` and the `st` keys
    as in `station_surge_model`, plus "tc_scale" / "tc_shift_m" applied to the COAST-RP_TC levels
    (m above MSL) before they become a rate.
    """
    row, model, corrected, g = station_surge_model(st, g, th, years)
    jumps = row["gtsm_jumps"]
    row.update(rp_levels(model, corrected, t10, tc_input_levels(st)))
    # GTSM's residual is numerically broken here (jumps of metres within an hour): COAST-RP's level
    row["level_source"] = "coast_rp" if jumps >= GTSM_QA_JUMPS else "product"
    if jumps >= GTSM_QA_JUMPS:
        for rp, z in zip(RPS, st["coast_rp"]):
            row[f"rp{rp}_m"] = float(z)
            row[f"etc_raw_rp{rp}_m"] = row[f"etc_rp{rp}_m"] = np.nan

    hyd, info, parts = station_hydrographs(st, g, th, t10, years, {rp: row[f"rp{rp}_m"] for rp in RPS},
                                           broken_surge=jumps >= GTSM_QA_JUMPS)
    return row, hyd, info, model_vector(corrected), parts


def station_hydrographs(st: dict, g: np.ndarray, th: np.ndarray, t10: np.ndarray, years: np.ndarray,
                        levels_m: dict, broken_surge: bool) -> tuple[np.ndarray, list, np.ndarray]:
    """Hydrographs (RP, N_STEPS) peaking at `levels_m` (RP -> m above MSL), their sources and surge parts.

    `g`: despiked hourly surge (m); `th`, `t10`, `years` as in `station_product`. The surge parts
    (RP, 2, N_STEPS) are the shape and the negative surge (m) each hydrograph adds to its tide window,
    for the coastline nodes (`node_hydrographs`). All NaN with fewer than MIN_EVENTS annual maxima.
    """
    hyd = np.full((len(RPS), N_STEPS), np.nan, dtype=np.float32)
    parts = np.full((len(RPS), 2, N_STEPS), np.nan, dtype=np.float32)
    info = []
    ev = annual_maximum_events(g + th, years, HALF_WINDOW_HR)
    if len(ev) < MIN_EVENTS:
        return hyd, info, parts
    centres = ev.centre.to_numpy()
    tide_at_peak = th[centres]
    hw10 = high_water_indices(t10)
    for j, rp in enumerate(RPS):
        sel = rp_event_selection(ev.rp_yr.to_numpy(), rp)
        sel = sel if len(sel) >= 2 else np.arange(len(ev))
        tide_level = float(np.median(tide_at_peak[sel]))
        tide_win = high_water_window(t10, hw10, tide_level, HALF_WINDOW_HR, tolerance_m=TIDE_WINDOW_TOLERANCE_M,
                                     reference_idx=TIDE_WINDOW_REFERENCE_IDX)
        if tide_win.max() >= levels_m[rp]:
            tide_win = high_water_window(t10, hw10, tide_level, HALF_WINDOW_HR, ceiling_m=levels_m[rp],
                                         tolerance_m=TIDE_WINDOW_TOLERANCE_M, reference_idx=TIDE_WINDOW_REFERENCE_IDX)
        negative_m = 0.0
        if broken_surge:
            shape, source = gaussian_shape(GAUSSIAN_HALF_WIDTH_HR, HALF_WINDOW_HR), "gtsm_qa_gaussian"
        else:
            try:
                shape, negative_m = smoothed_surge_parts(g, centres[sel], HALF_WINDOW_HR)
                source = "gtsm_events"
            except ValueError:  # every selected maximum is a spring tide with no positive surge
                shape, source = gaussian_shape(GAUSSIAN_HALF_WIDTH_HR, HALF_WINDOW_HR), "no_surge_gaussian"
        h = rp_hydrograph(tide_win + negative_m, shape, levels_m[rp])
        if source == "gtsm_events" and kinked(shape, h["amplitude_m"]):
            shape, negative_m = gaussian_shape(GAUSSIAN_HALF_WIDTH_HR, HALF_WINDOW_HR), 0.0
            h = rp_hydrograph(tide_win, shape, levels_m[rp])
            source = "kink_gaussian"
        hyd[j] = h["level"]
        parts[j, 0], parts[j, 1] = shape, negative_m
        info.append({"station": st["station"], "rp": rp, "half_window_hr": HALF_WINDOW_HR,
                     "tide_level_ratio": tide_level / st["mhws_m"], "n_events": len(sel), "shape_source": source})
    return hyd, info, parts


def station_hydrographs_at_levels(st: dict, g: np.ndarray, th: np.ndarray, t10: np.ndarray,
                                  years: np.ndarray) -> tuple[np.ndarray, list, np.ndarray]:
    """`station_hydrographs` of a station's raw GTSM surge `g` at the levels st["levels_m"] (RP -> m above MSL).

    Despiked, and a broken series (GTSM_QA_JUMPS) on the Gaussian, as in `station_product`.
    """
    return station_hydrographs(st, despike(g), th, t10, years, st["levels_m"],
                               broken_surge=gtsm_jumps(g) >= GTSM_QA_JUMPS)


def _station_hydrograph_task(args):
    results, failed = [], []
    for st, g, th, t10, years in station_records(*args):
        try:
            results.append((st["station"], *station_hydrographs_at_levels(st, g, th, t10, years)))
        except _STATION_ERRORS as err:
            failed.append((st["station"], _error_text(err)))
    return results, failed


def build_station_hydrographs(todo: list[dict], stores, bases: dict, hyd: np.ndarray, parts: np.ndarray,
                              workers: int, start: np.datetime64 = HOURLY_START) -> list:
    """Run `station_hydrographs_at_levels` for every station input in `todo`, writing hyd[row] and parts[row].

    `stores`, `bases` and `start` as in `station_records`. Returns the hydrograph info rows. Raises
    RuntimeError if any station fails: its levels came from the same series, so it had hydrographs.
    """
    tasks = [(todo[i:i + TASK_SIZE], _stores(stores), bases, start) for i in range(0, len(todo), TASK_SIZE)]
    info, failed = [], []
    with process_pool(workers) as pool:
        for k, (res, f) in enumerate(pool.map(_station_hydrograph_task, tasks)):
            failed += f
            for station, h, i, p in res:
                hyd[station], parts[station] = h, p
                info += i
            if k % 20 == 0:
                logger.info("  %d/%d station hydrographs", min((k + 1) * TASK_SIZE, len(todo)), len(todo))
    if failed:
        _report_failures(failed, "station", "have no hydrographs")
        raise RuntimeError(f"{len(failed)} station(s) with product levels failed their hydrographs")
    return info


def _station_task(args):
    results, failed = [], []
    for st, g, th, t10, years in station_records(*args):
        try:
            results.append(station_product(st, g, th, t10, years))
        except _STATION_ERRORS as err:
            failed.append((st["station"], _error_text(err)))
    return results, failed


def _stores(stores) -> list[str]:
    return [str(stores)] if isinstance(stores, (str, Path)) else [str(s) for s in stores]


def _profile_task(args):
    out, failed = [], []
    for st, g, th, _, years in station_records(*args, nodal=False):
        try:
            out.append((st["station"], *shape_profile(st, g, th, years)))
        except _STATION_ERRORS as err:
            failed.append((st["station"], _error_text(err)))
    return out, failed


def build_profiles(todo: list[dict], stores, bases: dict, workers: int,
                   start: np.datetime64 = HOURLY_START) -> pd.DataFrame:
    """GTSM jump count and SHAPE_GRID profile log-likelihood ("profile", array) per station input, by station.

    `stores`, `bases` and `start` as in `station_records`. A station whose numbers fail
    (_STATION_ERRORS) is logged and has no row.
    """
    tasks = [(todo[i:i + TASK_SIZE], _stores(stores), bases, start) for i in range(0, len(todo), TASK_SIZE)]
    rows, failed = [], []
    with process_pool(workers) as pool:
        for k, (res, f) in enumerate(pool.map(_profile_task, tasks)):
            rows += [{"station": s, "gtsm_jumps": j, "profile": p} for s, j, p in res]
            failed += f
            if k % 20 == 0:
                logger.info("  %d/%d station profiles", min((k + 1) * TASK_SIZE, len(todo)), len(todo))
    _report_failures(failed, "station", "have no shape profile")
    return pd.DataFrame(rows).set_index("station").sort_index()


def build_stations(todo: list[dict], stores, bases: dict, hyd: np.ndarray, workers: int,
                   models: np.ndarray | None = None, start: np.datetime64 = HOURLY_START,
                   parts: np.ndarray | None = None) -> tuple[list, list]:
    """Run `station_product` for every station input in `todo`, writing hyd[row] (and models[row], parts[row]) in place.

    `stores` (one store or several), `bases` and `start` as in `station_records`. A station whose
    numbers fail (_STATION_ERRORS) is logged and gets a row with only level_source
    FAILED_LEVEL_SOURCE and keeps NaN hydrographs.
    """
    tasks = [(todo[i:i + TASK_SIZE], _stores(stores), bases, start) for i in range(0, len(todo), TASK_SIZE)]
    rows, info, failed = [], [], []
    with process_pool(workers) as pool:
        for k, (res, f) in enumerate(pool.map(_station_task, tasks)):
            rows += [{"station": s, "level_source": FAILED_LEVEL_SOURCE} for s, _ in f]
            failed += f
            for row, h, i, vector, p in res:
                rows.append(row)
                info += i
                hyd[row["station"]] = h
                if models is not None:
                    models[row["station"]] = vector
                if parts is not None:
                    parts[row["station"]] = p
            if k % 20 == 0:
                logger.info("  %d/%d stations", min((k + 1) * TASK_SIZE, len(todo)), len(todo))
    _report_failures(failed, "station", f"take COAST-RP's levels (level_source {FAILED_LEVEL_SOURCE})")
    return rows, info


def _water_block_task(args) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    out = []
    for points, points_lonlat, cand, cand_lonlat, land, centre, half_km, k in args:
        water, rc = land_water_window(land, centre[0], centre[1], half_km, NODE_WATER_CELL_M, NODE_WATER_SUPERSAMPLE)
        i, d = k_nearest_through_water(water, NODE_WATER_CELL_M, rc(cand_lonlat), rc(points_lonlat), k,
                                       NODE_WATER_KM * 1000.0)
        out.append((points, cand[i], d / 1000.0))
    return out


def water_neighbours(points_lonlat: np.ndarray, station_lonlat: np.ndarray, land: np.ndarray, k: int,
                     workers: int) -> tuple[np.ndarray, np.ndarray]:
    """Each point's k nearest stations through water: (point, k) station rows and distances (km).

    Water lies outside the `land` polygons (lon/lat) on NODE_WATER_CELL_M cells, whose sub-cells keep
    channels of NODE_WATER_CELL_M / NODE_WATER_SUPERSAMPLE open. The points of one NODE_BLOCK_DEG block
    share a window reaching NODE_WATER_KM beyond the block, with one shortest-path search per station
    within NODE_WATER_KM of the block's points. Distances beyond NODE_WATER_KM, or with no water path,
    are inf.
    """
    nb = np.zeros((len(points_lonlat), k), dtype=np.int64)
    km = np.full((len(points_lonlat), k), np.inf)
    block = np.floor(points_lonlat / NODE_BLOCK_DEG).astype(np.int64)
    keys, inverse, counts = np.unique(block, axis=0, return_inverse=True, return_counts=True)
    groups = np.split(np.argsort(inverse.ravel(), kind="stable"), np.cumsum(counts)[:-1])
    tree = BallTree(np.radians(station_lonlat[:, ::-1]), metric="haversine")
    land = np.asarray(land)
    land_tree = STRtree(land)
    half_km = NODE_WATER_KM + NODE_BLOCK_DEG / 2 * KM_PER_DEG
    items = []
    for key, pts in zip(keys, groups):
        near = tree.query_radius(np.radians(points_lonlat[pts][:, ::-1]), r=NODE_WATER_KM / EARTH_RADIUS_KM)
        cand = np.unique(np.concatenate(near))
        if not cand.size:
            continue
        centre = (key + 0.5) * NODE_BLOCK_DEG
        window = box(*window_bounds(centre[0], centre[1], half_km))
        items.append([(pts, points_lonlat[pts], cand, station_lonlat[cand], land[land_tree.query(window)], centre,
                       half_km, k)])
    logger.info("Stations through water for %d points in %d blocks", len(points_lonlat), len(items))
    with process_pool(workers) as pool:
        for j, res in enumerate(pool.map(_water_block_task, items)):
            for pts, idx, d in res:
                nb[pts], km[pts] = idx, d
            if j % 500 == 0:
                logger.info("  %d/%d blocks", j + 1, len(items))
    return nb, km


def node_hydrographs(t10: np.ndarray, mhws_m: float, levels_m: np.ndarray, parts: np.ndarray,
                     ratios: np.ndarray, weights: np.ndarray, fallback_ratios: np.ndarray) -> np.ndarray:
    """Hydrographs (RP, N_STEPS) of a coastline node, peaking at its RP `levels_m` (RPS, m above MSL).

    As `station_hydrographs`, on the node's own 10-min tide `t10` (one nodal cycle). What a node has
    no record for comes from its stations at their IDW `weights`: the surge shape and negative surge
    (`parts`, (station, RP, 2, N_STEPS)) and the tide at the events' peaks as a share of MHWS
    (`ratios`, (station, RP)), applied to the node's own MHWS `mhws_m`. Stations without a
    hydrograph at a return period are left out; with none left, the Gaussian shape and
    `fallback_ratios` (RPS) stand in, as at a station without surge.
    """
    hyd = np.full((len(RPS), N_STEPS), np.nan, dtype=np.float32)
    hw10 = high_water_indices(t10)
    maxima = None
    for j, level in enumerate(levels_m):
        if not np.isfinite(level):
            continue
        has = np.isfinite(parts[:, j]).all(axis=(1, 2)) & np.isfinite(ratios[:, j])
        if has.any():
            w = weights[has] / weights[has].sum()
            shape, negative_m = np.einsum("k,kpt->pt", w, parts[has, j])
            ratio = float(w @ ratios[has, j])
        else:
            shape, negative_m = gaussian_shape(GAUSSIAN_HALF_WIDTH_HR, HALF_WINDOW_HR), 0.0
            ratio = float(fallback_ratios[j])
        tide_win = high_water_window(t10, hw10, ratio * mhws_m, HALF_WINDOW_HR, tolerance_m=TIDE_WINDOW_TOLERANCE_M,
                                     reference_idx=TIDE_WINDOW_REFERENCE_IDX)
        if tide_win.max() >= level:
            maxima = window_maxima(t10, HALF_WINDOW_HR) if maxima is None else maxima
            tide_win = high_water_window(t10, hw10, ratio * mhws_m, HALF_WINDOW_HR, ceiling_m=level, maxima=maxima,
                                         tolerance_m=TIDE_WINDOW_TOLERANCE_M, reference_idx=TIDE_WINDOW_REFERENCE_IDX)
        h = rp_hydrograph(tide_win + negative_m, shape, level)
        if kinked(shape, h["amplitude_m"]):
            h = rp_hydrograph(tide_win, gaussian_shape(GAUSSIAN_HALF_WIDTH_HR, HALF_WINDOW_HR), level)
        hyd[j] = h["level"]
    return hyd


def pack_hydrographs(levels_m: np.ndarray) -> np.ndarray:
    """Levels (m) as int16 millimetres (HYDROGRAPH_SCALE_M) for the hydrograph file; NaN -> HYDROGRAPH_FILL.

    Raises ValueError beyond +-32.767 m: no storm tide reaches that, so such a level is an error upstream.
    """
    mm = np.rint(np.asarray(levels_m, dtype=np.float64) / HYDROGRAPH_SCALE_M)
    finite = np.isfinite(mm)
    if finite.any() and np.abs(mm[finite]).max() > np.iinfo(np.int16).max:
        raise ValueError(f"hydrograph level {np.abs(levels_m[finite]).max():.2f} m beyond the file's int16 "
                         f"range (+-{np.iinfo(np.int16).max * HYDROGRAPH_SCALE_M:.3f} m)")
    return np.where(finite, mm, HYDROGRAPH_FILL).astype(np.int16)


def _node_tides(chunk: list[dict], bases: dict):
    for atlas in bases:
        nodes = [n for n in chunk if n["atlas"] == atlas]
        if not nodes:
            continue
        b = [np.load(p, mmap_mode="r") for p in bases[atlas][2:]]
        yield nodes, predict(b[0], b[1], np.vstack([n["hc"] for n in nodes]))


def _node_task(args) -> tuple[list[dict], list[tuple[int, np.ndarray]]]:
    chunk, models_path, bases, parts_path, ratios_path, fallback_ratios = args
    models = np.load(models_path, mmap_mode="r")
    parts = np.load(parts_path, mmap_mode="r") if parts_path else None
    ratios = np.load(ratios_path, mmap_mode="r") if ratios_path else None
    rows, hyd = [], []
    for nodes, t10_all in _node_tides(chunk, bases):
        for j, n in enumerate(nodes):
            m = blended_model(models[n["neighbours"]], n["weights"])
            row = {"node": n["node"], "gpd_shape": m["shape"], **rp_levels(None, m, t10_all[:, j], n["tc"])}
            rows.append(row)
            if parts is not None:
                nb = n["neighbours"]
                hyd.append((n["node"], node_hydrographs(t10_all[:, j], n["mhws_m"], np.array([row[f"rp{rp}_m"] for rp in RPS]),
                                                        parts[nb], ratios[nb], n["weights"], fallback_ratios)))
    return rows, hyd


def build_nodes(todo: list[dict], models_path: Path, bases: dict, workers: int, parts_path: Path | None = None,
                ratios_path: Path | None = None, hyd: np.ndarray | None = None) -> pd.DataFrame:
    """RP levels (m above local MSL) at the coastline nodes in `todo`, indexed by node; with `hyd`, their
    hydrographs too, packed into hyd[node] (node, RP, N_STEPS; `pack_hydrographs`).

    Each node: "node", "hc" (its corrected FES constants), "atlas", "neighbours" (rows of the
    `models_path` array of station `model_vector`s), "weights" (summing to 1), "tc" (COAST-RP_TC
    levels at RPS, or None), and for hydrographs "mhws_m" (the MHWS of its corrected tide).
    `parts_path` / `ratios_path`: the stations' surge parts (station, RP, 2, N_STEPS) and tide-at-peak
    shares of MHWS (station, RP) (`node_hydrographs`).
    """
    paths = (str(parts_path), str(ratios_path)) if hyd is not None else (None, None)
    fallback = np.nanmedian(np.load(ratios_path), axis=0) if hyd is not None else None
    tasks = [(todo[i:i + TASK_SIZE], str(models_path), bases, *paths, fallback) for i in range(0, len(todo), TASK_SIZE)]
    rows = []
    with process_pool(workers) as pool:
        for k, (res, node_hyd) in enumerate(pool.map(_node_task, tasks)):
            rows += res
            for node, h in node_hyd:
                hyd[node] = pack_hydrographs(h)
            if k % 200 == 0:
                logger.info("  %d/%d nodes", min((k + 1) * TASK_SIZE, len(todo)), len(todo))
    return pd.DataFrame(rows).set_index("node").sort_index()


def _node_hydrograph_task(args) -> list[tuple[int, np.ndarray]]:
    chunk, bases, parts_path, ratios_path, fallback_ratios = args
    parts, ratios = np.load(parts_path, mmap_mode="r"), np.load(ratios_path, mmap_mode="r")
    return [(n["node"], node_hydrographs(t10_all[:, j], n["mhws_m"], n["levels_m"], parts[n["neighbours"]],
                                         ratios[n["neighbours"]], n["weights"], fallback_ratios))
            for nodes, t10_all in _node_tides(chunk, bases) for j, n in enumerate(nodes)]


def build_node_hydrographs(todo: list[dict], bases: dict, workers: int, parts_path: Path, ratios_path: Path,
                           hyd: np.ndarray) -> None:
    """Hydrographs of the coastline nodes in `todo` at their levels, packed into hyd[node] (`pack_hydrographs`).

    Each node as in `build_nodes` without "tc", plus "levels_m" (RPS, m above local MSL).
    """
    fallback = np.nanmedian(np.load(ratios_path), axis=0)
    tasks = [(todo[i:i + TASK_SIZE], bases, str(parts_path), str(ratios_path), fallback)
             for i in range(0, len(todo), TASK_SIZE)]
    with process_pool(workers) as pool:
        for k, node_hyd in enumerate(pool.map(_node_hydrograph_task, tasks)):
            for node, h in node_hyd:
                hyd[node] = pack_hydrographs(h)
            if k % 200 == 0:
                logger.info("  %d/%d node hydrographs", min((k + 1) * TASK_SIZE, len(todo)), len(todo))


def fes2022_ok_gauges(pairs: pd.DataFrame, mhws_gauge: np.ndarray, mhws_fes: np.ndarray) -> np.ndarray:
    """(lon, lat) of the gauges where FES2022's MHWS is within FES2022_OK_M of the gauge's own."""
    ok = np.abs(mhws_fes - mhws_gauge) <= FES2022_OK_M
    return pairs.loc[ok, ["lon", "lat"]].to_numpy(dtype=float)


def export_levels(lev: pd.DataFrame, coast_rp_path: Path, dest: Path, nodes: pd.DataFrame | None = None) -> None:
    """Write the levels in COAST-RP's layout (stations, order, coordinates, storm_tide_rp_XXXX).

    Stations without a product level keep COAST-RP's (`level_source` coast_rp, or
    FAILED_LEVEL_SOURCE where the station's build raised). The coastline `nodes`
    (lon, lat, atlas, gpd_shape, rp*_m, FLAG_COLUMNS) follow the COAST-RP stations, station_id
    "node_<n>". The FLAG_COLUMNS are written as int8 0/1. RP1 is not produced.
    """
    coast = xr.open_dataset(coast_rp_path)
    assert len(lev) == coast.sizes["stations"] and (lev.station_id.to_numpy() == coast.station_id.values.astype(str)).all()
    source = lev.level_source.fillna("coast_rp").to_numpy(dtype=object)
    data = {}
    for rp in RPS:
        z = lev[f"rp{rp}_m"].to_numpy(dtype=np.float64)
        fallback = coast[f"storm_tide_rp_{rp:04d}"].values.astype(np.float64)
        missing = ~np.isfinite(z)
        source[missing & (source != FAILED_LEVEL_SOURCE)] = "coast_rp"
        data[f"storm_tide_rp_{rp:04d}"] = ("stations", np.where(missing, fallback, z),
                                           {"units": "m", "long_name": f"storm tide, return period {rp} y",
                                            "vertical_reference": "local mean sea level"})
    data["level_source"] = ("stations", source.astype(str))
    for col in ("r", "atlas", "gpd_shape"):
        data[col] = ("stations", lev[col].to_numpy())
    for col in FLAG_COLUMNS:
        data[col] = ("stations", lev[col].to_numpy(dtype=np.int8))
    ds = xr.Dataset(data, coords={"station_id": ("stations", coast.station_id.values),
                                  "station_x_coordinate": ("stations", coast.station_x_coordinate.values),
                                  "station_y_coordinate": ("stations", coast.station_y_coordinate.values)},
                    attrs={"title": "GFM storm-tide return levels", "source": "src/storm_tide_product.py",
                           "return_periods_y": list(RPS)})
    coast.close()
    n_nodes = 0 if nodes is None else len(nodes)
    if n_nodes:
        node_data = {name: ("stations", nodes[f"rp{rp}_m"].to_numpy(dtype=np.float64), data[name][2])
                     for rp in RPS for name in [f"storm_tide_rp_{rp:04d}"]}
        node_data.update({"level_source": ("stations", np.full(n_nodes, NODE_LEVEL_SOURCE)),
                          "r": ("stations", np.full(n_nodes, np.nan)), "atlas": ("stations", nodes.atlas.to_numpy()),
                          "gpd_shape": ("stations", nodes.gpd_shape.to_numpy()),
                          **{col: ("stations", nodes[col].to_numpy(dtype=np.int8)) for col in FLAG_COLUMNS}})
        node_ds = xr.Dataset(node_data, coords={
            "station_id": ("stations", np.array([f"node_{n}" for n in nodes.index])),
            "station_x_coordinate": ("stations", nodes.lon.to_numpy()),
            "station_y_coordinate": ("stations", nodes.lat.to_numpy())})
        ds = xr.concat([ds.assign_coords(station_id=ds.station_id.astype(str)), node_ds], dim="stations",
                       combine_attrs="override")
    tmp = dest.with_suffix(".nc.part")
    ds.to_netcdf(tmp)
    tmp.replace(dest)
    logger.info("%s: %d stations, %d with COAST-RP levels, %d coastline nodes",
                dest.name, len(lev), int((source == "coast_rp").sum()), n_nodes)


def export_hydrographs(lev: pd.DataFrame, hyd: np.ndarray, dest: Path, nodes: pd.DataFrame | None = None,
                       node_hyd: np.ndarray | None = None) -> None:
    """Write `storm_tide_hydrograph` (stations, return_period, time): 10-min steps over
    +-HALF_WINDOW_HR around the peak at time 0, m above local MSL as int16 millimetres
    (`pack_hydrographs`), all NaN at a point without hydrographs (`event_volume.load_coast_hg`,
    `build_coast_forcing.read_hydrographs`). The coastline `nodes` (lon, lat) and their packed
    hydrographs `node_hyd` follow the stations, station_id "node_<n>", as in `export_levels`. A chunk
    holds one return period, as every reader takes one.
    """
    n_nodes = 0 if nodes is None else len(nodes)
    half = hyd.shape[2] // 2
    ids = list(lev.station_id.astype(str)) + ([f"node_{n}" for n in nodes.index] if n_nodes else [])
    lon = np.concatenate([lev.lon.to_numpy(dtype=float), nodes.lon.to_numpy(dtype=float) if n_nodes else []])
    lat = np.concatenate([lev.lat.to_numpy(dtype=float), nodes.lat.to_numpy(dtype=float) if n_nodes else []])
    ds = xr.Dataset(coords={"station_id": ("stations", np.array(ids, dtype=object)),
                            "station_x_coordinate": ("stations", lon), "station_y_coordinate": ("stations", lat),
                            "return_period": list(RPS),
                            "time": (np.arange(-half, half + 1) * np.timedelta64(600, "s")).astype("timedelta64[ns]")},
                    attrs={"title": "GFM per-RP storm-tide hydrographs", "source": "src/storm_tide_product.py"})
    tmp = dest.with_suffix(".nc.part")
    ds.to_netcdf(tmp)
    with netCDF4.Dataset(tmp, "a") as nc:
        var = nc.createVariable(GENERATOR_VARIABLE, "i2", ("stations", "return_period", "time"), zlib=True,
                                complevel=1, chunksizes=(min(128, len(ids)), 1, hyd.shape[2]),
                                fill_value=HYDROGRAPH_FILL)
        var.setncatts({"units": "m", "vertical_reference": "local mean sea level", "scale_factor": HYDROGRAPH_SCALE_M,
                       "add_offset": 0.0, "coordinates": "station_id station_x_coordinate station_y_coordinate"})
        var.set_auto_maskandscale(False)
        block = 4096
        for i in range(0, len(lev), block):
            packed = pack_hydrographs(hyd[i:i + block])
            var[i:i + len(packed)] = packed
        for i in range(0, n_nodes, block):
            packed = np.asarray(node_hyd[i:i + block])
            var[len(lev) + i:len(lev) + i + len(packed)] = packed
    tmp.replace(dest)
    logger.info("%s: %d stations and %d coastline nodes x %d return periods x %d steps", dest.name, len(lev), n_nodes,
                len(RPS), hyd.shape[2])
