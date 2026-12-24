"""Storm-tide RP levels and per-RP hydrographs at the COAST-RP stations from GTSM-ERA5, FES and gauges.

ETC levels: skew surges of the GTSM-ERA5 surge residual (RECORD_START-2024) on the hourly FES
tide, a GPD on their declustered tail, positive skew surges scaled by r (1 unless SURGE_RATIO),
convolved with the FES high waters of one nodal cycle (`skew_surge`). The GPD shape is pooled:
each station takes the shape that maximises the summed profile likelihood of the stations within
POOL_KM (`pooled_shapes`), the scale is its own. Both POOL_KM and IDW_RADIUS_KM count over sea
(`neighbours_within`). At stations with a COAST-RP_TC part, cycles
within TC_MASK_KM / TC_MASK_HR of an IBTrACS tropical storm leave the ETC fit (`tc_hours`).
With SURGE_RATIO, r is the inverse-distance mean, within IDW_RADIUS_KM, of the GESLA gauges' ratio of gauge to
GTSM skew surge at RATIO_RP, both built as at a station (`gauge_ratios`; TC-dominated gauges too, their
r cyclone-masked; at least MIN_NEIGHBOURS); with fewer, the gauges' power law of r in the station's own GTSM skew
surge at RATIO_RP (`ratio_covariate`: r falls as the surge grows, the large ratios sit where
GTSM's surge is a decimetre). Atlas: FES2022, FES2014 where
`tide_prediction.consistent_version_flag` fires.
TC: COAST-RP_TC's levels, raised by one shift fitted over the TC-dominated gauges of all basins
(COAST-RP_TC is low at the gauges; `loo_basin_fit` gives the out-of-basin check), become an annual exceedance rate added to the ETC rate, as COAST-RP
combines its own two parts. RP levels solve rate(z) = -ln(1 - 1/RP), m above local MSL.
Flags (`station_flags`): tail_uncertain (GPD shape > TAIL_UNCERTAIN_SHAPE), tc_coast (a COAST-RP_TC
part), fallback_r (r from the covariate fallback).
Band (`level_band`): BAND_QUANTILES of the RP levels over BAND_BOOTSTRAPS resamples of the station's
years, each with a GPD shape drawn from the pooled profile likelihood (`pooled_shape_draws`) and, with
SURGE_RATIO, r drawn from the gauges' leave-one-out error (`ratio_log_sd`); the TC part and the tide are held.
Wave setup (WAVE_SETUP): where a station has an ERA5 wave cell, a second model is fitted to its
setup skew surges, r x S (S > 0) + SETUP_FRACTION x Hs at each high water (`setup_sample`), with a GPD shape
pooled from their own profiles as the surge shape is. A station or node takes the quantile blend
(1 - e) x surge model + e x setup model, e its wave exposure: the storm directions of the setup series'
extremes times the point's fetch factor per direction (`wave_setup.exposure`). The setup is thus part of
the surge and its hydrograph; the band blends the two models' offsets alike. TC levels carry no setup.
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
from scipy.stats import FitError, genpareto
from shapely import STRtree, box
from sklearn.neighbors import BallTree

from along_water import (
    COAST_WATER_CELL_M, COAST_WATER_SUPERSAMPLE, LAND_SIMPLIFY_DEG, along_water_distances, k_nearest_through_water,
    land_water_window, read_land_polygons, window_bounds)
from event_volume import GENERATOR_VARIABLE
from gesla import extract_record
from gtsm_series import load_series, station_series
from process_pool import process_pool
from skew_surge import (
    LEVEL_SEARCH_M, SPIKE_M, annual_rate, cluster_excesses, despike, etc_rate, level_at_rate, profile_loglik, scaled, shifted, skew_level, skew_surges, surge_model, tide_peaks, total_level)
from storm_tide_hydrograph import (
    STEPS_PER_HR, SURGE_SEARCH_HR, annual_maximum_events, gaussian_shape, high_water_window,
    median_surge_parts, rp_event_selection, rp_hydrograph, shape_kink, window_maxima)
from tide_prediction import (
    FES2022_OK_M, HOURLY_END, HOURLY_START, NODAL_START, RECORD_FIRST_YEAR, RECORD_START, STEP_MIN, YEAR_COVERAGE, fit_constants, hour_years,
    levels, on_hourly_grid, predict, remove_annual_means)
from earth import EARTH_RADIUS_KM, KM_PER_DEG
from tide_statistics import high_waters
from wave_setup import SETUP_FRACTION, station_wave, storm_directions

logger = logging.getLogger(__name__)

RPS = (2, 5, 10, 25, 50, 100, 250, 500, 1000)
# Gauges
GAUGE_GTSM_KM = 10.0  # gauge to its GTSM station
SAME_STATION_KM = 0.1  # COAST-RP / COAST-RP_TC rows of one station
MIN_YEARS = 15  # years covered by both the gauge and GTSM for a ratio; also the gauges' record span
RATIO_RP = 10
# Gauge-ratio choices: production's value, then the alternative after "|". The first three
# act when gauges/gauges.parquet is built (delete it to rebuild the ratios), the last two on every run.
RATIO_STATION_TIDE = True  # GTSM side on the station tide at the gauge (atlas x tide factor) | False: FES2022 there
RATIO_POOLED_SHAPE = True  # both sides fit the pooled GPD shape at the gauge | False: each side its own shape
RATIO_TC_MASK = True  # cyclone mask on both sides where a station would mask | False: every cycle
RATIO_CALIBRATE_TC = True  # TC-dominated gauges calibrate station r (their r is ETC-only) | False: left out
RATIO_IDW_POWER = 1  # station r weights its gauges by 1 / d**RATIO_IDW_POWER
# Skew surge relative to each year's mean sea level, at the stations and on both sides of r: the gauges lose
# their annual means (datum shifts, sea-level rise), so GTSM's go too | False: GTSM keeps them (r then
# compares a demeaned gauge with GTSM that is not). Acts on every GTSM read (`record_surge`).
DEMEAN_GTSM = True
# Neighbours of r's IDW and of the shape pool: within IDW_RADIUS_KM / POOL_KM along the shortest path over sea
# (Collings et al., 2026): water outside the land polygons on SEA_CELL_M cells, channels of
# SEA_CELL_M / SEA_SUPERSAMPLE kept open, one window per SEA_BLOCK_DEG block | False: great circle.
# Leave-one-out at 727 gauges: mean |ln r error| 0.1353 over sea, 0.1338 great circle (difference within its
# 95 % bootstrap interval); the pooled shape moves > 0.05 at 849 of 23,205 stations.
SPREAD_OVER_SEA = True
# Wave setup on the skew surge where a station has an ERA5 wave cell, scaled by the point's exposure
# (`wave_setup`; TODO #169 decisions: 20 % of Hs, no de-shoaling) | False: surge only.
WAVE_SETUP = True
# Gauge surge ratio r on the positive GTSM skew surges (`station_ratio`) | False: r = 1. Off: GESLA is
# spatially skewed and its skew surges carry local effects (wave setup, harbour response) that GTSM and
# the setup model do not share. The gauge ratios are still built (gauges/gauges.parquet) for the studies.
SURGE_RATIO = False
SEA_CELL_M, SEA_SUPERSAMPLE, SEA_BLOCK_DEG = 2000.0, 4, 2.0
# Stations
IDW_RADIUS_KM = 400.0  # leave-one-out MAE of r hardly changes between 250 and 1000 km
MIN_NEIGHBOURS = 3
GTSM_QA_JUMPS = 5  # hourly residual jumps > SPIKE_M that mark a station's GTSM series unusable
EARLY_YEARS = (1950, 1978)  # the GTSM store before the main one (gtsm_series.FOLDERS)
# cache stem of the hourly tide basis over the record; from HOURLY_START it is the hourly basis itself
RECORD_BASIS = "hourly" if RECORD_START == HOURLY_START else f"record_{RECORD_FIRST_YEAR}"
# GPD shape pooling (studies/boundary_forcing/open_guesses.py pooled_shape): change of a station's shape
# between 1979-2024 and 1950-2024, p90, 0.16 alone, 0.08 at 300 km, 0.05 at 1000 km; gauge scores do not
# depend on the radius; 400 km is Collings et al.'s (2024) pooling radius
SHAPE_GRID = np.round(np.arange(-0.5, 0.805, 0.01), 2)
# Level band: whole calendar years resampled (a storm's clusters stay together), the years laid out
# BAND_YEAR_BLOCK_HR apart so that no cluster spans two resampled years
BAND_BOOTSTRAPS = 1000
BAND_QUANTILES = (0.05, 0.95)
BAND_SEED = 0
BAND_YEAR_BLOCK_HR = 8784 + 96 + 1
ANNUAL_MAX_YEARS = np.arange(RECORD_FIRST_YEAR, int(str(HOURLY_END)[:4]))
# |ln r error| median -> standard deviation of a normal ln r error
MAD_TO_SD = 1.4826
POOL_KM = 400.0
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
# A gauge's own GPD shape on 15-20 years with one or two hurricanes runs to ~1 and puts RP100 metres above
# anything observed (Settlement Point 1.13: 9.3 m from a 1.75 m maximum); Collings et al. (2024) cap at 0.35
REFERENCE_MAX_SHAPE = 0.35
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
NODE_WATER_CELL_M, NODE_WATER_SUPERSAMPLE = COAST_WATER_CELL_M, COAST_WATER_SUPERSAMPLE
NODE_BLOCK_DEG = 1.0  # one water window per block: 6,186 blocks, ~50 nodes each
NODE_LAND_SIMPLIFY_DEG = LAND_SIMPLIFY_DEG
# The hydrograph file stores millimetres as int16 (+-32.767 m); a node per coastline cell makes float32 ~14 GB.
HYDROGRAPH_SCALE_M = 0.001
# Coarser int16 steps for a source with higher levels (hydrograph_scale_m); the file records its step.
HYDROGRAPH_SCALES_M = (0.001, 0.002, 0.005, 0.01)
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


def _ratio_site(site: dict, records: Path, loaded: list, bases: dict) -> dict | None:
    data = np.load(records / f"{site['file_name']}.npz")
    idx, z = on_hourly_grid(data["t"], data["z"], RECORD_START)
    if len(idx) == 0:
        return None
    b22, b = bases["fes2022"], bases[site["atlas"]]
    n_hours = b22[0].shape[0]
    tide_gauge, tide = predict(b22[0], b22[1], site["hc_gauge"]), predict(b[0], b[1], site["hc"])
    obs = np.full(n_hours, np.nan)
    obs[idx] = remove_annual_means(idx, z, RECORD_START)
    g = record_surge(loaded, site["gtsm_index"], n_hours, RECORD_START)
    years = hour_years(np.arange(n_hours), RECORD_START)
    st = {"pooled_shape": site["pooled_shape"], "tc_hours": site["tc_hours"]}
    # the gauge's residual on its own tide and GTSM on the station tide, through the same sample as a station
    sides = {"gauge": etc_sample(st, obs - tide_gauge, tide_gauge, years), "gtsm": etc_sample(st, g, tide, years)}
    common = np.intersect1d(sides["gauge"]["years"], sides["gtsm"]["years"])
    if len(common) < MIN_YEARS:
        return None
    level = {}
    for name, s in sides.items():
        keep = np.isin(s["year"], common)
        level[name] = skew_level(fit_surge_model(st, s["skew"][keep], s["hw"][keep], len(common)), RATIO_RP)
    # The COAST-RP_TC shift's reference: every cycle (a TC-dominated gauge's extremes are its cyclones), own
    # shape up to REFERENCE_MAX_SHAPE, on the gauge's 10-min nodal tide as a station's levels are
    open_side = etc_sample({}, obs - tide_gauge, tide_gauge, years) if site["tc_hours"] is not None else sides["gauge"]
    keep = np.isin(open_side["year"], common)
    model = surge_model(open_side["skew"][keep], open_side["hw"][keep], len(common), max_shape=REFERENCE_MAX_SHAPE)
    reference = total_level(model, *tide_peaks(predict(b22[2], b22[3], site["hc_gauge"]), STEP_MIN / 60.0),
                            REFERENCE_RP)
    return {"file_name": site["file_name"], "n_years": len(common), "first_year": int(common[0]),
            "last_year": int(common[-1]), "skew_gauge_m": level["gauge"], "skew_gtsmfes_m": level["gtsm"],
            "ratio_fes": level["gauge"] / level["gtsm"] if sides["gtsm"]["qa"]["gtsm_jumps"] < GTSM_QA_JUMPS else np.nan, "ratio_shape": site["pooled_shape"],
            "gauge_jumps": sides["gauge"]["qa"]["gtsm_jumps"], "gtsm_jumps": sides["gtsm"]["qa"]["gtsm_jumps"],
            "tc_masked_share": sides["gtsm"]["qa"]["tc_masked_share"], f"gauge_rp{REFERENCE_RP}_m": reference}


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
    sites, records, stores, bases = args
    loaded = _load_stores(stores, RECORD_START)
    record_bases = {a: tuple(np.load(p, mmap_mode="r") for p in paths) for a, paths in bases.items()}
    rows, failed = [], []
    for site in sites:
        try:
            r = _ratio_site(site, Path(records), loaded, record_bases)
        except _STATION_ERRORS as err:
            failed.append((site["file_name"], _error_text(err)))
            continue
        if r is not None:
            rows.append(r)
    return rows, failed


def gauge_ratios(sites: list[dict], records: Path, stores, bases: dict, workers: int) -> pd.DataFrame:
    """ratio_fes = gauge / GTSM skew surge at RATIO_RP per gauge, both sides built as at a station.

    Sites: file_name, gtsm_index, hc_gauge (the gauge's harmonic constants on FES2022's
    constituents), atlas and hc (the station tide at the gauge: atlas x tide factor), pooled_shape
    and tc_hours (the cyclone mask, or None), as for a station input. Both sides take
    `etc_sample` (despiked residual, years covered by both, cyclone mask) and `fit_surge_model`
    (the pooled shape): r scales exactly the skew surges a station fits. `stores` and `bases` as in
    `station_records`, on the record axis from RECORD_START. ratio_fes is NaN where GTSM's residual has
    GTSM_QA_JUMPS (a station there takes COAST-RP's levels); the gauge's residual is despiked only. A gauge whose numbers fail (_STATION_ERRORS) is logged and left out.
    """
    chunks = [(sites[i:i + TASK_SIZE // 2], str(records), _stores(stores), bases)
              for i in range(0, len(sites), TASK_SIZE // 2)]
    rows, failed = [], []
    with process_pool(workers) as pool:
        for k, (r, f) in enumerate(pool.map(_ratio_task, chunks)):
            rows += r
            failed += f
            logger.info("  %d/%d gauges", min((k + 1) * (TASK_SIZE // 2), len(sites)), len(sites))
    _report_failures(failed, "gauge", "have no ratio")
    return pd.DataFrame(rows).set_index("file_name")


def calibration_gauges(gauges: pd.DataFrame) -> pd.DataFrame:
    """Gauges with a ratio that calibrate station r: not TC-dominated unless RATIO_CALIBRATE_TC."""
    return gauges[(gauges.calibrate | RATIO_CALIBRATE_TC) & np.isfinite(gauges.ratio_fes)]


def station_ratios(stations: pd.DataFrame, gauges: pd.DataFrame, land=None, workers: int = 1,
                   leave_out=None) -> pd.DataFrame:
    """IDW gauge ratio per station within IDW_RADIUS_KM; NaN below MIN_NEIGHBOURS gauges.

    Distances over sea where `land` polygons are given (`neighbours_within`), else great circle.
    `leave_out`: per station, the index label of a gauge it does without (leave-one-out).
    """
    cal = calibration_gauges(gauges)
    idx, dist = neighbours_within(cal[["lon", "lat"]].to_numpy(dtype=float),
                                  stations[["lon", "lat"]].to_numpy(dtype=float), IDW_RADIUS_KM, land, workers)
    ratio = cal.ratio_fes.to_numpy()
    r, n = np.full(len(stations), np.nan), np.zeros(len(stations), dtype=int)
    for k, (i, d) in enumerate(zip(idx, dist)):
        if leave_out is not None:
            keep = cal.index[i] != leave_out[k]
            i, d = i[keep], d[keep]
        n[k] = len(i)
        if len(i) >= MIN_NEIGHBOURS:
            w = 1.0 / np.maximum(d, 1.0) ** RATIO_IDW_POWER
            r[k] = float(np.sum(w * ratio[i]) / w.sum())
    return pd.DataFrame({"r_idw": r, "r_neighbours": n}, index=stations.index)


def ratio_loo_errors(gauges: pd.DataFrame, land=None, workers: int = 1) -> pd.DataFrame:
    """lon, lat, ln(r predicted without the gauge / gauge r) and fallback (covariate r) per calibration gauge."""
    cal = calibration_gauges(gauges)
    loo = station_ratios(cal[["lon", "lat"]], gauges, land, workers, leave_out=cal.index.to_numpy())
    pred = loo.r_idw.to_numpy().copy()
    fallback = ~np.isfinite(pred)
    for k in np.flatnonzero(fallback):
        name = cal.index[k]
        slope, intercept = ratio_covariate(gauges.drop(index=name))
        pred[k] = np.exp(intercept + slope * np.log(cal.skew_gtsmfes_m.iloc[k]))
    return pd.DataFrame({"lon": cal.lon.to_numpy(), "lat": cal.lat.to_numpy(),
                         "log_err": np.log(pred / cal.ratio_fes.to_numpy()), "fallback": fallback}, index=cal.index)


def ratio_covariate(gauges: pd.DataFrame) -> tuple[float, float]:
    """(slope, intercept) of ln r against ln S10 over the calibration gauges.

    S10: the gauge's GTSM-on-FES skew surge at RATIO_RP (m). Least squares in log-log space.
    """
    cal = calibration_gauges(gauges)
    cal = cal[cal.skew_gtsmfes_m > 0]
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


def pooled_shapes(lonlat: np.ndarray, profiles: np.ndarray, query: np.ndarray, radius_km: float = POOL_KM,
                  land=None, workers: int = 1) -> np.ndarray:
    """GPD shape (SHAPE_GRID) maximising the summed `profiles` of the points within radius_km of each query.

    `profiles`: (point, SHAPE_GRID) profile log-likelihoods (`shape_profile`). NaN where no point is near.
    Distances over sea where `land` polygons are given (`neighbours_within`), else great circle.
    """
    near, _ = neighbours_within(lonlat, query, radius_km, land, workers)
    return np.array([SHAPE_GRID[np.argmax(profiles[j].sum(axis=0))] if len(j) else np.nan for j in near])


def effective_count(annual_max: np.ndarray) -> float:
    """Independent stations in a pool: n / (1 + (n - 1) rho), rho the mean correlation of their annual maxima.

    `annual_max`: (station, year), NaN where missing; pairs share >= 10 years or are left out of rho.
    Stations on the same storms carry less information on the shape than n independent ones (the
    design effect of correlated samples, Kish 1965).
    """
    n = len(annual_max)
    if n < 2:
        return float(n)
    rho = pd.DataFrame(annual_max.T).corr(min_periods=10).to_numpy()
    off = rho[~np.eye(n, dtype=bool)]
    mean_rho = float(np.clip(np.nanmean(off), 0.0, 1.0)) if np.isfinite(off).any() else 1.0
    return n / (1.0 + (n - 1) * mean_rho)


def pooled_shape_draws(lonlat: np.ndarray, profiles: np.ndarray, annual_max: np.ndarray, query: np.ndarray,
                       radius_km: float = POOL_KM, land=None, workers: int = 1
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pooled shape (as `pooled_shapes`), SHAPE_GRID draw probabilities and the pool's effective count per query.

    The draw probabilities are the summed profile likelihood scaled to `effective_count` stations,
    exp(n_eff / n x (L - max L)), normalised; NaN rows where no point is near.
    """
    near, _ = neighbours_within(lonlat, query, radius_km, land, workers)
    shape = np.full(len(query), np.nan)
    probs = np.full((len(query), len(SHAPE_GRID)), np.nan)
    n_eff = np.full(len(query), np.nan)
    for k, j in enumerate(near):
        if not len(j):
            continue
        total = profiles[j].sum(axis=0)
        shape[k] = SHAPE_GRID[np.argmax(total)]
        n_eff[k] = effective_count(annual_max[j])
        w = np.exp(n_eff[k] / len(j) * (total - total.max()))
        probs[k] = w / w.sum()
    return shape, probs, n_eff


def ratio_log_sd(gauge_lonlat: np.ndarray, gauge_log_err: np.ndarray, gauge_fallback: np.ndarray,
                 query: np.ndarray, query_fallback: np.ndarray, radius_km: float = IDW_RADIUS_KM) -> np.ndarray:
    """Standard deviation of ln r per query from the gauges' leave-one-out ln r errors.

    MAD_TO_SD x the median |error| of the gauges within radius_km (great circle) that predicted r as the
    query does (IDW, or the covariate where `query_fallback`); the median over all such gauges where none is near.
    """
    out = np.full(len(query), np.nan)
    tree = BallTree(np.radians(gauge_lonlat[:, ::-1]), metric="haversine")
    near = tree.query_radius(np.radians(query[:, ::-1]), r=radius_km / EARTH_RADIUS_KM)
    err = np.abs(gauge_log_err)
    for fallback in (False, True):
        same = (gauge_fallback == fallback) & np.isfinite(err)
        overall = float(np.median(err[same])) if same.any() else np.nan
        for k in np.flatnonzero(query_fallback == fallback):
            j = near[k][same[near[k]]]
            out[k] = np.median(err[j]) if not fallback and len(j) else overall
    return MAD_TO_SD * out


def _sea_block_task(args) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    queries, query_lonlat, cand, cand_lonlat, land, centre, half_km, radius_km = args
    water, rc = land_water_window(land, centre[0], centre[1], half_km, SEA_CELL_M, SEA_SUPERSAMPLE)
    km = along_water_distances(water, SEA_CELL_M, rc(query_lonlat), rc(cand_lonlat), radius_km * 1000.0) / 1000.0
    return queries, cand, km <= radius_km, km


def spread_land(land_path) -> np.ndarray | None:
    """OSM land polygons of `land_path` for `neighbours_within`; None (great circle) where SPREAD_OVER_SEA is off."""
    return read_land_polygons(land_path, (-180.0, -90.0, 180.0, 90.0)) if SPREAD_OVER_SEA else None


def neighbours_within(source_lonlat: np.ndarray, query_lonlat: np.ndarray, radius_km: float, land=None,
                      workers: int = 1) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per query, the sources within radius_km: (source rows, km) lists, as BallTree.query_radius.

    Great circle where `land` is None or SPREAD_OVER_SEA is off. Otherwise the shortest path over the water
    outside the `land` polygons (lon/lat; `along_water`), searched within the great-circle candidates: the
    queries of one SEA_BLOCK_DEG block share a window reaching radius_km beyond the block. A query or
    source on land is snapped to the nearest water cell; sources with no water path are left out.
    """
    tree = BallTree(np.radians(source_lonlat[:, ::-1]), metric="haversine")
    idx, rad = tree.query_radius(np.radians(query_lonlat[:, ::-1]), r=radius_km / EARTH_RADIUS_KM,
                                 return_distance=True)
    if land is None or not SPREAD_OVER_SEA:
        return list(idx), [r * EARTH_RADIUS_KM for r in rad]
    out_i = [np.zeros(0, dtype=np.int64)] * len(query_lonlat)
    out_d = [np.zeros(0)] * len(query_lonlat)
    block = np.floor(query_lonlat / SEA_BLOCK_DEG).astype(np.int64)
    keys, inverse, counts = np.unique(block, axis=0, return_inverse=True, return_counts=True)
    groups = np.split(np.argsort(inverse.ravel(), kind="stable"), np.cumsum(counts)[:-1])
    land = np.asarray(land)
    land_tree = STRtree(land)
    half_km = radius_km + SEA_BLOCK_DEG / 2 * KM_PER_DEG
    items = []
    for key, queries in zip(keys, groups):
        cand = np.unique(np.concatenate([idx[q] for q in queries]))
        if not cand.size:
            continue
        centre = (key + 0.5) * SEA_BLOCK_DEG
        window = box(*window_bounds(centre[0], centre[1], half_km))
        items.append((queries, query_lonlat[queries], cand, source_lonlat[cand], land[land_tree.query(window)],
                      centre, half_km, radius_km))
    logger.info("Neighbours over sea within %g km of %d points in %d blocks", radius_km, len(query_lonlat), len(items))
    with process_pool(workers) as pool:
        for queries, cand, near, km in pool.map(_sea_block_task, items):
            for j, q in enumerate(queries):
                out_i[q], out_d[q] = cand[near[j]], km[j][near[j]]
    return out_i, out_d


def station_flags(gpd_shape, has_tc, fallback_r) -> pd.DataFrame:
    """FLAG_COLUMNS (bool) from the GPD shape, a COAST-RP_TC part and r from the covariate fallback."""
    return pd.DataFrame(dict(zip(FLAG_COLUMNS, (np.asarray(gpd_shape, dtype=float) > TAIL_UNCERTAIN_SHAPE,
                                                np.asarray(has_tc, dtype=bool), np.asarray(fallback_r, dtype=bool)))))


def record_times() -> np.ndarray:
    """Hourly axis of the station record, RECORD_START to the end of the tide basis."""
    return np.arange(RECORD_START, HOURLY_END, np.timedelta64(1, "h"))


def record_stores(early: Path, main: Path) -> tuple[Path, ...]:
    """GTSM surge stores of the record: the EARLY_YEARS store only when RECORD_START precedes the main one."""
    return (early, main) if RECORD_START < HOURLY_START else (main,)


def _load_stores(stores, start: np.datetime64) -> list:
    loaded = []
    for store in stores:
        st_tab, time, series = load_series(Path(store))
        t = time.to_numpy().astype("datetime64[s]")
        idx = (t - np.datetime64(start, "s")) // np.timedelta64(3600, "s")
        idx = np.where(t.astype(np.int64) % 3600 == 0, idx, -1)
        loaded.append((dict(zip(st_tab.gtsm_index, range(len(st_tab)))), idx.astype(int), series))
    return loaded


def record_surge(loaded: list, gtsm_index: int, n_hours: int, start: np.datetime64) -> np.ndarray:
    """GTSM surge residual of one output point on the hourly axis from `start` (m), NaN where missing.

    With DEMEAN_GTSM each calendar year's mean is removed, as from a gauge record.
    """
    g = np.full(n_hours, np.nan)
    for pos, idx, series in loaded:
        keep = (idx >= 0) & (idx < n_hours)
        g[idx[keep]] = station_series(series, pos[gtsm_index])[keep]
    if DEMEAN_GTSM:
        hours = np.flatnonzero(np.isfinite(g))
        g[hours] = remove_annual_means(hours, g[hours], start)
    return g


def station_records(chunk: list[dict], stores, bases: dict, start: np.datetime64 = HOURLY_START, nodal: bool = True):
    """Yield (station input, surge, hourly tide, 10-min tide, years) per station of `chunk`.

    `stores`: GTSM surge stores (`gtsm_series`) joined on the hourly axis from `start`, whose length
    is the hourly basis's in `bases` (atlas -> hourly re, hourly im, 10-min re, 10-min im). The
    10-min tide is None with nodal=False. With WAVE_SETUP, an input with "wave_row" >= 0 gains its hourly ERA5
    series on the same axis from the stores st["wave_stores"] (variable -> path; `wave_setup.station_wave`):
    "swh" (Hs, m) and "mwd" (mean wave direction, degrees from).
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
        years = hour_years(np.arange(n_hours), start)
        for j, st in enumerate(sts):
            g = record_surge(loaded, st["gtsm_index"], n_hours, start)
            if WAVE_SETUP and st.get("wave_row", -1) >= 0:
                st = {**st, **{name: station_wave(path, name, st["wave_row"], start, n_hours)
                               for name, path in st["wave_stores"].items()}}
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


def etc_sample(st: dict, g: np.ndarray, th: np.ndarray, years: np.ndarray) -> dict:
    """Skew surges of the ETC fit of one series: skew, hw (hour index), year (of each kept cycle),
    years (the years kept), qa and g (the despiked surge).

    Cycles in years observed below YEAR_COVERAGE and, where `st` sets "tc_hours", cycles whose high
    water falls in those hours (the cyclone mask) are left out.
    """
    jumps = gtsm_jumps(g)
    g = despike(g)
    hw = high_waters(th, 3600.0)
    # the hourly crest, not a refined one: total and tide maxima then share the same sampling offset
    skew = skew_surges(g + th, hw, th[hw])
    cover = pd.Series(np.isfinite(skew)).groupby(years[hw]).mean()
    keep_years = cover.index[cover >= YEAR_COVERAGE]
    ok = np.isin(years[hw], keep_years) & np.isfinite(skew)
    tc_cycles = np.isin(hw, st["tc_hours"]) if st.get("tc_hours") is not None else np.zeros(len(hw), bool)
    fit = ok & ~tc_cycles
    return {"skew": skew[fit], "hw": hw[fit], "year": years[hw][fit], "years": keep_years.to_numpy(), "g": g,
            "qa": {"gtsm_jumps": jumps, "tc_masked_share": float(tc_cycles[ok].mean())}}


def fit_surge_model(st: dict, sample: np.ndarray, hw: np.ndarray, n_years: int) -> dict:
    """`surge_model` with st's "pooled_shape" (fixed where finite) and "shape_cap"."""
    pooled = st.get("pooled_shape")
    return surge_model(sample, hw, n_years, max_shape=st.get("shape_cap"),
                       shape=pooled if pooled is not None and np.isfinite(pooled) else None)


def setup_sample(sample: dict, r: float, hs: np.ndarray) -> dict:
    """The skew surges of `sample` (`etc_sample`) with wave setup: r x S (S > 0) + SETUP_FRACTION x Hs.

    `hs`: hourly Hs (m) on the sample's hour axis, taken at each high water; cycles without Hs are left
    out. Keeps "raw_skew" (S) and "hs_hw" for resampling r (`level_band`).
    """
    hs_hw = hs[sample["hw"]]
    ok = np.isfinite(hs_hw)
    raw = sample["skew"][ok]
    return {"skew": np.where(raw > 0, r * raw, raw) + SETUP_FRACTION * hs_hw[ok], "hw": sample["hw"][ok],
            "year": sample["year"][ok], "years": sample["years"], "raw_skew": raw, "hs_hw": hs_hw[ok]}


def setup_shape_profile(st: dict, g: np.ndarray, th: np.ndarray,
                        years: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SHAPE_GRID profile log-likelihood, ANNUAL_MAX_YEARS maxima and storm directions of a station's setup skew surges.

    The storm directions (`wave_setup.storm_directions`) are those of the high waters above the GPD
    threshold of the setup series, which set its extremes. `st` needs "swh" and "mwd" (`station_records`)
    and its r inputs (`_station_fit`).
    """
    row, _, _, s = _station_fit(st, g, th, years)
    ss = setup_sample(s, row["r"], st["swh"])
    amax = pd.Series(ss["skew"]).groupby(ss["year"]).max().reindex(ANNUAL_MAX_YEARS).to_numpy(dtype=float)
    u, x, _ = cluster_excesses(ss["skew"], ss["hw"])
    tail = ss["skew"] > u
    return profile_loglik(x, SHAPE_GRID), amax, storm_directions(st["mwd"][ss["hw"][tail]], ss["hs_hw"][tail])


def shape_profile(st: dict, g: np.ndarray, th: np.ndarray, years: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
    """GTSM jump count, SHAPE_GRID profile log-likelihood of a station's declustered ETC excesses and
    the annual maxima of its ETC skew surges over ANNUAL_MAX_YEARS (NaN where a year is not kept)."""
    s = etc_sample(st, g, th, years)
    amax = pd.Series(s["skew"]).groupby(s["year"]).max().reindex(ANNUAL_MAX_YEARS).to_numpy(dtype=float)
    return s["qa"]["gtsm_jumps"], profile_loglik(cluster_excesses(s["skew"], s["hw"])[1], SHAPE_GRID), amax


def station_surge_model(st: dict, g: np.ndarray, th: np.ndarray, years: np.ndarray) -> tuple[dict, dict, dict, np.ndarray]:
    """Row fields, raw and gauge-corrected skew-surge models and the despiked surge of one station.

    `g`: hourly GTSM surge residual (m, NaN missing); `th`: the station's hourly FES tide on the same
    axis. `st` may set "tc_hours" (`etc_sample`), "pooled_shape" and "shape_cap" (`fit_surge_model`),
    "r" as a fixed ratio in place of `station_ratio` ("r_idw", "r_covariate"), and "surge_offset_m"
    adds a gauge offset to the positive skew surges in place of the ratio.
    """
    row, model, corrected, s = _station_fit(st, g, th, years)
    return row, model, corrected, s["g"]


def _station_fit(st: dict, g: np.ndarray, th: np.ndarray, years: np.ndarray) -> tuple[dict, dict, dict, dict]:
    row = {"station": st["station"], "atlas": st["atlas"], "mhws_m": st["mhws_m"]}
    s = etc_sample(st, g, th, years)
    row.update(s["qa"])
    n_years = len(s["years"])
    model = fit_surge_model(st, s["skew"], s["hw"], n_years)
    if "surge_offset_m" in st:
        corrected = shifted(model, st["surge_offset_m"])
    else:
        row["r"] = st["r"] if "r" in st else station_ratio(st, model)
        corrected = scaled(model, row["r"])
    row.update({"n_years": n_years, "gpd_shape": model["shape"], "gpd_shape_mle": model["shape_mle"],
                "gpd_scale": model["scale"], "theta": model["theta"]})
    return row, model, corrected, s


def _setup_fit(st: dict, sample: dict, r: float | None) -> tuple[dict | None, dict | None]:
    # the setup model needs Hs and the pooled setup shape; a gauge offset in place of r takes none
    if not WAVE_SETUP or "swh" not in st or "pooled_shape_setup" not in st or r is None:
        return None, None
    ss = setup_sample(sample, r, st["swh"])
    model = fit_surge_model({"pooled_shape": st["pooled_shape_setup"], "shape_cap": st.get("shape_cap")},
                            ss["skew"], ss["hw"], len(ss["years"]))
    return model, ss


def exposure_blend(surge: dict, setup: dict, e: float) -> dict:
    """The quantile blend (1 - e) x `surge` + e x `setup` of two skew-surge models (`blended_model`)."""
    return blended_model(np.vstack([model_vector(surge), model_vector(setup)]), np.array([1.0 - e, e]))


def rp_levels(model: dict | None, corrected: dict, t10: np.ndarray, tc_levels: np.ndarray | None) -> dict:
    """ETC (raw and corrected) and total RP levels (m) of skew-surge models on the 10-min tide t10.

    `tc_levels`: COAST-RP_TC levels at RPS (m above MSL), added as a rate; None for no TC part.
    `model` None leaves out the raw ETC levels.
    """
    peaks = tide_peaks(t10, STEP_MIN / 60.0)
    raw = etc_rate(model, *peaks) if model is not None else None
    etc = etc_rate(corrected, *peaks)
    tc = _tc_rate(tc_levels) if tc_levels is not None else (lambda z: 0.0)
    lo, hi = float(peaks[0].min()), float(peaks[0].max()) + LEVEL_SEARCH_M
    out = {}
    for rp, target in zip(RPS, annual_rate(RPS)):
        if raw is not None:
            out[f"etc_raw_rp{rp}_m"] = level_at_rate(raw, target, lo, hi)
        out[f"etc_rp{rp}_m"] = level_at_rate(etc, target, lo, hi)
        out[f"rp{rp}_m"] = z = level_at_rate(lambda x: etc(x) + tc(x), target, lo, hi)
        out[f"tc_dominant_rp{rp}"] = bool(tc(z) > etc(z))
    return out


def _gpd_sf(y: np.ndarray, shape: float, scale: float) -> np.ndarray:
    if abs(shape) < 1e-9:
        return np.exp(-np.maximum(y, 0.0) / scale)
    z = 1.0 + shape * np.maximum(y, 0.0) / scale
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(z > 0, z ** (-1.0 / shape), 0.0)


def _gpd_scale(x: np.ndarray, shape: float) -> float:
    """GPD scale MLE of excesses x at a fixed shape (golden section on log scale, as `profile_loglik`)."""
    lo = np.log(max(-shape * x.max() * (1 + 1e-9), 1e-4 * x.mean()) if shape < 0 else 1e-4 * x.mean())
    hi = np.log(20.0 * x.max())

    def loglik(log_scale):
        sc = np.exp(log_scale)
        z = 1.0 + shape * x / sc
        if (z <= 0).any():
            return -np.inf
        core = x / sc if shape == 0 else (1.0 + 1.0 / shape) * np.log(z)
        return -len(x) * log_scale - core.sum()

    golden = (np.sqrt(5.0) - 1.0) / 2.0
    for _ in range(60):
        c, d = hi - golden * (hi - lo), lo + golden * (hi - lo)
        lo, hi = (lo, d) if loglik(c) >= loglik(d) else (c, hi)
    return float(np.exp((lo + hi) / 2.0))


def _year_blocks(sample: dict) -> list[tuple[np.ndarray, np.ndarray, np.ndarray | None]]:
    year, hw = sample["year"], sample["hw"]
    skew = sample.get("raw_skew", sample["skew"])
    hs = sample.get("hs_hw")
    out = []
    for y in np.unique(year):
        k = year == y
        out.append((skew[k], hw[k] - hw[k].min(), None if hs is None else hs[k]))
    return out


def _levels_at_rates(rate, targets: np.ndarray, lo: float, hi: float) -> np.ndarray:
    lo, hi = np.full(len(targets), lo), np.full(len(targets), hi)
    for _ in range(50):
        z = 0.5 * (lo + hi)
        above = rate(z) > targets
        lo, hi = np.where(above, z, lo), np.where(above, hi, z)
    return 0.5 * (lo + hi)


def level_band(st: dict, sample: dict, r: float, t10: np.ndarray, tc_levels: np.ndarray | None,
               n_boot: int | None = None) -> dict:
    """rp{RP}_p05_m / rp{RP}_p95_m (BAND_QUANTILES) of the total RP levels over bootstrap resamples.

    Each resample draws the station's calendar years with replacement (`etc_sample` output `sample`),
    refits threshold, extremal index, body and GPD scale with a shape drawn from st["shape_probs"]
    (over SHAPE_GRID; the own MLE where absent), and scales the positive skew surges by r x exp(e),
    e ~ N(0, st["r_log_sd"]). The TC part (`tc_levels`) and the tide are held. Seeded per station.
    A `setup_sample` sample is resampled alike, its setup series rebuilt from S and Hs for each drawn r and
    refitted, the shape drawn from st["shape_probs_setup"].
    """
    n_boot = BAND_BOOTSTRAPS if n_boot is None else n_boot
    rng = np.random.default_rng([BAND_SEED, int(st["station"])])
    blocks = _year_blocks(sample)
    setup = "hs_hw" in sample
    probs = st.get("shape_probs_setup" if setup else "shape_probs")
    probs = probs if probs is not None and np.isfinite(probs).all() else None
    sd = st.get("r_log_sd", 0.0)
    sd = float(sd) if sd is not None and np.isfinite(sd) else 0.0
    v, w, cyc_tide = tide_peaks(t10, STEP_MIN / 60.0)
    tc = _tc_rate(tc_levels) if tc_levels is not None else None
    targets = annual_rate(RPS)
    lo, hi = float(v.min()), float(v.max()) + LEVEL_SEARCH_M
    n_years = len(blocks)
    out = np.full((n_boot, len(RPS)), np.nan)
    for b in range(n_boot):
        pick = rng.integers(0, n_years, n_years)
        skew = np.concatenate([blocks[i][0] for i in pick])
        hw = np.concatenate([blocks[i][1] + k * BAND_YEAR_BLOCK_HR for k, i in enumerate(pick)])
        if setup:
            shape = float(rng.choice(SHAPE_GRID, p=probs)) if probs is not None else None
            rb = r * float(np.exp(rng.normal(0.0, sd))) if sd > 0 else r
            series = (np.where(skew > 0, rb * skew, skew)
                      + SETUP_FRACTION * np.concatenate([blocks[i][2] for i in pick]))
            u, x, n_exc = cluster_excesses(series, hw)
            if len(x) < 2:
                continue
            shape = shape if shape is not None else float(genpareto.fit(x, floc=0)[0])
            srt, ub, scb = np.sort(series), u, _gpd_scale(x, shape)
        else:
            u, x, n_exc = cluster_excesses(skew, hw)
            if len(x) < 2:
                continue
            shape = float(rng.choice(SHAPE_GRID, p=probs)) if probs is not None else float(genpareto.fit(x, floc=0)[0])
            scale = _gpd_scale(x, shape)
            rb = r * float(np.exp(rng.normal(0.0, sd))) if sd > 0 else r
            srt = np.sort(np.where(skew > 0, rb * skew, skew))
            ub, scb = (u * rb if u > 0 else u), scale * rb
        theta, p_u = len(x) / n_exc, n_exc / len(skew)

        def rate(z, srt=srt, ub=ub, scb=scb, shape=shape, theta=theta, p_u=p_u):
            y = z[:, None] - v[None, :]
            body = 1.0 - np.searchsorted(srt, y, side="right") / len(srt)
            exc = np.where(y > ub, p_u * _gpd_sf(y - ub, shape, scb), body)
            etc = cyc_tide * theta * (w[None, :] * exc).sum(axis=1)
            return etc + (np.array([tc(float(zz)) for zz in z]) if tc is not None else 0.0)

        out[b] = _levels_at_rates(rate, targets, lo, hi)
    q = np.nanquantile(out, BAND_QUANTILES, axis=0)
    return {f"rp{rp}_p{round(p * 100):02d}_m": float(q[i, j]) for j, rp in enumerate(RPS)
            for i, p in enumerate(BAND_QUANTILES)}


def station_product(st: dict, g: np.ndarray, th: np.ndarray, t10: np.ndarray,
                    years: np.ndarray) -> tuple[dict, np.ndarray, list, np.ndarray, np.ndarray, np.ndarray]:
    """RP levels (row), hydrographs (RP, N_STEPS), their sources, the corrected and the setup `model_vector`
    and the surge parts the hydrographs use (`station_hydrographs`).

    `t10`: the station's FES tide, 10-min over one nodal cycle; `g`, `th`, `years` and the `st` keys
    as in `station_surge_model`, plus "tc_scale" / "tc_shift_m" applied to the COAST-RP_TC levels
    (m above MSL) before they become a rate. With "swh" and "pooled_shape_setup" (`_setup_fit`) the levels
    blend in the setup model at the exposure st["wave_exposure"] (`exposure_blend`; rp{RP}_no_setup_m keeps
    the surge-only ones); the setup vector is the corrected one where there is no setup model. With
    "shape_probs" the row also holds the `level_band` and its offsets from the surge-only and the setup
    levels (rp{RP}_p{q}_offset_m, rp{RP}_p{q}_setup_offset_m), for the nodes.
    """
    row, model, corrected, sample = _station_fit(st, g, th, years)
    g = sample["g"]
    jumps = row["gtsm_jumps"]
    tc = tc_input_levels(st)
    setup_model, setup = _setup_fit(st, sample, row.get("r")) if jumps < GTSM_QA_JUMPS else (None, None)
    e = float(st.get("wave_exposure", 0.0)) if setup_model is not None else 0.0
    row.update(rp_levels(model, corrected if e <= 0 else exposure_blend(corrected, setup_model, e), t10, tc))
    row["wave_exposure"] = e
    surge_only = setup_only = None
    if setup_model is not None:
        surge_only = rp_levels(None, corrected, t10, tc) if e > 0 else row
        setup_only = rp_levels(None, setup_model, t10, tc)
        row["setup_gpd_shape"] = setup_model["shape"]
        row.update({f"rp{rp}_no_setup_m": surge_only[f"rp{rp}_m"] for rp in RPS})
    if jumps < GTSM_QA_JUMPS and "shape_probs" in st and "surge_offset_m" not in st:
        band = level_band(st, sample, row["r"], t10, tc)
        base = surge_only if surge_only is not None else row
        band_setup = level_band(st, setup, row["r"], t10, tc) if setup_model is not None else None
        for col, z in band.items():
            rp = col.split("_")[0]
            offset = z - base[f"{rp}_m"]
            setup_offset = band_setup[col] - setup_only[f"{rp}_m"] if band_setup is not None else offset
            row[col] = z if e <= 0 else row[f"{rp}_m"] + (1.0 - e) * offset + e * setup_offset
            row[col.replace("_m", "_offset_m")], row[col.replace("_m", "_setup_offset_m")] = offset, setup_offset
    # GTSM's residual is numerically broken here (jumps of metres within an hour): COAST-RP's level
    row["level_source"] = "coast_rp" if jumps >= GTSM_QA_JUMPS else "product"
    if jumps >= GTSM_QA_JUMPS:
        for rp, z in zip(RPS, st["coast_rp"]):
            row[f"rp{rp}_m"] = float(z)
            row[f"etc_raw_rp{rp}_m"] = row[f"etc_rp{rp}_m"] = np.nan

    hyd, info, parts = station_hydrographs(st, g, th, t10, years, {rp: row[f"rp{rp}_m"] for rp in RPS},
                                           broken_surge=jumps >= GTSM_QA_JUMPS)
    vector = model_vector(corrected)
    return row, hyd, info, vector, model_vector(setup_model) if setup_model is not None else vector, parts


def station_hydrographs(st: dict, g: np.ndarray, th: np.ndarray, t10: np.ndarray, years: np.ndarray,
                        levels_m: dict, broken_surge: bool) -> tuple[np.ndarray, list, np.ndarray]:
    """Hydrographs (RP, N_STEPS) peaking at `levels_m` (RP -> m above MSL, NaN: none), sources and surge parts.

    The RP axis is `levels_m`'s keys in order (any RPs). `g`: despiked hourly surge (m); `th`, `t10`,
    `years` as in `station_product`. The surge parts (RP, 2, N_STEPS) are the shape and the negative
    surge (m) each hydrograph adds to its tide window, for the coastline nodes (`node_hydrographs`).
    All NaN with fewer than MIN_EVENTS annual maxima.
    """
    rps = tuple(levels_m)
    hyd = np.full((len(rps), N_STEPS), np.nan, dtype=np.float32)
    parts = np.full((len(rps), 2, N_STEPS), np.nan, dtype=np.float32)
    info = []
    ev = annual_maximum_events(g + th, years, HALF_WINDOW_HR)
    if len(ev) < MIN_EVENTS:
        return hyd, info, parts
    centres = ev.centre.to_numpy()
    tide_at_peak = th[centres]
    hw10 = high_waters(t10, STEP_MIN * 60.0)
    for j, rp in enumerate(rps):
        if not np.isfinite(levels_m[rp]):  # no level at this RP: no hydrograph, no surge parts
            continue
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
    *args, setup = args
    out, failed = [], []
    for st, g, th, _, years in station_records(*args, nodal=False):
        try:
            if not setup:
                out.append((st["station"], *shape_profile(st, g, th, years)))
            elif "swh" in st:
                out.append((st["station"], 0, *setup_shape_profile(st, g, th, years)))
        except _STATION_ERRORS as err:
            failed.append((st["station"], _error_text(err)))
    return out, failed


def build_profiles(todo: list[dict], stores, bases: dict, workers: int,
                   start: np.datetime64 = HOURLY_START, setup: bool = False) -> pd.DataFrame:
    """GTSM jump count, SHAPE_GRID profile log-likelihood ("profile") and annual maxima ("annual_max") per station.

    `stores`, `bases` and `start` as in `station_records`. With `setup`, of the setup skew surges
    (`setup_shape_profile`) of the stations with waves, the jump count 0, plus their "storm_directions".
    A station whose numbers fail
    (_STATION_ERRORS) is logged and has no row.
    """
    tasks = [(todo[i:i + TASK_SIZE], _stores(stores), bases, start, setup) for i in range(0, len(todo), TASK_SIZE)]
    rows, failed = [], []
    with process_pool(workers) as pool:
        for k, (res, f) in enumerate(pool.map(_profile_task, tasks)):
            rows += [{"station": s, "gtsm_jumps": j, "profile": p, "annual_max": a,
                      **({"storm_directions": d[0]} if d else {})} for s, j, p, a, *d in res]
            failed += f
            if k % 20 == 0:
                logger.info("  %d/%d station profiles", min((k + 1) * TASK_SIZE, len(todo)), len(todo))
    _report_failures(failed, "station", "have no shape profile")
    return pd.DataFrame(rows).set_index("station").sort_index()


def build_stations(todo: list[dict], stores, bases: dict, hyd: np.ndarray, workers: int,
                   models: np.ndarray | None = None, start: np.datetime64 = HOURLY_START,
                   parts: np.ndarray | None = None, setup_models: np.ndarray | None = None) -> tuple[list, list]:
    """Run `station_product` for every station input in `todo`, writing hyd[row] (and models[row], parts[row],
    setup_models[row]) in place.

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
            for row, h, i, vector, setup_vector, p in res:
                rows.append(row)
                info += i
                hyd[row["station"]] = h
                if models is not None:
                    models[row["station"]] = vector
                if setup_models is not None:
                    setup_models[row["station"]] = setup_vector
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
    """Hydrographs (RP, N_STEPS) of a coastline node, peaking at its RP `levels_m` (m above MSL).

    As `station_hydrographs`, on the node's own 10-min tide `t10` (one nodal cycle). What a node has
    no record for comes from its stations at their IDW `weights`: the surge shape and negative surge
    (`parts`, (station, RP, 2, N_STEPS)) and the tide at the events' peaks as a share of MHWS
    (`ratios`, (station, RP)), applied to the node's own MHWS `mhws_m`. Stations without a
    hydrograph at a return period are left out; with none left, the Gaussian shape and
    `fallback_ratios` (RP) stand in, as at a station without surge. `levels_m`, `parts`, `ratios`
    and `fallback_ratios` share one RP axis.
    """
    hyd = np.full((len(levels_m), N_STEPS), np.nan, dtype=np.float32)
    hw10 = high_waters(t10, STEP_MIN * 60.0)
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


def pack_hydrographs(levels_m: np.ndarray, scale_m: float = HYDROGRAPH_SCALE_M) -> np.ndarray:
    """Levels (m) as int16 steps of `scale_m` for the hydrograph file; NaN -> HYDROGRAPH_FILL.

    Raises ValueError beyond +-32767 steps (+-32.767 m at the product's 1 mm): no storm tide reaches
    that, so such a level is an error upstream.
    """
    steps = np.rint(np.asarray(levels_m, dtype=np.float64) / scale_m)
    finite = np.isfinite(steps)
    if finite.any() and np.abs(steps[finite]).max() > np.iinfo(np.int16).max:
        raise ValueError(f"hydrograph level {np.abs(levels_m[finite]).max():.2f} m beyond the file's int16 "
                         f"range (+-{np.iinfo(np.int16).max * scale_m:.3f} m)")
    return np.where(finite, steps, HYDROGRAPH_FILL).astype(np.int16)


def hydrograph_scale_m(max_abs_level_m: float) -> float:
    """Finest of HYDROGRAPH_SCALES_M whose int16 range holds `max_abs_level_m`."""
    for scale in HYDROGRAPH_SCALES_M:
        if max_abs_level_m <= np.iinfo(np.int16).max * scale:
            return scale
    raise ValueError(f"level {max_abs_level_m:.2f} m beyond every hydrograph file step {HYDROGRAPH_SCALES_M}")


def _node_tides(chunk: list[dict], bases: dict):
    for atlas in bases:
        nodes = [n for n in chunk if n["atlas"] == atlas]
        if not nodes:
            continue
        b = [np.load(p, mmap_mode="r") for p in bases[atlas][2:]]
        yield nodes, predict(b[0], b[1], np.vstack([n["hc"] for n in nodes]))


def node_model(models: np.ndarray, setup_models: np.ndarray | None, node: dict) -> tuple[dict, dict]:
    """(model, surge-only model) of a node: its stations' blend, the setup models in at node["wave_exposure"]."""
    nb, w = node["neighbours"], np.asarray(node["weights"], dtype=np.float64)
    surge = blended_model(models[nb], w)
    e = float(node.get("wave_exposure", 0.0))
    if setup_models is None or e <= 0:
        return surge, surge
    return blended_model(np.vstack([models[nb], setup_models[nb]]), np.concatenate([(1.0 - e) * w, e * w])), surge


def _node_task(args) -> tuple[list[dict], list[tuple[int, np.ndarray]]]:
    chunk, models_path, bases, parts_path, ratios_path, fallback_ratios, setup_path = args
    models = np.load(models_path, mmap_mode="r")
    setup_models = np.load(setup_path, mmap_mode="r") if setup_path else None
    parts = np.load(parts_path, mmap_mode="r") if parts_path else None
    ratios = np.load(ratios_path, mmap_mode="r") if ratios_path else None
    rows, hyd = [], []
    for nodes, t10_all in _node_tides(chunk, bases):
        for j, n in enumerate(nodes):
            m, surge = node_model(models, setup_models, n)
            row = {"node": n["node"], "gpd_shape": m["shape"], **rp_levels(None, m, t10_all[:, j], n["tc"])}
            if setup_models is not None:
                row["wave_exposure"] = float(n.get("wave_exposure", 0.0))
                no_setup = rp_levels(None, surge, t10_all[:, j], n["tc"]) if surge is not m else row
                row.update({f"rp{rp}_no_setup_m": no_setup[f"rp{rp}_m"] for rp in RPS})
            rows.append(row)
            if parts is not None:
                nb = n["neighbours"]
                hyd.append((n["node"], node_hydrographs(t10_all[:, j], n["mhws_m"], np.array([row[f"rp{rp}_m"] for rp in RPS]),
                                                        parts[nb], ratios[nb], n["weights"], fallback_ratios)))
    return rows, hyd


def build_nodes(todo: list[dict], models_path: Path, bases: dict, workers: int, parts_path: Path | None = None,
                ratios_path: Path | None = None, hyd: np.ndarray | None = None,
                setup_models_path: Path | None = None) -> pd.DataFrame:
    """RP levels (m above local MSL) at the coastline nodes in `todo`, indexed by node; with `hyd`, their
    hydrographs too, packed into hyd[node] (node, RP, N_STEPS; `pack_hydrographs`).

    Each node: "node", "hc" (its corrected FES constants), "atlas", "neighbours" (rows of the
    `models_path` array of station `model_vector`s), "weights" (summing to 1), "tc" (COAST-RP_TC
    levels at RPS, or None), and for hydrographs "mhws_m" (the MHWS of its corrected tide).
    `parts_path` / `ratios_path`: the stations' surge parts (station, RP, 2, N_STEPS) and tide-at-peak
    shares of MHWS (station, RP) (`node_hydrographs`). With `setup_models_path` (the stations' setup
    `model_vector`s) a node's "wave_exposure" blends them in (`node_model`), and rp{RP}_no_setup_m keeps
    its surge-only levels.
    """
    paths = (str(parts_path), str(ratios_path)) if hyd is not None else (None, None)
    fallback = np.nanmedian(np.load(ratios_path), axis=0) if hyd is not None else None
    setup = str(setup_models_path) if setup_models_path is not None else None
    tasks = [(todo[i:i + TASK_SIZE], str(models_path), bases, *paths, fallback, setup)
             for i in range(0, len(todo), TASK_SIZE)]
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
                           hyd: np.ndarray, scale_m: float = HYDROGRAPH_SCALE_M) -> None:
    """Hydrographs of the coastline nodes in `todo` at their levels, packed into hyd[node] (`pack_hydrographs`).

    Each node as in `build_nodes` without "tc", plus "levels_m" (RPS, m above local MSL).
    """
    fallback = np.nanmedian(np.load(ratios_path), axis=0)
    tasks = [(todo[i:i + TASK_SIZE], bases, str(parts_path), str(ratios_path), fallback)
             for i in range(0, len(todo), TASK_SIZE)]
    with process_pool(workers) as pool:
        for k, node_hyd in enumerate(pool.map(_node_hydrograph_task, tasks)):
            for node, h in node_hyd:
                hyd[node] = pack_hydrographs(h, scale_m)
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
                       node_hyd: np.ndarray | None = None, rps: tuple[int, ...] = RPS,
                       scale_m: float = HYDROGRAPH_SCALE_M) -> None:
    """Write `storm_tide_hydrograph` (stations, return_period, time): 10-min steps over
    +-HALF_WINDOW_HR around the peak at time 0, m above local MSL as int16 millimetres
    (`pack_hydrographs`), all NaN at a point without hydrographs (`event_volume.load_coast_hg`,
    `build_coast_forcing.read_hydrographs`). The coastline `nodes` (lon, lat) and their packed
    hydrographs `node_hyd` follow the stations, station_id "node_<n>", as in `export_levels`. A chunk
    holds one return period, as every reader takes one. `rps`: the return periods of hyd's axis 1;
    `scale_m`: the int16 step, that of the packed `node_hyd` too.
    """
    n_nodes = 0 if nodes is None else len(nodes)
    half = hyd.shape[2] // 2
    ids = list(lev.station_id.astype(str)) + ([f"node_{n}" for n in nodes.index] if n_nodes else [])
    lon = np.concatenate([lev.lon.to_numpy(dtype=float), nodes.lon.to_numpy(dtype=float) if n_nodes else []])
    lat = np.concatenate([lev.lat.to_numpy(dtype=float), nodes.lat.to_numpy(dtype=float) if n_nodes else []])
    ds = xr.Dataset(coords={"station_id": ("stations", np.array(ids, dtype=object)),
                            "station_x_coordinate": ("stations", lon), "station_y_coordinate": ("stations", lat),
                            "return_period": list(rps),
                            "time": (np.arange(-half, half + 1) * np.timedelta64(600, "s")).astype("timedelta64[ns]")},
                    attrs={"title": "GFM per-RP storm-tide hydrographs", "source": "src/storm_tide_product.py"})
    tmp = dest.with_suffix(".nc.part")
    ds.to_netcdf(tmp)
    with netCDF4.Dataset(tmp, "a") as nc:
        var = nc.createVariable(GENERATOR_VARIABLE, "i2", ("stations", "return_period", "time"), zlib=True,
                                complevel=1, chunksizes=(min(128, len(ids)), 1, hyd.shape[2]),
                                fill_value=HYDROGRAPH_FILL)
        var.setncatts({"units": "m", "vertical_reference": "local mean sea level", "scale_factor": scale_m,
                       "add_offset": 0.0, "coordinates": "station_id station_x_coordinate station_y_coordinate"})
        var.set_auto_maskandscale(False)
        block = 4096
        for i in range(0, len(lev), block):
            packed = pack_hydrographs(hyd[i:i + block], scale_m)
            var[i:i + len(packed)] = packed
        for i in range(0, n_nodes, block):
            packed = np.asarray(node_hyd[i:i + block])
            var[len(lev) + i:len(lev) + i + len(packed)] = packed
    tmp.replace(dest)
    logger.info("%s: %d stations and %d coastline nodes x %d return periods x %d steps", dest.name, len(lev), n_nodes,
                len(rps), hyd.shape[2])
