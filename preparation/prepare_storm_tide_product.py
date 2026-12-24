#!/usr/bin/env python3
"""Build the storm-tide product (RP levels + per-RP hydrographs at the COAST-RP stations) from raw inputs.

Entry point: run(config), via `python run_preparation.py storm_tide_product`; read when
boundary_conditions.storm_tide_source is gfm_product. run_hydrographs(config) (`--hydrographs-only`)
rebuilds only the hydrographs of a complete build, on its levels. Method: src/storm_tide_product.py and
studies/boundary_forcing/INPUT_ANALYSIS.md §8.4-8.5. Raw inputs: GESLA-4.1, GTSM-ERA5 surge residual,
FES2022 and FES2014, COAST-RP (+ _ETC, _TC), IBTrACS, OSM land polygons and, with stp.WAVE_SETUP, the
ERA5 wave cells, all from the data catalog.

Writes into storm_tide_product.cache_dir (~45 GB; may live off the data root) copies of raw
inputs and what depends on them alone: FES2022 decompressed, tide bases, GTSM series at the
stations and gauges (1950-1978 and 1979-2024 stores), GESLA records, FES constants and MHWS at
the stations and gauges, the coastline nodes and their FES constants and MHWS and their stations through water, the ERA5 Hs and
mean wave direction of the stations' wave cells (era5_swh_cells.npy, era5_mwd_cells.npy) and the fetch
factors per direction of stations and nodes (wave_fetch_factors.npz); deterministic, kept across runs. Into
boundary_conditions.storm_tide_product_dir (~3 GB):
  gauges/       gauge table (ratio, class, tidal MHWS), the tide-correction
                gauges (tide_gauges.parquet: short harmonic fits of every coastal GESLA site) and
                which of them reach each station, node and ratio gauge through water (tide_links_*.npz)
  stations.csv, shape_profiles.parquet (GPD profile likelihood per station, for the pooled
  shape), annual_max_skew.parquet (annual maxima of the ETC skew surges, for the pool's effective size), tc_shifts.csv and tc_shift_gauges.parquet (the COAST-RP_TC shift fit, its per-basin
  validation and its gauges, `tc_shift_fit`), levels.parquet, hydrographs.npy, hydrograph_info.parquet, surge_models.npy
  (stp.model_vector per station), surge_parts.npy and hydrograph_tide_ratios.npy (what the nodes' hydrographs
  take from the stations), with stp.WAVE_SETUP setup_shape_profiles.parquet, setup_annual_max_skew.parquet,
  setup_storm_directions.parquet and setup_models.npy (the setup skew surges' profiles, maxima, storm
  directions and models), node_levels.parquet, node_hydrographs.npy (int16 mm), and the two product files
  (boundaries.PRODUCT_*_FILENAME; each holds the stations, then the coastline nodes).
force=True (default) recomputes everything outside the cache, and the cached coastline nodes
(they follow the masks, which fix_ocean_mask edits in place, and the coastline seeding); the nodes'
FES constants, MHWS and stations are recomputed whenever the nodes (or stations) differ from theirs. Most of the run time is the GTSM
extraction (900 monthly files read in full) and the two passes over the stations (shape
profiles, then levels and hydrographs).
"""

from __future__ import annotations

import functools
import logging
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.sparse import load_npz, save_npz
from sklearn.neighbors import BallTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from boundaries import PRODUCT_HYDROGRAPHS_FILENAME, PRODUCT_LEVELS_FILENAME  # noqa: E402
from coastline_nodes import coastline_nodes  # noqa: E402
from config_utils import load_data_catalog  # noqa: E402
from gesla import FIRST_YEAR, coastal_sites  # noqa: E402
from gtsm_series import extract_series, gtsm_stations  # noqa: E402
from process_pool import available_cpus  # noqa: E402
import storm_tide_product as stp  # noqa: E402
import tide_correction as tc  # noqa: E402
import tide_prediction as tp  # noqa: E402
import wave_setup as ws  # noqa: E402

logger = logging.getLogger(__name__)

NODE_FIELDS = ("atlas", "tide_factor", "tide_gauges", "nearest_station_km", "stations_through_water")
# What a hydrograph rebuild takes as given from the build whose levels it keeps; it fails if its caches
# no longer reproduce them.
STATION_FIELDS = ("atlas", "mhws_m", "tide_factor", "tide_gauges")
REPRODUCED_RTOL = 1e-9


class _Paths:
    def __init__(self, root: Path, cache: Path):
        self.root = root
        self.cache = cache
        self.fes2022 = self.cache / "fes2022"
        self.bases = {
            "fes2022": (self.cache / "fes2022_hourly_re.npy", self.cache / "fes2022_hourly_im.npy",
                        self.cache / "fes2022_nodal_re.npy", self.cache / "fes2022_nodal_im.npy"),
            "fes2014": (self.cache / "fes2014_hourly_re.npy", self.cache / "fes2014_hourly_im.npy",
                        self.cache / "fes2014_nodal_re.npy", self.cache / "fes2014_nodal_im.npy"),
        }
        # the stations' hourly tide spans their whole record (stp.record_times); the gauges' 1979-2024
        self.station_bases = {a: (self.cache / f"{a}_{stp.RECORD_BASIS}_re.npy",
                                  self.cache / f"{a}_{stp.RECORD_BASIS}_im.npy", *b[2:])
                              for a, b in self.bases.items()}
        self.gtsm_stations = self.cache / "gtsm_surge_stations"
        self.gtsm_stations_early = self.cache / "gtsm_surge_stations_{}_{}".format(*stp.EARLY_YEARS)
        self.gtsm_gauges = self.cache / "gtsm_surge_gauges"
        self.gtsm_gauges_early = self.cache / "gtsm_surge_gauges_{}_{}".format(*stp.EARLY_YEARS)
        self.records = self.cache / f"gesla_{FIRST_YEAR}"
        self.gauges = root / "gauges"
        self.tide_gauges = self.gauges / "tide_gauges.parquet"
        self.tide_links_stations = self.gauges / "tide_links_stations.npz"
        self.tide_links_nodes = self.gauges / "tide_links_nodes.npz"
        self.tide_links_gauges = self.gauges / "tide_links_gauges.npz"
        self.stations = root / "stations.csv"
        self.constants = self.cache / "fes_constants.npz"
        self.mhws = self.cache / "fes_mhws.npz"
        self.gauge_fes_constants = self.cache / "gauge_fes_constants.npz"
        self.gauge_fes_mhws = self.cache / "gauge_fes_mhws.npz"
        self.levels = root / "levels.parquet"
        self.hydrographs = root / "hydrographs.npy"
        self.info = root / "hydrograph_info.parquet"
        self.coastline_nodes = self.cache / "coastline_nodes.parquet"
        self.node_constants = self.cache / "node_fes_constants.npz"
        self.node_mhws = self.cache / "node_fes_mhws.npz"
        self.node_water_stations = self.cache / "node_water_stations.npz"
        self.surge_models = root / "surge_models.npy"
        self.surge_parts = root / "surge_parts.npy"
        self.tide_ratios = root / "hydrograph_tide_ratios.npy"
        self.node_levels = root / "node_levels.parquet"
        self.node_hydrographs = root / "node_hydrographs.npy"
        self.shape_profiles = root / "shape_profiles.parquet"
        self.annual_maxima = root / "annual_max_skew.parquet"
        self.tc_shifts = root / "tc_shifts.csv"
        self.tc_shift_gauges = root / "tc_shift_gauges.parquet"
        self.wave_stores = {name: self.cache / f"era5_{name}_cells.npy" for name in ws.WAVE_SCALES}
        self.wave_cells = self.cache / "era5_wave_cells.csv"
        self.fetch_factors = self.cache / "wave_fetch_factors.npz"
        self.setup_storm_directions = root / "setup_storm_directions.parquet"
        self.setup_profiles = root / "setup_shape_profiles.parquet"
        self.setup_annual_maxima = root / "setup_annual_max_skew.parquet"
        self.setup_models = root / "setup_models.npy"


def _store_covers(store: Path, gtsm_index) -> bool:
    """Whether a GTSM surge store exists and holds every output point of `gtsm_index`."""
    if not (store / "series.npy").exists():
        return False
    return set(np.asarray(gtsm_index).tolist()) <= set(pd.read_parquet(store / "stations.parquet").gtsm_index.tolist())


def _bases(models: dict, paths: _Paths, atlases) -> None:
    for atlas in atlases:
        h_re, h_im, n_re, n_im = paths.bases[atlas]
        tp.cached_basis(models[atlas], tp.hourly_times(), h_re, h_im)
        tp.cached_basis(models[atlas], stp.record_times(), *paths.station_bases[atlas][:2])
        # FES2014's 10-min basis only feeds MHWS and the high-water peaks: float32 is ample
        tp.cached_basis(models[atlas], tp.nodal_times(), n_re, n_im, np.float64 if atlas == "fes2022" else np.float32)


def gauge_pairs(gesla_dir: Path, gtsm_dir: Path, paths: _Paths, coast_rp: Path, gtsm_lonlat: np.ndarray, model22,
                workers: int) -> tuple[pd.DataFrame, np.ndarray]:
    """The GESLA gauges with their GTSM point, station class and tidal MHWS, and their harmonic constants.

    Constants (gauge, constituent) are fitted on the hourly FES2022 basis, Sa/Ssa zeroed (gauges/gauge_constants.npz
    keeps them with FES2022's). Writes the gauges' GESLA records and GTSM series into the cache.
    """
    paths.gauges.mkdir(parents=True, exist_ok=True)
    logger.info("GESLA sites and records")
    pairs = stp.pair_gauges(coastal_sites(gesla_dir, stp.MIN_YEARS), gtsm_lonlat, coast_rp)
    records = stp.extract_gauge_records(gesla_dir, pairs, paths.records, workers)
    pairs["good_years"] = records.good_years.reindex(pairs.file_name).to_numpy()
    pairs["station_class"] = stp.gauge_station_class(pairs, coast_rp.parent).to_numpy()
    pairs["calibrate"] = pairs.station_class != "tc_dominated"
    for store in stp.record_stores(paths.gtsm_gauges_early, paths.gtsm_gauges):
        years = stp.EARLY_YEARS if store == paths.gtsm_gauges_early else None
        if not _store_covers(store, pairs.gtsm_index):
            logger.info("GTSM surge %s at %d gauges", "-".join(map(str, years)) if years else "from 1979",
                        pairs.gtsm_index.nunique())
            extract_series(gtsm_dir, pairs.gtsm_index.to_numpy(), store, workers, years=years)
    logger.info("Gauge tides: harmonic fits and FES2022 at the gauges")
    h_re, h_im, n_re, n_im = paths.bases["fes2022"]
    hc_gauge = stp.fit_gauge_tides(pairs, paths.records, (h_re, h_im), workers)
    hc_fes = tp.grouped_constants(model22, pairs[["lon", "lat"]].to_numpy(dtype=float))
    np.savez(paths.gauges / "gauge_constants.npz", file_name=pairs.file_name.to_numpy(dtype=str),
             gauge=hc_gauge, fes=hc_fes)
    seasonal = tp.seasonal_columns(model22)
    hg, hf = hc_gauge.copy(), hc_fes.copy()
    hg[:, seasonal] = hf[:, seasonal] = 0.0
    pairs["mhws_gauge_m"] = stp.nodal_mhws((n_re, n_im), hg, workers)
    pairs["mhws_fes2022_m"] = stp.nodal_mhws((n_re, n_im), hf, workers)
    return pairs, hg, hf


def gauge_table(pairs: pd.DataFrame, hc_gauge: np.ndarray, hc_fes: np.ndarray, paths: _Paths, gauge_tide: dict,
                pooled: np.ndarray, tc_hours: dict, workers: int) -> pd.DataFrame:
    """Gauge ratios (`stp.gauge_ratios`) joined to the gauge pairs (gauges/gauges.parquet).

    Each gauge's GTSM side is built as at a station there: `gauge_tide` (`point_tides` at the gauges),
    `pooled` (the pooled GPD shape at each gauge) and `tc_hours` (gauge row -> cyclone mask hours), each
    as the stp.RATIO_* switches select (`hc_fes`: FES2022 at the gauge, without its seasonal constituents).
    A gauge needs MIN_YEARS good years and its GTSM point within GAUGE_GTSM_KM.
    """
    extremes = ((pairs.good_years >= stp.MIN_YEARS) & (pairs.gtsm_dist_km <= stp.GAUGE_GTSM_KM)
                & np.isfinite(hc_gauge).all(axis=1)).to_numpy()
    sites = []
    for k in np.flatnonzero(extremes):
        atlas, hc = (gauge_tide["atlas"][k], gauge_tide["hc"][k]) if stp.RATIO_STATION_TIDE else ("fes2022", hc_fes[k])
        sites.append({"file_name": pairs.file_name.iloc[k], "gtsm_index": int(pairs.gtsm_index.iloc[k]),
                      "hc_gauge": hc_gauge[k], "atlas": atlas, "hc": hc,
                      "pooled_shape": float(pooled[k]) if stp.RATIO_POOLED_SHAPE else np.nan,
                      "tc_hours": tc_hours.get(k) if stp.RATIO_TC_MASK else None})
    logger.info("Gauge surge ratios at %d gauges", len(sites))
    ratios = stp.gauge_ratios(sites, paths.records, stp.record_stores(paths.gtsm_gauges_early, paths.gtsm_gauges),
                              paths.station_bases, workers)
    table = pairs.assign(atlas=gauge_tide["atlas"], tide_factor=gauge_tide["tide_factor"]).set_index("file_name") \
        .join(ratios)
    table.to_parquet(paths.gauges / "gauges.parquet")
    logger.info("%d gauges, %d with a ratio (%d calibrate)", len(table), int(table.ratio_fes.notna().sum()),
                len(stp.calibration_gauges(table)))
    return table


def tide_gauge_table(gesla_dir: Path, paths: _Paths, models: dict, workers: int) -> pd.DataFrame:
    """Short harmonic fits of the coastal GESLA sites and their tide ratio to both FES atlases."""
    if paths.tide_gauges.exists():
        return pd.read_parquet(paths.tide_gauges)
    paths.gauges.mkdir(parents=True, exist_ok=True)
    logger.info("Tide-correction gauges: harmonic fits of the coastal GESLA sites, FES at them")
    gt = tc.gauge_table(gesla_dir, models, workers)
    gt.to_parquet(paths.tide_gauges)
    logger.info("%d tide gauges, %d usable", len(gt), int(gt.usable.sum()))
    return gt


def tide_links(path: Path, points_lonlat: np.ndarray, tide_gauges: pd.DataFrame, land_path: Path, workers: int):
    """`tc.water_links` of the points to the tide gauges, cached at `path`."""
    if not path.exists():
        logger.info("Tide gauges reaching %d points through water", len(points_lonlat))
        save_npz(path, tc.water_links(points_lonlat, tide_gauges[["lon", "lat"]].to_numpy(dtype=float), land_path,
                                      workers))
    return load_npz(path).tocsr()


def point_tides(lonlat: np.ndarray, caches: tuple[Path, Path, Path], paths: _Paths, models: dict,
                fes2022_ok_lonlat: np.ndarray, tide_gauges: pd.DataFrame, land_path: Path, workers: int) -> dict:
    """FES constants (Sa/Ssa zeroed), MHWS of both atlases, the atlas choice and the tide factor per point.

    `caches`: the points' FES constants, MHWS and tide links. The atlas is the version rule's
    (`tp.consistent_version_flag`, vetoed near the gauges in `fes2022_ok_lonlat`); the factor
    (tide_correction) scales the chosen atlas's constants, and MHWS with it. Also returns "atlas"
    and "hc", the chosen atlas's corrected constants per point.
    """
    constants_path, mhws_path, links_path = caches
    c = fes_constants_cached(constants_path, models, lonlat)
    hc = {a: tp.fill_masked(c[a], lonlat) for a in ("fes2022", "fes2014")}
    for a in hc:
        hc[a][:, tp.seasonal_columns(models[a])] = 0.0
    mh = fes_mhws_cached(mhws_path, paths.bases, hc, lonlat, workers)
    use14 = tp.consistent_version_flag(mh["fes2022"], mh["fes2014"], lonlat, fes2022_ok_lonlat)
    glonlat = tide_gauges[["lon", "lat"]].to_numpy(dtype=float)
    links = tide_links(links_path, lonlat, tide_gauges, land_path, workers)
    factor, count = np.ones(len(lonlat)), np.zeros(len(lonlat), dtype=int)
    for a, sel in (("fes2014", use14), ("fes2022", ~use14)):
        factor[sel], count[sel] = tc.correction_factors(lonlat[sel], glonlat, tide_gauges[f"log_ratio_{a}"].to_numpy(),
                                                        links=links[np.flatnonzero(sel)])
    atlas = np.where(use14, "fes2014", "fes2022")
    chosen = np.where(use14[:, None], hc["fes2014"], hc["fes2022"]) * factor[:, None]
    return {"hc_atlas": hc, "mhws": {a: mh[a] for a in hc}, "use14": use14, "tide_factor": factor,
            "tide_gauges": count, "atlas": atlas, "hc": chosen}


def station_atlas(paths: _Paths, stations: pd.DataFrame, models: dict, gauges: pd.DataFrame,
                  tide_gauges: pd.DataFrame, land_path: Path, workers: int) -> dict:
    """`point_tides` at the stations, and the gauges where FES2022 fits (the version rule's veto)."""
    lonlat = stations[["lon", "lat"]].to_numpy(dtype=float)
    ok = stp.fes2022_ok_gauges(gauges.reset_index(), gauges.mhws_gauge_m.to_numpy(), gauges.mhws_fes2022_m.to_numpy())
    out = point_tides(lonlat, (paths.constants, paths.mhws, paths.tide_links_stations), paths, models, ok, tide_gauges,
                      land_path, workers)
    count = out["tide_gauges"]
    logger.info("FES2014 at %d stations", int(out["use14"].sum()))
    logger.info("Tide corrected at %d stations (factor p10/p50/p90 %s)", int((count > 0).sum()),
                np.round(np.quantile(out["tide_factor"][count > 0], [0.1, 0.5, 0.9]), 2) if (count > 0).any() else "-")
    return {**out, "hc": out["hc_atlas"], "fes2022_ok_lonlat": ok}


def fes_constants_cached(path: Path, models: dict, lonlat: np.ndarray) -> dict[str, np.ndarray]:
    """FES2022 and FES2014 constants (point, constituent) at `lonlat`, cached in `path` with the points.

    A cache written for other points is recomputed: its rows would land on the wrong points.
    """
    if path.exists():
        with np.load(path) as cached:
            if "lonlat" in cached.files and np.array_equal(cached["lonlat"], lonlat):
                return {a: cached[a] for a in ("fes2022", "fes2014")}
        logger.info("%s holds the constants of other points: recomputing", path.name)
    logger.info("FES2022 and FES2014 constants at %d points", len(lonlat))
    constants = {a: tp.grouped_constants(models[a], lonlat) for a in ("fes2022", "fes2014")}
    np.savez(path, lonlat=lonlat, **constants)
    return constants


def fes_mhws_cached(path: Path, bases: dict, hc: dict[str, np.ndarray], lonlat: np.ndarray,
                    workers: int) -> dict[str, np.ndarray]:
    """MHWS (m) of each atlas's constants `hc` (point, constituent) at `lonlat`, cached in `path` with the points.

    Over the atlas's nodal-cycle basis (`bases`). A cache written for other points is recomputed.
    """
    if path.exists():
        with np.load(path) as cached:
            if "lonlat" in cached.files and np.array_equal(cached["lonlat"], lonlat):
                return {a: cached[a] for a in hc}
        logger.info("%s holds the MHWS of other points: recomputing", path.name)
    logger.info("FES2022 and FES2014 MHWS at %d points", len(lonlat))
    mhws = {a: stp.nodal_mhws(bases[a][2:], hc[a], workers) for a in hc}
    np.savez(path, lonlat=lonlat, **mhws)
    return mhws


@functools.cache
def water_land(land_path: Path) -> np.ndarray:
    """OSM land polygons of `land_path` for the paths over water, simplified to stp.NODE_LAND_SIMPLIFY_DEG."""
    logger.info("Land polygons for the paths through water: %s", land_path)
    return shapely.simplify(gpd.read_file(land_path).geometry.to_numpy(), stp.NODE_LAND_SIMPLIFY_DEG)


def node_water_stations(path: Path, lonlat: np.ndarray, station_lonlat: np.ndarray, land_path: Path, k: int,
                        workers: int) -> tuple[np.ndarray, np.ndarray]:
    """Each node's k nearest stations through water (`stp.water_neighbours`; rows of `station_lonlat`, km).

    Cached in `path` with the node and station positions; recomputed when either differs. Land: the
    OSM land polygons of `land_path`, simplified to stp.NODE_LAND_SIMPLIFY_DEG.
    """
    if path.exists():
        with np.load(path) as cached:
            if ("station_lonlat" in cached.files and np.array_equal(cached["lonlat"], lonlat)
                    and np.array_equal(cached["station_lonlat"], station_lonlat) and cached["neighbours"].shape[1] == k):
                return cached["neighbours"], cached["km"]
        logger.info("%s holds other nodes or stations: recomputing", path.name)
    nb, km = stp.water_neighbours(lonlat, station_lonlat, water_land(land_path), k, workers)
    np.savez(path, lonlat=lonlat, station_lonlat=station_lonlat, neighbours=nb, km=km)
    return nb, km


def tide_ratio_table(info: pd.DataFrame, n_stations: int, rps: tuple[int, ...] = stp.RPS) -> np.ndarray:
    """Each station's tide at its events' peaks as a share of its MHWS (station, RP); NaN without a hydrograph."""
    ratios = np.full((n_stations, len(rps)), np.nan, dtype=np.float32)
    if len(info):
        ratios[info.station.to_numpy(), [rps.index(rp) for rp in info.rp]] = info.tide_level_ratio.to_numpy()
    return ratios


def node_atlas(mhws: dict[str, np.ndarray], lonlat: np.ndarray, fes2022_ok_lonlat: np.ndarray) -> np.ndarray:
    """Each coastline node's atlas: the version rule (`tp.consistent_version_flag`) on its own MHWS.

    The rule was calibrated on MHWS at the coast, where FES2022's basin-head artefacts sit (fjord and
    estuary heads tens of km from the nearest station); a node does not take its station's atlas.
    """
    use14 = tp.consistent_version_flag(mhws["fes2022"], mhws["fes2014"], lonlat, fes2022_ok_lonlat)
    return np.where(use14, "fes2014", "fes2022")


def coastline_node_table(config: dict, paths: _Paths, workers: int) -> pd.DataFrame:
    """The cached coastline nodes (lon, lat), built from the DeltaDTM masks where missing."""
    if not paths.coastline_nodes.exists():
        catalog = load_data_catalog(config)
        mask_dir = Path(catalog.get_source("deltadtm_mask").path).parent
        logger.info("Coastline nodes from the DeltaDTM masks in %s", mask_dir)
        coastline_nodes(mask_dir, config["tile_generation"]["ocean_code"], workers).to_parquet(paths.coastline_nodes)
    return pd.read_parquet(paths.coastline_nodes)


def station_wave_cells(paths: _Paths, waves_dir: Path, stations: pd.DataFrame, workers: int) -> np.ndarray:
    """Each station's row in the ERA5 wave stores (`ws.build_wave_store`), -1 without a wave cell.

    Rebuilds the stores when their cells differ from those of waves_dir/station_cells.csv. Raises where
    that table does not list the stations in order, or a cell file is missing (the download is incomplete).
    """
    sc = pd.read_csv(waves_dir / "station_cells.csv")
    if len(sc) != len(stations) or (sc.station_id.to_numpy() != stations.station_id.to_numpy()).any():
        raise ValueError(f"{waves_dir / 'station_cells.csv'} does not list the product's {len(stations)} stations "
                         "in order: rerun preparation/download_era5_wave_timeseries.py on these stations")
    has_cell = sc.has_cell.astype(bool)
    cells = sorted(sc.cell_id[has_cell].unique())
    files = [waves_dir / "cells" / f"{c}.nc" for c in cells]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(files)} ERA5 wave cells missing in {waves_dir / 'cells'} "
                                f"(e.g. {missing[:3]}): finish preparation/download_era5_wave_timeseries.py")
    cached = pd.read_csv(paths.wave_cells).cell_id.tolist() if paths.wave_cells.exists() else None
    if cached != cells or not all(path.exists() for path in paths.wave_stores.values()):
        logger.info("ERA5 waves of %d cells", len(cells))
        ws.build_wave_store(files, stp.HOURLY_END, paths.wave_stores, workers)
        pd.DataFrame({"cell_id": cells}).to_csv(paths.wave_cells, index=False)
    row = {c: k for k, c in enumerate(cells)}
    return np.array([row[c] if ok else -1 for c, ok in zip(sc.cell_id, has_cell)], dtype=np.int64)


def wave_fetch(config: dict, paths: _Paths, stations: pd.DataFrame, land: np.ndarray,
               workers: int) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed fetch factors per direction (`ws.fetch_factors`) of the stations and the coastline nodes.

    Cached with their positions in paths.fetch_factors, recomputed when the points differ.
    """
    lonlat = np.vstack([stations[["lon", "lat"]].to_numpy(dtype=float),
                        coastline_node_table(config, paths, workers)[["lon", "lat"]].to_numpy(dtype=float)])
    if paths.fetch_factors.exists():
        with np.load(paths.fetch_factors) as cached:
            if np.array_equal(cached["lonlat"], lonlat):
                f = cached["smoothed"]
                return f[:len(stations)], f[len(stations):]
    raw, f = ws.fetch_factors(lonlat, land, workers)
    np.savez(paths.fetch_factors, lonlat=lonlat, raw=raw.astype(np.float32), smoothed=f.astype(np.float32))
    return f[:len(stations)], f[len(stations):]


def setup_shapes(paths: _Paths, todo: list[dict], stations: pd.DataFrame, pool: pd.Index, stores, land,
                 workers: int) -> np.ndarray:
    """Pool the setup skew surges' GPD shape over sea as the surge shape is; return the storm directions.

    Profiles, annual maxima and storm directions (`ws.storm_directions`) of the setup series
    (`stp.build_profiles` with setup) of the inputs with "wave_row" >= 0, written once; each such input
    gains "pooled_shape_setup" and "shape_probs_setup". Returns (station, ws.N_DIRECTIONS) storm
    directions, zero rows where a station has none.
    """
    with_waves = [item for item in todo if item.get("wave_row", -1) >= 0]
    outputs = (paths.setup_profiles, paths.setup_annual_maxima, paths.setup_storm_directions)
    if not all(path.exists() for path in outputs):
        logger.info("GPD shape profiles of the setup skew surges at %d stations", len(with_waves))
        prof = stp.build_profiles(with_waves, stores, paths.station_bases, workers, stp.RECORD_START, setup=True)
        for path, column, names in ((paths.setup_profiles, "profile", [f"{x:.2f}" for x in stp.SHAPE_GRID]),
                                    (paths.setup_annual_maxima, "annual_max", [str(y) for y in stp.ANNUAL_MAX_YEARS]),
                                    (paths.setup_storm_directions, "storm_directions",
                                     [f"from_{k * ws.SECTOR_DEG:03.0f}" for k in range(ws.N_DIRECTIONS)])):
            pd.DataFrame(np.vstack(prof[column].to_numpy()), index=prof.index, columns=names).to_parquet(path)
    prof = pd.read_parquet(paths.setup_profiles)
    annual_max = pd.read_parquet(paths.setup_annual_maxima).reindex(prof.index)
    used = prof.index.intersection(pool)
    lonlat = stations[["lon", "lat"]].to_numpy(dtype=float)
    query = stations.index.get_indexer([item["station"] for item in with_waves])
    pooled, probs, _ = stp.pooled_shape_draws(lonlat[stations.index.get_indexer(used)], prof.loc[used].to_numpy(),
                                              annual_max.loc[used].to_numpy(dtype=float), lonlat[query], land=land,
                                              workers=workers)
    for item, shape, p in zip(with_waves, pooled, probs):
        item["pooled_shape_setup"], item["shape_probs_setup"] = shape, p
    directions = pd.read_parquet(paths.setup_storm_directions).reindex(stations.index).fillna(0.0)
    return directions.to_numpy(dtype=float)


def node_storm_directions(todo_nodes: list[dict], station_directions: np.ndarray) -> np.ndarray:
    """(node, direction) storm directions: the node's stations' blended at its weights, over those that have one."""
    out = np.zeros((len(todo_nodes), station_directions.shape[1]))
    has = station_directions.sum(axis=1) > 0
    for k, n in enumerate(todo_nodes):
        nb, w = n["neighbours"], np.asarray(n["weights"], dtype=float)
        ok = has[nb] & (w > 0)
        if ok.any():
            out[k] = (w[ok] @ station_directions[nb[ok]]) / w[ok].sum()
    return out


def node_inputs(config: dict, paths: _Paths, models: dict, lev: pd.DataFrame, tide_gauges: pd.DataFrame,
                fes2022_ok_lonlat: np.ndarray, land_path: Path, workers: int) -> tuple[pd.DataFrame, list[dict], dict]:
    """The coastline nodes (lon, lat), each node's build input (`stp.build_nodes` without "tc") and its fields.

    A node's atlas is the version rule's on its own MHWS (`node_atlas`, the gauges in
    `fes2022_ok_lonlat` vetoing its growth as at the stations). It takes the simulation.flooding knn
    product stations of `lev` nearest it through water (`node_water_stations`; in a straight line where
    none lies within stp.NODE_WATER_KM), weights water distance^-idw_power. Its tide is corrected by the
    gauges around the node itself. Fields: atlas, tide_factor, tide_gauges, nearest_station_km and
    stations_through_water per node, and neighbours (node, knn; rows of `lev`).
    """
    nodes = coastline_node_table(config, paths, workers)
    lonlat = nodes[["lon", "lat"]].to_numpy(dtype=float)
    c = fes_constants_cached(paths.node_constants, models, lonlat)
    h = {}
    for a in ("fes2022", "fes2014"):
        h[a] = tp.fill_masked(c[a], lonlat)
        h[a][:, tp.seasonal_columns(models[a])] = 0.0
    mhws = fes_mhws_cached(paths.node_mhws, paths.bases, h, lonlat, workers)
    atlas = node_atlas(mhws, lonlat, fes2022_ok_lonlat)
    logger.info("FES2014 at %d coastline nodes (the version rule on their own MHWS)", int((atlas == "fes2014").sum()))
    st_lonlat = lev[["lon", "lat"]].to_numpy(dtype=float)
    vectors = np.load(paths.surge_models, mmap_mode="r")
    usable = np.flatnonzero((lev.level_source == "product").to_numpy() & np.isfinite(vectors[:, 0]))
    flooding = config["simulation"]["flooding"]
    knn = int(flooding["knn"])
    nb, dist = node_water_stations(paths.node_water_stations, lonlat, st_lonlat[usable], land_path, knn, workers)
    straight = ~np.isfinite(dist[:, 0])
    if straight.any():
        d, i = BallTree(np.radians(st_lonlat[usable][:, ::-1]), metric="haversine").query(
            np.radians(lonlat[straight][:, ::-1]), k=knn)
        nb[straight], dist[straight] = i, d * stp.EARTH_RADIUS_KM
    logger.info("Coastline nodes blend their %d nearest stations through water; %d with none within %g km take them "
                "in a straight line", knn, int(straight.sum()), stp.NODE_WATER_KM)
    neighbours = usable[nb]
    w = np.where(np.isfinite(dist), np.maximum(dist, 1e-3) ** -float(flooding["idw_power"]), 0.0)
    w /= w.sum(axis=1, keepdims=True)
    hc = np.empty((len(nodes), c["fes2022"].shape[1]), dtype=complex)
    factor, count = np.ones(len(nodes)), np.zeros(len(nodes), dtype=int)
    glonlat = tide_gauges[["lon", "lat"]].to_numpy(dtype=float)
    links = tide_links(paths.tide_links_nodes, lonlat, tide_gauges, land_path, workers)
    for a in ("fes2022", "fes2014"):
        sel = atlas == a
        if not sel.any():
            continue
        factor[sel], count[sel] = tc.correction_factors(lonlat[sel], glonlat, tide_gauges[f"log_ratio_{a}"].to_numpy(),
                                                        links=links[np.flatnonzero(sel)])
        hc[sel] = h[a][sel] * factor[sel, None]
    todo_nodes = [{"node": j, "atlas": atlas[j], "hc": hc[j], "neighbours": neighbours[j], "weights": w[j],
                   "mhws_m": float(mhws[atlas[j]][j] * factor[j])} for j in range(len(nodes))]
    fields = {"atlas": atlas, "tide_factor": factor, "tide_gauges": count, "nearest_station_km": dist[:, 0],
              "stations_through_water": ~straight, "neighbours": neighbours}
    return nodes, todo_nodes, fields


def node_levels(config: dict, paths: _Paths, models: dict, todo: list[dict], lev: pd.DataFrame,
                tide_gauges: pd.DataFrame, fes2022_ok_lonlat: np.ndarray, land_path: Path,
                workers: int, node_fetch: np.ndarray | None = None,
                station_directions: np.ndarray | None = None) -> pd.DataFrame:
    """RP levels at the coastline nodes from the stations' surge models (`stp.build_nodes`), and their
    hydrographs packed into `paths.node_hydrographs` (`stp.node_hydrographs`).

    The nodes and their inputs as in `node_inputs`. A node's TC levels are its stations' weighting over
    those with a TC part, if the nearest has one. Flags: tail_uncertain and tc_coast from the node's own
    shape and TC part, fallback_r where any of its stations takes the covariate r. With `node_fetch` (fetch
    factors per node and direction) and `station_directions` the nodes blend in the stations' setup models
    (`stp.node_model`) at their exposure: their stations' storm directions (`node_storm_directions`) times
    their own fetch factors.
    """
    nodes, todo_nodes, fields = node_inputs(config, paths, models, lev, tide_gauges, fes2022_ok_lonlat, land_path,
                                            workers)
    setup = node_fetch is not None
    if setup:
        node_exposure = ws.exposure(node_storm_directions(todo_nodes, station_directions), node_fetch)
        logger.info("Wave exposure p10/p50/p90 %s at the nodes", np.round(np.quantile(node_exposure, [.1, .5, .9]), 2))
        for n, e in zip(todo_nodes, node_exposure):
            n["wave_exposure"] = float(e)
    tc_used = np.full((len(todo), len(stp.RPS)), np.nan)
    for k, st in enumerate(todo):
        if st["tc"] is not None:
            tc_used[k] = stp.tc_input_levels(st)
    for n in todo_nodes:
        w = n["weights"]
        tc_nb = tc_used[n["neighbours"]]
        has_tc = np.isfinite(tc_nb[:, 0])
        n["tc"] = (w[has_tc] @ tc_nb[has_tc]) / w[has_tc].sum() if has_tc[0] else None
    count = fields["tide_gauges"]
    logger.info("Levels and hydrographs at %d coastline nodes (%d tide-corrected)", len(nodes), int((count > 0).sum()))
    hyd = np.lib.format.open_memmap(paths.node_hydrographs, mode="w+", dtype=np.int16,
                                    shape=(len(nodes), len(stp.RPS), stp.N_STEPS))
    hyd[:] = stp.HYDROGRAPH_FILL
    out = nodes.join(stp.build_nodes(todo_nodes, paths.surge_models, paths.station_bases, workers, paths.surge_parts,
                                     paths.tide_ratios, hyd,
                                     paths.setup_models if setup else None))
    hyd.flush()
    del hyd
    for name in NODE_FIELDS:
        out[name] = fields[name]
    for (rp, col), offset in node_band_offsets(todo_nodes, lev).items():
        out[col] = out[f"rp{rp}_m"].to_numpy() + offset
    fallback = lev.flag_fallback_r.to_numpy()[fields["neighbours"]].any(axis=1)
    flags = stp.station_flags(out.gpd_shape.to_numpy(), [n["tc"] is not None for n in todo_nodes], fallback)
    out[list(stp.FLAG_COLUMNS)] = flags.to_numpy()
    return out


def node_band_offsets(todo_nodes: list[dict], lev: pd.DataFrame) -> dict[tuple[int, str], np.ndarray]:
    """(RP, band column) -> offset (m) of the band from the node level, from its stations' offsets.

    The offset of a band quantile from the station's level is blended with the node's station weights
    over the stations that have a band; NaN where none has. The nodes' levels come from the blended
    surge models (`stp.blended_model`), so only the band's width, not its centre, is interpolated.
    Where `lev` holds the offsets from the surge-only and the setup levels (`stp.station_product`), a
    node blends each and mixes the two at its "wave_exposure", as its levels mix the models.
    """
    out = {}
    for rp in stp.RPS:
        for p in stp.BAND_QUANTILES:
            col = f"rp{rp}_p{round(p * 100):02d}_m"
            parts = ([col.replace("_m", "_offset_m"), col.replace("_m", "_setup_offset_m")]
                     if col.replace("_m", "_offset_m") in lev else None)
            offsets = ([lev[c].to_numpy(dtype=float) for c in parts] if parts
                       else [(lev[col] - lev[f"rp{rp}_m"]).to_numpy(dtype=float)])
            band = np.full(len(todo_nodes), np.nan)
            for k, n in enumerate(todo_nodes):
                w = np.asarray(n["weights"], dtype=float)
                blended = []
                for offset in offsets:
                    o = offset[n["neighbours"]]
                    ok = np.isfinite(o) & (w > 0)
                    blended.append(float(np.sum(w[ok] * o[ok]) / w[ok].sum()) if ok.any() else np.nan)
                e = float(n.get("wave_exposure", 0.0))
                band[k] = blended[0] if len(blended) == 1 or e <= 0 else (1.0 - e) * blended[0] + e * blended[1]
            out[(rp, col)] = band
    return out


def tc_shift_fit(paths: _Paths, stations: pd.DataFrame, todo: list[dict], gauges: pd.DataFrame,
                 ibtracs_path: Path, stores, land, workers: int) -> float:
    """COAST-RP_TC shift (m) over all TC-dominated gauges, and per IBTrACS basin as validation.

    Each TC-dominated gauge with a reference level takes the nearest station within
    stp.GAUGE_STATION_KM, rebuilt as in `todo` (mask, pooled shape; with stp.SURGE_RATIO, r computed without the
    gauge), at every stp.TC_TRIAL_SHIFTS_M. The product applies the all-basin shift: per-basin fits
    score no better with the gauges within 300 km of the scored gauge left out of the fit
    (`review_diagnostics.py basin_fit_cv`). The basin-left-out values (`stp.loo_basin_fit`) go to
    tc_shifts.csv as the out-of-basin check. Writes tc_shifts.csv and tc_shift_gauges.parquet.
    """
    ref_col = f"gauge_rp{stp.REFERENCE_RP}_m"
    if ref_col not in gauges:
        raise ValueError(f"{paths.gauges / 'gauges.parquet'} has no {ref_col}; rebuild it with force=True")
    tcd = gauges[(gauges.station_class == "tc_dominated") & np.isfinite(gauges[ref_col])]
    k, dist = stp.nearest(stations[["lon", "lat"]].to_numpy(dtype=float), tcd[["lon", "lat"]].to_numpy(dtype=float))
    near = dist <= stp.GAUGE_STATION_KM
    tcd = tcd[near].assign(station=k[near], station_km=dist[near])
    inputs = [{**todo[int(g.station)], "station": j} for j, (_, g) in enumerate(tcd.iterrows())]
    if stp.SURGE_RATIO:
        loo_r = stp.station_ratios(stations.iloc[tcd.station.to_numpy()], gauges, land, workers,
                                   leave_out=tcd.index.to_numpy()).r_idw.to_numpy()
        for item, r, name in zip(inputs, loo_r, tcd.index):
            item.update({"r_idw": float(r), "r_covariate": stp.ratio_covariate(gauges.drop(index=name))})
    logger.info("COAST-RP_TC shift fit at %d TC-dominated gauges", len(inputs))
    trials = np.array(stp.TC_TRIAL_SHIFTS_M)
    lev = stp.trial_levels(inputs, stores, paths.station_bases, workers, trials, stp.RECORD_START)
    tcd = tcd.iloc[lev.index]
    tcd["basin"] = stp.station_basins(tcd[["lon", "lat"]].to_numpy(dtype=float), ibtracs_path)
    err = lev.to_numpy().T - tcd[ref_col].to_numpy()
    shifts, all_shift = stp.loo_basin_fit(trials, err, tcd.basin.to_numpy())
    out = tcd[["station", "station_km", "basin", "n_years", "first_year", "last_year", ref_col]].copy()
    for t, col in zip(trials, lev.columns):
        out[f"rp{stp.REFERENCE_RP}_shift_{t:g}_m"] = lev[col].to_numpy()
    out.to_parquet(paths.tc_shift_gauges)
    counts = tcd.basin.value_counts()
    table = pd.DataFrame([{"basin": "all", "shift_m": all_shift, "gauges": len(tcd), "fit_gauges": len(tcd)}]
                         + [{"basin": b, "shift_m": v, "gauges": int(counts[b]), "fit_gauges": int(len(tcd) - counts[b])}
                            for b, v in shifts.items()])
    table.to_csv(paths.tc_shifts, index=False)  # read it with keep_default_na=False: "NA" is the North Atlantic
    logger.info("COAST-RP_TC shift (m; 'all' applied, basin rows fitted on the other basins), gauge years %d-%d:\n%s",
                int(tcd.first_year.min()), int(tcd.last_year.max()), table.round(3).to_string(index=False))
    return all_shift


def station_tides(stations: pd.DataFrame, atlas: dict) -> list[dict]:
    """Each station's build input for its tide: station, gtsm_index, atlas, corrected "hc" and "mhws_m"."""
    todo = []
    for k, (st, s) in enumerate(stations.iterrows()):
        a = "fes2014" if atlas["use14"][k] else "fes2022"
        f = atlas["tide_factor"][k]
        todo.append({"station": st, "gtsm_index": int(s.gtsm_index), "atlas": a, "hc": atlas["hc"][a][k] * f,
                     "mhws_m": float(atlas["mhws"][a][k] * f)})
    return todo


def run(config: dict, force: bool = True) -> None:
    """Write the storm-tide product files (and intermediates) into storm_tide_product_dir."""
    cfg = config["storm_tide_product"]
    workers = int(cfg["workers"] or available_cpus())
    paths = _Paths(Path(config["boundary_conditions"]["storm_tide_product_dir"]), Path(cfg["cache_dir"]))
    paths.cache.mkdir(parents=True, exist_ok=True)
    catalog = load_data_catalog(config)
    coast_rp = Path(catalog.get_source("coast_rp").path)
    land_path = Path(catalog.get_source("land_polygons").path)
    gesla_dir, gtsm_dir, fes2022_dir, ibtracs_path = (
        Path(catalog.get_source(name).path) for name in ("gesla", "gtsm_era5_surge", "fes2022_ocean_tide", "ibtracs"))
    if force:
        for p in [paths.gauges / n for n in ("gauges.parquet", "gauge_constants.npz", "tide_gauges.parquet",
                                             "tide_links_stations.npz", "tide_links_nodes.npz",
                                             "tide_links_gauges.npz")] + [
                paths.stations, paths.shape_profiles, paths.annual_maxima, paths.tc_shifts, paths.tc_shift_gauges, paths.levels, paths.hydrographs, paths.info,
                paths.surge_models, paths.surge_parts, paths.tide_ratios, paths.node_levels, paths.node_hydrographs,
                paths.coastline_nodes, paths.fetch_factors, paths.setup_profiles, paths.setup_annual_maxima,
                paths.setup_storm_directions, paths.setup_models,
                paths.root / PRODUCT_LEVELS_FILENAME, paths.root / PRODUCT_HYDROGRAPHS_FILENAME]:
            if p.exists():
                p.unlink()
                logger.info("  Deleted %s (force=True)", p.name)

    tp.ensure_local_fes(fes2022_dir, paths.fes2022)
    models = {"fes2022": tp.fes2022_model(paths.fes2022),
              "fes2014": tp.fes2014_model(Path(catalog.get_source("fes2014_ocean_tide").path))}
    _bases(models, paths, ("fes2022", "fes2014"))
    gtsm_lonlat, _ = gtsm_stations(gtsm_dir)

    gauges = pd.read_parquet(paths.gauges / "gauges.parquet") if (paths.gauges / "gauges.parquet").exists() else None
    if gauges is None:
        pairs, hc_gauge, hc_fes = gauge_pairs(gesla_dir, gtsm_dir, paths, coast_rp, gtsm_lonlat, models["fes2022"], workers)
    else:
        pairs = gauges

    if not paths.stations.exists():
        stp.match_stations(coast_rp, gtsm_lonlat).to_csv(paths.stations)
    stations = pd.read_csv(paths.stations, index_col="station")
    if not _store_covers(paths.gtsm_stations, stations.gtsm_index):
        logger.info("GTSM surge at %d stations", stations.gtsm_index.nunique())
        extract_series(gtsm_dir, stations.gtsm_index.to_numpy(), paths.gtsm_stations, workers)
    stores = stp.record_stores(paths.gtsm_stations_early, paths.gtsm_stations)
    if paths.gtsm_stations_early in stores and not _store_covers(paths.gtsm_stations_early, stations.gtsm_index):
        logger.info("GTSM surge %d-%d at %d stations", *stp.EARLY_YEARS, stations.gtsm_index.nunique())
        extract_series(gtsm_dir, stations.gtsm_index.to_numpy(), paths.gtsm_stations_early, workers,
                       years=stp.EARLY_YEARS)

    tide_gauges = tide_gauge_table(gesla_dir, paths, models, workers)
    atlas = station_atlas(paths, stations, models, pairs, tide_gauges, land_path, workers)
    tc_levels = stp.coast_rp_levels(coast_rp.parent / "COAST-RP_TC.nc")
    tc_levels = tc_levels[np.isfinite(tc_levels).all(axis=1)]
    coast = stp.coast_rp_levels(coast_rp).to_numpy()
    has_tc = stations.station_id.isin(tc_levels.index).to_numpy()
    logger.info("Cyclone mask and basins of the %d stations with a COAST-RP TC part", int(has_tc.sum()))
    mask_hours = stp.tc_hours(stations[has_tc], len(stp.record_times()), ibtracs_path, stp.RECORD_START)
    basin = np.full(len(stations), "", dtype=object)
    basin[has_tc] = stp.station_basins(stations.loc[has_tc, ["lon", "lat"]].to_numpy(dtype=float), ibtracs_path)
    todo = station_tides(stations, atlas)
    for k, (item, (st, s)) in enumerate(zip(todo, stations.iterrows())):
        item.update({"coast_rp": coast[k], "tc": None})
        if has_tc[k]:
            item.update({"tc": tc_levels.loc[s.station_id].to_numpy(), "tc_hours": mask_hours.get(st)})

    if not (paths.shape_profiles.exists() and paths.annual_maxima.exists()):
        logger.info("GPD shape profiles at %d stations", len(todo))
        prof = stp.build_profiles(todo, stores, paths.station_bases, workers, stp.RECORD_START)
        pd.DataFrame(np.vstack(prof.profile.to_numpy()), index=prof.index,
                     columns=[f"{x:.2f}" for x in stp.SHAPE_GRID]).assign(gtsm_jumps=prof.gtsm_jumps) \
            .to_parquet(paths.shape_profiles)
        pd.DataFrame(np.vstack(prof.annual_max.to_numpy()), index=prof.index,
                     columns=[str(y) for y in stp.ANNUAL_MAX_YEARS]).to_parquet(paths.annual_maxima)
    prof = pd.read_parquet(paths.shape_profiles)
    annual_max = pd.read_parquet(paths.annual_maxima).reindex(prof.index)
    # GTSM-QA stations take COAST-RP's levels; their broken series stay out of the pool
    pool = prof.index[prof.gtsm_jumps < stp.GTSM_QA_JUMPS]
    lonlat = stations[["lon", "lat"]].to_numpy(dtype=float)
    all_land = water_land(land_path) if stp.SPREAD_OVER_SEA or stp.WAVE_SETUP else None
    land = all_land if stp.SPREAD_OVER_SEA else None
    pooled, shape_probs, _ = stp.pooled_shape_draws(
        lonlat[stations.index.get_indexer(pool)], prof.loc[pool].drop(columns="gtsm_jumps").to_numpy(),
        annual_max.loc[pool].to_numpy(dtype=float), lonlat, land=land, workers=workers)
    for item, shape, probs in zip(todo, pooled, shape_probs):
        item["pooled_shape"], item["shape_probs"] = shape, probs
    if gauges is None:
        # each gauge's GTSM side as at a station there: its station tide, pooled shape and cyclone mask
        glonlat = pairs[["lon", "lat"]].to_numpy(dtype=float)
        gauge_tide = point_tides(glonlat, (paths.gauge_fes_constants, paths.gauge_fes_mhws, paths.tide_links_gauges),
                                 paths, models, atlas["fes2022_ok_lonlat"], tide_gauges, land_path, workers)
        gauge_pooled = stp.pooled_shapes(lonlat[stations.index.get_indexer(pool)],
                                         prof.loc[pool].drop(columns="gtsm_jumps").to_numpy(), glonlat, land=land,
                                         workers=workers)
        nearest_station, _ = stp.nearest(lonlat, glonlat)
        gauge_has_tc = has_tc[nearest_station]
        logger.info("Cyclone mask at the %d gauges whose station has a COAST-RP TC part", int(gauge_has_tc.sum()))
        gauge_mask = stp.tc_hours(pd.DataFrame({"lon": glonlat[gauge_has_tc, 0], "lat": glonlat[gauge_has_tc, 1]},
                                               index=np.flatnonzero(gauge_has_tc)),
                                  len(stp.record_times()), ibtracs_path, stp.RECORD_START)
        gauges = gauge_table(pairs, hc_gauge, hc_fes, paths, gauge_tide, gauge_pooled, gauge_mask, workers)
    if stp.SURGE_RATIO:
        ratios = stp.station_ratios(stations, gauges, land, workers)
        covariate = stp.ratio_covariate(gauges)
        loo = stp.ratio_loo_errors(gauges, land, workers)
        fallback_r = ~np.isfinite(ratios.r_idw.to_numpy())
        ratios["r_log_sd"] = stp.ratio_log_sd(loo[["lon", "lat"]].to_numpy(dtype=float), loo.log_err.to_numpy(),
                                              loo.fallback.to_numpy(), lonlat, fallback_r)
        for item, r, sd in zip(todo, ratios.r_idw.to_numpy(), ratios.r_log_sd.to_numpy()):
            item.update({"r_idw": float(r), "r_covariate": covariate, "r_log_sd": float(sd)})
    else:
        ratios = pd.DataFrame(index=stations.index)
        fallback_r = np.zeros(len(stations), dtype=bool)
        for item in todo:
            item["r"] = 1.0
    tc_shift = tc_shift_fit(paths, stations, todo, gauges, ibtracs_path, stores, land, workers)
    for k in np.flatnonzero(has_tc):
        todo[k]["tc_shift_m"] = tc_shift
    node_fetch = station_directions = None
    if stp.WAVE_SETUP:
        # after the gauge calibrations (TC shift, r with stp.SURGE_RATIO): harbour gauges see no setup
        wave_rows = station_wave_cells(paths, Path(catalog.get_source("era5_waves").path), stations, workers)
        station_fetch, node_fetch = wave_fetch(config, paths, stations, all_land, workers)
        stores_by_name = {name: str(path) for name, path in paths.wave_stores.items()}
        for item, row in zip(todo, wave_rows):
            item.update({"wave_stores": stores_by_name, "wave_row": int(row)})
        station_directions = setup_shapes(paths, todo, stations, pool, stores, land, workers)
        station_exposure = ws.exposure(station_directions, station_fetch)
        for item, e in zip(todo, station_exposure):
            item["wave_exposure"] = float(e)
        logger.info("Wave setup at %d of %d stations; exposure p10/p50/p90 %s", int((wave_rows >= 0).sum()),
                    len(stations), np.round(np.quantile(station_exposure[wave_rows >= 0], [.1, .5, .9]), 2))

    logger.info("Levels and hydrographs at %d stations", len(todo))
    hyd = np.lib.format.open_memmap(paths.hydrographs, mode="w+", dtype=np.float32,
                                    shape=(len(stations), len(stp.RPS), stp.N_STEPS))
    hyd[:] = np.nan
    vectors = np.lib.format.open_memmap(paths.surge_models, mode="w+", dtype=np.float32,
                                        shape=(len(stations), len(stp.BLEND_QUANTILES) + len(stp.MODEL_FIELDS)))
    vectors[:] = np.nan
    parts = np.lib.format.open_memmap(paths.surge_parts, mode="w+", dtype=np.float32,
                                      shape=(len(stations), len(stp.RPS), 2, stp.N_STEPS))
    parts[:] = np.nan
    setup_vectors = None
    if stp.WAVE_SETUP:
        setup_vectors = np.lib.format.open_memmap(paths.setup_models, mode="w+", dtype=np.float32, shape=vectors.shape)
        setup_vectors[:] = np.nan
    rows, info = stp.build_stations(todo, stores, paths.station_bases, hyd, workers, vectors, stp.RECORD_START, parts,
                                    setup_vectors)
    hyd.flush()
    vectors.flush()
    parts.flush()
    if setup_vectors is not None:
        setup_vectors.flush()
    del vectors, parts, setup_vectors
    info = pd.DataFrame(info)
    info.to_parquet(paths.info)
    np.save(paths.tide_ratios, tide_ratio_table(info, len(stations)))
    # station_id is not unique in COAST-RP (offshore "currents_*" points), so its rows join by position
    etc = stp.coast_rp_levels(coast_rp.parent / "COAST-RP_ETC.nc")
    lev = stations.join(ratios).join(pd.DataFrame(rows).set_index("station"))
    lev["mhws_fes2022_m"], lev["mhws_fes2014_m"] = atlas["mhws"]["fes2022"], atlas["mhws"]["fes2014"]
    lev["tide_factor"], lev["tide_gauges"] = atlas["tide_factor"], atlas["tide_gauges"]
    lev["tc_basin"] = basin.astype(str)
    lev["tc_shift_m"] = [item.get("tc_shift_m", np.nan) for item in todo]
    lev[list(stp.FLAG_COLUMNS)] = stp.station_flags(lev.gpd_shape.to_numpy(), has_tc, fallback_r).to_numpy()
    for j, rp in enumerate(stp.RPS):
        lev[f"coast_rp_rp{rp}_m"] = coast[:, j]
        lev[f"coast_rp_etc_rp{rp}_m"] = etc[rp].to_numpy()
        lev[f"coast_rp_tc_rp{rp}_m"] = tc_levels[rp].reindex(lev.station_id).to_numpy()
    lev.to_parquet(paths.levels)
    nodes = node_levels(config, paths, models, todo, lev, tide_gauges, atlas["fes2022_ok_lonlat"], land_path, workers,
                        node_fetch, station_directions)
    nodes.to_parquet(paths.node_levels)
    stp.export_levels(lev, coast_rp, paths.root / PRODUCT_LEVELS_FILENAME, nodes)
    stp.export_hydrographs(lev, np.load(paths.hydrographs, mmap_mode="r"), paths.root / PRODUCT_HYDROGRAPHS_FILENAME,
                           nodes, np.load(paths.node_hydrographs, mmap_mode="r"))
    logger.info("Storm-tide product written to %s", paths.root)


def _part(path: Path) -> Path:
    return path.with_name(f"{path.stem}.part{path.suffix}")


def _mismatches(built: pd.DataFrame, current: pd.DataFrame) -> dict[str, int]:
    out = {}
    for name in built.columns:
        a, b = built[name].to_numpy(), current[name].to_numpy()
        if a.dtype.kind == "f" and b.dtype.kind == "f":
            # the tide factor's kriging solve differs in the last bits between machines and thread counts
            same = np.isclose(a, b, rtol=REPRODUCED_RTOL, atol=0.0, equal_nan=True)
        else:
            same = (a == b) | (pd.isna(a) & pd.isna(b))
        if not same.all():
            out[name] = int((~same).sum())
    return out


def _check_unchanged(what: str, built: pd.DataFrame, current: pd.DataFrame) -> None:
    if not built.index.equals(current.index):
        raise ValueError(f"{what}: the caches hold {len(built)}, the levels {len(current)}; rebuild the whole product")
    bad = _mismatches(built, current)
    if bad:
        raise ValueError(f"{what}: the caches no longer give the levels' inputs (mismatches per field: {bad}); "
                         "rebuild the whole product")


def run_hydrographs(config: dict) -> None:
    """Rebuild the product's hydrographs on its current levels; the levels files stay as they are.

    Rewrites hydrographs.npy, surge_parts.npy, hydrograph_info.parquet, node_hydrographs.npy and the
    hydrograph file from a complete build's caches and intermediates. Raises, before replacing any file,
    if one is missing, if they no longer give a station's STATION_FIELDS or a node's NODE_FIELDS as the
    levels have them (floats to REPRODUCED_RTOL), or if the stations' tide-at-peak shares of MHWS (what the
    nodes take) change. Each file is written under a temporary name and replaced once complete, the
    hydrograph file last.
    """
    rebuild_hydrographs(config)


def rebuild_hydrographs(config: dict, dest: Path | None = None, station_levels: np.ndarray | None = None,
                        node_levels: np.ndarray | None = None, rps: tuple[int, ...] = stp.RPS) -> None:
    """`run_hydrographs`, or, with `dest`, the product's hydrographs on other levels written to `dest`.

    `station_levels` (stations, rps) and `node_levels` (nodes, rps): m above local MSL in the product's
    station and node order, NaN where a point has no level at a return period (no hydrograph there);
    `rps` may hold return periods the product has not; the file's int16 step is the finest that holds
    those levels (`hydrograph_scale_m`). The product's caches and intermediates are
    read, never written; its tide-at-peak shares are checked at its own return periods where a
    hydrograph is built, and the coastline nodes take them there (the rebuilt ones elsewhere).
    """
    if (dest is None) != (station_levels is None) or (station_levels is None) != (node_levels is None):
        raise ValueError("dest, station_levels and node_levels go together")
    rps = tuple(int(rp) for rp in rps)
    if dest is None and rps != tuple(stp.RPS):
        raise ValueError("other return periods need dest and levels")
    cfg = config["storm_tide_product"]
    workers = int(cfg["workers"] or available_cpus())
    paths = _Paths(Path(config["boundary_conditions"]["storm_tide_product_dir"]), Path(cfg["cache_dir"]))
    out = paths if dest is None else _Paths(Path(dest), Path(cfg["cache_dir"]))
    required = [paths.stations, paths.levels, paths.node_levels, paths.tide_ratios, paths.surge_models,
                paths.gauges / "gauges.parquet", paths.tide_gauges, paths.tide_links_stations, paths.tide_links_nodes,
                paths.constants, paths.mhws, paths.coastline_nodes, paths.node_constants, paths.node_mhws,
                paths.node_water_stations, *(s / "series.npy" for s in stp.record_stores(paths.gtsm_stations_early, paths.gtsm_stations))]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"a hydrograph rebuild needs a complete product build; missing: {missing}")
    catalog = load_data_catalog(config)
    land_path = Path(catalog.get_source("land_polygons").path)
    tp.ensure_local_fes(Path(catalog.get_source("fes2022_ocean_tide").path), paths.fes2022)
    models = {"fes2022": tp.fes2022_model(paths.fes2022),
              "fes2014": tp.fes2014_model(Path(catalog.get_source("fes2014_ocean_tide").path))}
    _bases(models, paths, ("fes2022", "fes2014"))

    stations = pd.read_csv(paths.stations, index_col="station")
    tide_gauges = pd.read_parquet(paths.tide_gauges)
    atlas = station_atlas(paths, stations, models, pd.read_parquet(paths.gauges / "gauges.parquet"), tide_gauges,
                          land_path, workers)
    lev = pd.read_parquet(paths.levels)
    if not stations.index.equals(lev.index):
        raise ValueError(f"{paths.stations.name} and {paths.levels.name} list other stations; rebuild the whole product")
    todo = station_tides(stations, atlas)
    built = pd.DataFrame({"atlas": [t["atlas"] for t in todo], "mhws_m": [t["mhws_m"] for t in todo],
                          "tide_factor": atlas["tide_factor"], "tide_gauges": atlas["tide_gauges"]}, index=lev.index)
    keep = (lev.level_source != stp.FAILED_LEVEL_SOURCE).to_numpy()
    _check_unchanged("stations", built[keep], lev.loc[keep, list(STATION_FIELDS)])
    if station_levels is None:
        todo = [{**t, "levels_m": {rp: float(lev.at[t["station"], f"rp{rp}_m"]) for rp in stp.RPS}}
                for t, k in zip(todo, keep) if k]
    else:
        if station_levels.shape != (len(lev), len(rps)):
            raise ValueError(f"station_levels {station_levels.shape}, expected {(len(lev), len(rps))}")
        keep &= np.isfinite(station_levels).any(axis=1)
        todo = [{**t, "levels_m": dict(zip(rps, station_levels[row].astype(float)))}
                for row, (t, k) in enumerate(zip(todo, keep)) if k]
    nodes, todo_nodes, fields = node_inputs(config, paths, models, lev, tide_gauges, atlas["fes2022_ok_lonlat"],
                                            land_path, workers)
    current = pd.read_parquet(paths.node_levels)
    _check_unchanged("coastline nodes", nodes[["lon", "lat"]].assign(**{k: fields[k] for k in NODE_FIELDS}),
                     current[["lon", "lat", *NODE_FIELDS]])
    levels = current[[f"rp{rp}_m" for rp in stp.RPS]].to_numpy() if node_levels is None else node_levels
    if levels.shape != (len(current), len(rps)):
        raise ValueError(f"node_levels {levels.shape}, expected {(len(current), len(rps))}")
    for n in todo_nodes:
        n["levels_m"] = levels[n["node"]]
    scale_m = stp.HYDROGRAPH_SCALE_M
    if station_levels is not None:  # another source's levels, as given: the finest step that holds them
        scale_m = stp.hydrograph_scale_m(float(np.nanmax(np.abs(np.concatenate([station_levels.ravel(),
                                                                               levels.ravel()])))))
        logger.info("Hydrograph file step %.3f m (range +-%.2f m)", scale_m, np.iinfo(np.int16).max * scale_m)

    logger.info("Hydrographs at %d stations on their current levels", len(todo))
    out.root.mkdir(parents=True, exist_ok=True)
    hyd_tmp, parts_tmp, info_tmp = _part(out.hydrographs), _part(out.surge_parts), _part(out.info)
    hyd = np.lib.format.open_memmap(hyd_tmp, mode="w+", dtype=np.float32,
                                    shape=(len(stations), len(rps), stp.N_STEPS))
    hyd[:] = np.nan
    parts = np.lib.format.open_memmap(parts_tmp, mode="w+", dtype=np.float32,
                                      shape=(len(stations), len(rps), 2, stp.N_STEPS))
    parts[:] = np.nan
    info = stp.build_station_hydrographs(todo, stp.record_stores(paths.gtsm_stations_early, paths.gtsm_stations),
                                         paths.station_bases, hyd, parts, workers, stp.RECORD_START)
    hyd.flush()
    parts.flush()
    del hyd, parts
    info = pd.DataFrame(info)
    rebuilt, held = tide_ratio_table(info, len(stations), rps), np.load(paths.tide_ratios)
    shared = [j for j, rp in enumerate(rps) if rp in stp.RPS]
    held_shared = held[:, [stp.RPS.index(rps[j]) for j in shared]]
    rebuilt_shared = rebuilt[:, shared]
    if station_levels is not None:  # only where a hydrograph was built on the given levels
        built = np.isfinite(rebuilt_shared)
        rebuilt_shared, held_shared = rebuilt_shared[built], held_shared[built]
    # float32 shares: a last-bit difference in the recomputed MHWS can move one by a unit in the last place
    if not np.allclose(rebuilt_shared, held_shared, rtol=1e-6, atol=0.0, equal_nan=True):
        hyd_tmp.unlink()
        parts_tmp.unlink()
        raise ValueError("the stations' tide-at-peak shares of MHWS differ from the build's; rebuild the whole product")
    info.to_parquet(info_tmp)
    for tmp, final in ((hyd_tmp, out.hydrographs), (parts_tmp, out.surge_parts), (info_tmp, out.info)):
        tmp.replace(final)
    node_ratios = paths.tide_ratios
    if dest is not None:
        ratios = rebuilt.copy()
        ratios[:, shared] = held[:, [stp.RPS.index(rps[j]) for j in shared]]
        node_ratios = out.tide_ratios
        np.save(_part(node_ratios), ratios)
        _part(node_ratios).replace(node_ratios)

    logger.info("Hydrographs at %d coastline nodes on their current levels", len(todo_nodes))
    node_tmp = _part(out.node_hydrographs)
    node_hyd = np.lib.format.open_memmap(node_tmp, mode="w+", dtype=np.int16,
                                         shape=(len(nodes), len(rps), stp.N_STEPS))
    node_hyd[:] = stp.HYDROGRAPH_FILL
    stp.build_node_hydrographs(todo_nodes, paths.station_bases, workers, out.surge_parts, node_ratios, node_hyd,
                               scale_m)
    node_hyd.flush()
    del node_hyd
    node_tmp.replace(out.node_hydrographs)
    stp.export_hydrographs(lev, np.load(out.hydrographs, mmap_mode="r"), out.root / PRODUCT_HYDROGRAPHS_FILENAME,
                           current, np.load(out.node_hydrographs, mmap_mode="r"), rps=rps, scale_m=scale_m)
    logger.info("Storm-tide hydrographs rewritten in %s; levels unchanged", out.root)


if __name__ == "__main__":
    sys.exit(
        "prepare_storm_tide_product.py is not a standalone entry point.\n"
        "Run it via: python run_preparation.py storm_tide_product"
    )
