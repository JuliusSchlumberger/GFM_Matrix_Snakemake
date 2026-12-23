#!/usr/bin/env python3
"""Build station water levels per return period and SLR scenario at the COAST-RP stations.

Entry point: run(config), via `python run_preparation.py boundary_conditions`.
total_wl = storm_tide(RP) + MDT + baseline_offset + SLR_fingerprint(target_slr), in metres.
storm_tide is COAST-RP's or the storm-tide product's (boundary_conditions.storm_tide_source);
both share COAST-RP's stations and local-MSL reference.
baseline_offset lifts MSL from the MDT epoch to 2020 (boundary_conditions.slr_baseline_offset_m,
regionalised like the fingerprints), so SLR_0 is the 2020 sea level that the analysis SLR axis
starts from.
Antarctic stations (lat < coastrp_min_lat) are dropped. SLR fingerprints are
scaled from IPCC AR6 regional projections without vertical land motion
(DOI: 10.5281/zenodo.5914710), so the levels stay independent of the year they are reached.

MDT (AVISO mdt_cnes_cls22) re-references COAST-RP from local MSL to the
geoid, matching the DEM's EGM2008 -> XGM2019e correction. It is ADDED:
H_MSL = H_geoid - MDT (data_catalog_gfm.yml), so H_geoid = H_MSL + MDT.
Subtraction is only correct for the opposite (geoid -> MSL, e.g. GEBCO) direction.
With mdt_correction.convert_conventions the MDT is also brought to the level surface and tide
system of the corrected DEM (mdt_conventions.mdt_convention_shift).

Ported from notebooks by Natalia Aleksandrova (Deltares).
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from boundaries import (  # noqa: E402
    MDT_CONVENTION_MARKER,
    STORM_TIDE_SOURCE_MARKER,
    check_scenario_mdt,
    mdt_converted,
    storm_tide_levels_path,
    storm_tide_source,
)
from config_utils import load_data_catalog, merged_waterlevel_names, retry_transient_io  # noqa: E402
from local_msl import MDT_SHIFT_VARIABLE, MDT_STATIONS_FILENAME  # noqa: E402
from mdt_conventions import mdt_convention_shift, mdt_reference_potential  # noqa: E402

logger = logging.getLogger(__name__)

# Recorded in the fingerprints file; a cache built with another global mean or AR6 component is rebuilt.
GLOBAL_MEAN_METHOD = "area_weighted"
SLR_COMPONENT = "total_minus_verticallandmotion"
# Beside the scenario files: the AR6 component their fingerprints were built from.
SLR_COMPONENT_MARKER = "slr_component.txt"
PREPROCESSED_FILENAMES = {"coast_rp": "COAST-RP_preprocessed.nc", "gfm_product": "GFM_storm_tide_levels_preprocessed.nc",
                          "coastal_rfa": "coastal_rfa_levels_preprocessed.nc"}


def _slr_names_to_metres(names: list[str]) -> list[float]:
    """Convert names like "SLR_500" (mm) to metres (0.5)."""
    return [int(name.split("_")[1]) / 1000.0 for name in names]


def _load_climate_slr_2100(
    slr_dir: Path, scenario: str, confidence: str
) -> tuple[xr.Dataset, xr.Dataset]:
    """Load AR6 regional 2100 median SLR (mm) without vertical land motion; return (gauge, grid).

    total - verticallandmotion of the medians (AR6 gives no quantiles of the difference).
    Location index < 1e9 is a tide gauge, >= 1e9 a grid cell.
    """
    def median_2100(component: str) -> xr.Dataset:
        path = slr_dir / scenario / f"{component}_{scenario}_{confidence}_confidence_values.nc"
        with retry_transient_io(xr.open_dataset, path) as ds:
            return ds.sel(years=2100, quantiles=0.5, drop=True).load()

    total, vlm = median_2100("total"), median_2100("verticallandmotion")
    if not np.array_equal(total.locations.values, vlm.locations.values):
        raise ValueError(f"AR6 {scenario} {confidence}: the total and verticallandmotion files hold different locations")
    ds = total.assign(sea_level_change=total.sea_level_change - vlm.sea_level_change)
    gauge = ds.sel(locations=ds.locations[ds.locations < 1e9])
    grid  = ds.sel(locations=ds.locations[ds.locations >= 1e9])
    return gauge, grid


def preprocess_coastrp(raw_path: Path, out_path: Path, min_lat: float) -> xr.Dataset:
    """Drop stations with lat <= min_lat (unreliable Antarctic ice-shelf output) and cache."""
    if out_path.exists():
        logger.info("COAST-RP_preprocessed.nc already exists — loading.")
        return retry_transient_io(xr.open_dataset, out_path)

    logger.info("Step 1: Preprocessing COAST-RP (removing Antarctic stations).")
    ds = retry_transient_io(xr.open_dataset, raw_path)
    n_raw = int(ds.dims["stations"])
    ds = ds.where(ds.station_y_coordinate > min_lat, drop=True)
    logger.info("  %d → %d stations (dropped %d Antarctic points) → %s",
                n_raw, int(ds.dims["stations"]), n_raw - int(ds.dims["stations"]), out_path)
    retry_transient_io(ds.to_netcdf, out_path)
    return retry_transient_io(xr.open_dataset, out_path)


def _load_mdt(mdt_path: Path, mdt_variable: str = "mdt") -> xr.DataArray:
    """Load the AVISO MDT as a 2-D lat/lon DataArray, ascending, lon in -180..180.

    Ported from GCFM_UU/workflow/src/surge.load_mdt.
    """
    with retry_transient_io(xr.open_dataset, mdt_path) as ds:
        da = ds[mdt_variable].load()

    lat_dim = next(d for d in da.dims if "lat" in d.lower())
    lon_dim = next(d for d in da.dims if "lon" in d.lower())
    for extra in [d for d in da.dims if d not in (lat_dim, lon_dim)]:
        da = da.isel({extra: 0})

    if float(da[lon_dim].max()) > 180:
        da = da.assign_coords(
            {lon_dim: xr.where(da[lon_dim] > 180, da[lon_dim] - 360, da[lon_dim])}
        )
    return da.sortby([lat_dim, lon_dim])


def _nearest_valid_grid(
    da: xr.DataArray, lon_dim: str, lon: float, lat_dim: str, lat: float, fallback_deg: float,
) -> float:
    """Return the grid value nearest (lon, lat), else nearest non-NaN within +/-fallback_deg.

    Requires ascending lat/lon (see _load_mdt). Ported from the
    01_retrieve_MDT_correction notebook's find_nearest_valid
    (https://github.com/pydata/xarray/issues/644).
    """
    val = float(da.sel({lon_dim: lon, lat_dim: lat}, method="nearest").values)
    if not np.isnan(val):
        return val

    window = da.sel({
        lon_dim: slice(lon - fallback_deg, lon + fallback_deg),
        lat_dim: slice(lat - fallback_deg, lat + fallback_deg),
    })
    if window.size == 0:
        return np.nan

    values = window.values
    valid = ~np.isnan(values)
    if not valid.any():
        return np.nan

    lons2d, lats2d = np.meshgrid(window[lon_dim].values, window[lat_dim].values)
    dist2 = (lons2d - lon) ** 2 + (lats2d - lat) ** 2
    dist2 = np.where(valid, dist2, np.inf)
    idx = np.unravel_index(np.argmin(dist2), dist2.shape)
    return float(values[idx])


def compute_mdt_correction(
    ds_coastrp: xr.Dataset, mdt_path: Path, mdt_variable: str, fallback_deg: float,
) -> xr.Dataset:
    """Look up the AVISO MDT [m] nearest each COAST-RP station.

    NaN only for stations with no valid MDT cell within +/-fallback_deg
    (enclosed seas/bays/fjords; known gap from the source notebook).
    """
    n_stations = int(ds_coastrp.dims["stations"])
    logger.info("Step 2: Looking up MDT for %d stations…", n_stations)

    mdt_da = _load_mdt(mdt_path, mdt_variable)
    lat_dim = next(d for d in mdt_da.dims if "lat" in d.lower())
    lon_dim = next(d for d in mdt_da.dims if "lon" in d.lower())

    mdt_values: list[float] = []
    for ii in range(n_stations):
        p_lon = float(ds_coastrp.station_x_coordinate.values[ii])
        p_lat = float(ds_coastrp.station_y_coordinate.values[ii])
        mdt_values.append(
            _nearest_valid_grid(mdt_da, lon_dim, p_lon, lat_dim, p_lat, fallback_deg)
        )
        if ii % 2000 == 0:
            logger.info("  MDT lookup: %d / %d stations processed", ii, n_stations)

    n_nan = int(np.isnan(mdt_values).sum())
    if n_nan:
        logger.warning(
            "%d/%d stations have no valid MDT within ±%.1f° — MDT correction "
            "will be skipped (i.e. 0) for these stations.",
            n_nan, n_stations, fallback_deg,
        )

    ds_mdt = xr.Dataset(
        {"MDT": (["stations"], np.array(mdt_values, dtype=np.float64))},
        coords={
            "station_x_coordinate": ds_coastrp.station_x_coordinate,
            "station_y_coordinate": ds_coastrp.station_y_coordinate,
        },
        attrs={"title": "MDT values at COAST-RP station locations (local MSL -> geoid, as released)"},
    )
    return ds_mdt


def write_if_changed(ds: xr.Dataset, path: Path) -> bool:
    """Write `ds` to `path` unless the file there holds identical data; return whether it wrote.

    An unchanged file keeps its mtime, so Snakemake's mtime trigger does not rerun every rule that
    reads it. The comparison is between both files as read back (values, coordinates, attributes).
    """
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    retry_transient_io(ds.to_netcdf, tmp)
    try:
        if path.exists():
            with retry_transient_io(xr.open_dataset, tmp) as new, retry_transient_io(xr.open_dataset, path) as old:
                unchanged = new.load().identical(old.load())
            if unchanged:
                tmp.unlink()
                return False
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return True


def area_mean(values: np.ndarray, lat_deg: np.ndarray) -> float:
    """Area-weighted mean over the points of a regular lon/lat grid (weights cos(lat)); NaNs skipped.

    On the AR6 1-degree grid (SSP2-4.5, 2100, median) without vertical land motion this gives
    0.556 m, AR6's global mean; with it (the relative field), 0.548 m.
    """
    ok = np.isfinite(values) & np.isfinite(lat_deg)
    return float(np.average(values[ok], weights=np.cos(np.radians(lat_deg[ok]))))


def nearest_slr_m(slr_lonlat: np.ndarray, slr_mm: np.ndarray, station_lonlat: np.ndarray) -> np.ndarray:
    """Return the AR6 value (mm -> m) nearest each station inside the open +/-1 deg box around it, else NaN.

    Nearest in plain (lon, lat) degrees, the first location on ties.
    """
    ok = np.isfinite(slr_mm) & np.isfinite(slr_lonlat).all(axis=1)
    pts, vals = slr_lonlat[ok], slr_mm[ok]
    out = np.full(len(station_lonlat), np.nan)
    # Every point of the open 1-degree box lies within sqrt(2) of the station.
    for k, cand in enumerate(cKDTree(pts).query_ball_point(station_lonlat, r=np.sqrt(2.0))):
        cand = np.sort(np.asarray(cand, dtype=int))
        d = pts[cand] - station_lonlat[k]
        cand, d = cand[(np.abs(d) < 1.0).all(axis=1)], d[(np.abs(d) < 1.0).all(axis=1)]
        if len(cand):
            out[k] = vals[cand[np.argmin(np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]))]] / 1000.0
    return out


def compute_slr_fingerprints(
    ds_coastrp: xr.Dataset,
    slr_dir: Path,
    scenario: str,
    confidence: str,
    target_slr_m: list[float],
    baseline_offset_m: float,
    slr_base_path: Path,
    fingerprints_path: Path,
) -> xr.Dataset:
    """Scale IPCC AR6 SLR fingerprints to each target global-mean SLR level [m].

    base(station) = nearest AR6 sea_level_change without vertical land motion (mm -> m; year
    2100, median; `_load_climate_slr_2100`) from the combined gauge + gridded AR6 data;
    fingerprint = base / global_mean_2100 * T, with global_mean_2100 the area-weighted mean of
    the AR6 grid (`area_mean`). Negative T lowers the sea below 2020.
    Stations with no valid SLR within +/-1 deg get the uniform global mean, so
    the output is NaN-free. `SLR_baseline_offset` is the same scaling for
    baseline_offset_m (global-mean rise from the MDT epoch to 2020).
    """
    if fingerprints_path.exists():
        cached = retry_transient_io(xr.open_dataset, fingerprints_path)
        required_keys = {f"SLR_{round(t * 1000)}mm" for t in target_slr_m} | {"SLR_baseline_offset"}
        if (required_keys.issubset(set(cached.data_vars)) and cached.attrs.get("baseline_offset_m") == baseline_offset_m
                and cached.attrs.get("global_mean") == GLOBAL_MEAN_METHOD
                and cached.attrs.get("slr_component") == SLR_COMPONENT):
            logger.info("SLR fingerprints already exist — loading.")
            return cached
        cached.close()
        logger.info("SLR fingerprints cache is stale (levels, offset, global mean or AR6 component) — regenerating.")

    n_stations = int(ds_coastrp.dims["stations"])
    logger.info("Step 3: Computing SLR fingerprints for %d stations…", n_stations)

    ds_gauge, ds_grid = _load_climate_slr_2100(slr_dir, scenario, confidence)
    ds_grid  = ds_grid.where(ds_grid.sea_level_change.notnull(), drop=True)
    ds_combined = ds_gauge.merge(ds_grid)

    mean_ori_m = area_mean(ds_grid.sea_level_change.values.astype(float), ds_grid.lat.values) / 1000.0  # mm → m
    logger.info(
        "  Global mean SLR 2100 without vertical land motion (%s, %s confidence): %.3f m",
        scenario, confidence, mean_ori_m,
    )

    station_lonlat = np.column_stack([ds_coastrp.station_x_coordinate.values, ds_coastrp.station_y_coordinate.values])
    slr_base = nearest_slr_m(np.column_stack([ds_combined.lon.values, ds_combined.lat.values]),
                             ds_combined.sea_level_change.values, station_lonlat)
    ds_combined.close()
    n_uniform_fallback = int(np.isnan(slr_base).sum())
    slr_base = np.where(np.isnan(slr_base), mean_ori_m, slr_base)

    if n_uniform_fallback:
        logger.warning(
            "%d/%d stations had no valid SLR data within ±1° — using "
            "global-mean SLR as spatially uniform proxy for these stations.",
            n_uniform_fallback, n_stations,
        )

    ds_base = xr.Dataset(
        {f"SLR_{scenario}_2100": (["stations"], np.array(slr_base, dtype=np.float64))},
        coords={
            "station_x_coordinate": ds_coastrp.station_x_coordinate,
            "station_y_coordinate": ds_coastrp.station_y_coordinate,
        },
    )
    retry_transient_io(ds_base.to_netcdf, slr_base_path)
    logger.info("  Base SLR per station saved → %s", slr_base_path)

    slr_arr = np.array(slr_base, dtype=np.float64)
    fp_vars: dict[str, tuple] = {}
    for targ in target_slr_m:
        key = f"SLR_{round(targ * 1000)}mm"
        if mean_ori_m > 0:
            scaled = slr_arr * targ / mean_ori_m
        else:
            scaled = np.zeros(n_stations, dtype=np.float64)
        fp_vars[key] = (["stations"], scaled)
    fp_vars["SLR_baseline_offset"] = (["stations"], slr_arr * baseline_offset_m / mean_ori_m if mean_ori_m > 0
                                      else np.full(n_stations, baseline_offset_m))

    ds_fp = xr.Dataset(
        fp_vars,
        coords={
            "station_x_coordinate": ds_coastrp.station_x_coordinate,
            "station_y_coordinate": ds_coastrp.station_y_coordinate,
        },
        attrs={**ds_base.attrs, "baseline_offset_m": baseline_offset_m, "global_mean": GLOBAL_MEAN_METHOD,
               "slr_component": SLR_COMPONENT, "global_mean_2100_m": mean_ori_m},
    )
    retry_transient_io(ds_fp.to_netcdf, fingerprints_path)
    logger.info("  SLR fingerprints saved → %s", fingerprints_path)
    return ds_fp


def combine_scenarios(
    ds_coastrp: xr.Dataset,
    ds_slr: xr.Dataset,
    out_dir: Path,
    return_periods: list[int],
    target_slr_m: list[float],
    nc_filename_template: str,
    nc_variable_template: str,
    mdt_arr: np.ndarray,
    baseline_offset_arr: np.ndarray,
) -> None:
    """Write total_wl = storm_tide(RP) + MDT + baseline_offset + SLR_fingerprint per (RP, SLR) [m].

    File and variable names come from boundary_conditions.nc_*_template, shared
    with extract_boundaries.py. MDT NaN -> 0 (no correction); output is NaN-free.
    Existing files are skipped.
    """
    retry_transient_io(out_dir.mkdir, parents=True, exist_ok=True)

    msl_2020 = np.nan_to_num(mdt_arr.astype(np.float64), nan=0.0) + baseline_offset_arr

    coord_template = {
        "station_x_coordinate": ds_coastrp.station_x_coordinate,
        "station_y_coordinate": ds_coastrp.station_y_coordinate,
    }

    n_written = 0
    for targ in target_slr_m:
        slr_key = f"SLR_{round(targ * 1000)}mm"
        slr_arr = ds_slr[slr_key].values.astype(np.float64)

        for rp in return_periods:
            return_period = f"RP{int(rp)}"
            waterlevel_name = f"SLR_{round(targ * 1000)}"
            filename = nc_filename_template.format(return_period=return_period, waterlevel_name=waterlevel_name)
            variable = nc_variable_template.format(return_period=return_period, waterlevel_name=waterlevel_name)
            out_path = out_dir / filename

            if out_path.exists():
                logger.debug("  %s already exists — skipping.", filename)
                continue

            rp_key = f"storm_tide_rp_{int(rp):04d}"
            storm_tide = ds_coastrp[rp_key].values.astype(np.float64)
            total_wl = (storm_tide + msl_2020) + slr_arr

            ds_scen = xr.Dataset(
                {variable: (["stations"], total_wl)},
                coords=coord_template,
            )
            retry_transient_io(ds_scen.to_netcdf, out_path)
            n_written += 1
            logger.info("  Written %s", filename)

    logger.info("Step 4 complete: %d new scenario files written to %s", n_written, out_dir)


def check_slr_component(out_dir: Path, nc_filename_template: str) -> None:
    """Refuse to resume over scenario files whose fingerprints came from another AR6 component.

    A resume skips existing scenario files, so they would stay beside the new levels; files without
    the marker predate it and were built from the AR6 total.
    """
    marker = out_dir / SLR_COMPONENT_MARKER
    built = marker.read_text().strip() if marker.exists() else "total (no marker)"
    if built != SLR_COMPONENT and any(out_dir.glob(nc_filename_template.format(return_period="*", waterlevel_name="*"))):
        raise RuntimeError(f"{out_dir} holds levels built from the AR6 {built} fingerprint, the code builds "
                           f"{SLR_COMPONENT}: rerun without --skip-existing")


def run(config: dict, force: bool = True) -> None:
    """Write per-(return_period, SLR) water-level NetCDFs plus cached intermediates.

    force=True (default) recomputes all intermediates and outputs (the MDT station file is
    replaced only when its content changes);
    the cache-hit path once kept a wrong MDT sign in on-disk output. Pass False
    only to resume an interrupted run.
    """
    wl_cfg = config["boundary_conditions"]
    adapt_cfg = config["adaptation"]
    # Union of base SLR and adaptation scenarios; must match WATERLEVEL_NAMES in Snakefile.
    all_slr_names = merged_waterlevel_names(wl_cfg, adapt_cfg)
    target_slr_m   = _slr_names_to_metres(all_slr_names)
    return_periods  = wl_cfg["return_periods"]
    coastrp_min_lat = wl_cfg["coastrp_min_lat"]

    catalog = load_data_catalog(config)
    source = storm_tide_source(config)
    levels_raw = storm_tide_levels_path(config, catalog.get_source("coast_rp").path)
    if not levels_raw.exists():
        raise FileNotFoundError(f"{levels_raw} missing: run `run_preparation.py storm_tide_product` with this "
                                "config first (or set boundary_conditions.storm_tide_source: coast_rp)")

    slr_projection = wl_cfg["slr_projection"]
    confidence   = wl_cfg["confidence_level"]
    # Catalog path is the confidence_output_files root.
    slr_dir      = Path(catalog.get_source("ipcc_ar6_slr_projections").path) / f"{confidence}_confidence"

    proc_dir     = Path(wl_cfg["station_inputs_dir"])
    out_dir      = Path(wl_cfg["waterlevel_nc_dir"])

    retry_transient_io(proc_dir.mkdir, parents=True, exist_ok=True)
    retry_transient_io(out_dir.mkdir, parents=True, exist_ok=True)

    def _maybe_delete(path: Path) -> None:
        if force and path.exists():
            path.unlink()
            logger.info("  Deleted %s (force=True)", path.name)

    # The scenario files keep their names across sources; the marker stops a resumed run
    # (force=False) from mixing them.
    marker = out_dir / STORM_TIDE_SOURCE_MARKER
    if not force and marker.exists() and marker.read_text().strip() != source:
        raise RuntimeError(f"{out_dir} holds {marker.read_text().strip()} levels, the config asks for {source}: "
                           "rerun without --skip-existing")
    if not force and marker.exists():
        check_scenario_mdt(out_dir, mdt_converted(config))
    if not force:
        check_slr_component(out_dir, wl_cfg["nc_filename_template"])
    preprocessed_path = proc_dir / PREPROCESSED_FILENAMES[source]
    _maybe_delete(preprocessed_path)
    ds_coastrp = preprocess_coastrp(levels_raw, preprocessed_path, coastrp_min_lat)
    absent = [int(rp) for rp in return_periods if f"storm_tide_rp_{int(rp):04d}" not in ds_coastrp]
    if absent:
        raise ValueError(f"{levels_raw} ({source}) has no level at RP {absent}: drop them from "
                         "boundary_conditions.return_periods or use another storm_tide_source")

    mdt_cfg = wl_cfg["mdt_correction"]
    mdt_path = Path(catalog.get_source("mdt_cnes_cls22").path)
    mdt_mapped_path = proc_dir / MDT_STATIONS_FILENAME
    # Recomputed under force but not deleted: write_if_changed keeps an identical file as it is.
    if not force and mdt_mapped_path.exists():
        logger.info("MDT-mapped station file already exists — loading.")
        with retry_transient_io(xr.open_dataset, mdt_mapped_path) as ds_cached:
            ds_mdt = ds_cached.load()
    else:
        ds_mdt = compute_mdt_correction(
            ds_coastrp, mdt_path, mdt_cfg["mdt_variable"], float(mdt_cfg["fallback_search_deg"]),
        )
    convert = mdt_converted(config)
    # Stored in either case: MDT itself stays as released, for scenarios that do not convert it.
    with retry_transient_io(xr.open_dataset, mdt_path) as ds_aviso:
        potential = mdt_reference_potential(ds_aviso, str(mdt_path))
    shift = mdt_convention_shift(ds_mdt["station_y_coordinate"].values, reference_potential_m2_s2=potential)
    mdt_arr = ds_mdt["MDT"].values + (shift if convert else 0.0)
    logger.info("  MDT conventions %s (shift median %.3f m)", "converted" if convert else "as released",
                float(np.median(shift)))

    # Scenario/confidence in the cache names, so switching either is a cache miss.
    slr_base_path     = proc_dir / f"SLR_base_{slr_projection}_{confidence}_2100.nc"
    fingerprints_path = proc_dir / f"SLR_fingerprints_{slr_projection}_{confidence}_all.nc"
    _maybe_delete(slr_base_path)
    _maybe_delete(fingerprints_path)
    ds_slr = compute_slr_fingerprints(
        ds_coastrp, slr_dir, slr_projection, confidence,
        target_slr_m, float(wl_cfg["slr_baseline_offset_m"]), slr_base_path, fingerprints_path,
    )
    baseline_offset_arr = ds_slr["SLR_baseline_offset"].values.astype(np.float64)
    # The static level (boundaries.static_station_levels) reads MDT + offset from this file.
    ds_mdt["SLR_baseline_offset"] = (["stations"], baseline_offset_arr,
                                     {"units": "m", "long_name": "regional SLR from the MDT epoch to 2020"})
    ds_mdt[MDT_SHIFT_VARIABLE] = (["stations"], shift, {
        "units": "m", "long_name": "add to MDT: level surface and tide system of the corrected DEM",
        "applied_to_scenario_files": int(convert)})
    if write_if_changed(ds_mdt, mdt_mapped_path):
        logger.info("  MDT-mapped station file saved → %s", mdt_mapped_path)
    else:
        logger.info("  MDT-mapped station file unchanged, kept → %s", mdt_mapped_path)

    nc_filename_template = wl_cfg["nc_filename_template"]
    nc_variable_template = wl_cfg["nc_variable_template"]
    if force:
        glob_pattern = nc_filename_template.format(return_period="*", waterlevel_name="*")
        for f in out_dir.glob(glob_pattern):
            f.unlink()
            logger.info("  Deleted %s (force=True)", f.name)
    retry_transient_io(marker.write_text, source)
    retry_transient_io((out_dir / MDT_CONVENTION_MARKER).write_text, "converted" if convert else "as_released")
    retry_transient_io((out_dir / SLR_COMPONENT_MARKER).write_text, SLR_COMPONENT)
    combine_scenarios(
        ds_coastrp, ds_slr, out_dir, return_periods, target_slr_m,
        nc_filename_template, nc_variable_template, mdt_arr=mdt_arr, baseline_offset_arr=baseline_offset_arr,
    )

    logger.info("All done. Run the Snakemake workflow next.")


if __name__ == "__main__":
    sys.exit(
        "prepare_boundary_conditions.py is not a standalone entry point.\n"
        "Run it via: python run_preparation.py boundary_conditions\n"
        "See run_preparation.py --help for the full list of steps."
    )
