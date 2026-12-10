"""Rebuild a return-period test tile's boundary forcing, and the same with seeds capped at the stations.

A forcing point's series is spin_up(blended peak-relative station shape + seed), as in
build_coast_forcing. The station level of a point is the peak of the IDW-blended absolute station
series plus local MSL (the series' start level): forcing a point with it gives that blended
station hydrograph itself. Reads the run folder's resolved_config.yml (its data root replaced by this
machine's) and the storm-tide product it names; reproduces the kept sfincs.bzs only while
build_coast_forcing and the product are those the test ran with (`variants` checks this).
"""

import gzip
from pathlib import Path

import geopandas as gpd
import numpy as np
import yaml

from instability_paths import tile_model_dir  # also puts src/ and sfincs_tiles/ on sys.path

import build_coast_forcing as bcf  # noqa: E402, I001
from boundaries import storm_tide_hydrograph_path  # noqa: E402

_HYDROGRAPHS: dict = {}


def scenario_config(run_dir: Path, local_root: str) -> dict:
    """Return the run folder's resolved_config.yml with its data root replaced by `local_root`."""
    text = (run_dir / "resolved_config.yml").read_text(encoding="utf-8")
    return yaml.safe_load(text.replace(yaml.safe_load(text)["paths"]["root"], local_root))


def _weights(lonlat, hg_lonlat, series, knn, power):
    d, j = bcf._neighbours(lonlat, hg_lonlat, knn)
    near = d <= bcf.MAX_MATCH_KM
    w = np.where(near, np.maximum(d, 1e-6) ** -power, 0.0)
    has = near.any(axis=1)
    w[has] /= w[has].sum(axis=1, keepdims=True)
    w[~has, 0] = 1.0  # no station within the cap: the nearest one's series
    return w, np.where((near | ~has[:, None])[:, :, None], series[j], 0.0)


def forcing(run_dir: Path, scenario: str, tile: str, config: dict) -> dict:
    """Return the kept bzs, its rebuild, the station-level series, and each point's seed and station level."""
    return_period = int(scenario.removeprefix("RP"))
    d = tile_model_dir(run_dir, tile)
    with gzip.open(d / "sfincs.bzs.gz", "rt") as f:
        bzs = np.loadtxt(f, ndmin=2)
    pts = gpd.read_file(d / "matched_boundary_points.gpkg")
    lonlat = np.column_stack([pts.geometry.x, pts.geometry.y])
    nc = Path(storm_tide_hydrograph_path(config))
    if (nc, return_period) not in _HYDROGRAPHS:
        _HYDROGRAPHS[(nc, return_period)] = bcf.read_hydrographs(nc, return_period)
    hg_lon, hg_lat, hg, peak_hr = _HYDROGRAPHS[(nc, return_period)]
    hg_lonlat = np.column_stack([hg_lon, hg_lat])
    flooding = config["simulation"]["flooding"]
    knn, power = int(flooding["knn"]), float(flooding["idw_power"])
    window = bcf.common_window(hg[bcf.stations_used(lonlat, hg_lonlat, knn)])
    window_hr = peak_hr[window] - peak_hr[window][0]
    if len(window_hr) != len(bzs) or not np.allclose(window_hr, bzs[:, 0] / 3600.0):
        raise ValueError(f"{scenario}/{tile}: window of {len(window_hr)} steps vs {len(bzs)} in sfincs.bzs")
    shape = bcf._cell_shapes(lonlat, hg_lonlat, bcf.peak_relative_shapes(hg[:, window]), knn, power)["shape"]
    # _cell_shapes normalises to a peak of 0; the absolute blend's peak is the shift it removed.
    blend_peak = np.nanmax(np.einsum("pk,pkt->pt", *_weights(lonlat, hg_lonlat, hg[:, window], knn, power)), axis=1)
    msl = bzs[0, 1:]
    ramp_hr = float(config["sfincs"]["start_ramp_hr"])
    seed = pts["seed_level_m"].to_numpy(np.float64)
    station_level = blend_peak + msl
    return {"bzs": bzs, "seed": seed, "station_level": station_level,
            "rebuilt": bcf.spin_up(shape + seed[:, None], window_hr, msl, ramp_hr).T,
            "station_series": bcf.spin_up(shape + station_level[:, None], window_hr, msl, ramp_hr).T}
