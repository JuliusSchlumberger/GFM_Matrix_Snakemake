"""Write a tile's SFINCS boundary forcing points and hydrographs along its boundary line.

Points every FORCING_SPACING_M along the line's segments near the tile, plus the interior points
(connected_forcing.py). Each point's peak is production's eikonal seed level at its nearest
coastline cell (`production_seed_levels`), so SFINCS and the eikonal models get the same forcing;
the station line only decides where SFINCS's boundary lies. Writes
sfincs_model/matched_boundary_points.gpkg (EPSG:4326) and corrected_hydrographs.csv (elapsed_hr +
one column per point). The hydrograph shapes come from the config's
boundary_conditions.storm_tide_source: COAST-HG (RP100) or the storm-tide product's RP100
hydrographs, over the longest span every station used has data for (`common_window`).

Usage:
    python build_line_forcing.py --tile-id 1122 --base-dir-name calibration_roughness_SFINCS \\
        --lines-gpkg <root>/calibration_roughness_SFINCS/boundary_lines/1122.gpkg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
import yaml
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_paths import RETURN_PERIOD, WATERLEVEL_NAME  # noqa: E402
from gfm_config import read_root, storm_tide_hydrograph_path  # noqa: E402
from retry_io import retry_transient_io  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from flood_model import coastline_mask, idw_seed_values_at  # noqa: E402

HYDROGRAPH_VARIABLE = "hydrograph_average_tide_signal"
PRODUCT_VARIABLE = "storm_tide_hydrograph"
FORCING_RP = 100
MAX_MATCH_KM = 55.0  # ~0.5 deg of latitude; the hydrograph stations are dense along real coastline
KM_PER_DEG = 111.2
# Finer than the product's coastline nodes (1/30 deg, ~3.7 km), so SFINCS's interpolation between
# boundary points does not smooth over the seed levels' own spatial variation.
FORCING_SPACING_M = 2000.0
# Line samples this far outside the tile polygon still sit next to its boundary cells.
TILE_MARGIN_M = 5000.0
OCEAN_CODE = 1


def read_hydrographs(nc_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (lon, lat, series (n, t) m above local MSL, hours from the storm peak (t,)).

    Product: RP FORCING_RP, NaN outside a station's own window (+-72 h, or +-120 h where the
    surge lasts long). COAST-HG: 149 h, every station's peak at the same step.
    """
    with retry_transient_io(xr.open_dataset, nc_path) as ds:
        lon, lat = ds.station_x_coordinate.values, ds.station_y_coordinate.values
        if PRODUCT_VARIABLE not in ds:
            series, times = ds[HYDROGRAPH_VARIABLE].values, ds.time.values
            times = times - times[int(np.nanargmax(np.nanmean(series, axis=0)))]
        else:
            series = ds[PRODUCT_VARIABLE].sel(return_period=FORCING_RP).values.astype(np.float64)
            times = ds.time.values.astype("timedelta64[m]")  # xarray versions differ in decoding it
    return lon, lat, series, times / np.timedelta64(1, "h")


def common_window(series: np.ndarray, peak_hr: np.ndarray, window_hr: tuple[float, float] | None = None) -> slice:
    """Return the time steps in which every row of `series` has data, cut to `window_hr` if given.

    A shorter series has no levels outside its window: holding its end level instead would flood
    the land below it for days. `window_hr` is (start, end) h from the storm peak.
    """
    ok = np.isfinite(series).all(axis=0)
    if window_hr is not None:
        ok &= (peak_hr >= window_hr[0]) & (peak_hr <= window_hr[1])
    steps = np.flatnonzero(ok)
    if steps.size < 2 or steps[-1] - steps[0] + 1 != steps.size:
        raise ValueError("the hydrograph stations have no unbroken common window")
    return slice(int(steps[0]), int(steps[-1]) + 1)


def production_seed_levels(tile_dir: Path, seed_rule: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return ((n, 2) lon/lat, (n,) level_m) of production's eikonal seeds on the tile's native mask.

    As flood_model.flood_depth_dense seeds a production tile: coastline_mask cells, each the IDW
    (k = seed_rule["knn"], weights distance^-seed_rule["idw_power"]) of every row of the tile's
    boundaries gpkg (stations and coastline nodes) in its own ocean component.
    """
    with retry_transient_io(rasterio.open, tile_dir / "inputs" / "mask.tif") as src:
        mask, transform = src.read(1), src.transform
    rows, cols = np.nonzero(coastline_mask(mask, ocean_code=OCEAN_CODE, river_code=int(seed_rule["river_code"])))
    if not len(rows):
        raise ValueError(f"{tile_dir}: no coastline cell in inputs/mask.tif - nothing to take the forcing from")
    stations_gpkg = tile_dir / "inputs" / f"boundaries_{RETURN_PERIOD}_{WATERLEVEL_NAME}.gpkg"
    st = retry_transient_io(gpd.read_file, stations_gpkg)
    if st.empty:
        raise ValueError(f"{stations_gpkg}: no station")
    # cell centres, as rasterio.transform.xy
    c, r = cols + 0.5, rows + 0.5
    cells = np.column_stack([transform.c + transform.a * c + transform.b * r,
                             transform.f + transform.d * c + transform.e * r])
    # int16 cm -> float32 m as rasters.decode_waterlevel_cm (rasters needs the gfm env's hydromt)
    station_levels = st[WATERLEVEL_NAME].to_numpy().astype(np.float32) / np.float32(100.0)
    levels = idw_seed_values_at(cells, rows, cols, np.column_stack([st.geometry.x, st.geometry.y]),
                                station_levels, int(seed_rule["knn"]), mask, OCEAN_CODE,
                                float(seed_rule["idw_power"]))
    return cells, levels


def level_at_nearest_seed(points_lonlat: np.ndarray, seed_lonlat: np.ndarray,
                          seed_levels: np.ndarray) -> np.ndarray:
    """Return the level of each point's nearest seed (longitude scaled by cos(latitude))."""
    scale = np.array([np.cos(np.radians(np.mean(seed_lonlat[:, 1]))), 1.0])
    _, j = cKDTree(seed_lonlat * scale).query(points_lonlat * scale)
    return seed_levels[j]


def line_samples(lines_gpkg: Path, tile_geometry_gpkg: Path) -> gpd.GeoDataFrame:
    """Return points (EPSG:4326) at most FORCING_SPACING_M apart along the line near the tile.

    Each segment part within TILE_MARGIN_M of the tile polygon is sampled at both ends and evenly
    in between; `segment_kind` keeps the segment's kind (coastline, tile_edge, ...).
    """
    seg = retry_transient_io(gpd.read_file, lines_gpkg, layer="segments")
    tile = retry_transient_io(gpd.read_file, tile_geometry_gpkg).to_crs("EPSG:4326")
    utm = tile.estimate_utm_crs()
    near = tile.to_crs(utm).geometry.iloc[0].buffer(TILE_MARGIN_M)
    pts, kinds = [], []
    for kind, geom in zip(seg["kind"], seg.to_crs(utm).geometry):
        clipped = geom.intersection(near)
        for part in getattr(clipped, "geoms", [clipped]):
            if part.geom_type != "LineString" or part.length == 0:
                continue
            n = int(np.ceil(part.length / FORCING_SPACING_M))
            pts += [part.interpolate(d) for d in np.linspace(0.0, part.length, n + 1)]
            kinds += [kind] * (n + 1)
    out = gpd.GeoDataFrame({"segment_kind": kinds}, geometry=pts, crs=utm)
    # Segments share their end nodes; a doubled bnd point would weigh twice in SFINCS's interpolation.
    key = pd.Series(list(zip(out.geometry.x.round(), out.geometry.y.round())))
    return out[~key.duplicated().to_numpy()].to_crs("EPSG:4326").reset_index(drop=True)


def peak_relative_shapes(hg: np.ndarray) -> np.ndarray:
    """Return each hydrograph (n, t) minus its own peak (float64, max 0; NaN where it has no data)."""
    hg = hg.astype(np.float64)
    return hg - np.fmax.reduce(hg, axis=1, keepdims=True)


def _sphere_xyz_km(lonlat: np.ndarray) -> np.ndarray:
    lon, lat = np.radians(lonlat).T
    return KM_PER_DEG * np.degrees(1.0) * np.column_stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def _neighbours(lonlat: np.ndarray, hg_lonlat: np.ndarray, knn: int) -> tuple[np.ndarray, np.ndarray]:
    # Straight-line distance on the sphere, so a position has the same neighbours in any batch.
    k = min(knn, len(hg_lonlat))
    d, j = cKDTree(_sphere_xyz_km(hg_lonlat)).query(_sphere_xyz_km(lonlat), k=k)
    return d.reshape(len(lonlat), k), j.reshape(len(lonlat), k)


def stations_used(lonlat: np.ndarray, hg_lonlat: np.ndarray, knn: int) -> np.ndarray:
    """Return the stations blended at any position; a position with none near counts its nearest."""
    d, j = _neighbours(lonlat, hg_lonlat, knn)
    near = d <= MAX_MATCH_KM
    near[:, 0] = True
    return np.unique(j[near])


def blended_shapes(lonlat: np.ndarray, hg_lonlat: np.ndarray, shapes: np.ndarray, knn: int,
                   idw_power: float) -> dict[str, np.ndarray]:
    """IDW-blend the peak-relative `shapes` of each position's `knn` nearest stations.

    Weights distance^-idw_power over the stations within MAX_MATCH_KM. Returns "shape" (n, t; maximum 0 also where the blended stations peak at
    different times), "nearest" station index, "nearest_km" and "n_used"; a position with n_used
    0 has an all-zero shape. `shapes` is finite for every station used (`common_window`).
    """
    d, j = _neighbours(lonlat, hg_lonlat, knn)
    near = d <= MAX_MATCH_KM
    w = np.where(near, np.maximum(d, 1e-6) ** -idw_power, 0.0)
    has = near.any(axis=1)
    w[has] /= w[has].sum(axis=1, keepdims=True)
    # Stations beyond MAX_MATCH_KM may have no data in the window: weight 0, not 0 x NaN.
    shape = np.einsum("pk,pkt->pt", w, np.where(near[:, :, None], shapes[j], 0.0))
    return {"shape": shape - shape.max(axis=1, keepdims=True), "nearest": j[:, 0],
            "nearest_km": np.round(d[:, 0], 1), "n_used": near.sum(axis=1)}


def attach_hydrographs(points: gpd.GeoDataFrame, hydrograph_nc: Path, knn: int = 1,
                       idw_power: float = 3.0) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Give each point (EPSG:4326, `rp100_level_m`) a hydrograph peaking at its level.

    Shape: the point's `hydrograph_station` where set; else the IDW blend (weights
    distance^-idw_power) of its `knn` nearest hydrograph
    stations within MAX_MATCH_KM, points without one dropped. Blending makes the shape vary smoothly
    between neighbouring points instead of jumping where the nearest station changes. The shape is
    then shifted, not scaled, to the level. Hydrographs: elapsed_hr from the start of the stations'
    common window, one column per point.
    """
    hg_lon, hg_lat, hg, peak_hr = read_hydrographs(hydrograph_nc)
    hg_lonlat = np.column_stack([hg_lon, hg_lat])
    points = points.reset_index(drop=True).copy()
    if "hydrograph_station" not in points.columns:
        points["hydrograph_station"] = np.nan
    fixed = points["hydrograph_station"].notna().to_numpy()
    point_xy = np.column_stack([points.geometry.x, points.geometry.y])
    used = points.loc[fixed, "hydrograph_station"].to_numpy(dtype=int)
    if (~fixed).any():
        used = np.union1d(used, stations_used(point_xy[~fixed], hg_lonlat, knn))
    window = common_window(hg[used], peak_hr)
    shapes = peak_relative_shapes(hg[:, window])
    blended = np.empty((len(points), shapes.shape[1]), dtype=np.float64)
    blended[fixed] = shapes[points.loc[fixed, "hydrograph_station"].to_numpy(dtype=int)]
    keep = np.ones(len(points), dtype=bool)
    if (~fixed).any():
        blend = blended_shapes(point_xy[~fixed], hg_lonlat, shapes, knn, idw_power)
        blended[~fixed] = blend["shape"]
        points.loc[~fixed, "hydrograph_station"] = blend["nearest"]
        points.loc[~fixed, "hydrograph_dist_km"] = blend["nearest_km"]
        points.loc[~fixed, "n_hydrographs"] = blend["n_used"]
        keep[~fixed] = blend["n_used"] > 0
    if not keep.all():
        print(f"  {int((~keep).sum())} point(s) without a hydrograph station within {MAX_MATCH_KM:.0f} km - dropped")
    points, blended = points[keep].reset_index(drop=True), blended[keep]
    if points.empty:
        raise ValueError("no forcing point has a hydrograph station nearby")
    points["hydrograph_station"] = points["hydrograph_station"].astype(int)
    level = points["rp100_level_m"].to_numpy(dtype=np.float64)
    nearest = hg[points["hydrograph_station"].to_numpy()].astype(np.float64)
    points["mdt_offset_m"] = np.round(level - np.nanmax(nearest, axis=1), 4)  # vs the nearest station's own peak
    hydro = pd.DataFrame(blended.T + level)
    hydro.insert(0, "elapsed_hr", peak_hr[window] - peak_hr[window][0])
    return points, hydro


def build_line_forcing(lines_gpkg: Path, hydrograph_nc: Path, tile_dir: Path, root: Path,
                       seed_rule: dict) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Build forcing points (EPSG:4326) and matching hydrographs for a tile's boundary line.

    `seed_rule`: production's seeding parameters, knn and idw_power (config simulation.flooding)
    and river_code (tile_generation).
    """
    from connected_forcing import interior_points
    line = line_samples(lines_gpkg, tile_dir / "inputs" / "tile_geometry.gpkg")
    if line.empty:
        raise ValueError(f"{lines_gpkg}: no boundary-line segment near the tile")
    line = line.assign(kind="line", station=-1, station_index=-1)
    hg_lon, hg_lat, _, _ = read_hydrographs(hydrograph_nc)
    inner = interior_points(lines_gpkg, tile_dir, root, np.column_stack([hg_lon, hg_lat]))
    points = gpd.GeoDataFrame(pd.concat([line, inner.assign(segment_kind="")], ignore_index=True),
                              geometry="geometry", crs="EPSG:4326")
    seed_lonlat, seed_levels = production_seed_levels(tile_dir, seed_rule)
    points["rp100_level_m"] = level_at_nearest_seed(
        np.column_stack([points.geometry.x, points.geometry.y]), seed_lonlat, seed_levels)
    return attach_hydrographs(points, hydrograph_nc, knn=int(seed_rule["knn"]),
                              idw_power=float(seed_rule["idw_power"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tile-id", required=True)
    parser.add_argument("--base-dir-name", default="calibration_roughness_SFINCS")
    parser.add_argument("--lines-gpkg", required=True)
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1]
                                                 / "snakemake_workflow" / "config" / "config.yml"))
    args = parser.parse_args()

    root = read_root(Path(args.config))
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    seed_rule = {"knn": config["simulation"]["flooding"]["knn"],
                 "idw_power": config["simulation"]["flooding"]["idw_power"],
                 "river_code": config["tile_generation"]["river_code"]}
    hydrograph_nc = storm_tide_hydrograph_path(Path(args.config))
    print(f"hydrographs: {hydrograph_nc}")
    out_dir = root / args.base_dir_name / args.tile_id / "sfincs_model"
    out_dir.mkdir(parents=True, exist_ok=True)
    points, hydro = build_line_forcing(Path(args.lines_gpkg), hydrograph_nc,
                                       root / args.base_dir_name / args.tile_id, root, seed_rule)
    points.to_file(out_dir / "matched_boundary_points.gpkg", driver="GPKG")
    hydro.to_csv(out_dir / "corrected_hydrographs.csv", index=False)
    print(f"{len(points)} forcing point(s) ({int((points['kind'] == 'interior').sum())} interior); "
          f"peaks {points.rp100_level_m.min():.2f}-{points.rp100_level_m.max():.2f} m")
    print(f"Wrote {out_dir / 'matched_boundary_points.gpkg'}")
    print(f"Wrote {out_dir / 'corrected_hydrographs.csv'}")


if __name__ == "__main__":
    main()
