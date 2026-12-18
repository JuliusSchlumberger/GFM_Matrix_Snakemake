"""Split a benchmark comparison's misses by what the model's forcing could reach.

Entry point: main(). Per region it writes a class table (CSV), a class raster and a quick-look map.
A miss (benchmark wet, model dry) is either out of reach of the forcing peak - its ground stands above
the peak, or only ground above the peak leads to it - or within reach and still dry, which leaves the
attenuation as the model's reason. The peak is the inverse-distance average of the tile stations, as
the model seeds its coastline; reach is a bathtub connectivity test from the ocean cells at that
level, on the model's tile DEMs with lake and river cells on their lake/river surface. False alarms
(model wet, benchmark dry) form one class: attenuation too weak, forcing too high and protection the
model lacks all produce them, and these data cannot separate them.

Usage:
    python validation/diagnose_disagreement.py --config <cfg> --benchmark-key wales_nrw_floodzone_seas \
        --region severn_estuary --return-period RP250 --out-dir <scratch>
    python validation/diagnose_disagreement.py --config <cfg> --sf-bay --return-period RP100 --out-dir <scratch>
"""

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
import xarray as xr  # noqa: E402
import yaml  # noqa: E402
from affine import Affine  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402
from rasterio.features import geometry_mask  # noqa: E402
from rasterio.warp import reproject, transform_bounds  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from shapely.geometry import box  # noqa: E402

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
from boundaries import read_scenario_boundaries  # noqa: E402
from config_utils import load_config, load_data_catalog, retry_transient_io  # noqa: E402
from earth import KM_PER_DEG  # noqa: E402
from merge import open_depth  # noqa: E402
from rasters import decode_dem_cm, decode_waterlevel_cm  # noqa: E402
import validation as v  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _chunks import _chunks_overlapping_bbox  # noqa: E402
from _scoring import _bbox_window, _iter_blocks  # noqa: E402

# Context around the scored bbox, so connectivity and the forcing field see the open sea.
_MARGIN_DEG = 0.1
# Descriptor only: beyond this distance from the nearest ocean-coded cell a cell lies up an estuary
# or inland, where the model carries the storm tide on the lake/river surface or over land.
ESTUARY_REACH_KM = 10.0
# Elevation margin of the level comparisons: DEM noise and the 1 arcsec cell's own relief.
LEVEL_TOL_M = 0.25
_IDW_K = 5
_IDW_POWER = 3.0
_OCEAN, _LAKE, _RIVER = 1, 2, 3
# Copernicus LC100 discrete classes (the `land_use` source of the friction).
_LAND_USE = {0: "no data", 20: "shrubs", 30: "herbaceous vegetation", 40: "cropland", 50: "urban", 60: "bare",
             70: "snow/ice", 80: "permanent water", 90: "herbaceous wetland", 100: "moss/lichen",
             111: "closed forest, evergreen needle", 112: "closed forest, evergreen broad",
             113: "closed forest, deciduous needle", 114: "closed forest, deciduous broad", 115: "closed forest, mixed",
             116: "closed forest, other", 121: "open forest, evergreen needle", 122: "open forest, evergreen broad",
             123: "open forest, deciduous needle", 124: "open forest, deciduous broad", 125: "open forest, mixed",
             126: "open forest, other", 200: "open sea", 255: "no data"}

# (code, kind, label); kind in hit / miss / false_alarm / excluded
CAUSES = [
    (1, "hit", "Hit"),
    (11, "miss", "Forcing too low: ground above the forcing peak"),
    (12, "miss", "Forcing too low: below the peak, but reached only over ground above it"),
    (13, "miss", "Attenuation too strong: reachable below the peak, yet dry"),
    (15, "miss", "No model DEM"),
    (20, "false_alarm", "Model wet, benchmark dry: attenuation too weak, forcing too high or protection missing"),
    (30, "excluded", "Benchmark wet on permanent water (DeltaDTM ocean/lake/river)"),
    (31, "excluded", "Benchmark wet outside the model domain (no model value)"),
]
_COLORS = {1: "#4daf4a", 11: "#08519c", 12: "#6baed6", 13: "#54278f", 15: "#bdbdbd", 20: "#e6550d",
           30: "#c7e9c0", 31: "#737373"}


def _grid(bbox, res_deg):
    minx, miny, maxx, maxy = bbox
    width = int(np.ceil((maxx - minx) / res_deg))
    height = int(np.ceil((maxy - miny) / res_deg))
    return Affine(res_deg, 0, minx, 0, -res_deg, maxy), (height, width)


def _paste(dst, dst_transform, arr, src_transform, resampling, src_nodata):
    """Reproject `arr` onto its footprint in `dst`, filling only cells still NaN."""
    west, south, east, north = rasterio.transform.array_bounds(arr.shape[0], arr.shape[1], src_transform)
    inv = ~dst_transform
    c0, r0 = inv * (west, north)
    c1, r1 = inv * (east, south)
    c0, r0 = max(int(np.floor(c0)), 0), max(int(np.floor(r0)), 0)
    c1, r1 = min(int(np.ceil(c1)), dst.shape[1]), min(int(np.ceil(r1)), dst.shape[0])
    if c1 <= c0 or r1 <= r0:
        return
    tmp = np.full((r1 - r0, c1 - c0), np.nan, dtype="float32")
    reproject(arr.astype("float32"), tmp, src_transform=src_transform, src_crs="EPSG:4326", src_nodata=src_nodata,
              dst_transform=dst_transform * Affine.translation(c0, r0), dst_crs="EPSG:4326", dst_nodata=np.nan,
              resampling=resampling)
    cur = dst[r0:r1, c0:c1]
    dst[r0:r1, c0:c1] = np.where(np.isnan(cur), tmp, cur)


def _read_bbox(path, bbox):
    with retry_transient_io(rasterio.open, path) as src:
        window = _bbox_window(src, bbox)
        if window.width <= 0 or window.height <= 0:
            return None
        return src.read(1, window=window), src.window_transform(window), src.nodata


def _tile_inputs(cfg, bbox_ext, transform, shape, coarse: bool, rp, slr):
    """Mosaic the tiles' DEM, mask and lake/river surface; gather their forcing stations."""
    tiles = gpd.read_file(cfg["tile_grid"]["path"], bbox=tuple(bbox_ext))
    inputs_root = Path(cfg["simulation"]["preprocessing_inputs_dir"])
    dem = np.full(shape, np.nan, dtype="float32")
    mask = np.full(shape, np.nan, dtype="float32")
    surface = np.full(shape, np.nan, dtype="float32")
    stations = []
    cont = Resampling.average if coarse else Resampling.nearest
    cat = Resampling.mode if coarse else Resampling.nearest
    for tile_id in sorted(tiles["tile_id"]):
        tdir = inputs_root / str(tile_id) / "inputs"
        got = _read_bbox(tdir / "dem.tif", bbox_ext)
        if got is None:
            continue
        arr, t, nod = got
        _paste(dem, transform, np.where(arr == nod, np.nan, decode_dem_cm(arr)), t, cont, np.nan)
        arr, t, nod = _read_bbox(tdir / "mask.tif", bbox_ext)
        _paste(mask, transform, np.where(arr == nod, np.nan, arr), t, cat, np.nan)
        lrs = tdir / "lake_river_surface.tif"
        if lrs.exists():
            arr, t, _ = _read_bbox(lrs, bbox_ext)
            _paste(surface, transform, arr, t, cont, np.nan)
        b = read_scenario_boundaries(tdir / "boundaries.gpkg", rp, slr)
        stations.append(pd.DataFrame({"lon": b.geometry.x, "lat": b.geometry.y,
                                      "level_m": decode_waterlevel_cm(b[slr].to_numpy())}))
    if not stations:
        sys.exit(f"no tile inputs over {bbox_ext}")
    st = pd.concat(stations).drop_duplicates(["lon", "lat"]).reset_index(drop=True)
    return dem, mask, surface, st


def _forcing_field(stations, transform, shape, lat0):
    """IDW forcing level and distance to the nearest station (km) on a ~1 km grid, upsampled."""
    step = max(1, int(round(0.01 / transform.a)))
    rows = np.arange(0, shape[0], step) + step / 2
    cols = np.arange(0, shape[1], step) + step / 2
    cc, rr = np.meshgrid(cols, rows)
    lon, lat = transform * (cc, rr)
    kx = np.cos(np.radians(lat0)) * KM_PER_DEG
    tree = cKDTree(np.c_[stations["lon"] * kx, stations["lat"] * KM_PER_DEG])
    k = min(_IDW_K, len(stations))
    dist, idx = tree.query(np.c_[lon.ravel() * kx, lat.ravel() * KM_PER_DEG], k=k)
    dist, idx = dist.reshape(len(dist), -1), idx.reshape(len(idx), -1)
    w = 1.0 / np.maximum(dist, 1e-3) ** _IDW_POWER
    level = (w * stations["level_m"].to_numpy()[idx]).sum(1) / w.sum(1)
    zoom = (shape[0] / len(rows), shape[1] / len(cols))
    up = [ndimage.zoom(a.reshape(len(rows), len(cols)), zoom, order=1, mode="nearest")[:shape[0], :shape[1]]
          for a in (level, dist[:, 0])]
    return up[0].astype("float32"), up[1].astype("float32")


def _model_on_grid(cfg, bbox_ext, rp, slr, transform, shape, threshold_m, coarse: bool):
    wet = np.full(shape, np.nan, dtype="float32")
    depth = np.full(shape, np.nan, dtype="float32")
    rs = Resampling.average if coarse else Resampling.nearest
    for path in _chunks_overlapping_bbox(cfg, bbox_ext, rp, slr):
        with open_depth(path) as src:
            window = _bbox_window(src, bbox_ext)
            if window.width <= 0 or window.height <= 0:
                continue
            for _, _, d, t in _iter_blocks(src, window):
                valid = d != -9999.0
                if not valid.any():
                    continue
                is_wet = valid & (d > threshold_m)
                _paste(wet, transform, np.where(valid, is_wet.astype("float32"), np.nan), t, rs, np.nan)
                _paste(depth, transform, np.where(is_wet, d, np.nan), t, rs, np.nan)
    return wet, depth


def _benchmark_vector(val_cfg, key, transform, shape, bbox_ext, supersample):
    catalog = v.load_benchmark_catalog(val_cfg)
    spec = v.load_benchmark_spec(catalog, key)
    gdf = catalog.get_geodataframe(spec.key, bbox=list(bbox_ext))
    gdf = v.filter_benchmark(gdf, spec).to_crs(4326) if gdf is not None and not gdf.empty else gdf
    fraction = np.zeros(shape, dtype="float32")
    if gdf is None or gdf.empty:
        return fraction, spec
    sindex = gdf.sindex
    strip = 2000
    for r0 in range(0, shape[0], strip):
        h = min(strip, shape[0] - r0)
        t = transform * Affine.translation(0, r0)
        bounds = rasterio.transform.array_bounds(h, shape[1], t)
        idx = list(sindex.query(box(*bounds), predicate="intersects"))
        if idx:
            fraction[r0:r0 + h] = v.benchmark_fraction_from_vector(gdf.iloc[idx], t, "EPSG:4326", (h, shape[1]),
                                                                   supersample=supersample)
    return fraction, spec


def _benchmark_cosmos(val_cfg, transform, shape, bbox, threshold_m):
    from validate_sf_bay import _rasterize_surveyed_domain
    root = Path(val_cfg["benchmark_root"]) / "California" / "flooding"
    fraction = np.full(shape, np.nan, dtype="float32")
    with rasterio.open(root / "sf_bay_flddepth_slr000_w100_mosaic.tif") as src:
        window = _bbox_window(src, transform_bounds("EPSG:4326", src.crs, *bbox))
        # Decimated to ~10 m: the full 2 m window does not fit in memory, and the analysis grid
        # is coarser still.
        step = max(1, int(10.0 / abs(src.res[0])))
        out_shape = (max(1, int(window.height // step)), max(1, int(window.width // step)))
        d = src.read(1, window=window, out_shape=out_shape, resampling=Resampling.nearest)
        src_transform = src.window_transform(window) * Affine.scale(window.width / out_shape[1],
                                                                    window.height / out_shape[0])
        valid = ~np.isnan(d) if src.nodata is None or np.isnan(src.nodata) else d != src.nodata
        ind = np.where(valid, (d > threshold_m).astype("float32"), np.nan)
        reproject(ind, fraction, src_transform=src_transform, src_crs=src.crs, src_nodata=np.nan,
                  dst_transform=transform, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.average)
    surveyed = _rasterize_surveyed_domain(root / "sf_bay_county_bbox_union.gpkg", transform, shape, "EPSG:4326")
    return np.where(surveyed, np.nan_to_num(fraction, nan=0.0), np.nan), surveyed


def _sea_distance_km(mask, transform, lat0):
    ocean = mask == _OCEAN
    if not ocean.any():
        return np.full(mask.shape, np.inf, dtype="float32")
    sampling = (abs(transform.e) * KM_PER_DEG, transform.a * KM_PER_DEG * np.cos(np.radians(lat0)))
    return ndimage.distance_transform_edt(~ocean, sampling=sampling).astype("float32")


def _bathtub_connected(z_eff, mask, forcing):
    passable = (mask == _OCEAN) | (z_eff <= forcing)
    labels, _ = ndimage.label(passable, structure=np.ones((3, 3)))
    seeds = np.unique(labels[(mask == _OCEAN) & (labels > 0)])
    return np.isin(labels, seeds) & (labels > 0)


@dataclass
class Region:
    """A region's model inputs, benchmark and scope on one analysis grid (`load_region`)."""

    bbox: list[float]
    transform: Affine
    shape: tuple[int, int]
    lat0: float
    dem: np.ndarray
    mask: np.ndarray
    surface: np.ndarray
    stations: pd.DataFrame
    forcing: np.ndarray
    station_km: np.ndarray
    sea_km: np.ndarray
    fraction: np.ndarray
    water: np.ndarray
    in_country: np.ndarray
    in_bbox: np.ndarray
    land_use: np.ndarray
    country_iso: str
    res_arcsec: float
    threshold_m: float
    wet_fraction: float


def load_region(cfg, bbox, rp, slr, res_arcsec, benchmark_key=None, sf_bay=False, supersample=3) -> Region:
    """Load the tile inputs, forcing, benchmark and scoring scope over `bbox` plus a margin."""
    val_cfg = cfg["validation"]
    threshold_m = float(val_cfg["primary_threshold_m"])
    coarse = res_arcsec > 1
    bbox_ext = [bbox[0] - _MARGIN_DEG, bbox[1] - _MARGIN_DEG, bbox[2] + _MARGIN_DEG, bbox[3] + _MARGIN_DEG]
    transform, shape = _grid(bbox_ext, res_arcsec / 3600.0)
    lat0 = 0.5 * (bbox[1] + bbox[3])
    gfm_catalog = load_data_catalog(cfg)

    print("  tile inputs ...", flush=True)
    dem, mask, surface, stations = _tile_inputs(cfg, bbox_ext, transform, shape, coarse, rp, slr)
    forcing, station_km = _forcing_field(stations, transform, shape, lat0)
    print("  benchmark ...", flush=True)
    water = v.read_permanent_water_mask(gfm_catalog, val_cfg["permanent_water_source"],
                                        val_cfg["permanent_water_codes"], bbox_ext, transform, shape)
    if sf_bay:
        fraction, in_country = _benchmark_cosmos(val_cfg, transform, shape, bbox_ext, threshold_m)
        country_iso = "USA"
    else:
        fraction, spec = _benchmark_vector(val_cfg, benchmark_key, transform, shape, bbox_ext, supersample)
        country_iso = spec.country_iso
        iso_lookup = v.load_iso_lookup(gfm_catalog, val_cfg["iso_lookup_source"])
        in_country = v.read_country_mask(gfm_catalog, val_cfg["geogunit_source"], iso_lookup, country_iso, bbox_ext,
                                         transform, shape, geogunit_ids=spec.geogunit_ids)
        if spec.score_beyond_border:  # as validation.window_scoring_domain
            in_country = in_country | (np.nan_to_num(fraction, nan=0.0) > 0)
    land_use = gfm_catalog.get_rasterdataset("land_use", bbox=bbox_ext)
    land_use_grid = np.zeros(shape, dtype="float32")
    reproject(land_use.values.astype("float32"), land_use_grid, src_transform=land_use.raster.transform,
              src_crs="EPSG:4326", dst_transform=transform, dst_crs="EPSG:4326", resampling=Resampling.nearest)
    in_bbox = np.zeros(shape, dtype=bool)
    win = rasterio.windows.from_bounds(*bbox, transform=transform).round_offsets().round_lengths()
    in_bbox[win.toslices()] = True
    return Region(bbox, transform, shape, lat0, dem, mask, surface, stations, forcing, station_km,
                  _sea_distance_km(mask, transform, lat0), np.nan_to_num(fraction, nan=0.0), water, in_country,
                  in_bbox, land_use_grid.astype("int16"), country_iso, res_arcsec, threshold_m,
                  float(val_cfg["benchmark_wet_fraction"]))


def production_model(cfg, region: Region, rp, slr):
    """Return the production run's (wet fraction, depth m) on the region grid."""
    print("  model ...", flush=True)
    bbox_ext = list(rasterio.transform.array_bounds(*region.shape, region.transform))
    return _model_on_grid(cfg, bbox_ext, rp, slr, region.transform, region.shape, region.threshold_m,
                          region.res_arcsec > 1)


def sfincs_model(cfg, region: Region, sfincs_base: str, rp):
    """Return SFINCS's (wet fraction, depth m) on the region grid, NaN outside its active cells.

    Each calibration tile contributes its downscaled peak depth (hmax_subgrid.tif, 30 m, dry = NaN)
    inside its own tile polygon, as the production mosaic does; tiles without a SFINCS run stay NaN.
    """
    print("  SFINCS ...", flush=True)
    root = Path(cfg["paths"]["root"]) / sfincs_base
    resolved = root / "resolved_config.yml"
    if resolved.exists():
        run_rp = yaml.safe_load(resolved.read_text()).get("calibration_return_period")
        if run_rp is not None and f"RP{run_rp}" != rp:
            sys.exit(f"{root} holds SFINCS at RP{run_rp}, not {rp}")
    bbox_ext = list(rasterio.transform.array_bounds(*region.shape, region.transform))
    tiles = gpd.read_file(cfg["tile_grid"]["path"], bbox=tuple(bbox_ext)).sort_values("tile_id")
    wet = np.full(region.shape, np.nan, dtype="float32")
    depth = np.full(region.shape, np.nan, dtype="float32")
    rs = Resampling.average if region.res_arcsec > 1 else Resampling.nearest
    for tile in tiles.itertuples():
        sdir = root / str(tile.tile_id) / "sfincs_model"
        if not (sdir / "hmax_subgrid.tif").exists():
            print(f"  no SFINCS run for tile {tile.tile_id}", flush=True)
            continue
        with retry_transient_io(rasterio.open, sdir / "hmax_subgrid.tif") as src:
            h, t, crs = src.read(1), src.transform, src.crs
        with xr.open_dataset(sdir / "sfincs_map.nc") as ds:
            msk = ds["msk"].values
        # The subgrid nests the (n, m) main grid at an integer factor, rows in the same order.
        f = h.shape[0] // msk.shape[0]
        if (msk.shape[0] * f, msk.shape[1] * f) != h.shape:
            sys.exit(f"{sdir}: SFINCS grid {msk.shape} does not nest into the subgrid {h.shape}")
        active = np.kron(np.nan_to_num(msk) > 0, np.ones((f, f), dtype=bool))
        is_wet = np.isfinite(h) & (h > region.threshold_m)
        own = geometry_mask([tile.geometry], out_shape=region.shape, transform=region.transform, invert=True)
        for dst, arr in ((wet, np.where(active, is_wet.astype("float32"), np.nan)),
                         (depth, np.where(is_wet, h, np.nan).astype("float32"))):
            tmp = np.full(region.shape, np.nan, dtype="float32")
            reproject(arr, tmp, src_transform=t, src_crs=crs, src_nodata=np.nan, dst_transform=region.transform,
                      dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=rs)
            sel = own & np.isnan(dst)
            dst[sel] = tmp[sel]
    return wet, depth


def classify(region: Region, model_wet_frac, model_depth, forcing_offset_m: float = 0.0):
    """Return (class table, stats, class raster, land use of misses and false alarms) for one model result.

    `forcing_offset_m` raises the forcing reference with the forcing a model run was given.
    """
    r = region
    forcing = r.forcing + np.float32(forcing_offset_m)
    model_domain = np.isfinite(model_wet_frac)
    model_wet = model_domain & (model_wet_frac >= 0.5) & ~r.water
    bench_wet = r.fraction >= r.wet_fraction
    domain = r.in_bbox & r.in_country & ~r.water & model_domain
    z_eff = np.where(np.isin(r.mask, (_LAKE, _RIVER)) & np.isfinite(r.surface), r.surface, r.dem)
    connected = _bathtub_connected(np.where(np.isfinite(z_eff), z_eff, np.inf), r.mask, forcing)

    cause = np.zeros(r.shape, dtype="uint8")
    hit = domain & model_wet & bench_wet
    miss = domain & ~model_wet & bench_wet
    fa = domain & model_wet & ~bench_wet
    cause[hit] = 1
    above = r.dem - forcing
    cause[miss & ~np.isfinite(r.dem)] = 15
    m = miss & np.isfinite(r.dem)
    cause[m & (above > LEVEL_TOL_M)] = 11
    below = m & (above <= LEVEL_TOL_M)
    cause[below & ~connected] = 12
    cause[below & connected] = 13
    cause[fa] = 20
    excluded = r.in_bbox & r.in_country & bench_wet & ~domain
    cause[excluded & r.water] = 30
    cause[excluded & ~r.water & ~model_domain] = 31

    area = _pixel_area_km2(r.transform, r.shape)
    df = pd.DataFrame([{"code": code, "kind": kind, "cause": label, "area_km2": float(area[cause == code].sum())}
                       for code, kind, label in CAUSES])
    totals = df.groupby("kind")["area_km2"].transform("sum")
    df["share_of_kind"] = np.where(totals > 0, df["area_km2"] / totals, np.nan)

    lu = pd.concat({kind: pd.DataFrame({"land_use": r.land_use[sel], "area_km2": area[sel]})
                    .groupby("land_use")["area_km2"].sum() for kind, sel in (("miss", miss), ("false_alarm", fa))},
                   axis=1).fillna(0.0)
    lu = lu.rename(index=lambda c: f"{c} {_LAND_USE.get(int(c), '?')}").sort_values("miss", ascending=False)

    tp, fp, fn = (float(area[x].sum()) for x in (hit, fa, miss))
    water_in = r.in_bbox & r.in_country & r.water
    w_wet = float(area[water_in & bench_wet].sum())
    w_dry = float(area[water_in & ~bench_wet].sum())
    nodata_wet = float(area[excluded & ~r.water & ~model_domain].sum())
    far = r.sea_km > ESTUARY_REACH_KM
    wse = r.dem + np.nan_to_num(model_depth, nan=0.0)
    stats = {
        "HR": tp / (tp + fn) if tp + fn else np.nan,
        "FAR": fp / (tp + fp) if tp + fp else np.nan,
        "CSI": tp / (tp + fp + fn) if tp + fp + fn else np.nan,
        "EB": fp / (fp + fn) if fp + fn else np.nan,
        "CSI_with_benchmark_wet_water_as_hits": (tp + w_wet) / (tp + fp + fn + w_wet),
        "CSI_with_all_water_in_country_as_model_wet": (tp + w_wet) / (tp + fp + fn + w_wet + w_dry),
        "CSI_with_outside_model_domain_as_misses": tp / (tp + fp + fn + nodata_wet),
        "water_benchmark_wet_km2": w_wet, "water_benchmark_dry_km2": w_dry,
        "forcing_level_median_m": float(np.nanmedian(forcing[domain])) if domain.any() else np.nan,
        "forcing_offset_m": forcing_offset_m,
        "n_stations": len(r.stations), "resolution_arcsec": r.res_arcsec, "country": r.country_iso,
    }
    for code in (11, 12, 13, 20):
        sel = cause == code
        stats[f"class_{code}_share_beyond_{ESTUARY_REACH_KM:g}_km_of_open_sea"] = (
            float(area[sel & far].sum() / area[sel].sum()) if sel.any() else np.nan)
    sel = cause == 11
    stats["class_11_ground_above_peak_p50_p90_m"] = (
        f"{np.nanpercentile(above[sel], 50):.2f} / {np.nanpercentile(above[sel], 90):.2f}" if sel.any() else "")
    sel = cause == 13
    stats["class_13_ground_below_peak_p50_p90_m"] = (
        f"{np.nanpercentile(-above[sel], 50):.2f} / {np.nanpercentile(-above[sel], 90):.2f}" if sel.any() else "")
    sel = cause == 20
    stats["class_20_model_level_below_peak_p50_p90_m"] = (
        f"{np.nanpercentile((forcing - wse)[sel], 50):.2f} / {np.nanpercentile((forcing - wse)[sel], 90):.2f}"
        if sel.any() else "")
    return df, stats, cause, lu


def write_outputs(region: Region, df, stats, cause, land_use, out_dir: Path, stem: str, title: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{stem}.csv", index=False)
    pd.Series(stats).to_csv(out_dir / f"{stem}_stats.csv", header=["value"])
    land_use.to_csv(out_dir / f"{stem}_land_use_km2.csv")
    profile = {"driver": "GTiff", "dtype": "uint8", "count": 1, "crs": "EPSG:4326", "transform": region.transform,
               "width": cause.shape[1], "height": cause.shape[0], "compress": "lzw", "nodata": 0}
    with rasterio.open(out_dir / f"{stem}.tif", "w", **profile) as dst:
        dst.write(cause, 1)
    plot_causes(cause, region.water, region.transform, region.bbox, df, out_dir / f"{stem}.png", title)


def _pixel_area_km2(transform, shape):
    lat = transform.f + transform.e * (np.arange(shape[0]) + 0.5)
    row = (transform.a * KM_PER_DEG) * np.cos(np.radians(lat)) * (abs(transform.e) * KM_PER_DEG)
    return np.repeat(row[:, None], shape[1], axis=1).astype("float32")


def _git_hash():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=_REPO, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


_GROUPS = [("miss", "Miss (benchmark wet, model dry)"), ("false_alarm", "False alarm (model wet, benchmark dry)"),
           ("other", "Other")]


def plot_causes(cause, water, transform, bbox, df, path, title):
    """Quick-look: the cause map over `bbox` and the miss and false-alarm area stacked by cause."""
    win = rasterio.windows.from_bounds(*bbox, transform=transform).round_offsets().round_lengths()
    c = cause[win.toslices()]
    w = water[win.toslices()]
    codes = [code for code, _, _ in CAUSES]
    lut = np.zeros(256, dtype="uint8")
    for i, code in enumerate(codes, start=2):
        lut[code] = i
    img = lut[c]
    img[(c == 0) & w] = 1
    cmap = ListedColormap(["#f0f0f0", "#deebf7"] + [_COLORS[k] for k in codes])
    fig, (ax, axb) = plt.subplots(1, 2, figsize=(14, 9), gridspec_kw={"width_ratios": [3, 1]})
    ax.imshow(img, cmap=cmap, vmin=0, vmax=len(codes) + 1, interpolation="nearest",
              extent=(bbox[0], bbox[2], bbox[1], bbox[3]))
    ax.set_aspect(1 / np.cos(np.radians(0.5 * (bbox[1] + bbox[3]))))
    handles = []
    for kind, header in _GROUPS:
        handles.append(Patch(color="none", label=header))
        for code, k, label in CAUSES:
            if (k == kind) or (kind == "other" and k in ("hit", "excluded")):
                handles.append(Patch(color=_COLORS[code], label=f"  {code}: {label}"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.06), fontsize=7, ncol=1, frameon=False)

    area = df.set_index("code")["area_km2"]
    label_min = 0.04 * df[df["kind"].isin(["miss", "false_alarm"])].groupby("kind")["area_km2"].sum().max()
    for x, kind in enumerate(("miss", "false_alarm")):
        bottom = 0.0
        for code, k, _ in CAUSES:
            if k == kind and area[code] > 0:
                axb.bar(x, area[code], bottom=bottom, color=_COLORS[code], width=0.6)
                if area[code] > label_min:
                    axb.text(x, bottom + area[code] / 2, str(code), ha="center", va="center", fontsize=7, color="w")
                bottom += area[code]
    hit = area[1]
    axb.set_xticks([0, 1], ["Miss", "False alarm"])
    axb.set_ylabel("Area (km²)")
    axb.set_title(f"hit {hit:.1f} km²", fontsize=8)
    axb.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{title} [{_git_hash()}]", fontsize=9)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--benchmark-key", default=None)
    parser.add_argument("--region", default=None, help="a region of the benchmark's catalog entry")
    parser.add_argument("--bbox", nargs=4, type=float, default=None, help="override the region's bbox")
    parser.add_argument("--name", default=None, help="output name (default: the region)")
    parser.add_argument("--sf-bay", action="store_true", help="score against the CoSMoS depth mosaic")
    parser.add_argument("--return-period", required=True)
    parser.add_argument("--resolution-arcsec", type=float, default=1.0)
    parser.add_argument("--sfincs-base", default=None,
                        help="score SFINCS from this calibration under paths.root (e.g. sfincs_comparison, "
                             "sfincs_rp_test/RP500) and the production run on SFINCS's domain")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    slr = cfg["validation"]["waterlevel_name"]
    if args.sf_bay:
        from validate_sf_bay import BAY_BBOX_4326
        bbox, name = list(args.bbox or BAY_BBOX_4326), args.name or "sf_bay"
    else:
        if args.benchmark_key is None:
            parser.error("--benchmark-key is required without --sf-bay")
        spec = v.load_benchmark_spec(v.load_benchmark_catalog(cfg["validation"]), args.benchmark_key)
        bbox = list(args.bbox or spec.regions[args.region])
        name = args.name or args.region
    stem = f"causes_{name}_{args.return_period}_{slr}"
    title = f"diagnose_disagreement {name} {args.return_period} {slr}"
    region = load_region(cfg, bbox, args.return_period, slr, args.resolution_arcsec,
                         benchmark_key=args.benchmark_key, sf_bay=args.sf_bay)
    model_wet, model_depth = production_model(cfg, region, args.return_period, slr)
    runs = {"": (model_wet, model_depth)}
    if args.sfincs_base:
        sf_wet, sf_depth = sfincs_model(cfg, region, args.sfincs_base, args.return_period)
        off = np.isnan(sf_wet)
        runs = {"_sfincs": (sf_wet, sf_depth),
                "_production_on_sfincs_domain": (np.where(off, np.nan, model_wet), np.where(off, np.nan, model_depth))}
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 110)
    for suffix, (wet, depth) in runs.items():
        df, stats, cause, land_use = classify(region, wet, depth)
        write_outputs(region, df, stats, cause, land_use, Path(args.out_dir), stem + suffix, title + suffix)
        print(suffix or "production")
        print(df.to_string(index=False))
        print(pd.Series(stats).to_string())
        print(land_use.head(8).to_string())


if __name__ == "__main__":
    main()
