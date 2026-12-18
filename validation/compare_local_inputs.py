"""Compare a region's local inputs (lidar DEM, local design levels) with the global ones, per class.

Entry point: main(). Each cell keeps its class from diagnose_disagreement (production run against the
benchmark); per class the script reports the local minus global ground and level, the freeboard
(level minus ground) of each setup in its own datum, and the share the sea reaches at the local level
over the local DEM, once on each cell's mean and once on its maximum (which keeps embankments that a
30 m cell averages away). Writes local_<name>_<RP>_<SLR>_classes.csv, _stats.csv and a quick-look map.

Local inputs: England and Wales the EA/NRW lidar (ODN) and the EA coastal design sea levels (ODN,
base year 2017, column t<RP>); SF Bay the USGS 10 m DEM and the CoSMoS RP100 water
elevation (both NAVD88). The global setup (DeltaDTM, global forcing) shares one datum as well, so
each freeboard is datum-free; the raw ground and level differences carry the datum offset, which the
median ground difference on hits estimates.

Usage:
    python validation/compare_local_inputs.py --config <cfg> --benchmark-key wales_nrw_floodzone_seas \
        --region severn_estuary --local-dem wales_lidar_dem --return-period RP250 --out-dir <scratch>
    python validation/compare_local_inputs.py --config <cfg> --sf-bay --local-dem sf_bay_lidar_dem_navd88 \
        --return-period RP100 --out-dir <scratch>
"""

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
import yaml  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402
from rasterio.warp import reproject  # noqa: E402

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
from config_utils import load_config, retry_transient_io  # noqa: E402
import validation as v  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnose_disagreement as dd  # noqa: E402
import sweep_forcing_friction as sw  # noqa: E402

LOCAL_CATALOG = _REPO / "snakemake_workflow" / "config" / "data_catalog_local_input.yml"
_CLASSES = (1, 11, 12, 13, 20)


def _catalog_entry(name):
    with open(LOCAL_CATALOG, encoding="utf-8") as f:
        entry = yaml.safe_load(f)[name]
    return entry


def local_dem(cfg, name, region: dd.Region):
    """Return the local DEM's (cell mean, cell max) on the region grid, NaN where unsurveyed or open water."""
    entry = _catalog_entry(name)
    path = Path(cfg["paths"]["root"]) / entry["path"]
    flat_water = entry.get("meta", {}).get("flat_fill_value")
    out = []
    with retry_transient_io(rasterio.open, path) as src:
        # The file's own nodata: the catalog's float32 minimum, written in decimal, rounds out of range.
        src_nodata = src.nodata if src.nodata is not None else entry.get("nodata")
        for rs in (Resampling.average, Resampling.max):
            dst = np.full(region.shape, np.nan, dtype="float32")
            reproject(rasterio.band(src, 1), dst, src_nodata=src_nodata, dst_transform=region.transform,
                      dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=rs, num_threads=4)
            out.append(dst)
    mean, mx = out
    if flat_water is not None:  # open water filled at one value (USGS 3DEP): not ground
        water = mx == np.float32(flat_water)
        mean[water], mx[water] = np.nan, np.nan
    return mean, mx


def ea_design_levels(cfg, rp, bbox_ext) -> pd.DataFrame:
    """Return the EA coastal design sea levels (ODN, base year 2017) at `rp` as lon/lat/level rows."""
    from cache_local_waterlevel_stations import _LOCAL_DATUM_EXCLUDED_LOCATIONS
    entry = _catalog_entry("ea_coastal_design_sea_levels")
    g = retry_transient_io(gpd.read_file, Path(cfg["paths"]["root"]) / entry["path"]).to_crs(4326)
    g = g[~g["location"].isin(_LOCAL_DATUM_EXCLUDED_LOCATIONS)]
    pad = 0.5  # stations up to ~50 km outside the window still steer the IDW at its edge
    g = g.cx[bbox_ext[0] - pad:bbox_ext[2] + pad, bbox_ext[1] - pad:bbox_ext[3] + pad]
    col = f"t{int(rp.removeprefix('RP'))}"
    return pd.DataFrame({"lon": g.geometry.x, "lat": g.geometry.y, "level_m": g[col].astype(float)})


def cosmos_levels(cfg, region: dd.Region) -> pd.DataFrame:
    """Return the CoSMoS RP100 water elevation (NAVD88) as lon/lat/level rows, one median per ~2 km bin.

    The county `waterelev` rasters hold the water surface wherever CoSMoS floods; their bin medians
    stand in for stations, so the level field reaches dry cells by the same IDW as the global forcing.
    """
    from cache_sf_bay_cosmos_stations import COSMOS_COUNTIES, WATERELEV
    root = Path(cfg["validation"]["benchmark_root"]) / "California"
    level = np.full(region.shape, np.nan, dtype="float32")
    for county in COSMOS_COUNTIES:
        with retry_transient_io(rasterio.open, f"zip://{(root / WATERELEV.format(county=county)).as_posix()}") as src:
            tmp = np.full(region.shape, np.nan, dtype="float32")
            reproject(rasterio.band(src, 1), tmp, src_nodata=-9999.0, dst_transform=region.transform,
                      dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.average)
        level = np.where(np.isnan(level), tmp, level)
    rows, cols = np.nonzero(np.isfinite(level))
    if rows.size == 0:
        sys.exit("no CoSMoS water elevation in the region")
    step = max(1, int(round(0.02 / region.transform.a)))
    df = pd.DataFrame({"bin_r": rows // step, "bin_c": cols // step, "r": rows, "c": cols, "level_m": level[rows, cols]})
    g = df.groupby(["bin_r", "bin_c"]).median()
    lon, lat = region.transform * (g["c"].to_numpy() + 0.5, g["r"].to_numpy() + 0.5)
    return pd.DataFrame({"lon": lon, "lat": lat, "level_m": g["level_m"].to_numpy()})


def _connected(ground, region: dd.Region, level):
    z = np.where(np.isfinite(ground), ground, np.inf).astype("float32")
    return dd._bathtub_connected(z, region.mask, level) & (region.mask != dd._OCEAN)


def compare(region: dd.Region, cause, dem_mean, dem_max, local_level):
    """Return (per-class table, region stats) of local against global inputs."""
    r = region
    area = dd._pixel_area_km2(r.transform, r.shape)
    reach_mean = _connected(dem_mean, r, local_level)
    reach_max = _connected(dem_max, r, local_level)
    fb_global = r.forcing - r.dem
    fb_local = local_level - dem_mean
    rows = []
    for code in _CLASSES:
        sel = (cause == code) & np.isfinite(r.dem)
        lid = sel & np.isfinite(dem_mean)
        a = float(area[sel].sum())

        def med(x, m=lid):
            return float(np.median(x[m])) if m.any() else np.nan

        def share(x, m=lid):
            return float(area[m & x].sum() / area[m].sum()) if m.any() else np.nan

        rows.append({
            "code": code, "area_km2": a, "lidar_coverage": float(area[lid].sum() / a) if a else np.nan,
            "ground_local_minus_global_p50_m": med(dem_mean - r.dem),
            "cell_max_minus_mean_p50_m": med(dem_max - dem_mean),
            "level_local_minus_global_p50_m": med(local_level - r.forcing),
            "freeboard_global_p50_m": med(fb_global),
            "freeboard_local_p50_m": med(fb_local),
            "below_global_level_share": share(fb_global >= 0),
            "below_local_level_share": share(fb_local >= 0),
            "sea_reaches_local_on_cell_mean_share": share(reach_mean),
            "sea_reaches_local_on_cell_max_share": share(reach_max),
        })
    df = pd.DataFrame(rows)
    df.insert(1, "cause", df["code"].map({c: lab for c, _, lab in dd.CAUSES}))
    stats = {"datum_offset_estimate_m (ground local - global on hits, p50)":
             df.set_index("code").loc[1, "ground_local_minus_global_p50_m"]}
    for name, wet in (("bathtub_local_cell_mean", reach_mean), ("bathtub_local_cell_max", reach_max),
                      ("bathtub_global", dd._bathtub_connected(r.dem, r.mask, r.forcing) & (r.mask != dd._OCEAN))):
        s = sw.score(r, wet.astype("float32"))
        stats.update({f"{name}_{k}": s[k] for k in ("HR", "FAR", "CSI", "bias")})
    return df, stats


def plot(region: dd.Region, cause, dem_mean, local_level, path, title):
    r = region
    ext = [r.transform.c, r.transform.c + r.transform.a * r.shape[1],
           r.transform.f + r.transform.e * r.shape[0], r.transform.f]
    relevant = np.isin(cause, _CLASSES)
    panels = [("ground: lidar - DeltaDTM (m)", np.where(np.isfinite(r.dem), dem_mean - r.dem, np.nan), 2.0),
              ("level: local - global (m)", np.where(relevant, local_level - r.forcing, np.nan), 2.0),
              ("freeboard: local - global (m)",
               np.where(relevant, (local_level - dem_mean) - (r.forcing - r.dem), np.nan), 2.0)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)
    for ax, (label, arr, lim) in zip(axes, panels):
        im = ax.imshow(arr, extent=ext, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
        ax.set_xlim(r.bbox[0], r.bbox[2])
        ax.set_ylim(r.bbox[1], r.bbox[3])
        fig.colorbar(im, ax=ax, shrink=0.7, extend="both", label=label)
    fig.suptitle(f"{title} [{dd._git_hash()}]")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--benchmark-key", default=None)
    parser.add_argument("--region", default=None, help="a region of the benchmark's catalog entry")
    parser.add_argument("--bbox", nargs=4, type=float, default=None, help="override the region's bbox")
    parser.add_argument("--name", default=None, help="output name (default: the region)")
    parser.add_argument("--sf-bay", action="store_true", help="CoSMoS benchmark and CoSMoS shoreline levels")
    parser.add_argument("--local-dem", required=True, help="entry of data_catalog_local_input.yml")
    parser.add_argument("--return-period", required=True)
    parser.add_argument("--resolution-arcsec", type=float, default=1.0)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(_REPO / "preparation"))
    cfg = load_config(args.config)
    slr = cfg["validation"]["waterlevel_name"]
    if args.sf_bay:
        from validate_sf_bay import BAY_BBOX_4326
        bbox, name = list(args.bbox or BAY_BBOX_4326), args.name or "sf_bay"
        if args.return_period != "RP100":
            parser.error("the CoSMoS levels are RP100")
    else:
        if args.benchmark_key is None:
            parser.error("--benchmark-key is required without --sf-bay")
        spec = v.load_benchmark_spec(v.load_benchmark_catalog(cfg["validation"]), args.benchmark_key)
        bbox = list(args.bbox or spec.regions[args.region])
        name = args.name or args.region
    region = dd.load_region(cfg, bbox, args.return_period, slr, args.resolution_arcsec,
                            benchmark_key=args.benchmark_key, sf_bay=args.sf_bay)
    _, _, cause, _ = dd.classify(region, *dd.production_model(cfg, region, args.return_period, slr))
    bbox_ext = list(rasterio.transform.array_bounds(*region.shape, region.transform))
    print("  local DEM ...", flush=True)
    dem_mean, dem_max = local_dem(cfg, args.local_dem, region)
    print("  local levels ...", flush=True)
    stations = cosmos_levels(cfg, region) if args.sf_bay else ea_design_levels(cfg, args.return_period, bbox_ext)
    local_level, _ = dd._forcing_field(stations, region.transform, region.shape, region.lat0)
    df, stats = compare(region, cause, dem_mean, dem_max, local_level)
    stats["n_local_stations"] = len(stations)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"local_{name}_{args.return_period}_{slr}"
    df.to_csv(out / f"{stem}_classes.csv", index=False)
    pd.Series(stats, name="value").to_csv(out / f"{stem}_stats.csv")
    plot(region, cause, dem_mean, local_level, out / f"{stem}.png",
         f"compare_local_inputs {name} {args.return_period} {slr} ({args.local_dem})")
    pd.set_option("display.width", 250)
    print(df.drop(columns="cause").round(2).to_string(index=False))
    print(pd.Series(stats).round(3).to_string())


if __name__ == "__main__":
    main()
