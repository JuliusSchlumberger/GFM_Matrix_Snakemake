"""Diagnostics of the storm-tide product's open choices on production's inputs (INPUT_ANALYSIS.md §8.7).

Stages (each writes <out-dir>/<stage>/ parquet and csv tables):
  tide_neighbours  the tide factor's neighbour gauges within tide_correction.CORRECTION_KM: all,
               connected through GEBCO water (elevation < 0) or through water outside the OSM land
               polygons (production; tide_correction.WATER_CELL_M cells), FES amplitude within a
               factor TIDE_SIMILAR_RULE of the point's (TIDE_SIMILAR as sensitivity), and both; the
               tide amplitude at the usable tide gauges and the levels at the scored gauges, gauge
               site left out
  gauge_series one pass over the gauge pairs' GESLA and GTSM records (1979-2024, common years):
               skew-surge quantiles by high-water height tertile (gauge and GTSM on FES), monthly
               climatologies of the gauge residual, GTSM and FES Sa+Ssa, and the months of the
               gauge's annual maxima; needs the gauge GTSM store (cache gtsm_surge_gauges)
  gauge_analysis  from gauge_series: skew-surge quantiles of the top against the bottom high-water
               tertile; the gauge-minus-GTSM seasonal cycle at the months of the gauge's annual
               maxima, beside FES Sa+Ssa
  despike_tracks  GTSM hours the despike drops within the IBTrACS mask hours and outside, at the
               stations with a TC part

Gauge reference and tide factor left out as in `level_product_gauges.GaugeCheck`.

Usage:
    python studies/boundary_forcing/review_diagnostics.py <stage> [...] --product-dir <storm_tide_product_dir> \
        --out-dir <dir> [--sources-dir <study>/level_sources] [--override local.yml] [--workers 4]
"""

import argparse
import copy
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import Window, from_bounds
from rasterio.windows import transform as window_transform
from shapely import STRtree, box, unary_union
from sklearn.neighbors import BallTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from along_water import along_water_distances, land_water_window, window_bounds  # noqa: E402
from config_utils import catalog_source_path, load_config, load_data_catalog  # noqa: E402
from gesla import DEDUP_KM  # noqa: E402
from logs import configure_logging  # noqa: E402
from gtsm_series import load_series, station_series  # noqa: E402
from level_product_gauges import (  # noqa: E402
    GAUGE_RPS,
    PRODUCTION_RECORD,
    GaugeCheck,
    breakdown_groups,
    scores,
)
import storm_tide_product as stp  # noqa: E402
import skew_surge as ss  # noqa: E402
import tide_statistics as ts  # noqa: E402
import tide_correction as tdc  # noqa: E402
import tide_prediction as tp  # noqa: E402
from study_paths import study_dir  # noqa: E402
from earth import KM_PER_DEG  # noqa: E402

TIDE_SIMILAR_RULE = 1.2  # a neighbour shares the point's tidal regime if FES's amplitudes differ by < 20%
TIDE_SIMILAR = (1.1, 1.2, 1.5)
TERTILE_QUANTILES = (0.99, 0.999)
WINDOW_MARGIN_KM = 5.0


class OsmWater:
    """`along_water.land_water_window` on the OSM land polygons, read once over the windows of `points`."""

    def __init__(self, path: Path, points: np.ndarray, half_km: float):
        boxes = [box(*window_bounds(x, y, half_km)) for x, y in points]
        self.land = gpd.read_file(path, mask=unary_union(boxes)).geometry.to_numpy()
        self.tree = STRtree(self.land)

    def __call__(self, lon: float, lat: float, half_km: float):
        hits = self.tree.query(box(*window_bounds(lon, lat, half_km)))
        water, rc = land_water_window(self.land[hits], lon, lat, half_km, tdc.WATER_CELL_M, tdc.WATER_SUPERSAMPLE)
        return water, tdc.WATER_CELL_M, rc


def _gebco_water(src):
    return lambda lon, lat, half_km: _water_window(src, lon, lat, half_km)


def _water_window(src, lon: float, lat: float, half_km: float):
    """GEBCO water (elevation < 0) around a point on ~square cells, its cell size (m) and a lon/lat -> (row, col)."""
    dlat = half_km / KM_PER_DEG
    dlon = dlat / max(np.cos(np.radians(lat)), 0.05)
    # clipped at the raster edge: neighbours across the antimeridian are not connected
    window = from_bounds(lon - dlon, lat - dlat, lon + dlon, lat + dlat, src.transform).round_offsets()         .round_lengths().intersection(Window(0, 0, src.width, src.height))
    z = src.read(1, window=window)
    water = (z < 0) & (z != src.nodata)
    t = window_transform(window, src.transform)
    # merge columns to ~square cells; a merged column is water where any of its columns is, so channels stay open
    n_cols = max(2, int(round(water.shape[1] * np.cos(np.radians(lat)))))
    edges = np.linspace(0, water.shape[1], n_cols + 1).astype(int)
    square = np.stack([water[:, a:b].any(axis=1) for a, b in zip(edges[:-1], edges[1:])], axis=1)
    col_deg = (water.shape[1] * t.a) / n_cols

    def rc(lonlat: np.ndarray) -> np.ndarray:
        return np.column_stack([np.clip(((t.f - lonlat[:, 1]) / -t.e).astype(int), 0, square.shape[0] - 1),
                                np.clip(((lonlat[:, 0] - t.c) / col_deg).astype(int), 0, n_cols - 1)])
    return square, abs(t.e) * KM_PER_DEG * 1000.0, rc


def _along_km(water_window, point: np.ndarray, others: np.ndarray, radius_km: float) -> np.ndarray:
    """Water-path distance (km) from `point` (lon, lat) to each of `others`; inf where not connected."""
    if not len(others):
        return np.zeros(0)
    water, cell_m, rc = water_window(float(point[0]), float(point[1]), radius_km + WINDOW_MARGIN_KM)
    return along_water_distances(water, cell_m, rc(point[None, :]), rc(others), limit_m=radius_km * 1000.0)[0] / 1000.0


def _neighbour_factors(points: np.ndarray, fes_amp_points: np.ndarray, g_lonlat: np.ndarray, g_fes_amp: np.ndarray,
                       log_ratio: np.ndarray, exclude: list[np.ndarray], waters: dict) -> pd.DataFrame:
    """Tide factor per point under each neighbour rule; `exclude`: gauge rows left out per point.

    `waters`: water-window source per name (GEBCO, OSM), each giving an along-water rule.
    """
    tree = BallTree(np.radians(g_lonlat[:, ::-1]), metric="haversine")
    near, dist = tree.query_radius(np.radians(points[:, ::-1]), r=tdc.CORRECTION_KM / stp.EARTH_RADIUS_KM,
                                   return_distance=True)
    rows = []
    for j, (i, d) in enumerate(zip(near, dist)):
        keep = ~np.isin(i, exclude[j]) & np.isfinite(log_ratio[i])
        i = i[keep]
        similar = np.abs(np.log(g_fes_amp[i] / fes_amp_points[j]))
        rules = {"within 25 km": np.ones(len(i), bool)}
        for name, water_window in waters.items():
            rules[f"along water ({name})"] = np.isfinite(_along_km(water_window, points[j], g_lonlat[i],
                                                                   tdc.CORRECTION_KM))
        rules |= {f"FES amplitude within x{x:g}": similar <= np.log(x) for x in TIDE_SIMILAR}
        rules[f"along water (GEBCO) + FES within x{TIDE_SIMILAR_RULE:g}"] = \
            rules["along water (GEBCO)"] & (similar <= np.log(TIDE_SIMILAR_RULE))
        row = {}
        for name, sel in rules.items():
            row[name] = float(np.exp(np.median(log_ratio[i[sel]]))) if sel.any() else 1.0
            row[f"n {name}"] = int(sel.sum())
        rows.append(row)
        if j % 250 == 0:
            print(f"  {j}/{len(points)} points", flush=True)
    return pd.DataFrame(rows)


def tide_neighbours(check: GaugeCheck, dest: Path, workers: int) -> None:
    root = dest / "tide_neighbours"
    root.mkdir(parents=True, exist_ok=True)
    gt = pd.read_parquet(check.out / "gauges" / "tide_gauges.parquet")
    g_lonlat = gt[["lon", "lat"]].to_numpy(dtype=float)
    st_lonlat = check.stations[["lon", "lat"]].to_numpy(dtype=float)
    site_tree = BallTree(np.radians(g_lonlat[:, ::-1]), metric="haversine")
    catalog = load_data_catalog(check.cfg)
    src = rasterio.open(catalog.get_source("gebco").path)
    gauge_stations = check.stations.index.get_indexer(check.meta.station)
    osm_points = np.vstack([g_lonlat[gt.usable.to_numpy()], st_lonlat[gauge_stations]])
    waters = {"GEBCO": _gebco_water(src),
              "OSM": OsmWater(Path(catalog.get_source("land_polygons").path), osm_points,
                              tdc.CORRECTION_KM + WINDOW_MARGIN_KM)}

    # amplitude at the usable tide gauges, each with its own site left out; atlas of the nearest station
    use = gt[gt.usable].reset_index(drop=True)
    u_lonlat = use[["lon", "lat"]].to_numpy(dtype=float)
    _, k = BallTree(np.radians(st_lonlat[:, ::-1]), metric="haversine").query(np.radians(u_lonlat[:, ::-1]), k=1)
    atlas = check.lev.atlas.to_numpy()[k[:, 0]]
    fes_amp = np.where(atlas == "fes2014", use.amp_fes2014_m, use.amp_fes2022_m)
    same = site_tree.query_radius(np.radians(u_lonlat[:, ::-1]), r=DEDUP_KM / stp.EARTH_RADIUS_KM)
    # the neighbours' ratios to the target's own atlas
    factors = []
    for a in ("fes2022", "fes2014"):
        sel = np.flatnonzero(atlas == a)
        f = _neighbour_factors(u_lonlat[sel], fes_amp[sel], g_lonlat, gt[f"amp_{a}_m"].to_numpy(dtype=float),
                               gt[f"log_ratio_{a}"].to_numpy(dtype=float), [same[j] for j in sel], waters)
        factors.append(f.set_index(sel))
    factors = pd.concat(factors).sort_index()
    amp = use[["file_name", "lon", "lat"]].assign(atlas=atlas, amp_gauge_m=tdc.tide_amplitude(use), amp_fes_m=fes_amp,
                                                  country=use.file_name.str.split("-").str[-2].str.upper())
    amp = amp.join(factors)
    amp.to_parquet(root / "amplitude.parquet")
    rules = [c for c in factors if not c.startswith("n ")]
    rows = []
    groups = {"all": np.ones(len(amp), bool), "gauge amplitude > 2 m": amp.amp_gauge_m.to_numpy() > 2.0,
              "GEBCO along water changes the factor": (factors["along water (GEBCO)"] != factors[rules[0]]).to_numpy(),
              "OSM along water changes the factor": (factors["along water (OSM)"] != factors[rules[0]]).to_numpy()} | {
        f"country {c}": (amp.country == c).to_numpy() for c in ("CAN", "USA", "GBR", "FRA", "NOR", "AUS", "JPN")}
    for label, sel in groups.items():
        for name in ["FES, uncorrected"] + rules:
            corr = amp.amp_fes_m * (1.0 if name == "FES, uncorrected" else amp[name])
            rel = (corr / amp.amp_gauge_m - 1)[sel]
            rows.append({"gauges": label, "tide": name, "n": int(sel.sum()), "median_rel": rel.median(),
                         "mae_rel": rel.abs().mean(), "off_25pct": int((rel.abs() > 0.25).sum())})
    amp_scores = pd.DataFrame(rows).round(3)
    amp_scores.to_csv(root / "amplitude_scores.csv", index=False)

    # levels at the scored gauges: the station's factor under each rule, the scored gauge's site left out
    st = check.meta.station.to_numpy()
    pos = check.stations.index.get_indexer(st)
    s_atlas = check.lev.atlas.loc[st].to_numpy()
    s_amp = np.array([tdc.fes_amplitude(check.hc[a][[p]], check.constituents[a])[0] for a, p in zip(s_atlas, pos)])
    g_pts = check.gauges.loc[check.meta.file_name, ["lon", "lat"]].to_numpy(dtype=float)
    sites = site_tree.query_radius(np.radians(g_pts[:, ::-1]), r=DEDUP_KM / stp.EARTH_RADIUS_KM)
    st_factors = []
    for a in ("fes2022", "fes2014"):
        sel = np.flatnonzero(s_atlas == a)
        f = _neighbour_factors(st_lonlat[pos[sel]], s_amp[sel], g_lonlat, gt[f"amp_{a}_m"].to_numpy(dtype=float),
                               gt[f"log_ratio_{a}"].to_numpy(dtype=float), [sites[j] for j in sel], waters)
        st_factors.append(f.set_index(sel))
    st_factors = pd.concat(st_factors).sort_index()
    st_factors.index = check.meta.file_name.to_numpy()
    st_factors.to_parquet(root / "station_factors.parquet")
    table, cols = None, {}
    level_rules = ["within 25 km", "along water (GEBCO)", "along water (OSM)",
                   f"FES amplitude within x{TIDE_SIMILAR_RULE:g}"]
    for n, name in enumerate(level_rules):
        sub = copy.copy(check)
        sub.meta = check.meta.assign(tide_factor_loo=st_factors[name].to_numpy())
        res = sub.table(sub.levels(workers))
        if table is None:
            table = res.drop(columns=[c for c in res if c.startswith("new_loo")])
        for rp in GAUGE_RPS:
            table[f"v{n}_rp{rp}_m"] = res[f"new_loo_rp{rp}_m"]
        cols[name] = f"v{n}"
        print(f"  levels: {name}", flush=True)
    table.to_parquet(root / "levels.parquet")
    s = pd.concat([scores(table, cols).assign(split="TC group"), scores(table, cols, breakdown_groups(table))])
    s.to_csv(root / "level_scores.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(amp_scores.pivot_table(index="gauges", columns="tide", values="mae_rel", sort=False).round(3).to_string())
        print(amp_scores.groupby("gauges").n.first().to_string())
        print(s[s.rp.isin([2, 100])].pivot_table(index=["split", "gauges", "rp"], columns="level", values="mae",
                                                 sort=False)[list(cols)].round(3).to_string(), flush=True)


def _gauge_row(site: dict, records: Path, surge, surge_idx, pos: dict, b_re, b_im, month: np.ndarray) -> dict | None:
    data = np.load(records / f"{site['file_name']}.npz")
    idx, z = tp.on_hourly_grid(data["t"], data["z"])
    if not len(idx):
        return None
    n_hours = b_re.shape[0]
    tg, tf = tp.predict(b_re, b_im, site["hc_gauge"]), tp.predict(b_re, b_im, site["hc_fes"])
    obs = np.full(n_hours, np.nan)
    obs[idx] = tp.remove_annual_means(idx, z)
    gtsm = np.full(n_hours, np.nan)
    gtsm[surge_idx] = station_series(surge, pos[site["gtsm_index"]])
    year = tp.hour_years(np.arange(n_hours))
    skew, hw_at, height_at, years = {}, {}, {}, {}
    for name, total, tide in (("gauge", obs, tg), ("gtsmfes", gtsm + tf, tf)):
        hw = ts.high_waters(tide, 3600.0)
        height = tide[hw]
        skew[name], hw_at[name], height_at[name] = ss.skew_surges(total, hw, height), hw, height
        yr = pd.Series(np.isfinite(skew[name])).groupby(year[hw]).mean()
        years[name] = set(yr.index[yr >= stp.YEAR_COVERAGE])
    common = sorted(years["gauge"] & years["gtsmfes"])
    if len(common) < stp.MIN_YEARS:
        return None
    row = {"file_name": site["file_name"], "n_years": len(common)}
    for name in skew:
        keep = np.isin(year[hw_at[name]], common) & np.isfinite(skew[name])
        s, h = skew[name][keep], height_at[name][keep]
        # skew surge by high-water height tertile: independence of surge and tide
        edges = np.quantile(h, [1 / 3, 2 / 3])
        for t, sel in enumerate((h <= edges[0], (h > edges[0]) & (h <= edges[1]), h > edges[1])):
            for q in TERTILE_QUANTILES:
                row[f"{name}_t{t}_q{q * 1000:g}_m"] = float(np.quantile(s[sel], q))
    in_common = np.isin(year, common)
    resid = obs - tg
    for name, series in (("gauge", resid), ("gtsm", gtsm), ("fes_sa_ssa", tp.predict(b_re, b_im, site["hc_seasonal"]))):
        ok = in_common & np.isfinite(series)
        clim = pd.Series(series[ok]).groupby(month[ok]).mean().reindex(range(12))
        for m, v in enumerate(clim - clim.mean()):
            row[f"{name}_month{m + 1:02d}_m"] = v
    am = []
    for y in common:
        sel = np.flatnonzero((year == y) & np.isfinite(obs))
        if len(sel):
            am.append(month[sel[np.argmax(obs[sel])]])
    for m in range(12):
        row[f"annual_max_month{m + 1:02d}"] = int(np.sum(np.array(am) == m))
    return row


def _gauge_task(args) -> list[dict]:
    sites, records, store, hourly = args
    b_re, b_im = (np.load(p, mmap_mode="r") for p in hourly)
    surge_st, surge_time, surge = load_series(Path(store))
    pos = dict(zip(surge_st.gtsm_index, range(len(surge_st))))
    surge_idx, _ = tp.on_hourly_grid(surge_time.to_numpy(), np.zeros(len(surge_time)))
    month = (tp.HOURLY_START + np.arange(b_re.shape[0]).astype("timedelta64[h]")).astype("datetime64[M]") \
        .astype(int) % 12
    rows = []
    for site in sites:
        try:
            r = _gauge_row(site, Path(records), surge, surge_idx, pos, b_re, b_im, month)
        except (ValueError, IndexError) as err:
            print(f"  skipped {site['file_name']}: {type(err).__name__}: {err}", flush=True)
            continue
        if r is not None:
            rows.append(r)
    return rows


def gauge_series(check: GaugeCheck, dest: Path, workers: int) -> None:
    root = dest / "gauge_series"
    root.mkdir(parents=True, exist_ok=True)
    store = check.cache / "gtsm_surge_gauges"
    if not store.exists():
        raise FileNotFoundError(f"gauge_series needs the GTSM surge at the gauge pairs in {store}; the product "
                                "build does not extract it, so build that store first")
    g = check.gauges[(check.gauges.good_years >= stp.MIN_YEARS) & (check.gauges.gtsm_dist_km <= stp.GAUGE_GTSM_KM)]
    hc = np.load(check.out / "gauges" / "gauge_constants.npz")
    pos = {f: i for i, f in enumerate(hc["file_name"])}
    seasonal = [check.constituents["fes2022"].index(c) for c in tp.SEASONAL if c in check.constituents["fes2022"]]
    sites = []
    for f, gi in zip(g.index, g.gtsm_index):
        hg, hf = hc["gauge"][pos[f]].copy(), hc["fes"][pos[f]].copy()
        hs = np.zeros_like(hf)
        hs[seasonal] = hf[seasonal]
        hg[seasonal] = hf[seasonal] = 0.0
        sites.append({"file_name": f, "gtsm_index": int(gi), "hc_gauge": hg, "hc_fes": hf, "hc_seasonal": hs})
    hourly = (str(check.cache / "fes2022_hourly_re.npy"), str(check.cache / "fes2022_hourly_im.npy"))
    tasks = [(sites[i:i + stp.TASK_SIZE], str(check.cache / "gesla"), str(store), hourly)
             for i in range(0, len(sites), stp.TASK_SIZE)]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for k, r in enumerate(pool.map(_gauge_task, tasks)):
            rows += r
            if k % 10 == 0:
                print(f"  {min((k + 1) * stp.TASK_SIZE, len(sites))}/{len(sites)} gauges", flush=True)
    out = g.join(pd.DataFrame(rows).set_index("file_name"), how="inner", rsuffix="_diag")
    out["region"] = check.reference.region.reindex(out.index)
    out.to_parquet(root / "gauges.parquet")
    print(f"{len(out)} gauges", flush=True)


def gauge_analysis(check: GaugeCheck, dest: Path, workers: int) -> None:
    root = dest / "gauge_series"
    g = pd.read_parquet(root / "gauges.parquet")
    # surge-tide independence: skew-surge quantile in the top vs the bottom high-water tertile
    dep = g[["region", "station_class", "mhws_gauge_m"]].copy()
    for name in ("gauge", "gtsmfes"):
        for q in TERTILE_QUANTILES:
            dep[f"{name}_q{q * 1000:g}_top_over_bottom"] = g[f"{name}_t2_q{q * 1000:g}_m"] / g[f"{name}_t0_q{q * 1000:g}_m"]
    dep["range_class"] = pd.cut(2 * dep.mhws_gauge_m, (0, 1, 2, 4, 20)).astype(str)
    dep.to_csv(root / "tide_dependence.csv")
    tide_dep = dep.groupby("range_class")[[c for c in dep if c.endswith("top_over_bottom")]].median().round(3)
    tide_dep["n"] = dep.groupby("range_class").size()

    # seasonal cycle: gauge residual minus GTSM, weighted by the months of the gauge's annual maxima
    months = [f"{m:02d}" for m in range(1, 13)]
    gap = g[[f"gauge_month{m}_m" for m in months]].to_numpy() - g[[f"gtsm_month{m}_m" for m in months]].to_numpy()
    fes = g[[f"fes_sa_ssa_month{m}_m" for m in months]].to_numpy()
    w = g[[f"annual_max_month{m}" for m in months]].to_numpy(dtype=float)
    w /= w.sum(axis=1, keepdims=True)
    season = pd.DataFrame({"region": g.region, "gap_amplitude_m": gap.max(axis=1) - gap.min(axis=1),
                           "gap_at_annual_maxima_m": (gap * w).sum(axis=1),
                           "fes_sa_ssa_at_annual_maxima_m": (fes * w).sum(axis=1)}, index=g.index)
    season.to_csv(root / "seasonal_gap.csv")
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(tide_dep.to_string())
        print(season.describe(percentiles=[0.1, 0.5, 0.9]).round(3).to_string())
        reg = season.groupby(season.region.where(season.region.map(season.region.value_counts()) >= 15, "other"))
        print(reg.gap_at_annual_maxima_m.describe(percentiles=[0.1, 0.5, 0.9]).round(3).to_string(), flush=True)


def _despike_task(args) -> list[dict]:
    chunk, stores, bases, start = args
    out = []
    for st, g, _, _, _ in stp.station_records(chunk, stores, bases, start, nodal=False):
        dropped = np.isfinite(g) & ~np.isfinite(ss.despike(g))
        near = np.zeros(len(g), bool)
        near[st["hours"]] = True
        out.append({"station": st["station"], "hours_near_track": int((near & np.isfinite(g)).sum()),
                    "hours_away": int((~near & np.isfinite(g)).sum()), "dropped_near_track": int((dropped & near).sum()),
                    "dropped_away": int((dropped & ~near).sum()),
                    "largest_dropped_near_track_m": float(np.nanmax(np.where(dropped & near, g, np.nan)))
                    if (dropped & near).any() else np.nan})
    return out


def despike_tracks(check: GaugeCheck, dest: Path, workers: int) -> None:
    root = dest / "despike_tracks"
    root.mkdir(parents=True, exist_ok=True)
    lev = check.lev
    ks = np.flatnonzero(lev.station_id.isin(check.tc_levels.index).to_numpy() & (lev.level_source == "product").to_numpy())
    stores, bases, start, n_hours = check.records[PRODUCTION_RECORD]
    hours = stp.tc_hours(check.stations.iloc[ks], n_hours, catalog_source_path(check.cfg, "ibtracs"), start)
    empty = np.array([], dtype=int)
    todo = [{"station": int(st), "gtsm_index": int(check.stations.gtsm_index.iloc[k]), "atlas": lev.atlas.iloc[k],
             "hc": check.hc[lev.atlas.iloc[k]][k], "hours": hours.get(st, empty)}
            for k, st in zip(ks, check.stations.index[ks])]
    tasks = [(todo[i:i + stp.TASK_SIZE], [str(p) for p in stores], bases, start)
             for i in range(0, len(todo), stp.TASK_SIZE)]
    with ProcessPoolExecutor(workers) as pool:
        out = pd.DataFrame([r for res in pool.map(_despike_task, tasks) for r in res]).set_index("station")
    out = lev[["station_id", "lon", "lat", "tc_basin"]].join(out, how="inner")
    out.to_parquet(root / "stations.parquet")
    near_rate = out.dropped_near_track.sum() / out.hours_near_track.sum()
    away_rate = out.dropped_away.sum() / out.hours_away.sum()
    print(f"{len(out)} stations with a TC part: despiked share of hours near tracks {near_rate:.2e}, away "
          f"{away_rate:.2e}; stations with any despiked hour near a track {(out.dropped_near_track > 0).sum()}; "
          f"largest despiked surge near a track p50/p99/max "
          f"{np.nanquantile(out.largest_dropped_near_track_m, [0.5, 0.99]).round(2)} "
          f"{np.nanmax(out.largest_dropped_near_track_m):.2f} m", flush=True)
    print(out.groupby("tc_basin")[["dropped_near_track", "dropped_away", "hours_near_track"]].sum().to_string())


STAGES = {"tide_neighbours": tide_neighbours, "gauge_series": gauge_series, "gauge_analysis": gauge_analysis,
          "despike_tracks": despike_tracks}


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="+", choices=list(STAGES))
    parser.add_argument("--product-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--sources-dir", default=None, help="default: <study>/level_sources")
    parser.add_argument("--config", default=str(REPO / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--override", default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    dest = Path(args.out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    sources = Path(args.sources_dir) if args.sources_dir else study_dir(args.config) / "level_sources"
    check = GaugeCheck(Path(args.product_dir), sources, load_config(args.config, args.override))
    for stage in args.stages:
        print(f"== {stage}", flush=True)
        STAGES[stage](check, dest, args.workers)


if __name__ == "__main__":
    main()
