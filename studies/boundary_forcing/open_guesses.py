"""Sensitivity of the storm-tide product to its rules: each stage varies one rule of production.

Stages (each writes <dest-dir>/<stage>*.parquet for the figure script):
  cap       the GPD shape: production's 300 km pooled shape against each station's own maximum-
            likelihood shape without a cap and capped at 0.5 / 0.35 / 0.25 / 0.2; at the ratio gauges
            (r and tide factor left out) and RP100 / RP1000 at stations with a heavy own shape
  despike   GTSM residual jumps per station on the production record: largest hourly jump, the
            number above 1-3 m (how many stations each (jump, count) threshold sends to COAST-RP),
            and the hours the despike removes, within the IBTrACS mask hours and outside (with the
            mask hours of the stations concerned)
  tc_mask   the IBTrACS mask of the ETC fit: none, radius, time window, wind threshold, scored at the
            gauges with a COAST-RP TC part with production's COAST-RP_TC raise; and no mask without it
  fes_rule  FES2022 / FES2014 MHWS at the gauges and at the stations the version rule flags
  peaks     hydrographs whose maximum is not at time 0: how many, how far, and the tide's
            diurnal inequality there
  r_variants  the gauge ratio r, left one out: production; fallback 1; calibration without gauges
            whose GTSM skew surge is below R_MIN_SKEW_M; an additive offset
  long_record  every product station rebuilt on GTSM-ERA5 1979-2024 under production's rules (its own
            1979-2024 pooled shape, r held) against production's 1950-2024: GPD shape, RP100 and
            RP1000; and each period's own masked skew-surge fit (an ERA5 homogeneity check)
  pooled_shape  the stability of the shapes between 1979-2024 and 1950-2024 at pooling radii
            0 (own) to 1000 km, and the levels at the gauges for each radius (after long_record)
  tide_correction  FES tide amplitude against short harmonic fits of every usable coastal GESLA
            site: FES at the gauge, the current forcing (IDW of the stations), and both corrected by
            the other gauges within TIDE_KM (gauge left out)
  tile_interpolation  test 4 at the ratio gauges: IDW of the knn nearest stations' levels against IDW
            of their skew-surge distributions (quantile average) convolved with the local FES tide at
            the gauge, each with and without the gauge tide correction (gauge left out of the tide)
  coastline_nodes  the production forcing with coastline nodes (src/coastline_nodes.py): IDW of the
            knn nearest stations and nodes together, as the tile seeds take them, for the tide at the
            tide-correction gauges and the levels at the ratio gauges (after tide_correction and
            tile_interpolation)
  shape_noise  the stations' MLE GPD shapes against the shapes a light tail (shape 0, or the
            median shape) gives from each station's number of storms: is the heavy tail noise?
  ingredients  production at the ratio gauges with one ingredient taken out at a time (INGREDIENTS),
            scored by TC group, region and tidal range: which ingredient moves which region
Production is `level_product_gauges.GaugeCheck` on --product-dir. Gauge reference: test 9's
convolution of the gauge's own skew surges on its own tide.

Usage:
    python studies/boundary_forcing/open_guesses.py <stage> [...] --product-dir <storm_tide_product_dir> \
        --dest-dir <dir> [--sources-dir <study>/level_sources] [--override local.yml] [--workers 4]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from scipy.stats import genpareto

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config_utils import get_data_catalog, load_config  # noqa: E402
from gesla import DEDUP_KM  # noqa: E402
from logs import configure_logging  # noqa: E402
from gtsm_series import station_series  # noqa: E402
from level_product_gauges import GAUGE_RPS, PRODUCTION_RECORD, GaugeCheck, breakdown_groups, scores  # noqa: E402
import skew_surge as ss  # noqa: E402
import storm_tide_product as stp  # noqa: E402
import tide_correction as tdc  # noqa: E402
import tide_prediction as tp  # noqa: E402
from study_paths import study_dir  # noqa: E402

OWN_SHAPE = {"pooled_shape": np.nan}
PRODUCTION = "production"
SHAPES = {f"pooled 300 km ({PRODUCTION})": {}, "own, no cap": OWN_SHAPE,
          **{f"own, cap {c:g}": {**OWN_SHAPE, "shape_cap": c} for c in (0.5, 0.35, 0.25, 0.2)}}
CAP_SAMPLE_MIN_SHAPE = 0.2  # stations whose own shape any tested cap would bind
TC_MASKS = {f"300 km, +-24 h, 34 kt ({PRODUCTION})": {},
            "no mask": None,
            "150 km, +-24 h, 34 kt": {"radius_km": 150.0},
            "500 km, +-24 h, 34 kt": {"radius_km": 500.0},
            "300 km, +-12 h, 34 kt": {"half_hr": 12},
            "300 km, +-48 h, 34 kt": {"half_hr": 48},
            "300 km, +-24 h, 64 kt": {"min_wind_kt": 64.0}}
NO_MASK_NO_RAISE = "no mask, no raise of COAST-RP_TC"
JUMPS_M = (1.0, 2.0, 3.0)
NOISE_N_GRID = np.unique(np.geomspace(10, 400, 32).round().astype(int))
NOISE_REPS = 2000
NOISE_THRESHOLDS = (0.2, 0.35, 0.5)
CYCLE_COUNT_HOURS = 2 * 8766  # two years of the hourly tide set the cycles per year
EARLY_YEARS = stp.EARLY_YEARS
SHAPE_CAP = 0.35  # Fathom RFA's GPD shape cap (Collings et al., 2024), the reference of the cap tests
SHORT_RECORD = "1979-2024"
PARITY_STATIONS = 24
# production with one ingredient taken out (levels keywords; mask_hours {} is "no mask")
INGREDIENTS = {"production": {}, "no IBTrACS mask": {"mask_hours": {}}, "own GPD shape": {"pooled_shape": np.nan},
               "no TC shift": {"tc_shift_m": 0.0}, "no tide factor": {"tide_corrected": False},
               "1979-2024 record": {"record": SHORT_RECORD}}
R_MIN_SKEW_M = 0.2  # below it the ratio rests on a GTSM skew surge of a few decimetres
POOL_KM = (100.0, 300.0, 1000.0)
TIDE_KM = (10.0, 25.0, 50.0, 100.0, 200.0)
BLEND_QUANTILES = np.linspace(0.0, 1.0, 2001)
INTERP_CHUNK = 20
SHAPE_GRID = stp.SHAPE_GRID


def _with(check: GaugeCheck, extra: list[dict], workers: int, **kw) -> pd.DataFrame:
    """Gauge table with one dict of station keys per gauge merged into production's inputs."""
    base = check.todo
    try:
        check.todo = [{**s, **e} for s, e in zip(base, extra)]
        return check.table(check.levels(workers, **kw))
    finally:
        check.todo = base


def cap(check: GaugeCheck, dest: Path, workers: int) -> None:
    gauge_rows, station_rows = [], []
    lev = check.lev
    heavy = lev.index[((lev.gpd_shape_mle > CAP_SAMPLE_MIN_SHAPE) & (lev.level_source == "product")).to_numpy()]
    print(f"cap: {len(heavy)} stations with an own shape > {CAP_SAMPLE_MIN_SHAPE}", flush=True)
    own = pd.Series(np.nan, index=heavy)
    for name, keys in SHAPES.items():
        res = check.table(check.levels(workers, **keys))
        gauge_rows.append(scores(res, {name: "new_loo"}))
        built = check.build(heavy, workers, **{**keys, "pooled_shape": own}) if keys else lev.loc[heavy]
        station_rows.append(pd.DataFrame({"station": heavy, "shape": name, "shape_mle": lev.gpd_shape_mle.loc[heavy],
                                          "rp100_m": built.rp100_m.reindex(heavy), "rp1000_m": built.rp1000_m.reindex(heavy),
                                          "lon": lev.lon.loc[heavy], "lat": lev.lat.loc[heavy]}))
        print(f"  {name}", flush=True)
    pd.concat(gauge_rows).to_parquet(dest / "cap_scores.parquet")
    pd.concat(station_rows).reset_index(drop=True).to_parquet(dest / "cap_stations.parquet")
    check.reference[["shape_gauge", "shape_gtsm", "station_class"]].to_parquet(dest / "cap_gauge_shapes.parquet")
    print(pd.concat(gauge_rows).query("rp == 100").to_string(index=False), flush=True)


def _despike_task(args) -> tuple[list[dict], list[dict]]:
    chunk, stores, bases, start = args
    rows, removed = [], []
    for st, g, _, _, _ in stp.station_records(chunk, stores, bases, start, nodal=False):
        jump = np.abs(np.diff(g))
        med = ss.median_filter(np.nan_to_num(g), 2 * ss.SPIKE_HALF_HR + 1, mode="nearest")
        dropped = np.flatnonzero(np.isfinite(g) & (np.abs(g - med) > ss.SPIKE_M))
        near = np.zeros(len(g), bool)
        near[st["tc_hours"]] = True
        rows.append({"station": st["station"], "max_jump_m": float(np.nanmax(jump)),
                     **{f"jumps_gt_{m:g}m": int(np.sum(jump > m)) for m in JUMPS_M},
                     "removed_hours": len(dropped), "removed_near_track": int(near[dropped].sum())})
        removed += [{"station": st["station"], "hour": int(i), "surge_m": float(g[i]), "median_m": float(med[i]),
                     "near_track": bool(near[i])} for i in dropped]
    return rows, removed


def despike(check: GaugeCheck, dest: Path, workers: int) -> None:
    from concurrent.futures import ProcessPoolExecutor

    lev, stations = check.lev, check.stations
    stores, bases, start, n_hours = check.records[PRODUCTION_RECORD]
    tc = np.flatnonzero(lev.station_id.isin(check.tc_levels.index).to_numpy())
    hours = stp.tc_hours(stations.iloc[tc], n_hours, Path(check.cfg["storm_tide_product"]["ibtracs_path"]), start)
    empty = np.array([], dtype=int)
    todo = [{"station": int(st), "gtsm_index": int(stations.gtsm_index.iloc[k]), "atlas": lev.atlas.iloc[k],
             "hc": check.hc[lev.atlas.iloc[k]][k], "tc_hours": hours.get(st, empty)}
            for k, st in enumerate(stations.index)]
    tasks = [(todo[i:i + stp.TASK_SIZE], [str(p) for p in stores], bases, start) for i in range(0, len(todo), stp.TASK_SIZE)]
    rows, removed = [], []
    with ProcessPoolExecutor(workers) as pool:
        for r, h in pool.map(_despike_task, tasks):
            rows += r
            removed += h
    out = stations[["station_id", "lon", "lat"]].join(pd.DataFrame(rows).set_index("station"))
    out["level_source"] = lev.level_source.to_numpy()
    out["has_tc"] = lev.station_id.isin(check.tc_levels.index).to_numpy()
    out.to_parquet(dest / "despike.parquet")
    removed = pd.DataFrame(removed)
    removed["time"] = start + removed.hour.to_numpy().astype("timedelta64[h]")
    removed.to_parquet(dest / "despike_removed_hours.parquet")
    mask = [(st, h) for st in sorted(removed.station.unique()) for h in hours.get(st, empty)]
    mask = pd.DataFrame(mask, columns=["station", "hour"])
    mask["time"] = start + mask.hour.to_numpy().astype("timedelta64[h]")
    mask.to_parquet(dest / "despike_mask_hours.parquet")
    print(f"{PRODUCTION_RECORD}: {int(out.removed_hours.sum())} hours removed at {int((out.removed_hours > 0).sum())} "
          f"stations, {int(out.removed_near_track.sum())} near a cyclone track", flush=True)


def tc_mask(check: GaugeCheck, dest: Path, workers: int) -> None:
    rows = []
    variants = {name: (({} if mask is None else check.tc_hours(**mask)), {}) for name, mask in TC_MASKS.items()}
    variants[NO_MASK_NO_RAISE] = ({}, {"tc_shift_m": 0.0})
    for name, (hours, keys) in variants.items():
        rows.append(scores(check.table(check.levels(workers, hours, **keys)), {name: "new_loo"}))
        print(f"  {name}", flush=True)
    s = pd.concat(rows)
    s.to_parquet(dest / "tc_mask_scores.parquet")
    print(s[s.gauges.isin(["TC-dominated gauges", "stations with a TC part"])].to_string(index=False), flush=True)


def fes_rule(check: GaugeCheck, dest: Path, workers: int) -> None:
    gauges = pd.read_parquet(check.out / "gauges" / "gauges.parquet")
    catalog = get_data_catalog(REPO / check.cfg["paths"]["hydromt_data_catalog"], root=check.cfg["paths"]["root"])
    model14 = tp.fes2014_model(Path(catalog.get_source("fes2014_ocean_tide").path))
    hc14 = tp.grouped_constants(model14, gauges[["lon", "lat"]].to_numpy(dtype=float))
    hc14[:, tp.seasonal_columns(model14)] = 0.0
    gauges["mhws_fes2014_m"] = stp.nodal_mhws((check.cache / "fes2014_nodal_re.npy", check.cache / "fes2014_nodal_im.npy"),
                                              hc14, workers)
    gauges[["lon", "lat", "mhws_gauge_m", "mhws_fes2022_m", "mhws_fes2014_m"]].to_parquet(dest / "fes_rule_gauges.parquet")
    lev = check.lev
    st = lev[["station_id", "lon", "lat", "atlas", "mhws_fes2022_m", "mhws_fes2014_m", "rp100_m", "coast_rp_rp100_m"]].copy()
    st["rule_flag"] = np.asarray(tp.version_flag(st.mhws_fes2022_m, st.mhws_fes2014_m), dtype=bool)
    st.to_parquet(dest / "fes_rule_stations.parquet")
    g = gauges.dropna(subset=["mhws_gauge_m", "mhws_fes2022_m", "mhws_fes2014_m"])
    flag = np.asarray(tp.version_flag(g.mhws_fes2022_m, g.mhws_fes2014_m), dtype=bool)
    print(f"gauges {len(g)}; the rule fires at {flag.sum()}: |FES2022 - gauge| "
          f"{(g.mhws_fes2022_m - g.mhws_gauge_m).abs()[flag].median():.2f} m, |FES2014 - gauge| "
          f"{(g.mhws_fes2014_m - g.mhws_gauge_m).abs()[flag].median():.2f} m (medians)", flush=True)


def peaks(check: GaugeCheck, dest: Path) -> None:
    hyd = np.load(check.out / "hydrographs.npy", mmap_mode="r")
    centre = hyd.shape[2] // 2
    rows = []
    for i in range(0, hyd.shape[0], 2000):
        block = np.asarray(hyd[i:i + 2000])
        filled = np.where(np.isfinite(block), block, -np.inf)
        k = filled.argmax(axis=2)
        mx = filled.max(axis=2)
        at0 = block[:, :, centre]
        for j in range(block.shape[0]):
            for r, rp in enumerate(stp.RPS):
                rows.append((i + j, rp, (k[j, r] - centre) / stp.STEPS_PER_HR, mx[j, r] - at0[j, r]))
    p = pd.DataFrame(rows, columns=["station", "rp", "offset_hr", "excess_m"])
    cons = list(tp.fes2022_model(check.cache / "fes2022").constituents)
    amp = np.abs(check.hc["fes2022"])
    form = (amp[:, cons.index("k1")] + amp[:, cons.index("o1")]) / (amp[:, cons.index("m2")] + amp[:, cons.index("s2")])
    p["form_factor"] = form[p.station]
    p["mhws_m"] = check.lev.mhws_m.to_numpy()[p.station]
    info = pd.read_parquet(check.out / "hydrograph_info.parquet").set_index(["station", "rp"])
    p = p.join(info[["shape_source", "half_window_hr"]], on=["station", "rp"])
    p["lon"], p["lat"] = check.lev.lon.to_numpy()[p.station], check.lev.lat.to_numpy()[p.station]
    p.to_parquet(dest / "peaks.parquet")
    off = p[p.offset_hr != 0]
    print(f"{len(off)} of {len(p)} hydrographs ({len(off) / len(p):.1%}) peak off time 0; by RP:", flush=True)
    print((p.assign(off=p.offset_hr != 0).groupby("rp").off.mean() * 100).round(1).to_string(), flush=True)


def _idw(at: pd.DataFrame, cal: pd.DataFrame, value: str) -> tuple[float, int]:
    """IDW of `value` over `cal` within the production radius at one site, and the neighbour count."""
    from sklearn.neighbors import BallTree
    tree = BallTree(np.radians(cal[["lat", "lon"]].to_numpy()), metric="haversine")
    i, d = tree.query_radius(np.radians(at[["lat", "lon"]].to_numpy()), r=stp.IDW_RADIUS_KM / stp.EARTH_RADIUS_KM,
                             return_distance=True)
    i, d = i[0], d[0]
    if len(i) < stp.MIN_NEIGHBOURS:
        return np.nan, len(i)
    w = 1.0 / np.maximum(d * stp.EARTH_RADIUS_KM, 1.0)
    return float(np.sum(w * cal[value].to_numpy()[i]) / w.sum()), len(i)


def r_variants(check: GaugeCheck, dest: Path, workers: int) -> None:
    gauges = pd.read_parquet(check.out / "gauges" / "gauges.parquet")
    gauges["offset_m"] = gauges.skew_gauge_m - gauges.skew_gtsmfes_m
    cal_all = gauges[gauges.calibrate & np.isfinite(gauges.ratio_fes)]
    keys = {v: [] for v in ("fallback 1", f"calibration skew >= {R_MIN_SKEW_M:g} m", "additive")}
    neighbours = []
    for name in check.meta.file_name.to_numpy():
        at, cal = gauges.loc[[name]], cal_all.drop(index=name, errors="ignore")
        r, n = _idw(at, cal, "ratio_fes")
        neighbours.append(n)
        keys["fallback 1"].append({"r": r if n >= stp.MIN_NEIGHBOURS else 1.0})
        big = cal[cal.skew_gtsmfes_m >= R_MIN_SKEW_M]
        rb, nb = _idw(at, big, "ratio_fes")
        keys[f"calibration skew >= {R_MIN_SKEW_M:g} m"].append(
            {"r": rb if nb >= stp.MIN_NEIGHBOURS else float(big.ratio_fes.median())})
        d, nd = _idw(at, cal, "offset_m")
        keys["additive"].append({"surge_offset_m": d if nd >= stp.MIN_NEIGHBOURS else float(cal.offset_m.median())})
    out = check.table(check.levels(workers))
    out["neighbours"] = neighbours
    out = out.rename(columns={f"new_loo_rp{rp}_m": f"{PRODUCTION}_rp{rp}_m" for rp in GAUGE_RPS})
    for variant, extra in keys.items():
        loo = _with(check, extra, workers)
        for rp in GAUGE_RPS:
            out[f"{variant}_rp{rp}_m"] = loo[f"new_loo_rp{rp}_m"]
        out[f"{variant}_value"] = [next(iter(e.values())) for e in extra]
        print(f"  {variant}", flush=True)
    out.to_parquet(dest / "r_variants.parquet")
    rows = []
    sparse = out.neighbours < stp.MIN_NEIGHBOURS
    for label, sel in (("non-TC-dominated", out.station_class != "tc_dominated"),
                       (f"non-TC-dominated, < {stp.MIN_NEIGHBOURS} gauges within 500 km",
                        (out.station_class != "tc_dominated") & sparse)):
        for rp in (10, 100):
            for variant in [PRODUCTION, *keys]:
                e = (out[f"{variant}_rp{rp}_m"] - out[f"gauge_rp{rp}_m"])[sel].dropna()
                rows.append({"gauges": label, "rp": rp, "variant": variant, "n": len(e), "median": e.median(),
                             "mae": e.abs().mean(), "p10": e.quantile(0.1), "p90": e.quantile(0.9)})
    s = pd.DataFrame(rows).round(3)
    s.to_parquet(dest / "r_variants_scores.parquet")
    print(s.to_string(index=False), flush=True)


def _kept(skew: np.ndarray, hw_years: np.ndarray, lo: int, hi: int) -> tuple[np.ndarray, int]:
    sel = (hw_years >= lo) & (hw_years <= hi)
    cover = pd.Series(np.isfinite(skew[sel])).groupby(hw_years[sel]).mean()
    keep = cover.index[cover >= stp.YEAR_COVERAGE]
    return sel & np.isin(hw_years, keep) & np.isfinite(skew), len(keep)


def _period_fit(skew: np.ndarray, hw_years: np.ndarray, lo: int, hi: int) -> dict:
    ok, n_years = _kept(skew, hw_years, lo, hi)
    if n_years < 10:
        return {"n_years": n_years, "shape": np.nan, "skew_rp10_m": np.nan, "skew_rp100_m": np.nan}
    m = ss.surge_model(skew[ok], n_years)
    return {"n_years": n_years, "shape": m["shape"], "skew_rp10_m": ss.skew_level(m, 10),
            "skew_rp100_m": ss.skew_level(m, 100)}


def _period_task(args) -> list[dict]:
    """Per station input: each period's own fit of the skew surges outside the cyclone mask."""
    out = []
    for st, g, th, _, years in stp.station_records(*args, nodal=False):
        hw, h = ss.high_waters(th, ss.HW_PROMINENCE)
        skew = ss.skew_surges(ss.despike(g) + th, hw, h)
        if st.get("tc_hours") is not None:
            skew[np.isin(hw, st["tc_hours"])] = np.nan
        row = {"station": st["station"]}
        for name, (lo, hi) in (("early", EARLY_YEARS), ("late", (EARLY_YEARS[1] + 1, int(years[-1])))):
            row.update({f"{name}_{k}": v for k, v in _period_fit(skew, years[hw], lo, hi).items()})
        out.append(row)
    return out


def long_record(check: GaugeCheck, dest: Path, workers: int) -> None:
    from concurrent.futures import ProcessPoolExecutor
    root = dest / "long_record"
    root.mkdir(exist_ok=True)
    lev = check.lev
    product = lev.index[(lev.level_source == "product").to_numpy()]
    parity = product[:: max(1, len(product) // PARITY_STATIONS)]
    off = (check.build(parity, workers).rp100_m - lev.rp100_m.reindex(parity)).abs().max()
    print(f"parity on {PRODUCTION_RECORD}: {len(parity)} stations, max |RP100 difference| {off:.4f} m", flush=True)
    if not off < 0.005:
        raise RuntimeError(f"rebuild does not reproduce production's RP100 (max difference {off:.4f} m)")

    profiles = root / "shape_profiles_1979.parquet"
    if not profiles.exists():
        stores, bases, start, _ = check.records[SHORT_RECORD]
        built = stp.build_profiles(check.station_inputs(product, SHORT_RECORD, shape_cap=None), stores, bases, workers, start)
        pd.DataFrame(np.vstack(built.profile.to_numpy()), index=product[built.index.to_numpy()],
                     columns=[f"{x:.2f}" for x in SHAPE_GRID]).to_parquet(profiles)
    prof = pd.read_parquet(profiles)
    lonlat = lev.loc[product, ["lon", "lat"]].to_numpy(dtype=float)
    shape = pd.Series(stp.pooled_shapes(lev.loc[prof.index, ["lon", "lat"]].to_numpy(dtype=float), prof.to_numpy(), lonlat),
                      index=product)
    short = check.build(product, workers, SHORT_RECORD, pooled_shape=shape)

    stores, bases, start, _ = check.records[PRODUCTION_RECORD]
    todo = check.station_inputs(product)
    tasks = [(todo[i:i + stp.TASK_SIZE], stores, bases, start) for i in range(0, len(todo), stp.TASK_SIZE)]
    periods = []
    with ProcessPoolExecutor(workers) as pool:
        for k, res in enumerate(pool.map(_period_task, tasks)):
            periods += res
            if k % 40 == 0:
                print(f"  {min((k + 1) * stp.TASK_SIZE, len(todo))}/{len(todo)} period fits", flush=True)
    periods = pd.DataFrame(periods).set_index("station").sort_index()
    periods.index = product[periods.index.to_numpy()]

    out = lev.loc[product, ["station_id", "lon", "lat", "gpd_shape_mle", "gpd_shape", "rp100_m", "rp1000_m", "etc_rp100_m",
                            "etc_rp1000_m"]].copy()
    out["tc_part"] = out.station_id.isin(check.tc_levels.index).to_numpy()
    for c in ("gpd_shape_mle", "gpd_shape", "n_years", "rp100_m", "rp1000_m", "etc_rp100_m", "etc_rp1000_m"):
        out[f"short_{c}"] = short[c].reindex(product)
    out = out.join(periods)
    out.to_parquet(root / "long_record.parquet")
    for label, sel in (("all", np.ones(len(out), bool)), ("TC part", out.tc_part.to_numpy()),
                       ("no TC part", ~out.tc_part.to_numpy())):
        s = out[sel]
        print(f"{label} ({len(s)}): own shape median 1979 {s.short_gpd_shape_mle.median():.3f} / 1950 {s.gpd_shape_mle.median():.3f}"
              f", > 0.35 {(s.short_gpd_shape_mle > 0.35).sum()} / {(s.gpd_shape_mle > 0.35).sum()} / both "
              f"{((s.short_gpd_shape_mle > 0.35) & (s.gpd_shape_mle > 0.35)).sum()}; "
              f"RP100 1950 - 1979 p10/p50/p90 {np.nanquantile(s.rp100_m - s.short_rp100_m, [0.1, 0.5, 0.9]).round(3)}; "
              f"RP1000 {np.nanquantile(s.rp1000_m - s.short_rp1000_m, [0.1, 0.5, 0.9]).round(3)}; "
              f"early/late skew RP10 median {np.nanmedian(s.early_skew_rp10_m / s.late_skew_rp10_m):.3f}", flush=True)


def pooled_shape(check: GaugeCheck, dest: Path, workers: int) -> None:
    root = dest / "pooled_shape"
    root.mkdir(exist_ok=True)
    lev = check.lev
    prof = {"full": pd.read_parquet(check.out / "shape_profiles.parquet").drop(columns="gtsm_jumps"),
            "late": pd.read_parquet(dest / "long_record" / "shape_profiles_1979.parquet")}
    product = lev.index[(lev.level_source == "product").to_numpy()].intersection(prof["late"].index)
    out = lev.loc[product, ["station_id", "lon", "lat", "gpd_shape", "gpd_shape_mle", "rp100_m", "rp1000_m"]].copy()
    out["tc_part"] = out.station_id.isin(check.tc_levels.index).to_numpy()
    lonlat = out[["lon", "lat"]].to_numpy(dtype=float)
    for name, table in prof.items():
        grid = table.loc[product].to_numpy()
        out[f"shape_0km_{name}"] = SHAPE_GRID[np.argmax(grid, axis=1)]
        for km in POOL_KM:
            out[f"shape_{km:g}km_{name}"] = stp.pooled_shapes(lonlat, grid, lonlat, km)
    if not np.allclose(out.shape_300km_full, out.gpd_shape):
        raise RuntimeError("the pooled profiles do not return the product's GPD shapes")
    out.to_parquet(root / "stations.parquet")
    for label, sel in (("TC part", out.tc_part.to_numpy()), ("no TC part", ~out.tc_part.to_numpy())):
        s = out[sel]
        for km in (0.0, *POOL_KM):
            a, b = s[f"shape_{km:g}km_late"], s[f"shape_{km:g}km_full"]
            print(f"{label} ({len(s)}), {km:g} km: shape p10/p50/p90 {np.quantile(b, [0.1, 0.5, 0.9]).round(2)}, "
                  f"> 0.35 late {(a > 0.35).sum()} / full {(b > 0.35).sum()} / both {((a > 0.35) & (b > 0.35)).sum()}"
                  f"; |full - late| p50 {np.median(np.abs(b - a)):.3f} p90 {np.quantile(np.abs(b - a), 0.9):.3f}", flush=True)

    gauge_st = check.stations.loc[check.meta.station.to_numpy()][["lon", "lat"]].to_numpy(dtype=float)
    grid = prof["full"].loc[product].to_numpy()
    n = len(check.todo)
    variants = {"own shape": [OWN_SHAPE] * n, "own shape, cap 0.35": [{**OWN_SHAPE, "shape_cap": SHAPE_CAP}] * n}
    for km in POOL_KM:
        if km != stp.POOL_KM:
            shapes = stp.pooled_shapes(lonlat, grid, gauge_st, km)
            variants[f"pooled {km:g} km"] = [{"pooled_shape": float(x)} for x in shapes]
    table = check.table(check.levels(workers))
    table = table.rename(columns={f"new_loo_rp{rp}_m": f"{PRODUCTION}_rp{rp}_m" for rp in GAUGE_RPS})
    cols = {f"pooled {stp.POOL_KM:g} km ({PRODUCTION})": PRODUCTION}
    for k, (name, extra) in enumerate(variants.items()):
        loo = _with(check, extra, workers)
        for rp in GAUGE_RPS:
            table[f"v{k}_rp{rp}_m"] = loo[f"new_loo_rp{rp}_m"]
        cols[name] = f"v{k}"
        print(f"  {name}", flush=True)
    table.to_parquet(root / "gauges.parquet")
    s = scores(table, cols)
    s.to_parquet(root / "scores.parquet")
    print(s[s.gauges.isin(["TC-dominated gauges", "non-TC-dominated gauges"]) & s.rp.isin([10, 100])].to_string(index=False),
          flush=True)


def tide_correction(check: GaugeCheck, dest: Path, workers: int) -> None:
    from sklearn.neighbors import BallTree
    root = dest / "tide_correction"
    root.mkdir(exist_ok=True)
    catalog = get_data_catalog(REPO / check.cfg["paths"]["hydromt_data_catalog"], root=check.cfg["paths"]["root"])
    models = {"fes2022": tp.fes2022_model(check.cache / "fes2022"),
              "fes2014": tp.fes2014_model(Path(catalog.get_source("fes2014_ocean_tide").path))}
    table = check.out / "gauges" / "tide_gauges.parquet"
    if not table.exists():
        table = root / "tide_gauges.parquet"
        if not table.exists():
            tdc.gauge_table(Path(check.cfg["storm_tide_product"]["gesla_dir"]), models, workers).to_parquet(table)
    gt = pd.read_parquet(table)
    gt = gt[gt.usable].reset_index(drop=True)
    lev = check.lev[check.lev.level_source == "product"]
    st_lonlat = lev[["lon", "lat"]].to_numpy(dtype=float)
    g_lonlat = gt[["lon", "lat"]].to_numpy(dtype=float)
    d, i = BallTree(np.radians(st_lonlat[:, ::-1]), metric="haversine").query(np.radians(g_lonlat[:, ::-1]),
                                                                            k=check.cfg["simulation"]["flooding"]["knn"])
    w = np.maximum(d * stp.EARTH_RADIUS_KM, 1e-3) ** -float(check.cfg["simulation"]["flooding"]["idw_power"])
    w /= w.sum(axis=1, keepdims=True)
    atlas = lev.atlas.to_numpy()[i[:, 0]]  # a gauge takes the atlas of its nearest station
    gt["atlas"] = atlas
    gt["near_km"] = d[:, 0] * stp.EARTH_RADIUS_KM
    gt["amp_gauge_m"] = tdc.tide_amplitude(gt)
    gt["amp_fes_m"] = np.where(atlas == "fes2014", gt.amp_fes2014_m, gt.amp_fes2022_m)
    lr = np.where(atlas == "fes2014", gt.log_ratio_fes2014, gt.log_ratio_fes2022)
    c = np.load(check.cache / "fes_constants.npz")
    st_all = check.stations[["lon", "lat"]].to_numpy(dtype=float)
    pos = check.stations.index.get_indexer(lev.index)
    amp = {a: tdc.fes_amplitude(tp.fill_masked(c[a], st_all), list(m.constituents))[pos] for a, m in models.items()}
    amp_station = np.where(lev.atlas.to_numpy() == "fes2014", amp["fes2014"], amp["fes2022"])
    gt["amp_station_idw_m"] = (amp_station[i] * w).sum(axis=1)
    for km in TIDE_KM:
        f, n = tdc.correction_factors(g_lonlat, g_lonlat, lr, km, exclude_km=DEDUP_KM)
        gt[f"amp_corrected_{km:g}km_m"], gt[f"neighbours_{km:g}km"] = gt.amp_fes_m * f, n
    # the current forcing with corrected stations; the gauge (and its site) is left out of every factor
    g_tree = BallTree(np.radians(g_lonlat[:, ::-1]), metric="haversine")
    same_site = g_tree.query_radius(np.radians(g_lonlat[:, ::-1]), r=DEDUP_KM / stp.EARTH_RADIUS_KM)
    used = np.unique(i)
    for km in TIDE_KM:
        near = dict(zip(used, g_tree.query_radius(np.radians(st_lonlat[used, ::-1]), r=km / stp.EARTH_RADIUS_KM)))
        factor = np.ones(i.shape)
        for j in range(len(gt)):
            for m, k in enumerate(i[j]):
                keep = np.setdiff1d(near[k], same_site[j])
                keep = keep[np.isfinite(lr[keep])]
                if len(keep):
                    factor[j, m] = np.exp(tdc.kriged_log_ratio(st_lonlat[k], g_lonlat[keep], lr[keep]))
        gt[f"amp_station_idw_corrected_{km:g}km_m"] = (amp_station[i] * factor * w).sum(axis=1)
    gt["amp_station_idw_corrected_m"] = gt[f"amp_station_idw_corrected_{tdc.CORRECTION_KM:g}km_m"]
    gt.to_parquet(root / "gauges.parquet")
    cols = {"FES at the gauge": "amp_fes_m", "station IDW (current forcing)": "amp_station_idw_m",
            "station IDW, stations corrected": "amp_station_idw_corrected_m"} | {
        f"FES at the gauge, corrected within {km:g} km": f"amp_corrected_{km:g}km_m" for km in TIDE_KM} | {
        f"station IDW, stations corrected within {km:g} km": f"amp_station_idw_corrected_{km:g}km_m" for km in TIDE_KM}
    rows = []
    for label, sel in (("all", np.ones(len(gt), bool)), ("gauge tide > 2 m", gt.amp_gauge_m.to_numpy() > 2),
                       ("> 10 km from a station", gt.near_km.to_numpy() > 10)):
        for name, col in cols.items():
            e, rel = (gt[col] - gt.amp_gauge_m)[sel], (gt[col] / gt.amp_gauge_m - 1)[sel]
            rows.append({"gauges": label, "tide": name, "n": int(sel.sum()), "median_m": e.median(),
                         "mae_m": e.abs().mean(), "off_25pct": int((rel.abs() > 0.25).sum())})
    s = pd.DataFrame(rows).round(3)
    s.to_parquet(root / "scores.parquet")
    print(s.to_string(index=False), flush=True)


def _blend(models: list[dict], w: np.ndarray) -> dict:
    out = {"sorted": np.sum([wk * np.quantile(m["sorted"], BLEND_QUANTILES) for m, wk in zip(models, w)], axis=0)}
    for k in ("u", "p_u", "shape", "scale", "theta"):
        out[k] = float(np.sum([wk * m[k] for m, wk in zip(models, w)]))
    return out


class _Models:
    """Production's surge model and 10-min tide of a station input at a given tide factor, cached."""

    def __init__(self, stores, bases, start):
        self.stores, self.bases, self.start = stores, {a: [np.load(p, mmap_mode="r") for p in b] for a, b in bases.items()}, start
        self.loaded = stp._load_stores([Path(x) for x in stores], start)
        self.cache: dict = {}

    def tide(self, atlas: str, hc: np.ndarray) -> np.ndarray:
        return tp.predict(self.bases[atlas][2], self.bases[atlas][3], hc[None, :])[:, 0]

    def station(self, st: dict, factor: float) -> tuple[dict, np.ndarray]:
        """(corrected model on the tide scaled by `factor`, uncorrected 10-min tide) of a station input."""
        key = (st["station"], round(factor, 6))
        if key not in self.cache:
            b = self.bases[st["atlas"]]
            th = tp.predict(b[0], b[1], st["hc"][None, :])[:, 0] * factor
            g = np.full(len(th), np.nan)
            for pos, idx, series in self.loaded:
                keep = (idx >= 0) & (idx < len(th))
                g[idx[keep]] = station_series(series, pos[st["gtsm_index"]])[keep]
            years = stp._axis_years(self.start, len(th))
            self.cache[key] = (stp.station_surge_model(st, g, th, years)[2], self.tide(st["atlas"], st["hc"]))
        return self.cache[key]


def _interp_task(args) -> list[dict]:
    chunk, stores, bases, start = args
    models = _Models(stores, bases, start)
    out = []
    for gauge in chunk:
        fits, levels, levels_corr, tcs = [], [], [], []
        for st, f in zip(gauge["stations"], gauge["station_factors"]):
            corrected, t10 = models.station(st, f)
            tc = stp.tc_input_levels(st)
            fits.append(corrected)
            tcs.append(tc)
            levels.append(stp.rp_levels(None, corrected, t10, tc))
            levels_corr.append(stp.rp_levels(None, corrected, t10 * f, tc) if f != 1.0 else levels[-1])
        w = gauge["weights"]
        row = {"file_name": gauge["file_name"]}
        for name, lvs in (("current", levels), ("current_tide_corrected", levels_corr)):
            for rp in stp.RPS:
                row[f"{name}_rp{rp}_m"] = float(np.sum([wk * lv[f"rp{rp}_m"] for lv, wk in zip(lvs, w)]))
        tc = _blend_tc(tcs, w)
        blend = _blend(fits, w)
        t10 = models.tide(gauge["atlas"], gauge["hc"])
        for name, factor in (("decomposed", 1.0), ("decomposed_tide_corrected", gauge["factor"])):
            lv = stp.rp_levels(None, blend, t10 * factor, tc)
            for rp in stp.RPS:
                row[f"{name}_rp{rp}_m"] = lv[f"rp{rp}_m"]
        out.append(row)
    return out


def _blend_tc(tcs: list, w: np.ndarray) -> np.ndarray | None:
    """Weighted mean of the stations' TC levels when the nearest one has any, else None."""
    if tcs[0] is None:
        return None
    wt = w * np.array([t is not None for t in tcs])
    return np.sum([wk * t for t, wk in zip(tcs, wt) if t is not None], axis=0) / wt.sum()


def _raw_inputs(check: GaugeCheck, stations: pd.Index) -> list[dict]:
    """Production inputs of `stations` with the tide factor taken out of the constants (applied per gauge)."""
    return [{**st, "hc": check.hc[st["atlas"]][check.lev.index.get_loc(s)]}
            for s, st in zip(stations, check.station_inputs(stations))]


def tile_interpolation(check: GaugeCheck, dest: Path, workers: int) -> None:
    from concurrent.futures import ProcessPoolExecutor
    from sklearn.neighbors import BallTree
    root = dest / "tile_interpolation"
    root.mkdir(exist_ok=True)
    tide_gauges = check.out / "gauges" / "tide_gauges.parquet"
    if not tide_gauges.exists():
        tide_gauges = dest / "tide_correction" / "tide_gauges.parquet"
    gt = pd.read_parquet(tide_gauges)
    gt_lonlat = gt[["lon", "lat"]].to_numpy(dtype=float)
    catalog = get_data_catalog(REPO / check.cfg["paths"]["hydromt_data_catalog"], root=check.cfg["paths"]["root"])
    models = {"fes2022": tp.fes2022_model(check.cache / "fes2022"),
              "fes2014": tp.fes2014_model(Path(catalog.get_source("fes2014_ocean_tide").path))}
    lev = check.lev[check.lev.level_source == "product"]
    k_near, power = check.cfg["simulation"]["flooding"]["knn"], float(check.cfg["simulation"]["flooding"]["idw_power"])
    st_lonlat = lev[["lon", "lat"]].to_numpy(dtype=float)
    meta = check.meta
    gauges = pd.read_parquet(check.out / "gauges" / "gauges.parquet").loc[meta.file_name]
    g_lonlat = gauges[["lon", "lat"]].to_numpy(dtype=float)
    d, i = BallTree(np.radians(st_lonlat[:, ::-1]), metric="haversine").query(np.radians(g_lonlat[:, ::-1]), k=k_near)
    w = np.maximum(d * stp.EARTH_RADIUS_KM, 1e-3) ** -power
    w /= w.sum(axis=1, keepdims=True)
    near_st = lev.index[np.unique(i)]
    todo_all = dict(zip(near_st, _raw_inputs(check, near_st)))
    links = load_npz(check.out / "gauges" / "tide_links_stations.npz").tocsr()
    atlas = lev.atlas.to_numpy()
    hc_gauge = {a: tp.fill_masked(tp.grouped_constants(m, g_lonlat), g_lonlat) for a, m in models.items()}
    for a, m in models.items():
        hc_gauge[a][:, tp.seasonal_columns(m)] = 0.0
    lr = {a: gt[f"log_ratio_{a}"].to_numpy() for a in models}
    gt_tree = BallTree(np.radians(gt_lonlat[:, ::-1]), metric="haversine")
    tasks = []
    for j, name in enumerate(meta.file_name):
        a = atlas[i[j, 0]]
        f, _ = tdc.correction_factors(g_lonlat[[j]], gt_lonlat, lr[a], exclude_km=DEDUP_KM)
        own = gt_tree.query_radius(np.radians(g_lonlat[[j], ::-1]), r=DEDUP_KM / stp.EARTH_RADIUS_KM)[0]
        sf = []
        for k in i[j]:
            log_ratio = lr[atlas[k]].copy()
            log_ratio[own] = np.nan
            row = check.stations.index.get_loc(lev.index[k])
            sf.append(float(tdc.correction_factors(st_lonlat[[k]], gt_lonlat, log_ratio, links=links[[row]])[0][0]))
        tasks.append({"file_name": name, "atlas": a, "hc": hc_gauge[a][j], "factor": float(f[0]), "weights": w[j],
                      "stations": [todo_all[lev.index[k]] for k in i[j]], "station_factors": sf})
    stores, bases, start, _ = check.records[PRODUCTION_RECORD]
    chunks = [(tasks[n:n + INTERP_CHUNK], [str(x) for x in stores], bases, start) for n in range(0, len(tasks), INTERP_CHUNK)]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for k, res in enumerate(pool.map(_interp_task, chunks)):
            rows += res
            print(f"  {min((k + 1) * INTERP_CHUNK, len(tasks))}/{len(tasks)} gauges", flush=True)
    built = pd.DataFrame(rows).set_index("file_name")
    loo = built[[f"current_rp{rp}_m" for rp in stp.RPS]].rename(columns=lambda c: c.replace("current_", ""))
    for rp in stp.RPS:
        loo[f"etc_raw_rp{rp}_m"] = np.nan
    table = check.table(loo)
    variants = {"current: IDW of station levels": "current", "current, station tides corrected": "current_tide_corrected",
                "decomposed: IDW surge + local FES tide": "decomposed",
                "decomposed, local tide corrected": "decomposed_tide_corrected"}
    for col in variants.values():
        for rp in GAUGE_RPS:
            table[f"{col}_rp{rp}_m"] = built[f"{col}_rp{rp}_m"].reindex(table.index)
    table["tide_factor"] = [t["factor"] for t in tasks]
    table.to_parquet(root / "gauges.parquet")
    s = scores(table, variants)
    s.to_parquet(root / "scores.parquet")
    print(s[s.gauges.isin(["all", "non-TC-dominated gauges"]) & s.rp.isin([2, 100])].to_string(index=False), flush=True)


def _node_eval_task(args) -> list[dict]:
    chunk, stores, bases, start = args
    models = _Models(stores, bases, start)
    out = []
    for gauge in chunk:
        levels = []
        for e in gauge["entities"]:
            if e["kind"] == "station":
                corrected, t10 = models.station(e["st"], e["factor"])
                levels.append(stp.rp_levels(None, corrected, t10 * e["factor"], stp.tc_input_levels(e["st"])))
            else:
                blend = _blend([models.station(st, f)[0] for st, f in zip(e["stations"], e["station_factors"])], e["weights"])
                tc = _blend_tc([stp.tc_input_levels(st) for st in e["stations"]], e["weights"])
                levels.append(stp.rp_levels(None, blend, models.tide(e["atlas"], e["hc"]) * e["factor"], tc))
        row = {"file_name": gauge["file_name"], "node_weight": gauge["node_weight"]}
        for rp in stp.RPS:
            row[f"nodes_rp{rp}_m"] = float(np.sum([wk * lv[f"rp{rp}_m"] for lv, wk in zip(levels, gauge["weights"])]))
        out.append(row)
    return out


def coastline_nodes(check: GaugeCheck, dest: Path, workers: int) -> None:
    from concurrent.futures import ProcessPoolExecutor
    from sklearn.neighbors import BallTree
    import coastline_nodes as cn
    root = dest / "coastline_nodes"
    root.mkdir(exist_ok=True)
    node_file = check.cache / "coastline_nodes.parquet"
    if not node_file.exists():
        node_file = root / "coastline_nodes.parquet"
        if not node_file.exists():
            catalog = get_data_catalog(REPO / check.cfg["paths"]["hydromt_data_catalog"], root=check.cfg["paths"]["root"])
            cn.coastline_nodes(Path(catalog.get_source("deltadtm_mask").path).parent,
                               check.cfg["tile_generation"]["ocean_code"], check.cfg["tile_generation"]["river_code"],
                               workers).to_parquet(node_file)
    nodes = pd.read_parquet(node_file)
    n_lonlat = nodes[["lon", "lat"]].to_numpy(dtype=float)
    catalog = get_data_catalog(REPO / check.cfg["paths"]["hydromt_data_catalog"], root=check.cfg["paths"]["root"])
    models = {"fes2022": tp.fes2022_model(check.cache / "fes2022"),
              "fes2014": tp.fes2014_model(Path(catalog.get_source("fes2014_ocean_tide").path))}
    tg = pd.read_parquet(dest / "tide_correction" / "gauges.parquet")
    k_near, power = check.cfg["simulation"]["flooding"]["knn"], float(check.cfg["simulation"]["flooding"]["idw_power"])
    lev = check.lev[check.lev.level_source == "product"]
    st_lonlat = lev[["lon", "lat"]].to_numpy(dtype=float)
    st_atlas = lev.atlas.to_numpy()
    st_tree = BallTree(np.radians(st_lonlat[:, ::-1]), metric="haversine")
    meta = check.meta
    rg = pd.read_parquet(check.out / "gauges" / "gauges.parquet").loc[meta.file_name]
    tg_lonlat, rg_lonlat = tg[["lon", "lat"]].to_numpy(dtype=float), rg[["lon", "lat"]].to_numpy(dtype=float)
    # the seed at a point: IDW over the knn nearest of the stations and nodes together
    both = np.vstack([st_lonlat, n_lonlat])
    both_tree = BallTree(np.radians(both[:, ::-1]), metric="haversine")
    seeds = {}
    for name, q in (("tide", tg_lonlat), ("ratio", rg_lonlat)):
        d, i = both_tree.query(np.radians(q[:, ::-1]), k=k_near)
        w = np.maximum(d * stp.EARTH_RADIUS_KM, 1e-3) ** -power
        seeds[name] = (i, w / w.sum(axis=1, keepdims=True))
    used = np.unique(np.concatenate([seeds[n][0].ravel() for n in seeds]))
    used_nodes = used[used >= len(st_lonlat)] - len(st_lonlat)
    print(f"{len(nodes)} coastline nodes, {len(used_nodes)} of them seed a gauge", flush=True)
    node_atlas = st_atlas[st_tree.query(np.radians(n_lonlat[used_nodes][:, ::-1]), k=1)[1][:, 0]]
    node_hc = {}
    for a, m in models.items():
        sel = node_atlas == a
        if sel.any():
            h = tp.fill_masked(tp.grouped_constants(m, n_lonlat[used_nodes[sel]]), n_lonlat[used_nodes[sel]])
            h[:, tp.seasonal_columns(m)] = 0.0
            node_hc.update(dict(zip(used_nodes[sel], h)))
    node_atlas = dict(zip(used_nodes, node_atlas))
    # tide gauges for the correction; each evaluated gauge's own site is left out of every factor
    gt = pd.read_parquet(check.out / "gauges" / "tide_gauges.parquet" if (check.out / "gauges" / "tide_gauges.parquet").exists()
                         else dest / "tide_correction" / "tide_gauges.parquet")
    gt_lonlat = gt[["lon", "lat"]].to_numpy(dtype=float)
    lr = {a: gt[f"log_ratio_{a}"].to_numpy() for a in models}
    gt_tree = BallTree(np.radians(gt_lonlat[:, ::-1]), metric="haversine")

    def entity_lonlat_atlas(e: int):
        return (st_lonlat[e], st_atlas[e]) if e < len(st_lonlat) else (n_lonlat[e - len(st_lonlat)],
                                                                        node_atlas[e - len(st_lonlat)])

    st_links = load_npz(check.out / "gauges" / "tide_links_stations.npz").tocsr()
    node_links = load_npz(check.out / "gauges" / "tide_links_nodes.npz").tocsr()
    factors: dict = {}

    def factor(e: int, own: np.ndarray) -> float:
        key = (e, own.tobytes())
        if key not in factors:
            ll, a = entity_lonlat_atlas(e)
            log_ratio = lr[a].copy()
            log_ratio[own] = np.nan
            row = (st_links[[check.stations.index.get_loc(lev.index[e])]] if e < len(st_lonlat)
                   else node_links[[e - len(st_lonlat)]])
            factors[key] = float(tdc.correction_factors(ll[None, :], gt_lonlat, log_ratio, links=row)[0][0])
        return factors[key]

    c = np.load(check.cache / "fes_constants.npz")
    st_all = check.stations[["lon", "lat"]].to_numpy(dtype=float)
    spos = check.stations.index.get_indexer(lev.index)
    amp_st = {a: tdc.fes_amplitude(tp.fill_masked(c[a], st_all), list(m.constituents))[spos] for a, m in models.items()}
    amp_station = np.where(st_atlas == "fes2014", amp_st["fes2014"], amp_st["fes2022"])
    amp_node = {n: float(tdc.fes_amplitude(node_hc[n][None, :], list(models[node_atlas[n]].constituents))[0])
                for n in used_nodes}
    i, w = seeds["tide"]
    own_tg = gt_tree.query_radius(np.radians(tg_lonlat[:, ::-1]), r=DEDUP_KM / stp.EARTH_RADIUS_KM)
    amp = np.array([[amp_station[e] if e < len(st_lonlat) else amp_node[e - len(st_lonlat)] for e in row] for row in i])
    f = np.array([[factor(e, own_tg[j]) for e in row] for j, row in enumerate(i)])
    tg["amp_nodes_m"] = (amp * w).sum(axis=1)
    tg["amp_nodes_corrected_m"] = (amp * f * w).sum(axis=1)
    tg["node_weight"] = (w * (i >= len(st_lonlat))).sum(axis=1)
    tg.to_parquet(root / "tide_gauges.parquet")
    cols = {"stations (current forcing)": "amp_station_idw_m", "stations, corrected": "amp_station_idw_corrected_m",
            "stations + nodes": "amp_nodes_m", "stations + nodes, corrected": "amp_nodes_corrected_m",
            "FES at the gauge, corrected within 25 km": "amp_corrected_25km_m"}
    rows = []
    for label, sel in (("all", np.ones(len(tg), bool)), ("gauge tide > 2 m", tg.amp_gauge_m.to_numpy() > 2),
                       ("> 10 km from a station", tg.near_km.to_numpy() > 10)):
        for name, col in cols.items():
            e = (tg[col] - tg.amp_gauge_m)[sel]
            rows.append({"gauges": label, "tide": name, "n": int(sel.sum()), "median_m": e.median(),
                         "mae_m": e.abs().mean()})
    s = pd.DataFrame(rows).round(3)
    s.to_parquet(root / "tide_scores.parquet")
    print(s.to_string(index=False), flush=True)

    i, w = seeds["ratio"]
    nb_all = {n: st_tree.query(np.radians(n_lonlat[[n], ::-1]), k=k_near) for n in used_nodes}
    near_st = lev.index[np.unique(np.concatenate([i[i < len(st_lonlat)]] + [nb[1][0] for nb in nb_all.values()]))]
    todo_all = dict(zip(near_st, _raw_inputs(check, near_st)))
    own_rg = gt_tree.query_radius(np.radians(rg_lonlat[:, ::-1]), r=DEDUP_KM / stp.EARTH_RADIUS_KM)
    tasks = []
    for j, name in enumerate(meta.file_name):
        entities = []
        for e in i[j]:
            if e < len(st_lonlat):
                entities.append({"kind": "station", "st": todo_all[lev.index[e]], "factor": factor(e, own_rg[j])})
                continue
            n = e - len(st_lonlat)
            dn, nb = nb_all[n]
            wn = np.maximum(dn[0] * stp.EARTH_RADIUS_KM, 1e-3) ** -power
            entities.append({"kind": "node", "hc": node_hc[n], "atlas": node_atlas[n], "factor": factor(e, own_rg[j]),
                             "stations": [todo_all[lev.index[k]] for k in nb[0]],
                             "station_factors": [factor(int(k), own_rg[j]) for k in nb[0]], "weights": wn / wn.sum()})
        tasks.append({"file_name": name, "entities": entities, "weights": w[j],
                      "node_weight": float((w[j] * (i[j] >= len(st_lonlat))).sum())})
    order = np.lexsort((rg_lonlat[:, 1], rg_lonlat[:, 0]))  # neighbouring gauges share stations within a chunk
    tasks = [tasks[k] for k in order]
    stores, bases, start, _ = check.records[PRODUCTION_RECORD]
    chunks = [(tasks[n:n + INTERP_CHUNK], [str(x) for x in stores], bases, start) for n in range(0, len(tasks), INTERP_CHUNK)]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for k, res in enumerate(pool.map(_node_eval_task, chunks)):
            rows += res
            print(f"  {min((k + 1) * INTERP_CHUNK, len(tasks))}/{len(tasks)} gauges", flush=True)
    built = pd.DataFrame(rows).set_index("file_name")
    table = pd.read_parquet(dest / "tile_interpolation" / "gauges.parquet")
    for rp in GAUGE_RPS:
        table[f"nodes_rp{rp}_m"] = built[f"nodes_rp{rp}_m"].reindex(table.index)
    table["node_weight"] = built.node_weight.reindex(table.index)
    table.to_parquet(root / "gauges.parquet")
    variants = {"stations (current forcing)": "current", "stations, corrected": "current_tide_corrected",
                "stations + nodes, corrected": "nodes"}
    s = scores(table, variants)
    s.to_parquet(root / "scores.parquet")
    print(s[s.gauges.isin(["all", "non-TC-dominated gauges"]) & s.rp.isin([2, 100])].to_string(index=False), flush=True)


def _null_shapes(args) -> np.ndarray:
    n, shape0, seed = args
    rng = np.random.default_rng(seed)
    return np.array([genpareto.fit(genpareto.rvs(shape0, size=n, random_state=rng), floc=0)[0]
                     for _ in range(NOISE_REPS)])


def ingredients(check: GaugeCheck, dest: Path, workers: int) -> None:
    root = dest / "ingredients"
    root.mkdir(exist_ok=True)
    table, cols = None, {}
    for k, (name, kw) in enumerate(INGREDIENTS.items()):
        res = check.table(check.levels(workers, **kw))
        if table is None:
            table = res.drop(columns=[c for c in res if c.startswith("new_loo")])
        for rp in GAUGE_RPS:
            table[f"v{k}_rp{rp}_m"] = res[f"new_loo_rp{rp}_m"]
        cols[name] = f"v{k}"
        print(f"  {name}", flush=True)
    table.to_parquet(root / "gauges.parquet")
    s = pd.concat([scores(table, cols).assign(split="TC group"), scores(table, cols, breakdown_groups(table))])
    s.to_csv(root / "scores.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(s[s.rp.isin([2, 100])].pivot_table(index=["split", "gauges", "rp"], columns="level", values="mae",
                                                 dropna=False, sort=False)[list(cols)].round(3).to_string(), flush=True)


def _cycles_per_year(check: GaugeCheck) -> np.ndarray:
    out = np.full(len(check.lev), np.nan)
    for atlas in ("fes2022", "fes2014"):
        ks = np.flatnonzero((check.lev.atlas == atlas).to_numpy())
        b_re, b_im = (np.load(check.cache / f"{atlas}_hourly_{p}.npy", mmap_mode="r")[:CYCLE_COUNT_HOURS]
                      for p in ("re", "im"))
        for i in range(0, len(ks), 2000):
            k = ks[i:i + 2000]
            tide = tp.predict(b_re, b_im, np.nan_to_num(check.hc[atlas][k]))
            out[k] = [len(ss.high_waters(tide[:, j], ss.HW_PROMINENCE)[0]) for j in range(len(k))]
    return out * 8766 / CYCLE_COUNT_HOURS


def shape_noise(check: GaugeCheck, dest: Path, workers: int) -> None:
    from concurrent.futures import ProcessPoolExecutor
    lev = check.lev
    cycles = _cycles_per_year(check)
    cycles[cycles == 0] = np.nanmedian(cycles)
    n = np.maximum(np.round(lev.theta * (1 - ss.THRESHOLD_Q) * cycles * lev.n_years), 5).astype(int)
    product = (lev.level_source == "product").to_numpy()
    nulls = {"0": 0.0, "median": float(lev.gpd_shape_mle[product].median())}
    with ProcessPoolExecutor(workers) as pool:
        sims = {name: dict(zip(NOISE_N_GRID, pool.map(_null_shapes, [(int(m), s0, int(m)) for m in NOISE_N_GRID])))
                for name, s0 in nulls.items()}
    grid = NOISE_N_GRID.astype(float)
    st = lev[["station_id", "lon", "lat", "n_years", "theta", "gpd_shape_mle", "gpd_shape"]].copy()
    st["cycles_per_yr"], st["n_storms"] = cycles, n
    st["tc_part"] = st.station_id.isin(check.tc_levels.index).to_numpy()
    st = st[product]
    for name, sim in sims.items():
        # P(MLE shape >= observed) and P(MLE shape > threshold) under the null, interpolated in log n
        p_obs = np.array([[np.mean(sim[m] >= x) for m in NOISE_N_GRID] for x in st.gpd_shape_mle])
        st[f"p_null_{name}"] = [np.interp(np.log(v), np.log(grid), row) for v, row in zip(st.n_storms, p_obs)]
        for th in NOISE_THRESHOLDS:
            curve = np.array([np.mean(sim[m] > th) for m in NOISE_N_GRID])
            st[f"null_{name}_gt_{th:g}"] = np.interp(np.log(st.n_storms), np.log(grid), curve)
    st.to_parquet(dest / "shape_noise.parquet")
    pd.DataFrame([{"null": name, "n_storms": m, "median": np.median(s), "sd": np.std(s),
                   **{f"gt_{th:g}": np.mean(s > th) for th in NOISE_THRESHOLDS}}
                  for name, sim in sims.items() for m, s in sim.items()]).to_parquet(dest / "shape_noise_null.parquet")
    for label, sel in (("all", np.ones(len(st), bool)), ("TC part", st.tc_part.to_numpy()),
                       ("no TC part", ~st.tc_part.to_numpy())):
        s = st[sel]
        line = [f"{label} ({len(s)}): n_storms median {s.n_storms.median():.0f}, MLE shape median "
                f"{s.gpd_shape_mle.median():.3f} sd {s.gpd_shape_mle.std():.3f}"]
        for th in NOISE_THRESHOLDS:
            line.append(f"  > {th:g}: observed {(s.gpd_shape_mle > th).sum()}, expected "
                        + ", ".join(f"null {k} {s[f'null_{k}_gt_{th:g}'].sum():.0f}" for k in nulls))
        line.append("  share with p < 0.05: " + ", ".join(f"null {k} {(s[f'p_null_{k}'] < 0.05).mean():.3f}"
                                                          for k in nulls))
        print("\n".join(line), flush=True)


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="+", choices=("cap", "despike", "tc_mask", "fes_rule", "peaks", "shape_noise",
                                                       "r_variants", "long_record", "pooled_shape", "tide_correction",
                                                       "tile_interpolation", "coastline_nodes", "ingredients"))
    parser.add_argument("--product-dir", required=True)
    parser.add_argument("--dest-dir", required=True, help="output directory")
    parser.add_argument("--sources-dir", default=None, help="default: <study>/level_sources")
    parser.add_argument("--config", default=str(REPO / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--override", default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = Path(args.product_dir)
    dest = Path(args.dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    sources = Path(args.sources_dir) if args.sources_dir else study_dir(args.config) / "level_sources"
    check = GaugeCheck(out, sources, load_config(args.config, args.override))
    for stage in args.stages:
        print(f"== {stage}", flush=True)
        if stage in ("cap", "despike", "tc_mask", "fes_rule", "shape_noise", "r_variants",
                     "long_record", "pooled_shape", "tide_correction", "tile_interpolation", "coastline_nodes",
                     "ingredients"):
            {"cap": cap, "despike": despike, "tc_mask": tc_mask, "fes_rule": fes_rule, "shape_noise": shape_noise, "ingredients": ingredients,
             "r_variants": r_variants, "long_record": long_record,
             "pooled_shape": pooled_shape, "tide_correction": tide_correction,
             "tile_interpolation": tile_interpolation, "coastline_nodes": coastline_nodes}[stage](check, dest, args.workers)
        else:
            {"peaks": peaks}[stage](check, dest)


if __name__ == "__main__":
    main()
