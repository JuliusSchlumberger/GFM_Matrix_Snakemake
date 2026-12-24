"""Storm-tide product at the ratio gauges, with r left one out, against the gauge and COAST-RP (§8.4).

Each gauge with a ratio takes its nearest product station within stp.GAUGE_STATION_KM; that
station is rebuilt from production's inputs (1950-2024 record, IBTrACS mask, pooled GPD shape,
COAST-RP_TC shift, atlas, wave setup with stp.WAVE_SETUP) with the tide factor and, with
stp.SURGE_RATIO, r computed without the gauge, so no gauge calibrates itself (r = 1 without it); the tide factor keeps production's through-water rule where the product has
its station links. The all-basin shift is fitted at all TC-dominated gauges, the scored one
among them (1 of ~170). The
reference is the gauge's own skew-surge convolution of test 9 (`surge_correction.py`: gauge surge
on the gauge tide). Reads the product directory of `run_preparation.py storm_tide_product` and its
cache. `open_guesses.py` reuses `GaugeCheck` for variants of the product's rules.

Writes <out-dir>/gauge_check.parquet, gauge_check_summary.csv and gauge_check_breakdown.csv
(by region and by gauge spring tidal range); out-dir defaults to <study>/product_checks.

Usage:
    python studies/boundary_forcing/level_product_gauges.py --product-dir <storm_tide_product_dir> \
        [--out-dir <dir>] [--sources-dir <study>/level_sources] [--config ...] [--override local.yml]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.neighbors import BallTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from config_utils import catalog_source_path, load_config, load_data_catalog  # noqa: E402
from gesla import DEDUP_KM  # noqa: E402
from logs import configure_logging  # noqa: E402
import storm_tide_product as stp  # noqa: E402
import tide_correction as tdc  # noqa: E402
import tide_prediction as tp  # noqa: E402
import wave_setup as ws  # noqa: E402
from study_paths import study_dir  # noqa: E402

GAUGE_RPS = (2, 5, 10, 25, 50, 100)
GROUPS = ("all", "non-TC-dominated gauges", "TC-dominated gauges", "stations with a TC part")
RANGE_BINS = (0, 1, 2, 4, 20)  # gauge spring tidal range (m), the classes of generator_validation
MIN_REGION_GAUGES = 15  # smaller AR6 regions are scored together as "other"
ATLASES = ("fes2022", "fes2014")
PRODUCTION_RECORD = f"{stp.RECORD_FIRST_YEAR}-2024"
BUILD_CHUNK = 2000  # stations per rebuild: bounds the hydrograph array in memory


class GaugeCheck:
    """Production's station inputs at the ratio gauges (r and tide factor left one out), rebuilt on demand."""

    def __init__(self, out: Path, sources: Path, cfg: dict, workers: int = 1):
        self.out, self.cfg = out, cfg
        self.cache = cache = Path(cfg["storm_tide_product"]["cache_dir"])
        # record -> (surge stores, FES bases, start, hours); 1979-2024 is the GTSM-ERA5 store alone
        start_1950 = np.datetime64("1950-01-01T00:00")
        self.records = {
            "1950-2024": ((cache / "gtsm_surge_stations_{}_{}".format(*stp.EARLY_YEARS), cache / "gtsm_surge_stations"),
                          {a: (cache / f"{a}_record_1950_re.npy", cache / f"{a}_record_1950_im.npy",
                               cache / f"{a}_nodal_re.npy", cache / f"{a}_nodal_im.npy") for a in ATLASES},
                          start_1950, len(np.arange(start_1950, tp.HOURLY_END, np.timedelta64(1, "h")))),
            "1979-2024": (cache / "gtsm_surge_stations",
                          {a: (cache / f"{a}_hourly_re.npy", cache / f"{a}_hourly_im.npy",
                               cache / f"{a}_nodal_re.npy", cache / f"{a}_nodal_im.npy") for a in ATLASES},
                          tp.HOURLY_START, len(tp.hourly_times()))}
        catalog = load_data_catalog(cfg)
        coast_rp = Path(catalog.get_source("coast_rp").path)
        self.stations = stations = pd.read_csv(out / "stations.csv", index_col="station")
        self.lev = pd.read_parquet(out / "levels.parquet")
        self.gauges = gauges = pd.read_parquet(out / "gauges" / "gauges.parquet")
        tide_gauges = pd.read_parquet(out / "gauges" / "tide_gauges.parquet")
        # a product built with the through-water tide rule carries its station links
        links_path = out / "gauges" / "tide_links_stations.npz"
        links = load_npz(links_path).tocsr() if links_path.exists() else None
        self.reference = pd.read_parquet(sources / "surge_correction" / "sites.parquet")
        lonlat = stations[["lon", "lat"]].to_numpy(dtype=float)
        c = np.load(cache / "fes_constants.npz")
        models = {"fes2022": tp.fes2022_model(cache / "fes2022"),
                  "fes2014": tp.fes2014_model(Path(catalog.get_source("fes2014_ocean_tide").path))}
        self.constituents = {a: list(models[a].constituents) for a in ATLASES}
        self.hc = hc = {a: tp.fill_masked(c[a], lonlat) for a in ATLASES}
        for a in hc:
            hc[a][:, tp.seasonal_columns(models[a])] = 0.0
        self.mh = mh = np.load(cache / "fes_mhws.npz")
        self.wave_rows = self._wave_rows() if stp.WAVE_SETUP else None
        tc_levels = stp.coast_rp_levels(coast_rp.parent / "COAST-RP_TC.nc")
        self.tc_levels = tc_levels[np.isfinite(tc_levels).all(axis=1)]
        self.coast = coast = stp.coast_rp_levels(coast_rp).to_numpy()
        ratio_gauges = gauges[np.isfinite(gauges.ratio_fes)].index.intersection(self.reference.index)
        d, i = BallTree(np.radians(lonlat[:, ::-1]), metric="haversine").query(
            np.radians(gauges.loc[ratio_gauges, ["lat", "lon"]].to_numpy()), k=1)
        near = d[:, 0] * stp.EARTH_RADIUS_KM <= stp.GAUGE_STATION_KM
        self.picked = stations.iloc[i[near, 0]]
        tg_lonlat = tide_gauges[["lon", "lat"]].to_numpy(dtype=float)
        tg_tree = BallTree(np.radians(tg_lonlat[:, ::-1]), metric="haversine")
        self.todo, meta = [], []
        self.land = stp.spread_land(catalog_source_path(cfg, "land_polygons"))
        # production's r at each gauge's station, that gauge left out (over sea as production)
        r_loo = stp.station_ratios(stations.iloc[i[near, 0]], gauges, self.land, workers,
                                   leave_out=ratio_gauges[near].to_numpy()).r_idw.to_numpy()
        for name, k, dist, r in zip(ratio_gauges[near], i[near, 0], d[near, 0] * stp.EARTH_RADIUS_KM, r_loo):
            st = stations.index[k]
            others = gauges.drop(index=name)
            r = float(r)
            a = self.lev.atlas.loc[st]
            sid = stations.station_id.loc[st]
            # the gauge's own site (and its duplicate records) leaves the tide factor
            site = tg_tree.query_radius(np.radians(gauges.loc[[name], ["lat", "lon"]].to_numpy(dtype=float)),
                                        r=DEDUP_KM / stp.EARTH_RADIUS_KM)[0]
            log_ratio = tide_gauges[f"log_ratio_{a}"].to_numpy(dtype=float).copy()
            log_ratio[site] = np.nan
            f = float(tdc.correction_factors(lonlat[[k]], tg_lonlat, log_ratio,
                                             links=None if links is None else links[[k]])[0][0])
            item = {"station": len(self.todo), "gtsm_index": int(stations.gtsm_index.loc[st]), "atlas": a,
                    "coast_rp": coast[k], "station_index": st, "hc": hc[a][k], "mhws_m": float(mh[a][k]),
                    "r_idw": r, "r_covariate": stp.ratio_covariate(others),
                    "tc": self.tc_levels.loc[sid].to_numpy() if sid in self.tc_levels.index else None,
                    "pooled_shape": float(self.lev.gpd_shape.loc[st])}
            if np.isfinite(self.lev.tc_shift_m.loc[st]):
                item["tc_shift_m"] = float(self.lev.tc_shift_m.loc[st])
            if not stp.SURGE_RATIO:
                item["r"] = 1.0
            self.todo.append({**item, **self.wave_inputs(st)})
            meta.append({"file_name": name, "station": st, "station_km": dist, "r_loo": r, "tide_factor_loo": f})
        self.meta = pd.DataFrame(meta)
        print(f"{len(self.todo)} of {len(ratio_gauges)} ratio gauges within {stp.GAUGE_STATION_KM:.0f} km "
              "of a station", flush=True)

    def _wave_rows(self) -> np.ndarray:
        """Each product station's row in the cached ERA5 wave stores, -1 without a wave cell."""
        sc = pd.read_csv(catalog_source_path(self.cfg, "era5_waves") / "station_cells.csv")
        if (sc.station_id.to_numpy() != self.stations.station_id.to_numpy()).any():
            raise ValueError("ERA5 station_cells.csv does not list the product's stations in order")
        row = {c: k for k, c in enumerate(pd.read_csv(self.cache / "era5_wave_cells.csv").cell_id)}
        return np.array([row[c] if ok else -1 for c, ok in zip(sc.cell_id, sc.has_cell.astype(bool))], dtype=np.int64)

    def wave_inputs(self, station) -> dict:
        """Production's wave-setup inputs of product `station` (none without stp.WAVE_SETUP or a wave cell)."""
        if self.wave_rows is None:
            return {}
        k = self.stations.index.get_loc(station)
        shape = self.lev.setup_gpd_shape.loc[station]
        if self.wave_rows[k] < 0 or not np.isfinite(shape):
            return {}
        return {"wave_stores": {name: str(self.cache / f"era5_{name}_cells.npy") for name in ws.WAVE_SCALES},
                "wave_row": int(self.wave_rows[k]), "pooled_shape_setup": float(shape),
                "wave_exposure": float(self.lev.wave_exposure.loc[station])}

    def tc_hours(self, record: str = PRODUCTION_RECORD, **mask) -> dict:
        with_tc = self.picked[self.picked.station_id.isin(self.tc_levels.index)]
        _, _, start, n_hours = self.records[record]
        return stp.tc_hours(with_tc, n_hours, catalog_source_path(self.cfg, "ibtracs"), start, **mask)

    def inputs(self, tide_corrected: bool = True, **station_keys) -> list[dict]:
        """Station inputs with the gauge-left-out tide factor (or none) and `station_keys` applied."""
        out = []
        for s, f in zip(self.todo, self.meta.tide_factor_loo):
            f = f if tide_corrected else 1.0
            out.append({**s, "hc": s["hc"] * f, "mhws_m": float(s["mhws_m"] * f), **station_keys})
        return out

    def station_inputs(self, stations: pd.Index, record: str = PRODUCTION_RECORD, pooled_shape: pd.Series | None = None,
                       **station_keys) -> list[dict]:
        """Production's inputs of product `stations` (tide factor, r, pooled shape, mask, shift), numbered 0...

        `pooled_shape` (by station) replaces production's GPD shapes; `station_keys` go into every input.
        """
        _, _, start, n_hours = self.records[record]
        with_tc = self.stations.loc[stations]
        with_tc = with_tc[with_tc.station_id.isin(self.tc_levels.index)]
        ibtracs = catalog_source_path(self.cfg, "ibtracs")
        hours = stp.tc_hours(with_tc, n_hours, ibtracs, start) if len(with_tc) else {}
        shape = self.lev.gpd_shape if pooled_shape is None else pooled_shape
        out = []
        for n, st in enumerate(stations):
            k, s = self.lev.index.get_loc(st), self.lev.loc[st]
            item = {"station": n, "gtsm_index": int(s.gtsm_index), "atlas": s.atlas, "coast_rp": self.coast[k],
                    "hc": self.hc[s.atlas][k] * s.tide_factor, "mhws_m": float(s.mhws_m), "r": float(s.r), "tc": None,
                    "tc_hours": hours.get(st), "pooled_shape": float(shape.loc[st])}
            if s.station_id in self.tc_levels.index:
                item["tc"] = self.tc_levels.loc[s.station_id].to_numpy()
                if np.isfinite(s.tc_shift_m):
                    item["tc_shift_m"] = float(s.tc_shift_m)
            out.append({**item, **self.wave_inputs(st), **station_keys})
        return out

    def build(self, stations: pd.Index, workers: int, record: str = PRODUCTION_RECORD, **kw) -> pd.DataFrame:
        """Level rows of product `stations` rebuilt by `stp.build_stations` (hydrographs discarded), by station.

        `kw` as in `station_inputs`. Equals `levels.parquet` when nothing is varied.
        """
        stores, bases, start, _ = self.records[record]
        parts = []
        for at in range(0, len(stations), BUILD_CHUNK):
            chunk = stations[at:at + BUILD_CHUNK]
            hyd = np.full((len(chunk), len(stp.RPS), stp.N_STEPS), np.nan, dtype=np.float32)
            rows, _ = stp.build_stations(self.station_inputs(chunk, record, **kw), stores, bases, hyd, workers, start=start)
            built = pd.DataFrame(rows).set_index("station").sort_index()
            built.index = chunk[built.index.to_numpy()]
            parts.append(built)
        return pd.concat(parts)

    def levels(self, workers: int, mask_hours: dict | None = None, record: str = PRODUCTION_RECORD,
               tide_corrected: bool = True, **station_keys) -> pd.DataFrame:
        """Rebuilt levels (gauge, rp{RP}_m / etc_raw_rp{RP}_m); `station_keys` go into every input.

        `mask_hours` None applies production's IBTrACS mask on `record`; {} builds without a mask.
        """
        hours = self.tc_hours(record) if mask_hours is None else mask_hours
        stores, bases, start, _ = self.records[record]
        todo = [{**s, "tc_hours": hours.get(s["station_index"])} for s in self.inputs(tide_corrected, **station_keys)]
        hyd = np.full((len(todo), len(stp.RPS), stp.N_STEPS), np.nan, dtype=np.float32)
        rows, _ = stp.build_stations(todo, stores, bases, hyd, workers, start=start)
        loo = pd.DataFrame(rows).set_index("station").sort_index()
        loo.index = self.meta.file_name.to_numpy()[loo.index]
        return loo

    def table(self, loo: pd.DataFrame) -> pd.DataFrame:
        """Gauge table: reference, COAST-RP, product in sample and `loo` (r and tide factor left out)."""
        res = self.meta.set_index("file_name").join(self.reference[["region", "station_class"]])
        res["spring_range_m"] = 2.0 * self.gauges.mhws_gauge_m.reindex(res.index)
        at = self.lev.loc[res.station]
        res["has_tc"] = np.isfinite(at["coast_rp_tc_rp100_m"]).to_numpy()
        for rp in GAUGE_RPS:
            res[f"gauge_rp{rp}_m"] = self.reference.loc[res.index, f"gauge_gauge_rp{rp}_m"]
            res[f"gev_rp{rp}_m"] = self.reference.loc[res.index, f"gev_gauge_rp{rp}_m"]
            res[f"coast_rp_rp{rp}_m"] = at[f"coast_rp_rp{rp}_m"].to_numpy()
            res[f"new_rp{rp}_m"] = at[f"rp{rp}_m"].to_numpy()
            res[f"new_loo_rp{rp}_m"] = loo[f"rp{rp}_m"].reindex(res.index)
            no_setup = loo[f"rp{rp}_no_setup_m"] if f"rp{rp}_no_setup_m" in loo else loo[f"rp{rp}_m"]
            res[f"new_loo_no_setup_rp{rp}_m"] = no_setup.fillna(loo[f"rp{rp}_m"]).reindex(res.index)
            res[f"new_loo_r1_rp{rp}_m"] = loo[f"etc_raw_rp{rp}_m"].reindex(res.index)
        return res


def group_mask(res: pd.DataFrame, label: str) -> pd.Series:
    return {"all": res.index == res.index, "non-TC-dominated gauges": res.station_class != "tc_dominated",
            "TC-dominated gauges": res.station_class == "tc_dominated", "stations with a TC part": res.has_tc}[label]


def breakdown_groups(res: pd.DataFrame) -> dict:
    """Gauge masks by AR6 region (small regions as "other") and by spring tidal range class."""
    counts = res.region.value_counts()
    region = res.region.where(res.region.isin(counts.index[counts >= MIN_REGION_GAUGES]), "other")
    groups = {("region", r): (region == r).to_numpy() for r in sorted(region.dropna().unique())}
    rc = pd.cut(res.spring_range_m, RANGE_BINS)
    groups |= {("spring tidal range (m)", str(c)): (rc == c).to_numpy() for c in rc.cat.categories}
    return groups


def scores(res: pd.DataFrame, columns: dict, groups: dict | None = None) -> pd.DataFrame:
    """Median, MAE, p10 and p90 of level - gauge per group, RP and column (label -> column prefix).

    `groups`: label -> gauge mask, None for GROUPS; (split, group) labels fill a "split" column.
    """
    groups = groups if groups is not None else {label: group_mask(res, label) for label in GROUPS}
    rows = []
    for label, sel in groups.items():
        key = {"split": label[0], "gauges": label[1]} if isinstance(label, tuple) else {"gauges": label}
        for rp in GAUGE_RPS:
            for name, col in columns.items():
                e = (res[f"{col}_rp{rp}_m"] - res[f"gauge_rp{rp}_m"])[sel].dropna()
                rows.append({**key, "rp": rp, "level": name, "n": len(e), "median": e.median(),
                             "mae": e.abs().mean(), "p10": e.quantile(0.1), "p90": e.quantile(0.9)})
    return pd.DataFrame(rows).round(3)


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--product-dir", required=True)
    parser.add_argument("--out-dir", default=None, help="output directory (default: <study>/product_checks)")
    parser.add_argument("--sources-dir", default=None, help="default: <study>/level_sources")
    parser.add_argument("--config", default=str(REPO / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--override", default=None, help="YAML merged over the config (e.g. another paths.root)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = Path(args.product_dir)
    dest = Path(args.out_dir) if args.out_dir else study_dir(args.config) / "product_checks"
    dest.mkdir(parents=True, exist_ok=True)
    sources = Path(args.sources_dir) if args.sources_dir else study_dir(args.config) / "level_sources"
    check = GaugeCheck(out, sources, load_config(args.config, args.override), args.workers)
    res = check.table(check.levels(args.workers))
    res.to_parquet(dest / "gauge_check.parquet")
    columns = {"COAST-RP": "coast_rp", "new, r left out": "new_loo", "new, no setup": "new_loo_no_setup",
               "new, r = 1, no TC": "new_loo_r1", "new, r in sample": "new"}
    summary = scores(res, columns)
    summary.to_csv(dest / "gauge_check_summary.csv", index=False)
    scores(res, columns, breakdown_groups(res)).to_csv(dest / "gauge_check_breakdown.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
