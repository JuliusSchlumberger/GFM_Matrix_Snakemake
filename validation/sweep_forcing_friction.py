"""Re-solve one region with shifted forcing or scaled friction and score every run.

Entry point: main(). Solves the production flood model (flood_model.flood_depth_dense, two-component
SLR propagation, no volume cap) on the window diagnose_disagreement analyses, from the tiles' own
DEM, mask, land-cover friction, lake/river surface and stations, with:
- every station level raised by each `--offsets` value (m), at the tiles' own friction factors;
- the land-cover friction rate times each `--factors` value (the calibrated friction_scale_factor);
- with `--bathtub`, the connected bathtub at the unchanged forcing (no attenuation at all).
Each run is scored in the region bbox as validate_country scores (soft HR/FAR/CSI/EB on the scoring
domain), with the share of every baseline miss cause it now floods. `--map` writes the cause map of
the best-CSI run and of the named runs. The window is cut out of the tile grid, so tiles' exchange
across their sides is replaced by one solve over the window; `baseline` vs `production` in the table
shows what that changes.

Usage:
    python validation/sweep_forcing_friction.py --config <cfg> --benchmark-key scotland_sepa_coastal_m \
        --region firth_of_forth --return-period RP250 --offsets -0.5 0 0.5 1 --out-dir <scratch>
"""

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
from boundaries import msl_stations, static_level_inputs, static_station_levels  # noqa: E402
from config_utils import load_config, retry_transient_io  # noqa: E402
from flood_model import flood_depth_dense, local_msl_grid, static_level_grid  # noqa: E402
from flood_variants import tile_flooding  # noqa: E402
from lake_river_surface import water_surface  # noqa: E402
from rasters import decode_friction_int16, grid_spacing_m  # noqa: E402
import validation as v  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnose_disagreement as dd  # noqa: E402

_MISS_CODES = (11, 12, 13)
# Ground of cells without a DEM: never flooded.
_NO_DEM_GROUND_M = 9999.0


def _friction_mosaic(cfg, region: dd.Region):
    """Mosaic the tiles' raw land-cover rate (per m) and each tile's calibrated factor."""
    bbox_ext = list(rasterio.transform.array_bounds(*region.shape, region.transform))
    tiles = gpd.read_file(cfg["tile_grid"]["path"], bbox=tuple(bbox_ext))
    inputs_root = Path(cfg["simulation"]["preprocessing_inputs_dir"])
    flooding = cfg["simulation"]["flooding"]
    rate = np.full(region.shape, np.nan, dtype="float32")
    factor = np.full(region.shape, np.nan, dtype="float32")
    factors = {}
    for tile_id in sorted(tiles["tile_id"]):
        got = dd._read_bbox(inputs_root / str(tile_id) / "inputs" / "friction.tif", bbox_ext)
        if got is None:
            continue
        arr, t, nod = got
        tile_factor = float(tile_flooding(flooding, tile_id)["friction_scale_factor"])
        factors[int(tile_id)] = tile_factor
        before = np.isnan(rate)
        dd._paste(rate, region.transform, np.where(arr == nod, np.nan, decode_friction_int16(arr)), t,
                  rasterio.enums.Resampling.nearest, np.nan)
        factor[before & ~np.isnan(rate)] = tile_factor
    return rate, factor, factors


class WindowModel:
    """The production solve on a region's window, reusable across forcing and friction changes."""

    def __init__(self, cfg, region: dd.Region, rp: str, slr: str):
        self.region = region
        flooding = cfg["simulation"]["flooding"]
        self.k, self.idw_power = int(flooding["knn"]), float(flooding["idw_power"])
        self.epsilon = float(flooding["waterlevel_epsilon_m"])
        self.water_friction = float(flooding["water_friction"])
        self.ocean_code = int(cfg["tile_generation"]["ocean_code"])
        r = region
        self.rate, self.factor, self.tile_factors = _friction_mosaic(cfg, r)
        inputs = static_level_inputs(cfg)
        msl = msl_stations(inputs)
        msl_grid = local_msl_grid(r.shape, r.transform, *msl, k=self.k, idw_power=self.idw_power, crs="EPSG:4326")
        self.mask = np.nan_to_num(r.mask, nan=0).astype(np.int8)
        lrs = np.where(np.isfinite(r.surface), r.surface, msl_grid).astype("float32")
        self.water_surface = water_surface(msl_grid.astype("float32"), self.mask, lrs)
        self.dem = np.where(np.isfinite(r.dem), r.dem, _NO_DEM_GROUND_M).astype("float32")
        static = static_station_levels(**inputs, waterlevel_name=slr, return_period=rp)
        self.static_level = static_level_grid(r.shape, r.transform, *static, k=self.k, idw_power=self.idw_power,
                                              crs="EPSG:4326")
        self.cell_dx_m, self.cell_dy_m = grid_spacing_m(r.transform, "EPSG:4326", r.shape[0])
        st = r.stations
        self.stations = gpd.GeoDataFrame({"waterlevel": st["level_m"].to_numpy()},
                                         geometry=gpd.points_from_xy(st["lon"], st["lat"]), crs="EPSG:4326")
        dominant = pd.Series(self.factor[r.in_bbox]).mode()
        self.dominant_factor = float(dominant.iloc[0]) if len(dominant) else float(flooding["friction_scale_factor"])

    def solve(self, offset_m: float = 0.0, factor: float | None = None, model: str = "eikonal"):
        """Return (wet fraction, depth m) of one run; `factor` None keeps each tile's own."""
        friction = self.rate * (self.factor if factor is None else np.float32(factor))
        friction = np.nan_to_num(friction, nan=0.0).astype("float32")
        boundaries = self.stations.copy()
        boundaries["waterlevel"] = boundaries["waterlevel"] + offset_m
        depth, _ = flood_depth_dense(
            self.dem, self.mask, friction, self.region.transform, cell_dx_m=self.cell_dx_m,
            cell_dy_m=self.cell_dy_m, boundaries=boundaries, k=self.k, idw_power=self.idw_power,
            variable="waterlevel", ocean_code=self.ocean_code, waterlevel_epsilon_m=self.epsilon,
            static_level=self.static_level,
            water_friction_m_per_m=self.water_friction * (self.dominant_factor if factor is None else factor),
            model=model, crs="EPSG:4326", water_surface_m=self.water_surface)
        wet = (depth > self.region.threshold_m).astype("float32")
        return wet, np.where(depth > self.region.threshold_m, depth, np.nan).astype("float32")


def score(region: dd.Region, wet_frac, baseline_cause=None) -> dict:
    """Soft-score a run in the region bbox; with `baseline_cause`, the share of each miss cause it floods."""
    r = region
    model_wet = np.isfinite(wet_frac) & (wet_frac >= 0.5) & ~r.water
    domain = r.in_bbox & r.in_country & ~r.water & np.isfinite(wet_frac)
    area = dd._pixel_area_km2(r.transform, r.shape)
    m = v.metrics_from_counts(*v.confusion_counts_soft(model_wet, r.fraction, domain, area))
    row = {k: m[k] for k in ("HR", "FAR", "CSI", "EB", "bias")}
    row["model_wet_km2"] = float(area[model_wet & domain].sum())
    if baseline_cause is not None:
        for code in _MISS_CODES:
            sel = baseline_cause == code
            total = float(area[sel].sum())
            row[f"miss_{code}_now_wet"] = float(area[sel & model_wet].sum()) / total if total else np.nan
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--benchmark-key", required=True)
    parser.add_argument("--region", default=None)
    parser.add_argument("--bbox", nargs=4, type=float, default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--return-period", required=True)
    parser.add_argument("--offsets", nargs="*", type=float, default=[], help="forcing offsets (m)")
    parser.add_argument("--factors", nargs="*", type=float, default=[], help="friction scale factors")
    parser.add_argument("--bathtub", action="store_true", help="also run the connected bathtub")
    parser.add_argument("--map", nargs="*", default=[], help="runs to map besides the best CSI, e.g. offset+1.0")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    slr = cfg["validation"]["waterlevel_name"]
    spec = v.load_benchmark_spec(v.load_benchmark_catalog(cfg["validation"]), args.benchmark_key)
    bbox = list(args.bbox or spec.regions[args.region])
    name = args.name or args.region
    rp = args.return_period
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    region = dd.load_region(cfg, bbox, rp, slr, 1.0, benchmark_key=args.benchmark_key)
    production = dd.production_model(cfg, region, rp, slr)
    _, _, base_cause, _ = dd.classify(region, *production)
    model = WindowModel(cfg, region, rp, slr)
    print(f"  tile factors: {model.tile_factors}; dominant in region {model.dominant_factor}", flush=True)

    runs = {"production": (production, 0.0, None, "merged tiles")}
    plan = [("baseline", 0.0, None, "eikonal")]
    plan += [(f"offset{o:+.2f}", o, None, "eikonal") for o in args.offsets if o != 0.0]
    plan += [(f"factor{f:.3f}", 0.0, f, "eikonal") for f in args.factors]
    if args.bathtub:
        plan.append(("bathtub_connected", 0.0, None, "bathtub_connected"))
    rows = [{"run": "production", "model": "merged tiles", "offset_m": 0.0, "factor": "per tile",
             **score(region, production[0], base_cause)}]
    for run, offset, factor, kind in plan:
        print(f"  {run} ...", flush=True)
        result = model.solve(offset, factor, kind)
        runs[run] = (result, offset, factor, kind)
        rows.append({"run": run, "model": kind, "offset_m": offset,
                     "factor": "per tile" if factor is None else factor, **score(region, result[0], base_cause)})
    table = pd.DataFrame(rows)
    stem = f"sweep_{name}_{rp}_{slr}"
    retry_transient_io(table.to_csv, out / f"{stem}.csv", index=False)
    pd.set_option("display.width", 220)
    print(table.round(3).to_string(index=False))

    best = table[table["run"] != "production"].sort_values("CSI", ascending=False)["run"].iloc[0]
    for run in dict.fromkeys([best, *args.map]):
        if run not in runs:
            print(f"  no run {run!r} to map")
            continue
        (wet, depth), offset, _, _ = runs[run]
        df, stats, cause, land_use = dd.classify(region, wet, depth, forcing_offset_m=offset)
        dd.write_outputs(region, df, stats, cause, land_use, out, f"causes_{name}_{rp}_{slr}_{run}",
                         f"sweep {name} {rp} {slr}: {run}{' (best CSI)' if run == best else ''}")


if __name__ == "__main__":
    main()
