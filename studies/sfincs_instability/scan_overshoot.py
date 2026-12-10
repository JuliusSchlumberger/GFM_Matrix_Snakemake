"""Scan calibration SFINCS runs for peak water levels above their boundary forcing.

Scans the return-period test's three scenarios (<paths.root>/sfincs_rp_test), or with
--base-dir-name the calibration run <paths.root>/<name> at its own scenario. Read-only there; writes
CSVs to --out-dir (default <study>/rp_test_scan, or <study>/<name>_scan).
Stages, in order (labels: overshoot_maps):
- scan: per run, the excess above the tile's highest forcing peak ("tile") and above the peak of the
  boundary point nearest each cell ("near"), the cell where it is largest, SFINCS status and log
  warnings (runs.csv);
- flagged: per run with an over-limit cell, where those cells sit and how spiky they are
  (flag_stats.csv), joined with runs.csv, the flooded land they touch and a kind (flagged_runs.csv),
  and one row per tile across the return periods (tiles_flagged.csv);
- features: per run, the forcing's swing and rise, peak jumps between boundary points, the
  boundary cells' start depth and where the spike cells sit (features.csv); per run with spike
  cells, whether they sit next to boundary points whose peak jumps (spike_vs_jump.csv);
- summarize: the shares and counts of docs/findings/sfincs_instability.md (summary.txt).

Entry point `main()`, e.g. ``python scan_overshoot.py scan --workers 8`` or
``python scan_overshoot.py scan --base-dir-name sfincs_comparison``.
"""

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

from instability_paths import (CONFIG, RP_TEST_SCENARIOS, SCAN_DIR_NAME, parse_run, run_dirs, study_dir,
                                tile_model_dir)
from overshoot_maps import (BOUNDARY, OVER_LIMIT_M, excess_above, load_run, over_limit, point_spikes, read_inp,
                            spike_cells, wet_neighbours)

LOG_NOISE = re.compile(r"binary ini files", re.I)
LOG_FLAG = re.compile(r"warn|unstab|nan\b|error|exceed|crash|stopp", re.I)
SPIKY_RUN_M = 0.1  # median |spike| at a run's over-limit cells above which the run counts as spiky
NEAR_BOUNDARY_KM = 1.0
JUMP_M = 0.25
BASELINE_SAMPLE = 20_000  # wet cells sampled per run for the spike and edge baselines
FORCING_STEP_S = 600.0


def _jobs(dirs: dict[str, Path], runs: list[str] | None) -> list[tuple[Path, str, str]]:
    """Return (scenario's run folder, scenario, tile) of the given runs, else of every finished tile."""
    if runs:
        return [(dirs[s], s, t) for s, t in map(parse_run, runs)]
    return [(d, s, p.parent.parent.name) for s, d in dirs.items() for p in sorted(d.glob("*/outputs/calibration_run.done"))]


def _sample(wet: np.ndarray) -> np.ndarray:
    wet_idx = np.flatnonzero(wet)
    return np.random.default_rng(0).choice(wet_idx, min(BASELINE_SAMPLE, wet_idx.size), replace=False)


def scan_run(job: tuple[Path, str, str]) -> dict:
    run_dir, scenario, tile = job
    d = tile_model_dir(run_dir, tile)
    row = {"scenario": scenario, "tile_id": int(tile)}
    try:
        inp = read_inp(d)
        r = load_run(d)
        row["status"] = r["status"]
        active = r["msk"] == 1
        f_tile = float(r["peak"].max())
        row.update(n_bnd=len(r["bnd"]), forcing_peak_max_m=f_tile, forcing_peak_min_m=float(r["peak"].min()),
                   n_active=int(active.sum()), n_wet=int(r["wet"].sum()),
                   n_start_above_forcing=int((active & (r["zs0"] > f_tile)).sum()),
                   start_max_m=float(np.nanmax(np.where(active, r["zs0"], np.nan))))
        idx = np.flatnonzero(r["wet"])
        if idx.size:
            zm, z0 = r["zsmax"].ravel()[idx], r["start"].ravel()[idx]
            x, y = r["x"].ravel()[idx], r["y"].ravel()[idx]
            dist, near = cKDTree(r["bnd"]).query(np.column_stack([x, y]))
            to_ll = Transformer.from_crs(f"EPSG:{inp['epsg']}", "EPSG:4326", always_xy=True)
            for tag, ref in (("tile", np.full(idx.size, f_tile)), ("near", r["peak"][near])):
                excess = zm - np.maximum(ref, z0)
                k = int(np.argmax(excess))
                lon, lat = to_ll.transform(x[k], y[k])
                row.update({f"excess_{tag}_max_m": float(excess[k]),
                            f"n_excess_{tag}_gt_{OVER_LIMIT_M:g}": int((excess > OVER_LIMIT_M).sum()),
                            f"n_excess_{tag}_gt_0.1": int((excess > 0.1).sum()),
                            f"at_{tag}_lon": lon, f"at_{tag}_lat": lat, f"at_{tag}_zsmax_m": float(zm[k]),
                            f"at_{tag}_zb_m": float(r["zb"].ravel()[idx[k]]), f"at_{tag}_start_m": float(z0[k]),
                            f"at_{tag}_ref_m": float(ref[k]), f"at_{tag}_bnd_km": float(dist[k]) / 1000})
        log = (d / "sfincs.log").read_text(errors="ignore")
        flags = [ln.strip() for ln in log.splitlines() if LOG_FLAG.search(ln) and not LOG_NOISE.search(ln)]
        m = re.search(r"Average time step \(s\)\s*:\s*([\d.]+)", log)
        row.update(avg_dt_s=float(m.group(1)) if m else np.nan, log_flags=" | ".join(flags)[:300])
    except (OSError, ValueError, KeyError, IndexError) as e:
        row["error"] = repr(e)[:300]
    return row


def flag_run(job: tuple[Path, str, int]) -> dict:
    run_dir, scenario, tile = job
    r = load_run(tile_model_dir(run_dir, tile))
    over = over_limit(excess_above(r, float(r["peak"].max())))
    dist = cKDTree(r["bnd"]).query(np.column_stack([r["x"].ravel()[over], r["y"].ravel()[over]]))[0] / 1000
    zb = r["zb"].ravel()[over]
    base = np.abs(point_spikes(r["zsmax"], _sample(r["wet"])))
    at_over = np.abs(point_spikes(r["zsmax"], over))
    return {"scenario": scenario, "tile_id": tile, "n_over": int(over.size), "n_over_zb_ge_0": int((zb >= 0).sum()),
            "over_dist_km_median": float(np.median(dist)), "over_dist_km_max": float(dist.max()),
            "n_wet_zb_ge_0": int((r["wet"] & (r["zb"] >= 0)).sum()),
            "spike_abs_p99_m": float(np.nanquantile(base, 0.99)),
            "spike_abs_median_at_over_m": float(np.nanmedian(at_over)),
            "spike_abs_max_at_over_m": float(np.nanmax(at_over))}


def run_features(job: tuple[Path, str, int]) -> tuple[dict, dict | None]:
    run_dir, scenario, tile = job
    r = load_run(tile_model_dir(run_dir, tile))
    t, lv, peak, bnd = r["bzs"][:, 0], r["bzs"][:, 1:], r["peak"], r["bnd"]
    tree = cKDTree(bnd)
    nn_dist, nn = tree.query(bnd, k=2)
    jump_nn = np.abs(peak - peak[nn[:, 1]])
    bnd_cells = r["msk"] == BOUNDARY
    depth0 = np.where(np.isfinite(r["zs0"]) & bnd_cells, r["start"] - r["zb"], np.nan)
    spikes = spike_cells(r["zsmax"], over_limit(excess_above(r, float(peak.max()))))
    sample = _sample(r["wet"])
    rise = np.abs(np.diff(lv, axis=0) / np.diff(t)[:, None]).max() * FORCING_STEP_S
    features = {
        "scenario": scenario, "tile_id": tile, "n_spike_cells": int(spikes.size),
        "forcing_peak_max_m": float(peak.max()), "amp_max_m": float((lv.max(axis=0) - lv[0]).max()),
        "rise_max_m_per_10min": float(rise),
        "peak_jump_max_m": float(jump_nn.max()), "peak_jump_p99_m": float(np.quantile(jump_nn, 0.99)),
        "bnd_spacing_km": float(np.median(nn_dist[:, 1])) / 1000, "n_bnd_cells": int(bnd_cells.sum()),
        "bnd_dry_start_pct": 100 * float((bnd_cells & ~np.isfinite(r["zs0"])).sum()) / max(int(bnd_cells.sum()), 1),
        "bnd_depth_p05_m": float(np.nanquantile(depth0, 0.05)) if np.isfinite(depth0).any() else np.nan,
        "spike_le1_wet_nbr_pct": (100 * float((wet_neighbours(r["wet"], spikes) <= 1).mean())
                                  if spikes.size else np.nan),
        "wet_le1_wet_nbr_pct": 100 * float((wet_neighbours(r["wet"], sample) <= 1).mean()) if sample.size else np.nan}
    if not spikes.size:
        return features, None
    # A point's jump: the largest peak difference to the points within 2 spacings (along the ring or across a gap).
    nbrs = tree.query_ball_point(bnd, r=2.01 * float(np.median(nn_dist[:, 1])))
    jump = np.array([np.abs(peak[n] - peak[i]).max() for i, n in enumerate(nbrs)])
    near = tree.query(np.column_stack([r["x"].ravel()[spikes], r["y"].ravel()[spikes]]))[1]
    return features, {"scenario": scenario, "tile_id": tile, "n_spikes": int(spikes.size),
                      f"spike_near_jump_gt_{JUMP_M:g}": float((jump[near] > JUMP_M).mean()),
                      f"points_jump_gt_{JUMP_M:g}": float((jump > JUMP_M).mean()),
                      "spike_near_jump_median_m": float(np.median(jump[near])),
                      "points_jump_median_m": float(np.median(jump))}


def _flood_km2(dirs: dict[str, Path], scenarios: list[str]) -> pd.DataFrame:
    """Per run the tile's SFINCS flood area: matched + SFINCS-only area of any model variant."""
    out = []
    for s in scenarios:
        t = pd.read_csv(dirs[s] / "_analysis" / "variant_runs_per_tile.csv")
        t = t.assign(sfincs_flood_km2=t["matched_km2"] + t["sfincs_only_km2"])
        out.append(t.groupby("tile_id", as_index=False)["sfincs_flood_km2"].max().assign(scenario=s))
    return pd.concat(out)


def flagged_runs(runs: pd.DataFrame, stats: pd.DataFrame, dirs: dict[str, Path]) -> pd.DataFrame:
    m = stats.merge(runs, on=["scenario", "tile_id"])
    m["cell_km2"] = [float(inp["dx"]) * float(inp["dy"]) / 1e6
                     for inp in (read_inp(tile_model_dir(dirs[s], t)) for s, t in zip(m["scenario"], m["tile_id"]))]
    m = m.merge(_flood_km2(dirs, sorted(m["scenario"].unique())), on=["scenario", "tile_id"], how="left")
    m["over_land_km2"] = m["n_over_zb_ge_0"] * m["cell_km2"]
    m["over_land_pct_of_flood"] = 100 * m["over_land_km2"] / m["sfincs_flood_km2"]
    spiky = m["spike_abs_median_at_over_m"] >= SPIKY_RUN_M
    near = m["over_dist_km_max"] <= NEAR_BOUNDARY_KM
    m["kind"] = np.select([spiky & near, spiky], ["boundary spikes", "spikes, >1 km"], "smooth rise")
    return m


def _scenarios(runs: pd.DataFrame) -> list[str]:
    present = set(runs["scenario"])
    return [s for s in RP_TEST_SCENARIOS if s in present] + sorted(present - set(RP_TEST_SCENARIOS))


def tiles_flagged(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per tile flagged in any scenario; location of its largest excess over all of them."""
    flag = runs[runs["excess_tile_max_m"] > OVER_LIMIT_M]
    w = runs[runs["tile_id"].isin(flag["tile_id"].unique())].pivot(
        index="tile_id", columns="scenario", values=["forcing_peak_max_m", "excess_tile_max_m", "n_excess_tile_gt_0.5"])
    loc = flag.sort_values("excess_tile_max_m").groupby("tile_id").last()
    t = pd.DataFrame({"at_lon": loc["at_tile_lon"].round(2), "at_lat": loc["at_tile_lat"].round(2),
                      "at_bnd_km": loc["at_tile_bnd_km"].round(2), "at_zb_m": loc["at_tile_zb_m"].round(1)})
    scenarios = _scenarios(runs)
    for s in scenarios:
        t[f"forcing_peak_{s}_m"] = w[("forcing_peak_max_m", s)].round(1)
    for s in scenarios:
        t[f"excess_max_{s}_m"] = w[("excess_tile_max_m", s)].round(2)
    for s in scenarios:
        t[f"n_over_{s}"] = w[("n_excess_tile_gt_0.5", s)].fillna(0).astype(int)
    sort_by = "RP100" if "RP100" in scenarios else scenarios[0]
    return t.sort_values(f"excess_max_{sort_by}_m", ascending=False)


def _shares(df: pd.DataFrame, col: str, bins: list[float], flag: str) -> str:
    g = df.groupby(pd.cut(df[col], bins), observed=True)[flag].agg(["size", "sum", "mean"])
    return g.rename(columns={"size": "runs", "sum": "flagged", "mean": "share"}).round(2).to_string()


def summary(out_dir: Path) -> str:
    runs = pd.read_csv(out_dir / "runs.csv")
    flagged = pd.read_csv(out_dir / "flagged_runs.csv")
    features = pd.read_csv(out_dir / "features.csv")
    jumps = pd.read_csv(out_dir / "spike_vs_jump.csv")
    runs["flag"] = runs["excess_tile_max_m"] > OVER_LIMIT_M
    per_tile = runs[runs["flag"]].groupby("tile_id").size()
    lines = [f"runs: {runs.groupby('scenario').size().to_dict()}; SFINCS status != 0: {int((runs['status'] != 0).sum())}; "
             f"with log warnings: {int(runs['log_flags'].notna().sum())}",
             f"flagged runs (a wet cell > {OVER_LIMIT_M:g} m above the tile's highest forcing peak): "
             f"{int(runs['flag'].sum())} {runs[runs['flag']].groupby('scenario').size().to_dict()}; tiles {per_tile.size}, "
             f"in all {runs['scenario'].nunique()} scenarios {int((per_tile == runs['scenario'].nunique()).sum())}, "
             f"in one only {int((per_tile == 1).sum())}; "
             f"largest excess {runs['excess_tile_max_m'].max():.2f} m",
             "", "RP100: flagged share by the tile's highest forcing peak (m):",
             _shares(runs[runs["scenario"] == "RP100"], "forcing_peak_max_m", [-1, 1, 2, 4, 8, 30], "flag"),
             "", "flagged runs by kind:", flagged.groupby(["kind", "scenario"]).size().unstack(fill_value=0).to_string()]
    by_tile = flagged.groupby("tile_id")["kind"].agg(lambda k: "spikes" if (k != "smooth rise").any() else "smooth only")
    lines += [f"tiles with spike runs: {int((by_tile == 'spikes').sum())}; smooth rise only: "
              f"{sorted(by_tile[by_tile == 'smooth only'].index)}",
              f"over-limit cells per flagged run: median {flagged['n_over'].median():.0f}; distance to the nearest "
              f"boundary point median {flagged['over_dist_km_median'].median():.2f} km; runs with all within "
              f"{NEAR_BOUNDARY_KM:g} km: {int((flagged['over_dist_km_max'] <= NEAR_BOUNDARY_KM).sum())}",
              f"runs whose over-limit cells include land (zb >= 0): {int((flagged['n_over_zb_ge_0'] > 0).sum())}; "
              f"land cells {int(flagged['n_over_zb_ge_0'].sum())} of {int(flagged['n_over'].sum())}",
              "", "over-limit land as % of the tile's SFINCS flood area:",
              flagged["over_land_pct_of_flood"].describe(percentiles=[0.5, 0.9, 0.99]).round(3).to_string(),
              f"runs above 1 %: {int((flagged['over_land_pct_of_flood'] > 1).sum())}, tiles "
              f"{sorted(flagged.loc[flagged['over_land_pct_of_flood'] > 1, 'tile_id'].unique())}"]
    features["spiky"] = features["n_spike_cells"] > 0
    lines += ["", f"runs with spike cells (over-limit and spike): {int(features['spiky'].sum())} of {len(features)}"]
    for col, bins in (("amp_max_m", [-1, 1, 2, 4, 8, 30]), ("rise_max_m_per_10min", [0, 0.02, 0.05, 0.1, 0.2, 0.4, 5]),
                      ("peak_jump_max_m", [-0.01, 0.05, 0.1, 0.25, 0.5, 1, 20]),
                      ("bnd_dry_start_pct", [-0.01, 0, 1, 5, 20, 100]), ("bnd_depth_p05_m", [-1, 0.01, 0.1, 0.5, 1, 100])):
        lines += ["", f"share of runs with spike cells by {col}:", _shares(features, col, bins, "spiky")]
    lines += ["", f"spike cells with <= 1 wet 4-neighbour (flood edge): median over runs "
              f"{features.loc[features['spiky'], 'spike_le1_wet_nbr_pct'].median():.0f} % "
              f"(all wet cells: {features['wet_le1_wet_nbr_pct'].median():.1f} %)",
              f"spike cells next to a boundary point whose peak jumps > {JUMP_M:g} m: median over runs "
              f"{jumps[f'spike_near_jump_gt_{JUMP_M:g}'].median():.2f} (all points "
              f"{jumps[f'points_jump_gt_{JUMP_M:g}'].median():.3f}); runs where at least half do: "
              f"{int((jumps[f'spike_near_jump_gt_{JUMP_M:g}'] >= 0.5).sum())} of {len(jumps)}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("scan", "flagged", "features", "summarize"))
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--base-dir-name", help="scan this calibration run under paths.root (default: the RP test)")
    p.add_argument("--out-dir", type=Path, help="default <study>/rp_test_scan, or <study>/<base-dir-name>_scan")
    p.add_argument("--runs", nargs="*", help="scan only these runs, e.g. RP100/839 (default: every finished run)")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    default_name = SCAN_DIR_NAME if args.base_dir_name is None else f"{args.base_dir_name}_scan"
    out = args.out_dir or study_dir(args.config) / default_name
    out.mkdir(parents=True, exist_ok=True)
    dirs = run_dirs(args.config, args.base_dir_name)

    if args.stage == "scan":
        jobs = _jobs(dirs, args.runs)
        with ProcessPoolExecutor(args.workers) as ex:
            rows = pd.DataFrame(list(ex.map(scan_run, jobs, chunksize=4)))
        rows.to_csv(out / "runs.csv", index=False)
        print(f"{len(rows)} runs -> {out / 'runs.csv'}")
        if "error" in rows and rows["error"].notna().any():
            raise SystemExit(f"{int(rows['error'].notna().sum())} runs failed; see the error column")
    elif args.stage == "flagged":
        runs = pd.read_csv(out / "runs.csv")
        flag = runs[runs["excess_tile_max_m"] > OVER_LIMIT_M]
        jobs = [(dirs[s], s, int(t)) for s, t in zip(flag["scenario"], flag["tile_id"])]
        with ProcessPoolExecutor(args.workers) as ex:
            stats = pd.DataFrame(list(ex.map(flag_run, jobs)))
        stats.to_csv(out / "flag_stats.csv", index=False)
        flagged_runs(runs, stats, dirs).to_csv(out / "flagged_runs.csv", index=False)
        tiles_flagged(runs).to_csv(out / "tiles_flagged.csv")
        print(f"{len(stats)} flagged runs -> {out}")
    elif args.stage == "features":
        runs = pd.read_csv(out / "runs.csv")
        jobs = [(dirs[s], s, int(t)) for s, t in zip(runs["scenario"], runs["tile_id"])]
        with ProcessPoolExecutor(args.workers) as ex:
            pairs = list(ex.map(run_features, jobs, chunksize=4))
        pd.DataFrame([f for f, _ in pairs]).to_csv(out / "features.csv", index=False)
        pd.DataFrame([j for _, j in pairs if j is not None]).to_csv(out / "spike_vs_jump.csv", index=False)
        print(f"{len(pairs)} runs -> {out}")
    else:
        text = summary(out)
        (out / "summary.txt").write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
