"""Prototype what using RFA v2 as boundary forcing would take; nothing here changes the pipeline.

1. Coverage: distance from each coastline node (one per FES2022 cell on the DeltaDTM coastline, the
   eikonal seeds' support) to the nearest RFA point.
2. RP25/RP250: interpolation linear in ln(RP), checked by predicting RP20 from RP10/RP50 and RP200
   from RP100/RP500.
3. Smoothing: a Gaussian along-coast mean (great circle) of RP100 at SIGMAS_KM; the 99th percentile
   of neighbour jumps against the change it makes to the levels.
4. Hydrographs: production station hydrographs brought to the RFA level (local MSL) by shifting
   the whole series (as the volume cap and the SFINCS forcing use peak-relative shapes) or by
   rescaling only the positive surge (`scale_to_peak` on the product's tide window + negative surge).
Writes <study>/tables/feasibility_*.csv and figures/fig06_boundary.{png,pdf,txt}.

Usage:
    python studies/coastal_rfa/boundary_feasibility.py
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rfa  # noqa: E402
import rfa_data as rd  # noqa: E402
import rfa_figures as rf  # noqa: E402
import rfa_paths as sp  # noqa: E402

log = logging.getLogger(__name__)
COVERAGE_KM = (2.0, 5.0, 10.0, 25.0)
SIGMAS_KM = (1.0, 2.0, 5.0, 10.0)
PAIR_KM = 1.5
HYDROGRAPH_RPS = (10, 100, 1000)
STEP_HR = 1.0 / 6.0


def coverage(s: pd.DataFrame, support_km: pd.Series) -> pd.DataFrame:
    """Coastline nodes without an RFA point nearby, and RFA points (rivers, lagoons) far from our coastline."""
    nodes = s[s.is_node]
    return pd.DataFrame([{"threshold_km": t, "share_nodes_beyond": float((nodes.rfa_nearest_km > t).mean()),
                          "share_rfa_points_beyond": float((support_km > t).mean())} for t in COVERAGE_KM])


def interpolation_check(pts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lo, mid, hi in ((10, 20, 50), (100, 200, 500)):
        levels = pts[[rd.col("rfa", lo), rd.col("rfa", hi)]].to_numpy()
        pred = rfa.interp_ln_rp(levels, (lo, hi), (mid,))[:, 0]
        e = pred - pts[rd.col("rfa", mid)].to_numpy()
        rows.append({"predicted_rp": mid, "from": f"RP{lo}, RP{hi}", "median_m": np.median(e),
                     "p99_abs_m": np.quantile(np.abs(e), 0.99), "max_abs_m": np.abs(e).max()})
    return pd.DataFrame(rows)


def smoothing(pts: pd.DataFrame) -> pd.DataFrame:
    lon, lat = pts.lon.to_numpy(), pts.lat.to_numpy()
    v = pts[rd.col("rfa", 100)].to_numpy()
    tree = rfa.ball_tree(lon, lat)
    pairs = rfa.neighbour_pairs(lon, lat, PAIR_KM)
    i, j = pairs.i.to_numpy(), pairs.j.to_numpy()
    rows = [{"sigma_km": 0.0, "jump_p99_m": np.quantile(np.abs(v[i] - v[j]), 0.99),
             "jump_share_gt_0.25m": float((np.abs(v[i] - v[j]) > 0.25).mean()), "change_p50_m": 0.0,
             "change_p99_m": 0.0}]
    for sigma in SIGMAS_KM:
        sm = rfa.gaussian_smooth(tree, v, lon, lat, sigma)
        jump, change = np.abs(sm[i] - sm[j]), np.abs(sm - v)
        rows.append({"sigma_km": sigma, "jump_p99_m": np.quantile(jump, 0.99),
                     "jump_share_gt_0.25m": float((jump > 0.25).mean()), "change_p50_m": np.median(change),
                     "change_p99_m": np.quantile(change, 0.99)})
        log.info("smoothing sigma %.0f km done", sigma)
    return pd.DataFrame(rows)


def hydrographs(s: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Shift and rescale every product station hydrograph to the RFA level; measures and one example."""
    d = sp.product_dir()
    levels = pd.read_parquet(d / "levels.parquet", columns=["station_id", "mhws_m"])
    hyd = np.load(d / "hydrographs.npy", mmap_mode="r")
    parts = np.load(d / "surge_parts.npy", mmap_mode="r")
    ratios = np.load(d / "hydrograph_tide_ratios.npy", mmap_mode="r")
    target = rd.unique_ids(s).set_index("station_id")
    rows, example, best = [], {}, 0.0
    for row, (sid, mhws) in enumerate(zip(levels.station_id, levels.mhws_m)):
        if sid not in target.index or target.at[sid, "rfa_n"] == 0:
            continue
        for rp in HYDROGRAPH_RPS:
            k = rd.PRODUCT_RPS.index(rp)
            h = np.asarray(hyd[row, k], dtype=float)
            if not np.isfinite(h).all():
                continue
            shape, negative = np.asarray(parts[row, k, 0], float), np.asarray(parts[row, k, 1], float)
            base, a_old = rfa.split_hydrograph(h, shape, negative, float(ratios[row, k]) * mhws)
            prod_level, new_level = h.max(), float(target.at[sid, rd.col(f"rfa{rd.PRIMARY}_lmsl_pr", rp)])
            sc, a_new = rfa.rescaled(base, shape, new_level)
            sh = rfa.shifted(h, new_level)
            m = {"station_id": sid, "rp": rp, "production_m": prod_level, "rfa_m": new_level,
                 "a_old_m": a_old, "a_new_m": a_new,
                 "tide_above_target": bool(base.max() >= new_level)}
            for name, series in (("production", h), ("shifted", sh), ("rescaled", sc)):
                m.update({f"{name}_{key}": val for key, val in rfa.event_measures(series, STEP_HR).items()})
            rows.append(m)
            if rp == 100 and new_level - prod_level > best and a_old > 0.3 and new_level - prod_level < 1.5:
                best = new_level - prod_level
                example = {"station_id": sid, "production": h, "shifted": sh, "rescaled": sc}
    return pd.DataFrame(rows), example


def plot(s: pd.DataFrame, smooth: pd.DataFrame, hyd: pd.DataFrame, example: dict, out: Path) -> None:
    rf.apply_style()
    fig = rf.plt.figure(figsize=(rf.DOUBLE_COLUMN_MM / 25.4, 160 / 25.4))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.2, 1.0], hspace=0.35, wspace=0.4)
    ax = fig.add_subplot(grid[0, :], projection=rf.MAP_PROJ)
    nodes = s[s.is_node]
    rf.global_map(ax, nodes.lon, nodes.lat, (nodes.rfa_nearest_km > 5.0).astype(float), (0.0, 0.05, 0.1, 0.25, 0.5, 1.0),
                  "Oranges", extend="neither", label="Share of coastline nodes with no RFA point within 5 km",
                  stat="mean")
    rf.panel_letters(ax, "a", fontsize=9)
    ax = fig.add_subplot(grid[1, 0])
    ax.plot(smooth.sigma_km, smooth.jump_p99_m, color=rf.DATASET_STYLES["RFA v2"]["color"], marker="o", ms=3,
            label="jump (p99)")
    ax.plot(smooth.sigma_km, smooth.change_p99_m, color="#E69F00", ls="--", marker="D", ms=3,
            label="change (p99)")
    ax.set(xlabel="Smoothing σ (km)", ylabel="RP100 (m)", ylim=(0, None))
    ax.legend(frameon=False, fontsize=6.5, loc="center right")
    rf.panel_letters(ax, "b", fontsize=9)
    ax = fig.add_subplot(grid[1, 1])
    h = hyd[hyd.rp == 100]
    dl = h.rfa_m - h.production_m
    for name, style in (("shifted", {"color": "#E69F00", "ls": "--", "marker": "D"}),
                        ("rescaled", rf.DATASET_STYLES["RFA v2"])):
        b = rf.binned_median(dl, h[f"{name}_mean_level_m"] - h.production_mean_level_m, np.arange(-1.5, 1.6, 0.25))
        b = b[b.n >= 20]
        ax.fill_between(b.x, b.q25, b.q75, color=style["color"], alpha=0.15, lw=0)
        ax.plot(b.x, b["median"], color=style["color"], ls=style["ls"], marker=style["marker"], ms=3, label=name)
    ax.axhline(0, color="0.8", lw=0.5)
    ax.set(xlabel="RFA v2 − production RP100 (m)", ylabel="Change of the ±72 h mean level (m)")
    ax.legend(frameon=False, fontsize=6.5)
    rf.panel_letters(ax, "c", fontsize=9)
    ax = fig.add_subplot(grid[1, 2])
    if example:
        t = (np.arange(len(example["production"])) - len(example["production"]) // 2) * STEP_HR
        for name, style in (("production", rf.DATASET_STYLES["Production"]),
                            ("shifted", {"color": "#E69F00", "ls": "-."}), ("rescaled", rf.DATASET_STYLES["RFA v2"])):
            ax.plot(t, example[name], color=style["color"], ls=style["ls"], lw=0.8, label=name)
        ax.set(xlim=(-36, 36), xlabel="Hours from peak", ylabel="Level (m above local MSL)")
        ax.legend(frameon=False, fontsize=6.5)
    rf.panel_letters(ax, "d", fontsize=9, label=str(example.get("station_id", "")))
    rf.save_figure(fig, out)
    rf.plt.close(fig)
    rf.write_caption(out, [
        "Adopting RFA v2 needs coverage where its coastline misses ours, an along-coast smoothing of setup-class steps, "
        "and hydrographs rescaled in their surge rather than shifted as a whole.",
        "(a) Share of coastline nodes (one per FES2022 cell on the DeltaDTM coastline) with no RFA point within 5 km, "
        "per 1° cell. "
        + rf.CRS_NOTE,
        "(b) Gaussian along-coast smoothing of RFA RP100 (great-circle distance, cut at 3 σ): 99th percentile of the "
        "jump between neighbouring points (≤ 1.5 km; blue, solid) and of the change made to the levels (orange, dashed). "
        "σ = 0: unsmoothed.",
        "(c) Change of the mean level over the ±72 h production RP100 hydrograph at product stations when it is brought "
        "to the RFA v2 level (local MSL, MDT convention shift added) by a whole-series shift (orange, dashed) or by rescaling the positive surge "
        "(blue, solid); median and 25-75 % band per 0.25 m bin (≥ 20 stations).",
        "(d) One station's RP100 hydrograph: production (vermilion, dashed), shifted (orange, dash-dot), "
        "rescaled (blue, solid).",
        f"Production build: {sp.production_stamp()}.",
    ])


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tables = sp.study_dir() / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    s = rd.load_support()
    pts = rd.load_points(["lon", "lat", "outlier", "support_km", *[rd.col("rfa", rp) for rp in rfa.RFA_RPS]])
    coverage(s, pts.support_km).to_csv(tables / "feasibility_coverage.csv", index=False)
    pts = pts[~pts.outlier].reset_index(drop=True)
    interpolation_check(pts).to_csv(tables / "feasibility_rp_interpolation.csv", index=False)
    smooth = smoothing(pts)
    smooth.to_csv(tables / "feasibility_smoothing.csv", index=False)
    hyd, example = hydrographs(s)
    hyd.to_parquet(sp.data_dir() / "hydrograph_rescaling.parquet")
    summary = hyd.groupby("rp").agg(
        n=("station_id", "size"),
        tide_above_target=("tide_above_target", "mean"),
        amplitude_ratio_p50=("a_new_m", lambda a: (a / hyd.loc[a.index, "a_old_m"]).median()),
        shifted_mean_level_change_p50_m=("shifted_mean_level_m", lambda v: (v - hyd.loc[v.index, "production_mean_level_m"]).median()),
        rescaled_mean_level_change_p50_m=("rescaled_mean_level_m", lambda v: (v - hyd.loc[v.index, "production_mean_level_m"]).median()),
        shifted_excess_ratio_p50=("shifted_excess_m_h", lambda v: (v / hyd.loc[v.index, "rescaled_excess_m_h"]).median()))
    summary.to_csv(tables / "feasibility_hydrographs.csv")
    plot(s, smooth, hyd, example, sp.figures_dir() / "fig06_boundary")
    log.info("wrote tables and fig06")


if __name__ == "__main__":
    main()
