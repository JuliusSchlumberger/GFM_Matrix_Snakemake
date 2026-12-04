"""Plot the plausibility of the SFINCS calibration per tile: metrics, sweeps, attenuation requirement.

Writes metric_distributions, sweep_metrics, attenuation_curves, attenuation_profiles_<grouping>
and attenuation_predictability (.png + caption) and their tables. The attenuation analysis groups the
tiles of the capped eikonal variants by how their area CSI responds to the attenuation parameter and
compares the tile characteristics across the groups. Needs variant_runs_per_tile.csv and
variant_selection.json (compute_variant_metrics.py), variant_runs_solver.csv
(collect_solver_diagnostics.py), tile_drivers.csv (compute_tile_drivers.py) and
tile_selection_metadata.csv.

Usage:
    python plot_tile_plausibility.py [--base-dir-name sfincs_comparison]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
import matplotlib.patches
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score
from sklearn.model_selection import StratifiedKFold, permutation_test_score
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_paths import ANALYSIS_DIR, BASE_DIR_NAME, FIGURES_DIR, SELECTION_NAME  # noqa: E402
from calibration_results import DISPLAY_LABEL, best_runs  # noqa: E402
from collect_solver_diagnostics import SOLVER_NAME  # noqa: E402
from compute_tile_drivers import read_drivers  # noqa: E402
from flood_agreement import WET_THRESHOLD_M, metrics_from_counts  # noqa: E402
from gfm_config import read_figures_root, read_root  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from _figure_style import (  # noqa: E402
    DOUBLE_COLUMN_MM, GRID, INK, MM_PER_INCH, MUTED, apply_style, panel_letters, save_figure, write_caption,
)

FIG_WIDTH_IN = DOUBLE_COLUMN_MM / MM_PER_INCH
BASE_VARIANTS = ("bathtub", "bathtub_connected", "straight_line", "eikonal_uniform", "eikonal_landcover")
METRICS = (("CSI", "CSI"), ("HR", "Hit rate"), ("FAR", "False alarm ratio"))
DISTRIBUTION_PANELS = (*METRICS, ("core_s", "Core-seconds per tile\n(log scale)"))
TILE_PERCENTILES = (5, 25, 50, 75, 95)  # whiskers, box and median of the distribution boxes
BEST_PER_TILE = "best per tile"
SELECT_BY_TEXT = {"CSI": "area CSI", "CSI_pop": "population-weighted CSI", "bias": "|bias - 1|"}
# box fill and legend entry per run: Okabe-Ito reddish purple and bluish green, of equal weight and apart
# from the sweep figure's cap colours
DISTRIBUTION_STYLE = {"selected": ("#CC79A7", "One value for all tiles"),
                      BEST_PER_TILE: ("#009E73", "Best value per tile")}
DISTRIBUTION_DODGE = 0.2  # offset of a variant's two boxes from its row
# (variant without cap, panel header, x label); the "_cap" twin shares the panel
SWEEP_COLUMNS = (
    ("straight_line", "Straight line", "Attenuation rate (m/km)"),
    ("eikonal_uniform", "Eikonal, uniform rate", "Attenuation rate (m/km)"),
    ("eikonal_landcover", "Eikonal, land-cover rate", "Friction scale factor"),
)
SWEEP_METRICS = ("CSI", "HR", "FAR", "bias")
SWEEP_METRIC_LABELS = {"CSI": "CSI", "HR": "Hit rate", "FAR": "False alarm ratio", "bias": "Bias"}
SWEEP_METRIC_DEFINITIONS = {
    "CSI": "CSI = matched / (matched + model only + SFINCS only).",
    "HR": "Hit rate = matched / SFINCS flooded.",
    "FAR": "False alarm ratio = model only / model flooded.",
    "bias": "Bias = model flooded / SFINCS flooded; dotted line: no bias.",
}
SWEEP_STYLE = {False: ("#E69F00", False), True: ("#0072B2", True)}  # cap -> (colour, filled box)
MIN_UNION_PEOPLE = 100.0  # per-tile exposure metrics swing between 0 and 1 on a handful of people

ATTENUATION_VARIANTS = ("eikonal_uniform_cap", "eikonal_landcover_cap")
PARAMETER_LABELS = {"eikonal_uniform_cap": "Attenuation rate (m/km)", "eikonal_landcover_cap": "Friction scale factor"}
TIE_CSI = 0.005  # parameters within this of a tile's best CSI count as equally good
SAME_CSI = 0.01  # a tile prefers another value only if it gains at least this much CSI
STRONG_CSI = 0.05  # gain of a strong preference
RESPONSE_CLASSES = ("Strong lower", "Moderate lower", "Global value", "Moderate higher", "Strong higher")
RESPONSE_COLORS = dict(zip(RESPONSE_CLASSES, ("#0072B2", "#56B4E9", MUTED, "#E69F00", "#D55E00")))
GROUPINGS = {
    "best_group": "Best value, in groups of neighbouring grid values",
    "response": "Direction and size of the gain over the global value",
    "shape": "Shape of the CSI response (k-means)",
}
BEST_VALUE_GROUPS = 5  # the best-value grouping deals each grid into this many runs of neighbouring values
SHAPE_K_MAX = 6  # largest cluster count the gap statistic considers; k = 1 means no shape groups
GAP_REFERENCES = 20  # reference data sets of the gap statistic
HOLM_ALPHA = 0.05  # family-wise level of the Holm-corrected Kruskal-Wallis tests
MIN_GROUP_TILES = 10  # groups with fewer tiles are left out of the similarity assessment
TREE_DEPTH = 3
N_FOLDS = 5
N_PERMUTATIONS = 200
CLUSTER_SEED = 0
LINESTYLES = ("-", "--", "-.", ":", (0, (5, 1)), (0, (1, 1)))
# (column, label) of the tile characteristics compared across the groups
FEATURES = (
    ("river_pct", "River share (%)"),
    ("lake_pct", "Lake share (%)"),
    ("land_km2", "Land area (km2)"),
    ("land_pct", "Land share of tile (%)"),
    ("coast_density_km_per_km2", "Coastline per land area (km/km2)"),
    ("overtop_coast_pct", "Coastline below peak level (%)"),
    ("zone_land_pct", "Land in bathtub zone (%)"),
    ("zone_depth_m", "Bathtub depth in zone (m)"),
    ("reach_km", "Bathtub reach (km2 per km coast)"),
    ("enclosed_pct", "Bathtub zone behind a sill (%)"),
    ("friction_m_per_km", "Land-cover attenuation (m/km)"),
    ("peak_level_m", "Peak level (m)"),
    ("peak_level_spread_m", "Peak-level spread (m)"),
    ("surge_range_m", "Forcing range (m)"),
    ("surge_range_iqr_m", "Forcing-range variation, IQR (m)"),
    ("peak_hold_h", "Peak hold (h)"),
    ("abs_lat_deg", "Absolute latitude (deg)"),
)
FEATURE_LABELS = dict(FEATURES)


def _run_label(entry: dict, variant: str) -> str:
    extra = []
    if entry.get("parameter") is not None:
        extra.append(f"{'fsf' if 'landcover' in variant else 'rate'} {entry['parameter']:g}")
    return DISPLAY_LABEL[variant] + (f" ({', '.join(extra)})" if extra else "")



def _scored(per_tile: pd.DataFrame, key: str, min_union_km2: float) -> pd.DataFrame:
    g = per_tile[per_tile["run_key"] == key]
    union = g["matched_km2"] + g["model_only_km2"] + g["sfincs_only_km2"]
    return g[union >= min_union_km2]


def core_seconds(solver: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return the core-seconds of every run per tile (tile_id, run_key, core_s) and of SFINCS per tile.

    A flood-model solve runs on one core: its wall-clock time, the solve and writing its depth raster.
    SFINCS: 'Total time' of sfincs.log times the threads it used, model build excluded.
    """
    if "sfincs_threads" not in solver:
        raise SystemExit(f"{SOLVER_NAME} has no sfincs_threads: rerun collect_solver_diagnostics.py")
    sfincs = solver.groupby("tile_id")[["sfincs_s", "sfincs_threads"]].first()
    runs = solver[["tile_id", "run_key", "runtime_s"]].rename(columns={"runtime_s": "core_s"})
    return runs, (sfincs["sfincs_s"] * sfincs["sfincs_threads"]).dropna()


def distribution_table(per_tile: pd.DataFrame, core: pd.DataFrame, entries: dict, min_union_km2: float
                       ) -> pd.DataFrame:
    """Return one row per box: tile percentiles of CSI, hit rate, FAR and core-seconds, pooled scores.

    Boxes: each base variant at its selected run; each swept variant also at its best run per tile, the
    run with the highest area CSI on that tile (calibration_results.best_runs). Both boxes of a swept variant cover the tiles where any
    of its runs or SFINCS floods `min_union_km2` (csi_curves), the others the tiles where their run or
    SFINCS does. Pooled scores sum the area counts over the box's tiles; core_s_mean is the tile mean.
    """
    swept = {base for base, _, _ in SWEEP_COLUMNS}
    rows = []
    for v in (v for v in BASE_VARIANTS if v in entries):
        key = entries[v]["run_key"]
        head = {"variant": v, "run": "selected", "label": _run_label(entries[v], v), "run_key": key,
                "parameter": entries[v].get("parameter")}
        if v not in swept:
            rows.append((head, _scored(per_tile, key, min_union_km2)))
            continue
        curves = csi_curves(per_tile, v, min_union_km2)
        runs = per_tile[(per_tile["variant"] == v) & per_tile["tile_id"].isin(curves.index)]
        best = best_runs(runs, v, key).reset_index()
        rows.append((head, runs[runs["run_key"] == key]))
        rows.append(({"variant": v, "run": BEST_PER_TILE, "label": f"{DISPLAY_LABEL[v]} ({BEST_PER_TILE})",
                      "run_key": BEST_PER_TILE, "parameter": None}, runs.merge(best, on=["tile_id", "run_key"])))
    out = []
    for head, g in rows:
        g = g.merge(core, on=["tile_id", "run_key"], how="left")
        pooled = metrics_from_counts(g["matched_km2"].sum(), g["model_only_km2"].sum(), g["sfincs_only_km2"].sum())
        rec = {**head, "n_tiles": len(g)}
        for metric, _ in DISTRIBUTION_PANELS:
            vals = g[metric].dropna().to_numpy(dtype=float)
            q = np.percentile(vals, TILE_PERCENTILES) if len(vals) else np.full(len(TILE_PERCENTILES), np.nan)
            rec.update({f"{metric}_p{p}": float(x) for p, x in zip(TILE_PERCENTILES, q)})
        rec.update({f"{m}_pooled": float(pooled[m]) for m, _ in METRICS})
        rec["core_s_mean"] = float(g["core_s"].mean())
        out.append(rec)
    return pd.DataFrame(out)


def _seconds(x: float) -> str:
    return f"{x:.1f}" if x < 10 else f"{x:.0f}"


def _count_range(n: pd.Series) -> str:
    return f"{n.min()}" if n.min() == n.max() else f"{n.min()}-{n.max()}"


def _value_text(variant: str, parameter: float) -> str:
    return f"fsf {parameter:g}" if "landcover" in variant else f"{parameter:g} m/km"


def metric_distributions_caption(table: pd.DataFrame, sfincs_core_s: pd.Series, min_union_km2: float,
                                 select_by: str) -> list[str]:
    selected = table[table["run"] == "selected"].set_index("variant")
    best = table[table["run"] == BEST_PER_TILE].set_index("variant")
    gain = best["CSI_p50"] - selected.loc[best.index, "CSI_p50"]
    values = "; ".join(f"{DISPLAY_LABEL[v]}: {_value_text(v, selected.at[v, 'parameter'])}" for v in best.index)
    core = table["core_s_p50"].dropna()
    sfincs = sfincs_core_s.to_numpy(dtype=float)
    message = ("Per-tile agreement with SFINCS and computing cost: attenuating flooding lowers the false alarm "
               "ratio of every tile, at a small cost in hit rate")
    if len(gain):
        message += (f"; a parameter chosen per tile raises the median tile CSI by {gain.min():.2f}-{gain.max():.2f} "
                    "over one value for all tiles")
    message += f"; a model run costs a median {_seconds(core.min())}-{_seconds(core.max())} core-seconds per tile"
    if len(sfincs):
        message += f", SFINCS {np.median(sfincs):.0f}"
        q = np.percentile(sfincs, (5, 25, 75, 95))
        sfincs_line = (
            f"SFINCS, the reference, is not shown: {np.mean(sfincs):.0f} core-seconds per tile on average, median "
            f"{np.median(sfincs):.0f}, 5th, 25th, 75th and 95th percentiles {q[0]:.0f}, {q[1]:.0f}, {q[2]:.0f} and "
            f"{q[3]:.0f} (n = {len(sfincs)} tiles; 'Total time' of sfincs.log times the threads it used, model "
            "build excluded).")
    else:
        sfincs_line = "SFINCS, the reference, is not shown; no SFINCS run time is logged for these tiles."
    return [
        message + ".",
        f"Box: interquartile range, line: median, whiskers: 5-95 % across tiles where the run or SFINCS floods at "
        f"least {min_union_km2:g} km2 (n = {_count_range(table['n_tiles'])} per box); both boxes of a swept variant "
        "on the tiles where any of its runs or SFINCS floods that much. Grey diamond: (a-c) value pooled over the "
        "same tiles (area counts summed before scoring), (d) mean core-seconds, which sets the total computing of "
        "a global run.",
        "(a) CSI = matched / (matched + model only + SFINCS only); (b) hit rate = matched / SFINCS flooded; "
        f"(c) false alarm ratio = model only / model flooded; flooded: deeper than {WET_THRESHOLD_M:g} m. "
        "(d) Core-seconds = wall-clock time x cores: one solve on one core, including writing the depth raster.",
        "Purple boxes (the upper of a pair): one value for all tiles, the variant's selected run "
        "(variant_selection.json), chosen by "
        f"{SELECT_BY_TEXT.get(select_by, select_by)} pooled over all tiles ({values}); the bathtubs have no "
        "parameter. Green boxes (the lower): the best value per tile, on each tile the variant's run with the highest "
        "area CSI among its swept values, an upper bound for a parameter set per tile. No box uses the volume cap.",
        sfincs_line,
    ]


def plot_metric_distributions(table: pd.DataFrame, sfincs_core_s: pd.Series, min_union_km2: float,
                              select_by: str, out_path: Path) -> None:
    """Plot per-tile CSI, hit rate, FAR and core-seconds per variant: one value against the best per tile."""
    variants = list(dict.fromkeys(table["variant"]))
    row = {v: len(variants) - 1 - i for i, v in enumerate(variants)}  # first variant on top
    paired = (table["variant"].map(table["variant"].value_counts()) > 1).to_numpy()
    offset = np.where(paired, np.where(table["run"] == BEST_PER_TILE, -DISTRIBUTION_DODGE, DISTRIBUTION_DODGE), 0.0)
    ys = table["variant"].map(row).to_numpy(dtype=float) + offset
    fig, axes = plt.subplots(1, len(DISTRIBUTION_PANELS), figsize=(FIG_WIDTH_IN, max(2.4, 0.5 * len(variants) + 1.3)),
                             sharey=True, layout="constrained")
    for letter, ax, (metric, label) in zip("abcd", axes, DISTRIBUTION_PANELS):
        centre = "core_s_mean" if metric == "core_s" else f"{metric}_pooled"
        for y, r in zip(ys, table.to_dict("records")):
            stats = dict(zip(("whislo", "q1", "med", "q3", "whishi"), (r[f"{metric}_p{p}"] for p in TILE_PERCENTILES)))
            if np.isfinite(stats["med"]):
                ax.bxp([{**stats, "fliers": []}], positions=[y], vert=False, widths=0.32, patch_artist=True,
                       boxprops={"facecolor": DISTRIBUTION_STYLE[r["run"]][0], "edgecolor": INK, "linewidth": 0.6},
                       medianprops={"color": INK, "linewidth": 1.0}, whiskerprops={"color": INK, "linewidth": 0.6},
                       capprops={"color": INK, "linewidth": 0.6})
            ax.plot(r[centre], y, marker="D", color=MUTED, markersize=3.5, linestyle="none", zorder=4)
        if metric == "core_s":
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        elif metric == "HR":  # hit rates sit near 1; the 5 % whiskers stay above 0.5
            ax.set_xlim(0.5, 1)
            ax.set_xticks([0.5, 0.75, 1], ["0.5", "0.75", "1"])
            ax.set_xticks([0.625, 0.875], minor=True)
        else:
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
            ax.set_xticks([0.25, 0.75], minor=True)
        ax.set_xlabel(label)
        panel_letters(ax, letter, fontsize=8)
    axes[0].set_yticks(list(row.values()), [DISPLAY_LABEL[v] for v in row])
    axes[0].set_ylim(-0.6, len(variants) - 0.4)
    handles = [matplotlib.patches.Patch(facecolor=face, edgecolor=INK, linewidth=0.6, label=text)
               for face, text in DISTRIBUTION_STYLE.values()]
    handles.append(plt.Line2D([], [], color=MUTED, marker="D", markersize=3.5, linestyle="none",
                              label="Pooled (a-c), mean (d)"))
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=7)
    save_figure(fig, out_path)
    plt.close(fig)
    write_caption(out_path, metric_distributions_caption(table, sfincs_core_s, min_union_km2, select_by))
    print(f"Wrote {out_path}")


def _metrics_from_sums(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> dict[str, np.ndarray]:
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"CSI": tp / (tp + fp + fn), "HR": tp / (tp + fn), "FAR": fp / (tp + fp), "bias": (tp + fp) / (tp + fn)}


def sweep_table(per_tile: pd.DataFrame, min_union_km2: float) -> pd.DataFrame:
    """Return per swept run, weight and metric: per-tile quantiles and the pooled value.

    Per-tile quantiles over tiles where the run or SFINCS floods at least `min_union_km2`
    (area) or MIN_UNION_PEOPLE people; per-tile bias only where SFINCS floods. Pooled over all
    tiles, as the run selection.
    """
    swept = per_tile[per_tile["variant"].isin([v for col in SWEEP_COLUMNS for v in (col[0], f"{col[0]}_cap")])]
    tiles = np.sort(per_tile["tile_id"].unique())
    rows = []
    for (variant, parameter, key), g in swept.groupby(["variant", "parameter", "run_key"]):
        g = g.set_index("tile_id").reindex(tiles, fill_value=0.0)
        for weight, unit, threshold in (("area", "km2", min_union_km2), ("pop", "pop", MIN_UNION_PEOPLE)):
            counts = g[[f"matched_{unit}", f"model_only_{unit}", f"sfincs_only_{unit}"]].to_numpy(dtype=float)
            per = _metrics_from_sums(*counts.T)
            pooled = _metrics_from_sums(*counts.sum(axis=0))
            keep = counts.sum(axis=1) >= threshold
            for metric in SWEEP_METRICS:
                vals = per[metric][keep]
                vals = vals[np.isfinite(vals)]
                q = np.percentile(vals, [5, 25, 50, 75, 95]) if len(vals) else np.full(5, np.nan)
                rows.append({"variant": variant, "parameter": parameter, "run_key": key, "weight": weight,
                             "metric": metric, "n_tiles": len(vals),
                             **{f"tile_p{p}": v for p, v in zip((5, 25, 50, 75, 95), q)},
                             "pooled": float(pooled[metric])})
    return pd.DataFrame(rows)


def plot_sweep_metrics(table: pd.DataFrame, selected: dict[str, float], min_union_km2: float, select_by: str,
                       out_path: Path) -> None:
    """Plot CSI, hit rate, FAR and bias (rows) over each swept model's parameter values (columns), by area."""
    area = table[table["weight"] == "area"]
    bias_top = float(np.ceil(np.nanmax([2.0, area.loc[area["metric"] == "bias", "tile_p95"].max()])))
    fig, axes = plt.subplots(len(SWEEP_METRICS), len(SWEEP_COLUMNS), figsize=(FIG_WIDTH_IN, 6.8), sharex="col",
                             sharey="row", squeeze=False, layout="constrained")
    dodge = 0.2
    for i, metric in enumerate(SWEEP_METRICS):
        for j, (base, title, xlabel) in enumerate(SWEEP_COLUMNS):
            ax = axes[i, j]
            params = sorted(area.loc[area["variant"] == base, "parameter"].unique())
            pos = {p: k for k, p in enumerate(params)}
            if base in selected and selected[base] in pos:
                ax.axvspan(pos[selected[base]] - 0.45, pos[selected[base]] + 0.45, color=GRID, linewidth=0, zorder=0)
            for variant, shift in ((base, -dodge), (f"{base}_cap", dodge)):
                color, filled = SWEEP_STYLE[variant.endswith("_cap")]
                t = area[(area["variant"] == variant) & (area["metric"] == metric)]
                for r in t.itertuples():
                    x = pos[r.parameter] + shift
                    ax.bxp([{"med": r.tile_p50, "q1": r.tile_p25, "q3": r.tile_p75, "whislo": r.tile_p5,
                             "whishi": r.tile_p95, "fliers": []}], positions=[x], widths=0.32, patch_artist=True,
                           boxprops={"facecolor": color if filled else "white", "edgecolor": color, "linewidth": 0.6,
                                     "alpha": 0.9},
                           medianprops={"color": "black" if filled else color, "linewidth": 0.9},
                           whiskerprops={"color": color, "linewidth": 0.6}, capprops={"color": color, "linewidth": 0.6})
                    ax.plot(x, r.pooled, "D", color=INK, markersize=2.6, zorder=4)
            ax.set_xticks(range(len(params)))
            ax.set_xticklabels([f"{p:g}" if k % 2 == 0 else "" for k, p in enumerate(params)])
            ax.set_xlim(-0.6, len(params) - 0.4)
            if metric == "bias":
                ax.set_ylim(0, bias_top)
                ax.axhline(1, color=MUTED, linewidth=0.6, linestyle=":", zorder=1)
            else:
                ax.set_ylim(0, 1)
                ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
            if j == 0:
                ax.set_ylabel(SWEEP_METRIC_LABELS[metric])
            if i == len(SWEEP_METRICS) - 1:
                ax.set_xlabel(xlabel)
            panel_letters(ax, "abcdefghijkl"[i * len(SWEEP_COLUMNS) + j], fontsize=8, label=title if i == 0 else None)
    handles = [matplotlib.patches.Patch(facecolor=SWEEP_STYLE[cap][0] if SWEEP_STYLE[cap][1] else "white",
                                        edgecolor=SWEEP_STYLE[cap][0], label=label)
               for cap, label in ((False, "No volume cap"), (True, "Volume cap"))]
    handles.append(plt.Line2D([], [], color=INK, marker="D", markersize=2.6, linestyle="none",
                              label="Pooled over all tiles"))
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=7)
    save_figure(fig, out_path)
    plt.close(fig)
    n = {m: _count_range(area.loc[area["metric"] == m, "n_tiles"].astype(int)) for m in ("CSI", "bias")}
    sel = "; ".join(f"{title.lower()} {selected[base]:g}" for base, title, _ in SWEEP_COLUMNS if base in selected)
    rows = ("(a-c)", "(d-f)", "(g-i)", "(j-l)")
    write_caption(out_path, [
        "How agreement with SFINCS responds to each swept model's attenuation parameter: CSI, hit rate, false "
        "alarm ratio and bias of every run, per tile and pooled over all tiles, by flooded area.",
        "Box: interquartile range, line: median, whiskers: 5-95 % across tiles where the run or SFINCS floods at "
        f"least {min_union_km2:g} km2 (n = {n['CSI']} per run; bias only where SFINCS floods, n = {n['bias']}); "
        "open orange boxes without, filled blue boxes with the volume cap.",
        "Black diamond: value pooled over all tiles (area counts summed before scoring, as for the run "
        "selection); the boxes show its variability between tiles. Grey band: the selected value "
        f"({sel}), chosen by {SELECT_BY_TEXT.get(select_by, select_by)} pooled over all tiles.",
        " ".join(f"{r} {SWEEP_METRIC_DEFINITIONS[m]}" for r, m in zip(rows, SWEEP_METRICS)),
    ])
    print(f"Wrote {out_path}")


def _scored_all_runs(per_tile: pd.DataFrame, variant: str, min_union_km2: float) -> pd.DataFrame:
    # Tiles where any run of the variant or SFINCS floods min_union_km2, with every run of the variant.
    t = per_tile[per_tile["variant"] == variant]
    union = (t["matched_km2"] + t["model_only_km2"] + t["sfincs_only_km2"]).groupby(t["tile_id"]).transform("max")
    return t[union >= min_union_km2]


def csi_curves(per_tile: pd.DataFrame, variant: str, min_union_km2: float) -> pd.DataFrame:
    """Return area CSI per tile (rows) and parameter value (columns) of `variant`.

    Tiles where no run of the variant nor SFINCS floods `min_union_km2`, or a run lacks a CSI, are left out.
    """
    t = _scored_all_runs(per_tile, variant, min_union_km2)
    return t.pivot(index="tile_id", columns="parameter", values="CSI").sort_index(axis=1).dropna()


def _value_groups(grid: np.ndarray, n_groups: int = BEST_VALUE_GROUPS) -> list[np.ndarray]:
    return [g for g in np.array_split(np.asarray(grid, dtype=float), min(n_groups, len(grid))) if len(g)]


def _group_label(values: np.ndarray) -> str:
    return f"{values[0]:g}-{values[-1]:g}" if len(values) > 1 else f"{values[0]:g}"


def _response(gain: np.ndarray, best: np.ndarray, global_value: float) -> np.ndarray:
    side = np.where(best < global_value, "lower", "higher")
    size = np.where(gain >= STRONG_CSI, "Strong", "Moderate")
    return np.where(gain < SAME_CSI, "Global value", np.char.add(np.char.add(size, " "), side))


def gap_statistic(x: np.ndarray, k_max: int = SHAPE_K_MAX, n_ref: int = GAP_REFERENCES,
                  seed: int = CLUSTER_SEED) -> tuple[int, pd.DataFrame]:
    """Return the number of k-means clusters by the gap statistic, and the gap per k.

    Tibshirani, Walther & Hastie (2001), JRSS B 63, 411-423: Gap(k) = mean over reference sets of
    log W*(k) minus log W(k), W the within-cluster sum of squares; reference sets uniform over the
    box of the data's principal components; s = sd of the reference log W* x sqrt(1 + 1/n_ref).
    k by "firstSEmax" (the default of R's cluster::clusGap): the smallest k whose gap is within s of
    the first local maximum of the gap. k = 1 means the data show no clusters.
    """
    rng = np.random.default_rng(seed)
    centred = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    rotated = centred @ vt.T
    lo, hi = rotated.min(axis=0), rotated.max(axis=0)
    refs = [rng.uniform(lo, hi, size=rotated.shape) @ vt for _ in range(n_ref)]
    k_values = range(1, min(k_max, len(x) - 1) + 1)

    def log_w(data: np.ndarray, k: int) -> float:
        return float(np.log(KMeans(k, n_init=10, random_state=seed).fit(data).inertia_))

    rows = []
    for k in k_values:
        ref = np.array([log_w(r, k) for r in refs])
        rows.append({"k": k, "gap": ref.mean() - log_w(x, k), "s": ref.std() * np.sqrt(1 + 1 / n_ref)})
    table = pd.DataFrame(rows)
    gap, s = table["gap"].to_numpy(), table["s"].to_numpy()
    first_max = next((i for i in range(len(gap) - 1) if gap[i] >= gap[i + 1]), len(gap) - 1)
    k = int(table["k"][int(np.argmax(gap >= gap[first_max] - s[first_max]))])
    return k, table


def shape_clusters(curves: pd.DataFrame, global_value: float, k_max: int = SHAPE_K_MAX,
                   seed: int = CLUSTER_SEED) -> tuple[np.ndarray, int]:
    """Cluster the tiles by CSI(value) - CSI(global_value); return labels and k.

    k: gap_statistic, so k = 1 (every tile in one group) when the curves have no cluster
    structure. Clusters are numbered by the value at which their mean curve peaks, then by that
    peak, so cluster 1 asks for the lowest attenuation.
    """
    x = (curves.to_numpy() - curves[global_value].to_numpy()[:, None])
    k, _ = gap_statistic(x, k_max, seed=seed)
    fit = KMeans(k, n_init=10, random_state=seed).fit(x)
    centres = fit.cluster_centers_
    order = sorted(range(k), key=lambda c: (int(np.argmax(centres[c])), -float(centres[c].max())))
    rank = {c: i + 1 for i, c in enumerate(order)}
    return np.array([rank[c] for c in fit.labels_]), k


def attenuation_groups(curves: pd.DataFrame, global_value: float) -> pd.DataFrame:
    """Return per tile its best parameter value, CSI gain and three groupings (GROUPINGS).

    best_value: highest CSI; values within TIE_CSI of it are ties, settled towards `global_value`.
    gain: CSI at best_value minus CSI at global_value. best_group: best_value in BEST_VALUE_GROUPS groups of neighbouring
    grid values. response: direction of best_value from global_value, strong (gain >= STRONG_CSI) or
    moderate (>= SAME_CSI), else "Global value". shape: shape_clusters.
    """
    grid = curves.columns.to_numpy(dtype=float)
    csi = curves.to_numpy()
    best_csi = csi.max(axis=1)
    near = csi >= best_csi[:, None] - TIE_CSI
    best = grid[np.argmin(np.where(near, np.abs(np.log(grid / global_value))[None, :], np.inf), axis=1)]
    gain = best_csi - curves[global_value].to_numpy()
    groups = _value_groups(grid)
    label_of = {float(v): _group_label(g) for g in groups for v in g}
    shape, k = shape_clusters(curves, global_value)
    return pd.DataFrame({
        "tile_id": curves.index, "best_value": best, "csi_global": curves[global_value].to_numpy(),
        "csi_best": best_csi, "gain": gain, "at_grid_edge": np.isin(best, [grid[0], grid[-1]]),
        "best_group": [label_of[float(b)] for b in best],
        "response": _response(gain, best, global_value),
        "shape": [f"Shape {s} of {k}" for s in shape],
    })


def group_order(groups: pd.DataFrame, grouping: str, curves: pd.DataFrame) -> list[str]:
    """Return the groups of `grouping` from low to high attenuation."""
    present = set(groups[grouping])
    if grouping == "best_group":
        return [lbl for lbl in map(_group_label, _value_groups(curves.columns.to_numpy(dtype=float))) if lbl in present]
    if grouping == "response":
        return [r for r in RESPONSE_CLASSES if r in present]
    return sorted(present, key=lambda s: int(s.split()[1]))


def group_colors(order: list[str], grouping: str) -> dict[str, str]:
    if grouping == "response":
        return {g: RESPONSE_COLORS[g] for g in order}
    cmap = plt.get_cmap("viridis")
    return {g: cmap(i / max(1, len(order) - 1) * 0.9) for i, g in enumerate(order)}


def _rule_text(bounds: dict[str, list[float]]) -> str:
    parts = []
    for name, (lo, hi) in bounds.items():
        if np.isfinite(lo) and np.isfinite(hi):
            parts.append(f"{lo:.3g} < {name} <= {hi:.3g}")
        elif np.isfinite(lo):
            parts.append(f"{name} > {lo:.3g}")
        else:
            parts.append(f"{name} <= {hi:.3g}")
    return " and ".join(parts) or "all tiles"


def _leaf_rules(tree: DecisionTreeClassifier, names: list[str], x: np.ndarray, y: np.ndarray) -> list[dict]:
    # One row per leaf: its path as one interval per characteristic, tile count and (unweighted) group counts.
    t, classes = tree.tree_, tree.classes_
    leaves = tree.apply(x)
    rows = []

    def walk(node: int, bounds: dict[str, list[float]]) -> None:
        if t.children_left[node] == t.children_right[node]:
            counts = np.array([np.sum((leaves == node) & (y == c)) for c in classes])
            rows.append({"rule": _rule_text(bounds), "n_tiles": int(counts.sum()),
                         "dominant_group": str(classes[int(np.argmax(counts))]),
                         "dominant_share": float(counts.max() / counts.sum()),
                         "group_counts": "; ".join(f"{c}: {int(n)}" for c, n in zip(classes, counts) if n)})
            return
        name, thr = names[t.feature[node]], float(t.threshold[node])
        lo, hi = bounds.get(name, [-np.inf, np.inf])
        walk(t.children_left[node], {**bounds, name: [lo, min(hi, thr)]})
        walk(t.children_right[node], {**bounds, name: [max(lo, thr), hi]})

    walk(0, {})
    return sorted(rows, key=lambda r: -r["n_tiles"])


def holm(p: pd.Series) -> pd.Series:
    """Return Holm-adjusted p-values (Holm, 1979), NaN kept as NaN."""
    valid = p.dropna().sort_values()
    m = len(valid)
    adjusted = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * valid.to_numpy()))
    return pd.Series(adjusted, index=valid.index).reindex(p.index)


def similarity(labels: pd.Series, features: pd.DataFrame, n_permutations: int = N_PERMUTATIONS,
               seed: int = CLUSTER_SEED) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Compare the tile characteristics across the groups of one grouping.

    `labels` and `features` share the tile index; groups under MIN_GROUP_TILES tiles are dropped, a
    missing characteristic takes its median. Returns:
    profiles: per characteristic and group the median percentile rank among all tiles kept, plus
    Kruskal-Wallis H, p, Holm-corrected p over the characteristics and effect size
    epsilon2 = (H - k + 1) / (n - k) per characteristic.
    scores: balanced accuracy of a depth-TREE_DEPTH classification tree predicting the group
    (N_FOLDS-fold stratified cross-validation), its no-skill level 1 / k and the 95th percentile over
    label permutations; adjusted mutual information (AMI) between the groups and a k-means clustering
    of the percentile ranks into k clusters, with its permutation 95th percentile.
    rules: the leaves of the tree fitted on all tiles, largest first.
    """
    counts = labels.value_counts()
    keep = labels.isin(counts[counts >= MIN_GROUP_TILES].index)
    y, x = labels[keep], features.loc[labels.index[keep]]
    x = x.loc[:, x.notna().any()]
    x = x.fillna(x.median())
    ranks = x.rank(pct=True)
    groups = sorted(y.unique())
    k, n = len(groups), len(y)
    rows = []
    for col in x.columns:
        samples = [x.loc[y == g, col].to_numpy() for g in groups]
        h, p = kruskal(*samples) if k > 1 and np.ptp(x[col]) > 0 else (np.nan, np.nan)
        eps2 = (h - k + 1) / (n - k) if n > k else np.nan
        for g in groups:
            rows.append({"feature": col, "group": g, "n_tiles": int((y == g).sum()),
                         "median": float(x.loc[y == g, col].median()),
                         "median_rank": float(ranks.loc[y == g, col].median()),
                         "kruskal_h": h, "kruskal_p": p, "epsilon2": eps2})
    profiles = pd.DataFrame(rows)
    if len(profiles):
        p_holm = holm(profiles.drop_duplicates("feature").set_index("feature")["kruskal_p"])
        profiles["kruskal_p_holm"] = profiles["feature"].map(p_holm)
    scores = {"n_tiles": n, "n_groups": k, "groups": "; ".join(f"{g} ({int((y == g).sum())})" for g in groups),
              **dict.fromkeys(("tree_balanced_accuracy", "tree_no_skill", "tree_permutation_p95", "cluster_ami",
                               "cluster_ami_permutation_p95"), np.nan)}
    if k < 2:
        return profiles, scores, pd.DataFrame()
    rng = np.random.default_rng(seed)
    tree = DecisionTreeClassifier(max_depth=TREE_DEPTH, min_samples_leaf=max(5, n // 20), class_weight="balanced",
                                  random_state=seed)
    folds = min(N_FOLDS, int(y.value_counts().min()))
    acc, perm, _ = permutation_test_score(tree, x.to_numpy(), y.to_numpy(),
                                          cv=StratifiedKFold(folds, shuffle=True, random_state=seed),
                                          scoring="balanced_accuracy", n_permutations=n_permutations,
                                          random_state=seed)
    z = ranks.to_numpy()
    clusters = KMeans(k, n_init=10, random_state=seed).fit_predict((z - z.mean(axis=0)) / z.std(axis=0).clip(1e-12))
    ami = adjusted_mutual_info_score(y, clusters)
    ami_null = [adjusted_mutual_info_score(rng.permutation(y.to_numpy()), clusters) for _ in range(n_permutations)]
    scores.update({"tree_balanced_accuracy": float(acc), "tree_no_skill": 1.0 / k,
                   "tree_permutation_p95": float(np.percentile(perm, 95)),
                   "cluster_ami": float(ami), "cluster_ami_permutation_p95": float(np.percentile(ami_null, 95))})
    tree.fit(x.to_numpy(), y.to_numpy())
    rules = pd.DataFrame(_leaf_rules(tree, list(x.columns), x.to_numpy(), y.to_numpy()))
    return profiles, scores, rules


def _feature_name(col: str) -> str:
    label = FEATURE_LABELS.get(col, col).split(" (")[0]
    return label[0].lower() + label[1:]


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _decisive(profiles: pd.DataFrame, n: int) -> list[str]:
    # The characteristics that differ most across the groups (Kruskal-Wallis epsilon2), Holm-significant only.
    f = profiles.drop_duplicates("feature")
    return f[f["kruskal_p_holm"] < HOLM_ALPHA].sort_values("epsilon2", ascending=False)["feature"].head(n).tolist()


def _rule_with_labels(rule: str) -> str:
    for col in sorted(FEATURE_LABELS, key=len, reverse=True):
        label = FEATURE_LABELS[col]
        rule = re.sub(rf"\b{col}\b", label[0].lower() + label[1:], rule)
    return rule


def attenuation_interpretation(curves: dict[str, pd.DataFrame], groups: dict[str, pd.DataFrame],
                               profiles: pd.DataFrame, rules: pd.DataFrame, scores: pd.DataFrame) -> list[str]:
    """Return one caption line per variant: which tiles group together and the characteristics that decide it.

    Reads the outputs of `similarity` for the best-value and response groupings; percentile ranks are
    medians over a group's tiles (0.5 = the typical tile).
    """
    lines = []
    for v in curves:
        prof = profiles[profiles["variant"] == v]
        text = [f"Interpretation, {DISPLAY_LABEL[v]}:"]
        best = prof[prof["grouping"] == "best_group"]
        ranks = best.pivot(index="feature", columns="group", values="median_rank")
        order = [g for g in group_order(groups[v], "best_group", curves[v]) if g in ranks.columns]
        decisive = _decisive(best, 3)
        if decisive and len(order) > 1:
            lo, hi = order[0], order[-1]
            eps = best.drop_duplicates("feature").set_index("feature")["epsilon2"]
            low = [_feature_name(f) for f in decisive if ranks.at[f, lo] > ranks.at[f, hi]]
            high = [_feature_name(f) for f in decisive if ranks.at[f, lo] < ranks.at[f, hi]]
            sides = ([f"tiles with a low best value have high {_and(low)}"] if low else []) + (
                [f"tiles with a high best value have high {_and(high)}"] if high else [])
            text.append(
                "The characteristics that separate the best-value groups most are "
                + _and([f"{_feature_name(f)} (epsilon2 {eps[f]:.2f})" for f in decisive]) + ": " + "; ".join(sides)
                + f" (median percentile rank in the lowest-value group, {lo}, against the highest, {hi}: "
                + "; ".join(f"{_feature_name(f)} {ranks.at[f, lo]:.2f} against {ranks.at[f, hi]:.2f}" for f in decisive)
                + ").")
        elif not decisive:
            text.append("No tile characteristic differs between the best-value groups after Holm's correction.")
        resp = prof[prof["grouping"] == "response"]
        rr = resp.pivot(index="feature", columns="group", values="median_rank")
        n_of = resp.drop_duplicates("group").set_index("group")["n_tiles"]
        decisive_r = _decisive(resp, 4)
        parts = []
        for group, who in (("Strong lower", "gain most from less attenuation"),
                           ("Strong higher", "gain most from more attenuation"),
                           ("Global value", "do as well at the global value as anywhere")):
            if group not in rr.columns:
                continue
            traits = [f"{'high' if rr.at[f, group] > 0.5 else 'low'} {_feature_name(f)} ({rr.at[f, group]:.2f})"
                      for f in decisive_r if abs(rr.at[f, group] - 0.5) >= 0.1]
            if traits:
                parts.append(f"tiles that {who} ('{group}', n = {int(n_of[group])}) have {_and(traits)}")
        if parts:
            sentence = "; ".join(parts)
            text.append(sentence[0].upper() + sentence[1:] + " (median percentile ranks).")
        strong = [g for g in ("Strong lower", "Strong higher") if g in rr.columns]
        both = [f for f in decisive_r if len(strong) == 2
                and all(abs(rr.at[f, g] - 0.5) >= 0.1 for g in strong)
                and (rr.at[f, strong[0]] > 0.5) == (rr.at[f, strong[1]] > 0.5)]
        if both:
            names = _and([_feature_name(f) for f in both])
            text.append(f"{names[0].upper() + names[1:]} {'marks' if len(both) == 1 else 'mark'} whether a tile moves "
                        "off the global value rather than in which direction: both strong groups lie on the same side "
                        "of the typical tile.")
        r = rules[(rules["variant"] == v) & (rules["grouping"] == "response")] if len(rules) else rules
        if len(r):
            r = r[(r["dominant_group"] != "Global value") & (r["n_tiles"] >= MIN_GROUP_TILES)]
        if len(r):
            leaf = r.loc[r["dominant_share"].idxmax()]
            base = n_of.get(leaf["dominant_group"], np.nan) / n_of.sum()
            text.append(f"The classification tree's purest combination for a group off the global value: "
                        f"{_rule_with_labels(leaf['rule'])} ({int(leaf['n_tiles'])} tiles, "
                        f"{leaf['dominant_share']:.0%} '{leaf['dominant_group']}' against {base:.0%} of all tiles; "
                        "attenuation_rules.csv).")
        s = scores[(scores["variant"] == v) & (scores["grouping"] == "response")]
        if len(s) and np.isfinite(s["tree_balanced_accuracy"].iloc[0]):
            acc, none, p95 = s[["tree_balanced_accuracy", "tree_no_skill", "tree_permutation_p95"]].iloc[0]
            text.append(f"Together the characteristics predict the response group "
                        f"{'better than chance' if acc > p95 else 'no better than chance'} (balanced accuracy "
                        f"{acc:.2f}, {none:.2f} without skill, {p95:.2f} the 95th percentile of permuted labels)"
                        + (": they shift the odds, but tiles alike in them often respond differently, too weakly "
                           "to set a value per tile from them." if acc < 0.5 else "."))
        lines.append(" ".join(text))
    return lines


def plot_attenuation_curves(curves: dict[str, pd.DataFrame], groups: dict[str, pd.DataFrame],
                            global_values: dict[str, float], interpretation: list[str], out_path: Path) -> None:
    """Plot the median CSI response of each group, one row per grouping, one column per variant."""
    variants = list(curves)
    fig, axes = plt.subplots(len(GROUPINGS), len(variants), figsize=(FIG_WIDTH_IN, 2.7 * len(GROUPINGS)),
                             squeeze=False, sharey=True, layout="constrained")
    for j, v in enumerate(variants):
        grid = curves[v].columns.to_numpy(dtype=float)
        delta = curves[v].sub(curves[v][global_values[v]], axis=0)
        for i, grouping in enumerate(GROUPINGS):
            ax = axes[i, j]
            order = group_order(groups[v], grouping, curves[v])
            colors = group_colors(order, grouping)
            for n, g in enumerate(order):
                d = delta.loc[groups[v].set_index("tile_id")[grouping].eq(g).reindex(delta.index)]
                q = d.quantile([0.25, 0.5, 0.75]).to_numpy()
                ax.fill_between(grid, q[0], q[2], color=colors[g], alpha=0.15, linewidth=0)
                ax.plot(grid, q[1], color=colors[g], linestyle=LINESTYLES[n % len(LINESTYLES)], linewidth=1.1,
                        marker="o", markersize=2.2, label=f"{g} (n = {len(d)})")
            ax.axvline(global_values[v], color=MUTED, linewidth=0.6, linestyle=":")
            ax.axhline(0, color=GRID, linewidth=0.6, zorder=0)
            ax.set_xscale("log")
            ax.set_xticks(grid[::2])
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda val, _: f"{val:g}"))
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
            if j == 0:
                ax.set_ylabel("CSI minus CSI at\nglobal value")
            ax.set_xlabel(PARAMETER_LABELS.get(v, "Parameter"))
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), frameon=False, fontsize=5.5, ncol=2,
                      handlelength=2.2, columnspacing=1.0)
            label = DISPLAY_LABEL[v].replace(" + volume cap", "") if i == 0 else None
            panel_letters(ax, "abcdefgh"[i * len(variants) + j], fontsize=8, label=label)
    save_figure(fig, out_path)
    plt.close(fig)
    shares, shapes = [], []
    for v in variants:
        g = groups[v]
        shares.append(f"{DISPLAY_LABEL[v]}: {100 * np.mean(g['gain'] < SAME_CSI):.0f} % of {len(g)} tiles gain less "
                      f"than {SAME_CSI} CSI away from the global value {global_values[v]:g}, "
                      f"{100 * np.mean(g['gain'] >= STRONG_CSI):.0f} % gain at least {STRONG_CSI}")
        k = int(g["shape"].iloc[0].rsplit(" ", 1)[-1])
        shapes.append(f"{DISPLAY_LABEL[v]} k = {k}" + (
            " (no cluster structure)" if k == 1 else
            " (gap still rising at the largest k tried: gradual variation rather than separate groups)"
            if k == SHAPE_K_MAX else ""))
    write_caption(out_path, [
        "; ".join(shares) + ".",
        "Each line: median over the tiles of a group of the area CSI at each parameter value minus the CSI at the "
        "variant's global (selected) value (dotted vertical line); band: interquartile range. Colour and line "
        "style mark the group; n: tiles in the group.",
        "Rows group the same tiles three ways. (a, b) "
        + GROUPINGS["best_group"] + f" ({BEST_VALUE_GROUPS} groups of equal size): the value of highest CSI (values within {TIE_CSI} CSI of it count as "
        "ties, settled towards the global value). (c, d) " + GROUPINGS["response"]
        + f": strong = gain of at least {STRONG_CSI} CSI at the tile's best value, moderate = at least {SAME_CSI}, "
        "'Global value' = less. (e, f) " + GROUPINGS["shape"] + ": k-means on the curves (CSI minus CSI at the "
        f"global value), k from 1-{SHAPE_K_MAX} by the gap statistic (Tibshirani et al., 2001; k = 1: no "
        "cluster structure, one group); shapes numbered from the lowest to the highest value at which the "
        "cluster's mean curve peaks. Gap statistic: " + "; ".join(shapes) + " (attenuation_shape_gap.csv).",
        "Tiles: where any run of the variant or SFINCS floods at least the minimum union area. Both variants "
        "with the storm-volume cap.",
        *interpretation,
    ])
    print(f"Wrote {out_path}")


def plot_attenuation_profiles(profiles: dict[str, pd.DataFrame], orders: dict[str, list[str]],
                              grouping: str, out_path: Path) -> None:
    """Plot the median percentile rank of every tile characteristic per group, one panel per variant."""
    variants = list(profiles)
    fig, axes = plt.subplots(1, len(variants), figsize=(FIG_WIDTH_IN, 0.2 * len(FEATURES) + 1.3), squeeze=False,
                             layout="constrained")
    image = None
    tops = []
    for j, v in enumerate(variants):
        ax = axes[0, j]
        p = profiles[v]
        order = [g for g in orders[v] if g in set(p["group"])]
        feats = [f for f, _ in FEATURES if f in set(p["feature"])]
        m = p.pivot(index="feature", columns="group", values="median_rank").reindex(index=feats, columns=order)
        first = p.drop_duplicates("feature").set_index("feature")
        eps = first["epsilon2"].reindex(feats)
        sig = first["kruskal_p_holm"].reindex(feats) < HOLM_ALPHA
        image = ax.imshow(m.to_numpy(), cmap="cividis", vmin=0, vmax=1, aspect="auto")
        for (r, c), val in np.ndenumerate(m.to_numpy()):
            if np.isfinite(val):
                ax.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=5.5,
                        color="white" if val < 0.55 else INK)
        ax.set_xticks(range(len(order)), [g.replace(" of ", "/").replace("Shape ", "S") for g in order], fontsize=6)
        ax.set_yticks(range(len(feats)), [(f"{FEATURE_LABELS[f]}  " if j == 0 else "")
                                          + f"({e:.2f}{'*' if ok else ''})" for f, e, ok in zip(feats, eps, sig)],
                      fontsize=6)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("Group, low to high attenuation")
        panel_letters(ax, "ab"[j], fontsize=8, label=DISPLAY_LABEL[v].replace(" + volume cap", ""))
        top = eps.sort_values(ascending=False).head(3)
        tops.append(f"{DISPLAY_LABEL[v]}: " + ", ".join(f"{FEATURE_LABELS[f].split(' (')[0].lower()} ({e:.2f})"
                                                        for f, e in top.items()))
    fig.colorbar(image, ax=axes[0, :], shrink=0.6, label="Median percentile rank in group")
    save_figure(fig, out_path)
    plt.close(fig)
    write_caption(out_path, [
        "The tile characteristics that separate the groups most (Kruskal-Wallis effect size epsilon2 in brackets): "
        + "; ".join(tops) + ".",
        f"Groups: {GROUPINGS[grouping].lower()} (attenuation_curves). Cell: median, over the tiles of the group, "
        "of the characteristic's percentile rank among all tiles analysed (0.5 = typical tile, near 0 or 1 = the "
        f"group sits at one end); groups of fewer than {MIN_GROUP_TILES} tiles left out.",
        "Bracket after each characteristic: epsilon2 = (H - k + 1) / (n - k) of a Kruskal-Wallis test across the "
        "k groups (0 = no difference; about 0.01 small, 0.06 medium, 0.14 large); * = the difference holds "
        f"at a family-wise {HOLM_ALPHA:g} level after Holm's correction over the characteristics. Exploratory: "
        "the characteristics are correlated and three groupings are tested.",
        "Characteristics over the land the tile scores: river and lake share; land area and land share of the "
        "tile; coastline length per land area; coastline cells below the median boundary peak level; bathtub "
        "zone (land below that level connected to the open sea) as share of the land, its median depth below "
        "the peak level, its area per km of coastline and its share behind a sill of at least 0.2 m; median "
        "unscaled land-cover attenuation in the zone. Forcing: median peak level and its along-coast range; "
        "median over boundary points of the hydrograph range and its interquartile range; median longest time "
        "in the top 20 % of the range; absolute latitude of the tile centre.",
    ])
    print(f"Wrote {out_path}")


def plot_attenuation_predictability(scores: pd.DataFrame, out_path: Path) -> None:
    """Plot how well the tile characteristics predict each grouping, against chance."""
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH_IN, 2.4), layout="constrained")
    variants = list(dict.fromkeys(scores["variant"]))
    colors = dict(zip(variants, ("#0072B2", "#CC79A7")))
    markers = dict(zip(variants, ("o", "s")))
    x = {g: i for i, g in enumerate(GROUPINGS)}
    for ax, (col, null, label) in zip(axes, (
            ("tree_balanced_accuracy", "tree_permutation_p95", "Tree balanced accuracy (cross-validated)"),
            ("cluster_ami", "cluster_ami_permutation_p95", "Adjusted mutual information"))):
        for k, v in enumerate(variants):
            s = scores[scores["variant"] == v]
            pos = np.array([x[g] for g in s["grouping"]]) + (k - 0.5) * 0.25
            ax.plot(pos, s[col], linestyle="none", marker=markers[v], color=colors[v], markersize=4,
                    label=DISPLAY_LABEL[v].replace(" + volume cap", ""))
            ax.plot(pos, s[null], linestyle="none", marker="_", color=colors[v], markersize=9, markeredgewidth=1.2)
            if col == "tree_balanced_accuracy":
                ax.plot(pos, s["tree_no_skill"], linestyle="none", marker="_", color=MUTED, markersize=9,
                        markeredgewidth=1.2)
        ax.set_xticks(range(len(GROUPINGS)), ["Best value", "Response", "Shape"])
        ax.set_xlim(-0.6, len(GROUPINGS) - 0.4)
        ax.set_ylim(0, 1 if col == "tree_balanced_accuracy" else max(0.2, float(scores[col].max()) * 1.3))
        ax.set_ylabel(label)
        ax.set_xlabel("Grouping")
    for ax, letter in zip(axes, "ab"):
        panel_letters(ax, letter, fontsize=8)
    axes[0].legend(loc="upper right", frameon=False, fontsize=6)
    save_figure(fig, out_path)
    plt.close(fig)
    lines = [f"{DISPLAY_LABEL[r.variant]}, {r.grouping}: accuracy {r.tree_balanced_accuracy:.2f} (no skill "
             f"{r.tree_no_skill:.2f}, permutation 95 % {r.tree_permutation_p95:.2f}), AMI {r.cluster_ami:.3f} "
             f"(permutation 95 % {r.cluster_ami_permutation_p95:.3f}), {r.n_tiles} tiles in {r.n_groups} groups"
             for r in scores.itertuples()]
    best = scores.loc[(scores["tree_balanced_accuracy"] - scores["tree_permutation_p95"]).idxmax()]
    write_caption(out_path, [
        f"The tile characteristics predict the attenuation group best for {DISPLAY_LABEL[best.variant].lower()} "
        f"grouped by {best.grouping}: balanced accuracy {best.tree_balanced_accuracy:.2f} against "
        f"{best.tree_no_skill:.2f} without skill.",
        f"(a) Marker: balanced accuracy of a classification tree (depth {TREE_DEPTH}, leaves of at least 5 % of "
        f"the tiles, classes weighted equally) predicting each tile's group from its characteristics, "
        f"{N_FOLDS}-fold stratified cross-validation. Grey dash: no skill (1 / number of groups); coloured dash: "
        f"95th percentile over {N_PERMUTATIONS} permutations of the groups. (b) Marker: adjusted mutual "
        "information between the groups and a k-means clustering of the characteristics' percentile ranks into "
        "as many clusters (0 = unrelated, 1 = identical); dash: permutation 95th percentile.",
        "A marker above its coloured dash: tiles with similar characteristics share an attenuation requirement "
        "more than chance; the tree rules (attenuation_rules.csv) name the combinations.",
        "; ".join(lines) + ".",
    ])
    print(f"Wrote {out_path}")


def attenuation_analysis(per_tile: pd.DataFrame, entries: dict, features: pd.DataFrame, min_union_km2: float,
                         fig_dir: Path, variants: tuple[str, ...] = ATTENUATION_VARIANTS,
                         n_permutations: int = N_PERMUTATIONS) -> None:
    """Group the tiles by their CSI response to the attenuation parameter and compare their characteristics."""
    variants = tuple(v for v in variants if v in entries
                     and per_tile.loc[per_tile["variant"] == v, "parameter"].nunique() > 2)
    if not variants:
        print("no swept capped eikonal variant: no attenuation figures")
        return
    features = features.set_index("tile_id")[[f for f, _ in FEATURES if f in features.columns]]
    curves, groups, global_values = {}, {}, {}
    for v in variants:
        global_values[v] = float(entries[v]["parameter"])
        c = csi_curves(per_tile, v, min_union_km2)
        curves[v] = c[c.index.isin(features.index)]
        groups[v] = attenuation_groups(curves[v], global_values[v])
    pd.concat([g.assign(variant=v) for v, g in groups.items()]).to_csv(fig_dir / "attenuation_groups.csv", index=False)
    pd.concat([gap_statistic(c.to_numpy() - c[global_values[v]].to_numpy()[:, None])[1].assign(variant=v)
               for v, c in curves.items()]).to_csv(fig_dir / "attenuation_shape_gap.csv", index=False)
    all_scores, all_profiles, all_rules = [], [], []
    for grouping in GROUPINGS:
        profiles, orders = {}, {}
        for v in variants:
            labels = groups[v].set_index("tile_id")[grouping]
            profiles[v], scores, rules = similarity(labels, features, n_permutations)
            orders[v] = group_order(groups[v], grouping, curves[v])
            all_scores.append({"variant": v, "grouping": grouping, **scores})
            all_profiles.append(profiles[v].assign(variant=v, grouping=grouping))
            all_rules.append(rules.assign(variant=v, grouping=grouping))
        plot_attenuation_profiles(profiles, orders, grouping, fig_dir / f"attenuation_profiles_{grouping}.png")
    scores, profile_table, rule_table = pd.DataFrame(all_scores), pd.concat(all_profiles), pd.concat(all_rules)
    scores.to_csv(fig_dir / "attenuation_similarity.csv", index=False)
    profile_table.to_csv(fig_dir / "attenuation_profiles.csv", index=False)
    rule_table.to_csv(fig_dir / "attenuation_rules.csv", index=False)
    plot_attenuation_curves(curves, groups, global_values,
                            attenuation_interpretation(curves, groups, profile_table, rule_table, scores),
                            fig_dir / "attenuation_curves.png")
    plot_attenuation_predictability(scores, fig_dir / "attenuation_predictability.png")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(scores.round(3).to_string(index=False))


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(repo_root / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--base-dir-name", default=BASE_DIR_NAME)
    parser.add_argument("--min-union-km2", type=float, default=1.0,
                        help="score only tiles where the run or SFINCS floods at least this area")
    parser.add_argument("--tile-ids-file", default=None,
                        help="restrict every plot to these tiles, e.g. the same set across base dirs "
                             "for comparability (default: every tile with a result)")
    args = parser.parse_args()
    apply_style()

    root = read_root(Path(args.config))
    analysis = root / args.base_dir_name / ANALYSIS_DIR
    fig_dir = read_figures_root(Path(args.config)) / FIGURES_DIR / args.base_dir_name
    fig_dir.mkdir(parents=True, exist_ok=True)
    selection = json.loads((analysis / SELECTION_NAME).read_text())
    entries = selection["variants"]
    per_tile = pd.read_csv(analysis / "variant_runs_per_tile.csv")
    if args.tile_ids_file:
        ids = Path(args.tile_ids_file).read_text().split()
        per_tile = per_tile[per_tile["tile_id"].astype(str).isin(ids)]

    core, sfincs_core_s = core_seconds(pd.read_csv(analysis / SOLVER_NAME))
    out = fig_dir / "metric_distributions.png"
    table = distribution_table(per_tile, core, entries, args.min_union_km2)
    table.to_csv(out.with_suffix(".csv"), index=False)
    plot_metric_distributions(table, sfincs_core_s[sfincs_core_s.index.isin(per_tile["tile_id"])],
                              args.min_union_km2, selection.get("select_by", "CSI"), out)
    sweep = sweep_table(per_tile, args.min_union_km2)
    if not sweep.empty:
        sweep.to_csv(fig_dir / "sweep_metrics.csv", index=False)
        selected = {base: float(entries[base]["parameter"]) for base, _, _ in SWEEP_COLUMNS
                    if entries.get(base, {}).get("parameter") is not None}
        plot_sweep_metrics(sweep, selected, args.min_union_km2, selection.get("select_by", "CSI"),
                           fig_dir / "sweep_metrics.png")


    meta = pd.read_csv(analysis / "tile_selection_metadata.csv", usecols=["tile_id", "lat"])
    features = read_drivers(analysis).merge(
        meta.assign(abs_lat_deg=meta["lat"].abs())[["tile_id", "abs_lat_deg"]], on="tile_id", how="left")
    attenuation_analysis(per_tile, entries, features, args.min_union_km2, fig_dir)


if __name__ == "__main__":
    main()
