"""Plot the plausibility of the SFINCS calibration per tile: metrics, sweeps, attenuation requirement.

Writes metric_distributions, extent_csi, choice_gains, sweep_metrics, attenuation_curves, attenuation_profiles_<grouping>
and attenuation_predictability (.png + caption) and their tables. The attenuation analysis groups the
tiles of the capped eikonal variants by how their area CSI responds to the attenuation parameter and
compares the tile characteristics across the groups. Needs variant_runs_per_tile.csv and
variant_selection.json (compute_variant_metrics.py), variant_runs_solver.csv
(collect_solver_diagnostics.py), the tiles' calibration_result.json (depth errors), tile_drivers.csv (compute_tile_drivers.py) and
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
from scipy.stats import kruskal, spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score
from sklearn.model_selection import StratifiedKFold, permutation_test_score
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_paths import ANALYSIS_DIR, BASE_DIR_NAME, FIGURES_DIR, SELECTION_NAME  # noqa: E402
from calibration_results import DISPLAY_LABEL, SHORT_LABEL, SHORT_LABEL_TEXT, best_runs, load_results  # noqa: E402
from collect_solver_diagnostics import SOLVER_NAME  # noqa: E402
from compute_tile_drivers import read_drivers  # noqa: E402
from flood_agreement import DEPTH_ERROR_KEYS, DEPTH_ERROR_METRICS, WET_THRESHOLD_M  # noqa: E402
from gfm_config import read_figures_root, read_root  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from figure_style import (  # noqa: E402
    DOUBLE_COLUMN_MM, GRID, INK, MM_PER_INCH, MUTED, apply_style, panel_letters, save_figure, write_caption,
)

FIG_WIDTH_IN = DOUBLE_COLUMN_MM / MM_PER_INCH
BASE_VARIANTS = ("bathtub", "bathtub_connected", "straight_line", "eikonal_uniform", "eikonal_landcover")
METRICS = (("CSI", "CSI"), ("EB", "Error bias"))
DEPTH_METRICS = (("MAE_m", "Depth MAE (m)"), ("RMSE_m", "Depth RMSE (m)"))
SCORE_PANELS = (*METRICS, *DEPTH_METRICS)
# In the tables only: mean depth error, model - SFINCS (m), and the share of the both-flooded area the model floods deeper
DEPTH_SIGN_METRICS = ("ME_m", "deeper_pct")
TABLE_METRICS = (*(m for m, _ in SCORE_PANELS), *DEPTH_SIGN_METRICS)
TILE_PERCENTILES = (5, 25, 50, 75, 95)  # per-tile percentiles in metric_distributions.csv
SELECT_BY_TEXT = {"CSI": "area CSI", "CSI_pop": "population-weighted CSI", "bias": "|bias - 1|"}
# (case, legend text, colour, marker) of the choice-gain figure: Okabe-Ito, apart from the baseline's black
GAIN_CASES = (("best", "Best value per tile", "#009E73", "o"),
              ("cap", "Volume cap", "#0072B2", "s"),
              ("best_cap", "Best value per tile + volume cap", "#D55E00", "^"))
GAIN_OFFSETS = (0.25, 0.0, -0.25)  # row offsets of the three cases
# (variant without volume cap, x label)
SWEEP_COLUMNS = (
    ("straight_line", "SLAB attenuation rate (m/km)"),
    ("eikonal_uniform", "UAB attenuation rate (m/km)"),
    ("eikonal_landcover", "LAB friction scale factor"),
)
SWEEP_METRICS = ("CSI", "EB")
SWEEP_METRIC_LABELS = {"CSI": "CSI", "EB": "Error bias"}
SWEEP_METRIC_DEFINITIONS = {
    "CSI": "CSI = matched / (matched + model only + SFINCS only).",
    "EB": "Error bias = model only / (model only + SFINCS only); dotted line: as much false alarm as miss.",
}
MIN_UNION_PEOPLE = 100.0  # per-tile exposure metrics swing between 0 and 1 on a handful of people
EXTENT_CSI_VARIANTS = ("bathtub", "eikonal_landcover")
# cumulative groups: tiles where SFINCS floods less than each bound, the last group all tiles
EXTENT_UPPER_KM2 = (0.1, 1, 10, 100, 1000, np.inf)
EXTENT_GROUP_LABELS = ("< 0.1", "< 1", "< 10", "< 100", "< 1,000", "All tiles")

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



def _floods(union_km2: pd.Series | np.ndarray, min_union_km2: float):
    # A tile counts once the run or SFINCS floods anything, and at least min_union_km2.
    return (union_km2 > 0) & (union_km2 >= min_union_km2)


def _union_text(min_union_km2: float) -> str:
    return "floods" if min_union_km2 <= 0 else f"floods at least {min_union_km2:g} km2"


def _scored(per_tile: pd.DataFrame, key: str, min_union_km2: float) -> pd.DataFrame:
    g = per_tile[per_tile["run_key"] == key]
    return g[_floods(g["matched_km2"] + g["model_only_km2"] + g["sfincs_only_km2"], min_union_km2)]


def core_seconds(solver: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return the core-seconds of every run per tile (tile_id, run_key, core_s) and of SFINCS per tile.

    Both simulate and write, without reading inputs (file-system latency) and model preparation: a
    flood-model run's solve and raster on one core; 'Total simulation time' of sfincs.log times the
    threads SFINCS used.
    """
    missing = {"sfincs_simulation_s", "sfincs_threads"} - set(solver.columns)
    if missing:
        raise SystemExit(f"{SOLVER_NAME} has no {', '.join(sorted(missing))}: rerun collect_solver_diagnostics.py")
    sfincs = solver.groupby("tile_id")[["sfincs_simulation_s", "sfincs_threads"]].first()
    runs = solver[["tile_id", "run_key", "runtime_s"]].rename(columns={"runtime_s": "core_s"})
    return runs, (sfincs["sfincs_simulation_s"] * sfincs["sfincs_threads"]).dropna()


def depth_sums_table(results: dict[int, dict]) -> pd.DataFrame:
    """Return the area-weighted depth-error sums of every run on every tile (flood_agreement.depth_error_sums).

    One row per tile and run with depth errors: tile_id and run_key, then DEPTH_ERROR_KEYS (weight in km2),
    NaN for a sum the tile was scored without.
    """
    rows = [{"tile_id": tid, "run_key": key, **e["vs_sfincs"]["depth_error"]["area"]}
            for tid, r in sorted(results.items()) for key, e in sorted((r.get("runs") or {}).items())
            if "area" in (e["vs_sfincs"].get("depth_error") or {})]
    return pd.DataFrame(rows, columns=["tile_id", "run_key", *DEPTH_ERROR_KEYS])


def _depth_from_sums(weight, abs_error, squared_error, signed_error, deeper_weight) -> dict:
    weight = np.asarray(weight, dtype=float)
    w = np.where(weight > 0, weight, np.nan)
    return {"MAE_m": np.asarray(abs_error, dtype=float) / w, "RMSE_m": np.sqrt(np.asarray(squared_error, dtype=float) / w),
            "ME_m": np.asarray(signed_error, dtype=float) / w, "deeper_pct": 100 * np.asarray(deeper_weight, dtype=float) / w}


def _pooled_scores(g: pd.DataFrame) -> dict:
    # Exact: area counts and depth-error sums added over the tiles before scoring. A sum missing on a
    # tile with depth errors (scored before it was added) makes its metric NaN rather than partial.
    counts = g[["matched_km2", "model_only_km2", "sfincs_only_km2"]].to_numpy(float).sum(axis=0)
    with_depth = g[g["weight"].notna()]
    sums = [with_depth[k].sum() if len(with_depth) and with_depth[k].notna().all() else np.nan
            for k in DEPTH_ERROR_KEYS]
    return {**_metrics_from_sums(*counts), **_depth_from_sums(*sums)}


def _selected_tile_scores(per_tile: pd.DataFrame, core: pd.DataFrame, depth: pd.DataFrame, entries: dict,
                          min_union_km2: float) -> dict[str, pd.DataFrame]:
    out = {}
    for v in (v for v in BASE_VARIANTS if v in entries):
        g = (_scored(per_tile, entries[v]["run_key"], min_union_km2).drop(columns=list(DEPTH_ERROR_METRICS), errors="ignore")
             .merge(core, on=["tile_id", "run_key"], how="left").merge(depth, on=["tile_id", "run_key"], how="left"))
        per = {**_metrics_from_sums(*g[["matched_km2", "model_only_km2", "sfincs_only_km2"]].to_numpy(float).T),
               **_depth_from_sums(*g[list(DEPTH_ERROR_KEYS)].to_numpy(float).T)}
        for m in TABLE_METRICS:  # error bias is undefined where the two agree exactly, depth errors where they never both flood
            g[m] = np.where(np.isfinite(per[m]), per[m], np.nan)
        out[v] = g
    return out


def tile_score_values(per_tile: pd.DataFrame, core: pd.DataFrame, depth: pd.DataFrame, entries: dict,
                      min_union_km2: float) -> pd.DataFrame:
    """Return per tile and base variant (at its selected run) the scores distribution_table summarises."""
    return pd.concat([g[["tile_id", *TABLE_METRICS]].assign(variant=v)
                      for v, g in _selected_tile_scores(per_tile, core, depth, entries, min_union_km2).items()],
                     ignore_index=True)


def distribution_table(per_tile: pd.DataFrame, core: pd.DataFrame, depth: pd.DataFrame, entries: dict,
                       min_union_km2: float) -> pd.DataFrame:
    """Return one row per base variant at its selected run: tile percentiles of CSI, EB, depth MAE and RMSE, cost.

    Tiles where the run or SFINCS floods `min_union_km2`; depth errors on the tiles where both flood.
    Pooled scores add the area counts and depth-error sums over the tiles; the _mean columns average the tiles.
    """
    out = []
    for v, g in _selected_tile_scores(per_tile, core, depth, entries, min_union_km2).items():
        head = {"variant": v, "run": "selected", "label": _run_label(entries[v], v), "run_key": entries[v]["run_key"],
                "parameter": entries[v].get("parameter")}
        pooled = _pooled_scores(g)
        rec = {**head, "n_tiles": len(g), "n_tiles_depth": int(g["MAE_m"].notna().sum())}
        for metric in (*TABLE_METRICS, "core_s"):
            vals = g[metric].dropna().to_numpy(dtype=float)
            q = np.percentile(vals, TILE_PERCENTILES) if len(vals) else np.full(len(TILE_PERCENTILES), np.nan)
            rec.update({f"{metric}_p{p}": float(x) for p, x in zip(TILE_PERCENTILES, q)})
            rec[f"{metric}_mean"] = float(vals.mean()) if len(vals) else np.nan
        rec.update({f"{m}_pooled": float(pooled[m]) for m in TABLE_METRICS})
        out.append(rec)
    return pd.DataFrame(out)


def _range_m(values: pd.Series) -> str:
    return f"{values.min():.2f} m" if np.isclose(values.min(), values.max(), atol=0.005) else \
        f"{values.min():.2f}-{values.max():.2f} m"


def _seconds(x: float) -> str:
    return f"{x:.1f}" if x < 10 else f"{x:.0f}"


def _count_range(n: pd.Series) -> str:
    return f"{n.min()}" if n.min() == n.max() else f"{n.min()}-{n.max()}"


def _value_text(variant: str, parameter: float) -> str:
    return f"fsf {parameter:g}" if "landcover" in variant else f"{parameter:g} m/km"


def metric_distributions_caption(table: pd.DataFrame, sfincs_core_s: pd.Series, min_union_km2: float,
                                 select_by: str) -> list[str]:
    selected = table.set_index("variant")
    values = "; ".join(f"{SHORT_LABEL[v]}: {_value_text(v, p)}" for v, p in selected["parameter"].items()
                       if pd.notna(p))
    names = "; ".join(f"{SHORT_LABEL[v]}: {SHORT_LABEL_TEXT[v]}" for v in selected.index)
    core = table["core_s_p50"].dropna()
    sfincs = sfincs_core_s.to_numpy(dtype=float)
    message = ("Per-tile agreement with SFINCS: the bathtubs' disagreement with SFINCS is almost all false alarm, "
               "attenuating flooding turns it into a mix of false alarms and misses")
    bathtubs = selected.loc[selected.index.str.startswith("bathtub"), "MAE_m_pooled"].dropna()
    attenuating = selected.loc[~selected.index.str.startswith("bathtub"), "MAE_m_pooled"].dropna()
    if len(bathtubs) and len(attenuating) and attenuating.max() < bathtubs.min():
        message += (f", and where both flood it brings the depths closer to SFINCS (pooled MAE {_range_m(attenuating)} "
                    f"against {_range_m(bathtubs)})")
    cost = (f"Computing cost, not shown (core_s columns of metric_distributions.csv): a model run costs a median "
            f"{_seconds(core.min())}-{_seconds(core.max())} core-seconds per tile")
    if len(sfincs):
        q = np.percentile(sfincs, (5, 25, 75, 95))
        cost += (f"; SFINCS {np.mean(sfincs):.0f} on average, median {np.median(sfincs):.0f}, 5th, 25th, 75th and 95th "
                 f"percentiles {q[0]:.0f}, {q[1]:.0f}, {q[2]:.0f} and {q[3]:.0f} (n = {len(sfincs)} tiles; 'Total "
                 "simulation time' of sfincs.log times the threads it used)")
    else:
        cost += "; no SFINCS run time is logged for these tiles"
    cost += (". Core-seconds = wall-clock time x cores of simulating and writing the result, a flood model on one core; "
             "reading inputs and preparing the model are excluded, for SFINCS too.")
    return [
        message + ".",
        "Violin: the per-tile values (kernel density from the lowest to the highest tile, every violin equally wide "
        f"at its widest), line: their median, across tiles where the run or SFINCS {_union_text(min_union_km2)} "
        f"(n = {_count_range(table['n_tiles'])} per violin); error bias only where the two "
        f"disagree, depth errors only where both flood (n = {_count_range(table['n_tiles_depth'])}). Grey diamond: value "
        "pooled over the same tiles (area counts and depth-error sums added before scoring); open circle: mean of the "
        "per-tile values, each tile counting once.",
        f"Rows: {names}.",
        "(a) CSI = matched / (matched + model only + SFINCS only); (b) error bias = model only / (model only + SFINCS only), the share of the disagreement that "
        "is false alarm, dotted line: as much false alarm as miss; flooded: deeper than "
        f"{WET_THRESHOLD_M:g} m. (c) Mean absolute and (d) root-mean-square error of the flood depth, model minus SFINCS, "
        "area-weighted over the cells both flood; log scale, the violins over the tiles with an error above zero.",
        "Each variant at its selected run, one value for all tiles (variant_selection.json), chosen by "
        f"{SELECT_BY_TEXT.get(select_by, select_by)} pooled over all tiles ({values}); the bathtubs have no "
        "parameter. No violin uses the volume cap; choice_gains shows what a value per tile and the cap add.",
        cost,
    ]


def plot_metric_distributions(table: pd.DataFrame, values: pd.DataFrame, sfincs_core_s: pd.Series,
                              min_union_km2: float, select_by: str, out_path: Path) -> None:
    """Plot per-tile CSI, error bias, depth MAE and depth RMSE per variant at its selected run."""
    variants = list(dict.fromkeys(table["variant"]))
    row = {v: len(variants) - 1 - i for i, v in enumerate(variants)}  # first variant on top
    ys = table["variant"].map(row).to_numpy(dtype=float)
    fig, axes = plt.subplots(1, len(SCORE_PANELS), figsize=(FIG_WIDTH_IN, max(2.2, 0.4 * len(variants) + 1.2)),
                             sharey=True, layout="constrained")
    depth_metrics = dict(DEPTH_METRICS)
    for letter, ax, (metric, label) in zip("abcd", axes, SCORE_PANELS):
        # depth errors span orders of magnitude: their density is estimated and drawn on log10 of the value
        x = (lambda v: np.log10(v)) if metric in depth_metrics else (lambda v: v)
        for y, r in zip(ys, table.to_dict("records")):
            tile = values.loc[values["variant"] == r["variant"], metric].dropna().to_numpy(dtype=float)
            if metric in depth_metrics:
                tile = tile[tile > 0]
            if len(tile):
                _hviolin(ax, x(tile), y, 0.7, x(r[f"{metric}_p50"]))
            ax.plot(x(r[f"{metric}_pooled"]), y, marker="D", color=MUTED, markersize=3.5, linestyle="none", zorder=4)
            ax.plot(x(r[f"{metric}_mean"]), y, marker="o", markerfacecolor="white", markeredgecolor=INK,
                    markersize=3.5, markeredgewidth=0.7, linestyle="none", zorder=5)
        if metric in depth_metrics:
            positive = values.loc[values[metric] > 0, metric]
            lo, hi = np.floor(np.log10(positive.min())), np.ceil(np.log10(positive.max()))
            ax.set_xlim(lo, hi)
            ax.set_xticks(np.arange(hi - 2 * np.floor((hi - lo) / 2), hi + 1, 2))
            ax.set_xticks(np.arange(lo, hi + 1), minor=True)
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"$10^{{{v:.0f}}}$"))
        else:
            if metric == "EB":
                ax.axvline(0.5, color=GRID, linestyle=":", linewidth=0.8, zorder=0)
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
            ax.set_xticks([0.25, 0.75], minor=True)
        ax.set_xlabel(label)
        panel_letters(ax, letter, fontsize=8)
    axes[0].set_yticks(list(row.values()), [SHORT_LABEL[v] for v in row])
    axes[0].set_ylim(-0.6, len(variants) - 0.4)
    save_figure(fig, out_path)
    plt.close(fig)
    write_caption(out_path, metric_distributions_caption(table, sfincs_core_s, min_union_km2, select_by))
    print(f"Wrote {out_path}")


def extent_csi_table(per_tile: pd.DataFrame, entries: dict, min_union_km2: float,
                     variants: tuple[str, ...] = EXTENT_CSI_VARIANTS) -> pd.DataFrame:
    """Return per tile and variant (at its selected run) the area counts, SFINCS flood extent and CSI (km2)."""
    counts = ["matched_km2", "model_only_km2", "sfincs_only_km2"]
    rows = [_scored(per_tile, entries[v]["run_key"], min_union_km2)[["tile_id", *counts]].assign(variant=v)
            for v in variants if v in entries]
    out = pd.concat(rows, ignore_index=True)
    out["sfincs_km2"] = out["matched_km2"] + out["sfincs_only_km2"]
    out["CSI"] = _metrics_from_sums(*out[counts].to_numpy(float).T)["CSI"]
    return out[["tile_id", "variant", *counts, "sfincs_km2", "CSI"]]


def _pooled_csi(g: pd.DataFrame) -> float:
    return float(_metrics_from_sums(*g[["matched_km2", "model_only_km2", "sfincs_only_km2"]].to_numpy(float).sum(axis=0))["CSI"])


def _percent_text(pct: float) -> str:
    return "< 0.1 %" if pct < 0.1 else f"{pct:.1f} %" if pct < 1 else f"{pct:.0f} %"


def _hviolin(ax: plt.Axes, values: np.ndarray, y: float, height: float, median: float) -> None:
    if np.unique(values).size > 1:  # a density needs spread
        for body in ax.violinplot(values, positions=[y], widths=height, vert=False, showextrema=False)["bodies"]:
            body.set(facecolor="none", edgecolor=INK, linewidth=0.6, alpha=1.0)
    half = max(height / 2, 0.08)
    ax.vlines(median, y - half, y + half, color=INK, linewidth=1.0, zorder=3)


def plot_extent_csi(table: pd.DataFrame, entries: dict, min_union_km2: float, out_path: Path) -> None:
    """Plot per-tile and pooled CSI of the tiles below each SFINCS flood-extent bound, one panel per variant."""
    variants = list(dict.fromkeys(table["variant"]))
    n_groups = len(EXTENT_GROUP_LABELS)
    fig, axes = plt.subplots(1, len(variants), figsize=(FIG_WIDTH_IN, 0.42 * FIG_WIDTH_IN), sharey=True,
                             layout="constrained", squeeze=False)
    # a tile's SFINCS extent is the same for every variant, so one share per row over the tiles any variant scores
    tile_km2 = table.drop_duplicates("tile_id")["sfincs_km2"]
    area_share = [tile_km2[tile_km2 < upper].sum() / tile_km2.sum() for upper in EXTENT_UPPER_KM2]
    summary = {}
    for letter, ax, v in zip("abcdef", axes[0], variants):
        sel = table["variant"] == v
        rows = []
        for i, upper in enumerate(EXTENT_UPPER_KM2):
            g = table[sel & (table["sfincs_km2"] < upper)]
            median = float(g["CSI"].median())
            # square root: the rows of small floods hold a tiny share of the area and would vanish at a linear scale
            _hviolin(ax, g["CSI"].to_numpy(dtype=float), i, 0.9 * np.sqrt(area_share[i]), median)
            rows.append({"group": i, "n": len(g), "median": median, "mean": g["CSI"].mean(),
                         "pooled": _pooled_csi(g), "area_share": area_share[i]})
        s = pd.DataFrame(rows).set_index("group")
        overall = _pooled_csi(table[sel])
        summary[v] = (s, overall)
        ax.axvline(overall, color=MUTED, linestyle="--", linewidth=0.8, zorder=0)
        ax.plot(s["pooled"], s.index, marker="D", color=MUTED, markersize=3.5, linestyle="none", zorder=4)
        ax.plot(s["mean"], s.index, marker="o", markerfacecolor="white", markeredgecolor=INK, markersize=3.5,
                markeredgewidth=0.7, linestyle="none", zorder=5)
        ax.set_xlim(0, 1)
        ax.set_xlabel("CSI")
        panel_letters(ax, letter, fontsize=8, label=SHORT_LABEL[v])
    axes[0, 0].set_yticks(range(n_groups), EXTENT_GROUP_LABELS)
    axes[0, 0].set_ylim(-0.6, n_groups - 0.4)
    axes[0, 0].set_ylabel("Tiles where SFINCS floods less than (km2)")
    save_figure(fig, out_path)
    plt.close(fig)
    pd.concat([s.assign(variant=v, sfincs_km2_below=EXTENT_UPPER_KM2, group=EXTENT_GROUP_LABELS)
               for v, (s, _) in summary.items()]).to_csv(out_path.with_name(f"{out_path.stem}_groups.csv"), index=False)

    large = EXTENT_UPPER_KM2.index(100)  # the row of the tiles below 100 km2; above it the large floods
    against = " and ".join(f"{SHORT_LABEL[v]} {overall:.2f} against a median of {s['median'].iloc[-1]:.2f}"
                           for v, (s, overall) in summary.items())
    pooled_rows = "; ".join(
        f"{SHORT_LABEL[v]} " + ", ".join(f"{s['pooled'].iloc[i]:.2f}" for i in range(n_groups - 1))
        + f" and {overall:.2f}" for v, (s, overall) in summary.items())
    rho = "; ".join(f"{SHORT_LABEL[v]} {spearmanr(*table.loc[table['variant'] == v, ['sfincs_km2', 'CSI']].T.to_numpy()).statistic:.2f}"
                    for v in variants)
    names = "; ".join(f"({letter}) {SHORT_LABEL[v]}, {SHORT_LABEL_TEXT[v]}"
                      + (f" ({_value_text(v, entries[v]['parameter'])})" if entries[v].get("parameter") is not None else "")
                      for letter, v in zip("abcdef", variants))
    shares = ", ".join(f"{label} km2 {_percent_text(100 * a)}" for label, a in zip(EXTENT_GROUP_LABELS[:-1], area_share))
    write_caption(out_path, [
        f"The pooled CSI is set by the tiles with large floods: tiles where SFINCS floods {EXTENT_UPPER_KM2[large]:g} km2 "
        f"or more hold {_percent_text(100 * (1 - area_share[large]))} of the flooded area, and pooled over all tiles "
        f"the CSI is lower than on the typical tile ({against}).",
        f"{names}; each at its selected run, one value for all tiles (variant_selection.json), no volume cap.",
        "Rows: the tiles where SFINCS floods (deeper than "
        f"{WET_THRESHOLD_M:g} m) less than the bound, each row containing the rows below it; the top row holds all "
        f"tiles where the run or SFINCS {_union_text(min_union_km2)} "
        f"({', '.join(f'{SHORT_LABEL[v]} {s.n.iloc[-1]}' for v, (s, _) in summary.items())}).",
        "Violin: the per-tile CSI (kernel density from the lowest to the highest tile), its height proportional to "
        f"the square root of the row's share of the area SFINCS floods ({shares}), the same scale in both panels; "
        "line: median; open circle: mean, each tile counting once; grey diamond: CSI pooled over the row's tiles "
        "(areas added before scoring); dashed line: CSI pooled over all tiles. CSI = matched / (matched + model only "
        "+ SFINCS only).",
        f"Pooled CSI from the bottom row to the top: {pooled_rows}. Spearman rank correlation of the per-tile CSI "
        f"with the SFINCS flood extent: {rho}.",
    ])
    print(f"Wrote {out_path}")


def choice_gain_table(per_tile: pd.DataFrame, depth: pd.DataFrame, entries: dict) -> pd.DataFrame:
    """Return per base variant the pooled CSI, EB, depth MAE and RMSE at its selected run and with each choice added.

    Cases: baseline (selected run, no cap), best (each tile at its run of highest area CSI,
    calibration_results.best_runs), cap (the selected run of the "_cap" twin), best_cap (both). Pooled over
    all tiles, as the run selection; a case the variant lacks (no parameter, no cap twin) is absent, and a
    variant with neither choice is left out.
    """
    tiles = np.sort(per_tile["tile_id"].unique())
    rows = []
    for v in (v for v in BASE_VARIANTS if v in entries):
        cases = {"baseline": (v, False)}
        if entries[v].get("parameter") is not None:
            cases["best"] = (v, True)
        if f"{v}_cap" in entries:
            cases["cap"] = (f"{v}_cap", False)
            if entries[f"{v}_cap"].get("parameter") is not None:
                cases["best_cap"] = (f"{v}_cap", True)
        if len(cases) == 1:
            continue
        for case, (variant, per_tile_best) in cases.items():
            key = entries[variant]["run_key"]
            chosen = (best_runs(per_tile, variant, key).reindex(tiles, fill_value=key) if per_tile_best
                      else pd.Series(key, index=tiles))
            g = (per_tile.drop(columns=list(DEPTH_ERROR_METRICS), errors="ignore")
                 .merge(chosen.rename("run_key").rename_axis("tile_id").reset_index(), on=["tile_id", "run_key"])
                 .merge(depth, on=["tile_id", "run_key"], how="left"))
            pooled = _pooled_scores(g)
            rows.append({"variant": v, "case": case, "n_tiles": len(g),
                         **{m: float(pooled[m]) for m in TABLE_METRICS}})
    table = pd.DataFrame(rows)
    base = table[table["case"] == "baseline"].set_index("variant")
    for m in TABLE_METRICS:
        table[f"{m}_change"] = table[m] - table["variant"].map(base[m])
    return table


def plot_choice_gains(table: pd.DataFrame, out_path: Path) -> None:
    """Plot pooled CSI, EB, depth MAE and RMSE per variant: the selected run and the change each choice brings."""
    variants = list(dict.fromkeys(table["variant"]))
    row = {v: len(variants) - 1 - i for i, v in enumerate(variants)}
    fig, axes = plt.subplots(1, len(SCORE_PANELS), figsize=(FIG_WIDTH_IN, 0.45 * len(variants) + 1.2), sharey=True,
                             layout="constrained")
    for letter, ax, (metric, label) in zip("abcd", axes, SCORE_PANELS):
        for v in variants:
            t = table[table["variant"] == v].set_index("case")
            base = t.at["baseline", metric]
            ax.plot([base, base], [row[v] - 0.38, row[v] + 0.38], color=INK, linewidth=1.2, zorder=3)
            for (case, _, color, marker), dy in zip(GAIN_CASES, GAIN_OFFSETS):
                if case in t.index:
                    y = row[v] + dy
                    ax.plot([base, t.at[case, metric]], [y, y], color=color, linewidth=1.0, zorder=2)
                    ax.plot(t.at[case, metric], y, marker=marker, color=color, markersize=4, linestyle="none", zorder=4)
        values = table[metric].to_numpy(dtype=float)
        # Limits on round tenths, with room for a marker at the edge.
        lo, hi = np.floor((np.nanmin(values) - 0.01) * 10) / 10, np.ceil((np.nanmax(values) + 0.01) * 10) / 10
        if metric == "EB":
            ax.axvline(0.5, color=GRID, linestyle=":", linewidth=0.8, zorder=0)
            lo = min(lo, 0.4)
        ax.set_xlim(max(lo, 0.0), hi if metric in dict(DEPTH_METRICS) else min(hi, 1.0))
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1 if hi - lo <= 0.5 else 0.2))
        ax.set_xlabel(f"Pooled {label if metric == 'CSI' else label[0].lower() + label[1:]}")
        ax.yaxis.grid(False)
        panel_letters(ax, letter, fontsize=8)
    axes[0].set_yticks(list(row.values()), [SHORT_LABEL[v] for v in row])
    axes[0].set_ylim(-0.6, len(variants) - 0.4)
    handles = [plt.Line2D([], [], color=INK, linewidth=1.2, marker="|", markersize=8, linestyle="none",
                          label="Selected value, no cap")]
    handles += [plt.Line2D([], [], color=c, marker=m, markersize=4, linewidth=1.0, label=text)
                for _, text, c, m in GAIN_CASES]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=7)
    save_figure(fig, out_path)
    plt.close(fig)
    change = table.set_index(["variant", "case"])["CSI_change"]
    best = change.xs("best_cap", level="case") if "best_cap" in change.index.get_level_values("case") else change[:0]
    names = "; ".join(f"{SHORT_LABEL[v]}: {SHORT_LABEL_TEXT[v]}" for v in variants)
    write_caption(out_path, [
        "What a parameter value per tile and the storm-volume cap add to the agreement with SFINCS, pooled over all "
        "tiles" + (f": both together raise the pooled CSI of the attenuating variants by {best.min():.2f}-"
                   f"{best.max():.2f}" if len(best) else "") + ".",
        "Black bar: the variant at its selected run, one value for all tiles and no cap. Line and marker from it: the "
        "pooled score with the best value per tile (green circle; on each tile the run of highest area CSI), with "
        "the volume cap at the cap twin's selected run (blue square), and with both (orange triangle). The plain "
        "bathtub has neither choice and is left out; the connected bathtub has no parameter, only the cap.",
        "(a) Pooled CSI = matched / (matched + model only + SFINCS only); (b) pooled error bias = model only / "
        "(model only + SFINCS only), dotted line: as much false alarm as miss; (c) mean absolute and (d) root-mean-square "
        "error of the flood depth, model minus SFINCS, area-weighted over the cells both flood. Areas and depth-error "
        f"sums added over all tiles before scoring (choice_gains.csv). Rows: {names}.",
    ])
    print(f"Wrote {out_path}")


def _metrics_from_sums(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> dict[str, np.ndarray]:
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"CSI": tp / (tp + fp + fn), "EB": fp / (fp + fn)}


def sweep_table(per_tile: pd.DataFrame, min_union_km2: float) -> pd.DataFrame:
    """Return per swept run, weight and metric: per-tile quantiles and the pooled value.

    Per-tile quantiles over tiles where the run or SFINCS floods at least `min_union_km2`
    (area) or MIN_UNION_PEOPLE people; per-tile bias only where SFINCS floods. Pooled over all
    tiles, as the run selection.
    """
    swept = per_tile[per_tile["variant"].isin([base for base, _ in SWEEP_COLUMNS])]
    tiles = np.sort(per_tile["tile_id"].unique())
    rows = []
    for (variant, parameter, key), g in swept.groupby(["variant", "parameter", "run_key"]):
        g = g.set_index("tile_id").reindex(tiles, fill_value=0.0)
        for weight, unit, threshold in (("area", "km2", min_union_km2), ("pop", "pop", MIN_UNION_PEOPLE)):
            counts = g[[f"matched_{unit}", f"model_only_{unit}", f"sfincs_only_{unit}"]].to_numpy(dtype=float)
            per = _metrics_from_sums(*counts.T)
            pooled = _metrics_from_sums(*counts.sum(axis=0))
            keep = _floods(counts.sum(axis=1), threshold)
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
    """Plot CSI and error bias (rows) over each swept model's parameter values (columns), by area."""
    area = table[table["weight"] == "area"]
    fig, axes = plt.subplots(len(SWEEP_METRICS), len(SWEEP_COLUMNS), figsize=(FIG_WIDTH_IN, 1.7 * len(SWEEP_METRICS) + 0.6), sharex="col",
                             sharey="row", squeeze=False, layout="constrained")
    for i, metric in enumerate(SWEEP_METRICS):
        for j, (base, xlabel) in enumerate(SWEEP_COLUMNS):
            ax = axes[i, j]
            params = sorted(area.loc[area["variant"] == base, "parameter"].unique())
            pos = {p: k for k, p in enumerate(params)}
            if base in selected and selected[base] in pos:
                ax.axvspan(pos[selected[base]] - 0.45, pos[selected[base]] + 0.45, color=GRID, linewidth=0, zorder=0)
            t = area[(area["variant"] == base) & (area["metric"] == metric)]
            for r in t.itertuples():
                x = pos[r.parameter]
                ax.bxp([{"med": r.tile_p50, "q1": r.tile_p25, "q3": r.tile_p75, "whislo": r.tile_p5,
                         "whishi": r.tile_p95, "fliers": []}], positions=[x], widths=0.6, patch_artist=True,
                       boxprops={"facecolor": "white", "edgecolor": INK, "linewidth": 0.6},
                       medianprops={"color": INK, "linewidth": 1.0},
                       whiskerprops={"color": INK, "linewidth": 0.6}, capprops={"color": INK, "linewidth": 0.6})
                ax.plot(x, r.pooled, "D", color=MUTED, markersize=3, zorder=4)
            ax.set_xticks(range(len(params)))
            step = -(-len(params) // 6)  # at most six labels, counted back from the largest value
            ax.set_xticklabels([f"{p:g}" if (len(params) - 1 - k) % step == 0 else "" for k, p in enumerate(params)])
            ax.set_xlim(-0.6, len(params) - 0.4)
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
            if metric == "EB":
                ax.axhline(0.5, color=MUTED, linewidth=0.6, linestyle=":", zorder=1)
            if j == 0:
                ax.set_ylabel(SWEEP_METRIC_LABELS[metric])
            if i == len(SWEEP_METRICS) - 1:
                ax.set_xlabel(xlabel)
            panel_letters(ax, "abcdef"[i * len(SWEEP_COLUMNS) + j], fontsize=8)
    save_figure(fig, out_path)
    plt.close(fig)
    n = {m: _count_range(area.loc[area["metric"] == m, "n_tiles"].astype(int)) for m in SWEEP_METRICS}
    sel = "; ".join(f"{SHORT_LABEL[base]} {selected[base]:g}" for base, _ in SWEEP_COLUMNS if base in selected)
    names = "; ".join(f"{SHORT_LABEL[base]}: {SHORT_LABEL_TEXT[base]}" for base, _ in SWEEP_COLUMNS)
    rows = ("(a-c)", "(d-f)")
    write_caption(out_path, [
        "How agreement with SFINCS responds to each swept model's attenuation parameter: CSI and error bias "
        "of every run, per tile and pooled over all tiles, by flooded area, without volume cap.",
        f"Columns: {names}.",
        "Box: interquartile range, line: median, whiskers: 5-95 % across tiles where the run or SFINCS "
        f"{_union_text(min_union_km2)} (n = {n['CSI']} per run; error bias only where the two disagree, n = {n['EB']}).",
        "Grey diamond: value pooled over all tiles (area counts summed before scoring, as for the run "
        "selection); the boxes show its variability between tiles. Grey band: the selected value "
        f"({sel}), chosen by {SELECT_BY_TEXT.get(select_by, select_by)} pooled over all tiles.",
        " ".join(f"{r} {SWEEP_METRIC_DEFINITIONS[m]}" for r, m in zip(rows, SWEEP_METRICS)),
    ])
    print(f"Wrote {out_path}")


def _scored_all_runs(per_tile: pd.DataFrame, variant: str, min_union_km2: float) -> pd.DataFrame:
    # Tiles where any run of the variant or SFINCS floods min_union_km2, with every run of the variant.
    t = per_tile[per_tile["variant"] == variant]
    union = (t["matched_km2"] + t["model_only_km2"] + t["sfincs_only_km2"]).groupby(t["tile_id"]).transform("max")
    return t[_floods(union, min_union_km2)]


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
        "Tiles: where any run of the variant or SFINCS floods (at least --min-union-km2, by default any area). Both variants "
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
    parser.add_argument("--min-union-km2", type=float, default=0.0,
                        help="score only tiles where the run or SFINCS floods at least this area (0: any flooding)")
    args = parser.parse_args()
    apply_style()

    root = read_root(Path(args.config))
    analysis = root / args.base_dir_name / ANALYSIS_DIR
    fig_dir = read_figures_root(Path(args.config)) / FIGURES_DIR / args.base_dir_name
    fig_dir.mkdir(parents=True, exist_ok=True)
    selection = json.loads((analysis / SELECTION_NAME).read_text())
    entries = selection["variants"]
    per_tile = pd.read_csv(analysis / "variant_runs_per_tile.csv")
    depth = depth_sums_table(load_results(root / args.base_dir_name, sorted(per_tile["tile_id"].unique())))

    core, sfincs_core_s = core_seconds(pd.read_csv(analysis / SOLVER_NAME))
    out = fig_dir / "metric_distributions.png"
    table = distribution_table(per_tile, core, depth, entries, args.min_union_km2)
    table.to_csv(out.with_suffix(".csv"), index=False)
    values = tile_score_values(per_tile, core, depth, entries, args.min_union_km2)
    plot_metric_distributions(table, values, sfincs_core_s[sfincs_core_s.index.isin(per_tile["tile_id"])],
                              args.min_union_km2, selection.get("select_by", "CSI"), out)
    extent_csi = extent_csi_table(per_tile, entries, args.min_union_km2)
    extent_csi.to_csv(fig_dir / "extent_csi.csv", index=False)
    plot_extent_csi(extent_csi, entries, args.min_union_km2, fig_dir / "extent_csi.png")
    gains = choice_gain_table(per_tile, depth, entries)
    gains.to_csv(fig_dir / "choice_gains.csv", index=False)
    plot_choice_gains(gains, fig_dir / "choice_gains.png")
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
