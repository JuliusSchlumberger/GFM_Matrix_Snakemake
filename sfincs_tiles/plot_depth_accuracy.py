"""Plot depth accuracy vs SFINCS: per swept run, and for the selected runs as tolerances by depth class.

depth_accuracy_by_run[_<group>].png (variant_runs_depth_accuracy.csv, variant_runs_pooled.csv): per
variant with more than one run, against its parameter, the share of SFINCS-wet cells within 10/20/50 cm,
the bias per SFINCS depth class and CSI. depth_tolerance.png (the tiles' depth-difference histograms):
for the selected runs, which depth tolerance the model meets, by SFINCS depth class and per tile.

Usage:
    python plot_depth_accuracy.py --base-dir-name calibration_roughness_SFINCS [--group calibration]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_paths import DEPTH_ACCURACY_NAME, DEPTH_GIVEN_MODEL_NAME, SELECTION_NAME, threaded_map  # noqa: E402
from calibration_results import (  # noqa: E402
    DISPLAY_LABEL, GROUPS, RESULT_NAME, depth_accuracy_table, load_results, read_hists, run_tables,
)
from flood_agreement import (  # noqa: E402
    DIFF_EDGES, MODEL_DEPTH_EDGES, SFINCS_CLASS_LABELS, SFINCS_DEPTH_EDGES, WET_THRESHOLD_M, diff_stats,
)
from gfm_config import read_figures_root, read_root  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from process_pool import available_cpus  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from _figure_style import (  # noqa: E402
    DOUBLE_COLUMN_MM, MM_PER_INCH, MUTED, apply_style, panel_letters, save_figure, write_caption,
)

CI_PCT = 95  # small-tiles report: percentile bootstrap CI of the median, matching plot_runtime_vs_csi.py
DELTADTM_RMSE_M = 0.74  # Pronk et al. 2024 (DeltaDTM), Table 6: independent local-DTM validation RMSE, all land covers
SLR_INCREMENTS_M = (0.5, 1.0, 1.5, 2.0)  # config.yml boundary_conditions.waterlevel_names, 500 mm steps

TAU_COLORS = {0.1: "#9ecae1", 0.2: "#4292c6", 0.5: "#08306b"}
BIAS_CLASSES = {"0.1-0.3": "#fdae6b", "0.5-1": "#e6550d", "2-3": "#7f2704"}
WEIGHT_STYLE = {"area": "-", "pop": "--"}
SHORT_LABEL = {"straight_line": "Straight line", "straight_line_cap": "Straight line + cap",
               "eikonal_uniform": "Eik. uniform", "eikonal_landcover": "Eik. land-cover",
               "eikonal_uniform_cap": "Eik. uniform + cap", "eikonal_landcover_cap": "Eik. land-cover + cap",
               "eikonal_uniform_duration": "Eik. uniform + dur.", "eikonal_landcover_duration": "Eik. land-cover + dur.",
               "bathtub_connected": "Connected bathtub"}
TOLERANCE_VARIANTS = ("eikonal_uniform_cap", "eikonal_landcover_cap", "bathtub_connected")
TOLERANCE_STYLE = {"eikonal_uniform_cap": ("#0072B2", "-"), "eikonal_landcover_cap": ("#CC79A7", "--"),
                   "bathtub_connected": ("#E69F00", ":")}
TOLERANCE_GRID_M = np.round(np.arange(0.0, 1.0001, 0.01), 2)
REFERENCE_TOLERANCES_M = (0.1, 0.2, 0.5)
MIN_SFINCS_WET_KM2 = 1.0  # tiles in the per-tile panel
ALIGNMENT_BANDS_M = (0.05, 0.1, 0.25, 0.5)  # half-widths of the bands around the 1:1 line
TILE_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
DEPTH_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
MIN_MODEL_CLASS_KM2 = 1.0  # model depth classes with less flooded area are left out of the figure
CLASS_X_M = (0.2, 0.4, 0.75, 1.25, 1.75, 2.5, 3.25)  # SFINCS_CLASS_LABELS on a depth axis; > 3 m at 3.25
MIN_CLASS_KM2 = 0.1  # a tile counts in a depth class's spread with at least this much SFINCS-flooded area there


def swept_axis(variant: str) -> tuple[str, str]:
    if variant.endswith("_duration"):
        return "alpha", "Duration exponent"
    if "landcover" in variant:
        return "parameter", "fsf"
    return "parameter", "Rate (m/km)"


def plot(depth: pd.DataFrame, pooled: pd.DataFrame, selection: dict, group: str, out: Path) -> None:
    variants = [v for v in DISPLAY_LABEL if pooled[pooled.variant == v].run_key.nunique() > 1]
    if not variants:
        print("no variant with more than one run: nothing to plot")
        return
    fig, axes = plt.subplots(3, len(variants), figsize=(DOUBLE_COLUMN_MM / MM_PER_INCH, 6.8), squeeze=False,
                             sharey="row", layout="constrained")
    for j, variant in enumerate(variants):
        col, xlabel = swept_axis(variant)
        d = depth[depth.variant == variant].sort_values(col)
        p = pooled[pooled.variant == variant].sort_values(col)
        ref = d[(d.cells == "reference_wet") & (d.sfincs_class_m == "all")]
        for weight, ls in WEIGHT_STYLE.items():
            w = ref[ref.weight == weight]
            for tau, color in TAU_COLORS.items():
                axes[0, j].plot(w[col], w[f"within_{tau:g}m"], color=color, ls=ls, lw=1.2, marker="o", ms=2.5,
                                label=f"within {tau * 100:.0f} cm, {'area' if weight == 'area' else 'population'}")
        both = d[(d.cells == "both_wet") & (d.weight == "area")]
        for cls, color in BIAS_CLASSES.items():
            b = both[both.sfincs_class_m == cls]
            axes[1, j].plot(b[col], b.bias_m, color=color, lw=1.2, marker="o", ms=2.5, label=f"SFINCS {cls} m")
        axes[1, j].axhline(0, color="#525252", lw=0.8)
        axes[2, j].plot(p[col], p.CSI, color="#08519c", lw=1.2, marker="o", ms=2.5, label="area")
        if "CSI_pop" in p:
            axes[2, j].plot(p[col], p.CSI_pop, color="#08519c", ls="--", lw=1.2, marker="o", ms=2.5, label="population")
        chosen = (selection.get("variants") or {}).get(variant)
        if chosen and chosen.get(col) is not None:
            for ax in axes[:, j]:
                ax.axvline(chosen[col], color="#bdbdbd", lw=1.0, zorder=0)
        for row, ax in enumerate(axes[:, j]):
            letter = "abcdefghijklmnopqrstuvwxyz"[row * len(variants) + j]
            panel_letters(ax, letter, fontsize=6.5, label=SHORT_LABEL.get(variant, variant) if row == 0 else None)
        axes[2, j].set_xlabel(xlabel, fontsize=7)
    axes[0, 0].set(ylabel="share of SFINCS-wet cells within", ylim=(0, 1))
    axes[1, 0].set_ylabel("bias, eikonal - SFINCS (m)\nboth-wet cells, by SFINCS depth")
    axes[2, 0].set(ylabel="CSI (extent)", ylim=(0, 1))
    for ax in axes.flat:
        ax.tick_params(labelsize=7)
    for ax in (axes[0, 0], axes[1, 0], axes[2, 0]):
        ax.yaxis.label.set_fontsize(7)
    for ax in axes[:, -1]:
        ax.legend(frameon=False, fontsize=6.5, loc="center left", bbox_to_anchor=(1.02, 0.5))
    save_figure(fig, out)
    plt.close(fig)
    write_caption(out, [
        f"Depth and extent agreement vs SFINCS per run, {group} group - each column is one swept "
        "variant, run against its own friction parameter (or duration exponent alpha).",
        "Row 1: share of SFINCS-wet cells within 10/20/50 cm (colour), solid = area-weighted, "
        "dashed = population-weighted. Row 2: bias (eikonal - SFINCS, m) on both-wet cells, by "
        "SFINCS depth class (colour). Row 3: CSI (extent), solid = area, dashed = population.",
        "Grey vertical line: the run selected for this variant (chosen by CSI; depth is reported "
        "only, not used to select).",
    ])
    print(f"wrote {out}")


def tolerance_label(variant: str, entry: dict) -> str:
    """Return the legend label of a selected run, e.g. "Eik. uniform + cap (rate 0.1)"."""
    if entry.get("parameter") is None:
        return SHORT_LABEL[variant]
    return f"{SHORT_LABEL[variant]} ({'fsf' if 'landcover' in variant else 'rate'} {entry['parameter']:g})"


def load_tolerance_hists(base_dir: Path, run_keys: dict[str, str],
                         ids: list[str] | None = None) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Pool the selected runs' depth-difference histograms over tiles; also each tile's own stats.

    Returns ({variant: {weight: (CELL_KINDS, classes, bins) histogram}}, per-tile frame with the
    SFINCS-wet area and the 80 % tolerance of every run over the tile's SFINCS-wet cells, and a
    per-tile, per-SFINCS-depth-class frame with the area share inside each ALIGNMENT_BANDS_M band).
    `ids`, if given, restricts the tiles read.
    """
    pooled: dict = {v: {} for v in run_keys}
    rows, class_rows = [], []
    bands = np.array(ALIGNMENT_BANDS_M)
    # histograms left by an unfinished rerun have no result file beside them
    paths = [p for p in sorted(base_dir.glob(f"*/outputs/{DEPTH_ACCURACY_NAME}")) if (p.parent / RESULT_NAME).exists()]
    if ids is not None:
        wanted_ids = set(ids)
        paths = [p for p in paths if p.parent.parent.name in wanted_ids]
    wanted = {f"{key}__{weight}" for key in run_keys.values() for weight in ("area", "pop")}
    for path, hists in zip(paths, threaded_map(lambda p: read_hists(p, wanted.__contains__), paths)):
        tile = path.parent.parent.name
        if hists is None:
            continue
        for variant, key in run_keys.items():
            for weight in ("area", "pop"):
                name = f"{key}__{weight}"
                if name not in hists:
                    continue
                h = hists[name]
                pooled[variant][weight] = pooled[variant].get(weight, 0) + h
                if weight == "area":
                    reference = (h[0] + h[1]).sum(axis=0)
                    rows.append({"tile_id": int(tile), "variant": variant, "sfincs_wet_km2": float(reference.sum()),
                                 **{k: v for k, v in diff_stats(reference).items() if k != "n"}})
                    for label, hc in zip(SFINCS_CLASS_LABELS, h[0] + h[1]):
                        if hc.sum() > 0:
                            class_rows.append({"tile_id": int(tile), "variant": variant, "sfincs_class_m": label,
                                               "sfincs_wet_km2": float(hc.sum()),
                                               **{f"within_{b:g}m": s for b, s in zip(bands, _share_within(hc, bands))}})
    return pooled, pd.DataFrame(rows), pd.DataFrame(class_rows)


def _hist_quantiles(hist: np.ndarray, qs: tuple[float, ...]) -> np.ndarray:
    # 1 cm bins of DIFF_EDGES plus catch-alls, placed just beyond -3 / +3 m.
    centres = np.concatenate([[DIFF_EDGES[0] - 0.005], (DIFF_EDGES[:-1] + DIFF_EDGES[1:]) / 2, [DIFF_EDGES[-1] + 0.005]])
    cum = np.cumsum(hist) / hist.sum()
    return np.array([centres[min(np.searchsorted(cum, q), len(centres) - 1)] for q in qs])


def _share_within(hist: np.ndarray, taus: np.ndarray) -> np.ndarray:
    inner = hist[1:-1]
    reach = np.maximum(np.abs(DIFF_EDGES[:-1]), np.abs(DIFF_EDGES[1:]))
    return np.array([inner[reach <= tau + 1e-9].sum() for tau in taus]) / hist.sum()


def tolerance_table(pooled: dict) -> pd.DataFrame:
    """Return diff_stats per selected run, weight and SFINCS depth class over all SFINCS-wet cells."""
    rows = []
    for variant, by_weight in pooled.items():
        for weight, h in by_weight.items():
            reference = h[0] + h[1]
            for label, hc in [*zip(SFINCS_CLASS_LABELS, reference), ("all", reference.sum(axis=0))]:
                rows.append({"variant": variant, "weight": weight, "sfincs_class_m": label, **diff_stats(hc)})
    return pd.DataFrame(rows)


def plot_depth_tolerance(pooled: dict, per_tile: pd.DataFrame, labels: dict[str, str], out: Path) -> None:
    """Plot which depth tolerance the selected runs meet against SFINCS, by depth class and per tile."""
    variants = [v for v in TOLERANCE_VARIANTS if pooled.get(v)]
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COLUMN_MM / MM_PER_INCH, 5.2), layout="constrained")
    ax = axes[0, 0]
    width = 0.8 / len(variants)
    lo, hi = 0.0, 0.0
    for k, v in enumerate(variants):
        color, _ = TOLERANCE_STYLE[v]
        reference = pooled[v]["area"][0] + pooled[v]["area"][1]
        for c, hc in enumerate(reference):
            if hc.sum() <= 0:
                continue
            q5, q25, q50, q75, q95 = _hist_quantiles(hc, (0.05, 0.25, 0.5, 0.75, 0.95))
            lo, hi = min(lo, q5), max(hi, q95)
            x = c - 0.4 + width * (k + 0.5)
            ax.plot([x, x], [q5, q95], color=color, linewidth=0.7)
            ax.add_patch(plt.Rectangle((x - width * 0.4, q25), width * 0.8, q75 - q25, facecolor=color, alpha=0.6,
                                       edgecolor=color, linewidth=0.5))
            ax.plot([x - width * 0.4, x + width * 0.4], [q50, q50], color="black", linewidth=0.8)
    ax.axhline(0, color=MUTED, linewidth=0.6)
    ax.set_xticks(range(len(SFINCS_CLASS_LABELS)), SFINCS_CLASS_LABELS, fontsize=7)
    ax.set_xlim(-0.6, len(SFINCS_CLASS_LABELS) - 0.4)
    ax.set_ylim(max(lo - 0.1, -3.1), min(hi + 0.1, 3.1))
    ax.set(xlabel="SFINCS depth (m)", ylabel="Depth error, model - SFINCS (m)")
    panel_letters(ax, "a", fontsize=8)
    for ax, weight, letter, ylabel in ((axes[0, 1], "area", "b", "Share of SFINCS-flooded area"),
                                       (axes[1, 0], "pop", "c", "Share of people in SFINCS-flooded cells")):
        for v in variants:
            if weight not in pooled[v]:
                continue
            color, ls = TOLERANCE_STYLE[v]
            h = (pooled[v][weight][0] + pooled[v][weight][1]).sum(axis=0)
            ax.plot(TOLERANCE_GRID_M, _share_within(h, TOLERANCE_GRID_M), color=color, linestyle=ls, linewidth=1.2,
                    label=labels[v])
        for tau in REFERENCE_TOLERANCES_M:
            ax.axvline(tau, color=MUTED, linewidth=0.5, linestyle=":")
        ax.axhline(0.8, color=MUTED, linewidth=0.5, linestyle=":")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Depth tolerance (m)", ylabel=ylabel)
        panel_letters(ax, letter, fontsize=8)
    axes[0, 1].legend(frameon=False, fontsize=7, loc="lower right")
    ax = axes[1, 1]
    for v in variants:
        color, ls = TOLERANCE_STYLE[v]
        tau80 = np.sort(per_tile.loc[(per_tile["variant"] == v) & (per_tile["sfincs_wet_km2"] >= MIN_SFINCS_WET_KM2),
                                     "tau80_abs_m"].dropna().to_numpy())
        ax.plot(tau80, np.arange(1, tau80.size + 1) / max(tau80.size, 1), color=color, linestyle=ls, linewidth=1.2)
    for tau in REFERENCE_TOLERANCES_M:
        ax.axvline(tau, color=MUTED, linewidth=0.5, linestyle=":")
    ax.set(xlim=(0, 1.5), ylim=(0, 1), xlabel="Tolerance met by 80 % of the tile's flooded area (m)",
           ylabel="Share of tiles")
    panel_letters(ax, "d", fontsize=8)
    save_figure(fig, out)
    plt.close(fig)
    n_tiles = per_tile.loc[per_tile["sfincs_wet_km2"] >= MIN_SFINCS_WET_KM2, "tile_id"].nunique()
    write_caption(out, [
        "Depth agreement with SFINCS sets the depth classes a depth-damage curve can use: read off the tolerance "
        "that 80 % of the flooded area (or people) meets.",
        "All cells SFINCS floods (> 0.10 m) on SFINCS-active land, pooled over tiles; a cell the model leaves dry "
        "counts with its own sub-threshold depth, so missed flooding is an error of about minus the SFINCS depth. "
        "Runs: " + "; ".join(labels[v] for v in variants) + " (colour and line style as in the legend of b).",
        "(a) Depth error by SFINCS depth class, area-weighted: box = interquartile range, line = median, "
        "whiskers = 5-95 %. (b, c) Share of SFINCS-flooded area (b) and of the people living in it (c, WorldPop) "
        "whose depth error is at most the tolerance on the x axis; dotted: 10, 20 and 50 cm and 80 %. "
        f"(d) Per tile (n = {n_tiles} with at least {MIN_SFINCS_WET_KM2:g} km2 SFINCS-flooded), the tolerance "
        "met by 80 % of its flooded area: the spread between places.",
        "Agreement is relative to SFINCS on the same DEM and forcing (RP100); DEM error against reality adds to "
        "it. Per-class numbers: depth_tolerance.csv.",
    ])
    print(f"wrote {out}")


def alignment_table(pooled: dict, per_class: pd.DataFrame) -> pd.DataFrame:
    """Return the area share inside each band per run and SFINCS depth class: pooled, and across tiles."""
    rows = []
    bands = np.array(ALIGNMENT_BANDS_M)
    for variant, by_weight in pooled.items():
        if "area" not in by_weight:
            continue
        reference = by_weight["area"][0] + by_weight["area"][1]
        for label, hc in zip(SFINCS_CLASS_LABELS, reference):
            tiles = per_class[(per_class["variant"] == variant) & (per_class["sfincs_class_m"] == label)
                              & (per_class["sfincs_wet_km2"] >= MIN_CLASS_KM2)]
            for band, share in zip(bands, _share_within(hc, bands) if hc.sum() > 0 else [np.nan] * len(bands)):
                col = f"within_{band:g}m"
                q = tiles[col].quantile(TILE_QUANTILES) if len(tiles) else pd.Series([np.nan] * len(TILE_QUANTILES))
                rows.append({"variant": variant, "sfincs_class_m": label, "band_m": band,
                             "sfincs_wet_km2": float(hc.sum()), "pooled_share": share, "n_tiles": len(tiles),
                             **{f"tile_p{round(qq * 100)}": val for qq, val in zip(TILE_QUANTILES, q)}})
    return pd.DataFrame(rows)


def plot_depth_alignment(table: pd.DataFrame, labels: dict[str, str], out: Path) -> None:
    """Plot, per depth band around SFINCS, the share of each tile's flooded area the model meets."""
    variants = [v for v in TOLERANCE_VARIANTS if v in set(table["variant"])]
    fig, axes = plt.subplots(1, len(ALIGNMENT_BANDS_M), figsize=(DOUBLE_COLUMN_MM / MM_PER_INCH, 2.7), sharey=True,
                             squeeze=False, layout="constrained")
    x = np.array(CLASS_X_M)
    for k, band in enumerate(ALIGNMENT_BANDS_M):
        ax = axes[0, k]
        for m, v in enumerate(variants):
            color, ls = TOLERANCE_STYLE[v]
            b = table[(table["variant"] == v) & (table["band_m"] == band)].set_index("sfincs_class_m")
            b = b.reindex(SFINCS_CLASS_LABELS)
            ax.vlines(x + (m - (len(variants) - 1) / 2) * 0.07, b["tile_p5"], b["tile_p95"], color=color,
                      linewidth=1.4, alpha=0.45)
            ax.plot(x, b["tile_p50"], color=color, linestyle=ls, marker="o", markersize=2.5, linewidth=1.1,
                    label=labels[v])
        ax.set(xlim=(0, 3.5), ylim=(0, 1), xticks=[0, 1, 2, 3], xlabel="SFINCS depth (m)",
               ylabel="Share of a tile's flooded area\ninside the band" if k == 0 else "")
        panel_letters(ax, "abcd"[k], fontsize=7, label=f"±{band * 100:.0f} cm")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=len(variants),
               frameon=False, fontsize=7)
    save_figure(fig, out)
    plt.close(fig)
    n_tiles = table.groupby("variant")["n_tiles"].max()
    write_caption(out, [
        "How closely each model's flood depth follows SFINCS in a typical tile: the share of the flooded area "
        "whose model depth lies within a given band of SFINCS, by how deep SFINCS floods.",
        "Per tile and SFINCS depth class (0.1-0.3, 0.3-0.5, 0.5-1, 1-1.5, 1.5-2, 2-3 and > 3 m, plotted at "
        + ", ".join(f"{c:g}" for c in CLASS_X_M) + " m), the share of the area SFINCS floods whose model "
        "depth is within ± the band of the SFINCS depth. A cell the model leaves dry counts with its own "
        "sub-threshold depth, so a miss falls outside the narrow bands.",
        f"Line: median across tiles; bar: 5-95 % range across tiles. A tile counts in a class with at least "
        f"{MIN_CLASS_KM2:g} km2 of SFINCS-flooded area there (up to {int(n_tiles.max())} tiles per class). Colour "
        "and line style: model (legend).",
        "Per-class numbers, including the value pooled over tiles: depth_alignment.csv.",
    ])
    print(f"wrote {out}")


def load_given_model_hists(base_dir: Path, run_keys: dict[str, str],
                           ids: list[str] | None = None) -> tuple[dict, int]:
    """Pool the selected runs' SFINCS-depth-by-model-depth histograms over tiles.

    Returns ({variant: {weight: (model classes, SFINCS depth bins) histogram}}, number of tiles read).
    `ids`, if given, restricts the tiles read.
    """
    pooled: dict = {v: {} for v in run_keys}
    paths = [p for p in sorted(base_dir.glob(f"*/outputs/{DEPTH_GIVEN_MODEL_NAME}")) if (p.parent / RESULT_NAME).exists()]
    if ids is not None:
        wanted_ids = set(ids)
        paths = [p for p in paths if p.parent.parent.name in wanted_ids]
    wanted = {f"{key}__{weight}" for key in run_keys.values() for weight in ("area", "pop")}
    n = 0
    for hists in threaded_map(lambda p: read_hists(p, wanted.__contains__), paths):
        if hists is None:
            continue
        n += 1
        for variant, key in run_keys.items():
            for weight in ("area", "pop"):
                h = hists.get(f"{key}__{weight}")
                if h is not None:
                    pooled[variant][weight] = pooled[variant].get(weight, 0) + h
    return pooled, n


def _depth_quantiles(hist: np.ndarray, qs: tuple[float, ...]) -> np.ndarray:
    # 1 cm bins of SFINCS_DEPTH_EDGES; the catch-all above the last edge sits just beyond it.
    centres = np.concatenate([[0.0], (SFINCS_DEPTH_EDGES[:-1] + SFINCS_DEPTH_EDGES[1:]) / 2,
                              [SFINCS_DEPTH_EDGES[-1] + 0.005]])
    cum = np.cumsum(hist) / hist.sum()
    return np.array([centres[min(np.searchsorted(cum, q), len(centres) - 1)] for q in qs])


def given_model_table(pooled: dict) -> pd.DataFrame:
    """Return, per run, weight and model depth class, the SFINCS depth quantiles and the share SFINCS leaves dry."""
    lows = np.concatenate([[WET_THRESHOLD_M], MODEL_DEPTH_EDGES])
    highs = np.concatenate([MODEL_DEPTH_EDGES, [np.inf]])
    dry = SFINCS_DEPTH_EDGES[1:] <= WET_THRESHOLD_M + 1e-9  # inner bins entirely below the wet threshold
    rows = []
    for variant, by_weight in pooled.items():
        for weight, h in by_weight.items():
            for lo, hi, hc in zip(lows, highs, h):
                total = hc.sum()
                if total <= 0:
                    continue
                q = _depth_quantiles(hc, DEPTH_QUANTILES)
                rows.append({"variant": variant, "weight": weight, "model_depth_lo_m": lo, "model_depth_hi_m": hi,
                             "model_flooded": total, "share_sfincs_dry": hc[1:-1][dry].sum() / total,
                             **{f"sfincs_p{round(qq * 100)}_m": val for qq, val in zip(DEPTH_QUANTILES, q)}})
    return pd.DataFrame(rows)


def plot_depth_given_model(table: pd.DataFrame, labels: dict[str, str], out: Path) -> None:
    """Plot the range of SFINCS depth behind each model depth, and how often SFINCS stays dry there."""
    variants = [v for v in TOLERANCE_VARIANTS if v in set(table["variant"])]
    fig, axes = plt.subplots(2, len(variants), figsize=(DOUBLE_COLUMN_MM / MM_PER_INCH, 4.8), sharex=True,
                             sharey="row", squeeze=False, layout="constrained", gridspec_kw={"height_ratios": [1.4, 1]})
    for j, v in enumerate(variants):
        color, ls = TOLERANCE_STYLE[v]
        t = table[(table["variant"] == v) & (table["weight"] == "area") & (table["model_flooded"] >= MIN_MODEL_CLASS_KM2)]
        t = t[np.isfinite(t["model_depth_hi_m"])]  # the open > 3 m class has no midpoint
        x = 0.5 * (t["model_depth_lo_m"] + t["model_depth_hi_m"])
        ax = axes[0, j]
        ax.fill_between(x, t["sfincs_p5_m"], t["sfincs_p95_m"], color=color, alpha=0.18, linewidth=0, label="5-95 %")
        ax.fill_between(x, t["sfincs_p25_m"], t["sfincs_p75_m"], color=color, alpha=0.4, linewidth=0, label="25-75 %")
        ax.plot(x, t["sfincs_p50_m"], color=color, linewidth=1.3, label="Median")
        ax.plot([0, 3], [0, 3], color="black", linewidth=0.7, linestyle=":", label="1:1")
        ax.set(xlim=(0, 3), ylim=(0, 3.5), ylabel="SFINCS depth (m)" if j == 0 else "")
        panel_letters(ax, "abc"[j], fontsize=7, label=labels[v])
        ax = axes[1, j]
        for weight, wls, wlabel in (("area", "-", "Area"), ("pop", "--", "People")):
            w = table[(table["variant"] == v) & (table["weight"] == weight) & np.isfinite(table["model_depth_hi_m"])]
            w = w[w["model_depth_lo_m"].isin(t["model_depth_lo_m"])]
            ax.plot(0.5 * (w["model_depth_lo_m"] + w["model_depth_hi_m"]), w["share_sfincs_dry"], color=color,
                    linestyle=wls, linewidth=1.1, label=wlabel)
        ax.set(xlim=(0, 3), ylim=(0, 1), xticks=[0, 1, 2, 3], xlabel="Model depth (m)",
               ylabel="Share SFINCS leaves dry" if j == 0 else "")
        panel_letters(ax, "def"[j], fontsize=7)
    axes[0, 0].legend(frameon=False, fontsize=6.5, loc="upper left")
    axes[1, 0].legend(frameon=False, fontsize=6.5, loc="upper right")
    save_figure(fig, out)
    plt.close(fig)
    write_caption(out, [
        "What a modelled flood depth says about the real one: the range of SFINCS depth behind each model depth, "
        "and how often SFINCS does not flood the cell at all.",
        "All cells the model floods (> 0.10 m) on SFINCS-active land, pooled over tiles, by model depth in 10 cm "
        f"classes (classes with less than {MIN_MODEL_CLASS_KM2:g} km2 left out; > 3 m not drawn). A cell SFINCS "
        "leaves dry counts at its own sub-threshold depth, so the lower quantiles drop towards 0 where false "
        "alarms are common.",
        "(a-c) SFINCS depth, area-weighted: line = median, dark band = 25-75 %, light band = 5-95 % of the cells "
        "of each model depth class; dotted = 1:1. (d-f) Share of the model's flooded area (solid) and of the "
        "people living in it (dashed, WorldPop) that SFINCS leaves dry (< 0.10 m).",
        "Agreement is relative to SFINCS on the same DEM and forcing (RP100). Per-class numbers: "
        "depth_given_model.csv.",
    ])
    print(f"wrote {out}")


SMALL_TILES_N_BOOT = 2000
SMALL_TILES_SEED = 0


def _median_ci(vals: np.ndarray, n_boot: int = SMALL_TILES_N_BOOT,
               seed: int = SMALL_TILES_SEED) -> tuple[float, float, float, int]:
    """Return (median, CI low, CI high, n) of a percentile bootstrap of the median over tiles."""
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan"), 0
    idx = np.random.default_rng(seed).integers(0, len(vals), size=(n_boot, len(vals)))
    draws = np.median(vals[idx], axis=1)
    lo, hi = np.percentile(draws, [(100 - CI_PCT) / 2, (100 + CI_PCT) / 2])
    return float(np.median(vals)), float(lo), float(hi), len(vals)


def small_tiles_summary(per_tile_runs: pd.DataFrame, depth_per_tile: pd.DataFrame, small_ids: set[str],
                        run_keys: dict[str, str], labels: dict[str, str], out_path: Path) -> pd.DataFrame:
    """Report median + CI of extent/exposure CSI and depth bias/RMSE for the tiles the common tile
    set (shared with the other comparative figures) leaves out, so dropping them is not silently
    hiding worse agreement there.
    """
    small = per_tile_runs[per_tile_runs["tile_id"].astype(str).isin(small_ids)]
    metrics = (("CSI_extent", "CSI (extent)"), ("CSI_pop_exposure", "CSI$_{pop}$ (exposure)"),
              ("depth_bias_m", "Depth bias (m)"), ("depth_rmse_m", "Depth RMSE (m)"))
    rows = []
    for variant, key in run_keys.items():
        g = small[small["run_key"] == key]
        denom = g["matched_pop"] + g["model_only_pop"] + g["sfincs_only_pop"]
        csi_pop = (g["matched_pop"] / denom).where(denom > 0)
        d = depth_per_tile[(depth_per_tile["variant"] == variant)
                           & (depth_per_tile["tile_id"].astype(str).isin(small_ids))]
        values = {"CSI_extent": g["CSI"].to_numpy(float), "CSI_pop_exposure": csi_pop.to_numpy(float),
                  "depth_bias_m": d["bias_m"].to_numpy(float), "depth_rmse_m": d["rmse_m"].to_numpy(float)}
        for metric, _ in metrics:
            median, lo, hi, n = _median_ci(values[metric])
            rows.append({"variant": variant, "run_key": key, "metric": metric, "n_tiles": n,
                         "median": median, "ci_lo": lo, "ci_hi": hi})
    table = pd.DataFrame(rows)
    table.to_csv(out_path.with_suffix(".csv"), index=False)

    fig, axes = plt.subplots(1, len(metrics), figsize=(DOUBLE_COLUMN_MM / MM_PER_INCH, 2.4),
                             sharey=True, layout="constrained")
    for letter, ax, (metric, label) in zip("abcd", axes, metrics):
        sub = table[table["metric"] == metric]
        for y, variant in enumerate(run_keys):
            r = sub[sub["variant"] == variant]
            if r.empty or not np.isfinite(r["median"].iloc[0]):
                continue
            m, lo, hi = r["median"].iloc[0], r["ci_lo"].iloc[0], r["ci_hi"].iloc[0]
            ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", color=MUTED, markersize=4, capsize=2)
        ax.set_xlabel(label)
        panel_letters(ax, letter, fontsize=8)
    axes[0].set_yticks(range(len(run_keys)))
    axes[0].set_yticklabels([labels[v] for v in run_keys])
    axes[0].set_ylim(-0.6, len(run_keys) - 0.4)
    save_figure(fig, out_path)
    plt.close(fig)
    n = int(table["n_tiles"].max()) if len(table) else 0
    write_caption(out_path, [
        f"Agreement on the {n} small tiles the common tile set leaves out of the other comparative "
        "figures (model- and SFINCS-flooded area below the shared minimum extent threshold): dropping "
        "them there does not hide materially worse agreement.",
        f"Marker: per-tile median; bar: {CI_PCT} % bootstrap CI of the median ({SMALL_TILES_N_BOOT} tile "
        "resamples). CSI = matched / (matched + model only + SFINCS only), area- and population-weighted; "
        "depth bias/RMSE: model - SFINCS depth over SFINCS-wet cells.",
    ])
    print(f"Wrote {out_path} and {out_path.with_suffix('.csv')}")
    return table


def _confidence(increment_m, sigma_m: float) -> np.ndarray:
    """Two-sided confidence of resolving an elevation/SLR increment given a 1-sigma Gaussian error.

    Gesch (2018): confidence = 2*Phi(increment / (2*sigma)) - 1. Verified against DeltaDTM's own
    worked example (Pronk et al. 2024): sigma = 0.74 m gives a 1.48 m increment at 68 % and a 1 m
    increment at 50 %.
    """
    return 2 * norm.cdf(np.asarray(increment_m) / (2 * sigma_m)) - 1


def slr_confidence_table(depth_pooled: pd.DataFrame, depth_per_tile: pd.DataFrame, run_keys: dict[str, str],
                         group: str, deltadtm_rmse_m: float = DELTADTM_RMSE_M,
                         increments_m: tuple[float, ...] = SLR_INCREMENTS_M) -> pd.DataFrame:
    """Confidence of resolving each SLR increment, combining each run's RMSE against SFINCS with
    DeltaDTM's own published vertical RMSE in quadrature (independent-error assumption - both
    partly track land cover, e.g. tree cover, so this likely understates the combined uncertainty).

    sigma_model is the pooled RMSE over SFINCS-wet cells (depth_pooled, `group`), reported together
    with the TILE_QUANTILES spread of the tiles' own RMSE (depth_per_tile) rather than a bootstrap CI:
    the scored tiles are the full population being reported on, not a sample to resample.
    """
    rows = []
    ref = depth_pooled[(depth_pooled["group"] == group) & (depth_pooled["cells"] == "reference_wet")
                       & (depth_pooled["sfincs_class_m"] == "all") & (depth_pooled["weight"] == "area")]
    for variant, key in run_keys.items():
        pooled_row = ref[ref["run_key"] == key]
        sigma_pooled = float(pooled_row["rmse_m"].iloc[0]) if len(pooled_row) else float("nan")
        tile_rmse = depth_per_tile.loc[depth_per_tile["variant"] == variant, "rmse_m"].dropna()
        q = (tile_rmse.quantile(TILE_QUANTILES) if len(tile_rmse)
             else pd.Series([np.nan] * len(TILE_QUANTILES), index=TILE_QUANTILES))
        sigmas = {"pooled": sigma_pooled, **{f"tile_p{round(qq * 100)}": val for qq, val in zip(TILE_QUANTILES, q)}}
        for source, sigma_model in sigmas.items():
            sigma_total = float(np.hypot(sigma_model, deltadtm_rmse_m)) if np.isfinite(sigma_model) else float("nan")
            for d in increments_m:
                confidence = 100 * _confidence(d, sigma_total) if np.isfinite(sigma_total) else np.nan
                rows.append({"variant": variant, "run_key": key, "sigma_source": source,
                             "sigma_model_m": sigma_model, "sigma_dem_m": deltadtm_rmse_m,
                             "sigma_total_m": sigma_total, "increment_m": d, "confidence_pct": confidence})
    return pd.DataFrame(rows)


def plot_slr_confidence(table: pd.DataFrame, run_keys: dict[str, str], labels: dict[str, str], group: str,
                        out_path: Path) -> None:
    """Plot confidence of resolving an SLR increment vs. the increment, per run.

    Line: pooled sigma_model combined with DeltaDTM's RMSE. Shaded band: the same combination at the
    tiles' own 5th/95th percentile RMSE (TILE_QUANTILES; the scored population, not a bootstrap).
    """
    fig, ax = plt.subplots(figsize=(DOUBLE_COLUMN_MM / MM_PER_INCH, 2.8), layout="constrained")
    grid = np.linspace(0.05, max(SLR_INCREMENTS_M) + 0.5, 200)
    for variant, key in run_keys.items():
        sub = table[(table["variant"] == variant) & (table["sigma_source"] == "pooled")]
        if sub.empty or not np.isfinite(sub["sigma_total_m"].iloc[0]):
            continue
        color, style = TOLERANCE_STYLE.get(variant, (MUTED, "-"))
        ax.plot(grid, 100 * _confidence(grid, sub["sigma_total_m"].iloc[0]), color=color, linestyle=style,
                label=labels[variant])
        lo = table[(table["variant"] == variant) & (table["sigma_source"] == "tile_p5")]["sigma_total_m"]
        hi = table[(table["variant"] == variant) & (table["sigma_source"] == "tile_p95")]["sigma_total_m"]
        if len(lo) and len(hi) and np.isfinite(lo.iloc[0]) and np.isfinite(hi.iloc[0]):
            ax.fill_between(grid, 100 * _confidence(grid, lo.iloc[0]), 100 * _confidence(grid, hi.iloc[0]),
                            color=color, alpha=0.15, linewidth=0)
    for d in SLR_INCREMENTS_M:
        ax.axvline(d, color=MUTED, linewidth=0.5, linestyle=":")
    ax.set_xlabel("SLR increment (m)")
    ax.set_ylabel("Confidence of resolving it (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(0, grid[-1])
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    save_figure(fig, out_path)
    plt.close(fig)
    write_caption(out_path, [
        "Confidence of distinguishing a given SLR increment from zero, combining each model's RMSE "
        "against SFINCS with DeltaDTM's own published vertical RMSE.",
        f"Confidence = 2 x Phi(increment / (2 x sigma)) - 1 (Gesch, 2018), sigma = sqrt(model_rmse^2 + "
        f"{DELTADTM_RMSE_M:g}^2) m; model RMSE is pooled over SFINCS-wet cells, area-weighted, {group} "
        "tiles. Shaded band: the same formula at the tiles' own 5th-95th percentile RMSE (the scored "
        "tile population, not a bootstrap resample); it does not include DeltaDTM's own spatial "
        "variation (Pronk et al. 2024, Table 9). Dotted vertical lines: this project's SLR levels "
        "(500 mm steps, config.yml boundary_conditions.waterlevel_names).",
    ])
    print(f"Wrote {out_path}")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(repo_root / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--base-dir-name", default="calibration_roughness_SFINCS")
    parser.add_argument("--group", choices=[*GROUPS, "all"], default="calibration")
    parser.add_argument("--tile-ids-file", default=None,
                        help="restrict the depth-accuracy and tolerance figures to these tiles, e.g. the "
                             "same set used across base dirs for comparability, and report the tiles left "
                             "out as small_tiles_summary (default: every tile with a result)")
    args = parser.parse_args()
    apply_style()

    base_dir = read_root(Path(args.config)) / args.base_dir_name
    ids = Path(args.tile_ids_file).read_text().split() if args.tile_ids_file else None
    per_tile_runs = pd.read_csv(base_dir / "variant_runs_per_tile.csv")
    if ids is None:
        depth = pd.read_csv(base_dir / "variant_runs_depth_accuracy.csv")
        pooled = pd.read_csv(base_dir / "variant_runs_pooled.csv")
    else:
        results = load_results(base_dir, ids)
        _, pooled = run_tables(results)
        depth = depth_accuracy_table(base_dir, results, available_cpus())
    selection_path = base_dir / SELECTION_NAME
    selection = json.loads(selection_path.read_text()) if selection_path.exists() else {}
    fig_dir = read_figures_root(Path(args.config)) / "sfincs_runs" / args.base_dir_name
    fig_dir.mkdir(parents=True, exist_ok=True)
    sfx = "" if args.group == "calibration" else f"_{args.group}"
    plot(depth[depth.group == args.group], pooled[pooled.group == args.group], selection, args.group,
         fig_dir / f"depth_accuracy_by_run{sfx}.png")

    entries = selection.get("variants") or {}
    run_keys = {v: entries[v]["run_key"] for v in TOLERANCE_VARIANTS if v in entries}
    if not run_keys:
        print("no selected run of the tolerance variants: no depth_tolerance figure")
        return
    hists, per_tile, per_class = load_tolerance_hists(base_dir, run_keys, ids)
    labels = {v: tolerance_label(v, entries[v]) for v in run_keys}
    table = tolerance_table(hists)
    table.to_csv(fig_dir / "depth_tolerance.csv", index=False)
    per_tile.to_csv(fig_dir / "depth_tolerance_per_tile.csv", index=False)
    plot_depth_tolerance(hists, per_tile, labels, fig_dir / "depth_tolerance.png")

    alignment = alignment_table(hists, per_class)
    alignment.to_csv(fig_dir / "depth_alignment.csv", index=False)
    plot_depth_alignment(alignment, labels, fig_dir / "depth_alignment.png")

    slr_table = slr_confidence_table(depth, per_tile, run_keys, args.group)
    slr_table.to_csv(fig_dir / "slr_confidence.csv", index=False)
    plot_slr_confidence(slr_table, run_keys, labels, args.group, fig_dir / "slr_confidence.png")

    if ids is not None:
        small_ids = set(per_tile_runs["tile_id"].astype(str)) - set(ids)
        _, small_depth_per_tile, _ = load_tolerance_hists(base_dir, run_keys, sorted(small_ids))
        small_tiles_summary(per_tile_runs, small_depth_per_tile, small_ids, run_keys, labels,
                            fig_dir / "small_tiles_summary.png")

    given, n_given = load_given_model_hists(base_dir, run_keys, ids)
    if n_given == 0:
        print(f"no {DEPTH_GIVEN_MODEL_NAME} yet (rescore the tiles): no depth_given_model figure")
        return
    given_table = given_model_table(given)
    given_table.to_csv(fig_dir / "depth_given_model.csv", index=False)
    plot_depth_given_model(given_table, labels, fig_dir / "depth_given_model.png")


if __name__ == "__main__":
    main()
