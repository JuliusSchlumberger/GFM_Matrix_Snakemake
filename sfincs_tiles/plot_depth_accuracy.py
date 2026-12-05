"""Plot depth accuracy vs SFINCS per swept run, and the SLR increments the selected runs resolve.

depth_accuracy_by_run.png (variant_runs_depth_accuracy.csv, variant_runs_pooled.csv): per variant
with more than one run, against its parameter, the depth MAE and RMSE on the cells both flood and
CSI. slr_confidence.png (and .csv): for the selected runs, the confidence of resolving an SLR
increment, from their RMSE against SFINCS combined with DeltaDTM's own.

Usage:
    python plot_depth_accuracy.py [--base-dir-name sfincs_comparison]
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
from calibration_paths import (  # noqa: E402
    ANALYSIS_DIR, BASE_DIR_NAME, DEPTH_ACCURACY_NAME, FIGURES_DIR, PER_TILE_NAME, SELECTION_NAME,
)
from calibration_results import DISPLAY_LABEL  # noqa: E402
from gfm_config import read_figures_root, read_root  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from figure_style import (  # noqa: E402
    DOUBLE_COLUMN_MM, MM_PER_INCH, MUTED, apply_style, panel_letters, save_figure, write_caption,
)

DELTADTM_RMSE_M = 0.74  # Pronk et al. 2024 (DeltaDTM), Table 6: independent local-DTM validation RMSE, all land covers
SLR_INCREMENTS_M = (0.5, 1.0, 1.5, 2.0)  # config.yml boundary_conditions.waterlevel_names, 500 mm steps
TILE_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)

WEIGHT_STYLE = {"area": ("", "-"), "pop": ("_pop", "--")}  # column suffix, line style
ERROR_STYLE = {"RMSE_m": ("#D55E00", "o", "RMSE"), "MAE_m": ("#009E73", "s", "MAE")}  # Okabe-Ito
CSI_COLOR = "#08519c"
SHORT_LABEL = {"straight_line": "Straight line", "straight_line_cap": "Straight line + cap",
               "eikonal_uniform": "Eik. uniform", "eikonal_landcover": "Eik. land-cover",
               "eikonal_uniform_cap": "Eik. uniform + cap", "eikonal_landcover_cap": "Eik. land-cover + cap",
               "bathtub_connected": "Connected bathtub"}
SELECTED_VARIANTS = ("eikonal_uniform_cap", "eikonal_landcover_cap", "bathtub_connected")
SELECTED_STYLE = {"eikonal_uniform_cap": ("#0072B2", "-"), "eikonal_landcover_cap": ("#CC79A7", "--"),
                  "bathtub_connected": ("#E69F00", ":")}


def swept_axis(variant: str) -> tuple[str, str]:
    if "landcover" in variant:
        return "parameter", "fsf"
    return "parameter", "Rate (m/km)"


def plot(depth: pd.DataFrame, pooled: pd.DataFrame, selection: dict, out: Path) -> None:
    """Plot each swept variant's depth MAE / RMSE and CSI against its parameter."""
    variants = [v for v in DISPLAY_LABEL if pooled[pooled.variant == v].run_key.nunique() > 1]
    if not variants:
        print("no variant with more than one run: nothing to plot")
        return
    fig, axes = plt.subplots(2, len(variants), figsize=(DOUBLE_COLUMN_MM / MM_PER_INCH, 4.6), squeeze=False,
                             sharey="row", layout="constrained")
    for j, variant in enumerate(variants):
        col, xlabel = swept_axis(variant)
        d = depth[depth.variant == variant].sort_values(col)
        p = pooled[pooled.variant == variant].sort_values(col)
        for metric, (color, marker, name) in ERROR_STYLE.items():
            for weight, (suffix, ls) in WEIGHT_STYLE.items():
                axes[0, j].plot(d[col], d[f"{metric}{suffix}"], color=color, ls=ls, lw=1.2, marker=marker, ms=2.5,
                                label=f"{name}, {'area' if weight == 'area' else 'population'}")
        axes[1, j].plot(p[col], p.CSI, color=CSI_COLOR, lw=1.2, marker="o", ms=2.5, label="area")
        if "CSI_pop" in p:
            axes[1, j].plot(p[col], p.CSI_pop, color=CSI_COLOR, ls="--", lw=1.2, marker="o", ms=2.5, label="population")
        chosen = (selection.get("variants") or {}).get(variant)
        if chosen and chosen.get(col) is not None:
            for ax in axes[:, j]:
                ax.axvline(chosen[col], color="#bdbdbd", lw=1.0, zorder=0)
        for row, ax in enumerate(axes[:, j]):
            letter = "abcdefghijklmnopqrstuvwxyz"[row * len(variants) + j]
            panel_letters(ax, letter, fontsize=6.5, label=SHORT_LABEL.get(variant, variant) if row == 0 else None)
        axes[1, j].set_xlabel(xlabel, fontsize=7)
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 0].set_ylabel("Depth error, model - SFINCS (m)\ncells both flood")
    axes[1, 0].set(ylabel="CSI (extent)", ylim=(0, 1))
    for ax in axes.flat:
        ax.tick_params(labelsize=7)
    for ax in axes[:, 0]:
        ax.yaxis.label.set_fontsize(7)
    for ax in axes[:, -1]:
        ax.legend(frameon=False, fontsize=6.5, loc="center left", bbox_to_anchor=(1.02, 0.5))
    save_figure(fig, out)
    plt.close(fig)
    write_caption(out, [
        "Depth and extent agreement vs SFINCS per run, all tiles - each column is one swept "
        "variant, run against its own friction parameter.",
        "Row 1: depth error of the model against SFINCS on the cells both flood, pooled exactly over the "
        "tiles from per-cell sums: RMSE (vermillion, circles) and MAE (green, squares); solid = "
        "area-weighted, dashed = population-weighted. Row 2: CSI (extent), solid = area, dashed = population.",
        "Grey vertical line: the run selected for this variant (chosen by CSI; depth is reported "
        "only, not used to select).",
    ])
    print(f"wrote {out}")


def selected_label(variant: str, entry: dict) -> str:
    """Return the legend label of a selected run, e.g. "Eik. uniform + cap (rate 0.1)"."""
    if entry.get("parameter") is None:
        return SHORT_LABEL[variant]
    return f"{SHORT_LABEL[variant]} ({'fsf' if 'landcover' in variant else 'rate'} {entry['parameter']:g})"


def _confidence(increment_m, sigma_m: float) -> np.ndarray:
    """Two-sided confidence of resolving an elevation/SLR increment given a 1-sigma Gaussian error.

    Gesch (2018): confidence = 2*Phi(increment / (2*sigma)) - 1. Verified against DeltaDTM's own
    worked example (Pronk et al. 2024): sigma = 0.74 m gives a 1.48 m increment at 68 % and a 1 m
    increment at 50 %.
    """
    return 2 * norm.cdf(np.asarray(increment_m) / (2 * sigma_m)) - 1


def slr_confidence_table(depth: pd.DataFrame, per_tile: pd.DataFrame, run_keys: dict[str, str],
                         deltadtm_rmse_m: float = DELTADTM_RMSE_M,
                         increments_m: tuple[float, ...] = SLR_INCREMENTS_M) -> pd.DataFrame:
    """Return the confidence of resolving each SLR increment for each run of `run_keys`.

    Combines the run's RMSE against SFINCS with DeltaDTM's published vertical RMSE in quadrature
    (independent-error assumption - both partly track land cover, e.g. tree cover, so this likely
    understates the combined uncertainty). sigma_model is the run's pooled area-weighted RMSE on
    the cells both flood (`depth`, variant_runs_depth_accuracy.csv), reported with the
    TILE_QUANTILES spread of the tiles' own RMSE (`per_tile`, variant_runs_per_tile.csv) rather
    than a bootstrap CI: the scored tiles are the full population reported on, not a sample.
    """
    rows = []
    for variant, key in run_keys.items():
        pooled_row = depth[depth["run_key"] == key]
        sigma_pooled = float(pooled_row["RMSE_m"].iloc[0]) if len(pooled_row) else float("nan")
        tile_rmse = per_tile.loc[per_tile["run_key"] == key, "RMSE_m"].dropna()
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


def plot_slr_confidence(table: pd.DataFrame, run_keys: dict[str, str], labels: dict[str, str],
                        out_path: Path) -> None:
    """Plot confidence of resolving an SLR increment vs. the increment, per run.

    Line: pooled sigma_model combined with DeltaDTM's RMSE. Shaded band: the same combination at the
    tiles' own 5th/95th percentile RMSE (TILE_QUANTILES; the scored population, not a bootstrap).
    """
    fig, ax = plt.subplots(figsize=(DOUBLE_COLUMN_MM / MM_PER_INCH, 2.8), layout="constrained")
    grid = np.linspace(0.05, max(SLR_INCREMENTS_M) + 0.5, 200)
    for variant in run_keys:
        sub = table[(table["variant"] == variant) & (table["sigma_source"] == "pooled")]
        if sub.empty or not np.isfinite(sub["sigma_total_m"].iloc[0]):
            continue
        color, style = SELECTED_STYLE.get(variant, (MUTED, "-"))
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
        f"{DELTADTM_RMSE_M:g}^2) m; model RMSE is pooled over the cells both the model and SFINCS flood, "
        "area-weighted, all tiles. Shaded band: the same formula at the tiles' own 5th-95th percentile "
        "RMSE (the scored tile population, not a bootstrap resample); it does not include DeltaDTM's own "
        "spatial variation (Pronk et al. 2024, Table 9). Dotted vertical lines: this project's SLR levels "
        "(500 mm steps, config.yml boundary_conditions.waterlevel_names).",
    ])
    print(f"Wrote {out_path}")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(repo_root / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--base-dir-name", default=BASE_DIR_NAME)
    args = parser.parse_args()
    apply_style()

    analysis = read_root(Path(args.config)) / args.base_dir_name / ANALYSIS_DIR
    depth = pd.read_csv(analysis / DEPTH_ACCURACY_NAME)
    pooled = pd.read_csv(analysis / "variant_runs_pooled.csv")
    selection_path = analysis / SELECTION_NAME
    selection = json.loads(selection_path.read_text()) if selection_path.exists() else {}
    fig_dir = read_figures_root(Path(args.config)) / FIGURES_DIR / args.base_dir_name
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot(depth, pooled, selection, fig_dir / "depth_accuracy_by_run.png")

    entries = selection.get("variants") or {}
    run_keys = {v: entries[v]["run_key"] for v in SELECTED_VARIANTS if v in entries}
    if not run_keys:
        print(f"no selected run of {', '.join(SELECTED_VARIANTS)}: no slr_confidence figure")
        return
    labels = {v: selected_label(v, entries[v]) for v in run_keys}
    slr_table = slr_confidence_table(depth, pd.read_csv(analysis / PER_TILE_NAME), run_keys)
    slr_table.to_csv(fig_dir / "slr_confidence.csv", index=False)
    plot_slr_confidence(slr_table, run_keys, labels, fig_dir / "slr_confidence.png")


if __name__ == "__main__":
    main()
