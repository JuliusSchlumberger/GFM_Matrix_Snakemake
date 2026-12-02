"""Plot each variant's selected run and SFINCS as mean core-seconds per tile against pooled CSI.

Reads variant_selection.json, variant_runs_per_tile.csv and variant_runs_solver.csv
(collect_solver_diagnostics.py) of --base-dir-name. Writes runtime_vs_csi.png/.pdf/.txt and runtime_vs_csi.csv.

Usage:
    python plot_runtime_vs_csi.py --base-dir-name calibration_roughness_SFINCS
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_paths import PER_TILE_NAME, SELECTION_NAME  # noqa: E402
from calibration_results import COUNTS, DISPLAY_LABEL  # noqa: E402
from collect_solver_diagnostics import SOLVER_NAME  # noqa: E402
from flood_agreement import WET_THRESHOLD_M  # noqa: E402
from gfm_config import read_figures_root, read_root  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from _figure_style import (  # noqa: E402
    DOUBLE_COLUMN_MM, MM_PER_INCH, SFINCS_COLOR, apply_style, panel_letters, save_figure, write_caption,
)

FIGURE_NAME = "runtime_vs_csi"
SFINCS = "sfincs"
TILE_PERCENTILES = (5, 95)  # error bars: spread over all tiles
FAMILY_COLORS = {"bathtub": "#E69F00", "straight_line": "#009E73", "eikonal_uniform": "#0072B2",
                 "eikonal_landcover": "#CC79A7", SFINCS: SFINCS_COLOR}  # Okabe-Ito, SFINCS from the style


def _family(variant: str) -> str:
    if variant == SFINCS:
        return SFINCS
    if variant.startswith("bathtub"):
        return "bathtub"
    return variant.removesuffix("_cap")


def _marker(variant: str) -> str:
    return {SFINCS: "*", "bathtub": "v"}.get(variant, "o")


def _pooled_csi(counts: np.ndarray) -> np.ndarray:
    return counts[..., 0] / counts.sum(axis=-1)


def _spread(values: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanpercentile(values, TILE_PERCENTILES)
    return float(lo), float(hi)


def runtime_csi_table(per_tile: pd.DataFrame, solver: pd.DataFrame, selection: dict) -> pd.DataFrame:
    """Return one row per variant's selected run plus SFINCS: mean core-seconds and pooled CSI, with tile spreads.

    Core-seconds: a flood-model solve runs on one core, so its wall-clock time; SFINCS's wall-clock
    time times its thread count. Pooled CSI sums matched, model-only and SFINCS-only area over the
    tiles, so tiles weigh by flooded area. Every row uses the same tiles (scored and timed for every
    selected run, SFINCS run time and threads logged); the spreads are the TILE_PERCENTILES of the
    per-tile values over those tiles. SFINCS is the
    reference: its CSI is 1 by definition. csi_tile_median weighs the tiles equally and leaves out
    tiles without a CSI (neither map wet).
    """
    runs = {v: e["run_key"] for v, e in selection["variants"].items()}
    scores = per_tile[per_tile.run_key.isin(runs.values())]
    if "sfincs_threads" not in solver:
        raise SystemExit("variant_runs_solver.csv has no sfincs_threads: rerun collect_solver_diagnostics.py")
    counts = {c: scores.pivot(index="tile_id", columns="run_key", values=c) for c in COUNTS}
    csi = scores.pivot(index="tile_id", columns="run_key", values="CSI")
    times = solver[solver.run_key.isin(runs.values())].pivot(index="tile_id", columns="run_key", values="runtime_s")
    sfincs = solver.groupby("tile_id")[["sfincs_s", "sfincs_threads"]].first()
    times[SFINCS] = sfincs["sfincs_s"] * sfincs["sfincs_threads"]
    tiles = times.dropna().index
    for c in counts.values():
        tiles = tiles.intersection(c.dropna().index)
    if tiles.empty:
        raise SystemExit("no tile has scores and a runtime for every selected run")
    rows = []
    for variant, key in [*runs.items(), (SFINCS, SFINCS)]:
        t = times.loc[tiles, key].to_numpy(float)
        t_lo, t_hi = _spread(t)
        if key == SFINCS:
            csi_pooled, csi_lo, csi_hi, csi_median = 1.0, 1.0, 1.0, 1.0
        else:
            n = np.column_stack([counts[c].loc[tiles, key].to_numpy(float) for c in COUNTS])
            csi_pooled = float(_pooled_csi(n.sum(axis=0)))
            csi_lo, csi_hi = _spread(csi.loc[tiles, key].to_numpy(float))
            csi_median = float(csi.loc[tiles, key].median())
        rows.append({"variant": variant, "run_key": key, "n_tiles": len(tiles),
                     "core_s_mean": t.mean(), "core_s_tile_p5": t_lo, "core_s_tile_p95": t_hi,
                     "csi_pooled": csi_pooled, "csi_tile_p5": csi_lo, "csi_tile_p95": csi_hi,
                     "csi_tile_median": csi_median})
    return pd.DataFrame(rows)


def _label(row) -> str:
    if row.variant == SFINCS:
        return "SFINCS (reference)"
    if row.run_key == row.variant:
        return DISPLAY_LABEL[row.variant]
    setting = row.run_key.rsplit("_", 1)[-1]
    value = setting.removeprefix("fsf").removeprefix("rate")
    return f"{DISPLAY_LABEL[row.variant]} (fsf {value})" if setting.startswith("fsf") \
        else f"{DISPLAY_LABEL[row.variant]} ({value} m/km)"


def plot(table: pd.DataFrame, path: Path) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(DOUBLE_COLUMN_MM / MM_PER_INCH, 95 / MM_PER_INCH))
    for row in table.sort_values("core_s_mean").itertuples():
        color = FAMILY_COLORS[_family(row.variant)]
        capped = row.variant.endswith("_cap")
        # The tile ranges are drawn as lines, not error bars: a pooled CSI can lie outside the per-tile range.
        ax.hlines(row.csi_pooled, row.core_s_tile_p5, row.core_s_tile_p95, color=color, linewidth=0.8)
        ax.vlines(row.core_s_mean, row.csi_tile_p5, row.csi_tile_p95, color=color, linewidth=0.8)
        ax.plot(row.core_s_mean, row.csi_pooled, _marker(row.variant), ms=9 if row.variant == SFINCS else 6,
                color=color, mfc="white" if capped else color, mew=1.0, label=_label(row))
    ax.set_xscale("log")
    ax.set_xlabel("Mean core-seconds per tile (log scale)")
    ax.set_ylabel("Pooled CSI against SFINCS")
    y_min = np.floor((table.csi_tile_p5.min() - 0.02) * 20) / 20
    ax.set_ylim(y_min, 1.02)
    ax.set_yticks(np.arange(1.0, y_min - 1e-9, -0.1))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks([t for t in (0.1, 1, 10, 100, 1000, 10000)
                   if table.core_s_tile_p5.min() / 1.5 <= t <= table.core_s_tile_p95.max() * 1.5])
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7)
    panel_letters(ax, "a", fontsize=9)
    save_figure(fig, path)
    plt.close(fig)


def caption(table: pd.DataFrame) -> list[str]:
    best = table[table.variant != SFINCS].sort_values("csi_pooled").iloc[-1]
    sfincs = table[table.variant == SFINCS].iloc[0]
    return [
        f"{DISPLAY_LABEL[best.variant]} has the highest pooled CSI, {best.csi_pooled:.2f} against SFINCS, in "
        f"{best.core_s_mean:.0f} core-seconds per tile, {sfincs.core_s_mean / best.core_s_mean:.0f} times "
        f"less computing than SFINCS ({sfincs.core_s_mean:.0f} core-seconds).",
        f"Each variant at its calibrated run (variant_selection.json) and SFINCS, on the same "
        f"{int(best.n_tiles)} tiles where every run has scores and a runtime.",
        "x: mean core-seconds per tile (wall-clock time x cores, log scale). Flood models: one solve on "
        "one core, including the volume cap and writing the depth raster. SFINCS: 'Total time' of "
        "sfincs.log times the threads it used (model build excluded).",
        "y: area CSI against SFINCS pooled over the tiles (summed matched area over summed matched, "
        f"model-only and SFINCS-only area; wet threshold {WET_THRESHOLD_M:g} m), so tiles weigh by flooded area. SFINCS "
        "is the reference, CSI = 1 by definition. The y axis does not start at zero.",
        f"Lines: {TILE_PERCENTILES[0]}th-{TILE_PERCENTILES[1]}th percentile of the per-tile core-seconds "
        "(horizontal) and per-tile CSI (vertical) over the same tiles: the variability between tiles, not the "
        "precision of the mean or the pooled value, which weighs tiles by flooded area and can lie outside it.",
        "Colour: model family (orange bathtub, green straight-line attenuation, blue eikonal uniform rate, "
        "pink eikonal land-cover rate, dark blue star SFINCS). Open markers: with volume cap; triangle: "
        "bathtub without connectivity.",
    ]


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(repo_root / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--base-dir-name", default="calibration_roughness_SFINCS")
    parser.add_argument("--tile-ids-file", default=None, help="restrict to these tiles (default: every tile with a result)")
    args = parser.parse_args()

    root = read_root(Path(args.config))
    base_dir = root / args.base_dir_name
    selection = json.loads((base_dir / SELECTION_NAME).read_text())
    per_tile = pd.read_csv(base_dir / PER_TILE_NAME)
    if args.tile_ids_file:
        ids = Path(args.tile_ids_file).read_text().split()
        per_tile = per_tile[per_tile["tile_id"].astype(str).isin(ids)]
    table = runtime_csi_table(per_tile, pd.read_csv(base_dir / SOLVER_NAME), selection)
    table.to_csv(base_dir / f"{FIGURE_NAME}.csv", index=False)
    fig_dir = read_figures_root(Path(args.config)) / "sfincs_runs" / args.base_dir_name
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"{FIGURE_NAME}.png"
    plot(table, path)
    write_caption(path, caption(table))
    print(table.round(3).to_string(index=False))
    print(f"wrote {path} and {base_dir / f'{FIGURE_NAME}.csv'}")


if __name__ == "__main__":
    main()
