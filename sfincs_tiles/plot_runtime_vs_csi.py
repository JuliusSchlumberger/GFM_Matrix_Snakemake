"""Plot each variant's selected run and SFINCS: per-tile CSI and per-tile core-seconds as box plots.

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
    DOUBLE_COLUMN_MM, INK, MM_PER_INCH, SFINCS_COLOR, apply_style, panel_letters, save_figure, write_caption,
)

FIGURE_NAME = "runtime_vs_csi"
SFINCS = "sfincs"
TILE_PERCENTILES = (5, 95)  # whiskers: spread over all tiles; boxes: the quartiles
FAMILY_COLORS = {"bathtub": "#E69F00", "straight_line": "#009E73", "eikonal_uniform": "#0072B2",
                 "eikonal_landcover": "#CC79A7", SFINCS: SFINCS_COLOR}  # Okabe-Ito, SFINCS from the style


def _family(variant: str) -> str:
    if variant == SFINCS:
        return SFINCS
    if variant.startswith("bathtub"):
        return "bathtub"
    return variant.removesuffix("_cap")


def _pooled_csi(counts: np.ndarray) -> np.ndarray:
    return counts[..., 0] / counts.sum(axis=-1)


def tile_values(per_tile: pd.DataFrame, solver: pd.DataFrame, selection: dict
                ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str], dict[str, float]]:
    """Return per-tile CSI and core-seconds (tiles x variant, SFINCS included), run keys and pooled CSI.

    Core-seconds: a flood-model solve runs on one core, so its wall-clock time; SFINCS's wall-clock
    time times its thread count. Pooled CSI sums matched, model-only and SFINCS-only area over the
    tiles, so tiles weigh by flooded area. Every variant uses the same tiles (scored and timed for
    every selected run, SFINCS run time and threads logged). SFINCS is the reference: CSI 1.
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
    keys = {**runs, SFINCS: SFINCS}
    pooled = {v: float(_pooled_csi(np.column_stack([counts[c].loc[tiles, k].to_numpy(float) for c in COUNTS])
                                   .sum(axis=0))) for v, k in runs.items()}
    pooled[SFINCS] = 1.0
    csi_tiles = pd.DataFrame({v: csi.loc[tiles, k] for v, k in runs.items()}).assign(**{SFINCS: 1.0})
    core_tiles = pd.DataFrame({v: times.loc[tiles, k] for v, k in keys.items()})
    return csi_tiles, core_tiles, keys, pooled


def runtime_csi_table(per_tile: pd.DataFrame, solver: pd.DataFrame, selection: dict) -> pd.DataFrame:
    """Return one row per variant's selected run plus SFINCS: core-seconds and CSI, pooled and over tiles.

    The tile statistics are the median, quartiles and TILE_PERCENTILES of the per-tile values
    (tile_values); csi_tile_* weigh the tiles equally and leave out tiles without a CSI.
    """
    csi, core, keys, pooled = tile_values(per_tile, solver, selection)
    rows = []
    for variant, key in keys.items():
        t, c = core[variant].to_numpy(float), csi[variant].to_numpy(float)
        tq = np.nanpercentile(t, [TILE_PERCENTILES[0], 25, 50, 75, TILE_PERCENTILES[1]])
        cq = np.nanpercentile(c, [TILE_PERCENTILES[0], 25, 50, 75, TILE_PERCENTILES[1]])
        rows.append({"variant": variant, "run_key": key, "n_tiles": len(core),
                     "core_s_mean": float(np.nanmean(t)), "core_s_median": tq[2],
                     "core_s_tile_p5": tq[0], "core_s_tile_p25": tq[1], "core_s_tile_p75": tq[3],
                     "core_s_tile_p95": tq[4], "csi_pooled": pooled[variant], "csi_tile_median": cq[2],
                     "csi_tile_p5": cq[0], "csi_tile_p25": cq[1], "csi_tile_p75": cq[3], "csi_tile_p95": cq[4]})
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


def _box(ax, row, y: float, prefix: str, centre: float, color: str, filled: bool) -> None:
    ax.bxp([{"med": getattr(row, f"{prefix}_median" if prefix == "core_s" else f"{prefix}_tile_median"),
             "q1": getattr(row, f"{prefix}_tile_p25"), "q3": getattr(row, f"{prefix}_tile_p75"),
             "whislo": getattr(row, f"{prefix}_tile_p5"), "whishi": getattr(row, f"{prefix}_tile_p95"),
             "fliers": []}], positions=[y], vert=False, widths=0.55, patch_artist=True,
           boxprops={"facecolor": color if filled else "white", "edgecolor": color, "linewidth": 0.7},
           medianprops={"color": "black" if filled else color, "linewidth": 1.0},
           whiskerprops={"color": color, "linewidth": 0.7}, capprops={"color": color, "linewidth": 0.7})
    ax.plot(centre, y, "D", color=INK, markersize=3.2, zorder=4)


def plot(table: pd.DataFrame, path: Path) -> None:
    """Draw per-tile CSI (a) and per-tile core-seconds (b), one row per run, fastest on top."""
    apply_style()
    rows = table.sort_values("core_s_median", ascending=False).reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_MM / MM_PER_INCH, 0.3 * len(rows) + 1.0), sharey=True,
                             layout="constrained")
    for y, row in rows.iterrows():
        color = FAMILY_COLORS[_family(row.variant)]
        filled = not row.variant.endswith("_cap")
        if row.variant == SFINCS:
            axes[0].plot(1.0, y, "*", color=color, markersize=8, clip_on=False, zorder=5)
        else:
            _box(axes[0], row, y, "csi", row.csi_pooled, color, filled)
        _box(axes[1], row, y, "core_s", row.core_s_mean, color, filled)
    axes[0].set_xlim(0, 1)
    axes[0].set_xticks([0, 0.25, 0.5, 0.75, 1])
    axes[0].set_xlabel("CSI against SFINCS")
    axes[1].set_xscale("log")
    axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    axes[1].xaxis.set_minor_formatter(plt.NullFormatter())
    axes[1].set_xlabel("Core-seconds per tile (log scale)")
    axes[0].set_yticks(range(len(rows)), [_label(r) for r in rows.itertuples()], fontsize=7)
    axes[0].set_ylim(-0.6, len(rows) - 0.4)
    for ax, letter in zip(axes, "ab"):
        panel_letters(ax, letter, fontsize=8)
    save_figure(fig, path)
    plt.close(fig)


def caption(table: pd.DataFrame) -> list[str]:
    best = table[table.variant != SFINCS].sort_values("csi_pooled").iloc[-1]
    sfincs = table[table.variant == SFINCS].iloc[0]
    return [
        f"{DISPLAY_LABEL[best.variant]} has the highest pooled CSI, {best.csi_pooled:.2f} against SFINCS, at a "
        f"median {best.core_s_median:.0f} core-seconds per tile against {sfincs.core_s_median:.0f} for SFINCS "
        f"(means {best.core_s_mean:.0f} and {sfincs.core_s_mean:.0f}).",
        f"Each variant at its calibrated run (variant_selection.json) and SFINCS, on the same "
        f"{int(best.n_tiles)} tiles where every run has scores and a runtime; rows sorted by median core-seconds.",
        "Box: interquartile range over the tiles, line: median, whiskers: "
        f"{TILE_PERCENTILES[0]}th-{TILE_PERCENTILES[1]}th percentile: the variability between tiles. Diamond: "
        "(a) CSI pooled over the tiles (summed matched area over summed matched, model-only and SFINCS-only "
        "area), so tiles weigh by flooded area and it can lie outside the box; (b) mean core-seconds, which "
        "sets the total computing of a global run.",
        f"(a) Area CSI per tile, wet threshold {WET_THRESHOLD_M:g} m; SFINCS (star) is the reference, CSI = 1 by "
        "definition. (b) Core-seconds = wall-clock time x cores. Flood models: one solve on one core, including "
        "the volume cap and writing the depth raster. SFINCS: 'Total time' of sfincs.log times the threads it "
        "used (model build excluded).",
        "Colour: model family (orange bathtub, green straight-line attenuation, blue eikonal uniform rate, "
        "pink eikonal land-cover rate, dark blue SFINCS). Filled boxes: without, open boxes: with volume cap.",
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
