"""Plot each variant's selected run and SFINCS as mean runtime per tile against pooled CSI.

Reads variant_selection.json and variant_runs_per_tile.csv of --base-dir-name and
variant_runs_solver.csv (collect_solver_diagnostics.py) of --raster-base-dir-name, if given, else
of the base dir. Writes runtime_vs_csi.png/.pdf/.txt and runtime_vs_csi.csv.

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
from gfm_config import read_figures_root, read_root  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from _figure_style import (  # noqa: E402
    DOUBLE_COLUMN_MM, MM_PER_INCH, SFINCS_COLOR, apply_style, panel_letters, save_figure, write_caption,
)

FIGURE_NAME = "runtime_vs_csi"
SFINCS = "sfincs"
N_BOOTSTRAP = 2000
CI_PCT = 95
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


def _ci(draws: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(draws, [(100 - CI_PCT) / 2, (100 + CI_PCT) / 2])
    return float(lo), float(hi)


def runtime_csi_table(per_tile: pd.DataFrame, solver: pd.DataFrame, selection: dict, seed: int = 0) -> pd.DataFrame:
    """Return one row per variant's selected run plus SFINCS: mean runtime and pooled CSI with CIs.

    Pooled CSI sums matched, model-only and SFINCS-only area over the tiles, so tiles weigh by
    flooded area. Every row uses the same tiles of the selection group (scored and timed for every
    selected run, SFINCS run time logged) and the same bootstrap resamples of them. SFINCS is the
    reference: its CSI is 1 by definition. csi_tile_median weighs the tiles equally and leaves out
    tiles without a CSI (neither map wet).
    """
    group = selection["select_group"]
    runs = {v: e["run_key"] for v, e in selection["variants"].items()}
    scores = per_tile[per_tile.run_key.isin(runs.values())]
    if group != "all":
        scores = scores[scores.group == group]
    counts = {c: scores.pivot(index="tile_id", columns="run_key", values=c) for c in COUNTS}
    csi = scores.pivot(index="tile_id", columns="run_key", values="CSI")
    times = solver[solver.run_key.isin(runs.values())].pivot(index="tile_id", columns="run_key", values="runtime_s")
    times[SFINCS] = solver.groupby("tile_id").sfincs_s.first()
    tiles = times.dropna().index
    for c in counts.values():
        tiles = tiles.intersection(c.dropna().index)
    if tiles.empty:
        raise SystemExit("no tile has scores and a runtime for every selected run")
    resamples = np.random.default_rng(seed).integers(0, len(tiles), size=(N_BOOTSTRAP, len(tiles)))
    rows = []
    for variant, key in [*runs.items(), (SFINCS, SFINCS)]:
        t = times.loc[tiles, key].to_numpy(float)
        t_lo, t_hi = _ci(t[resamples].mean(axis=1))
        if key == SFINCS:
            csi_pooled, csi_lo, csi_hi, csi_median = 1.0, 1.0, 1.0, 1.0
        else:
            n = np.column_stack([counts[c].loc[tiles, key].to_numpy(float) for c in COUNTS])
            csi_pooled = float(_pooled_csi(n.sum(axis=0)))
            csi_lo, csi_hi = _ci(_pooled_csi(n[resamples].sum(axis=1)))
            csi_median = float(csi.loc[tiles, key].median())
        rows.append({"variant": variant, "run_key": key, "n_tiles": len(tiles),
                     "runtime_mean_s": t.mean(), "runtime_ci_lo_s": t_lo, "runtime_ci_hi_s": t_hi,
                     "csi_pooled": csi_pooled, "csi_ci_lo": csi_lo, "csi_ci_hi": csi_hi,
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
    for row in table.sort_values("runtime_mean_s").itertuples():
        color = FAMILY_COLORS[_family(row.variant)]
        capped = row.variant.endswith("_cap")
        ax.errorbar(row.runtime_mean_s, row.csi_pooled,
                    xerr=[[row.runtime_mean_s - row.runtime_ci_lo_s], [row.runtime_ci_hi_s - row.runtime_mean_s]],
                    yerr=[[row.csi_pooled - row.csi_ci_lo], [row.csi_ci_hi - row.csi_pooled]],
                    fmt=_marker(row.variant), ms=9 if row.variant == SFINCS else 6, color=color,
                    mfc="white" if capped else color, mew=1.0, elinewidth=0.8, capsize=2, label=_label(row))
    ax.set_xscale("log")
    ax.set_xlabel("Mean runtime per tile (s, log scale)")
    ax.set_ylabel("Pooled CSI against SFINCS")
    y_min = np.floor((table.csi_ci_lo.min() - 0.02) * 20) / 20
    ax.set_ylim(y_min, 1.02)
    ax.set_yticks(np.arange(1.0, y_min - 1e-9, -0.1))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks([t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000)
                   if table.runtime_ci_lo_s.min() / 1.5 <= t <= table.runtime_ci_hi_s.max() * 1.5])
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7)
    panel_letters(ax, "a", fontsize=9)
    save_figure(fig, path)
    plt.close(fig)


def caption(table: pd.DataFrame, group: str) -> list[str]:
    best = table[table.variant != SFINCS].sort_values("csi_pooled").iloc[-1]
    sfincs = table[table.variant == SFINCS].iloc[0]
    return [
        f"{DISPLAY_LABEL[best.variant]} has the highest pooled CSI, {best.csi_pooled:.2f} against SFINCS, in "
        f"{best.runtime_mean_s:.0f} s per tile, {sfincs.runtime_mean_s / best.runtime_mean_s:.0f} times "
        f"faster than SFINCS ({sfincs.runtime_mean_s:.0f} s).",
        f"Each variant at its calibrated run (variant_selection.json) and SFINCS, on the same "
        f"{int(best.n_tiles)} tiles ({group} group) where every run has scores and a runtime.",
        "x: mean wall-clock time per tile (log scale). Flood models: one solve on one core, including "
        "the volume cap and writing the depth raster, in parallel with one solve per core of the job. SFINCS: 'Total time' "
        "of sfincs.log, on all cores of the job (model build excluded).",
        "y: area CSI against SFINCS pooled over the tiles (summed matched area over summed matched, "
        "model-only and SFINCS-only area; wet threshold 0.1 m), so tiles weigh by flooded area. SFINCS "
        "is the reference, CSI = 1 by definition. The y axis does not start at zero.",
        f"Error bars: {CI_PCT} % bootstrap confidence intervals of the mean runtime and the pooled CSI "
        f"({N_BOOTSTRAP} resamples of the tiles, the same for every run).",
        "Colour: model family (orange bathtub, green straight-line attenuation, blue eikonal uniform rate, "
        "pink eikonal land-cover rate, dark blue star SFINCS). Open markers: with volume cap; triangle: "
        "bathtub without connectivity.",
    ]


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(repo_root / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--base-dir-name", default="calibration_roughness_SFINCS")
    parser.add_argument("--raster-base-dir-name", default=None,
                        help="base dir holding variant_runs_solver.csv when --base-dir-name has none (dedup)")
    parser.add_argument("--tile-ids-file", default=None, help="restrict to these tiles (default: every tile with a result)")
    args = parser.parse_args()

    root = read_root(Path(args.config))
    base_dir = root / args.base_dir_name
    solver_dir = root / (args.raster_base_dir_name or args.base_dir_name)
    selection = json.loads((base_dir / SELECTION_NAME).read_text())
    per_tile = pd.read_csv(base_dir / PER_TILE_NAME)
    if args.tile_ids_file:
        ids = Path(args.tile_ids_file).read_text().split()
        per_tile = per_tile[per_tile["tile_id"].astype(str).isin(ids)]
    table = runtime_csi_table(per_tile, pd.read_csv(solver_dir / SOLVER_NAME), selection)
    table.to_csv(base_dir / f"{FIGURE_NAME}.csv", index=False)
    fig_dir = read_figures_root(Path(args.config)) / "sfincs_runs" / args.base_dir_name
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"{FIGURE_NAME}.png"
    plot(table, path)
    write_caption(path, caption(table, selection["select_group"]))
    print(table.round(3).to_string(index=False))
    print(f"wrote {path} and {base_dir / f'{FIGURE_NAME}.csv'}")


if __name__ == "__main__":
    main()
