"""Plot the solver convergence of the SFINCS calibration's eikonal runs.

solver_convergence: rounds and outer iterations of the selected runs, the tiles stopped at the round
cap against the attenuation, and what still changes in the last round of a stopped solve
(variant_runs_solver.csv of --raster-base-dir-name, if given, else of --base-dir-name; the last-round
change of --effect-dir-name's repeated solves where that table lacks it). With --plot-effect also
round_cap_effect: what re-solving the stopped tiles with a higher cap changes
(compute_round_cap_effect.py).

Usage:
    python plot_solver_convergence.py --config <resolved_config.yml> --base-dir-name calibration_roughness_SFINCS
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
import yaml
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_paths import (  # noqa: E402
    POOLED_ROUND_CAP_EFFECT_NAME, ROUND_CAP_AT_CAP_NAME, ROUND_CAP_EFFECT_NAME, SELECTION_NAME,
)
from collect_solver_diagnostics import SOLVER_NAME  # noqa: E402
from gfm_config import read_figures_root, read_root  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from _figure_style import (  # noqa: E402
    DOUBLE_COLUMN_MM, MM_PER_INCH, MUTED, apply_style, panel_letters, save_figure, write_caption,
)

WIDTH_IN = DOUBLE_COLUMN_MM / MM_PER_INCH
# the capped variants: their selected runs share the uncapped solve
VARIANTS = ("eikonal_uniform_cap", "eikonal_landcover_cap")
SHORT = {"eikonal_uniform_cap": "Uniform rate", "eikonal_landcover_cap": "Land-cover rate"}
SOURCE = {"eikonal_uniform_cap": "uniform", "eikonal_landcover_cap": "landcover"}  # keys of max_rounds
COLORS = {"eikonal_uniform_cap": "#0072B2", "eikonal_landcover_cap": "#CC79A7"}  # as plot_runtime_vs_csi
LINESTYLES = {"eikonal_uniform_cap": "-", "eikonal_landcover_cap": "--"}
MARKERS = {"eikonal_uniform_cap": "o", "eikonal_landcover_cap": "s"}
PARAMETER_LABELS = {"eikonal_uniform_cap": "Attenuation rate (m/km)", "eikonal_landcover_cap": "Friction scale factor"}
MIN_AREA_KM2 = 0.1  # lower limit of the flooded area on the log axis and in relative changes


def final_solve_converged(inner_converged_per_outer: pd.Series) -> pd.Series:
    """Return whether the last outer iteration's solve met the tolerance ("True False ..." per run)."""
    return inner_converged_per_outer.str.split().str[-1] == "True"


def capped_share(solver: pd.DataFrame) -> pd.DataFrame:
    """Return, per variant and parameter, the % of tiles stopped at the round cap (any / final solve)."""
    s = solver[solver["variant"].isin(VARIANTS)]
    s = s.assign(any_capped=s["all_inner_converged"].astype(str) != "True",
                 final_capped=~final_solve_converged(s["inner_converged_per_outer"]))
    return (s.groupby(["variant", "parameter"])[["any_capped", "final_capped"]].mean() * 100).reset_index()


def last_round_changes(solver: pd.DataFrame, at_cap: pd.DataFrame | None, runs: dict[str, str]) -> pd.DataFrame:
    """Return the selected runs' rows with a recorded last-round change (tiles stopped at the cap).

    `at_cap` (the solves repeated at the calibration's cap) fills in for a solver table without it.
    Its rows count only where the repeat took the table's rounds: else it belongs to another calibration.
    """
    stopped = solver[solver["run_key"].isin(runs.values()) & (solver["all_inner_converged"].astype(str) != "True")]
    if "last_round_n_cells" in stopped and stopped["last_round_n_cells"].notna().any():
        return stopped.dropna(subset=["last_round_n_cells"])
    if at_cap is None:
        return stopped.iloc[:0]
    keys = ["tile_id", "run_key", "inner_rounds_per_outer"]
    columns = [c for c in at_cap if c.startswith("last_round_")]
    merged = stopped.drop(columns=columns, errors="ignore").merge(at_cap[keys + columns], on=keys)
    return merged.dropna(subset=["last_round_n_cells"])


def _ecdf(ax, values, variant: str) -> None:
    x = np.sort(values)
    ax.step(np.r_[0, x], np.r_[0, np.arange(1, len(x) + 1) / len(x) * 100], where="post",
            color=COLORS[variant], linestyle=LINESTYLES[variant], label=SHORT[variant])


def plot_convergence(solver: pd.DataFrame, runs: dict[str, str], caps: dict[str, int], max_outer: int,
                     path: Path, epsilon_m: float, last_round: pd.DataFrame) -> None:
    """Plot rounds, outer iterations, the tiles stopped at the round cap and their last-round change.

    The last-round panels are left out while `last_round` (last_round_changes) is empty.
    """
    apply_style()
    n_rows = 3 if len(last_round) else 2
    fig, axes = plt.subplots(n_rows, 2, figsize=(WIDTH_IN, 55 * n_rows / MM_PER_INCH), layout="constrained")
    share = capped_share(solver)
    selected = {v: solver[solver["run_key"] == k] for v, k in runs.items()}

    ax = axes[0, 0]
    for v, g in selected.items():
        _ecdf(ax, g["max_inner_rounds"].to_numpy(float), v)
    for cap in sorted(set(caps.values())):
        ax.axvline(cap, color=MUTED, linewidth=0.6, linestyle=":")
    ax.set_xlim(0, max(caps.values()) * 1.05)
    ax.set_ylim(0, 101)
    ax.set_xlabel("Rounds in the longest solve")
    ax.set_ylabel("Tiles (%)")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(0.92, 0.0))

    ax = axes[0, 1]
    width = 0.38
    n_max = int(max(g["outer_iterations_used"].max() for g in selected.values()))
    iterations = range(1, n_max + 1)
    for i, (v, g) in enumerate(selected.items()):
        pct = g["outer_iterations_used"].value_counts(normalize=True).reindex(iterations, fill_value=0) * 100
        ax.bar(pct.index + (i - 0.5) * width, pct, width=width, color=COLORS[v],
               hatch="///" if i else None, edgecolor="white", linewidth=0.3, label=SHORT[v])
    ax.set_xticks(iterations)
    ax.set_xlabel("Outer iterations")
    ax.set_ylabel("Tiles (%)")
    ax.legend(frameon=False, loc="upper right")

    top = max(1.0, share["any_capped"].max() * 1.15)
    for ax, v in zip(axes[1], runs):
        g = share[share["variant"] == v].sort_values("parameter")
        ax.plot(g["parameter"], g["any_capped"], color=COLORS[v], linestyle="-", marker=MARKERS[v], markersize=4,
                label="Any solve")
        ax.plot(g["parameter"], g["final_capped"], color=COLORS[v], linestyle="--", marker=MARKERS[v],
                markersize=4, markerfacecolor="white", label="Final solve")
        ax.axvline(float(selected[v]["parameter"].iloc[0]), color=MUTED, linewidth=0.6, linestyle=":")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_ylim(0, top)
        ax.set_xlabel(PARAMETER_LABELS[v])
        ax.set_ylabel("Tiles stopped at the cap (%)")
        ax.legend(frameon=False, loc="center right")
    if len(last_round):
        for ax, column, label in ((axes[2, 0], "last_round_n_cells", "Cells changing in the last round"),
                                  (axes[2, 1], "last_round_depth_change_sum_m", "Summed depth change (m)")):
            for v, key in runs.items():
                g = last_round[last_round["run_key"] == key]
                if len(g):
                    _ecdf(ax, g[column].to_numpy(float), v)
            ax.set_xscale("symlog", linthresh=1)  # zero changes are kept
            ax.set_xlim(left=0)
            ax.set_ylim(0, 101)
            ax.set_xlabel(f"{label}, log scale above 1")
            ax.set_ylabel("Stopped tiles (%)")
            ax.legend(frameon=False, loc="lower right")
    for ax, letter, label in zip(axes.flat, "abcdef", (None, None, *(SHORT[v] for v in runs), None, None)):
        panel_letters(ax, letter, fontsize=8, label=label)
    save_figure(fig, path)
    plt.close(fig)

    final = {v: share[(share["variant"] == v) & np.isclose(share["parameter"], g["parameter"].iloc[0])].iloc[0]
             for v, g in selected.items()}
    outer_ok = all((g["outer_converged"].astype(str) == "True").all() for g in selected.values())
    any_text = " and ".join(f"{f['any_capped']:.1f} % ({SHORT[v].lower()})" for v, f in final.items())
    final_text = " and ".join(f"{f['final_capped']:.1f} %" for f in final.values())
    caps_text = ", ".join(f"{SHORT[v].lower()} {caps[v]}" for v in runs)
    changes = []
    for v, key in runs.items() if len(last_round) else ():
        g = last_round[last_round["run_key"] == key]
        n_stopped = int((selected[v]["all_inner_converged"].astype(str) != "True").sum())
        n_cells, n_land = (int(g[f"last_round_{c}"].sum()) for c in ("n_cells", "n_land_cells"))
        depth_sum = float(g["last_round_depth_change_sum_m"].sum())
        largest = float(g["last_round_depth_change_max_m"].max()) if len(g) else 0.0
        changes.append(f"{SHORT[v].lower()}: {len(g)} of {n_stopped} stopped tiles, {n_cells} cells ({n_land} land), "
                       f"summed depth change {depth_sum:.1f} m ({depth_sum / max(n_cells, 1):.2f} m per changing cell), "
                       f"largest {largest:.2f} m")
    last_round_text = [
        "(e, f) Tiles with a solve stopped at the cap: the last round's change in flood depth, of the stopped solve with "
        f"the most changing cells: (e) cells whose depth changes by more than {epsilon_m:g} m (the tolerance), (f) the "
        "change summed over those cells. Every flooded cell counts, also rivers, which the scores leave out. Colours "
        "as in (a). " + "; ".join(changes) + ". The change of one round, not the distance to the converged solution.",
    ] if len(last_round) else []
    write_caption(path, [
        f"The outer loop converges on {'every tile' if outer_ok else 'not every tile'} within {n_max} of at most "
        f"{max_outer} iterations; the round cap stops a solve on {any_text} of the tiles, the final solve on "
        f"{final_text}.",
        f"Selected runs: {', '.join(runs.values())} (variant_selection.json); "
        f"{min(len(g) for g in selected.values())} tiles. The volume cap does not change the solve. Overlapping "
        "tiles are each counted. A round is four directional sweeps; an outer iteration solves once, then blocks "
        "the cells the water does not overtop.",
        f"(a) Share of tiles whose longest solve takes at most this many rounds; dotted: the cap ({caps_text}). "
        "Blue solid: uniform rate; pink dashed: land-cover rate. (b) Outer iterations used (blue plain: uniform rate, "
        "pink hatched: land-cover rate). (c, d) Share of tiles with any solve (filled, solid) or the final solve "
        "(open, dashed) stopped at the cap, against the swept parameter; dotted: the selected value.",
        *last_round_text,
        "A solve stopped in an earlier outer iteration leaves the cells it has not reached blocked for good, so a "
        "converged final solve does not prove that the cap had no effect.",
    ])
    print(f"Wrote {path}")


def plot_effect(effect: pd.DataFrame, pooled: pd.DataFrame, path: Path) -> None:
    """Plot rounds needed and the change in flooded area and CSI of the re-solved tiles."""
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 62 / MM_PER_INCH), layout="constrained")
    for v, g in effect.groupby("variant", sort=False):
        _ecdf(axes[0], g["max_rounds_used"].to_numpy(float), v)
        area = g["flooded_km2_before"].clip(lower=MIN_AREA_KM2)
        for ax, y in ((axes[1], 100 * g["flooded_change_km2"] / area), (axes[2], g["CSI_after"] - g["CSI_before"])):
            ax.plot(area, y, color=COLORS[v], marker=MARKERS[v], linestyle="none", markersize=3, alpha=0.6)
    axes[0].set_xlabel("Rounds in the longest solve")
    axes[0].set_ylabel("Re-solved tiles (%)")
    axes[0].set_ylim(0, 101)
    axes[0].set_xlim(left=0)
    axes[0].legend(frameon=False, loc="lower right")
    axes[1].set_ylabel("Change in flooded area (%)")
    axes[2].set_ylabel("Change in CSI")
    for ax in axes[1:]:
        ax.axhline(0, color=MUTED, linewidth=0.6)
        ax.set_xscale("log")
        ax.set_xlabel("Flooded area (km2, log scale)")
    for ax, letter in zip(axes, "abc"):
        panel_letters(ax, letter, fontsize=8)
    save_figure(fig, path)
    plt.close(fig)

    change = " and ".join(f"{r.CSI_after - r.CSI_before:+.4f} ({SHORT[r.variant].lower()})"
                          for r in pooled.itertuples())
    counts = ", ".join(f"{SHORT[v].lower()} {len(g)}" for v, g in effect.groupby("variant", sort=False))
    n_capped = int((~effect["converged"].astype(bool)).sum())
    write_caption(path, [
        f"Re-solving the tiles stopped at the round cap changes the CSI pooled over all tiles by {change}.",
        f"Each point is a tile and run of which any solve stopped at the calibration's cap (n: {counts}), solved "
        f"again with a cap of {int(effect['round_cap'].iloc[0])} rounds; {n_capped} still stop at it.",
        "(a) Rounds of the longest solve (blue solid: uniform rate, pink dashed: land-cover rate). (b) Flooded area "
        "on scored land (deeper than 0.1 m), after minus before, in % of before. (c) CSI against SFINCS, after "
        f"minus before. (b, c) Areas below {MIN_AREA_KM2:g} km2 count as {MIN_AREA_KM2:g} km2. Blue circles: uniform "
        "rate, pink squares: land-cover rate. Overlapping tiles are each counted.",
    ])
    print(f"Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="the calibration's resolved_config.yml (round caps)")
    parser.add_argument("--base-dir-name", default="calibration_roughness_SFINCS")
    parser.add_argument("--raster-base-dir-name", default=None,
                        help="base dir of variant_runs_solver.csv when --base-dir-name is the dedup twin")
    parser.add_argument("--effect-dir-name", default="calibration_round_cap",
                        help="re-solved runs (compute_round_cap_effect.py); ignored while missing")
    parser.add_argument("--plot-effect", action="store_true", help="also plot round_cap_effect")
    args = parser.parse_args()

    root = read_root(Path(args.config))
    base = root / args.base_dir_name
    fig_dir = read_figures_root(Path(args.config)) / "sfincs_runs" / args.base_dir_name
    fig_dir.mkdir(parents=True, exist_ok=True)
    flooding = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))["simulation"]["flooding"]
    selection = json.loads((base / SELECTION_NAME).read_text())["variants"]
    runs = {v: selection[v]["run_key"] for v in VARIANTS}
    caps = {v: int(flooding["max_rounds"][SOURCE[v]]) for v in VARIANTS}
    solver = pd.read_csv(root / (args.raster_base_dir_name or args.base_dir_name) / SOLVER_NAME)
    if solver.loc[solver.run_key.isin(runs.values()), "max_inner_rounds"].isna().all():
        print("The selected runs have no sweep rounds (eikonal_solver one_pass): no solver_convergence.png")
        return
    effect_dir = root / args.effect_dir_name
    at_cap_path = effect_dir / ROUND_CAP_AT_CAP_NAME
    last_round = last_round_changes(solver, pd.read_csv(at_cap_path) if at_cap_path.exists() else None, runs)
    if last_round.empty:
        print("No last-round change recorded: panels e and f left out (run generate_round_cap_jobs.py)")
    plot_convergence(solver, runs, caps, int(flooding["obstacle_coupling"]["max_outer_iterations"]),
                     fig_dir / "solver_convergence.png", float(flooding["waterlevel_epsilon_m"]), last_round)
    if args.plot_effect:
        plot_effect(pd.read_csv(effect_dir / ROUND_CAP_EFFECT_NAME),
                    pd.read_csv(effect_dir / POOLED_ROUND_CAP_EFFECT_NAME), fig_dir / "round_cap_effect.png")


if __name__ == "__main__":
    main()
