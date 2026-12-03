"""Render the fast-marching figure for docs/methods_02_flood_depth.md (eikonal_example_fast_marching).

Runs the production solver (src/eikonal.py, src/flood_model.py) on a synthetic coast with a
dyke whose crest is the cheapest route inland, a breach, a dry hill and a rough patch.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from affine import Affine
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))
from eikonal import UNREACHED_T, solve_eikonal  # noqa: E402
from flood_model import flood_depth_dense  # noqa: E402
import _figure_style  # noqa: E402

OUT_PATH = Path(__file__).resolve().parents[1] / "eikonal_example_fast_marching.png"

CELL_M = 30.0
N_ROWS, N_COLS = 60, 90
DYKE_COLS = slice(44, 47)
BREACH_ROWS = slice(40, 47)
HILL_CENTRE, HILL_RADIUS = (17, 22), 6.5
ROUGH_ROWS, ROUGH_COLS = slice(2, 14), slice(48, 70)
RIDGE_ROW, BREACH_ROW = 30, 43  # transects of panel (e)
STAGE_SHARES = (0.25, 0.6, 1.0)  # share of the finally accepted cells shown in (a)-(c)

LAND_COLOR = _figure_style.LAND_COLOR
DYKE_COLOR = "#4a4a46"
FRONT_COLOR = "#F0E442"  # Okabe-Ito yellow
STOPPED_COLOR = "#D55E00"  # Okabe-Ito vermillion
LEVEL_CMAP = "PuBu"
LEVEL_BOUNDS = np.arange(0.4, 2.01, 0.2)
DEPTH_BOUNDS = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
FRONT_MARKER, STOPPED_MARKER = ".", "x"  # double encoding, so the classes survive greyscale
LETTER_FONTSIZE = 8
LABEL_FONTSIZE = 7


def build_scene() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ground (m), friction (m/m), seed levels (m) along column 0 and the dyke mask."""
    rows, cols = np.mgrid[0:N_ROWS, 0:N_COLS]
    ground = 0.15 + 0.012 * cols + 0.15 * np.sin(rows / 6.0)
    ground = ground.astype(np.float32)
    hill = np.hypot(rows - HILL_CENTRE[0], cols - HILL_CENTRE[1]) < HILL_RADIUS
    ground[hill] = 2.5
    dyke = np.zeros(ground.shape, bool)
    dyke[:, DYKE_COLS] = True
    dyke[BREACH_ROWS, DYKE_COLS] = False
    ground[dyke] = 3.0
    ground[:, DYKE_COLS.stop:] = 0.35 + 0.004 * (cols[:, DYKE_COLS.stop:] - DYKE_COLS.stop)
    friction = np.full(ground.shape, 6e-4, np.float32)
    friction[ROUGH_ROWS, ROUGH_COLS] = 2.5e-3
    friction[dyke] = 1e-5  # a paved crest: the cheapest route inland, but above every water level
    seed_levels = 1.9 + 0.1 * np.cos(np.arange(N_ROWS) / 9.0)
    return ground, friction, seed_levels, dyke


def march_stage(level: np.ndarray, ground: np.ndarray, seed: np.ndarray, share: float):
    """Return (wet, stopped, front) cells once `share` of the reached cells are accepted.

    Fast marching accepts cells in order of decreasing level, so the accepted set at any moment
    is every reached cell at or above a threshold level; the front is the cells queued next to
    an accepted wet cell.
    """
    reached = np.sort(level[level > -UNREACHED_T])[::-1]
    threshold = reached[min(len(reached) - 1, int(share * len(reached)))]
    accepted = level >= threshold
    wet = accepted & ((level > ground) | seed)
    stopped = accepted & ~wet
    near_wet = np.zeros_like(wet)
    near_wet[1:] |= wet[:-1]
    near_wet[:-1] |= wet[1:]
    near_wet[:, 1:] |= wet[:, :-1]
    near_wet[:, :-1] |= wet[:, 1:]
    front = near_wet & ~accepted & (level > -UNREACHED_T)
    return wet, stopped, front, threshold


def _map_axes(ax: plt.Axes) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def make_figure() -> None:
    _figure_style.apply_style()
    ground, friction, seed_levels, dyke = build_scene()
    seed_rows, seed_cols = np.arange(N_ROWS), np.zeros(N_ROWS, int)
    seed = np.zeros(ground.shape, bool)
    seed[seed_rows, seed_cols] = True
    level, n_wet = solve_eikonal(friction, ground, seed_rows, seed_cols, seed_levels, cell_dx_m=CELL_M,
                                 cell_dy_m=CELL_M)
    depth, _ = flood_depth_dense(ground, np.zeros(ground.shape, np.int8), friction, Affine.identity(),
                                 seed_rows=seed_rows, seed_cols=seed_cols, seed_values=seed_levels,
                                 cell_dx_m=CELL_M, cell_dy_m=CELL_M)
    wet_final = (level > ground) | seed
    assert int(wet_final.sum()) == n_wet
    assert np.array_equal(depth > 0, wet_final & (level > ground))
    assert (level[dyke] < ground[dyke]).all()  # the cheap crest carries no water

    fig = plt.figure(figsize=(_figure_style.DOUBLE_COLUMN_MM / _figure_style.MM_PER_INCH, 4.55))
    top = fig.add_gridspec(1, 3, wspace=0.08, left=0.02, right=0.93, top=0.95, bottom=0.60)
    bottom = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.6], wspace=0.22, left=0.02, right=0.98, top=0.42,
                              bottom=0.10)
    level_cmap = plt.get_cmap(LEVEL_CMAP)
    level_norm = BoundaryNorm(LEVEL_BOUNDS, level_cmap.N, extend="both")
    stage_axes = [fig.add_subplot(top[0, k]) for k in range(3)]
    for ax, share, letter in zip(stage_axes, STAGE_SHARES, "abc"):
        wet, stopped, front, threshold = march_stage(level, ground, seed, share)
        ax.imshow(np.ones_like(ground), cmap=ListedColormap([LAND_COLOR]), interpolation="nearest")
        im = ax.imshow(np.where(wet, level, np.nan), cmap=level_cmap, norm=level_norm, interpolation="nearest")
        ax.imshow(np.where(dyke & ~stopped, 1, np.nan), cmap=ListedColormap([DYKE_COLOR]), interpolation="nearest")
        ax.imshow(np.where(stopped, 1, np.nan), cmap=ListedColormap([STOPPED_COLOR]), interpolation="nearest")
        ax.imshow(np.where(front, 1, np.nan), cmap=ListedColormap([FRONT_COLOR]), interpolation="nearest")
        for cells, marker in ((front, FRONT_MARKER), (stopped, STOPPED_MARKER)):
            r, c = np.nonzero(cells)
            ax.plot(c, r, ls="none", marker=marker, ms=1.4, mew=0.35, color="black")
        _map_axes(ax)
        label = "final" if share == 1.0 else f"level ≥ {threshold:.2f} m"
        _figure_style.panel_letters(ax, letter, fontsize=LETTER_FONTSIZE, label=label)
    cbar = fig.colorbar(im, ax=stage_axes, orientation="vertical", fraction=0.025, pad=0.01, extend="both")
    cbar.set_label("Water level (m)", fontsize=LABEL_FONTSIZE)
    cbar.ax.tick_params(labelsize=LABEL_FONTSIZE)
    def marked(color: str, marker: str) -> tuple:
        return (Patch(color=color), Line2D([], [], ls="none", marker=marker, ms=3, mew=0.6, color="black"))

    handles = [marked(FRONT_COLOR, FRONT_MARKER), marked(STOPPED_COLOR, STOPPED_MARKER), Patch(color=DYKE_COLOR),
               Patch(color=LAND_COLOR)]
    fig.legend(handles=handles, labels=["Front (queued)", "Reached, dry: passes no water on", "Dyke, not reached",
                                        "Land, not reached"],
               loc="center", bbox_to_anchor=(0.5, 0.52), ncol=4, frameon=False, fontsize=LABEL_FONTSIZE,
               handlelength=1.2, columnspacing=1.5)

    ax_d = fig.add_subplot(bottom[0, 0])
    depth_cmap = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.2, 0.95, len(DEPTH_BOUNDS) - 1)))
    depth_norm = BoundaryNorm(DEPTH_BOUNDS, depth_cmap.N)
    ax_d.imshow(np.ones_like(ground), cmap=ListedColormap([LAND_COLOR]), interpolation="nearest")
    im_d = ax_d.imshow(np.where(depth > 0, depth, np.nan), cmap=depth_cmap, norm=depth_norm, interpolation="nearest")
    ax_d.imshow(np.where(dyke, 1, np.nan), cmap=ListedColormap([DYKE_COLOR]), interpolation="nearest")
    for row, style in ((RIDGE_ROW, "-"), (BREACH_ROW, "--")):
        ax_d.axhline(row, color="black", lw=0.6, ls=style)
    ax_d.add_patch(plt.Rectangle((ROUGH_COLS.start - 0.5, ROUGH_ROWS.start - 0.5), ROUGH_COLS.stop - ROUGH_COLS.start,
                                 ROUGH_ROWS.stop - ROUGH_ROWS.start, fill=False, lw=0.6, ls=":", color="black"))
    _map_axes(ax_d)
    _figure_style.panel_letters(ax_d, "d", fontsize=LETTER_FONTSIZE)
    cbar_d = fig.colorbar(im_d, ax=ax_d, orientation="horizontal", fraction=0.06, pad=0.04)
    cbar_d.set_label("Flood depth (m)", fontsize=LABEL_FONTSIZE)
    cbar_d.ax.tick_params(labelsize=LABEL_FONTSIZE)

    ax_e = fig.add_subplot(bottom[0, 1])
    distance_km = np.arange(N_COLS) * CELL_M / 1000.0
    ax_e.fill_between(distance_km, 0, ground[RIDGE_ROW], step="mid", color=LAND_COLOR, lw=0)
    ax_e.step(distance_km, ground[BREACH_ROW], where="mid", color=_figure_style.MUTED, lw=0.6, ls="--")
    for row, style in ((RIDGE_ROW, "-"), (BREACH_ROW, "--")):
        wet_level = np.where(wet_final[row], level[row], np.nan)
        ax_e.plot(distance_km, wet_level, color=_figure_style.SFINCS_COLOR, lw=1.0, ls=style)
    ax_e.set_xlim(0, distance_km[-1])
    ax_e.set_ylim(0, 3.2)
    ax_e.set_xticks(np.arange(0, 2.71, 0.5))
    ax_e.set_yticks(np.arange(0, 3.1, 1.0))
    ax_e.set_xlabel("Distance from the coast (km)", fontsize=LABEL_FONTSIZE)
    ax_e.set_ylabel("Elevation (m)", fontsize=LABEL_FONTSIZE)
    ax_e.tick_params(labelsize=LABEL_FONTSIZE)
    ax_e.spines[["top", "right"]].set_visible(False)
    _figure_style.panel_letters(ax_e, "e", fontsize=LETTER_FONTSIZE)

    _figure_style.save_figure(fig, OUT_PATH)
    plt.close(fig)
    wet_behind = wet_final[:, DYKE_COLS.stop:]
    _figure_style.write_caption(OUT_PATH, [
        "Fast marching floods cells in order of decreasing water level and stops the water at "
        "the first dry cell, so a friction-cheap route over high ground carries no water.",
        f"Synthetic {N_ROWS} x {N_COLS} grid of {CELL_M:g} m cells (not a real tile), solved by the production "
        "solver (src/eikonal.py, flood_model.flood_depth_dense). Seeds along the left edge at 1.8-2.0 m; land "
        "rises gently inland; a 3 m dyke (dark grey) with a paved crest of almost zero attenuation, the "
        "cheapest route inland, is breached in one place; a 2.5 m hill stands in front of it; a rough patch "
        "(dotted box in d) attenuates four times faster than the rest.",
        "(a)-(c): the marching state after 25 %, 60 % and 100 % of the reached cells are accepted. Accepted "
        "wet cells are coloured by water level; yellow cells (dot) are the front, queued next to a wet cell; "
        "vermillion cells (cross) were reached but lie above the water arriving there, so they stay dry and pass "
        "no water on. The front advances highest level first, splits around the hill and stops at the dyke.",
        f"(d): final flood depth. The basin behind the dyke floods only through the breach "
        f"({int(wet_behind.sum())} wet cells behind the dyke); solid and dashed lines mark the transects of (e).",
        "(e): ground and water level along the two transects of (d). Ground: grey fill along the solid "
        "transect, across the dyke (the 3 m bar); grey dashed line along the dashed transect, through the "
        "breach. Water level (blue): solid across the dyke, dashed through the breach; it falls with "
        "attenuated distance from the coast and is drawn only where the cell is wet. Behind the dyke "
        "(solid) the water arrives around it, through the breach, at a lower level than it would have "
        "over the crest.",
    ])
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    make_figure()
