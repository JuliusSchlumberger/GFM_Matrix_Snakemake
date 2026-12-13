"""Table and figures of a return-period test's tiles against the mechanisms expected to act on them.

Five mechanisms could move the best attenuation parameter with the return period, each tied to a tile
characteristic (rp_test_characteristics.py):
M1 depth: SFINCS loses less level per km in deeper water (Manning: S = n^2 q^2 / h^(10/3)): it falls.
M2 volume: the storm cannot carry enough water over the coast to fill large flat land: it rises.
M3 barriers: water spills over a dune or dike only above its crest: a sudden jump.
M4 channels: rivers carry the flood inland at a low friction: the direction depends on the tile.
M5 land cover: the land a higher return period adds has another friction: the uniform rate moves, the
land-cover rate does not.
compare_return_periods.py calls tile_changes(), plot_mechanisms() and plot_same_parameter().
"""

from __future__ import annotations

import string
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator
from scipy.stats import spearmanr

_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))
from calibration_paths import scenario_label  # noqa: E402
from calibration_results import DISPLAY_LABEL  # noqa: E402
from rp_test_characteristics import HIGH_RP, LOW_RP  # noqa: E402

sys.path.insert(0, str(_THIS_DIR.parent / "src"))
from figure_style import (  # noqa: E402
    DOUBLE_COLUMN_MM, FLOOD_MODEL_STYLES, INK, MM_PER_INCH, MUTED, panel_letters, save_figure, write_caption,
)

LOW, HIGH = scenario_label(LOW_RP), scenario_label(HIGH_RP)
TABLE_NAME = "rp_tile_changes.csv"
MECHANISMS_FIGURE_NAME = "rp_mechanisms.png"
SAME_PARAMETER_FIGURE_NAME = "rp_same_parameter.png"
CHARACTERISTICS = ("level_rise_m", "zone_growth_km2_per_m_per_km", "storage_inflow_ratio_rp500",
                   "enclosed_rp500_pct", "river_pct", "friction_shift_m_per_km", "zone_rp10_km2")
N_LEVEL_GROUPS = 5  # groups of tiles by level rise in the same-parameter figure
OUTLIER_QUANTILES = (0.005, 0.995)  # the same-parameter figure's y axes span these; the caption counts the rest
LEVEL_RISE_TICKS_M = (0.03, 0.1, 0.3, 1.0, 3.0)
COLOUR_NAMES = {"#CC79A7": "purple", "#0072B2": "blue", "#009E73": "green"}
MARKER_NAMES = {"o": "circles", "s": "squares", "^": "triangles"}


class Panel(NamedTuple):
    """One panel of the mechanisms figure: a characteristic in three groups of tiles."""

    column: str
    scale: float
    digits: int
    header: str
    xlabel: str
    expected: str
    size_only: bool = False  # the size of the change, whatever its direction


PANELS = (
    Panel("level_rise_m", 1, 2, "M1 Depth", f"Peak level rise, {LOW} to {HIGH} (m)", "expected: falls"),
    Panel("zone_growth_km2_per_m_per_km", 1, 2, "M1 against M2", "Flood growth (km² per m per km coast)",
          "expected: M1 falls, M2 rises"),
    Panel("storage_inflow_ratio_rp500", 100, 1, "M2 Volume", f"Storage / storm inflow, {HIGH} (%)", "expected: rises"),
    Panel("enclosed_rp500_pct", 1, 0, "M3 Barriers", "Flooded area behind a sill (%)", "expected: sudden jump"),
    Panel("river_pct", 1, 2, "M4 Channels", "River cells (%)", "expected: larger", size_only=True),
    Panel("friction_shift_m_per_km", 1, 0, "M5 Land cover", f"Friction of the land {HIGH} adds",
          "expected: uniform rate follows"),
)


def tile_changes(factors: pd.DataFrame, characteristics: pd.DataFrame) -> pd.DataFrame:
    """Return per scored tile and variant how its best parameter and its CSI change from LOW to HIGH.

    `factors`: compare_return_periods.per_tile_factors with HIGH as its reference scenario.
    parameter_log2_change: log2 of the best-CSI parameter at HIGH over that at LOW.
    CSI_change_same_parameter: the CSI at LOW minus the CSI at HIGH, both at HIGH's best parameter.
    CSI_gain_retuned: the highest CSI at LOW minus the CSI there at HIGH's best parameter.
    Tiles without characteristics or a level rise are left out.
    """
    scored = factors[factors["scored"]].set_index(["variant", "tile_id"])
    low, high = scored[scored["scenario"] == LOW], scored[scored["scenario"] == HIGH]
    out = pd.DataFrame({
        "parameter_low": low["best_CSI_parameter"], "parameter_high": high["best_CSI_parameter"],
        "CSI_high": high["best_CSI"], "CSI_low_same_parameter": low["CSI_at_reference_parameter"],
        "CSI_low_best": low["best_CSI"]}).dropna()
    if (out[["parameter_low", "parameter_high"]] <= 0).any(axis=None):
        raise ValueError("a best parameter of 0 has no relative change: leave 0 out of the sweep grid")
    out["parameter_log2_change"] = np.log2(out["parameter_high"] / out["parameter_low"])
    out["CSI_change_same_parameter"] = out["CSI_low_same_parameter"] - out["CSI_high"]
    out["CSI_gain_retuned"] = out["CSI_low_best"] - out["CSI_low_same_parameter"]
    rising = characteristics[characteristics["level_rise_m"] > 0]
    return out.reset_index().merge(rising[["tile_id", *CHARACTERISTICS]], on="tile_id", how="inner",
                                   validate="many_to_one")


def equal_groups(values: pd.Series, n: int) -> pd.Series:
    """Return the group 0 ... n - 1 of each value, by rank: the groups hold equally many values."""
    return np.ceil(values.rank(method="first") * n / len(values)).astype(int) - 1


def panel_groups(values: pd.Series, panel: Panel) -> tuple[pd.Series, list[str]]:
    """Return each tile's group in `panel` and the three groups' labels; `values` in the axis's unit."""
    if panel.column == "friction_shift_m_per_km":
        return np.sign(values).astype(int) + 1, ["lower", "equal", "higher"]
    group = equal_groups(values, 3)
    lo, hi = (f"{values[group <= g].max():.{panel.digits}f}" for g in (0, 1))
    return group, [f"≤ {lo}", f"{lo}–{hi}", f"> {hi}"]


def mean_interval(values: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, float]:
    """Return the mean of `values` and its 95 % bootstrap interval; NaN without any value."""
    if not len(values):
        return np.nan, np.nan, np.nan
    draws = np.random.default_rng(seed).integers(0, len(values), (n_boot, len(values)))
    return float(values.mean()), *(float(q) for q in np.quantile(values[draws].mean(axis=1), (0.025, 0.975)))


def _percent(log2_change):
    return 100.0 * (2.0 ** np.asarray(log2_change) - 1.0)


def _variants(changes: pd.DataFrame) -> list[str]:
    return [v for v in FLOOD_MODEL_STYLES if (changes["variant"] == v).any()]


def _join(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _style_line(variants: list[str]) -> str:
    return "Flood model: " + "; ".join(
        f"{DISPLAY_LABEL[v]} {COLOUR_NAMES[FLOOD_MODEL_STYLES[v][0]]} {MARKER_NAMES[FLOOD_MODEL_STYLES[v][1]]}"
        for v in variants) + "."


def _tiles_line(changes: pd.DataFrame) -> str:
    return (f"The {changes['tile_id'].nunique()} tiles scored at every return period of the comparison; each counts "
            "once, without the draw's design weights.")


def _signed(value: float, digits: int) -> str:
    return f"{value:+.{digits}f}"


def _mechanisms_caption(changes: pd.DataFrame, variants: list[str], n_boot: int) -> list[str]:
    by_variant = {v: changes[changes["variant"] == v] for v in variants}
    overall, by_rise = [], []
    for v, d in by_variant.items():
        mean = d["parameter_log2_change"].groupby(equal_groups(d["level_rise_m"], 3)).mean()
        overall.append(f"{_signed(_percent(d['parameter_log2_change'].mean()), 0)} % ({DISPLAY_LABEL[v]})")
        by_rise.append(f"{_signed(_percent(mean.iloc[0]), 0)} and {_signed(_percent(mean.iloc[-1]), 0)} %")
    tiles = changes.drop_duplicates("tile_id")
    full = int((tiles["storage_inflow_ratio_rp500"] >= 1).sum())
    size_r = spearmanr(tiles["river_pct"], tiles["zone_rp10_km2"]).statistic
    return [
        f"From {LOW} to {HIGH} the parameter of a tile's highest CSI against SFINCS changes by {_join(overall)} on "
        f"average; in the thirds of the tiles whose peak level rises least and most by {'; '.join(by_rise)}.",
        f"{_tiles_line(changes)} Three groups per characteristic, the number of tiles in brackets: of equal size, in "
        f"(f) by whether the land flooded at {HIGH} only has a lower, equal or higher median friction rate than the "
        f"land flooded at {LOW}.",
        f"(a-d, f) Geometric-mean change of the highest-CSI parameter from {LOW} to {HIGH}; (e) geometric-mean size of "
        f"that change, whatever its direction. Bars: 95 % bootstrap interval of the mean ({n_boot} resamples of the "
        "group's tiles). Grey text: what the mechanism lets expect as the characteristic grows.",
        "(a) M1, depth: SFINCS loses less water level per km in deeper water, so the parameter should fall, most "
        "where the peak level rises most. (b) M1 and M2 both act most on flat land, in opposite directions; flood "
        f"growth: the area the connected bathtub gains from the {LOW} to the {HIGH} level, per metre of level and km "
        "of coast. (c) M2, volume: the storm cannot carry enough water over the coast to fill large flat land, so "
        "the parameter should rise; storage over the volume that enters during the storm, at 100 % or more in "
        f"{full} tiles. (d) M3, barriers: water spills over a dune or dike only above its crest, so the parameter "
        "should jump. (e) M4, channels: rivers carry the flood inland, with a direction that depends on the tile; "
        f"tiles with few river cells also flood less area (rank correlation {size_r:.2f}), where the best parameter "
        "is less certain. (f) M5, land cover: the uniform rate should follow the friction of the added land, the "
        "land-cover rate should not move.",
        _style_line(variants),
    ]


def plot_mechanisms(changes: pd.DataFrame, out: Path, n_boot: int, seed: int) -> None:
    """Plot the change of the best parameter per group of tiles, one panel per expected mechanism."""
    variants = _variants(changes)
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE_COLUMN_MM / MM_PER_INCH, 4.9), layout="constrained")
    signed = [ax for ax, panel in zip(axes.flat, PANELS) if not panel.size_only]
    for ax in signed[1:]:
        ax.sharey(signed[0])
    for letter, ax, panel in zip(string.ascii_lowercase, axes.flat, PANELS):
        values = changes.drop_duplicates("tile_id").set_index("tile_id")[panel.column].dropna() * panel.scale
        group, labels = panel_groups(values, panel)
        for k, variant in enumerate(variants):
            change = changes[changes["variant"] == variant].set_index("tile_id")["parameter_log2_change"]
            change = change[change.index.isin(values.index)]
            change = change.abs() if panel.size_only else change
            of_tile = group.loc[change.index]
            mean, lo, hi = _percent([mean_interval(change[of_tile == g].to_numpy(), n_boot, seed) for g in range(3)]).T
            color, marker = FLOOD_MODEL_STYLES[variant]
            ax.errorbar(np.arange(3) + 0.2 * (k - (len(variants) - 1) / 2), mean, yerr=[mean - lo, hi - mean],
                        color=color, marker=marker, ms=4, lw=0, elinewidth=1.0, label=DISPLAY_LABEL[variant])
        ax.set_xticks(range(3), [f"{label}\n({int((group == g).sum())})" for g, label in enumerate(labels)])
        ax.set_xlim(-0.5, 2.5)
        ax.set_xlabel(panel.xlabel, fontsize=7.5)
        ax.set_ylabel("Size of the change (%)" if panel.size_only else "Change of best parameter (%)", fontsize=7.5)
        ax.yaxis.set_major_locator(MaxNLocator(5, steps=(1, 2, 2.5, 5, 10)))
        if panel.size_only:
            ax.set_ylim(bottom=0)
        else:
            ax.axhline(0, color=MUTED, lw=0.6, zorder=0)
        ax.tick_params(labelsize=7)
        panel_letters(ax, letter, fontsize=8, label=panel.header)
    for ax, panel in zip(axes.flat, PANELS):  # room for the expectation above the highest interval
        if panel.size_only or ax is signed[0]:
            bottom, top = ax.get_ylim()
            ax.set_ylim(bottom, top + 0.12 * (top - bottom))
        ax.text(0.98, 0.98, panel.expected, transform=ax.transAxes, ha="right", va="top", fontsize=7, color=MUTED)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(variants), frameon=False, fontsize=7)
    save_figure(fig, out)
    plt.close(fig)
    write_caption(out, _mechanisms_caption(changes, variants, n_boot))
    print(f"wrote {out}")


def _same_parameter_caption(changes: pd.DataFrame, variants: list[str], correlations: list[str],
                            outside: list[str]) -> list[str]:
    least, most, gain = [], [], []
    for v in variants:
        d = changes[changes["variant"] == v]
        means = d[["CSI_change_same_parameter", "CSI_gain_retuned"]].groupby(
            equal_groups(d["level_rise_m"], N_LEVEL_GROUPS)).mean()
        least.append(_signed(means.iloc[0, 0], 3))
        most.append(_signed(means.iloc[-1, 0], 3))
        gain.append(_signed(means.iloc[-1, 1], 3))
    n = len(variants)
    top, bottom = string.ascii_lowercase[:n], string.ascii_lowercase[n:2 * n]
    return [
        f"With each tile's best {HIGH} parameter kept, the CSI against SFINCS at {LOW} differs from that at {HIGH} by "
        f"{_join(least)} on average in the fifth of the tiles whose peak level differs least between the two, and by "
        f"{_join(most)} where it differs most; the best {LOW} parameter would change the CSI there by {_join(gain)} "
        f"({', '.join(DISPLAY_LABEL[v] for v in variants)}).",
        f"{_tiles_line(changes)} x axis (logarithmic): the tile's {HIGH} minus its {LOW} peak level, the median over "
        "its boundary stations.",
        f"({', '.join(top)}) Per tile, its CSI at {LOW} minus that at {HIGH}, both with the parameter of its highest "
        f"CSI at {HIGH}; below 0: worse agreement with SFINCS at {LOW}. ({', '.join(bottom)}) Its highest CSI at {LOW} "
        f"minus its CSI at {LOW} with the {HIGH} parameter.",
        f"Points: tiles. Black: median and interquartile range of {N_LEVEL_GROUPS} equal groups of tiles by peak-level "
        f"difference, at the group's geometric mean. Spearman rank correlation with the peak-level difference: "
        f"{', '.join(correlations)}. Tiles beyond the y axis, not drawn but counted in every number: "
        f"{', '.join(outside)}.",
        _style_line(variants),
    ]


def plot_same_parameter(changes: pd.DataFrame, out: Path) -> None:
    """Plot the CSI change at each tile's best HIGH parameter, and what re-tuning gains, against the level rise."""
    variants = _variants(changes)
    rows = (("CSI_change_same_parameter", f"CSI at {LOW} minus {HIGH},\nsame parameter"),
            ("CSI_gain_retuned", f"CSI at {LOW} gained by\nre-tuning for {LOW}"))
    fig, axes = plt.subplots(2, len(variants), figsize=(DOUBLE_COLUMN_MM / MM_PER_INCH, 4.7), layout="constrained",
                             sharex=True, sharey="row", squeeze=False)
    correlations, outside = [], []
    for i, (column, ylabel) in enumerate(rows):
        lo, hi = changes[column].quantile(OUTLIER_QUANTILES)
        pad = 0.04 * max(hi - lo, 0.01)
        for j, variant in enumerate(variants):
            ax, letter = axes[i, j], string.ascii_lowercase[i * len(variants) + j]
            color, marker = FLOOD_MODEL_STYLES[variant]
            d = changes[changes["variant"] == variant]
            rise, y = d["level_rise_m"], d[column]
            drawn = y.between(lo, hi)
            ax.scatter(rise[drawn], y[drawn], s=6, color=color, marker=marker, alpha=0.35, linewidths=0,
                       rasterized=True)
            group = equal_groups(rise, N_LEVEL_GROUPS)
            q = y.groupby(group).quantile([0.25, 0.5, 0.75]).unstack()
            ax.errorbar(np.exp(np.log(rise).groupby(group).mean()), q[0.5], yerr=[q[0.5] - q[0.25], q[0.75] - q[0.5]],
                        color=INK, marker="o", ms=3.5, lw=1.0, elinewidth=1.0, zorder=3)
            ax.axhline(0, color=MUTED, lw=0.6, zorder=0)
            rank = spearmanr(rise, y)
            p_text = "p < 0.001" if rank.pvalue < 0.001 else f"p = {rank.pvalue:.2g}"
            correlations.append(f"({letter}) {rank.statistic:+.2f} ({p_text})")
            outside.append(f"({letter}) {int((~drawn).sum())}")
            panel_letters(ax, letter, fontsize=8, label=DISPLAY_LABEL[variant] if i == 0 else None)
            ax.tick_params(labelsize=7)
        axes[i, 0].set_ylim(lo - pad, hi + pad)
        axes[i, 0].yaxis.set_major_locator(MaxNLocator(5, steps=(1, 2, 2.5, 5, 10)))
        axes[i, 0].set_ylabel(ylabel, fontsize=7.5)
    axes[0, 0].set_xscale("log")
    axes[0, 0].xaxis.set_major_locator(FixedLocator(LEVEL_RISE_TICKS_M))
    axes[0, 0].xaxis.set_minor_locator(NullLocator())
    axes[0, 0].xaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:g}"))
    for ax in axes[1]:
        ax.set_xlabel(f"Peak level, {HIGH} minus {LOW} (m)", fontsize=7.5)
    save_figure(fig, out)
    plt.close(fig)
    write_caption(out, _same_parameter_caption(changes, variants, correlations, outside))
    print(f"wrote {out}")
