"""Compare the calibrated parameter of the SFINCS calibration across scenarios and tiles.

A return-period test runs the calibration once per scenario (a return period at an SLR level) on the same
tiles, in the base dirs <base>/RP<rp> (SLR_0) and <base>/RP<rp>_SLR_<mm> under paths.root
(calibration_paths.scenario_label). Reads their _analysis/variant_runs_per_tile.csv; writes rp_pooled.csv,
rp_factor_summary.csv, rp_per_tile_factors.csv and rp_tile_shifts.csv to <base>/_analysis/, and
rp_factor_comparison.png to <figures_root>/sfincs_runs/<base>/. With the test's draw
(<base>/_analysis/rp_test_sample.csv, rp_test_sample.py) the pooled counts carry each tile's design
weight and the bootstrap resamples within the draw's cells. With RP10 and RP500 and the tiles'
characteristics (<base>/_analysis/tile_characteristics.csv) it also writes rp_tile_changes.csv and adds
the figure's row of the CSI lost at RP10 against the peak-level difference.

Usage:
    python compare_return_periods.py --base-dir-name sfincs_rp_test [--return-periods 10 100 500]
        [--slr-scenarios RP100_SLR_1000] [--reference RP100]
"""

from __future__ import annotations

import argparse
import string
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent

sys.path.insert(0, str(_THIS_DIR))
from calibration_paths import (  # noqa: E402
    ANALYSIS_DIR, FIGURES_DIR, PER_TILE_NAME, WATERLEVEL_NAME, parse_scenario, rp_test_base_name, scenario_label,
)
from calibration_results import COUNTS, COUNTS_POP, DISPLAY_LABEL, SHORT_LABEL  # noqa: E402
from flood_agreement import metrics_from_counts  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from gfm_config import read_figures_root, read_root  # noqa: E402
from rp_test_characteristics import HIGH_RP, LOW_RP, read_characteristics  # noqa: E402

sys.path.insert(0, str(_REPO_ROOT / "src"))
from config_utils import retry_transient_io  # noqa: E402
from rp_test_sample import MIN_ZONE_RP10_KM2, SAMPLE_NAME, design_weights, read_sample  # noqa: E402
from figure_style import (  # noqa: E402
    DOUBLE_COLUMN_MM, INK, MM_PER_INCH, MUTED, apply_style, panel_letters, save_figure, write_caption,
)

LOW, HIGH = scenario_label(LOW_RP), scenario_label(HIGH_RP)  # the scenarios rp_tile_changes.csv compares
TILE_CHANGES_NAME = "rp_tile_changes.csv"
INTERVAL_QUANTILES = (0.05, 0.95)  # bootstrap intervals
NO_SHIFT_ATOL = 1e-9  # parameter changes below this are float noise: the tile does not shift
NEAR_SHIFT = 0.05  # one step of the default sweep grids
REQUIRED_COLUMNS = ("tile_id", "run_key", "variant", "parameter", *COUNTS, "CSI", "bias")
POOLED_NAME = "rp_pooled.csv"
FACTOR_SUMMARY_NAME = "rp_factor_summary.csv"
PER_TILE_FACTORS_NAME = "rp_per_tile_factors.csv"
TILE_SHIFTS_NAME = "rp_tile_shifts.csv"
POOLED_CHOICES_NAME = "rp_pooled_choices.csv"
FIGURE_NAME = "rp_factor_comparison.png"
FIGURE_VARIANTS = ("straight_line", "eikonal_uniform", "eikonal_landcover")  # figure rows
PARAMETER_AXIS = {  # variant -> its parameter's axis name, short name, unit
    "eikonal_landcover": ("Friction scale factor", "Factor", ""),
    "eikonal_uniform": ("Attenuation rate", "Rate", "m/km"),
    "straight_line": ("Attenuation rate", "Rate", "m/km"),
}
HIGH_CSI_LOSS = 0.05
# classes of the CSI lost at LOW with HIGH's best parameter: none, then up to each bound, then above the last
LOSS_CLASS_BOUNDS = (0.01, HIGH_CSI_LOSS)
LOSS_CLASS_LABELS = ("0", "≤ 0.01", "≤ 0.05", "> 0.05")
# pooled_choices' choice -> (legend text with {ref}, edge colour, line style of its violin)
CHOICE_STYLES = {"own": ("Each tile's own best", INK, "-"),
                 "reference": ("Each tile's {ref} best", INK, "--"),
                 "global": ("One {ref} value for all tiles", MUTED, "-")}
CHOICE_OFFSETS = (-0.27, 0.0, 0.27)  # violin positions of the three choices around their scenario
ROUND_TICK_STEPS = (1, 2, 2.5, 5, 10)
_SIDE_TEXT = {"below": "below the grid", "above": "above the grid", "undefined": "undefined"}


class RPComparison(NamedTuple):
    """The rp_*.csv tables of a return-period test, with the tile counts and settings behind them."""

    pooled: pd.DataFrame
    factor_summary: pd.DataFrame
    per_tile_factors: pd.DataFrame
    tile_shifts: pd.DataFrame
    scenarios: list[str]  # scenario_label, in the order compared
    n_tiles_flooded: dict[str, int]  # per scenario, before requiring the flood at every one
    n_tiles_scored: int
    reference: str
    min_flood_km2: float
    n_boot: int
    weighting: str  # "": every tile once; "phase A" or "draw": by the inverse inclusion probability
    pooled_choices: pd.DataFrame  # pooled CSI per scenario with three choices of the parameter (pooled_choices)
    choice_tile_csi: pd.DataFrame  # each tile's CSI under those choices: variant, scenario, choice, tile_id, CSI


def bias_crossings(parameter: np.ndarray, bias: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per row of `bias` the parameter where it first falls through 1, and that crossing's side.

    `parameter` is ascending; `bias` is (rows, parameters), NaN where a run has no bias (skipped). The
    crossing interpolates linearly between the last grid point above 1 and the first at or below it.
    Side: "within" (found), "below" (bias < 1 already at the smallest parameter), "above" (bias > 1 at
    every parameter) or "undefined" (no bias at all); the crossing is NaN unless "within".
    """
    p = np.asarray(parameter, dtype=float)
    b = np.atleast_2d(np.asarray(bias, dtype=float))
    rows = np.arange(b.shape[0])
    finite = np.isfinite(b)
    at_or_below = finite & (b <= 1.0)
    j = at_or_below.argmax(axis=1)
    last_finite = np.maximum.accumulate(np.where(finite, np.arange(b.shape[1]), -1), axis=1)
    k = np.where(j > 0, last_finite[rows, j - 1], -1)  # the grid point above 1 just before j, if any
    k_safe = np.maximum(k, 0)
    b_j, b_k = b[rows, j], b[rows, k_safe]
    with np.errstate(divide="ignore", invalid="ignore"):
        interpolated = p[k_safe] + (b_k - 1.0) / (b_k - b_j) * (p[j] - p[k_safe])
    side = np.select([~finite.any(axis=1), ~at_or_below.any(axis=1), (k < 0) & (b_j < 1.0)],
                     ["undefined", "above", "below"], default="within")
    crossing = np.where(side == "within", np.where(k < 0, p[j], interpolated), np.nan)
    return crossing, side


def best_parameters(parameter: np.ndarray, csi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per row of `csi` the parameter of its highest CSI, that CSI, and the CSI range over the grid.

    `parameter` is ascending and ties go to the smallest parameter. NaN CSIs are skipped; a row
    without any is NaN throughout.
    """
    p = np.asarray(parameter, dtype=float)
    c = np.atleast_2d(np.asarray(csi, dtype=float))
    finite = np.isfinite(c)
    has_csi = finite.any(axis=1)
    highest = np.where(finite, c, -np.inf)
    i = highest.argmax(axis=1)  # first maximum
    csi_range = highest.max(axis=1) - np.where(finite, c, np.inf).min(axis=1)
    return (np.where(has_csi, p[i], np.nan), np.where(has_csi, c[np.arange(len(c)), i], np.nan),
            np.where(has_csi, csi_range, np.nan))


def sfincs_flood(per_tile: pd.DataFrame) -> pd.DataFrame:
    """Return SFINCS's flooded area (matched + sfincs_only) per scenario and tile_id as sfincs_flood_km2.

    SFINCS's extent does not depend on the run, so every run of a tile carries the same area.
    """
    flood_km2 = per_tile["matched_km2"] + per_tile["sfincs_only_km2"]
    return (per_tile.assign(sfincs_flood_km2=flood_km2)
            .groupby(["scenario", "tile_id"], as_index=False)["sfincs_flood_km2"].max())


def scored_tiles(flood: pd.DataFrame, scenarios: Sequence[str],
                 min_flood_km2: float) -> tuple[np.ndarray, dict[str, int]]:
    """Return the tiles SFINCS floods by at least `min_flood_km2` in every scenario, sorted.

    Also returns, per scenario, how many tiles it floods that much there. Comparing two scenarios
    needs a flood in both; a tile missing in one scenario fails there.
    """
    flooded = flood[flood["scenario"].isin(scenarios) & (flood["sfincs_flood_km2"] >= min_flood_km2)]
    per_scenario = {s: int((flooded["scenario"] == s).sum()) for s in scenarios}
    n_scenarios = flooded.groupby("tile_id")["scenario"].nunique()
    return np.sort(n_scenarios.index[n_scenarios == len(set(scenarios))].to_numpy()), per_scenario


def pooled_table(per_tile: pd.DataFrame, tiles: np.ndarray, weights: pd.Series | None = None) -> pd.DataFrame:
    """Pool every run in every scenario over `tiles`: counts summed over the tiles, then scored.

    `weights` (tile_id -> design weight) scale each tile's counts; None counts every tile once.
    """
    rows = []
    rows_of_tiles = per_tile[per_tile["tile_id"].isin(tiles)]
    if weights is not None:
        w = rows_of_tiles["tile_id"].map(weights).to_numpy(dtype=float)
        rows_of_tiles = rows_of_tiles.assign(**{c: rows_of_tiles[c] * w for c in (*COUNTS, *COUNTS_POP)})
    for (scenario, variant, run_key), g in rows_of_tiles.groupby(["scenario", "variant", "run_key"]):
        area = metrics_from_counts(*g[list(COUNTS)].sum())
        pop = metrics_from_counts(*g[list(COUNTS_POP)].sum(min_count=1))
        rows.append({"scenario": scenario, "variant": variant, "parameter": g["parameter"].iloc[0], "run_key": run_key,
                     "n_tiles": len(g), "CSI": area["CSI"], "bias": area["bias"], "HR": area["HR"],
                     "FAR": area["FAR"], "CSI_pop": pop["CSI"], "bias_pop": pop["bias"]})
    return pd.DataFrame(rows).sort_values(["scenario", "variant", "parameter"], na_position="first", ignore_index=True)


def resample_weights(n_tiles: int, n_boot: int, seed: int) -> np.ndarray:
    """Return how often each tile is drawn in each of `n_boot` resamples with replacement, (n_boot, n_tiles)."""
    return np.random.default_rng(seed).multinomial(n_tiles, np.full(n_tiles, 1.0 / n_tiles), size=n_boot)


def design_resample_weights(cells: np.ndarray, weights: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Return each tile's weight in each of `n_boot` resamples, (n_boot, n_tiles).

    Each cell's tiles are resampled with replacement within the cell (a stratified bootstrap), and a
    draw counts with the tile's design `weights`.
    """
    rng = np.random.default_rng(seed)
    out = np.zeros((n_boot, len(cells)))
    for label in sorted(set(cells)):
        members = np.flatnonzero(cells == label)
        out[:, members] = rng.multinomial(len(members), np.full(len(members), 1.0 / len(members)), size=n_boot)
    return out * weights


def _count_cube(runs: pd.DataFrame, tiles: np.ndarray, run_keys: list[str]) -> np.ndarray:
    # (tile, run, COUNTS) in the given orders; a tile without a run adds nothing to that run's sums.
    index = pd.MultiIndex.from_product([tiles, run_keys], names=["tile_id", "run_key"])
    counts = runs.set_index(["tile_id", "run_key"])[list(COUNTS)].reindex(index).to_numpy(dtype=float)
    return np.nan_to_num(counts, nan=0.0).reshape(len(tiles), len(run_keys), len(COUNTS))


def _bias(counts: np.ndarray) -> np.ndarray:
    # flood_agreement.metrics_from_counts' bias over the last axis (matched, model_only, sfincs_only).
    matched, model_only, sfincs_only = np.moveaxis(counts, -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(matched + sfincs_only > 0, (matched + model_only) / (matched + sfincs_only), np.nan)


def bootstrap_pooled_bias(per_tile: pd.DataFrame, pooled: pd.DataFrame, tiles: np.ndarray,
                          weights: np.ndarray) -> dict[tuple[int, str], np.ndarray]:
    """Return per (scenario, variant) each resample's pooled bias, (n_boot, the variant's runs in `pooled` order).

    `weights` (resample_weights or design_resample_weights over `tiles`) is the same in every scenario:
    a paired bootstrap.
    """
    out = {}
    for (scenario, variant), runs in pooled.groupby(["scenario", "variant"]):
        own = per_tile[(per_tile["scenario"] == scenario) & (per_tile["variant"] == variant)]
        cube = _count_cube(own, tiles, runs["run_key"].tolist())
        out[scenario, variant] = _bias(np.tensordot(weights, cube, axes=(1, 0)))
    return out


def pooled_choices(per_tile: pd.DataFrame, factors: pd.DataFrame, summary: pd.DataFrame, tiles: np.ndarray,
                   weights: pd.Series | None, reference: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per variant and scenario the CSI under three choices of the parameter: pooled, and per tile.

    own: each tile at its best CSI parameter in that scenario; reference: each tile at its best CSI parameter
    in `reference`; global: every tile at the pooled best CSI parameter of `reference`. A tile without a best
    parameter takes the global one. CSI: pooled as in pooled_table (design `weights`); CSI_tile_median and
    CSI_tile_mean over the tiles, each counted once. The second table holds each tile's CSI.
    """
    w = np.ones(len(tiles)) if weights is None else weights.reindex(tiles).to_numpy(dtype=float)
    best = factors[factors["scored"]].set_index(["scenario", "variant", "tile_id"])["best_CSI_parameter"].sort_index()
    global_best = summary[summary["scenario"] == reference].set_index("variant")["best_CSI_parameter"]
    runs = per_tile[per_tile["parameter"].notna() & per_tile["tile_id"].isin(tiles)]
    rows, tile_frames = [], []
    for (scenario, variant), g in runs.groupby(["scenario", "variant"]):
        if variant not in global_best or (reference, variant) not in best.index.droplevel("tile_id"):
            continue
        grid = g.drop_duplicates("parameter").sort_values("parameter")
        params = grid["parameter"].to_numpy(dtype=float)
        cube = _count_cube(g, tiles, grid["run_key"].tolist())
        choices = {"own": best.loc[(scenario, variant)].reindex(tiles).to_numpy(dtype=float),
                   "reference": best.loc[(reference, variant)].reindex(tiles).to_numpy(dtype=float),
                   "global": np.full(len(tiles), global_best[variant])}
        for choice, chosen in choices.items():
            chosen = np.where(np.isnan(chosen), global_best[variant], chosen)
            counts = cube[np.arange(len(tiles)), np.abs(params[None, :] - chosen[:, None]).argmin(axis=1)]
            point = w @ counts
            union = counts.sum(axis=1)
            tile_csi = np.divide(counts[:, 0], union, out=np.full(len(tiles), np.nan), where=union > 0)
            rows.append({"variant": variant, "scenario": scenario, "choice": choice, "CSI": point[0] / point.sum(),
                         "CSI_tile_median": np.nanmedian(tile_csi), "CSI_tile_mean": np.nanmean(tile_csi)})
            tile_frames.append(pd.DataFrame({"variant": variant, "scenario": scenario, "choice": choice,
                                             "tile_id": tiles, "CSI": tile_csi}))
    tile_table = pd.concat(tile_frames, ignore_index=True) if tile_frames else pd.DataFrame(
        columns=["variant", "scenario", "choice", "tile_id", "CSI"])
    return pd.DataFrame(rows), tile_table


def _ordinal(crossing: np.ndarray, side: np.ndarray) -> np.ndarray:
    # Crossings past a grid edge sort beyond it, so order statistics stay right.
    return np.where(side == "below", -np.inf, np.where(side == "above", np.inf, crossing))


def _interval(values: np.ndarray) -> tuple[float, float]:
    # Order statistics: no interpolation towards an infinite end. A bound past a grid edge is NaN.
    v = values[~np.isnan(values)]
    if not len(v):
        return np.nan, np.nan
    lo, hi = np.quantile(v, INTERVAL_QUANTILES, method="inverted_cdf")
    return (float(lo) if np.isfinite(lo) else np.nan), (float(hi) if np.isfinite(hi) else np.nan)


def factor_summary(pooled: pd.DataFrame, boot_bias: dict[tuple[str, str], np.ndarray], reference: str,
                   n_tiles_flooded: dict[str, int]) -> pd.DataFrame:
    """Summarise the calibrated parameter of each parametrised variant per scenario.

    bias_crossing (bias_crossings of the pooled bias) with its 5-95 % bootstrap interval and the share of
    resamples whose crossing falls off the grid; bias_crossing_shift: minus the reference's crossing,
    its interval over the same resamples. Interval bounds are order statistics with off-grid crossings
    sorted past their grid edge, so a bound there is NaN. CSI_loss: best_CSI minus the pooled CSI at the
    reference's best_CSI_parameter (NaN if that parameter is not on this scenario's grid).
    """
    rows = []
    for variant, runs in pooled[pooled["parameter"].notna()].groupby("variant"):
        per_scenario = {}
        for scenario, r in runs.groupby("scenario"):
            params, csi = r["parameter"].to_numpy(dtype=float), r["CSI"].to_numpy(dtype=float)
            crossing, side = bias_crossings(params, r["bias"].to_numpy(dtype=float))
            boot_crossing, boot_side = bias_crossings(params, boot_bias[scenario, variant])
            best, best_csi, _ = best_parameters(params, csi)
            per_scenario[scenario] = {"params": params, "csi": csi, "n_tiles": int(r["n_tiles"].max()), "crossing": crossing[0],
                          "side": side[0], "boot": _ordinal(boot_crossing, boot_side),
                          "off_grid": float(np.mean(boot_side != "within")), "best": best[0], "best_csi": best_csi[0]}
        ref = per_scenario.get(reference)
        for scenario, e in per_scenario.items():
            shift = shift_lo = shift_hi = csi_at_ref = np.nan
            if ref is not None:
                shift = e["crossing"] - ref["crossing"]
                with np.errstate(invalid="ignore"):  # inf - inf: both past the same grid edge, shift unknown
                    shift_lo, shift_hi = _interval(e["boot"] - ref["boot"])
                at_ref = np.isclose(e["params"], ref["best"])
                csi_at_ref = e["csi"][at_ref][0] if at_ref.any() else np.nan
            lo, hi = _interval(e["boot"])
            rows.append({"variant": variant, "scenario": scenario, "reference": reference, "n_tiles": e["n_tiles"],
                         "n_tiles_flooded": n_tiles_flooded[scenario], "bias_crossing": e["crossing"],
                         "bias_crossing_side": e["side"], "bias_crossing_p5": lo, "bias_crossing_p95": hi,
                         "boot_share_off_grid": e["off_grid"], "bias_crossing_shift": shift,
                         "bias_crossing_shift_p5": shift_lo, "bias_crossing_shift_p95": shift_hi,
                         "best_CSI_parameter": e["best"], "best_CSI": e["best_csi"],
                         "CSI_at_reference_parameter": csi_at_ref, "CSI_loss": e["best_csi"] - csi_at_ref})
    return pd.DataFrame(rows)


def _csi_at(csi: pd.DataFrame, tile: int, parameter: float) -> float:
    # NaN when `parameter` is NaN or not on this pivot's grid.
    on_grid = np.isclose(csi.columns.to_numpy(dtype=float), parameter)
    return float(csi.loc[tile].to_numpy(dtype=float)[on_grid][0]) if on_grid.any() else np.nan


def per_tile_factors(per_tile: pd.DataFrame, flood: pd.DataFrame, tiles: np.ndarray, reference: str) -> pd.DataFrame:
    """Return per tile, scenario and parametrised variant its bias crossing and best CSI parameter.

    On the tile's own scores, as in factor_summary; CSI_range (highest minus lowest CSI over the grid)
    flags tiles whose CSI hardly depends on the parameter. scored: the tile is in `tiles`.
    CSI_loss: best_CSI minus CSI_at_reference_parameter, the tile's CSI at its own best_CSI_parameter of
    the `reference` scenario (NaN if it has none there or that parameter is not on this scenario's grid).
    """
    frames, csi_grids = [], {}
    for (scenario, variant), g in per_tile[per_tile["parameter"].notna()].groupby(["scenario", "variant"]):
        bias = g.pivot(index="tile_id", columns="parameter", values="bias").sort_index(axis=1)
        csi = g.pivot(index="tile_id", columns="parameter", values="CSI").reindex(index=bias.index, columns=bias.columns)
        params = bias.columns.to_numpy(dtype=float)
        crossing, side = bias_crossings(params, bias.to_numpy())
        best, best_csi, csi_range = best_parameters(params, csi.to_numpy())
        csi_grids[scenario, variant] = csi
        frames.append(pd.DataFrame({"variant": variant, "tile_id": bias.index.to_numpy(), "scenario": scenario,
                                    "bias_crossing": crossing, "bias_crossing_side": side, "best_CSI_parameter": best,
                                    "best_CSI": best_csi, "CSI_range": csi_range}))
    out = pd.concat(frames, ignore_index=True).merge(flood, on=["scenario", "tile_id"], how="left")
    out["scored"] = out["tile_id"].isin(tiles)
    reference_best = out[out["scenario"] == reference].set_index(["variant", "tile_id"])["best_CSI_parameter"]
    out["CSI_at_reference_parameter"] = [
        _csi_at(csi_grids[scenario, variant], tile, reference_best.get((variant, tile), np.nan))
        for scenario, variant, tile in zip(out["scenario"], out["variant"], out["tile_id"])]
    out["CSI_loss"] = out["best_CSI"] - out["CSI_at_reference_parameter"]
    return out.sort_values(["variant", "tile_id", "scenario"], ignore_index=True)


def _shift_stats(shift: np.ndarray, name: str) -> dict:
    d = shift[np.isfinite(shift)]
    if not len(d):
        return {f"n_tiles_{name}": 0, **{f"{name}_{s}": np.nan for s in (
            "shift_median", "shift_q25", "shift_q75", "share_down", "share_none", "share_up")}}
    q25, median, q75 = np.quantile(d, (0.25, 0.5, 0.75))
    return {f"n_tiles_{name}": len(d), f"{name}_shift_median": median, f"{name}_shift_q25": q25,
            f"{name}_shift_q75": q75, f"{name}_share_down": np.mean(d < -NO_SHIFT_ATOL),
            f"{name}_share_none": np.mean(np.abs(d) <= NO_SHIFT_ATOL), f"{name}_share_up": np.mean(d > NO_SHIFT_ATOL)}


def _agreement_stats(at_reference: np.ndarray, at_scenario: np.ndarray, name: str) -> dict:
    both = np.isfinite(at_reference) & np.isfinite(at_scenario)
    x, y = at_reference[both], at_scenario[both]
    varies = len(x) > 1 and np.ptp(x) > 0 and np.ptp(y) > 0
    return {f"{name}_r": float(np.corrcoef(x, y)[0, 1]) if varies else np.nan,
            f"{name}_share_near": np.mean(np.abs(y - x) <= NEAR_SHIFT + NO_SHIFT_ATOL) if len(x) else np.nan}


def _loss_stats(loss: np.ndarray) -> dict:
    d = loss[np.isfinite(loss)]
    return {"CSI_loss_median": float(np.median(d)) if len(d) else np.nan,
            "CSI_loss_q90": float(np.quantile(d, 0.9)) if len(d) else np.nan}


def tile_shifts(factors: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Summarise how the scored tiles' parameters move from the `reference` scenario to each other one.

    n_tiles: scored tiles with the variant at both. The bias-crossing shift counts the tiles whose
    crossing lies within the grid at both (n_tiles_bias_crossing), the best-CSI-parameter shift those
    with a CSI at both. Median and quartiles of the shift, and the shares of those tiles moving down,
    not at all, or up; median and 90th percentile of the tiles' CSI_loss (per_tile_factors).
    best_CSI_parameter_r: Pearson correlation of the tiles' best CSI parameter between the two scenarios;
    best_CSI_parameter_share_near: the share moving by at most NEAR_SHIFT.
    """
    rows = []
    for variant, v in factors[factors["scored"]].groupby("variant"):
        present = v.pivot(index="tile_id", columns="scenario", values="variant").notna()
        crossing = v.pivot(index="tile_id", columns="scenario", values="bias_crossing")
        best = v.pivot(index="tile_id", columns="scenario", values="best_CSI_parameter")
        loss = v.pivot(index="tile_id", columns="scenario", values="CSI_loss")
        if reference not in present:
            continue
        for scenario in present.columns:
            if scenario == reference:
                continue
            rows.append({"variant": variant, "scenario": scenario, "reference": reference,
                         "n_tiles": int((present[scenario] & present[reference]).sum()),
                         **_shift_stats((crossing[scenario] - crossing[reference]).to_numpy(), "bias_crossing"),
                         **_shift_stats((best[scenario] - best[reference]).to_numpy(), "best_CSI_parameter"),
                         **_agreement_stats(best[reference].to_numpy(dtype=float), best[scenario].to_numpy(dtype=float),
                                            "best_CSI_parameter"),
                         **_loss_stats(loss[scenario].to_numpy(dtype=float))})
    return pd.DataFrame(rows)


def compare_return_periods(per_tile: pd.DataFrame, scenarios: Sequence[str], reference: str,
                           min_flood_km2: float, n_boot: int, seed: int,
                           sample: pd.DataFrame | None = None) -> RPComparison:
    """Compare the calibrated parameter across scenarios over the tiles scored in all of them.

    `per_tile`: the scenarios' variant_runs_per_tile.csv rows with a scenario column. Pools and
    bootstraps over scored_tiles; rp_pooled gains bias_p5 / bias_p95, the pooled bias's 5-95 %
    bootstrap interval. `sample` (the test's rp_test_sample.csv) weights the pooled counts and the
    resamples by rp_test_sample.design_weights; None counts every tile once.
    """
    scenarios = list(dict.fromkeys(scenarios))
    if reference not in scenarios:
        raise ValueError(f"reference scenario {reference} is not among {scenarios}")
    if min_flood_km2 <= 0 or n_boot < 1:
        raise ValueError(f"need min_flood_km2 > 0 and n_boot >= 1, got {min_flood_km2:g} and {n_boot}")
    absent = [s for s in scenarios if s not in set(per_tile["scenario"])]
    if absent:
        raise ValueError(f"no per-tile rows for scenarios {absent}")
    flood = sfincs_flood(per_tile)
    tiles, n_tiles_flooded = scored_tiles(flood, scenarios, min_flood_km2)
    if not len(tiles):
        raise ValueError(f"no tile that SFINCS floods by at least {min_flood_km2:g} km2 in every scenario")
    if sample is None:
        weights, weighting = None, ""
        boot = resample_weights(len(tiles), n_boot, seed)
    else:
        design = design_weights(sample, tiles).set_index("tile_id").loc[tiles]
        weights = design["weight"]
        weighting = "phase A" if (sample.set_index("tile_id").loc[tiles, "phase"] == "A").all() else "draw"
        boot = design_resample_weights(design["cell"].to_numpy(), weights.to_numpy(dtype=float), n_boot, seed)
    compared = per_tile[per_tile["scenario"].isin(scenarios)]
    pooled = pooled_table(compared, tiles, weights)
    boot_bias = bootstrap_pooled_bias(per_tile, pooled, tiles, boot)
    pooled["bias_p5"], pooled["bias_p95"] = np.nan, np.nan
    for (scenario, variant), runs in pooled.groupby(["scenario", "variant"]):
        band = np.nanquantile(boot_bias[scenario, variant], INTERVAL_QUANTILES, axis=0, method="inverted_cdf")
        pooled.loc[runs.index, ["bias_p5", "bias_p95"]] = band.T
    factors = per_tile_factors(compared, flood, tiles, reference)
    summary = factor_summary(pooled, boot_bias, reference, n_tiles_flooded)
    choices, choice_tile_csi = pooled_choices(compared, factors, summary, tiles, weights, reference)
    return RPComparison(pooled, summary, factors, tile_shifts(factors, reference), scenarios, n_tiles_flooded,
                        len(tiles), reference, min_flood_km2, n_boot, weighting, choices, choice_tile_csi)


def summary_lines(result: RPComparison) -> list[str]:
    """Return the console summary: tile counts, then the calibrated parameter per variant and return period."""
    flooded = ", ".join(f"{display_label(s)} {n}" for s, n in result.n_tiles_flooded.items())
    lines = [f"tiles SFINCS floods by at least {result.min_flood_km2:g} km2: {flooded}; "
             f"in every scenario (scored): {result.n_tiles_scored}"
             + (f"; pooled with the design weights of the {result.weighting}" if result.weighting else "")]
    for r in result.factor_summary.itertuples(index=False):
        crossing = f"{r.bias_crossing:.3f}" if r.bias_crossing_side == "within" else _SIDE_TEXT[r.bias_crossing_side]
        lines.append(f"{r.variant} {display_label(r.scenario)}: pooled bias 1 at {crossing} [{r.bias_crossing_p5:.3f}, "
                     f"{r.bias_crossing_p95:.3f}], shift vs {display_label(r.reference)} {r.bias_crossing_shift:+.3f} "
                     f"[{r.bias_crossing_shift_p5:+.3f}, {r.bias_crossing_shift_p95:+.3f}]; best CSI {r.best_CSI:.3f} "
                     f"at {r.best_CSI_parameter:g}, CSI loss {r.CSI_loss:.3f}")
    for r in result.tile_shifts.itertuples(index=False):
        lines.append(f"{r.variant} {display_label(r.scenario)} vs {display_label(r.reference)}, per tile: crossing shift median "
                     f"{r.bias_crossing_shift_median:+.3f} (IQR {r.bias_crossing_shift_q25:+.3f} to "
                     f"{r.bias_crossing_shift_q75:+.3f}, {r.n_tiles_bias_crossing} of {r.n_tiles} tiles); best CSI "
                     f"parameter down / none / up {r.best_CSI_parameter_share_down:.0%} / "
                     f"{r.best_CSI_parameter_share_none:.0%} / {r.best_CSI_parameter_share_up:.0%}, within "
                     f"{NEAR_SHIFT:g} {r.best_CSI_parameter_share_near:.0%}, r {r.best_CSI_parameter_r:.2f}; CSI loss at its "
                     f"{display_label(r.reference)} best median {r.CSI_loss_median:.3f}, 90th percentile "
                     f"{r.CSI_loss_q90:.3f}")
    return lines


def display_label(scenario: str) -> str:
    """Return a scenario's text label, e.g. "RP100" or "RP100, SLR +1 m"."""
    rp, waterlevel_name = parse_scenario(scenario)
    if waterlevel_name == WATERLEVEL_NAME:
        return f"RP{rp}"
    return f"RP{rp}, SLR {int(waterlevel_name.removeprefix('SLR_')) / 1000:+g} m"


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def loss_classes(loss: pd.Series) -> pd.Series:
    """Return each loss's class 0 ... len(LOSS_CLASS_LABELS) - 1 (0: no loss)."""
    return pd.Series(np.searchsorted((NO_SHIFT_ATOL, *LOSS_CLASS_BOUNDS), loss.to_numpy(float), side="left"),
                     index=loss.index)


def _changes_line(changes: pd.DataFrame, variants: list[str], row: int) -> str:
    letters = string.ascii_lowercase[row * len(variants):(row + 1) * len(variants)]
    rho = []
    for letter, v in zip(letters, variants):
        d = changes[changes["variant"] == v]
        rank = spearmanr(d["CSI_gain_retuned"], d["level_rise_m"])
        p_text = "p < 0.001" if rank.pvalue < 0.001 else f"p = {rank.pvalue:.2g}"
        rho.append(f"({letter}) {rank.statistic:+.2f} ({p_text})")
    return (f"({', '.join(letters)}) Per tile, the CSI lost at {LOW} by keeping the parameter of its highest CSI at "
            f"{HIGH} (its highest CSI at {LOW} minus its CSI there at that parameter), in classes of that loss, "
            f"against its {HIGH} minus {LOW} peak level, the median over its boundary "
            "stations. Violin: the tiles' distribution in the class (kernel density from the lowest to the highest "
            "value), its width at its widest proportional to the class's share of the tiles, the same scale in every "
            "panel; line: median; the "
            f"{changes['tile_id'].nunique()} scored tiles with characteristics, each counted once, without the draw's "
            f"design weights. Spearman rank correlation of the loss with the peak-level difference: {', '.join(rho)}.")


def _choice_losses(result: RPComparison, choice: str) -> pd.Series:
    """Return per variant and scenario but the reference the pooled CSI lost against each tile's own best."""
    csi = result.pooled_choices.set_index(["variant", "scenario", "choice"])["CSI"].unstack("choice")
    return (csi["own"] - csi[choice]).drop(result.reference, level="scenario", errors="ignore")


def _choices_line(result: RPComparison, variants: list[str], row: int, weighted: str) -> str:
    ref = display_label(result.reference)
    letters = ", ".join(string.ascii_lowercase[row * len(variants):(row + 1) * len(variants)])
    summary = result.factor_summary.set_index(["variant", "scenario"])
    values = []
    for v in variants:
        _, short, unit = PARAMETER_AXIS[v]
        values.append(f"{short.lower()} {summary.at[(v, result.reference), 'best_CSI_parameter']:g}"
                      f"{' ' + unit if unit else ''} for {SHORT_LABEL[v]}")

    def lost(choice: str) -> str:
        loss = _choice_losses(result, choice)
        return "; ".join(f"{SHORT_LABEL[v]} " + ", ".join(
            f"{loss[v, s]:.3f} at {display_label(s)}" for s in result.scenarios if (v, s) in loss.index)
            for v in variants)

    return (f"({letters}) CSI against SFINCS in each scenario with each tile at its own best parameter in that "
            f"scenario (black, solid), at its best {ref} parameter (black, dashed; at {ref} the same) and at one "
            f"{ref} value for all tiles, the one with the highest pooled CSI at {ref} (grey; {', '.join(values)}). "
            "Violin: the CSI of each tile (kernel density from the lowest to the highest tile, every violin equally "
            "wide at its widest); line: its median; diamond: the pooled CSI, areas summed over the "
            f"tiles{weighted}, then scored. Pooled CSI lost against each tile's own best parameter by keeping each "
            f"tile's {ref} parameter: {lost('reference')}; by one {ref} value for all tiles: {lost('global')}.")


def _caption(result: RPComparison, variants: list[str], rows: list[str],
             changes: pd.DataFrame | None = None) -> list[str]:
    ref = display_label(result.reference)
    per_tile = "phase-A tile" if result.weighting == "phase A" else "drawn tile"
    weighted = (f", each tile's areas times the eligible tiles of its draw cell per {per_tile} there (the inverse "
                "of its inclusion probability)" if result.weighting else "")
    message = []
    if "choices" in rows:
        kept, one = (_choice_losses(result, c).loc[variants].max() for c in ("reference", "global"))
        message = [f"Keeping each tile's best {ref} parameter lowers the pooled CSI in the other scenarios by at most "
                   f"{kept:.3f}; one {ref} value for all tiles lowers it by up to {one:.3f}."]
    return [
        *message,
        f"Columns, left to right: {'; '.join(f'{SHORT_LABEL[v]}, {DISPLAY_LABEL[v].lower()}' for v in variants)}. "
        f"All panels: the {result.n_tiles_scored} tiles SFINCS floods by at least {result.min_flood_km2:g} km2 in "
        "every scenario, each counted once in the violins.",
        *([_choices_line(result, variants, rows.index("choices"), weighted)] if "choices" in rows else []),
        *([_changes_line(changes, variants, rows.index("changes"))] if "changes" in rows else []),
    ]


def plot_factor_comparison(result: RPComparison, out: Path, changes: pd.DataFrame | None = None) -> None:
    """Plot per variant the pooled CSI in each scenario under three choices of the parameter.

    With `changes` (tile_changes) a row of the tiles' peak-level difference from LOW to HIGH
    in classes of the CSI lost at LOW with HIGH's best parameter.
    """
    reference = result.reference
    variants = [v for v in FIGURE_VARIANTS if (result.pooled_choices.get("variant", pd.Series()) == v).any()]
    if not variants:
        print(f"no {' or '.join(FIGURE_VARIANTS)} runs: no {out.name}")
        return
    if changes is not None:
        changes = changes[changes["variant"].isin(variants)]
        changes = changes if len(changes) else None
    rows = ["choices", *(["changes"] if changes is not None else [])]
    fig, axes = plt.subplots(len(rows), len(variants),
                             figsize=(DOUBLE_COLUMN_MM / MM_PER_INCH, 2.3 * len(rows) + 0.4),
                             squeeze=False, layout="constrained")
    for row in range(len(rows)):  # every row keeps one y scale
        for ax in axes[row, 1:]:
            ax.sharey(axes[row, 0])
    for i, variant in enumerate(variants):
        for j, ax in enumerate(axes[:, i]):
            ax.set_box_aspect(1)
            panel_letters(ax, string.ascii_lowercase[j * len(variants) + i], fontsize=8,
                          label=SHORT_LABEL[variant] if j == 0 else None)
    _plot_pooled_choices(axes[0], result, variants, result.scenarios)
    if changes is not None:
        _plot_level_by_loss(axes[1], changes, variants)
    for ax in axes[:, 1:].flat:
        ax.tick_params(labelleft=False)
    for ax in axes.flat:
        ax.tick_params(labelsize=7)
        ax.yaxis.set_major_locator(MaxNLocator(5, steps=ROUND_TICK_STEPS))
    handles = [Patch(facecolor="white", edgecolor=edge, ls=ls, lw=0.8, label=text.format(ref=display_label(reference)))
               for text, edge, ls in CHOICE_STYLES.values()]
    handles += [Line2D([], [], color=INK, lw=1.0, label="Median per tile"),
                Line2D([], [], ls="none", marker="D", ms=3.5, color=INK, label="Pooled")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=7)
    save_figure(fig, out)
    plt.close(fig)
    write_caption(out, _caption(result, variants, rows, changes))
    print(f"wrote {out}")


def _violin(ax: plt.Axes, values: np.ndarray, position: float, width: float, line: float, edge: str,
            ls: str = "-") -> None:
    if np.unique(values).size > 1:  # a density needs spread
        for body in ax.violinplot(values, positions=[position], widths=width, showextrema=False)["bodies"]:
            body.set(facecolor="none", edgecolor=edge, linewidth=0.6, linestyle=ls, alpha=1.0)
    half = max(width / 2, 0.08)
    ax.hlines(line, position - half, position + half, color=edge, linewidth=1.0)


def _plot_pooled_choices(axes: np.ndarray, result: RPComparison, variants: list[str], scenarios: list[str]) -> None:
    table = result.pooled_choices.set_index(["variant", "scenario", "choice"])
    tile_csi = result.choice_tile_csi.dropna(subset=["CSI"]).groupby(["variant", "scenario", "choice"])["CSI"]
    for ax, variant in zip(axes, variants):
        for k, scenario in enumerate(scenarios):
            for (choice, (_, edge, ls)), offset in zip(CHOICE_STYLES.items(), CHOICE_OFFSETS):
                key = (variant, scenario, choice)
                if key not in table.index:
                    continue
                _violin(ax, tile_csi.get_group(key).to_numpy(dtype=float), k + offset, 0.24,
                        table.at[key, "CSI_tile_median"], edge, ls)
                ax.plot(k + offset, table.at[key, "CSI"], ls="none", marker="D", ms=3.5, color=edge, zorder=3)
        ax.set_xticks(range(len(scenarios)), [display_label(s) for s in scenarios])
        ax.set_xlim(-0.6, len(scenarios) - 0.4)
        ax.set_xlabel("Return period" if all(parse_scenario(s)[1] == WATERLEVEL_NAME for s in scenarios)
                      else "Scenario")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("CSI")


def _plot_level_by_loss(axes: np.ndarray, changes: pd.DataFrame, variants: list[str]) -> None:
    classes = {v: loss_classes(changes.loc[changes["variant"] == v, "CSI_gain_retuned"]) for v in variants}
    top_share = max(c.value_counts(normalize=True).max() for c in classes.values())
    for ax, variant in zip(axes, variants):
        d = changes[changes["variant"] == variant]
        shares = classes[variant].value_counts(normalize=True)
        for k, rise in d["level_rise_m"].groupby(classes[variant]):
            _violin(ax, rise.to_numpy(dtype=float), k, 0.9 * shares[k] / top_share, rise.median(), INK)
        ax.set_xticks(range(len(LOSS_CLASS_LABELS)), LOSS_CLASS_LABELS)
        ax.set_xlim(-0.6, len(LOSS_CLASS_LABELS) - 0.4)
        ax.set_xlabel(f"CSI loss at {LOW}")
    rise = changes["level_rise_m"]
    axes[0].set_ylim(min(0.0, rise.min()), 1.03 * rise.max())
    axes[0].set_ylabel("Peak level difference (m)")


def read_per_tile_tables(root: Path, base_dir_name: str, scenarios: Sequence[str]) -> pd.DataFrame:
    """Read each scenario's variant_runs_per_tile.csv into one table with a scenario column."""
    frames = []
    for scenario in dict.fromkeys(scenarios):
        name = rp_test_base_name(base_dir_name, *parse_scenario(scenario))
        path = Path(root) / name / ANALYSIS_DIR / PER_TILE_NAME
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run compute_variant_metrics.py --base-dir-name {name}")
        table = retry_transient_io(pd.read_csv, path)
        missing = [c for c in REQUIRED_COLUMNS if c not in table.columns]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        if table.duplicated(["tile_id", "run_key"]).any():
            raise ValueError(f"{path}: more than one row per tile_id and run_key")
        for column in COUNTS_POP:  # absent in calibrations without population
            if column not in table.columns:
                table[column] = np.nan
        frames.append(table.assign(scenario=scenario))
    return pd.concat(frames, ignore_index=True)


def tile_changes(factors: pd.DataFrame, characteristics: pd.DataFrame) -> pd.DataFrame:
    """Return per scored tile and variant the CSI lost at LOW by keeping HIGH's best parameter.

    `factors`: per_tile_factors with HIGH as its reference scenario. CSI_gain_retuned: the highest CSI at LOW
    minus the CSI there at HIGH's best parameter. level_rise_m: the tile's HIGH minus LOW peak level
    (rp_test_characteristics). Tiles without characteristics or a level rise are left out.
    """
    scored = factors[factors["scored"]].set_index(["variant", "tile_id"])
    low, high = scored[scored["scenario"] == LOW], scored[scored["scenario"] == HIGH]
    out = pd.DataFrame({
        "parameter_low": low["best_CSI_parameter"], "parameter_high": high["best_CSI_parameter"],
        "CSI_low_same_parameter": low["CSI_at_reference_parameter"], "CSI_low_best": low["best_CSI"]}).dropna()
    out["CSI_gain_retuned"] = out["CSI_low_best"] - out["CSI_low_same_parameter"]
    rising = characteristics[characteristics["level_rise_m"] > 0]
    return out.reset_index().merge(rising[["tile_id", "level_rise_m"]], on="tile_id", how="inner",
                                   validate="many_to_one")


def write_tile_changes(per_tile: pd.DataFrame, result: RPComparison, analysis: Path) -> pd.DataFrame | None:
    """Write and return tile_changes' table; None without LOW and HIGH or the tile characteristics."""
    absent = [s for s in (LOW, HIGH) if s not in result.scenarios]
    characteristics = read_characteristics(analysis)
    if absent or characteristics.empty:
        print(f"no {TILE_CHANGES_NAME}: "
              + (f"{' and '.join(absent)} not compared" if absent else f"no tile characteristics in {analysis}"))
        return None
    factors = result.per_tile_factors
    tiles = factors.loc[factors["scored"], "tile_id"].unique()
    compared = per_tile[per_tile["scenario"].isin((LOW, HIGH))]
    changes = tile_changes(per_tile_factors(compared, sfincs_flood(compared), tiles, HIGH), characteristics)
    if n_left_out := len(tiles) - changes["tile_id"].nunique():
        print(f"{n_left_out} scored tile(s) without characteristics or a CSI left out of {TILE_CHANGES_NAME}")
    if changes.empty:
        return None
    retry_transient_io(changes.to_csv, analysis / TILE_CHANGES_NAME, index=False)
    print(f"wrote {analysis / TILE_CHANGES_NAME}")
    return changes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(_REPO_ROOT / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--base-dir-name", required=True,
                        help="the return-period test under paths.root, with one calibration per scenario in "
                             "<name>/RP<rp> and <name>/RP<rp>_SLR_<mm>")
    parser.add_argument("--return-periods", type=int, nargs="+", default=[10, 100, 500], help="at SLR_0")
    parser.add_argument("--slr-scenarios", nargs="*", default=[], metavar="LABEL",
                        help="scenarios at another SLR level, RP<years>_SLR_<mm>")
    parser.add_argument("--reference", default="RP100", help="the scenario the others are compared with")
    parser.add_argument("--min-flood-km2", type=float, default=MIN_ZONE_RP10_KM2,
                        help="score only tiles SFINCS floods by at least this much at every return period")
    parser.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples of the scored tiles")
    parser.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    args = parser.parse_args()

    config = Path(args.config)
    root = read_root(config)
    scenarios = ([scenario_label(rp) for rp in sorted(set(args.return_periods))]
                 + [scenario_label(*parse_scenario(label)) for label in args.slr_scenarios])
    per_tile = read_per_tile_tables(root, args.base_dir_name, scenarios)
    sample_path = root / args.base_dir_name / ANALYSIS_DIR / SAMPLE_NAME
    sample = read_sample(sample_path) if sample_path.exists() else None
    result = compare_return_periods(per_tile, scenarios, args.reference, args.min_flood_km2, args.n_boot, args.seed,
                                    sample)
    print("\n".join(summary_lines(result)))

    analysis = root / args.base_dir_name / ANALYSIS_DIR
    analysis.mkdir(parents=True, exist_ok=True)
    for name, table in ((POOLED_NAME, result.pooled), (FACTOR_SUMMARY_NAME, result.factor_summary),
                        (PER_TILE_FACTORS_NAME, result.per_tile_factors), (TILE_SHIFTS_NAME, result.tile_shifts),
                        (POOLED_CHOICES_NAME, result.pooled_choices)):
        retry_transient_io(table.to_csv, analysis / name, index=False)
        print(f"wrote {analysis / name}")
    apply_style()
    fig_dir = read_figures_root(config) / FIGURES_DIR / args.base_dir_name
    fig_dir.mkdir(parents=True, exist_ok=True)
    changes = write_tile_changes(per_tile, result, analysis)
    plot_factor_comparison(result, fig_dir / FIGURE_NAME, changes)


if __name__ == "__main__":
    main()
