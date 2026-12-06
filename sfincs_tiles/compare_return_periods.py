"""Compare the calibrated parameter of the SFINCS calibration across return periods and tiles.

A return-period test runs the calibration once per return period on the same tiles, in the base dirs
<base>/RP<rp> under paths.root. Reads their _analysis/variant_runs_per_tile.csv; writes rp_pooled.csv,
rp_factor_summary.csv, rp_per_tile_factors.csv and rp_tile_shifts.csv to <base>/_analysis/, and
rp_factor_comparison.png to <figures_root>/sfincs_runs/<base>/.

Usage:
    python compare_return_periods.py --base-dir-name sfincs_rp_test [--return-periods 10 100 500] [--reference-rp 100]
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
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent

sys.path.insert(0, str(_THIS_DIR))
from calibration_paths import ANALYSIS_DIR, FIGURES_DIR, PER_TILE_NAME  # noqa: E402
from calibration_results import COUNTS, COUNTS_POP, DISPLAY_LABEL  # noqa: E402
from flood_agreement import metrics_from_counts  # noqa: E402
from gfm_config import read_figures_root, read_root  # noqa: E402

sys.path.insert(0, str(_REPO_ROOT / "src"))
from config_utils import retry_transient_io  # noqa: E402
from figure_style import (  # noqa: E402
    DOUBLE_COLUMN_MM, MM_PER_INCH, MUTED, SEQUENTIAL_CMAP, apply_style, panel_letters, save_figure, write_caption,
)

INTERVAL_QUANTILES = (0.05, 0.95)  # bootstrap intervals
NO_SHIFT_ATOL = 1e-9  # parameter changes below this are float noise: the tile does not shift
REQUIRED_COLUMNS = ("tile_id", "run_key", "variant", "parameter", *COUNTS, "CSI", "bias")
POOLED_NAME = "rp_pooled.csv"
FACTOR_SUMMARY_NAME = "rp_factor_summary.csv"
PER_TILE_FACTORS_NAME = "rp_per_tile_factors.csv"
TILE_SHIFTS_NAME = "rp_tile_shifts.csv"
FIGURE_NAME = "rp_factor_comparison.png"
FIGURE_VARIANTS = ("eikonal_landcover", "eikonal_uniform")  # figure rows
PARAMETER_AXIS = {  # variant -> its parameter's axis name, short name, unit
    "eikonal_landcover": ("Friction scale factor", "Factor", ""),
    "eikonal_uniform": ("Attenuation rate", "Rate", "m/km"),
}
RP_LINESTYLES = {"-": "solid", "--": "dashed", ":": "dotted", "-.": "dash-dot"}
RP_MARKERS = {"o": "circles", "s": "squares", "^": "triangles", "D": "diamonds", "v": "inverted triangles"}
ROUND_TICK_STEPS = (1, 2, 2.5, 5, 10)
_SIDE_TEXT = {"below": "below the grid", "above": "above the grid", "undefined": "undefined"}


class RPComparison(NamedTuple):
    """The rp_*.csv tables of a return-period test, with the tile counts and settings behind them."""

    pooled: pd.DataFrame
    factor_summary: pd.DataFrame
    per_tile_factors: pd.DataFrame
    tile_shifts: pd.DataFrame
    n_tiles_flooded: dict[int, int]  # per return period, before requiring the flood at every one
    n_tiles_scored: int
    reference_rp: int
    min_flood_km2: float
    n_boot: int


def rp_base_dir_name(base_dir_name: str, rp: int) -> str:
    """Return the base dir name of return period `rp`'s calibration in a return-period test."""
    return f"{base_dir_name}/RP{rp}"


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
    """Return SFINCS's flooded area (matched + sfincs_only) per rp and tile_id as sfincs_flood_km2.

    SFINCS's extent does not depend on the run, so every run of a tile carries the same area.
    """
    flood_km2 = per_tile["matched_km2"] + per_tile["sfincs_only_km2"]
    return (per_tile.assign(sfincs_flood_km2=flood_km2)
            .groupby(["rp", "tile_id"], as_index=False)["sfincs_flood_km2"].max())


def scored_tiles(flood: pd.DataFrame, return_periods: Sequence[int],
                 min_flood_km2: float) -> tuple[np.ndarray, dict[int, int]]:
    """Return the tiles SFINCS floods by at least `min_flood_km2` at every return period, sorted.

    Also returns, per return period, how many tiles it floods that much there. Comparing two return
    periods needs a flood at both; a tile missing at one return period fails there.
    """
    flooded = flood[flood["rp"].isin(return_periods) & (flood["sfincs_flood_km2"] >= min_flood_km2)]
    per_rp = {int(rp): int((flooded["rp"] == rp).sum()) for rp in return_periods}
    n_rps = flooded.groupby("tile_id")["rp"].nunique()
    return np.sort(n_rps.index[n_rps == len(set(return_periods))].to_numpy()), per_rp


def pooled_table(per_tile: pd.DataFrame, tiles: np.ndarray) -> pd.DataFrame:
    """Pool every run at every return period over `tiles`: counts summed over the tiles, then scored."""
    rows = []
    for (rp, variant, run_key), g in per_tile[per_tile["tile_id"].isin(tiles)].groupby(["rp", "variant", "run_key"]):
        area = metrics_from_counts(*g[list(COUNTS)].sum())
        pop = metrics_from_counts(*g[list(COUNTS_POP)].sum(min_count=1))
        rows.append({"rp": rp, "variant": variant, "parameter": g["parameter"].iloc[0], "run_key": run_key,
                     "n_tiles": len(g), "CSI": area["CSI"], "bias": area["bias"], "HR": area["HR"],
                     "FAR": area["FAR"], "CSI_pop": pop["CSI"], "bias_pop": pop["bias"]})
    return pd.DataFrame(rows).sort_values(["rp", "variant", "parameter"], na_position="first", ignore_index=True)


def resample_weights(n_tiles: int, n_boot: int, seed: int) -> np.ndarray:
    """Return how often each tile is drawn in each of `n_boot` resamples with replacement, (n_boot, n_tiles)."""
    return np.random.default_rng(seed).multinomial(n_tiles, np.full(n_tiles, 1.0 / n_tiles), size=n_boot)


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
    """Return per (rp, variant) each resample's pooled bias, (n_boot, the variant's runs in `pooled` order).

    `weights` (resample_weights over `tiles`) is the same at every return period: a paired bootstrap.
    """
    out = {}
    for (rp, variant), runs in pooled.groupby(["rp", "variant"]):
        own = per_tile[(per_tile["rp"] == rp) & (per_tile["variant"] == variant)]
        cube = _count_cube(own, tiles, runs["run_key"].tolist())
        out[rp, variant] = _bias(np.tensordot(weights, cube, axes=(1, 0)))
    return out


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


def factor_summary(pooled: pd.DataFrame, boot_bias: dict[tuple[int, str], np.ndarray], reference_rp: int,
                   n_tiles_flooded: dict[int, int]) -> pd.DataFrame:
    """Summarise the calibrated parameter of each parametrised variant per return period.

    bias_crossing (bias_crossings of the pooled bias) with its 5-95 % bootstrap interval and the share of
    resamples whose crossing falls off the grid; bias_crossing_shift: minus the reference's crossing,
    its interval over the same resamples. Interval bounds are order statistics with off-grid crossings
    sorted past their grid edge, so a bound there is NaN. CSI_loss: best_CSI minus the pooled CSI at the
    reference's best_CSI_parameter (NaN if that parameter is not on this return period's grid).
    """
    rows = []
    for variant, runs in pooled[pooled["parameter"].notna()].groupby("variant"):
        per_rp = {}
        for rp, r in runs.groupby("rp"):
            params, csi = r["parameter"].to_numpy(dtype=float), r["CSI"].to_numpy(dtype=float)
            crossing, side = bias_crossings(params, r["bias"].to_numpy(dtype=float))
            boot_crossing, boot_side = bias_crossings(params, boot_bias[rp, variant])
            best, best_csi, _ = best_parameters(params, csi)
            per_rp[rp] = {"params": params, "csi": csi, "n_tiles": int(r["n_tiles"].max()), "crossing": crossing[0],
                          "side": side[0], "boot": _ordinal(boot_crossing, boot_side),
                          "off_grid": float(np.mean(boot_side != "within")), "best": best[0], "best_csi": best_csi[0]}
        ref = per_rp.get(reference_rp)
        for rp, e in per_rp.items():
            shift = shift_lo = shift_hi = csi_at_ref = np.nan
            if ref is not None:
                shift = e["crossing"] - ref["crossing"]
                with np.errstate(invalid="ignore"):  # inf - inf: both past the same grid edge, shift unknown
                    shift_lo, shift_hi = _interval(e["boot"] - ref["boot"])
                at_ref = np.isclose(e["params"], ref["best"])
                csi_at_ref = e["csi"][at_ref][0] if at_ref.any() else np.nan
            lo, hi = _interval(e["boot"])
            rows.append({"variant": variant, "rp": rp, "reference_rp": reference_rp, "n_tiles": e["n_tiles"],
                         "n_tiles_flooded": n_tiles_flooded[rp], "bias_crossing": e["crossing"],
                         "bias_crossing_side": e["side"], "bias_crossing_p5": lo, "bias_crossing_p95": hi,
                         "boot_share_off_grid": e["off_grid"], "bias_crossing_shift": shift,
                         "bias_crossing_shift_p5": shift_lo, "bias_crossing_shift_p95": shift_hi,
                         "best_CSI_parameter": e["best"], "best_CSI": e["best_csi"],
                         "CSI_at_reference_parameter": csi_at_ref, "CSI_loss": e["best_csi"] - csi_at_ref})
    return pd.DataFrame(rows)


def per_tile_factors(per_tile: pd.DataFrame, flood: pd.DataFrame, tiles: np.ndarray) -> pd.DataFrame:
    """Return per tile, return period and parametrised variant its bias crossing and best CSI parameter.

    On the tile's own scores, as in factor_summary; CSI_range (highest minus lowest CSI over the grid)
    flags tiles whose CSI hardly depends on the parameter. scored: the tile is in `tiles`.
    """
    frames = []
    for (rp, variant), g in per_tile[per_tile["parameter"].notna()].groupby(["rp", "variant"]):
        bias = g.pivot(index="tile_id", columns="parameter", values="bias").sort_index(axis=1)
        csi = g.pivot(index="tile_id", columns="parameter", values="CSI").reindex(index=bias.index, columns=bias.columns)
        params = bias.columns.to_numpy(dtype=float)
        crossing, side = bias_crossings(params, bias.to_numpy())
        best, best_csi, csi_range = best_parameters(params, csi.to_numpy())
        frames.append(pd.DataFrame({"variant": variant, "tile_id": bias.index.to_numpy(), "rp": rp,
                                    "bias_crossing": crossing, "bias_crossing_side": side, "best_CSI_parameter": best,
                                    "best_CSI": best_csi, "CSI_range": csi_range}))
    out = pd.concat(frames, ignore_index=True).merge(flood, on=["rp", "tile_id"], how="left")
    out["scored"] = out["tile_id"].isin(tiles)
    return out.sort_values(["variant", "tile_id", "rp"], ignore_index=True)


def _shift_stats(shift: np.ndarray, name: str) -> dict:
    d = shift[np.isfinite(shift)]
    if not len(d):
        return {f"n_tiles_{name}": 0, **{f"{name}_{s}": np.nan for s in (
            "shift_median", "shift_q25", "shift_q75", "share_down", "share_none", "share_up")}}
    q25, median, q75 = np.quantile(d, (0.25, 0.5, 0.75))
    return {f"n_tiles_{name}": len(d), f"{name}_shift_median": median, f"{name}_shift_q25": q25,
            f"{name}_shift_q75": q75, f"{name}_share_down": np.mean(d < -NO_SHIFT_ATOL),
            f"{name}_share_none": np.mean(np.abs(d) <= NO_SHIFT_ATOL), f"{name}_share_up": np.mean(d > NO_SHIFT_ATOL)}


def tile_shifts(factors: pd.DataFrame, reference_rp: int) -> pd.DataFrame:
    """Summarise how the scored tiles' parameters move from `reference_rp` to each other return period.

    n_tiles: scored tiles with the variant at both. The bias-crossing shift counts the tiles whose
    crossing lies within the grid at both (n_tiles_bias_crossing), the best-CSI-parameter shift those
    with a CSI at both. Median and quartiles of the shift, and the shares of those tiles moving down,
    not at all, or up.
    """
    rows = []
    for variant, v in factors[factors["scored"]].groupby("variant"):
        present = v.pivot(index="tile_id", columns="rp", values="variant").notna()
        crossing = v.pivot(index="tile_id", columns="rp", values="bias_crossing")
        best = v.pivot(index="tile_id", columns="rp", values="best_CSI_parameter")
        if reference_rp not in present:
            continue
        for rp in present.columns:
            if rp == reference_rp:
                continue
            rows.append({"variant": variant, "rp": rp, "reference_rp": reference_rp,
                         "n_tiles": int((present[rp] & present[reference_rp]).sum()),
                         **_shift_stats((crossing[rp] - crossing[reference_rp]).to_numpy(), "bias_crossing"),
                         **_shift_stats((best[rp] - best[reference_rp]).to_numpy(), "best_CSI_parameter")})
    return pd.DataFrame(rows)


def compare_return_periods(per_tile: pd.DataFrame, return_periods: Sequence[int], reference_rp: int,
                           min_flood_km2: float, n_boot: int, seed: int) -> RPComparison:
    """Compare the calibrated parameter across return periods over the tiles scored at all of them.

    `per_tile`: the return periods' variant_runs_per_tile.csv rows with an rp column. Pools and
    bootstraps over scored_tiles; rp_pooled gains bias_p5 / bias_p95, the pooled bias's 5-95 %
    bootstrap interval.
    """
    return_periods = sorted({int(rp) for rp in return_periods})
    if reference_rp not in return_periods:
        raise ValueError(f"reference return period {reference_rp} is not among {return_periods}")
    if min_flood_km2 <= 0 or n_boot < 1:
        raise ValueError(f"need min_flood_km2 > 0 and n_boot >= 1, got {min_flood_km2:g} and {n_boot}")
    absent = sorted(set(return_periods) - set(per_tile["rp"].unique()))
    if absent:
        raise ValueError(f"no per-tile rows for return periods {absent}")
    flood = sfincs_flood(per_tile)
    tiles, n_tiles_flooded = scored_tiles(flood, return_periods, min_flood_km2)
    if not len(tiles):
        raise ValueError(f"no tile that SFINCS floods by at least {min_flood_km2:g} km2 at every return period")
    pooled = pooled_table(per_tile[per_tile["rp"].isin(return_periods)], tiles)
    boot_bias = bootstrap_pooled_bias(per_tile, pooled, tiles, resample_weights(len(tiles), n_boot, seed))
    pooled["bias_p5"], pooled["bias_p95"] = np.nan, np.nan
    for (rp, variant), runs in pooled.groupby(["rp", "variant"]):
        band = np.nanquantile(boot_bias[rp, variant], INTERVAL_QUANTILES, axis=0, method="inverted_cdf")
        pooled.loc[runs.index, ["bias_p5", "bias_p95"]] = band.T
    factors = per_tile_factors(per_tile[per_tile["rp"].isin(return_periods)], flood, tiles)
    return RPComparison(pooled, factor_summary(pooled, boot_bias, reference_rp, n_tiles_flooded), factors,
                        tile_shifts(factors, reference_rp), n_tiles_flooded, len(tiles), reference_rp,
                        min_flood_km2, n_boot)


def summary_lines(result: RPComparison) -> list[str]:
    """Return the console summary: tile counts, then the calibrated parameter per variant and return period."""
    flooded = ", ".join(f"RP{rp} {n}" for rp, n in result.n_tiles_flooded.items())
    lines = [f"tiles SFINCS floods by at least {result.min_flood_km2:g} km2: {flooded}; "
             f"at every return period (scored): {result.n_tiles_scored}"]
    for r in result.factor_summary.itertuples(index=False):
        crossing = f"{r.bias_crossing:.3f}" if r.bias_crossing_side == "within" else _SIDE_TEXT[r.bias_crossing_side]
        lines.append(f"{r.variant} RP{r.rp}: pooled bias 1 at {crossing} [{r.bias_crossing_p5:.3f}, "
                     f"{r.bias_crossing_p95:.3f}], shift vs RP{r.reference_rp} {r.bias_crossing_shift:+.3f} "
                     f"[{r.bias_crossing_shift_p5:+.3f}, {r.bias_crossing_shift_p95:+.3f}]; best CSI {r.best_CSI:.3f} "
                     f"at {r.best_CSI_parameter:g}, CSI loss {r.CSI_loss:.3f}")
    for r in result.tile_shifts.itertuples(index=False):
        lines.append(f"{r.variant} RP{r.rp} vs RP{r.reference_rp}, per tile: crossing shift median "
                     f"{r.bias_crossing_shift_median:+.3f} (IQR {r.bias_crossing_shift_q25:+.3f} to "
                     f"{r.bias_crossing_shift_q75:+.3f}, {r.n_tiles_bias_crossing} of {r.n_tiles} tiles); best CSI "
                     f"parameter down / none / up {r.best_CSI_parameter_share_down:.0%} / "
                     f"{r.best_CSI_parameter_share_none:.0%} / {r.best_CSI_parameter_share_up:.0%}")
    return lines


def rp_styles(return_periods: Sequence[int]) -> dict[int, tuple[str, str, str]]:
    """Return per return period its colour, line style and marker; colours run light to dark as it rises."""
    rps = sorted(return_periods)
    shades = np.linspace(0.78, 0.12, len(rps)) if len(rps) > 1 else np.array([0.45])
    cmap = matplotlib.colormaps[SEQUENTIAL_CMAP]
    linestyles, markers = list(RP_LINESTYLES), list(RP_MARKERS)
    return {rp: (to_hex(cmap(shade)), linestyles[i % len(linestyles)], markers[i % len(markers)])
            for i, (rp, shade) in enumerate(zip(rps, shades))}


def _padded_limits(values: pd.Series) -> tuple[float, float]:
    lo, hi = float(values.min()), float(values.max())
    pad = 0.04 * (hi - lo) if hi > lo else 0.05
    return lo - pad, hi + pad


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _caption(result: RPComparison, variants: list[str], styles: dict, n_shown: dict) -> list[str]:
    summary, ref = result.factor_summary, result.reference_rp
    calibrated = []
    for v in variants:
        name, _, unit = PARAMETER_AXIS[v]
        values = [f"{r.bias_crossing:.3g}{f' {unit}' if unit else ''} at RP{r.rp}" if r.bias_crossing_side == "within"
                  else f"{_SIDE_TEXT[r.bias_crossing_side]} at RP{r.rp}"
                  for r in summary[summary["variant"] == v].itertuples(index=False)]
        calibrated.append(f"{name.lower()} {_join(values)} ({DISPLAY_LABEL.get(v, v)})")
    letters = [", ".join(string.ascii_lowercase[3 * i + j] for i in range(len(variants))) for j in range(3)]
    keys = ", ".join(f"RP{rp} {RP_LINESTYLES[ls]} with {RP_MARKERS[m]}" for rp, (_, ls, m) in styles.items())
    shown = "; ".join(f"({string.ascii_lowercase[3 * i + 2]}) "
                      + ", ".join(f"{n} at RP{rp}" for (w, rp), n in n_shown.items() if w == v)
                      for i, v in enumerate(variants))
    return [
        f"The calibrated parameter, where the pooled bias against SFINCS crosses 1, by return period: "
        f"{'; '.join(calibrated)}.",
        f"Rows, top to bottom: {'; '.join(DISPLAY_LABEL.get(v, v) for v in variants)}. Pooled: flooded areas "
        f"summed over the {result.n_tiles_scored} tiles SFINCS floods by at least {result.min_flood_km2:g} km2 at "
        "every return period, then scored.",
        f"({letters[0]}) Pooled bias (model / SFINCS flooded area) against the parameter; shaded: 5-95 % paired "
        f"bootstrap interval ({result.n_boot} resamples of the tiles, the same ones at every return period); "
        "grey line: bias 1.",
        f"({letters[1]}) Pooled area CSI against the parameter.",
        f"({letters[2]}) Per tile, the parameter where its bias crosses 1 at each other return period against "
        f"RP{ref}; grey line: 1:1, above it a tile needs a higher parameter than at RP{ref}. Tiles whose "
        f"crossing lies outside the grid at either return period are left out; tiles shown: {shown}.",
        f"Return periods, light to dark as the return period rises (viridis): {keys}.",
    ]


def plot_factor_comparison(result: RPComparison, out: Path) -> None:
    """Plot pooled bias and CSI against the parameter per return period, and the tiles' crossings."""
    pooled, factors, reference_rp = result.pooled, result.per_tile_factors, result.reference_rp
    variants = [v for v in FIGURE_VARIANTS if (pooled["variant"] == v).any()]
    if not variants:
        print(f"no {' or '.join(FIGURE_VARIANTS)} runs: no {out.name}")
        return
    rps = sorted(pooled["rp"].unique())
    styles = rp_styles(rps)
    fig, axes = plt.subplots(len(variants), 3, figsize=(DOUBLE_COLUMN_MM / MM_PER_INCH, 2.5 * len(variants) + 0.3),
                             squeeze=False, layout="constrained")
    for col in (0, 1):  # bias and CSI keep one scale across the rows
        for ax in axes[1:, col]:
            ax.sharey(axes[0, col])
    n_shown = {}
    for i, variant in enumerate(variants):
        ax_bias, ax_csi, ax_tiles = axes[i]
        runs = pooled[pooled["variant"] == variant]
        limits = _padded_limits(runs["parameter"])
        for rp in rps:
            r = runs[runs["rp"] == rp]
            color, ls, marker = styles[rp]
            ax_bias.fill_between(r["parameter"], r["bias_p5"], r["bias_p95"], color=color, alpha=0.2, linewidth=0)
            for ax, column in ((ax_bias, "bias"), (ax_csi, "CSI")):
                ax.plot(r["parameter"], r[column], color=color, ls=ls, marker=marker, ms=3, lw=1.0)
        ax_bias.axhline(1.0, color=MUTED, lw=0.6, zorder=0)
        crossing = (factors[(factors["variant"] == variant) & factors["scored"]]
                    .pivot(index="tile_id", columns="rp", values="bias_crossing"))
        for rp in rps:
            if rp == reference_rp or rp not in crossing or reference_rp not in crossing:
                continue
            both = crossing[[reference_rp, rp]].dropna()
            n_shown[variant, rp] = len(both)
            color, _, marker = styles[rp]
            ax_tiles.scatter(both[reference_rp], both[rp], s=10, color=color, marker=marker, alpha=0.6, linewidths=0)
        ax_tiles.plot(limits, limits, color=MUTED, lw=0.6, zorder=0)
        ax_tiles.set_ylim(limits)
        name, short, unit = PARAMETER_AXIS[variant]
        units = f" ({unit})" if unit else ""
        ax_bias.set(xlabel=f"{name}{units}", ylabel="Pooled bias")
        ax_csi.set(xlabel=f"{name}{units}", ylabel="Pooled CSI (area)")
        ax_tiles.set(xlabel=f"{short} at tile bias 1, RP{reference_rp}{units}",
                     ylabel=f"{short} at tile bias 1, other RP{units}")
        for j, ax in enumerate(axes[i]):
            ax.set_xlim(limits)
            ax.set_box_aspect(1)
            panel_letters(ax, string.ascii_lowercase[3 * i + j], fontsize=8,
                          label=DISPLAY_LABEL.get(variant, variant) if j == 0 else None)
    for ax in axes.flat:
        ax.tick_params(labelsize=7)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(5, steps=ROUND_TICK_STEPS))
    handles = [Line2D([], [], color=c, ls=ls, marker=m, ms=3, lw=1.0,
                      label=f"RP{rp}" + (" (reference)" if rp == reference_rp else ""))
               for rp, (c, ls, m) in styles.items()]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=7)
    save_figure(fig, out)
    plt.close(fig)
    write_caption(out, _caption(result, variants, styles, n_shown))
    print(f"wrote {out}")


def read_per_tile_tables(root: Path, base_dir_name: str, return_periods: Sequence[int]) -> pd.DataFrame:
    """Read each return period's variant_runs_per_tile.csv into one table with an rp column."""
    frames = []
    for rp in sorted({int(rp) for rp in return_periods}):
        name = rp_base_dir_name(base_dir_name, rp)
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
        frames.append(table.assign(rp=rp))
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(_REPO_ROOT / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--base-dir-name", required=True,
                        help="the return-period test under paths.root, with one calibration per return period in "
                             "<name>/RP<rp>")
    parser.add_argument("--return-periods", type=int, nargs="+", default=[10, 100, 500])
    parser.add_argument("--reference-rp", type=int, default=100, help="the return period the others are compared with")
    parser.add_argument("--min-flood-km2", type=float, default=1.0,
                        help="score only tiles SFINCS floods by at least this much at every return period")
    parser.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples of the scored tiles")
    parser.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    args = parser.parse_args()

    config = Path(args.config)
    root = read_root(config)
    per_tile = read_per_tile_tables(root, args.base_dir_name, args.return_periods)
    result = compare_return_periods(per_tile, args.return_periods, args.reference_rp, args.min_flood_km2,
                                    args.n_boot, args.seed)
    print("\n".join(summary_lines(result)))

    analysis = root / args.base_dir_name / ANALYSIS_DIR
    analysis.mkdir(parents=True, exist_ok=True)
    for name, table in ((POOLED_NAME, result.pooled), (FACTOR_SUMMARY_NAME, result.factor_summary),
                        (PER_TILE_FACTORS_NAME, result.per_tile_factors), (TILE_SHIFTS_NAME, result.tile_shifts)):
        retry_transient_io(table.to_csv, analysis / name, index=False)
        print(f"wrote {analysis / name}")
    apply_style()
    fig_dir = read_figures_root(config) / FIGURES_DIR / args.base_dir_name
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_factor_comparison(result, fig_dir / FIGURE_NAME)


if __name__ == "__main__":
    main()
