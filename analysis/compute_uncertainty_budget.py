"""Tabulate the range of no-adaptation EAI per uncertainty source, per country and globally.

Sources (config `uncertainty`):
- slr_land_motion: the SLR trajectory with AR6 land motion (p17-p83, quadrature,
  `land_motion.shifted_levels_mm`); one global trajectory, so country deviations add up.
- dem_bias_<name>: each regional DEM bias of `uncertainty.dem_bias_m`. A ground error delta moves
  the sea against the ground at every return period, the design level of the 2020 defences included
  (their design depth comes from the same DEM), so the EAI under it is the median trajectory + delta
  read with the defences designed at delta: the protect matrices of the design levels
  (`config_utils.design_waterlevel_names`, offsets from protection.baseline_waterlevel_name),
  linear in delta between them and held beyond. Climate fingerprint taken as 1 (median at the
  coastal stations ~0.9, so the shift is ~10 % small). -/+ sigma, the same in every year; fully
  correlated within a country, independent between countries: global deviations add in quadrature,
  each side on its own.
- dem_noise_<name>: a sensitivity to random per-pixel DEM error (`uncertainty.dem_noise_m`): the
  expected EAI over ground errors N(0, sigma), read as for dem_bias (Gauss-Hermite), each pixel's
  flooding a bathtub so its noise only smooths the EAI curve. Not a range: eai_low and eai_high are
  the median and the expected EAI, the lower first; global values add up.
- method_sfincs: the flood model against SFINCS. Per hop-0 tile of sfincs_comparison, the exposed
  population of SFINCS and of the eikonal run at the tile's own parameter at the calibration's
  return period (RP100); the p17-p83 of the ratio sum(SFINCS) / sum(eikonal) over a tile bootstrap
  scale the median EAI. The ratio is assumed to hold at every return period, level and year, so it is
  not centred on 1 where the model is biased. A country pools the tiles by their share of its land
  area (n_tiles: tiles it touches), so a country on one or two tiles gets a too narrow range.

Writes uncertainty_budget.csv to --out-dir (default: visualization.output_dir): one row per scope
(ISO or "global"), source, SSP and year with eai_p50, eai_low, eai_high (people per year) and, for
method_sfincs, n_tiles; and the figure uncertainty_budget.png/.pdf/.txt of these ranges as change
from the median (`plot_budget`).

Usage:
    python analysis/compute_uncertainty_budget.py --config snakemake_workflow/config/config.yml \\
        --exposure-dir <merged_results>/exposure [--out-dir <figures>]
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import NamedTuple

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "sfincs_tiles"))
from analysis_figures import load_growth_matrix_csv, load_slr_trajectories  # noqa: E402
from calibration_paths import ANALYSIS_DIR, BASE_DIR_NAME, PER_TILE_NAME  # noqa: E402
from config_utils import design_waterlevel_names, load_config, load_data_catalog, retry_transient_io  # noqa: E402
from exposure_analysis import resolve_ssp_scenario_eai  # noqa: E402
from figure_style import (  # noqa: E402
    DOUBLE_COLUMN_MM, MM_PER_INCH, MUTED, UNCERTAINTY_SOURCE_STYLES, apply_style, panel_letters, save_figure,
    write_caption,
)
from flood_variants import PARAMETER_KEY, TILE_PARAMETERS_KEY, VARIANTS, run_key  # noqa: E402
from land_motion import PERCENTILE_BOUND, land_motion_matrix_name  # noqa: E402
from population_growth import load_ssp_growth_factors  # noqa: E402

log = logging.getLogger(__name__)

SLR_SOURCE = "slr_land_motion"
METHOD_SOURCE = "method_sfincs"
GLOBAL = "global"
LIKELY_QUANTILES = (0.17, 0.83)
NOISE_NODES = 9  # Gauss-Hermite nodes; the EAI-level curve is piecewise linear on 500 mm steps
EQUAL_AREA_CRS = "EPSG:6933"
COLUMNS = ["scope", "source", "ssp", "year", "eai_p50", "eai_low", "eai_high", "n_tiles"]
SOURCE_LABELS = {
    SLR_SOURCE: "Sea-level rise + land motion",
    "dem_bias_pronk_2024": "DEM bias, Pronk et al. (2024)",
    "dem_bias_lidar_gauges": "DEM bias, lidar and gauges",
    METHOD_SOURCE: "Flood model vs SFINCS",
    "dem_noise_pronk_2024_rmse": "DEM noise, RMSE (sensitivity)",
    "dem_noise_pronk_2024_mae": "DEM noise, MAE (sensitivity)",
}
FIGURE_NAME = "uncertainty_budget"
TOP_COUNTRIES = 8


class MethodRatios(NamedTuple):
    """Likely range of SFINCS / model exposed population: per country (low, high, n_tiles) and global."""

    country: pd.DataFrame
    global_low: float
    global_high: float
    n_tiles: int


def flood_variant(flooding: dict) -> str:
    """Return the flood_variants.VARIANTS name of a `simulation.flooding` block."""
    for name, spec in VARIANTS.items():
        if (spec["model"] == flooding["model"] and spec["cap"] == bool(flooding["volume_cap"]["enabled"])
                and spec["friction_source"] in (None, flooding["friction_source"])):
            return name
    raise ValueError(f"no flood variant for model {flooding['model']!r}, friction {flooding['friction_source']!r}")


def tile_run_keys(flooding: dict, tile_ids: list[int]) -> pd.Series:
    """Return per tile the sfincs_comparison run key of the run `flooding` describes."""
    variant = flood_variant(flooding)
    source = VARIANTS[variant]["friction_source"]
    if source is None:
        return pd.Series(run_key(variant), index=pd.Index(tile_ids, name="tile_id"))
    if flooding.get(TILE_PARAMETERS_KEY):
        table = pd.read_csv(flooding[TILE_PARAMETERS_KEY]).set_index("tile_id")["parameter"]
        parameters = table.reindex(tile_ids)
        if parameters.isna().any():
            raise ValueError(f"{flooding[TILE_PARAMETERS_KEY]} lacks tiles {parameters.index[parameters.isna()][:5].tolist()}")
    else:
        parameters = pd.Series(float(flooding[PARAMETER_KEY[source]]), index=tile_ids)
    return pd.Series([run_key(variant, p) for p in parameters], index=pd.Index(tile_ids, name="tile_id"))


def tile_exposed_population(per_tile: pd.DataFrame, run_keys: pd.Series) -> pd.DataFrame:
    """Return per tile (index tile_id) pop_model and pop_sfincs of the chosen run, tiles scored with population."""
    scored = per_tile.set_index(["tile_id", "run_key"])
    chosen = scored.reindex(pd.MultiIndex.from_arrays([run_keys.index, run_keys.to_numpy()]))
    out = pd.DataFrame({"pop_model": (chosen["matched_pop"] + chosen["model_only_pop"]).to_numpy(),
                        "pop_sfincs": (chosen["matched_pop"] + chosen["sfincs_only_pop"]).to_numpy()},
                       index=run_keys.index)
    return out.dropna()


def tile_country_shares(tiles: gpd.GeoDataFrame, units: gpd.GeoDataFrame) -> pd.DataFrame:
    """Return the share of each tile's land area per country (tile_id x ISO; rows sum to 1)."""
    parts = gpd.overlay(tiles[["tile_id", "geometry"]].to_crs(EQUAL_AREA_CRS),
                        units[["ISO", "geometry"]].to_crs(EQUAL_AREA_CRS), how="intersection", keep_geom_type=True)
    area = parts.assign(area=parts.area).pivot_table(index="tile_id", columns="ISO", values="area", aggfunc="sum",
                                                     fill_value=0.0)
    return area.div(area.sum(axis=1), axis=0)


def method_ratios(pop: pd.DataFrame, shares: pd.DataFrame, n_samples: int, seed: int) -> MethodRatios:
    """Bootstrap the tiles; return the p17-p83 of sum(pop_sfincs) / sum(pop_model), per country and globally.

    `shares` (tile_id x ISO) weighs each tile's population into a country; tiles without a share
    count only globally.
    """
    rng = np.random.default_rng(seed)
    n = len(pop)
    draws = rng.integers(0, n, (n_samples, n))
    model, sfincs = pop["pop_model"].to_numpy(), pop["pop_sfincs"].to_numpy()
    weights = shares.reindex(pop.index, fill_value=0.0)
    weights = weights.loc[:, weights.sum(axis=0) > 0]
    w = weights.to_numpy()
    # Columns: global, then each country. Summed per draw by indexing: once the hydromt catalog is
    # loaded, a numpy matrix-matrix product aborts the process on Windows.
    stacked_sfincs = np.column_stack([sfincs, w * sfincs[:, None]])
    stacked_model = np.column_stack([model, w * model[:, None]])
    sums_sfincs = np.stack([stacked_sfincs[d].sum(axis=0) for d in draws])
    sums_model = np.stack([stacked_model[d].sum(axis=0) for d in draws])
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = sums_sfincs / sums_model
    global_ratio, country_ratio = ratio[:, 0], ratio[:, 1:]
    low, high = np.nanquantile(country_ratio, LIKELY_QUANTILES, axis=0)
    country = pd.DataFrame({"low": low, "high": high, "n_tiles": (w > 0).sum(axis=0)},
                           index=pd.Index(weights.columns, name="ISO"))
    g_low, g_high = np.quantile(global_ratio, LIKELY_QUANTILES)
    return MethodRatios(country, float(g_low), float(g_high), n)


def _quantile_trajectories(traj: pd.DataFrame, ssps: list[str], quantile: str) -> pd.DataFrame:
    return traj[[f"{s}_{quantile}" for s in ssps]].rename(columns=lambda c: c.rsplit("_", 1)[0])


def _rows(source: str, low: pd.DataFrame, p50: pd.DataFrame, high: pd.DataFrame, ssps: list[str],
          years: list[int], correlated: bool) -> list[dict]:
    rows = []
    for ssp in ssps:
        for year in years:
            col = f"EAI_{ssp}_{year}"
            lo, mid, hi = low[col], p50[col], high[col]
            rows += [{"scope": iso, "source": source, "ssp": ssp, "year": year,
                      "eai_p50": mid[iso], "eai_low": lo[iso], "eai_high": hi[iso]} for iso in mid.index]
            down, up = (mid - lo).clip(lower=0.0), (hi - mid).clip(lower=0.0)
            if correlated:
                spread_down, spread_up = down.sum(), up.sum()
            else:
                spread_down, spread_up = float(np.sqrt((down ** 2).sum())), float(np.sqrt((up ** 2).sum()))
            rows.append({"scope": GLOBAL, "source": source, "ssp": ssp, "year": year, "eai_p50": mid.sum(),
                         "eai_low": mid.sum() - spread_down, "eai_high": mid.sum() + spread_up})
    return rows


def _method_rows(ratios: MethodRatios, p50: pd.DataFrame, ssps: list[str], years: list[int]) -> list[dict]:
    rows = []
    country = ratios.country.reindex(p50.index)
    for ssp in ssps:
        for year in years:
            mid = p50[f"EAI_{ssp}_{year}"]
            rows += [{"scope": iso, "source": METHOD_SOURCE, "ssp": ssp, "year": year, "eai_p50": mid[iso],
                      "eai_low": mid[iso] * country.at[iso, "low"], "eai_high": mid[iso] * country.at[iso, "high"],
                      "n_tiles": country.at[iso, "n_tiles"]} for iso in mid.index]
            rows.append({"scope": GLOBAL, "source": METHOD_SOURCE, "ssp": ssp, "year": year, "eai_p50": mid.sum(),
                         "eai_low": mid.sum() * ratios.global_low, "eai_high": mid.sum() * ratios.global_high,
                         "n_tiles": ratios.n_tiles})
    return rows


def _noise_rows(source: str, noisy: pd.DataFrame, p50: pd.DataFrame, ssps: list[str], years: list[int]) -> list[dict]:
    rows = []
    for ssp in ssps:
        for year in years:
            col = f"EAI_{ssp}_{year}"
            mid, expected = p50[col], noisy[col]
            scopes = [(iso, mid[iso], expected[iso]) for iso in mid.index] + [(GLOBAL, mid.sum(), expected.sum())]
            rows += [{"scope": scope, "source": source, "ssp": ssp, "year": year, "eai_p50": m,
                      "eai_low": min(m, e), "eai_high": max(m, e)} for scope, m, e in scopes]
    return rows


def _ground_error_reader(eai_by_offset: dict[float, pd.DataFrame]):
    offsets = sorted(eai_by_offset)
    stacked = np.stack([eai_by_offset[o].to_numpy() for o in offsets])
    template = eai_by_offset[offsets[0]]

    def at(delta_mm: float) -> pd.DataFrame:
        d = float(np.clip(delta_mm, offsets[0], offsets[-1]))
        i = min(int(np.searchsorted(offsets, d, side="right")) - 1, len(offsets) - 2)
        t = (d - offsets[i]) / (offsets[i + 1] - offsets[i])
        return pd.DataFrame((1 - t) * stacked[i] + t * stacked[i + 1], index=template.index, columns=template.columns)

    return at


def uncertainty_budget(by_class: pd.DataFrame, slr_mm: list[float], growth_df, traj: pd.DataFrame,
                       ssps: list[str], years: list[int], dem_bias_m: dict[str, float],
                       method: MethodRatios | None = None, dem_noise_m: dict[str, float] | None = None,
                       design_classes: dict[float, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Return the EAI range of each source per country and globally (columns COLUMNS).

    `by_class`: EAI per (ISO, land motion, band) at the modelled levels `slr_mm`, 2020 population.
    `traj`: {SSP}_p17 / _p50 / _p83 global-mean SLR (mm, relative to 2020) by year.
    `design_classes`: like `by_class` with the defences designed at each offset (mm) from the 2020
    design level, 0 included (`load_design_classes`); without it, no DEM rows.
    """
    isos = sorted(by_class.index.get_level_values(0).unique())
    median = _quantile_trajectories(traj, ssps, "p50")

    def resolve(levels: pd.DataFrame, bound: int = 0, classes: pd.DataFrame | None = None) -> pd.DataFrame:
        return resolve_ssp_scenario_eai(by_class if classes is None else classes, slr_mm, growth_df, ssps, years,
                                        levels, isos, bound, median if bound else None)

    p50 = resolve(median)
    rows = _rows(SLR_SOURCE, resolve(_quantile_trajectories(traj, ssps, "p17"), PERCENTILE_BOUND["p17"]), p50,
                 resolve(_quantile_trajectories(traj, ssps, "p83"), PERCENTILE_BOUND["p83"]), ssps, years,
                 correlated=True)
    if design_classes is not None:
        ground_error = _ground_error_reader({o: resolve(median + o, classes=c) for o, c in design_classes.items()})
        for source, sigma_m in dem_bias_m.items():
            shift_mm = 1000.0 * float(sigma_m)
            rows += _rows(f"dem_bias_{source}", ground_error(-shift_mm), p50, ground_error(shift_mm),
                          ssps, years, correlated=False)
        nodes, weights = np.polynomial.hermite_e.hermegauss(NOISE_NODES)
        weights = weights / weights.sum()
        for source, sigma_m in (dem_noise_m or {}).items():
            noisy = sum(w * ground_error(1000.0 * float(sigma_m) * x) for x, w in zip(nodes, weights))
            rows += _noise_rows(f"dem_noise_{source}", noisy, p50, ssps, years)
    if method is not None:
        rows += _method_rows(method, p50, ssps, years)
    return pd.DataFrame(rows, columns=COLUMNS)


def _source_order(sources) -> list[str]:
    present = list(dict.fromkeys(sources))
    rank = {SLR_SOURCE: 0, METHOD_SOURCE: 2}
    return sorted(present, key=lambda s: (rank.get(s, 3 if s.startswith("dem_noise") else 1), present.index(s)))


def _percent(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.assign(low_pct=100.0 * (rows["eai_low"] / rows["eai_p50"] - 1.0),
                       high_pct=100.0 * (rows["eai_high"] / rows["eai_p50"] - 1.0))


def _interval(ax: plt.Axes, source: str, low: float, high: float, y: float, filled: bool = True) -> None:
    color, marker = UNCERTAINTY_SOURCE_STYLES.get(source, (MUTED, "o"))
    ax.plot([low, high], [y, y], color=color, lw=1.2, marker=marker, markersize=3.5,
            markerfacecolor=color if filled else "white", markeredgewidth=0.8)


def plot_budget(table: pd.DataFrame, path: Path, ssp_labels: dict[str, str], missing_note: str | None = None) -> None:
    """Draw each source's EAI range as change from the median: global per SSP and year, and per country.

    Panels (a), (b): the first two SSPs of `table`, global, each year a row offset; (c) the first SSP's
    last year for the TOP_COUNTRIES countries of largest median EAI, without the noise sensitivities.
    """
    apply_style()
    table = _percent(table[table["eai_p50"] > 0])
    ssps = list(dict.fromkeys(table["ssp"]))[:2]
    years = sorted(table["year"].unique())
    sources = _source_order(table["source"])
    ranges = [s for s in sources if not s.startswith("dem_noise")]
    focus_ssp, focus_year = ssps[0], years[-1]
    focus = table[(table["ssp"] == focus_ssp) & (table["year"] == focus_year) & (table["scope"] != GLOBAL)]
    countries = (focus[focus["source"] == SLR_SOURCE].nlargest(TOP_COUNTRIES, "eai_p50")["scope"].tolist())

    fig = plt.figure(figsize=(DOUBLE_COLUMN_MM / MM_PER_INCH, 140 / MM_PER_INCH))
    grid = fig.add_gridspec(2, 2, height_ratios=[len(sources), 1.25 * len(countries)], hspace=0.35, wspace=0.08,
                            left=0.26, right=0.98)
    top = [fig.add_subplot(grid[0, 0])]
    top.append(fig.add_subplot(grid[0, 1], sharex=top[0], sharey=top[0]))
    bottom = fig.add_subplot(grid[1, :], sharex=top[0])
    offsets = np.linspace(0.18, -0.18, len(years)) if len(years) > 1 else [0.0]
    for letter, ax, ssp in zip("ab", top, ssps):
        glob = table[(table["scope"] == GLOBAL) & (table["ssp"] == ssp)].set_index(["source", "year"])
        for i, source in enumerate(sources):
            for k, (year, dy) in enumerate(zip(years, offsets)):
                if (source, year) in glob.index:
                    row = glob.loc[(source, year)]
                    _interval(ax, source, row["low_pct"], row["high_pct"], -i + dy, filled=k == len(years) - 1)
        ax.set_yticks(-np.arange(len(sources)), [SOURCE_LABELS.get(s, s) for s in sources])
        ax.set_ylim(-len(sources) + 0.5, 0.5)
        panel_letters(ax, letter, fontsize=9, label=ssp_labels.get(ssp, ssp))
    top[1].tick_params(labelleft=False)
    top[0].legend(handles=[Line2D([], [], color="black", lw=1.2, marker="o", markersize=3.5,
                                  markerfacecolor="black" if k == len(years) - 1 else "white", label=str(y))
                           for k, y in enumerate(years)], frameon=False, loc="lower left", fontsize=7)

    rows = focus.set_index(["scope", "source"])
    spread = np.linspace(0.3, -0.3, len(ranges)) if len(ranges) > 1 else [0.0]
    for i, iso in enumerate(countries):
        for source, dy in zip(ranges, spread):
            if (iso, source) in rows.index and np.isfinite(rows.loc[(iso, source), "low_pct"]):
                _interval(bottom, source, rows.loc[(iso, source), "low_pct"], rows.loc[(iso, source), "high_pct"], -i + dy)
    bottom.set_yticks(-np.arange(len(countries)), countries)
    bottom.set_ylim(-len(countries) + 0.5, 0.5)
    bottom.legend(handles=[Line2D([], [], color=UNCERTAINTY_SOURCE_STYLES.get(s, (MUTED, "o"))[0], lw=1.2,
                                  marker=UNCERTAINTY_SOURCE_STYLES.get(s, (MUTED, "o"))[1], markersize=3.5,
                                  label=SOURCE_LABELS.get(s, s)) for s in ranges],
                  frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7)
    panel_letters(bottom, "c", fontsize=9, label=f"{ssp_labels.get(focus_ssp, focus_ssp)}, {focus_year}, "
                                                 f"the {len(countries)} countries of largest EAI")
    for ax in (*top, bottom):
        ax.axvline(0.0, color=MUTED, lw=0.6, zorder=0)
        ax.tick_params(axis="y", length=0)
    bottom.set_xlabel("Change in expected annual exposed population from the median (%)")
    for ax in top:
        ax.tick_params(labelbottom=True)
        ax.set_xlabel("Change from the median (%)")
    save_figure(fig, path)
    plt.close(fig)

    glob = table[(table["scope"] == GLOBAL) & (table["ssp"] == focus_ssp) & (table["year"] == focus_year)
                 & table["source"].isin(ranges)].assign(width=lambda d: d["high_pct"] - d["low_pct"])
    wide, narrow = glob.loc[glob["width"].idxmax()], glob.loc[glob["width"].idxmin()]
    def fmt(row: pd.Series) -> str:
        label = SOURCE_LABELS.get(row["source"], row["source"])
        return f"{label[0].lower()}{label[1:]} ({row['low_pct']:+.0f} to {row['high_pct']:+.0f} %)"

    lines = [
        f"By {focus_year} ({ssp_labels.get(focus_ssp, focus_ssp)}) the global expected annual exposed population "
        f"(EAI, no adaptation) is most uncertain through {fmt(wide)} and least through {fmt(narrow)}.",
        "Each line is the range of EAI around its median (vertical line) for one source, as change from the median; "
        f"colour and marker give the source. (a), (b): global EAI, {' and '.join(map(str, years))} as offset rows "
        f"(open markers {years[0]}, filled {years[-1]}). (c): the {len(countries)} countries (ISO codes) of largest "
        f"median EAI in {focus_year}.",
        "Sea-level rise + land motion: p17-p83 of the AR6 trajectory with the AR6 land-motion likely range in "
        "quadrature, the same globally (country ranges add up). DEM bias: a regional ground-height error of -/+1 "
        "sigma, read with the 2020 defences moving with it, independent between countries (global range in "
        "quadrature). Flood model vs SFINCS: p17-p83 of the SFINCS / eikonal exposed-population ratio at RP100 over a "
        "tile bootstrap, scaling the median, not centred on it where the model is biased; country ranges on few tiles "
        "are too narrow. DEM noise (sensitivity): expected EAI under random per-pixel ground error, drawn from the "
        "median to it.",
    ]
    if missing_note:
        lines.append(missing_note)
    write_caption(path, lines)


def load_design_classes(cfg: dict, exposure_dir: Path, by_class: pd.DataFrame, slr_mm: list[float]
                        ) -> dict[float, pd.DataFrame]:
    """Return the land-motion EAI per design level, keyed by its offset (mm) from the 2020 design level.

    Raises ValueError unless a design level lies below the 2020 one (protection.extra_design_waterlevel_names),
    so both sides of a ground error are read.
    """
    baseline = cfg["protection"]["baseline_waterlevel_name"]
    base_mm = float(baseline.split("_")[1])
    out = {0.0: by_class}
    for name in design_waterlevel_names(cfg["protection"], cfg["adaptation"]):
        if name == baseline:
            continue
        path = exposure_dir / land_motion_matrix_name(f"protect_{name}")
        if not path.exists():
            raise ValueError(f"missing {path}: rerun compute_exposure_analysis.py with the design level {name}")
        matrix, levels, _ = load_growth_matrix_csv(path)
        if levels != slr_mm:
            raise ValueError(f"{path} has the levels {levels}, the baseline {slr_mm}")
        out[float(name.split("_")[1]) - base_mm] = matrix.xs(0.0, axis=1, level="growth_frac")
    if min(out) >= 0:
        raise ValueError(f"no design level below {baseline} in protection.extra_design_waterlevel_names")
    return out


def load_method_ratios(cfg: dict) -> MethodRatios:
    """Read sfincs_comparison's per-tile scores for the configured run and bootstrap the ratio."""
    from coastline_maps import load_country_units

    per_tile_csv = Path(cfg["paths"]["root"]) / BASE_DIR_NAME / ANALYSIS_DIR / PER_TILE_NAME
    per_tile = retry_transient_io(pd.read_csv, per_tile_csv)
    run_keys = tile_run_keys(cfg["simulation"]["flooding"], sorted(per_tile["tile_id"].unique()))
    pop = tile_exposed_population(per_tile, run_keys)
    if pop.empty:
        raise ValueError(f"{per_tile_csv} has no population counts for the runs {sorted(set(run_keys))[:3]}")
    tiles = gpd.read_file(cfg["tile_grid"]["path"])
    shares = tile_country_shares(tiles[tiles["tile_id"].isin(pop.index)], load_country_units())
    unc = cfg["uncertainty"]
    ratios = method_ratios(pop, shares, int(unc["method_bootstrap_samples"]), int(unc["method_bootstrap_seed"]))
    print(f"SFINCS / model exposed population over {ratios.n_tiles} tiles: pooled "
          f"{pop['pop_sfincs'].sum() / pop['pop_model'].sum():.3f}, likely range "
          f"{ratios.global_low:.3f}-{ratios.global_high:.3f}")
    return ratios


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--exposure-dir", required=True, type=Path)
    parser.add_argument("--out-dir", default=None, type=Path)
    args = parser.parse_args()

    cfg = load_config(args.config)
    unc = cfg["uncertainty"]
    viz = cfg["visualization"]
    matrix_csv = args.exposure_dir / land_motion_matrix_name("baseline")
    if not matrix_csv.exists():
        sys.exit(f"Missing the baseline land-motion matrix {matrix_csv}: run compute_exposure_analysis.py first")
    matrix, slr_mm, growth_fracs = load_growth_matrix_csv(matrix_csv)
    if 0.0 not in growth_fracs:
        sys.exit(f"{matrix_csv} has no 0 % population-growth column")
    traj = load_slr_trajectories(viz["slr_trajectories_csv"])
    ssps = list(unc["ssps"])
    missing = [f"{s}_{q}" for s in ssps for q in PERCENTILE_BOUND if f"{s}_{q}" not in traj.columns]
    if missing:
        sys.exit(f"{viz['slr_trajectories_csv']} lacks the trajectories {missing}")
    growth_df = load_ssp_growth_factors(load_data_catalog(cfg).get_source("ssp_population_growth_factors").path)

    by_class = matrix.xs(0.0, axis=1, level="growth_frac")
    # Loud but scoped: a missing input skips only the sources that need it; the exit code is 1.
    try:
        method = load_method_ratios(cfg)
    except (OSError, KeyError, ValueError) as exc:
        log.error("method_sfincs skipped: %s", exc)
        method = None
    try:
        design_classes = load_design_classes(cfg, args.exposure_dir, by_class, slr_mm)
    except (OSError, ValueError) as exc:
        log.error("dem_bias and dem_noise skipped: %s", exc)
        design_classes = None

    table = uncertainty_budget(by_class, slr_mm, growth_df, traj, ssps,
                               [int(y) for y in unc["years"]], dict(unc["dem_bias_m"]), method,
                               dict(unc["dem_noise_m"]), design_classes)
    out_dir = args.out_dir or Path(viz["output_dir"])
    retry_transient_io(out_dir.mkdir, parents=True, exist_ok=True)
    out = out_dir / "uncertainty_budget.csv"
    table.to_csv(out, index=False)
    print(f"Written: {out}")
    missing = [] if design_classes is not None else ["DEM bias and DEM noise"]
    missing += [] if method is not None else ["flood model vs SFINCS"]
    note = f"Not shown, their inputs missing: {', '.join(missing)}." if missing else None
    ssp_labels = {s: f"{s}-{(c % 100) / 10:.1f}" for s, c in cfg["visualization"]["ssp_rcp_codes"].items()}
    plot_budget(table, out_dir / f"{FIGURE_NAME}.png", ssp_labels, note)
    print(f"Written: {out_dir / FIGURE_NAME}.png")
    glob = table[table["scope"] == GLOBAL].copy()
    for col in ("eai_p50", "eai_low", "eai_high"):
        glob[col] = (glob[col] / 1e6).round(1)
    print("Global EAI (M people/yr):")
    print(glob.drop(columns="scope").to_string(index=False))
    if method is None or design_classes is None:
        sys.exit(1)


if __name__ == "__main__":
    main()
