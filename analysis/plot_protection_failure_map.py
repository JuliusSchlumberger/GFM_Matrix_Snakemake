"""Map in how many SSPs each country's current coastal protection fails by the end year.

A country's protection fails when its expected annual people exposed (EAI) in the end year, with
today's FLOPROS defences kept at their design water level, reaches its EAI today without any
defences: sea-level rise has then used up the protection's whole present-day benefit. Defended
EAI comes from compute_exposure_analysis.py's land-motion matrix at 2020 population (the
pathway the SSP tables follow); undefended 2020 EAI integrates its flood totals (flood_totals/)
and the undefended static flood, summed from the chunk rasters and cached in the output dir.

Usage:
    python analysis/plot_protection_failure_map.py \\
        --config snakemake_workflow/config/config.yml \\
        --exposure-dir <merged_results>/exposure \\
        --out-dir <figures> \\
        [--year 2100]
"""

from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import _is_placeholder, _read_band, _read_band_and_transform, discover_chunk_ids  # noqa: E402
from analysis_figures import load_growth_matrix_csv, load_slr_trajectories  # noqa: E402
from coastline_maps import (  # noqa: E402
    ABSOLUTE_LABELS, COASTLINE_CACHE_NAME, EQUAL_EARTH, LAT_RANGE_DEG, add_width_legend, cached_coastlines,
    coastless_countries, draw_coast_map, map_window, single_hue_classes,
)
from config_utils import load_config, load_data_catalog  # noqa: E402
from exposure_analysis import _build_iso_index, _trapezoid_eai, country_sums, eai_return_periods  # noqa: E402
from exposure_fractions import FLOODED, read_bands  # noqa: E402
from figure_style import DOUBLE_COLUMN_MM, MM_PER_INCH, apply_style, save_figure, write_caption  # noqa: E402
from land_motion import eai_at_shifted_levels, land_motion_matrix_name  # noqa: E402
from output_paths import exposure_geogunit_grid, exposure_population_grid, static_exposure_fractions  # noqa: E402
from plot_exposure_change_figure import REFERENCE_YEAR, ssp_label  # noqa: E402
from validation import load_iso_lookup  # noqa: E402

log = logging.getLogger(__name__)

REFERENCE_LEVEL = "SLR_0"
STATIC_CACHE_NAME = f"undefended_static_exposure_{REFERENCE_LEVEL}.csv"
SLR_QUANTILE = "p50"


def _static_chunk(cid: str, merged_dir: Path, level: str, iso_lookup: dict[int, str]) -> dict[str, float]:
    pop, _ = _read_band_and_transform(exposure_population_grid(merged_dir, cid), "float64", 0.0)
    pop[~np.isfinite(pop)] = 0.0
    geo = _read_band(exposure_geogunit_grid(merged_dir, cid), "int32", -1)
    geo[geo < 0] = -1
    iso_index = _build_iso_index(geo, iso_lookup)
    path = static_exposure_fractions(merged_dir, cid, level)
    if not iso_index[0] or _is_placeholder(path):
        return {}
    flooded = read_bands(path)[FLOODED]
    exposed, _ = country_sums(flooded * pop, flooded, geo, iso_lookup, iso_index)
    return exposed


def undefended_static_exposure(merged_dir: Path, level: str, iso_lookup: dict[int, str],
                               workers: int = 16) -> pd.Series:
    """Sum the static flood's exposed people per country without defences at one SLR level."""
    chunk_ids, _ = discover_chunk_ids(merged_dir)
    if not chunk_ids:
        raise FileNotFoundError(f"No populated exposure-fraction chunks under {merged_dir / 'chunks'}")
    totals: dict[str, float] = {}
    with ThreadPoolExecutor(workers) as pool:
        for chunk in pool.map(lambda cid: _static_chunk(cid, merged_dir, level, iso_lookup), chunk_ids):
            for iso, people in chunk.items():
                totals[iso] = totals.get(iso, 0.0) + people
    return pd.Series(totals, dtype="float64", name=level).rename_axis("ISO").sort_index()


def undefended_eai(flood_totals: pd.DataFrame, static: pd.Series, level: str) -> pd.Series:
    """Integrate exposure without defences to EAI per country at `level`, from the static flood at p = 1.

    `flood_totals`: rows iso, return_period ('RP100'), waterlevel_name, total_exposed_pop.
    """
    events = flood_totals[flood_totals["waterlevel_name"] == level]
    events = events.assign(rp=events["return_period"].str.removeprefix("RP").astype(int))
    by_rp = events.pivot_table(index="iso", columns="rp", values="total_exposed_pop", aggfunc="sum", fill_value=0.0)
    rps = sorted(by_rp.columns)
    isos = by_rp.index.union(static.index)
    exposure = np.column_stack([static.reindex(isos, fill_value=0.0).to_numpy(float),
                                by_rp.reindex(isos, fill_value=0.0)[rps].to_numpy(float)])
    return pd.Series(_trapezoid_eai(exposure, eai_return_periods(rps)), index=isos)


def benchmark_ratio(defended_end: pd.Series, undefended_reference: pd.Series) -> pd.Series:
    """Return defended end-year EAI / undefended reference EAI per country.

    Countries exposed in neither are left out; exposure where there is none today gives inf.
    """
    isos = defended_end.index.union(undefended_reference.index)
    end = defended_end.reindex(isos, fill_value=0.0)
    ref = undefended_reference.reindex(isos, fill_value=0.0)
    exposed = (end > 0) | (ref > 0)
    return (end[exposed] / ref[exposed].where(ref[exposed] > 0)).fillna(np.inf)


def failure_count(ratios: dict[str, pd.Series]) -> pd.Series:
    """Return the number of scenarios in which each country's ratio reaches 1."""
    return (pd.DataFrame(ratios) >= 1.0).sum(axis=1)


def plot_protection_failure(land: gpd.GeoDataFrame, coasts: gpd.GeoDataFrame, values: pd.DataFrame,
                            labels: list[str]) -> plt.Figure:
    """Draw one coastline map: colour by `values['failed']` (0..len(labels)-1), width by 'protected_2020'."""
    n = len(labels)
    cmap = single_hue_classes("Oranges", n)
    norm = BoundaryNorm(np.arange(n + 1) - 0.5, cmap.N)
    window = map_window(land)
    xmin, xmax, ymin, ymax = window

    width_in = DOUBLE_COLUMN_MM / MM_PER_INCH
    map_h_in = width_in * (ymax - ymin) / (xmax - xmin)
    legend_h_in = 0.8
    height_in = map_h_in + legend_h_in
    fig = plt.figure(figsize=(width_in, height_in))
    ax = fig.add_axes([0.0, legend_h_in / height_in, 1.0, map_h_in / height_in])
    draw_coast_map(ax, land, coasts, values, "failed", "protected_2020", cmap, norm, window)

    cax = fig.add_axes([0.04, 0.5 * legend_h_in / height_in, 0.46, 0.14 * legend_h_in / height_in])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_ticks(np.arange(n), labels=labels)
    cb.ax.tick_params(length=0)
    cb.set_label("SSPs in which current protection fails")
    cb.outline.set_linewidth(0.5)
    add_width_legend(fig, f"Expected annual people protected in {REFERENCE_YEAR} (people per year)",
                     loc="lower left", bbox_to_anchor=(0.55, 0.0))
    return fig


def _caption(values: pd.DataFrame, labels: list[str], ssp_names: list[str], end_year: int,
             not_nested: list[str], levels: dict[str, float], unmatched: list[str]) -> list[str]:
    n = len(ssp_names)
    counts = values["failed"].value_counts().reindex(range(n + 1), fill_value=0)
    protected = values["protected_2020"]
    share_all = 100.0 * protected[values["failed"] == n].sum() / protected.sum()
    share_none = 100.0 * protected[values["failed"] == 0].sum() / protected.sum()
    order = "; ".join(f"{s} {levels[s] / 1000:.2f} m" for s in ssp_names)
    lines = [
        f"Without adaptation, current coastal protection fails by {end_year} in all {n} SSPs in {counts[n]} of "
        f"{len(values)} countries, which hold {share_all:.0f} % of the expected annual people protected today; "
        f"it holds in every SSP in {counts[0]} countries ({share_none:.0f} %).",
        "Each country's coastline (Natural Earth 10m, land borders removed). Line colour: number of SSPs "
        f"({', '.join(ssp_names)}) in which the protection fails by {end_year}, from {labels[0].lower()} "
        f"(lightest) to {labels[-1].lower()} (darkest). Line width: expected annual people protected in "
        f"{REFERENCE_YEAR}, the difference between exposure without and with defences (people per year, "
        f"classes {', '.join(ABSOLUTE_LABELS)}); wider lines on top.",
        f"Protection fails when the country's expected annual people exposed in {end_year}, with the FLOPROS "
        f"standards kept at their {REFERENCE_YEAR} design water level, reaches its expected annual people exposed "
        f"in {REFERENCE_YEAR} without any defences: sea-level rise has used up the whole present-day benefit of the "
        f"protection. {end_year} exposure follows the {SLR_QUANTILE} global-mean sea-level rise of each SSP (AR6, "
        f"relative to {REFERENCE_YEAR}: {order}) plus vertical land motion; both exposures use {REFERENCE_YEAR} "
        "population, so population growth does not enter. Sea-level-rise uncertainty is not shown.",
    ]
    exceptions = f" (except {', '.join(not_nested)})" if not_nested else ""
    lines.append(f"Failure is nested in sea level{exceptions}: a country that fails in an SSP also fails in every SSP "
                 "with higher sea level, so failing in k SSPs means failing in the k with the highest sea level.")
    lines.append(f"Projection: Equal Earth (WGS84), latitudes {LAT_RANGE_DEG[0]:g} to {LAT_RANGE_DEG[1]:g} "
                 "degrees. Land in light grey.")
    if unmatched:
        lines.append(f"Not drawn (no Natural Earth coastline): {', '.join(unmatched)}.")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--exposure-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--year", type=int, default=2100)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    log.setLevel(logging.INFO)

    cfg = load_config(args.config)
    ssps = list(cfg["population_growth"]["ssps"])
    rcp_codes = cfg["visualization"]["ssp_rcp_codes"]

    matrix_csv = args.exposure_dir / land_motion_matrix_name("baseline")
    totals_dir = args.exposure_dir / "flood_totals"
    missing = [str(p) for p in (matrix_csv, totals_dir) if not p.exists()]
    if missing:
        sys.exit(f"Missing exposure outputs: {missing}")
    matrix, slr_mm, _ = load_growth_matrix_csv(matrix_csv)
    by_class = matrix.xs(0.0, axis=1, level=1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    static_csv = args.out_dir / STATIC_CACHE_NAME
    if static_csv.exists():
        log.info("Reading cached undefended static exposure: %s", static_csv)
        static = pd.read_csv(static_csv, index_col=0)[REFERENCE_LEVEL]
    else:
        log.info("Summing undefended static exposure from the chunk rasters (minutes)")
        iso_lookup = load_iso_lookup(load_data_catalog(cfg), "flopros_protection_standards")
        static = undefended_static_exposure(args.exposure_dir.parent, REFERENCE_LEVEL, iso_lookup)
        static.to_frame().to_csv(static_csv)
    flood_totals = pd.concat(pd.read_csv(p) for p in sorted(totals_dir.glob("flood_totals_*.csv")))
    undefended_2020 = undefended_eai(flood_totals, static, REFERENCE_LEVEL)
    defended_2020 = eai_at_shifted_levels(by_class, slr_mm, 0.0, REFERENCE_YEAR)

    trajectories = load_slr_trajectories(cfg["visualization"]["slr_trajectories_csv"])
    global_mm = {s: float(np.interp(args.year, trajectories.index, trajectories[f"{s}_{SLR_QUANTILE}"]))
                 for s in ssps}
    order = sorted(ssps, key=global_mm.get)
    ratios = {s: benchmark_ratio(eai_at_shifted_levels(by_class, slr_mm, global_mm[s], args.year), undefended_2020)
              for s in order}
    failed = failure_count(ratios)
    flags = pd.DataFrame(ratios).reindex(failed.index) >= 1.0
    not_nested = list(flags.index[(flags.cummax(axis=1) != flags).any(axis=1)])
    if not_nested:
        log.warning("Failure is not nested in sea level for: %s", not_nested)
    new = [iso for iso in failed.index if np.isinf(pd.DataFrame(ratios).loc[iso]).any()]
    if new:
        log.info("Exposed by %d but not today: %s", args.year, new)

    protected_2020 = (undefended_2020 - defended_2020.reindex(undefended_2020.index, fill_value=0.0)).clip(lower=0.0)
    values = pd.DataFrame({"failed": failed, "protected_2020": protected_2020.reindex(failed.index, fill_value=0.0)})
    names = [ssp_label(s, rcp_codes) for s in order]
    labels = ["None", *[f"{k} of {len(order)}" for k in range(1, len(order))], f"All {len(order)}"]

    land, coasts = cached_coastlines(args.out_dir / COASTLINE_CACHE_NAME)
    unmatched = coastless_countries(values["protected_2020"].sort_values(ascending=False, kind="stable").index, coasts)
    if unmatched:
        log.warning("No coastline for countries: %s", unmatched)

    apply_style()
    fig = plot_protection_failure(land.to_crs(EQUAL_EARTH), coasts.to_crs(EQUAL_EARTH), values, labels)
    out = args.out_dir / f"protection_failure_map_{args.year}"
    save_figure(fig, out)
    plt.close(fig)
    write_caption(out, _caption(values, labels, names, args.year, not_nested,
                                {ssp_label(s, rcp_codes): global_mm[s] for s in order}, unmatched))
    values.assign(undefended_2020=undefended_2020, **{f"ratio_{s}": ratios[s] for s in order}).to_csv(
        out.with_suffix(".csv"))
    log.info("Written: %s.png/.pdf/.txt/.csv", out)


if __name__ == "__main__":
    main()
