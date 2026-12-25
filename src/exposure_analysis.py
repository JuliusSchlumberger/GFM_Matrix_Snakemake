"""Compute flood exposure for baseline, protect, retreat, avoid, protect + avoid, and its EAI.

All grids are on the population raster's ~1 km exposure grid; population (2020) is spread evenly
over each cell's 30 m land pixels, and the exposure fractions (exposure_fractions.py) are shares of
those pixels. geo_ids are WRI geogunit-107 IDs (-1 = none).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# Key of the static (permanent) flood in the per-(return period, SLR) dicts: it is exceeded every
# year (p = 1) and anchors the exceedance curve (rule compute_static_exposure_fractions_chunk).
STATIC_RETURN_PERIOD = 1


def eai_return_periods(return_periods: list[int]) -> list[int]:
    """Return the return periods the EAI integrates over: the static flood (p = 1), then `return_periods`."""
    if STATIC_RETURN_PERIOD in return_periods:
        raise ValueError(f"return period {STATIC_RETURN_PERIOD} is the static flood's key, not an event")
    return [STATIC_RETURN_PERIOD, *return_periods]


def _trapezoid_eai(exposures: np.ndarray, return_periods: list[int]) -> np.ndarray:
    # Trapezoid over exceedance probability 1/RP, plus a rectangle tail beyond the max RP.
    rps = sorted(return_periods)
    p = 1.0 / np.array(rps, dtype=float)
    eai = np.zeros(exposures.shape[0], dtype=float)
    for i in range(len(rps) - 1):
        eai += 0.5 * (exposures[:, i] + exposures[:, i + 1]) * (p[i] - p[i + 1])
    eai += exposures[:, -1] * p[-1]
    return eai


def _build_iso_index(
    geo_ids: np.ndarray,
    iso_lookup: dict[int, str],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    # Returns (iso_list, iso_idx, cell_idx) for O(H*W) per-country np.bincount sums.
    iso_list = sorted(set(iso_lookup.values()))
    if not iso_list:
        empty_i = np.array([], dtype="int32")
        empty_c = np.array([], dtype="int64")
        return iso_list, empty_i, empty_c

    iso_to_idx = {iso: i for i, iso in enumerate(iso_list)}

    max_gid = max(iso_lookup.keys()) + 1
    gid_to_iso_idx = np.full(max_gid, -1, dtype="int32")
    for gid, iso in iso_lookup.items():
        if 0 <= gid < max_gid:
            idx = iso_to_idx.get(iso, -1)
            if idx >= 0:
                gid_to_iso_idx[gid] = idx

    flat_geo = geo_ids.ravel()
    in_range = (flat_geo >= 0) & (flat_geo < max_gid)
    candidate_idx = np.where(in_range)[0]
    iso_idx_mapped = gid_to_iso_idx[flat_geo[candidate_idx]]

    has_iso = iso_idx_mapped >= 0
    return iso_list, iso_idx_mapped[has_iso].astype("int32"), candidate_idx[has_iso]


def scatter_country_values(
    values_by_iso: dict[str, float],
    iso_list: list[str],
    iso_idx: np.ndarray,
    cell_idx: np.ndarray,
    shape: tuple[int, int],
    default: float = 1.0,
) -> np.ndarray:
    """Scatter one value per ISO country onto an (H, W) grid.

    Cells without a geogunit, or whose country is missing from `values_by_iso`, get
    `default`. `iso_list`/`iso_idx`/`cell_idx` come from `_build_iso_index`.
    """
    values = np.array([values_by_iso.get(iso, default) for iso in iso_list], dtype="float64")
    grid = np.full(shape, default, dtype="float64")
    grid_flat = grid.ravel()
    if len(iso_list) > 0:
        grid_flat[cell_idx] = values[iso_idx]
    return grid_flat.reshape(shape)


# Retreat's country shares are summed with country_sums chunk by chunk, then divided once:
# addition is associative, so the result does not depend on how chunks are batched.

def country_sums(
    per_cell_amount: np.ndarray,
    capacity: np.ndarray,
    geo_ids: np.ndarray,
    iso_lookup: dict[int, str],
    iso_index: tuple[list[str], np.ndarray, np.ndarray] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Return per-ISO sums ``(amount_by_iso, capacity_by_iso)`` for ISOs in `geo_ids`.

    `iso_index` is an optional precomputed `_build_iso_index` result.
    """
    iso_list, iso_idx, cell_idx = (
        iso_index if iso_index is not None else _build_iso_index(geo_ids, iso_lookup)
    )
    if not iso_list:
        return {}, {}

    amt = per_cell_amount.ravel()[cell_idx]
    cap = capacity.ravel()[cell_idx]
    total_amt = np.bincount(iso_idx, weights=amt, minlength=len(iso_list))
    total_cap = np.bincount(iso_idx, weights=cap, minlength=len(iso_list))
    return (
        {iso: float(total_amt[i]) for i, iso in enumerate(iso_list)},
        {iso: float(total_cap[i]) for i, iso in enumerate(iso_list)},
    )


def protect_exposure(defended: np.ndarray, population: np.ndarray) -> np.ndarray:
    """Return the people per cell an event exposes behind a defence (baseline and protect).

    `defended`: share of the cell's land pixels deeper than max(threshold, design depth), where
    the event beats the defence; the defence holds everywhere else.
    """
    return defended * population


def retreat_amount_and_capacity(
    population: np.ndarray, floodplain: np.ndarray, land_pixels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per cell the people retreat moves (design floodplain) and the safe land pixels taking them.

    `floodplain`: share of the cell's land pixels deeper than the threshold in the design run.
    A country's share (people per safe pixel) is the sum of the first over the sum of the second.
    """
    return population * floodplain, land_pixels * (1.0 - floodplain)


def relocated_exposure(
    outside: np.ndarray, population: np.ndarray, land_pixels: np.ndarray, share: np.ndarray,
) -> np.ndarray:
    """Return the people per cell an event exposes after retreat, at 2020 population.

    The design floodplain is emptied; its people settle on the country's safe land pixels,
    `share` per pixel, next to each cell's own people there. The event exposes the safe pixels it
    floods: `outside`, a share of the cell's land pixels.
    """
    return outside * (population + share * land_pixels)


def avoid_exposure(
    defended_existing: np.ndarray, outside: np.ndarray, population: np.ndarray, land_pixels: np.ndarray,
    share: np.ndarray, growth: "float | np.ndarray",
) -> np.ndarray:
    """Return the people per cell an event exposes under avoid (or protect + avoid) at growth factor `growth`.

    The present population, scaled by min(1, growth), keeps its defence: `defended_existing` is
    the 2020 one for avoid and the design one for protect + avoid. Growth beyond 1 settles only on
    safe land pixels, in place and moved out of the design floodplain (`relocated_exposure`).
    """
    g = np.asarray(growth, dtype="float64")
    return (np.minimum(g, 1.0) * population * defended_existing
            + np.maximum(0.0, g - 1.0) * relocated_exposure(outside, population, land_pixels, share))


def compute_country_eai(
    exposure_per_rp_slr: dict[tuple[int, str], np.ndarray],
    return_periods: list[int],
    slr_scenarios: list[str],
    geo_ids: np.ndarray,
    iso_lookup: dict[int, str],
    iso_index: tuple[list[str], np.ndarray, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Aggregate exposure grids to per-country EAI (index ISO, columns SLR scenario).

    A missing (RP, SLR) key counts as zero exposure.
    """
    iso_list, iso_idx, cell_idx = (
        iso_index if iso_index is not None else _build_iso_index(geo_ids, iso_lookup)
    )
    wanted = {(rp, slr) for rp in return_periods for slr in slr_scenarios}
    weights = {
        key: grid.ravel()[cell_idx] for key, grid in exposure_per_rp_slr.items() if key in wanted
    }
    return compute_country_eai_from_cells(weights, return_periods, slr_scenarios, iso_list, iso_idx)


def compute_country_eai_from_cells(
    weights_per_rp_slr: dict[tuple[int, str], np.ndarray],
    return_periods: list[int],
    slr_scenarios: list[str],
    iso_list: list[str],
    iso_idx: np.ndarray,
) -> pd.DataFrame:
    """Compute `compute_country_eai` from exposure already gathered per cell.

    Each array is parallel to `iso_idx` (exact zeros may be dropped). Bit-identical
    to `compute_country_eai`: np.bincount sums in cell order, and zeros never change
    a sum. A missing key counts as zero exposure.
    """
    sorted_rps = sorted(return_periods)
    n_iso = len(iso_list)
    zeros = np.zeros(len(iso_idx), dtype="float64")

    rows: dict[str, dict[str, float]] = {}
    for slr in slr_scenarios:
        country_rp = np.zeros((n_iso, len(sorted_rps)), dtype="float64")
        for rp_i, rp in enumerate(sorted_rps):
            weights = weights_per_rp_slr.get((rp, slr), zeros)
            country_rp[:, rp_i] = np.bincount(iso_idx, weights=weights, minlength=n_iso)

        eai_arr = _trapezoid_eai(country_rp, sorted_rps)
        for i, iso in enumerate(iso_list):
            rows.setdefault(iso, {})[slr] = float(eai_arr[i])

    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


def compute_class_eai_from_cells(
    weights_per_rp_slr: dict[tuple[int, str], np.ndarray],
    return_periods: list[int],
    slr_scenarios: list[str],
    iso_list: list[str],
    iso_idx: np.ndarray,
    land_motion: np.ndarray,
) -> pd.DataFrame:
    """Compute `compute_country_eai_from_cells` per country and land-motion class (index ISO, rate, band).

    `land_motion` (cells x 2, parallel to `iso_idx`): binned median rate and likely-range half-width
    (`land_motion.binned_land_motion_mm_per_yr`).
    """
    from land_motion import LAND_MOTION_BAND_COLUMN, LAND_MOTION_COLUMN

    keys = np.column_stack([np.asarray(iso_idx, "float64"), np.asarray(land_motion, "float64").reshape(-1, 2)])
    groups, group_idx = np.unique(keys, axis=0, return_inverse=True)
    labels = [(iso_list[int(i)], float(rate), float(band)) for i, rate, band in groups]
    eai = compute_country_eai_from_cells(weights_per_rp_slr, return_periods, slr_scenarios, labels,
                                         np.asarray(group_idx).ravel())
    eai = eai.reindex(index=labels, columns=slr_scenarios, fill_value=0.0)
    eai.index = pd.MultiIndex.from_tuples(labels, names=["ISO", LAND_MOTION_COLUMN, LAND_MOTION_BAND_COLUMN])
    return eai


def compute_country_static_exposure(
    exposure_per_rp_slr: dict[tuple[int, str], np.ndarray],
    slr_scenarios: list[str],
    geo_ids: np.ndarray,
    iso_lookup: dict[int, str],
    iso_index: tuple[list[str], np.ndarray, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Aggregate the static flood's exposure grids per country (index ISO, columns SLR scenario)."""
    iso_list, iso_idx, cell_idx = (
        iso_index if iso_index is not None else _build_iso_index(geo_ids, iso_lookup)
    )
    weights = {key: grid.ravel()[cell_idx] for key, grid in exposure_per_rp_slr.items()
               if key[0] == STATIC_RETURN_PERIOD}
    return compute_country_static_exposure_from_cells(weights, slr_scenarios, iso_list, iso_idx)


def compute_country_static_exposure_from_cells(
    weights_per_rp_slr: dict[tuple[int, str], np.ndarray],
    slr_scenarios: list[str],
    iso_list: list[str],
    iso_idx: np.ndarray,
) -> pd.DataFrame:
    """Compute `compute_country_static_exposure` from exposure already gathered per cell.

    Arrays as `compute_country_eai_from_cells`; a missing key counts as zero exposure.
    """
    zeros = np.zeros(len(iso_idx), dtype="float64")
    return pd.DataFrame(
        {slr: np.bincount(iso_idx, weights=weights_per_rp_slr.get((STATIC_RETURN_PERIOD, slr), zeros),
                          minlength=len(iso_list)) for slr in slr_scenarios},
        index=pd.Index(iso_list, dtype=object),
    )


def interpolate_eai_linear(
    eai_df: pd.DataFrame,
    slr_mm_values: list[float],
    target_slr_mm: np.ndarray,
) -> pd.DataFrame:
    """Linearly interpolate per-ISO EAI from simulated SLR levels to `target_slr_mm`.

    Assumes EAI varies linearly between modelled SLR steps. `eai_df` columns must
    match the strictly increasing `slr_mm_values` (mm) 1:1. Output columns
    ``SLR_{mm}`` (rounded), clipped to >= 0; ValueError on mismatched inputs.
    """
    x = np.asarray(slr_mm_values, dtype=float)
    if x.size < 2 or not np.all(np.diff(x) > 0):
        raise ValueError("slr_mm_values must have >= 2 strictly increasing values.")
    if eai_df.shape[1] != x.size:
        raise ValueError(
            f"eai_df has {eai_df.shape[1]} columns {list(eai_df.columns)} but "
            f"slr_mm_values has {x.size} entries {slr_mm_values} — they must "
            "correspond 1:1 in the same order."
        )

    cols = [f"SLR_{int(round(mm))}" for mm in target_slr_mm]
    rows: dict = {}
    for iso, row in eai_df.iterrows():
        y = row.to_numpy(dtype=float)
        rows[iso] = np.clip(np.interp(target_slr_mm, x, y), 0.0, None)
    return pd.DataFrame.from_dict(rows, orient="index", columns=cols)


def resolve_ssp_scenario_eai(
    eai_by_class: pd.DataFrame,
    slr_mm_values: list[float],
    growth_df: "pd.DataFrame",
    ssps: list[str],
    years: list[int],
    slr_traj: "pd.DataFrame",
    isos: list[str],
    bound: int = 0,
    median_traj: "pd.DataFrame | None" = None,
) -> pd.DataFrame:
    """Resolve per-country EAI at each (SSP, year) as ``EAI_{SSP}_{year}`` columns, one row per `isos`.

    `slr_traj` (global-mean SLR in mm, indexed by year) gives the year's level; each land-motion class
    of `eai_by_class` (index ISO, class; columns the modelled levels) is read at its shifted level
    (`land_motion.eai_at_shifted_levels`), summed per country and scaled by its growth factor. SSPs
    missing from `slr_traj` are skipped; a country without classes has EAI 0. bound -1 / +1: `slr_traj`
    holds the p17 / p83 trajectories and `median_traj` the p50; each class stands at its likely-range
    bound (`land_motion.shifted_levels_mm`).
    """
    from land_motion import eai_at_shifted_levels
    from population_growth import interpolate_growth_factor

    x = np.asarray(slr_mm_values, dtype=float)
    if x.size < 2 or not np.all(np.diff(x) > 0):
        raise ValueError("slr_mm_values must have >= 2 strictly increasing values.")
    if eai_by_class.shape[1] != x.size:
        raise ValueError(
            f"eai_by_class has {eai_by_class.shape[1]} columns but slr_mm_values has "
            f"{x.size} entries — they must correspond 1:1 in the same order."
        )

    isos = list(isos)
    traj_years = slr_traj.index.to_numpy(dtype=float)
    columns: dict[str, pd.Series] = {}
    for ssp in ssps:
        if ssp not in slr_traj.columns:
            continue
        traj_mm = slr_traj[ssp].to_numpy(dtype=float)
        median_mm = None if median_traj is None else median_traj[ssp].to_numpy(dtype=float)
        for yr in years:
            slr_at_yr = float(np.interp(float(yr), traj_years, traj_mm))
            median_at_yr = None if median_mm is None else float(np.interp(float(yr), traj_years, median_mm))
            eai = eai_at_shifted_levels(eai_by_class, slr_mm_values, slr_at_yr, yr, bound, median_at_yr)
            growth = np.array([interpolate_growth_factor(growth_df, ssp, iso, yr, default=1.0) for iso in isos])
            columns[f"EAI_{ssp}_{yr}"] = eai.reindex(isos, fill_value=0.0).to_numpy() * growth
    return pd.DataFrame(columns, index=pd.Index(isos, name="ISO"))


def apply_growth_rates_to_eai(
    eai_df: pd.DataFrame,
    growth_rates: np.ndarray,
) -> pd.DataFrame:
    """Scale EAI by scenario-neutral growth rates (``EAI_{SLR}_g{pct}``); the index is kept.

    `growth_rates` are fractions (-0.5 = -50%); pct = round(g * 100). Valid only for
    baseline/protect/retreat, which are linear in uniform population scaling;
    avoid is not and must be recomputed.
    """
    pct_labels = [int(round(g * 100)) for g in growth_rates]
    out = pd.DataFrame(
        {f"EAI_{slr}_g{pct}": eai_df[slr].to_numpy(dtype=float) * (1.0 + float(g))
         for slr in eai_df.columns for pct, g in zip(pct_labels, growth_rates)},
        index=eai_df.index,
    )
    if out.index.nlevels == 1 and out.index.name is None:
        out.index.name = "ISO"
    return out
