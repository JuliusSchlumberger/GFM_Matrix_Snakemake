"""Compute baseline/protect/retreat/avoid/protect+avoid flood exposure globally.

Streams per-chunk flood-fraction, population and geogunit rasters one chunk at a
time (no global mosaic) at ~1 km population-grid resolution. The EAI integrates from the
static (permanent) flood at p = 1, whose exposure is also written on its own
(exposure_<label>_static.csv: people per country and SLR scenario). The SLR levels leave
vertical land motion out: the SSP files (*_ssp.csv) and the pathway matrices
(*_growth_matrix_land_motion.csv, per country and land-motion class) read each place at its
level shifted by AR6 land motion (src/land_motion.py).

Usage:
    python compute_exposure_analysis.py \\
        [--config snakemake_workflow/config/config.yml] \\
        --out-dir <merged_results>/exposure
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.neighbors import BallTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    _chunk_is_populated, _is_placeholder, _read_band, _read_band_and_transform, discover_chunk_ids,
)
from boundaries import static_level_inputs, static_station_levels  # noqa: E402
from config_utils import load_config, load_data_catalog, merged_waterlevel_names, retry_transient_io  # noqa: E402
from land_motion import (  # noqa: E402
    LAND_MOTION_BAND_COLUMN, LAND_MOTION_COLUMN, LIKELY_RANGE, ar6_component_path, ar6_land_motion_rate_mm_per_yr,
    binned_land_motion_mm_per_yr,
    eai_at_shifted_levels, land_motion_matrix_name,
)
from output_paths import static_flood_fraction  # noqa: E402
from population_growth import load_ssp_growth_factors, interpolate_growth_factor, isos_without_growth_factor  # noqa: E402
from process_pool import available_cpus  # noqa: E402
from validation import load_iso_lookup  # noqa: E402
from analysis_figures import load_slr_trajectories  # noqa: E402
from exposure_analysis import (                                 # noqa: E402
    build_adapt_protection_fraction,
    design_return_period_grid,
    protect_exposure_grid,
    water_level_exceedance,
    compute_retreat,
    compute_avoid,
    STATIC_RETURN_PERIOD,
    compute_class_eai_from_cells,
    compute_country_eai,
    compute_country_eai_from_cells,
    compute_country_static_exposure,
    compute_country_static_exposure_from_cells,
    eai_return_periods,
    interpolate_eai_linear,
    resolve_ssp_scenario_eai,
    apply_growth_rates_to_eai,
    country_sums,
    apply_country_shares,
    scatter_country_values,
    _build_iso_index,
    _safe,
)


# label -> existing population keeps BASELINE protection (True: avoid, equals
# baseline at growth <= 0) or gets the design protection (False: protect + avoid,
# equals protect at growth <= 0).
AVOID_VARIANTS: dict[str, bool] = {"avoid": True, "protect_avoid": False}

# Task kinds with growth-free files (File 1 and the static file).
BASE_KINDS = ("baseline", "protect", "retreat")


def static_result_key(task_key: str) -> str:
    """Return the pass-2 result key of a task's static-flood exposure."""
    return f"{task_key}:static"


def land_motion_result_key(task_key: str) -> str:
    """Return the pass-2 result key of a task's EAI per country and land-motion class."""
    return f"{task_key}:land_motion"


def _slr_mm(slr_name: str) -> int:
    return int(slr_name.split("_")[1])


def _empty_by_class(slr_scenarios: list[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=slr_scenarios, dtype="float64",
                        index=pd.MultiIndex.from_tuples([], names=["ISO", LAND_MOTION_COLUMN, LAND_MOTION_BAND_COLUMN]))


def _write_land_motion_matrix(matrix: pd.DataFrame, path: Path) -> None:
    # Rows (ISO, class) without exposure carry nothing and depend on which cells a run visits.
    matrix = matrix.loc[(matrix != 0.0).any(axis=1)].sort_index()
    matrix.to_csv(path)
    print(f"  Written: {path.name}")


# Chunks (~600x600 px GeoTIFFs) are read one at a time, never mosaicked: a
# global (RP, SLR) grid is ~750M px (~6 GB float64), 100 of them would need
# hundreds of GB; streaming keeps peak memory at one chunk (~1-2 MB).

@dataclass
class ChunkData:
    """Hold one chunk's nodata-cleaned rasters plus its country-index arrays.

    pop: people per cell (nodata -> 0.0); geo: geogunit id (nodata -> -1);
    ff: flood fraction 0-1 per (return_period, slr_scenario), STATIC_RETURN_PERIOD the static
    flood, zero-byte placeholders omitted; iso_index: `(iso_list, iso_idx, cell_idx)` from _build_iso_index.
    station_idx / design_rp: nearest COAST-RP station and design RP per cell, set only
    under the water-level protection rule. land_motion: the nearest station's binned land motion and
    likely-range half-width (`LandMotion`) per flooded cell, (H, W, 2), 0 elsewhere.
    """

    pop: np.ndarray
    geo: np.ndarray
    ff: dict[tuple[int, str], np.ndarray]
    iso_index: tuple[list[str], np.ndarray, np.ndarray]
    station_idx: "np.ndarray | None" = None
    design_rp: "np.ndarray | None" = None
    land_motion: "np.ndarray | None" = None
    exceed_cache: dict = field(default_factory=dict)


@dataclass
class LandMotion:
    """Hold each COAST-RP station's land motion in global-mean SLR units (mm/yr, + = sinking).

    AR6 land motion / climate fingerprint, binned to land_motion.class_width_mm_per_yr
    (`land_motion.binned_land_motion_mm_per_yr`): a sinking place stands at a higher level.
    station_band_mm_per_yr: half-width of AR6's likely range of it, binned the same way.
    """

    station_lonlat: np.ndarray
    station_mm_per_yr: np.ndarray
    station_band_mm_per_yr: np.ndarray


def load_land_motion(cfg: dict, catalog, return_periods: list[int], slr_scenarios: list[str]) -> LandMotion:
    """Read the stations' climate fingerprint and AR6 land motion into their binned land motion.

    The fingerprint (m per m of global-mean SLR) is the difference of a station's water levels at the
    highest level and SLR_0 per metre; the land motion is AR6's (`land_motion` config, the
    boundary_conditions' projection and confidence).
    """
    bc, lm_cfg = cfg["boundary_conditions"], cfg["land_motion"]
    top = max(slr_scenarios, key=_slr_mm)
    if "SLR_0" not in slr_scenarios or _slr_mm(top) <= 0:
        raise ValueError(f"land motion needs SLR_0 and a positive level among {slr_scenarios}")
    levels, lonlat = {}, None
    for slr in ("SLR_0", top):
        fmt = {"return_period": f"RP{return_periods[0]}", "waterlevel_name": slr}
        path = Path(bc["waterlevel_nc_dir"]) / bc["nc_filename_template"].format(**fmt)
        with retry_transient_io(xr.open_dataset, path) as ds:
            levels[slr] = ds[bc["nc_variable_template"].format(**fmt)].values.astype("float64")
            lonlat = np.column_stack([ds["station_x_coordinate"].values, ds["station_y_coordinate"].values])
    fingerprint = (levels[top] - levels["SLR_0"]) / (_slr_mm(top) / 1000.0)
    vlm_path = ar6_component_path(catalog.get_source("ipcc_ar6_slr_projections").path, bc["confidence_level"],
                                  bc["slr_projection"], "verticallandmotion")
    width = float(lm_cfg["class_width_mm_per_yr"])
    rate = ar6_land_motion_rate_mm_per_yr(vlm_path, lonlat, 0.5)
    low, high = (ar6_land_motion_rate_mm_per_yr(vlm_path, lonlat, q) for q in LIKELY_RANGE)
    if (high < low).any():
        raise ValueError(f"{vlm_path}: land-motion quantile {LIKELY_RANGE[1]} below {LIKELY_RANGE[0]}")
    return LandMotion(station_lonlat=lonlat, station_mm_per_yr=binned_land_motion_mm_per_yr(rate, fingerprint, width),
                      station_band_mm_per_yr=binned_land_motion_mm_per_yr((high - low) / 2, np.abs(fingerprint), width))


@dataclass
class WaterLevelProtection:
    """Hold COAST-RP station water levels for the water-level protection rule.

    levels: (RP, SLR) -> total water level per station (m; storm tide + MDT + 2020 offset + SLR);
    (STATIC_RETURN_PERIOD, SLR) -> the static level (MDT + 2020 offset + SLR fingerprint).
    station_lonlat: (n, 2) in degrees. minimum_rp: lowest design return period.
    rp_applied: geogunit id -> FLOPROS-snapped design RP.
    """

    levels: dict[tuple[int, str], np.ndarray]
    station_lonlat: np.ndarray
    minimum_rp: int
    rp_applied: dict[int, int]


def load_water_level_protection(
    bc: dict, return_periods: list[int], slr_scenarios: list[str], rp_applied: dict[int, int], minimum_rp: int,
    static_inputs: dict,
) -> WaterLevelProtection:
    """Read the per-(RP, SLR) station water-level NetCDFs written by prepare_boundary_conditions.

    `static_inputs` (`boundaries.static_level_inputs`) give each SLR scenario's static level, the
    static flood's event level; its fingerprint is read at the first return period.
    """
    levels: dict[tuple[int, str], np.ndarray] = {}
    lonlat = None
    for rp in return_periods:
        for slr in slr_scenarios:
            fmt = {"return_period": f"RP{rp}", "waterlevel_name": slr}
            path = Path(bc["waterlevel_nc_dir"]) / bc["nc_filename_template"].format(**fmt)
            with retry_transient_io(xr.open_dataset, path) as ds:
                levels[(rp, slr)] = ds[bc["nc_variable_template"].format(**fmt)].values.astype("float64")
                if lonlat is None:
                    lonlat = np.column_stack([ds["station_x_coordinate"].values, ds["station_y_coordinate"].values])
    for slr in slr_scenarios:
        static_lonlat, static_level = static_station_levels(**static_inputs, return_period=f"RP{return_periods[0]}",
                                                            waterlevel_name=slr)
        if not np.allclose(static_lonlat, lonlat):
            raise ValueError("load_water_level_protection: static-level stations differ from the event levels'")
        levels[(STATIC_RETURN_PERIOD, slr)] = static_level.astype("float64")
    return WaterLevelProtection(levels=levels, station_lonlat=lonlat, minimum_rp=minimum_rp, rp_applied=rp_applied)


def _nearest_station_idx(transform, shape: tuple[int, int], station_lonlat: np.ndarray, cells: np.ndarray) -> np.ndarray:
    # Haversine on (lat, lon) radians; only `cells` (flat indices) are queried, the rest stay 0.
    rows, cols = np.unravel_index(cells, shape)
    lon = transform.c + (cols + 0.5) * transform.a
    lat = transform.f + (rows + 0.5) * transform.e
    idx = np.zeros(shape[0] * shape[1], dtype="int64")
    if cells.size:
        tree = BallTree(np.radians(station_lonlat[:, ::-1]), metric="haversine")
        idx[cells] = tree.query(np.radians(np.column_stack([lat, lon])), k=1, return_distance=False)[:, 0]
    return idx.reshape(shape)


def _exceedance(c: ChunkData, wlp: "WaterLevelProtection | None", design_slr: "str | None") -> "dict | None":
    # (RP, SLR) -> cells whose event level exceeds the design level; None under the flood-fraction rule.
    if wlp is None or design_slr is None:
        return None
    if design_slr not in c.exceed_cache:
        c.exceed_cache[design_slr] = water_level_exceedance(
            wlp.levels, c.station_idx, c.design_rp, design_slr, list(c.ff),
        )
    return c.exceed_cache[design_slr]


def _load_chunk(
    cid: str,
    chunks_dir: Path,
    flood_frac_dir: Path,
    return_periods: list[int],
    slr_scenarios: list[str],
    iso_lookup: dict[int, str],
    wlp: "WaterLevelProtection | None" = None,
    land_motion: "LandMotion | None" = None,
) -> ChunkData:
    pop, transform = _read_band_and_transform(chunks_dir / f"exposure_population_grid_{cid}.tif", "float64", 0.0)
    pop[~np.isfinite(pop)] = 0.0

    geo = _read_band(chunks_dir / f"exposure_geogunit_grid_{cid}.tif", "int32", -1)
    geo[geo < 0] = -1

    ff: dict[tuple[int, str], np.ndarray] = {}
    for rp in return_periods:
        for slr in slr_scenarios:
            p = flood_frac_dir / f"flood_fraction_{cid}_RP{rp}_{slr}.tif"
            if not _is_placeholder(p):
                ff[(rp, slr)] = _safe(_read_band(p, "float64", -1.0))
    for slr in slr_scenarios:
        p = flood_frac_dir / static_flood_fraction(".", cid, slr).name
        if not _is_placeholder(p):
            ff[(STATIC_RETURN_PERIOD, slr)] = _safe(_read_band(p, "float64", -1.0))

    chunk = ChunkData(pop=pop, geo=geo, ff=ff, iso_index=_build_iso_index(geo, iso_lookup))
    if wlp is not None or land_motion is not None:
        # Both hold the same stations (the water-level NetCDFs, checked in load_analysis_context).
        stations = wlp.station_lonlat if wlp is not None else land_motion.station_lonlat
        any_wet = np.zeros(pop.shape, dtype=bool)
        for grid in ff.values():
            any_wet |= grid > 0
        station_idx = _nearest_station_idx(transform, pop.shape, stations, np.flatnonzero(any_wet))
        if wlp is not None:
            chunk.station_idx = station_idx
            chunk.design_rp = design_return_period_grid(geo, wlp.rp_applied, wlp.minimum_rp)
        if land_motion is not None:
            per_station = np.column_stack([land_motion.station_mm_per_yr, land_motion.station_band_mm_per_yr])
            chunk.land_motion = np.where(any_wet[..., None], per_station[station_idx], 0.0)
    return chunk


def pass1_shares(
    chunk_ids: list[str],
    chunks_dir: Path,
    flood_frac_dir: Path,
    return_periods: list[int],
    slr_scenarios: list[str],
    slr_int: str,
    rp_applied: dict[int, int],
    iso_lookup: dict[int, str],
) -> dict[str, float]:
    """Compute retreat's per-country share `Σ(apf·population) / Σ(1-apf)`.

    Also reused by every avoid task at this intensity, since growth is a
    per-country scalar: `avoiding_sum[iso] = retreating_sum[iso] * max(0, g-1)`.
    rp_applied: geogunit id -> FLOPROS-snapped return period (years).
    Countries with zero capacity are omitted.
    """
    amt_total: dict[str, float] = {}
    cap_total: dict[str, float] = {}
    for cid in chunk_ids:
        c = _load_chunk(cid, chunks_dir, flood_frac_dir, return_periods, slr_scenarios, iso_lookup)
        apf = build_adapt_protection_fraction(c.ff, return_periods, slr_int, rp_applied, c.geo)
        retreating = apf * c.pop
        cap = np.maximum(0.0, 1.0 - apf)
        amt, cap_d = country_sums(retreating, cap, c.geo, iso_lookup, c.iso_index)
        for iso, v in amt.items():
            amt_total[iso] = amt_total.get(iso, 0.0) + v
        for iso, v in cap_d.items():
            cap_total[iso] = cap_total.get(iso, 0.0) + v
    return {iso: amt_total[iso] / cap_total[iso] for iso in cap_total if cap_total[iso] > 0.0}


def _stream_eai(
    chunk_ids: list[str],
    chunks_dir: Path,
    flood_frac_dir: Path,
    return_periods: list[int],
    slr_scenarios: list[str],
    iso_lookup: dict[int, str],
    exposure_fn,
    wlp: "WaterLevelProtection | None" = None,
    land_motion: "LandMotion | None" = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Per-country EAI, static-flood exposure and EAI per country and land-motion class. Exact:
    # _trapezoid_eai has fixed weights, so Σ_chunks trapezoid == trapezoid(Σ_chunks).
    total, static = pd.DataFrame(), pd.DataFrame()
    by_class = _empty_by_class(slr_scenarios)
    rps = eai_return_periods(return_periods)
    for cid in chunk_ids:
        c = _load_chunk(cid, chunks_dir, flood_frac_dir, return_periods, slr_scenarios, iso_lookup, wlp, land_motion)
        grids = {key: exposure_fn(c, key, ff) for key, ff in c.ff.items()}
        chunk_eai = compute_country_eai(grids, rps, slr_scenarios, c.geo, iso_lookup, iso_index=c.iso_index)
        total = total.add(chunk_eai, fill_value=0.0)
        static = static.add(compute_country_static_exposure(grids, slr_scenarios, c.geo, iso_lookup, c.iso_index),
                            fill_value=0.0)
        if c.land_motion is not None:
            iso_list, iso_idx, cell_idx = c.iso_index
            weights = {key: grid.ravel()[cell_idx] for key, grid in grids.items()}
            by_class = by_class.add(compute_class_eai_from_cells(
                weights, rps, slr_scenarios, iso_list, iso_idx, c.land_motion.reshape(-1, 2)[cell_idx]),
                fill_value=0.0)
    return total, static, by_class


def _scenario_done(label: str, out_dir: Path, expect_ssp: bool) -> bool:
    required = [out_dir / f"exposure_{label}_base.csv", out_dir / f"exposure_{label}_static.csv",
                out_dir / f"exposure_{label}_growth_matrix.csv", out_dir / land_motion_matrix_name(label)]
    if expect_ssp:
        required.append(out_dir / f"exposure_{label}_ssp.csv")
    return all(p.exists() for p in required)


def _avoid_done(variant: str, slr_int: str, out_dir: Path, expect_ssp: bool) -> bool:
    required = [out_dir / f"exposure_{variant}_{slr_int}_growth_matrix.csv",
                out_dir / land_motion_matrix_name(f"{variant}_{slr_int}")]
    if expect_ssp:
        required.append(out_dir / f"exposure_{variant}_{slr_int}_ssp.csv")
    return all(p.exists() for p in required)


def _write_base_scenario_files(
    label: str, eai: pd.DataFrame, static: pd.DataFrame, by_class: pd.DataFrame, out_dir: Path,
    slr_mm_sorted: list[float], slr_interp_mm: np.ndarray, growth_rates: np.ndarray,
    growth_df, ssps: list[str], output_years: list[int], slr_traj,
) -> None:
    """Write File 1 (base), File 2 (growth matrix), File 3 (ssp), the static file and the land-motion matrix.

    File 1: per-country EAI at each modelled SLR, 2020 population, no growth.
    Static file: per-country exposure of the static (permanent) flood at each modelled SLR.
    File 2: File 1 linearly interpolated onto visualization.slr_interp, scaled by
    the uniform visualization.growth_rates axis (exact: exposure is linear in a
    uniform population scaling); no land motion. Land-motion matrix: `by_class` (File 1 per
    country and land-motion class) on the same growth axis, at the modelled levels. File 3: each
    class read at its shifted level for each SSP's p50 SLR at each year, scaled by that country's
    SSP/year growth factor.
    Baseline is protect with its design threshold at protection.baseline_waterlevel_name.
    """
    eai.to_csv(out_dir / f"exposure_{label}_base.csv")
    print(f"  Written: exposure_{label}_base.csv")
    static.rename_axis("ISO").to_csv(out_dir / f"exposure_{label}_static.csv")
    print(f"  Written: exposure_{label}_static.csv")

    dense = interpolate_eai_linear(eai, slr_mm_sorted, slr_interp_mm)
    apply_growth_rates_to_eai(dense, growth_rates).to_csv(
        out_dir / f"exposure_{label}_growth_matrix.csv"
    )
    print(f"  Written: exposure_{label}_growth_matrix.csv")
    _write_land_motion_matrix(apply_growth_rates_to_eai(by_class, growth_rates), out_dir / land_motion_matrix_name(label))

    if growth_df is not None and slr_traj is not None:
        resolve_ssp_scenario_eai(
            by_class, slr_mm_sorted, growth_df, ssps, output_years, slr_traj, list(eai.index),
        ).to_csv(out_dir / f"exposure_{label}_ssp.csv")
        print(f"  Written: exposure_{label}_ssp.csv")
    else:
        print(f"  Skipping exposure_{label}_ssp.csv: no SSP growth factors or SLR trajectory available.")


# Avoid has no growth-free File 1 (redirected growth is growth-dependent), so
# each (variant, slr_int, SSP, year) / (variant, slr_int, growth) is recomputed
# in a worker process; workers receive only paths + small dicts.

_AVOID_CTX: dict = {}


def _init_avoid_worker(
    chunk_ids: list[str],
    chunks_dir: Path,
    flood_frac_dir: Path,
    iso_lookup: dict[int, str],
    rp_applied: dict[int, int],
    return_periods: list[int],
    slr_scenarios: list[str],
    growth_df: "pd.DataFrame | None",
    slr_mm_sorted: list[float],
    slr_interp_mm: np.ndarray,
    slr_traj: "pd.DataFrame | None",
    slr_baseline: str = "SLR_0",
    wlp: "WaterLevelProtection | None" = None,
    land_motion: "LandMotion | None" = None,
) -> None:
    _AVOID_CTX.update(
        wlp=wlp,
        land_motion=land_motion,
        slr_baseline=slr_baseline,
        chunk_ids=chunk_ids,
        chunks_dir=chunks_dir,
        flood_frac_dir=flood_frac_dir,
        iso_lookup=iso_lookup,
        rp_applied=rp_applied,
        return_periods=return_periods,
        slr_scenarios=slr_scenarios,
        growth_df=growth_df,
        slr_mm_sorted=slr_mm_sorted,
        slr_interp_mm=slr_interp_mm,
        slr_traj=slr_traj,
    )


def _avoid_exposure_fn(
    chunk: ChunkData, ff: np.ndarray, apf: np.ndarray,
    growth_by_iso: dict[str, float], redirected_share: dict[str, float],
    existing_pf: "np.ndarray | None" = None,
    existing_exceeded: "np.ndarray | None" = None,
) -> np.ndarray:
    # existing_pf: baseline protection for avoid, None (= design apf) for protect + avoid.
    iso_list, iso_idx, cell_idx = chunk.iso_index
    g = scatter_country_values(growth_by_iso, iso_list, iso_idx, cell_idx, chunk.geo.shape, default=1.0)
    cap = np.maximum(0.0, 1.0 - apf)
    redirected = apply_country_shares(cap, redirected_share, chunk.geo, _AVOID_CTX["iso_lookup"], chunk.iso_index)
    return compute_avoid(ff, apf, chunk.pop, redirected, g, existing_prot_frac=existing_pf,
                         existing_exceeded=existing_exceeded)


def _avoid_apf_pair(c: ChunkData, variant: str, slr_int: str) -> tuple[np.ndarray, "np.ndarray | None"]:
    ctx = _AVOID_CTX
    apf = build_adapt_protection_fraction(c.ff, ctx["return_periods"], slr_int, ctx["rp_applied"], c.geo)
    if not AVOID_VARIANTS[variant]:
        return apf, None
    return apf, build_adapt_protection_fraction(c.ff, ctx["return_periods"], ctx["slr_baseline"], ctx["rp_applied"], c.geo)


def _avoid_existing_exceeded(c: ChunkData, key: tuple[int, str], variant: str, slr_int: str) -> "np.ndarray | None":
    # Existing population keeps baseline protection (avoid) or gets the design one (protect + avoid).
    existing = _AVOID_CTX["slr_baseline"] if AVOID_VARIANTS[variant] else slr_int
    exceeded = _exceedance(c, _AVOID_CTX["wlp"], existing)
    return None if exceeded is None else exceeded[key]


def _avoid_ssp_worker_task(
    variant: str, slr_int: str, share_retreat: dict[str, float], ssp: str, yr: int,
) -> tuple[str, str, str, int, pd.Series]:
    ctx = _AVOID_CTX
    growth_df = ctx["growth_df"]
    slr_traj = ctx["slr_traj"]

    iso_list = sorted(set(ctx["iso_lookup"].values()))
    growth_by_iso = {
        iso: (interpolate_growth_factor(growth_df, ssp, iso, yr, default=1.0)
              if growth_df is not None else 1.0)
        for iso in iso_list
    }
    share_avoid = {iso: share_retreat[iso] * max(0.0, growth_by_iso.get(iso, 1.0) - 1.0) for iso in share_retreat}

    def exposure_fn(c: ChunkData, key: tuple[int, str], ff: np.ndarray) -> np.ndarray:
        apf, existing_pf = _avoid_apf_pair(c, variant, slr_int)
        return _avoid_exposure_fn(c, ff, apf, growth_by_iso, share_avoid, existing_pf,
                                  _avoid_existing_exceeded(c, key, variant, slr_int))

    avoid_eai, _, by_class = _stream_eai(
        ctx["chunk_ids"], ctx["chunks_dir"], ctx["flood_frac_dir"],
        ctx["return_periods"], ctx["slr_scenarios"], ctx["iso_lookup"], exposure_fn, ctx["wlp"], ctx["land_motion"],
    )
    series = _avoid_eai_at_year(avoid_eai, by_class, ctx["slr_mm_sorted"], slr_traj, ssp, yr)
    return variant, slr_int, ssp, yr, series


def _avoid_eai_at_year(avoid_eai: pd.DataFrame, by_class: pd.DataFrame, slr_mm_sorted: list[float],
                       slr_traj: pd.DataFrame, ssp: str, yr: int) -> pd.Series:
    # Growth is already in the avoid exposure: each class at its shifted level, summed per country.
    slr_at_yr = float(np.interp(float(yr), slr_traj.index.to_numpy(dtype=float), slr_traj[ssp].to_numpy(dtype=float)))
    eai = eai_at_shifted_levels(by_class, slr_mm_sorted, slr_at_yr, yr)
    return eai.reindex(avoid_eai.index, fill_value=0.0).rename(f"EAI_{ssp}_{yr}")


def _avoid_growth_matrix_worker_task(
    variant: str, slr_int: str, share_retreat: dict[str, float], g_pct: int,
) -> tuple[str, str, int, pd.DataFrame, pd.DataFrame]:
    ctx = _AVOID_CTX
    growth_factor = 1.0 + g_pct / 100.0
    share_avoid = {iso: v * max(0.0, growth_factor - 1.0) for iso, v in share_retreat.items()}
    growth_by_iso_const = {iso: growth_factor for iso in ctx["iso_lookup"].values()}

    def exposure_fn(c: ChunkData, key: tuple[int, str], ff: np.ndarray) -> np.ndarray:
        apf, existing_pf = _avoid_apf_pair(c, variant, slr_int)
        return _avoid_exposure_fn(c, ff, apf, growth_by_iso_const, share_avoid, existing_pf,
                                  _avoid_existing_exceeded(c, key, variant, slr_int))

    avoid_eai, _, by_class = _stream_eai(
        ctx["chunk_ids"], ctx["chunks_dir"], ctx["flood_frac_dir"],
        ctx["return_periods"], ctx["slr_scenarios"], ctx["iso_lookup"], exposure_fn, ctx["wlp"], ctx["land_motion"],
    )
    dense = interpolate_eai_linear(avoid_eai, ctx["slr_mm_sorted"], ctx["slr_interp_mm"])
    dense.columns = [f"EAI_{c}_g{g_pct}" for c in dense.columns]
    return variant, slr_int, g_pct, dense, _growth_columns(by_class, g_pct)


def _growth_columns(eai: pd.DataFrame, g_pct: int) -> pd.DataFrame:
    # One growth rate's columns of a growth matrix: avoid is recomputed for each rate.
    return eai.rename(columns=lambda slr: f"EAI_{slr}_g{g_pct}")


# Chunk-partitioned HPC pipeline (scripts/run_exposure_pass1.py,
# reduce_exposure_shares.py, run_exposure_pass2.py, reduce_exposure_write.py).
# Chunks, not tasks, are partitioned across nodes and every task is evaluated
# per chunk read. Two passes are needed: retreat/avoid shares must be summed
# over ALL chunks before any chunk's EAI can be computed.

@dataclass
class AnalysisContext:
    """Hold config-derived setup shared by the HPC pass1/pass2/write steps.

    slr_mm_sorted: SLR in mm, parallel to slr_scenarios. growth_rates: fraction
    (e.g. -0.5 to 1.5). slr_traj: SSP median SLR trajectories. growth_df/slr_traj
    None -> File 3 skipped. rp_applied: geogunit id -> FLOPROS-snapped RP.
    """
    return_periods: list[int]
    slr_scenarios: list[str]
    slr_mm_sorted: list[float]
    slr_baseline: str
    slr_intensities: list[str]
    ssps: list[str]
    output_years: list[int]
    growth_rates: np.ndarray
    slr_interp_mm: np.ndarray
    growth_df: "pd.DataFrame | None"
    slr_traj: "pd.DataFrame | None"
    rp_applied: dict[int, int]
    iso_lookup: dict[int, str]
    chunks_dir: Path
    flood_frac_dir: Path
    land_motion: LandMotion
    water_level_protection: "WaterLevelProtection | None" = None


def load_analysis_context(cfg: dict) -> AnalysisContext:
    """Build the AnalysisContext from config (shared by main() and the HPC steps)."""
    bc = cfg["boundary_conditions"]
    adapt_cfg = cfg["adaptation"]
    pg_cfg = cfg["population_growth"]
    prot_cfg = cfg["protection"]
    viz = cfg["visualization"]

    return_periods = bc["return_periods"]
    slr_scenarios = merged_waterlevel_names(bc, adapt_cfg)
    slr_mm_sorted = [float(_slr_mm(s)) for s in slr_scenarios]
    slr_baseline = prot_cfg["baseline_waterlevel_name"]
    slr_intensities = adapt_cfg["slr_intensities"]
    default_rp = float(prot_cfg["default_rp"])
    sorted_rps = sorted(return_periods)

    ssps = pg_cfg["ssps"]
    output_years = [int(y) for y in pg_cfg["output_years"]]

    # Uniform (not per-country) growth axis, shared with the burning-ember y-axis.
    gr_cfg = viz["growth_rates"]
    growth_rates = np.arange(
        float(gr_cfg["min"]),
        float(gr_cfg["max"]) + float(gr_cfg["step"]) / 2,
        float(gr_cfg["step"]),
    )

    # EAI is assumed linear in SLR between modelled steps.
    si_cfg = viz["slr_interp"]
    slr_interp_mm = np.linspace(
        float(si_cfg["min_mm"]),
        float(si_cfg["max_mm"]),
        int(si_cfg["n_points"]),
    )

    traj_path = viz["slr_trajectories_csv"]
    slr_traj = None
    if traj_path and Path(traj_path).exists():
        traj_full = load_slr_trajectories(traj_path)
        p50_cols = {c: c.replace("_p50", "") for c in traj_full.columns if c.endswith("_p50")}
        slr_traj = traj_full[list(p50_cols)].rename(columns=p50_cols)
        no_trajectory = [s for s in ssps if s not in slr_traj.columns]
        if no_trajectory:
            raise ValueError(f"{traj_path} has no median trajectory for population_growth.ssps {no_trajectory}: "
                             "rerun preparation/extract_slr_trajectories.py with their AR6 files")

    catalog = load_data_catalog(cfg)
    flopros = catalog.get_dataframe("flopros_protection_standards")
    coastal_rp = flopros["Coastal"].fillna(flopros["Riverine"]).fillna(default_rp)

    def _snap_rp(flopros_rp: float) -> int:
        candidates = [r for r in sorted_rps if r >= flopros_rp]
        return int(min(candidates)) if candidates else int(max(sorted_rps))

    rp_applied = {int(gid): _snap_rp(float(rp)) for gid, rp in coastal_rp.items()}
    iso_lookup = load_iso_lookup(catalog, "flopros_protection_standards")

    xlsx_path = Path(catalog.get_source("ssp_population_growth_factors").path)
    growth_df = load_ssp_growth_factors(xlsx_path) if xlsx_path.exists() else None
    if growth_df is not None:
        no_growth = isos_without_growth_factor(growth_df, ssps, set(iso_lookup.values()))
        if no_growth:
            print(f"WARNING: {len(no_growth)} FLOPROS ISO(s) have no {'/'.join(ssps)} growth factor in "
                  f"{xlsx_path.name}; their population stays at 2020 in every SSP output: {' '.join(no_growth)}",
                  flush=True)

    if prot_cfg["rule"] == "water_level":
        wlp = load_water_level_protection(bc, return_periods, slr_scenarios, rp_applied, int(prot_cfg["minimum_rp"]),
                                          static_level_inputs(cfg))
    elif prot_cfg["rule"] == "flood_fraction":
        wlp = None
    else:
        raise ValueError(f"protection.rule must be flood_fraction or water_level, not {prot_cfg['rule']!r}")
    land_motion = load_land_motion(cfg, catalog, return_periods, slr_scenarios)
    if wlp is not None and not np.array_equal(wlp.station_lonlat, land_motion.station_lonlat):
        raise ValueError("load_analysis_context: the land-motion stations differ from the water-level protection's")

    merged_dir = Path(cfg["postprocessing"]["merged_outputs"])
    return AnalysisContext(
        return_periods=return_periods, slr_scenarios=slr_scenarios, slr_mm_sorted=slr_mm_sorted,
        slr_baseline=slr_baseline, slr_intensities=slr_intensities, ssps=ssps, output_years=output_years,
        growth_rates=growth_rates, slr_interp_mm=slr_interp_mm, growth_df=growth_df, slr_traj=slr_traj,
        rp_applied=rp_applied, iso_lookup=iso_lookup,
        chunks_dir=merged_dir / "chunks", flood_frac_dir=merged_dir / "chunks" / "flood_fraction",
        land_motion=land_motion, water_level_protection=wlp,
    )


@dataclass
class ExposureTask:
    """Describe one exposure-EAI task; fields not relevant to `kind` stay None.

    existing_intensity: slr_baseline for "avoid", None (= design_intensity) for
    "protect_avoid". g_pct: growth rate in percent.
    """
    key: str
    kind: str  # "baseline" | "protect" | "retreat" | "avoid_ssp" | "avoid_growth"
    design_intensity: str  # slr_baseline for "baseline"
    slr_int: str | None = None
    variant: str | None = None
    existing_intensity: str | None = None
    share_retreat: dict | None = None
    growth_by_iso: dict | None = None
    redirected_share: dict | None = None
    ssp: str | None = None
    year: int | None = None
    g_pct: int | None = None


def build_exposure_tasks(
    ctx: AnalysisContext, shares_by_intensity: dict[str, dict[str, float]],
) -> list[ExposureTask]:
    """Enumerate every baseline/protect/retreat/avoid_ssp/avoid_growth task.

    `shares_by_intensity` must be the FINAL, globally-reduced share; a partial
    batch sum silently gives wrong retreat/avoid EAI.
    """
    tasks: list[ExposureTask] = [
        ExposureTask(key="baseline", kind="baseline", design_intensity=ctx.slr_baseline),
    ]

    for slr_int in ctx.slr_intensities:
        tasks.append(ExposureTask(
            key=f"protect_{slr_int}", kind="protect", design_intensity=slr_int, slr_int=slr_int,
        ))

    for slr_int in ctx.slr_intensities:
        share_retreat = shares_by_intensity[slr_int]
        tasks.append(ExposureTask(
            key=f"retreat_{slr_int}", kind="retreat", design_intensity=slr_int, slr_int=slr_int,
            share_retreat=share_retreat,
        ))

    growth_pct_labels = [int(round(g * 100)) for g in ctx.growth_rates]

    for variant, keeps_baseline in AVOID_VARIANTS.items():
        existing_intensity = ctx.slr_baseline if keeps_baseline else None
        for slr_int in ctx.slr_intensities:
            share_retreat = shares_by_intensity[slr_int]

            if ctx.growth_df is not None and ctx.slr_traj is not None:
                # Thousands of geogunits but ~200 ISOs; first-occurrence order kept.
                unique_isos = list(dict.fromkeys(ctx.iso_lookup.values()))
                for ssp in ctx.ssps:
                    for yr in ctx.output_years:
                        growth_by_iso = {
                            iso: interpolate_growth_factor(ctx.growth_df, ssp, iso, yr, default=1.0)
                            for iso in unique_isos
                        }
                        redirected_share = {
                            iso: share_retreat[iso] * max(0.0, growth_by_iso.get(iso, 1.0) - 1.0)
                            for iso in share_retreat
                        }
                        tasks.append(ExposureTask(
                            key=f"{variant}_{slr_int}_ssp_{ssp}_{yr}", kind="avoid_ssp",
                            design_intensity=slr_int, slr_int=slr_int,
                            variant=variant, existing_intensity=existing_intensity,
                            growth_by_iso=growth_by_iso, redirected_share=redirected_share,
                            ssp=ssp, year=yr,
                        ))

            for g_pct in growth_pct_labels:
                growth_factor = 1.0 + g_pct / 100.0
                growth_by_iso = {iso: growth_factor for iso in ctx.iso_lookup.values()}
                redirected_share = {iso: v * max(0.0, growth_factor - 1.0) for iso, v in share_retreat.items()}
                tasks.append(ExposureTask(
                    key=f"{variant}_{slr_int}_growth_{g_pct}", kind="avoid_growth",
                    design_intensity=slr_int, slr_int=slr_int,
                    variant=variant, existing_intensity=existing_intensity,
                    growth_by_iso=growth_by_iso, redirected_share=redirected_share,
                    g_pct=g_pct,
                ))
    return tasks


def pass1_shares_all_intensities(
    chunk_ids: list[str],
    chunks_dir: Path,
    flood_frac_dir: Path,
    return_periods: list[int],
    slr_scenarios: list[str],
    slr_intensities: list[str],
    rp_applied: dict[int, int],
    iso_lookup: dict[int, str],
) -> dict[str, dict[str, tuple[float, float]]]:
    """Accumulate per-country (amount, capacity) raw sums for every slr_intensity.

    Pass 1 of the HPC pipeline. Sums are not divided: reduce_exposure_shares.py
    adds them across batches before the final divide.
    """
    amt_total: dict[str, dict[str, float]] = {si: {} for si in slr_intensities}
    cap_total: dict[str, dict[str, float]] = {si: {} for si in slr_intensities}
    # build_adapt_protection_fraction only reads ff[(rp, slr_int)] at design intensities.
    needed_slr = [slr for slr in slr_scenarios if slr in set(slr_intensities)]
    for cid in chunk_ids:
        if not _chunk_is_populated(chunks_dir, cid):
            continue
        c = _load_chunk(cid, chunks_dir, flood_frac_dir, return_periods, needed_slr, iso_lookup)
        for slr_int in slr_intensities:
            apf = build_adapt_protection_fraction(c.ff, return_periods, slr_int, rp_applied, c.geo)
            retreating = apf * c.pop
            cap = np.maximum(0.0, 1.0 - apf)
            amt, cap_d = country_sums(retreating, cap, c.geo, iso_lookup, c.iso_index)
            for iso, v in amt.items():
                amt_total[slr_int][iso] = amt_total[slr_int].get(iso, 0.0) + v
            for iso, v in cap_d.items():
                cap_total[slr_int][iso] = cap_total[slr_int].get(iso, 0.0) + v
    return {
        slr_int: {iso: (amt_total[slr_int].get(iso, 0.0), cap_total[slr_int][iso]) for iso in cap_total[slr_int]}
        for slr_int in slr_intensities
    }


def pass2_all_tasks(
    chunk_ids: list[str],
    chunks_dir: Path,
    flood_frac_dir: Path,
    return_periods: list[int],
    slr_scenarios: list[str],
    rp_applied: dict[int, int],
    iso_lookup: dict[int, str],
    tasks: list[ExposureTask],
    land_motion: LandMotion,
    wlp: "WaterLevelProtection | None" = None,
) -> dict[str, pd.DataFrame]:
    """Compute every task's partial per-country EAI for this batch of chunks.

    Pass 2 of the HPC pipeline; partials are summed across batches. Only cells
    with a country are evaluated, and per (design, existing) intensity pair,
    cells where no scenario's ff exceeds either protection are dropped: they
    contribute exactly 0 to every task, and np.bincount keeps cell order, so
    results are bit-identical to the full-grid computation. Every task also gets its EAI per
    country and land-motion class (`land_motion_result_key`).
    """
    totals: dict[str, pd.DataFrame] = {}
    rps = eai_return_periods(return_periods)

    def _add(key: str, part: pd.DataFrame) -> None:
        totals[key] = part if key not in totals else totals[key].add(part, fill_value=0.0)

    for cid in chunk_ids:
        if not _chunk_is_populated(chunks_dir, cid):
            continue
        c = _load_chunk(cid, chunks_dir, flood_frac_dir, return_periods, slr_scenarios, iso_lookup, wlp, land_motion)
        iso_list, iso_idx, cell_idx = c.iso_index
        pop_cells = c.pop.ravel()[cell_idx]
        class_cells = c.land_motion.reshape(-1, 2)[cell_idx]
        ff_cells = {key: ff.ravel()[cell_idx] for key, ff in c.ff.items()}
        apf_cache: dict[str, np.ndarray] = {}

        def _apf_cells(intensity: str) -> np.ndarray:
            if intensity not in apf_cache:
                apf_cache[intensity] = build_adapt_protection_fraction(
                    c.ff, return_periods, intensity, rp_applied, c.geo,
                ).ravel()[cell_idx]
            return apf_cache[intensity]

        sub_cache: dict[tuple, tuple] = {}

        def _exceeded_cells(intensity: "str | None") -> "dict | None":
            exceeded = _exceedance(c, wlp, intensity)
            return None if exceeded is None else {key: m.ravel()[cell_idx] for key, m in exceeded.items()}

        for task in tasks:
            sub_key = (task.design_intensity, task.existing_intensity)
            if sub_key not in sub_cache:
                apf_cells = _apf_cells(task.design_intensity)
                epf_cells = _apf_cells(task.existing_intensity) if task.existing_intensity else None
                design_exc = _exceeded_cells(task.design_intensity)
                existing_exc = _exceeded_cells(task.existing_intensity or task.design_intensity)
                can_exceed = np.zeros(len(cell_idx), dtype=bool)
                for key, ff in ff_cells.items():
                    can_exceed |= _safe(ff) > _safe(apf_cells)
                    if epf_cells is not None:
                        can_exceed |= _safe(ff) > _safe(epf_cells)
                    if design_exc is not None:
                        can_exceed |= (design_exc[key] | existing_exc[key]) & (_safe(ff) > 0)
                keep = np.nonzero(can_exceed)[0]
                sub_cache[sub_key] = (
                    iso_idx[keep], pop_cells[keep], apf_cells[keep],
                    epf_cells[keep] if epf_cells is not None else None,
                    {key: ff[keep] for key, ff in ff_cells.items()},
                    None if design_exc is None else {key: m[keep] for key, m in design_exc.items()},
                    None if existing_exc is None else {key: m[keep] for key, m in existing_exc.items()},
                    class_cells[keep],
                )
            iso_k, pop_k, apf_k, epf_k, ff_k, dexc_k, eexc_k, class_k = sub_cache[sub_key]

            if task.kind in ("baseline", "protect"):
                weights = {key: protect_exposure_grid(ff, apf_k, pop_k, None if dexc_k is None else dexc_k[key])
                           for key, ff in ff_k.items()}
            elif task.kind == "retreat":
                cap = np.maximum(0.0, 1.0 - apf_k)
                share = np.array([task.share_retreat.get(iso, 0.0) for iso in iso_list], dtype="float64")
                redistributed = cap * share[iso_k]
                eff_pop = pop_k * (1.0 - apf_k) + redistributed
                weights = {key: compute_retreat(ff, apf_k, eff_pop) for key, ff in ff_k.items()}
            else:  # avoid_ssp / avoid_growth
                g_values = np.array([task.growth_by_iso.get(iso, 1.0) for iso in iso_list], dtype="float64")
                g = g_values[iso_k]
                cap = np.maximum(0.0, 1.0 - apf_k)
                share = np.array([task.redirected_share.get(iso, 0.0) for iso in iso_list], dtype="float64")
                redirected = cap * share[iso_k]
                weights = {key: compute_avoid(ff, apf_k, pop_k, redirected, g, existing_prot_frac=epf_k,
                                              existing_exceeded=None if eexc_k is None else eexc_k[key])
                           for key, ff in ff_k.items()}

            _add(task.key, compute_country_eai_from_cells(weights, rps, slr_scenarios, iso_list, iso_k))
            _add(land_motion_result_key(task.key),
                 compute_class_eai_from_cells(weights, rps, slr_scenarios, iso_list, iso_k, class_k))
            if task.kind in BASE_KINDS:
                _add(static_result_key(task.key),
                     compute_country_static_exposure_from_cells(weights, slr_scenarios, iso_list, iso_k))
    return totals


def write_exposure_outputs(
    ctx: AnalysisContext,
    tasks: list[ExposureTask],
    results: dict[str, pd.DataFrame],
    out_dir: Path,
) -> None:
    """Write every File 1/2/3 CSV from fully chunk-summed per-task EAI results.

    Pass 2 adds every task of every populated chunk, so a task without a result means the
    parts do not match the tasks of this config: it raises before anything is written.
    """
    missing = [key for task in tasks for key in (task.key, land_motion_result_key(task.key)) if key not in results]
    missing += [static_result_key(task.key) for task in tasks
                if task.kind in BASE_KINDS and static_result_key(task.key) not in results]
    if missing:
        raise ValueError(f"{len(missing)} pass-2 result(s) of {len(tasks)} exposure task(s) missing (parts from "
                         f"another config, or no populated chunk): {', '.join(missing)}")
    retry_transient_io(out_dir.mkdir, parents=True, exist_ok=True)
    expect_ssp = ctx.growth_df is not None and ctx.slr_traj is not None

    for task in tasks:
        if task.kind not in BASE_KINDS:
            continue
        _write_base_scenario_files(
            task.key, results[task.key], results[static_result_key(task.key)],
            results[land_motion_result_key(task.key)], out_dir, ctx.slr_mm_sorted, ctx.slr_interp_mm,
            ctx.growth_rates, ctx.growth_df, ctx.ssps, ctx.output_years, ctx.slr_traj,
        )

    for variant in AVOID_VARIANTS:
        for slr_int in ctx.slr_intensities:
            ssp_series: list[pd.Series] = []
            for task in tasks:
                if task.kind != "avoid_ssp" or task.variant != variant or task.slr_int != slr_int:
                    continue
                ssp_series.append(_avoid_eai_at_year(results[task.key], results[land_motion_result_key(task.key)],
                                                     ctx.slr_mm_sorted, ctx.slr_traj, task.ssp, task.year))

            growth_dfs: list[pd.DataFrame] = []
            class_dfs: list[pd.DataFrame] = []
            for task in tasks:
                if task.kind != "avoid_growth" or task.variant != variant or task.slr_int != slr_int:
                    continue
                dense = interpolate_eai_linear(results[task.key], ctx.slr_mm_sorted, ctx.slr_interp_mm)
                dense.columns = [f"EAI_{c}_g{task.g_pct}" for c in dense.columns]
                growth_dfs.append(dense)
                class_dfs.append(_growth_columns(results[land_motion_result_key(task.key)], task.g_pct))

            if ssp_series:
                ssp_out = pd.concat(ssp_series, axis=1).fillna(0.0)
                ssp_out.index.name = "ISO"
                ssp_out.to_csv(out_dir / f"exposure_{variant}_{slr_int}_ssp.csv")
                print(f"  Written: exposure_{variant}_{slr_int}_ssp.csv")
            elif expect_ssp:
                print(f"  Skipping exposure_{variant}_{slr_int}_ssp.csv: no matching results.")

            if growth_dfs:
                growth_out = pd.concat(growth_dfs, axis=1).fillna(0.0)
                growth_out.index.name = "ISO"
                growth_out.to_csv(out_dir / f"exposure_{variant}_{slr_int}_growth_matrix.csv")
                print(f"  Written: exposure_{variant}_{slr_int}_growth_matrix.csv")
                _write_land_motion_matrix(pd.concat(class_dfs, axis=1).fillna(0.0),
                                          out_dir / land_motion_matrix_name(f"{variant}_{slr_int}"))


def main() -> None:
    """Run the single-machine exposure pipeline, writing all CSVs to --out-dir."""
    _default_cfg = str(Path(__file__).resolve().parents[1] / "snakemake_workflow" / "config" / "config.yml")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=_default_cfg)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip a scenario (baseline/protect_*/retreat_*) or an avoid / protect + avoid "
             "slr_intensity entirely if its output CSVs already exist in "
             "--out-dir, instead of recomputing and overwriting them. Useful "
             "for resuming after a partial failure without redoing already-"
             "correct, expensive work.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    print("Loading FLOPROS protection standards and SSP growth factors…")
    ctx = load_analysis_context(cfg)
    return_periods, slr_scenarios = ctx.return_periods, ctx.slr_scenarios
    slr_mm_sorted, slr_baseline, slr_intensities = ctx.slr_mm_sorted, ctx.slr_baseline, ctx.slr_intensities
    ssps, output_years = ctx.ssps, ctx.output_years
    growth_rates, slr_interp_mm = ctx.growth_rates, ctx.slr_interp_mm
    growth_df, slr_traj = ctx.growth_df, ctx.slr_traj
    rp_applied, iso_lookup = ctx.rp_applied, ctx.iso_lookup
    chunks_dir, flood_frac_dir = ctx.chunks_dir, ctx.flood_frac_dir
    wlp, land_motion = ctx.water_level_protection, ctx.land_motion
    print(f"Protection rule: {'water level' if wlp is not None else 'flood fraction'}")
    if slr_traj is None:
        traj_path = cfg["visualization"]["slr_trajectories_csv"]
        print(f"  WARNING: SLR trajectories not found at {traj_path}; File 3 (*_ssp.csv) will be skipped.")
    if growth_df is None:
        print("  WARNING: SSP growth factors not found; File 3 (*_ssp.csv) will be skipped.")

    out_dir = Path(args.out_dir)
    retry_transient_io(out_dir.mkdir, parents=True, exist_ok=True)

    # Ocean/unpopulated chunks have zero-byte placeholder population files.
    chunk_ids, all_chunk_ids = discover_chunk_ids(flood_frac_dir, chunks_dir)
    if not all_chunk_ids:
        print(f"ERROR: no flood fraction files in {flood_frac_dir}")
        sys.exit(1)
    if not chunk_ids:
        print("ERROR: no population chunk files found — run the Snakemake postprocess target first.")
        sys.exit(1)
    skipped = len(all_chunk_ids) - len(chunk_ids)
    if skipped:
        print(f"  Skipping {skipped} unpopulated/ocean chunks (zero-byte population files).")
    print(f"Using {len(chunk_ids)} populated chunks, {len(return_periods)} RPs, {len(slr_scenarios)} SLR scenarios.")
    print("Processing chunk-by-chunk (no global mosaic) - peak memory stays flat regardless of study-area size.")

    expect_ssp = growth_df is not None and slr_traj is not None

    if args.skip_existing and _scenario_done("baseline", out_dir, expect_ssp):
        print("\nSkipping BASELINE exposure (--skip-existing, files already present).")
    else:
        print("\nComputing BASELINE exposure…")

        def _baseline_fn(c: ChunkData, key: tuple[int, str], ff: np.ndarray) -> np.ndarray:
            apf = build_adapt_protection_fraction(c.ff, return_periods, slr_baseline, rp_applied, c.geo)
            exceeded = _exceedance(c, wlp, slr_baseline)
            return protect_exposure_grid(ff, apf, c.pop, None if exceeded is None else exceeded[key])

        baseline_eai, baseline_static, baseline_by_class = _stream_eai(
            chunk_ids, chunks_dir, flood_frac_dir, return_periods, slr_scenarios, iso_lookup, _baseline_fn, wlp,
            land_motion,
        )
        _write_base_scenario_files(
            "baseline", baseline_eai, baseline_static, baseline_by_class, out_dir, slr_mm_sorted, slr_interp_mm,
            growth_rates, growth_df, ssps, output_years, slr_traj,
        )

    for slr_int in slr_intensities:
        label = f"protect_{slr_int}"
        if args.skip_existing and _scenario_done(label, out_dir, expect_ssp):
            print(f"\nSkipping PROTECT exposure ({slr_int}) (--skip-existing, files already present).")
            continue
        print(f"\nComputing PROTECT exposure ({slr_int})…")

        def _protect_fn(c: ChunkData, key: tuple[int, str], ff: np.ndarray, slr_int=slr_int) -> np.ndarray:
            apf = build_adapt_protection_fraction(c.ff, return_periods, slr_int, rp_applied, c.geo)
            exceeded = _exceedance(c, wlp, slr_int)
            return protect_exposure_grid(ff, apf, c.pop, None if exceeded is None else exceeded[key])

        protect_eai, protect_static, protect_by_class = _stream_eai(
            chunk_ids, chunks_dir, flood_frac_dir, return_periods, slr_scenarios, iso_lookup, _protect_fn, wlp,
            land_motion,
        )
        _write_base_scenario_files(
            label, protect_eai, protect_static, protect_by_class, out_dir, slr_mm_sorted, slr_interp_mm,
            growth_rates, growth_df, ssps, output_years, slr_traj,
        )

    # share_retreat depends only on the design grid; reused by every avoid task.
    shares_by_intensity: dict[str, dict[str, float]] = {}
    for slr_int in slr_intensities:
        label = f"retreat_{slr_int}"
        print(f"\nComputing pass-1 country shares ({slr_int})…")
        share_retreat = pass1_shares(
            chunk_ids, chunks_dir, flood_frac_dir, return_periods, slr_scenarios,
            slr_int, rp_applied, iso_lookup,
        )
        shares_by_intensity[slr_int] = share_retreat

        if args.skip_existing and _scenario_done(label, out_dir, expect_ssp):
            print(f"  Skipping RETREAT exposure ({slr_int}) (--skip-existing, files already present).")
            continue
        print(f"Computing RETREAT exposure ({slr_int})…")

        def _retreat_fn(c: ChunkData, key: tuple[int, str], ff: np.ndarray, slr_int=slr_int,
                        share_retreat=share_retreat) -> np.ndarray:
            apf = build_adapt_protection_fraction(c.ff, return_periods, slr_int, rp_applied, c.geo)
            cap = np.maximum(0.0, 1.0 - apf)
            redistributed = apply_country_shares(cap, share_retreat, c.geo, iso_lookup, c.iso_index)
            eff_pop = c.pop * (1.0 - apf) + redistributed
            return compute_retreat(ff, apf, eff_pop)

        retreat_eai, retreat_static, retreat_by_class = _stream_eai(
            chunk_ids, chunks_dir, flood_frac_dir, return_periods, slr_scenarios, iso_lookup, _retreat_fn,
            land_motion=land_motion,
        )
        _write_base_scenario_files(
            label, retreat_eai, retreat_static, retreat_by_class, out_dir, slr_mm_sorted, slr_interp_mm,
            growth_rates, growth_df, ssps, output_years, slr_traj,
        )

    avoid_units = [(v, s) for v in AVOID_VARIANTS for s in slr_intensities]
    if args.skip_existing:
        done_units = [u for u in avoid_units if _avoid_done(*u, out_dir, expect_ssp)]
        for v, s in done_units:
            print(f"  Skipping {v.upper()} exposure ({s}) (--skip-existing, files already present).")
        avoid_units = [u for u in avoid_units if u not in done_units]

    growth_pct_labels = [int(round(g * 100)) for g in growth_rates]
    ssp_tasks = [
        (v, slr_int, ssp, yr)
        for v, slr_int in avoid_units
        for ssp in ssps
        for yr in output_years
    ] if (growth_df is not None and slr_traj is not None) else []
    growth_tasks = [
        (v, slr_int, g_pct)
        for v, slr_int in avoid_units
        for g_pct in growth_pct_labels
    ]
    n_tasks = len(ssp_tasks) + len(growth_tasks)
    n_workers = max(1, min(available_cpus(), max(n_tasks, 1)))
    print(
        f"\nComputing AVOID / PROTECT + AVOID exposure: {len(avoid_units)} (variant, slr_intensity) units x "
        f"{len(ssps)} SSPs x {len(output_years)} years = {len(ssp_tasks)} SSP tasks, plus "
        f"{len(avoid_units)} units x {len(growth_pct_labels)} growth rates = "
        f"{len(growth_tasks)} scenario-neutral tasks ({n_tasks} total). "
        f"-> {n_workers} worker process(es)…"
    )

    ssp_results: dict[tuple, list[pd.Series]] = {u: [] for u in avoid_units}
    growth_results: dict[tuple, list[pd.DataFrame]] = {u: [] for u in avoid_units}
    class_results: dict[tuple, list[pd.DataFrame]] = {u: [] for u in avoid_units}
    expected_ssp = {u: sum(1 for v, s, _, _ in ssp_tasks if (v, s) == u) for u in avoid_units}
    expected_growth = {u: sum(1 for v, s, _ in growth_tasks if (v, s) == u) for u in avoid_units}
    written = {u: False for u in avoid_units}

    def _maybe_write_avoid(unit: tuple) -> None:
        variant, slr_int = unit
        if written[unit]:
            return
        if len(ssp_results[unit]) < expected_ssp[unit]:
            return
        if len(growth_results[unit]) < expected_growth[unit]:
            return
        if ssp_results[unit]:
            ssp_df = pd.concat(ssp_results[unit], axis=1).fillna(0.0)
            ssp_df.index.name = "ISO"
            ssp_df.to_csv(out_dir / f"exposure_{variant}_{slr_int}_ssp.csv")
            print(f"  Written: exposure_{variant}_{slr_int}_ssp.csv")
        else:
            print(f"  Skipping exposure_{variant}_{slr_int}_ssp.csv: no SSP growth factors or SLR trajectory available.")
        growth_df_out = pd.concat(growth_results[unit], axis=1).fillna(0.0)
        growth_df_out.index.name = "ISO"
        growth_df_out.to_csv(out_dir / f"exposure_{variant}_{slr_int}_growth_matrix.csv")
        print(f"  Written: exposure_{variant}_{slr_int}_growth_matrix.csv")
        _write_land_motion_matrix(pd.concat(class_results[unit], axis=1).fillna(0.0),
                                  out_dir / land_motion_matrix_name(f"{variant}_{slr_int}"))
        written[unit] = True
        ssp_results[unit] = []
        growth_results[unit] = []
        class_results[unit] = []

    init_args = (chunk_ids, chunks_dir, flood_frac_dir, iso_lookup, rp_applied,
                 return_periods, slr_scenarios, growth_df,
                 slr_mm_sorted, slr_interp_mm, slr_traj, slr_baseline, wlp, land_motion)
    if n_workers == 1:
        _init_avoid_worker(*init_args)
        for v, slr_int, ssp, yr in ssp_tasks:
            _, _, _, _, series = _avoid_ssp_worker_task(v, slr_int, shares_by_intensity[slr_int], ssp, yr)
            ssp_results[(v, slr_int)].append(series)
            print(f"  [{v} {slr_int}] {ssp} {yr} done.")
            _maybe_write_avoid((v, slr_int))
        for v, slr_int, g_pct in growth_tasks:
            _, _, _, df, by_class = _avoid_growth_matrix_worker_task(v, slr_int, shares_by_intensity[slr_int], g_pct)
            growth_results[(v, slr_int)].append(df)
            class_results[(v, slr_int)].append(by_class)
            print(f"  [{v} {slr_int}] growth g{g_pct} done.")
            _maybe_write_avoid((v, slr_int))
    else:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_avoid_worker, initargs=init_args) as pool:
            futures = {
                pool.submit(_avoid_ssp_worker_task, v, slr_int, shares_by_intensity[slr_int], ssp, yr): "ssp"
                for v, slr_int, ssp, yr in ssp_tasks
            }
            futures.update({
                pool.submit(_avoid_growth_matrix_worker_task, v, slr_int, shares_by_intensity[slr_int], g_pct): "growth"
                for v, slr_int, g_pct in growth_tasks
            })
            for future in as_completed(futures):
                if futures[future] == "ssp":
                    v, slr_int, ssp, yr, series = future.result()
                    ssp_results[(v, slr_int)].append(series)
                    print(f"  [{v} {slr_int}] {ssp} {yr} done.")
                else:
                    v, slr_int, g_pct, df, by_class = future.result()
                    growth_results[(v, slr_int)].append(df)
                    class_results[(v, slr_int)].append(by_class)
                    print(f"  [{v} {slr_int}] growth g{g_pct} done.")
                _maybe_write_avoid((v, slr_int))

    for unit in avoid_units:
        _maybe_write_avoid(unit)

    print(f"\nAll exposure CSVs written to: {out_dir}")


if __name__ == "__main__":
    main()
