"""Compute baseline/protect/retreat/avoid/protect+avoid flood exposure globally.

Reads each chunk's exposure fractions, population, land and geogunit rasters on the ~1 km exposure
grid one chunk at a time (no global mosaic); population is spread evenly over a cell's 30 m land
pixels (src/exposure_fractions.py). The EAI integrates from the static (permanent) flood at p = 1,
whose exposure is also written on its own (exposure_<label>_static.csv: people per country and SLR
scenario). The SLR levels leave vertical land motion out: the SSP files (*_ssp.csv) and the pathway
matrices (*_growth_matrix_land_motion.csv, per country and land-motion class) read each place at its
level shifted by AR6 land motion (src/land_motion.py).

Pass 1 sums retreat's country shares, pass 2 every task's EAI per chunk; the HPC runs them as
separate jobs over chunk batches (scripts/run_exposure_pass1.py, reduce_exposure_shares.py,
run_exposure_pass2.py, reduce_exposure_write.py), main() runs them in one process pool.

Usage:
    python compute_exposure_analysis.py \\
        [--config snakemake_workflow/config/config.yml] \\
        --out-dir <merged_results>/exposure
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    _chunk_is_populated, _is_placeholder, _read_band, _read_band_and_transform, discover_chunk_ids,
)
from config_utils import (  # noqa: E402
    design_waterlevel_names, load_config, load_data_catalog, merged_waterlevel_names, retry_transient_io,
    return_period_label,
)
from exposure_fractions import (  # noqa: E402
    FLOODED, FLOODPLAIN, LAND_PIXELS, defended_band, outside_band, read_bands,
)
from land_motion import (  # noqa: E402
    LandMotion, eai_at_shifted_levels, eai_past_end_levels, land_motion_matrix_name, load_land_motion,
)
from output_paths import (  # noqa: E402
    design_floodplain, exposure_fractions, exposure_geogunit_grid, exposure_land_grid, exposure_population_grid,
    static_exposure_fractions,
)
from population_growth import (  # noqa: E402
    load_ssp_growth_factors, interpolate_growth_factor, isos_without_growth_factor, write_growth_coverage,
)
from process_pool import available_cpus  # noqa: E402
from validation import load_iso_lookup  # noqa: E402
from analysis_figures import load_slr_trajectories  # noqa: E402
from exposure_analysis import (                                 # noqa: E402
    STATIC_RETURN_PERIOD,
    _build_iso_index,
    apply_growth_rates_to_eai,
    avoid_exposure,
    compute_class_eai_from_cells,
    compute_country_eai_from_cells,
    compute_country_static_exposure_from_cells,
    eai_return_periods,
    interpolate_eai_linear,
    protect_exposure,
    relocated_exposure,
    resolve_ssp_scenario_eai,
    retreat_amount_and_capacity,
)


# label -> existing population keeps BASELINE protection (True: avoid, equals
# baseline at growth <= 0) or gets the design protection (False: protect + avoid,
# equals protect at growth <= 0).
AVOID_VARIANTS: dict[str, bool] = {"avoid": True, "protect_avoid": False}

GROWTH_COVERAGE_NAME = "population_growth_coverage.csv"  # which countries keep their 2020 population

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


def _write_land_motion_matrix(matrix: pd.DataFrame, path: Path) -> None:
    # Rows (ISO, class) without exposure carry nothing and depend on which cells a run visits.
    matrix = matrix.loc[(matrix != 0.0).any(axis=1)].sort_index()
    matrix.to_csv(path)
    print(f"  Written: {path.name}")


@dataclass
class ChunkCells:
    """Hold one chunk's exposure-grid values at a subset of its cells with a country, as flat vectors.

    iso_list / iso_idx: the chunk's countries and each cell's index into them (`_build_iso_index`).
    pop: people; land_pixels: 30 m land pixels; floodplain: design SLR -> share of the land pixels
    in the design floodplain; fractions: (return_period, slr_scenario) -> exposure-fraction bands
    (`exposure_fractions.read_bands`), STATIC_RETURN_PERIOD the static flood; land_motion: the
    nearest station's binned land motion and likely-range half-width (`LandMotion`), (n, 2).
    """

    iso_list: list[str]
    iso_idx: np.ndarray
    pop: np.ndarray
    land_pixels: np.ndarray
    floodplain: dict[str, np.ndarray]
    fractions: dict[tuple[int, str], dict[str, np.ndarray]]
    land_motion: "np.ndarray | None" = None


def _nearest_station(transform, shape: tuple[int, int], station_lonlat: np.ndarray, cells: np.ndarray) -> np.ndarray:
    # Haversine on (lat, lon) radians; `cells` are flat indices.
    if not cells.size:
        return np.zeros(0, dtype="int64")
    rows, cols = np.unravel_index(cells, shape)
    lon = transform.c + (cols + 0.5) * transform.a
    lat = transform.f + (rows + 0.5) * transform.e
    tree = BallTree(np.radians(station_lonlat[:, ::-1]), metric="haversine")
    return tree.query(np.radians(np.column_stack([lat, lon])), k=1, return_distance=False)[:, 0]


def _grid_bands(path: Path) -> dict[str, np.ndarray]:
    # Only chunks with population are read, and those have no zero-byte placeholders.
    if _is_placeholder(path):
        raise ValueError(f"{path} is a zero-byte placeholder in a chunk with population: rerun postprocessing")
    return read_bands(path)


def _event_paths(merged_dir: Path, cid: str, return_periods: list[int], slr_scenarios: list[str]) -> dict:
    paths = {(int(rp), slr): exposure_fractions(merged_dir, cid, return_period_label(rp), slr)
             for rp in return_periods for slr in slr_scenarios}
    paths.update({(STATIC_RETURN_PERIOD, slr): static_exposure_fractions(merged_dir, cid, slr) for slr in slr_scenarios})
    return paths


def _load_cells(
    cid: str, merged_dir: Path, designs: list[str], iso_lookup: dict[int, str],
    event_paths: "dict[tuple[int, str], Path] | None" = None, land_motion: "LandMotion | None" = None,
) -> ChunkCells:
    """Load a chunk's cells with a country; with `event_paths`, only those an event floods, and the events.

    Cells no event floods add nothing to any exposure, but every cell with a country takes part in
    retreat's capacity (pass 1).
    """
    pop, transform = _read_band_and_transform(exposure_population_grid(merged_dir, cid), "float64", 0.0)
    pop[~np.isfinite(pop)] = 0.0
    geo = _read_band(exposure_geogunit_grid(merged_dir, cid), "int32", -1)
    geo[geo < 0] = -1
    iso_list, iso_idx, cell_idx = _build_iso_index(geo, iso_lookup)

    fractions: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    if event_paths is not None:
        bands = {key: _grid_bands(path) for key, path in event_paths.items()}
        wet = np.zeros(cell_idx.size, dtype=bool)
        for band in bands.values():
            wet |= band[FLOODED].ravel()[cell_idx] > 0
        iso_idx, cell_idx = iso_idx[wet], cell_idx[wet]
        fractions = {key: {name: values.ravel()[cell_idx] for name, values in band.items()}
                     for key, band in bands.items()}

    cells = ChunkCells(
        iso_list=iso_list, iso_idx=iso_idx, pop=pop.ravel()[cell_idx],
        land_pixels=_grid_bands(exposure_land_grid(merged_dir, cid))[LAND_PIXELS].ravel()[cell_idx],
        floodplain={d: _grid_bands(design_floodplain(merged_dir, cid, d))[FLOODPLAIN].ravel()[cell_idx]
                    for d in designs},
        fractions=fractions,
    )
    if land_motion is not None:
        station = _nearest_station(transform, pop.shape, land_motion.station_lonlat, cell_idx)
        per_station = np.column_stack([land_motion.station_mm_per_yr, land_motion.station_band_mm_per_yr])
        cells.land_motion = per_station[station]
    return cells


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
        _report_end_levels(label, by_class, slr_mm_sorted, slr_traj, ssps, max(output_years))
    else:
        print(f"  Skipping exposure_{label}_ssp.csv: no SSP growth factors or SLR trajectory available.")


def _report_end_levels(label: str, by_class: pd.DataFrame, slr_mm_sorted: list[float], slr_traj,
                       ssps: list[str], year: int) -> None:
    for ssp in (s for s in ssps if s in slr_traj.columns):
        level = float(np.interp(float(year), slr_traj.index.to_numpy(dtype=float), slr_traj[ssp].to_numpy(dtype=float)))
        parts = eai_past_end_levels(by_class, slr_mm_sorted, level, year).sum()
        print(f"  {label} {ssp} {year}: EAI held at the end levels {parts['below']:,.0f} (lowest) and "
              f"{parts['above']:,.0f} (highest) of {parts['eai']:,.0f} people/yr")


def _avoid_eai_at_year(avoid_eai: pd.DataFrame, by_class: pd.DataFrame, slr_mm_sorted: list[float],
                       slr_traj: pd.DataFrame, ssp: str, yr: int) -> pd.Series:
    # Growth is already in the avoid exposure: each class at its shifted level, summed per country.
    slr_at_yr = float(np.interp(float(yr), slr_traj.index.to_numpy(dtype=float), slr_traj[ssp].to_numpy(dtype=float)))
    eai = eai_at_shifted_levels(by_class, slr_mm_sorted, slr_at_yr, yr)
    return eai.reindex(avoid_eai.index, fill_value=0.0).rename(f"EAI_{ssp}_{yr}")


def _growth_columns(eai: pd.DataFrame, g_pct: int) -> pd.DataFrame:
    # One growth rate's columns of a growth matrix: avoid is recomputed for each rate.
    return eai.rename(columns=lambda slr: f"EAI_{slr}_g{g_pct}")


@dataclass
class AnalysisContext:
    """Hold config-derived setup shared by main() and the HPC pass1/pass2/write steps.

    slr_mm_sorted: SLR in mm, parallel to slr_scenarios. designs: the design SLRs the exposure
    fractions carry (`config_utils.design_waterlevel_names`). growth_rates: fraction (e.g. -0.5 to
    1.5). slr_traj: SSP median SLR trajectories. growth_df/slr_traj None -> File 3 skipped.
    """
    return_periods: list[int]
    slr_scenarios: list[str]
    slr_mm_sorted: list[float]
    slr_baseline: str
    slr_intensities: list[str]
    designs: list[str]
    ssps: list[str]
    output_years: list[int]
    growth_rates: np.ndarray
    slr_interp_mm: np.ndarray
    growth_df: "pd.DataFrame | None"
    slr_traj: "pd.DataFrame | None"
    iso_lookup: dict[int, str]
    merged_dir: Path
    land_motion: LandMotion


def load_analysis_context(cfg: dict) -> AnalysisContext:
    """Build the AnalysisContext from config (shared by main() and the HPC steps)."""
    bc = cfg["boundary_conditions"]
    adapt_cfg = cfg["adaptation"]
    pg_cfg = cfg["population_growth"]
    viz = cfg["visualization"]

    return_periods = [int(rp) for rp in bc["return_periods"]]
    slr_scenarios = merged_waterlevel_names(bc, adapt_cfg)
    slr_mm_sorted = [float(_slr_mm(s)) for s in slr_scenarios]

    # Uniform (not per-country) growth axis, shared with the burning-ember y-axis.
    gr_cfg = viz["growth_rates"]
    growth_rates = np.arange(
        float(gr_cfg["min"]),
        float(gr_cfg["max"]) + float(gr_cfg["step"]) / 2,
        float(gr_cfg["step"]),
    )

    # EAI is assumed linear in SLR between modelled steps.
    si_cfg = viz["slr_interp"]
    slr_interp_mm = np.linspace(float(si_cfg["min_mm"]), float(si_cfg["max_mm"]), int(si_cfg["n_points"]))

    traj_path = viz["slr_trajectories_csv"]
    slr_traj = None
    ssps = pg_cfg["ssps"]
    if traj_path:
        if not Path(traj_path).exists():
            raise FileNotFoundError(f"visualization.slr_trajectories_csv {traj_path} is missing: "
                                    "run preparation/extract_slr_trajectories.py, or set it empty to skip the SSP outputs")
        traj_full = load_slr_trajectories(traj_path)
        p50_cols = {c: c.replace("_p50", "") for c in traj_full.columns if c.endswith("_p50")}
        slr_traj = traj_full[list(p50_cols)].rename(columns=p50_cols)
        no_trajectory = [s for s in ssps if s not in slr_traj.columns]
        if no_trajectory:
            raise ValueError(f"{traj_path} has no median trajectory for population_growth.ssps {no_trajectory}: "
                             "rerun preparation/extract_slr_trajectories.py with their AR6 files")

    catalog = load_data_catalog(cfg)
    iso_lookup = load_iso_lookup(catalog, "flopros_protection_standards")

    xlsx_path = Path(catalog.get_source("ssp_population_growth_factors").path)
    if not xlsx_path.exists():
        raise FileNotFoundError(f"ssp_population_growth_factors {xlsx_path} is missing (data catalog)")
    growth_df = load_ssp_growth_factors(xlsx_path)
    no_growth = isos_without_growth_factor(growth_df, ssps, set(iso_lookup.values()))
    if no_growth:
        print(f"WARNING: {len(no_growth)} FLOPROS ISO(s) have no {'/'.join(ssps)} growth factor in "
              f"{xlsx_path.name}; their population stays at 2020 in every SSP output: {' '.join(no_growth)}",
              flush=True)

    return AnalysisContext(
        return_periods=return_periods, slr_scenarios=slr_scenarios, slr_mm_sorted=slr_mm_sorted,
        slr_baseline=cfg["protection"]["baseline_waterlevel_name"], slr_intensities=adapt_cfg["slr_intensities"],
        designs=design_waterlevel_names(cfg["protection"], adapt_cfg), ssps=ssps,
        output_years=[int(y) for y in pg_cfg["output_years"]], growth_rates=growth_rates,
        slr_interp_mm=slr_interp_mm, growth_df=growth_df, slr_traj=slr_traj, iso_lookup=iso_lookup,
        merged_dir=Path(cfg["postprocessing"]["merged_outputs"]),
        land_motion=load_land_motion(cfg, catalog, return_periods, slr_scenarios),
    )


@dataclass
class ExposureTask:
    """Describe one exposure-EAI task; fields not relevant to `kind` stay None.

    design: the design SLR whose defence (baseline, protect) or floodplain (retreat, avoid) the task
    uses; existing: the design SLR whose defence the present population keeps (avoid: the baseline,
    protect + avoid: `design`). share: people per safe land pixel per country after retreat
    (pass 1). g_pct: growth rate in percent.
    """
    key: str
    kind: str  # "baseline" | "protect" | "retreat" | "avoid_ssp" | "avoid_growth"
    design: str
    slr_int: str | None = None
    variant: str | None = None
    existing: str | None = None
    share: dict | None = None
    growth_by_iso: dict | None = None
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
    tasks: list[ExposureTask] = [ExposureTask(key="baseline", kind="baseline", design=ctx.slr_baseline)]
    tasks += [ExposureTask(key=f"protect_{s}", kind="protect", design=s, slr_int=s) for s in ctx.slr_intensities]
    # Extra design levels (protection.extra_design_waterlevel_names): protect only, for the uncertainty budget.
    tasks += [ExposureTask(key=f"protect_{s}", kind="protect", design=s, slr_int=s) for s in ctx.designs
              if s != ctx.slr_baseline and s not in ctx.slr_intensities]
    tasks += [ExposureTask(key=f"retreat_{s}", kind="retreat", design=s, slr_int=s, share=shares_by_intensity[s])
              for s in ctx.slr_intensities]

    growth_pct_labels = [int(round(g * 100)) for g in ctx.growth_rates]
    # Thousands of geogunits but ~200 ISOs; first-occurrence order kept.
    unique_isos = list(dict.fromkeys(ctx.iso_lookup.values()))
    for variant, keeps_baseline in AVOID_VARIANTS.items():
        for slr_int in ctx.slr_intensities:
            common = dict(design=slr_int, slr_int=slr_int, variant=variant, share=shares_by_intensity[slr_int],
                          existing=ctx.slr_baseline if keeps_baseline else slr_int)
            if ctx.growth_df is not None and ctx.slr_traj is not None:
                for ssp in ctx.ssps:
                    for yr in ctx.output_years:
                        growth_by_iso = {iso: interpolate_growth_factor(ctx.growth_df, ssp, iso, yr, default=1.0)
                                         for iso in unique_isos}
                        tasks.append(ExposureTask(key=f"{variant}_{slr_int}_ssp_{ssp}_{yr}", kind="avoid_ssp",
                                                  growth_by_iso=growth_by_iso, ssp=ssp, year=yr, **common))
            for g_pct in growth_pct_labels:
                growth_by_iso = {iso: 1.0 + g_pct / 100.0 for iso in unique_isos}
                tasks.append(ExposureTask(key=f"{variant}_{slr_int}_growth_{g_pct}", kind="avoid_growth",
                                          growth_by_iso=growth_by_iso, g_pct=g_pct, **common))
    return tasks


def pass1_shares_all_intensities(
    chunk_ids: list[str], merged_dir: Path, slr_intensities: list[str], iso_lookup: dict[int, str],
) -> dict[str, dict[str, tuple[float, float]]]:
    """Accumulate per-country retreat sums (people moved, safe land pixels) for every slr_intensity.

    Pass 1. Sums are not divided: reduce_exposure_shares.py adds them across batches before the
    final divide (people per safe land pixel).
    """
    amt_total: dict[str, dict[str, float]] = {si: {} for si in slr_intensities}
    cap_total: dict[str, dict[str, float]] = {si: {} for si in slr_intensities}
    for cid in chunk_ids:
        if not _chunk_is_populated(merged_dir, cid):
            continue
        c = _load_cells(cid, merged_dir, slr_intensities, iso_lookup)
        n_iso = len(c.iso_list)
        for slr_int in slr_intensities:
            amount, capacity = retreat_amount_and_capacity(c.pop, c.floodplain[slr_int], c.land_pixels)
            amt = np.bincount(c.iso_idx, weights=amount, minlength=n_iso)
            cap = np.bincount(c.iso_idx, weights=capacity, minlength=n_iso)
            for i, iso in enumerate(c.iso_list):
                amt_total[slr_int][iso] = amt_total[slr_int].get(iso, 0.0) + float(amt[i])
                cap_total[slr_int][iso] = cap_total[slr_int].get(iso, 0.0) + float(cap[i])
    return {
        slr_int: {iso: (amt_total[slr_int].get(iso, 0.0), cap_total[slr_int][iso]) for iso in cap_total[slr_int]}
        for slr_int in slr_intensities
    }


def divide_shares(raw_parts: list[dict[str, dict[str, tuple[float, float]]]]) -> dict[str, dict[str, float]]:
    """Sum pass-1 parts and return people per safe land pixel per (slr_intensity, country)."""
    amt: dict[str, dict[str, float]] = {}
    cap: dict[str, dict[str, float]] = {}
    for part in raw_parts:
        for slr_int, per_iso in part.items():
            for iso, (a, c) in per_iso.items():
                amt.setdefault(slr_int, {})[iso] = amt.get(slr_int, {}).get(iso, 0.0) + a
                cap.setdefault(slr_int, {})[iso] = cap.get(slr_int, {}).get(iso, 0.0) + c
    return {slr_int: {iso: amt[slr_int][iso] / c for iso, c in per_iso.items() if c > 0.0}
            for slr_int, per_iso in cap.items()}


def _task_weights(task: ExposureTask, c: ChunkCells, share: np.ndarray) -> dict[tuple[int, str], np.ndarray]:
    if task.kind in ("baseline", "protect"):
        band = defended_band(task.design)
        return {key: protect_exposure(f[band], c.pop) for key, f in c.fractions.items()}
    if task.kind == "retreat":
        band = outside_band(task.design)
        return {key: relocated_exposure(f[band], c.pop, c.land_pixels, share) for key, f in c.fractions.items()}
    g = np.array([task.growth_by_iso.get(iso, 1.0) for iso in c.iso_list], dtype="float64")[c.iso_idx]
    existing, outside = defended_band(task.existing), outside_band(task.design)
    return {key: avoid_exposure(f[existing], f[outside], c.pop, c.land_pixels, share, g)
            for key, f in c.fractions.items()}


def pass2_all_tasks(
    chunk_ids: list[str],
    merged_dir: Path,
    return_periods: list[int],
    slr_scenarios: list[str],
    designs: list[str],
    iso_lookup: dict[int, str],
    tasks: list[ExposureTask],
    land_motion: LandMotion,
) -> dict[str, pd.DataFrame]:
    """Compute every task's partial per-country EAI for this batch of chunks.

    Pass 2; partials are summed across batches. Only cells with a country that some event floods
    are read: the others contribute 0 to every task. Every task also gets its EAI per country and
    land-motion class (`land_motion_result_key`) and, for BASE_KINDS, its static-flood exposure.
    """
    totals: dict[str, pd.DataFrame] = {}
    rps = eai_return_periods(return_periods)

    def _add(key: str, part: pd.DataFrame) -> None:
        totals[key] = part if key not in totals else totals[key].add(part, fill_value=0.0)

    for cid in chunk_ids:
        if not _chunk_is_populated(merged_dir, cid):
            continue
        c = _load_cells(cid, merged_dir, designs, iso_lookup,
                        _event_paths(merged_dir, cid, return_periods, slr_scenarios), land_motion)
        share_cache: dict[int, np.ndarray] = {}
        for task in tasks:
            if task.share is None:
                share = np.zeros(c.iso_idx.size)
            else:
                if id(task.share) not in share_cache:
                    share_cache[id(task.share)] = np.array(
                        [task.share.get(iso, 0.0) for iso in c.iso_list], dtype="float64")[c.iso_idx]
                share = share_cache[id(task.share)]
            weights = _task_weights(task, c, share)
            _add(task.key, compute_country_eai_from_cells(weights, rps, slr_scenarios, c.iso_list, c.iso_idx))
            _add(land_motion_result_key(task.key),
                 compute_class_eai_from_cells(weights, rps, slr_scenarios, c.iso_list, c.iso_idx, c.land_motion))
            if task.kind in BASE_KINDS:
                _add(static_result_key(task.key),
                     compute_country_static_exposure_from_cells(weights, slr_scenarios, c.iso_list, c.iso_idx))
    return totals


def _write_growth_coverage(ctx: AnalysisContext, out_dir: Path) -> None:
    if ctx.growth_df is not None:
        write_growth_coverage(ctx.growth_df, ctx.ssps, ctx.iso_lookup.values(), out_dir / GROWTH_COVERAGE_NAME)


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
    _write_growth_coverage(ctx, out_dir)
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


def _pass2_batch(ctx: AnalysisContext, tasks: list[ExposureTask], chunk_ids: list[str]) -> dict[str, pd.DataFrame]:
    return pass2_all_tasks(chunk_ids, ctx.merged_dir, ctx.return_periods, ctx.slr_scenarios, ctx.designs,
                           ctx.iso_lookup, tasks, ctx.land_motion)


def _task_done(task: ExposureTask, out_dir: Path, expect_ssp: bool) -> bool:
    if task.kind in BASE_KINDS:
        return _scenario_done(task.key, out_dir, expect_ssp)
    return _avoid_done(task.variant, task.slr_int, out_dir, expect_ssp)


def main() -> None:
    """Run the exposure passes on this machine, writing all CSVs to --out-dir."""
    _default_cfg = str(Path(__file__).resolve().parents[1] / "snakemake_workflow" / "config" / "config.yml")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=_default_cfg)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip a scenario (baseline/protect_*/retreat_*) or an avoid / protect + avoid "
             "slr_intensity entirely if its output CSVs already exist in --out-dir, instead of "
             "recomputing and overwriting them.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    print("Loading country lookup, SSP growth factors and land motion…")
    ctx = load_analysis_context(cfg)
    if ctx.slr_traj is None:
        print(f"  WARNING: no SLR trajectories ({cfg['visualization']['slr_trajectories_csv']!r}); "
              "File 3 (*_ssp.csv) will be skipped.")

    out_dir = Path(args.out_dir)
    retry_transient_io(out_dir.mkdir, parents=True, exist_ok=True)

    # Ocean/unpopulated chunks have zero-byte placeholder population files.
    chunk_ids, all_chunk_ids = discover_chunk_ids(ctx.merged_dir)
    if not all_chunk_ids:
        print(f"ERROR: no exposure fractions under {ctx.merged_dir} - run the Snakemake postprocess target first.")
        sys.exit(1)
    if not chunk_ids:
        print("ERROR: no population chunk files found - run the Snakemake postprocess target first.")
        sys.exit(1)
    print(f"Using {len(chunk_ids)} populated chunks ({len(all_chunk_ids) - len(chunk_ids)} unpopulated skipped), "
          f"{len(ctx.return_periods)} RPs, {len(ctx.slr_scenarios)} SLR scenarios, designs {ctx.designs}.")

    print("Pass 1: retreat's country shares…")
    shares = divide_shares([pass1_shares_all_intensities(chunk_ids, ctx.merged_dir, ctx.slr_intensities,
                                                         ctx.iso_lookup)])
    tasks = build_exposure_tasks(ctx, shares)
    expect_ssp = ctx.growth_df is not None and ctx.slr_traj is not None
    if args.skip_existing:
        skipped = sorted({t.key if t.kind in BASE_KINDS else f"{t.variant}_{t.slr_int}"
                          for t in tasks if _task_done(t, out_dir, expect_ssp)})
        tasks = [t for t in tasks if not _task_done(t, out_dir, expect_ssp)]
        for name in skipped:
            print(f"  Skipping {name} (--skip-existing, files already present).")

    n_workers = max(1, min(available_cpus(), len(chunk_ids)))
    batches = [chunk_ids[i::n_workers] for i in range(n_workers)]
    print(f"Pass 2: {len(tasks)} task(s) over {len(chunk_ids)} chunk(s) in {n_workers} worker(s)…")
    if n_workers == 1:
        parts = [_pass2_batch(ctx, tasks, chunk_ids)]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            parts = list(pool.map(_pass2_batch, [ctx] * n_workers, [tasks] * n_workers, batches))
    results: dict[str, pd.DataFrame] = {}
    for part in parts:
        for key, df in part.items():
            results[key] = df if key not in results else results[key].add(df, fill_value=0.0)

    write_exposure_outputs(ctx, tasks, results, out_dir)
    print(f"\nAll exposure CSVs written to: {out_dir}")


if __name__ == "__main__":
    main()
