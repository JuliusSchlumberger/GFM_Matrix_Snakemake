"""Test the production 30 m exposure rules of every adaptation measure on a synthetic coast.

Standalone study (not in the DAG):
    python studies/adaptation_measures/pixel_rules.py [--config <config.yml>] --out-dir <dir>

Rules (population spread evenly over the land pixels of its ~1 km cell, depths in int16 cm):
a pixel is exposed when its event depth exceeds max(threshold, design depth), the design depth
being the undefended run at the pixel's protection RP and the design SLR. Retreat removes the
people of the design floodplain (design depth > threshold) and spreads them over the country's
safe land pixels; avoid puts growth on safe pixels only. The coast's depths run through the
writers of src/exposure_fractions.py and the measure formulas of src/exposure_analysis.py, and
must match a direct pixel count.
"""

import argparse
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from affine import Affine
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from config_utils import load_config, retry_transient_io  # noqa: E402
from exposure_analysis import (  # noqa: E402
    STATIC_RETURN_PERIOD, _trapezoid_eai, avoid_exposure, eai_return_periods, protect_exposure,
    relocated_exposure, retreat_amount_and_capacity,
)
from exposure_fractions import (  # noqa: E402
    FLOODED, FLOODPLAIN, LAND_PIXELS, defended_band, outside_band, read_bands, write_design_depth_chunk,
    write_exposure_fractions, write_land_chunk,
)
from figure_style import (  # noqa: E402
    DOUBLE_COLUMN_MM, LAND_COLOR, MM_PER_INCH, SEQUENTIAL_CMAP, WATER_COLOR, apply_style,
    panel_letters, save_figure, write_caption,
)
from lake_river_surface import LAND_CODE, OCEAN_CODE  # noqa: E402
from merge import WATERDEPTH_NODATA_INT16  # noqa: E402

SEED = 42
N_CELLS = 24     # population cells per side
CELL_PX = 33     # 30 m pixels per population-cell side (990 m)
PIXEL_M = 30.0
CRS = "EPSG:32631"  # any metric CRS: the coast is synthetic
SLR_MM = np.arange(0, 1501, 250)
BASELINE_SLR_MM = 0
DESIGN_SLR_MM = 500
GROWTH_RATES = np.round(np.arange(-0.5, 1.5 + 1e-9, 0.1), 2)

# Storm tide above MSL: STORM_TIDE_M + GUMBEL_SCALE_M * ln(RP), m (RP100 2.4 m, RP1000 3.1 m).
STORM_TIDE_M = 1.0
GUMBEL_SCALE_M = 0.30
ATTENUATION_M_PER_KM = 0.10
# Protection standard (RP, years) per unit: 0 the northern half with the city, 1 the rural south.
UNIT_DESIGN_RP = {0: 100, 1: 10}

MEASURES = ["baseline", "protect", "retreat", "avoid", "protect_avoid"]
MEASURE_LABELS = {"baseline": "No adaptation", "protect": "Protect", "retreat": "Retreat", "avoid": "Avoid",
                  "protect_avoid": "Protect + avoid"}


def block_sum(arr: np.ndarray) -> np.ndarray:
    return arr.reshape(N_CELLS, CELL_PX, N_CELLS, CELL_PX).sum(axis=(1, 3), dtype="float64")


def to_pixels(cell_values: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(cell_values, CELL_PX, axis=0), CELL_PX, axis=1)


def storm_tide_m(rp: int) -> float:
    return 0.0 if rp == STATIC_RETURN_PERIOD else STORM_TIDE_M + GUMBEL_SCALE_M * np.log(rp)


@dataclass
class Coast:
    """Synthetic coast: elevation (m +MSL), sea mask, distance from the sea (m), protection unit per pixel."""

    z: np.ndarray
    sea: np.ndarray
    dist_m: np.ndarray
    unit: np.ndarray

    @property
    def land(self) -> np.ndarray:
        return ~self.sea


def build_coast(rng: np.random.Generator) -> Coast:
    """Build a west-facing coast with a dune ridge and a partly subsided delta basin in the north."""
    n = N_CELLS * CELL_PX
    rows, cols = np.mgrid[0:n, 0:n].astype("float64")
    sea = cols < 4.5 * CELL_PX + 25.0 * np.sin(rows / n * 3.0 * np.pi)  # crosses cells: partly-sea cells
    dist_m = ndimage.distance_transform_edt(~sea) * PIXEL_M
    noise = ndimage.gaussian_filter(rng.standard_normal((n, n)), sigma=25)
    noise *= 0.6 / noise.std()
    basin = -1.5 * np.exp(-(((rows - 0.3 * n) / (0.15 * n)) ** 2 + ((cols - 0.45 * n) / (0.15 * n)) ** 2))
    dune = 1.5 * np.exp(-((dist_m / 150.0) ** 2))
    # 0.5 m/km puts 28 % of the people in the RP100 floodplain at SLR 0 (Bangkok's design floodplain: 33 %).
    z = 0.5 + 0.5e-3 * dist_m + noise + basin + dune
    unit = np.where(rows < n // 2, 0, 1)
    return Coast(z=z, sea=sea, dist_m=dist_m, unit=unit)


def flood_depth_cm(coast: Coast, coast_level_m: float, static_level_m: float) -> np.ndarray:
    """Return the sea-connected depth (int16 cm, 0 dry and at sea) of an attenuated level.

    Level = max(static level, coast level - attenuation x distance), so every event floods at
    least the static flood and depth never falls as the coast level rises.
    """
    level = np.maximum(static_level_m, coast_level_m - ATTENUATION_M_PER_KM * coast.dist_m / 1000.0)
    wet = coast.land & (level > coast.z)
    labels, _ = ndimage.label(wet | coast.sea)
    connected = np.isin(labels, np.unique(labels[coast.sea])) & wet
    return np.where(connected, np.round((level - coast.z) * 100.0), 0).astype("int16")


def simulate_depths(coast: Coast, return_periods: list[int]) -> dict[tuple[int, int], np.ndarray]:
    depths = {}
    for slr_mm in SLR_MM:
        slr_m = slr_mm / 1000.0
        for rp in eai_return_periods(return_periods):
            depths[(rp, int(slr_mm))] = flood_depth_cm(coast, storm_tide_m(rp) + slr_m, slr_m)
    return depths


def build_population(rng: np.random.Generator, coast: Coast) -> np.ndarray:
    """Return people per ~1 km cell: lognormal background plus a city in the delta, scaled by land share."""
    rows, cols = np.mgrid[0:N_CELLS, 0:N_CELLS].astype("float64")
    background = rng.lognormal(mean=5.0, sigma=0.8, size=(N_CELLS, N_CELLS))
    city = 20000.0 * np.exp(-(((rows - 0.3 * N_CELLS) / (0.12 * N_CELLS)) ** 2
                              + ((cols - 0.4 * N_CELLS) / (0.12 * N_CELLS)) ** 2))
    return (background + city) * block_sum(coast.land) / CELL_PX ** 2


def design_depth(depths: dict, unit: np.ndarray, slr_mm: int) -> np.ndarray:
    out = np.zeros(unit.shape, dtype="int16")
    for u, rp in UNIT_DESIGN_RP.items():
        out = np.where(unit == u, depths[(rp, slr_mm)], out)
    return out


@dataclass
class DesignSums:
    """People per event key under one design run, from which every measure follows for any growth.

    defended: people with event depth > max(threshold, design depth). outside: people on safe
    pixels (design depth <= threshold) the event floods; outside_px: those pixels' count.
    outside_with_defence: `outside` also requiring event depth > the 2020 design depth.
    """

    defended: dict
    outside: dict
    outside_px: dict
    outside_with_defence: dict
    floodplain_people: float
    safe_px: int


def design_sums(depths: dict, density: np.ndarray, land: np.ndarray, d_design: np.ndarray,
                d_baseline: np.ndarray, thr_cm: int) -> DesignSums:
    floodplain = land & (d_design > thr_cm)
    safe = land & ~floodplain
    sums = DesignSums({}, {}, {}, {}, float(density[floodplain].sum()), int(safe.sum()))
    for key, d in depths.items():
        flooded_safe = safe & (d > thr_cm)
        sums.defended[key] = float(density[d > np.maximum(thr_cm, d_design)].sum())
        sums.outside[key] = float(density[flooded_safe].sum())
        sums.outside_px[key] = int(flooded_safe.sum())
        sums.outside_with_defence[key] = float(density[flooded_safe & (d > d_baseline)].sum())
    return sums


def pixel_rule_exposure(measure: str, base: DesignSums, design: DesignSums):
    """Return exposure(key, g) of `measure` under the 30 m rules (one country, people per event)."""
    share = design.floodplain_people / design.safe_px  # retreaters per safe land pixel

    def relocated(key):  # people on safe pixels after retreat, per unit growth
        return design.outside[key] + share * design.outside_px[key]

    def exposure(key, g):
        if measure == "baseline":
            return g * base.defended[key]
        if measure == "protect":
            return g * design.defended[key]
        if measure == "retreat":
            return g * relocated(key)
        existing = base.defended[key] if measure == "avoid" else design.defended[key]
        return min(g, 1.0) * existing + max(0.0, g - 1.0) * relocated(key)

    return exposure


def _slr_name(slr_mm: int) -> str:
    return f"SLR_{int(slr_mm)}"


def _write(path: Path, values: np.ndarray, res_m: float, nodata) -> Path:
    with rasterio.open(path, "w", driver="GTiff", height=values.shape[0], width=values.shape[1], count=1,
                       dtype=values.dtype, crs=CRS, nodata=nodata,
                       transform=Affine(res_m, 0, 500_000.0, 0, -res_m, 0.0)) as dst:
        dst.write(values, 1)
    return path


@dataclass
class ProductionCells:
    """Per-cell outputs of the production writers: people, land pixels, design floodplain, event bands."""

    pop: np.ndarray
    land_pixels: np.ndarray
    floodplain: np.ndarray
    bands: dict


def production_cells(coast: Coast, pop: np.ndarray, depths: dict, rps: list[int], thr_cm: int,
                     work: Path) -> ProductionCells:
    """Run the coast through the land, design-depth and exposure-fraction writers."""
    cell_m = CELL_PX * PIXEL_M
    pop_path = _write(work / "population.tif", pop.astype(np.float32), cell_m, -99999.0)
    unit_cells = coast.unit[::CELL_PX, ::CELL_PX].astype(np.int32) + 1  # geogunit ids 1, 2
    geo_path = _write(work / "geogunit.tif", unit_cells, cell_m, -1)
    mask = _write(work / "mask.tif", np.where(coast.sea, OCEAN_CODE, LAND_CODE).astype(np.uint8), PIXEL_M, None)
    event_paths = {key: _write(work / f"depth_{key[0]}_{key[1]}.tif", d, PIXEL_M, WATERDEPTH_NODATA_INT16)
                   for key, d in depths.items()}
    land_mask = work / "land_mask.tif"
    write_land_chunk(event_paths[(rps[0], 0)], mask, pop_path, land_mask, work / "land_grid.tif", block_size=256)
    design_rp = {u + 1: rp for u, rp in UNIT_DESIGN_RP.items()}
    designs = {}
    for slr_mm in (BASELINE_SLR_MM, DESIGN_SLR_MM):
        name = _slr_name(slr_mm)
        designs[name] = work / f"design_{name}.tif"
        write_design_depth_chunk({rp: event_paths[(rp, slr_mm)] for rp in rps}, geo_path, land_mask, pop_path,
                                 design_rp, min(rps), thr_cm, designs[name], work / f"floodplain_{name}.tif", 256)
    bands = {}
    for key, path in event_paths.items():
        write_exposure_fractions(path, designs, land_mask, pop_path, thr_cm, work / "fractions.tif", 256)
        bands[key] = read_bands(work / "fractions.tif")
    return ProductionCells(pop=pop, land_pixels=read_bands(work / "land_grid.tif")[LAND_PIXELS],
                           floodplain=read_bands(work / f"floodplain_{_slr_name(DESIGN_SLR_MM)}.tif")[FLOODPLAIN],
                           bands=bands)


def production_exposure(measure: str, cells: ProductionCells):
    """Return exposure(key, g) of `measure` from the production writers and formulas (one country)."""
    amount, capacity = retreat_amount_and_capacity(cells.pop, cells.floodplain, cells.land_pixels)
    share = amount.sum() / capacity.sum()
    base, design = _slr_name(BASELINE_SLR_MM), _slr_name(DESIGN_SLR_MM)

    def exposure(key, g):
        b = cells.bands[key]
        outside = b[outside_band(design)]
        if measure == "baseline":
            return g * protect_exposure(b[defended_band(base)], cells.pop).sum()
        if measure == "protect":
            return g * protect_exposure(b[defended_band(design)], cells.pop).sum()
        if measure == "retreat":
            return g * relocated_exposure(outside, cells.pop, cells.land_pixels, share).sum()
        existing = b[defended_band(base if measure == "avoid" else design)]
        return avoid_exposure(existing, outside, cells.pop, cells.land_pixels, share, g).sum()

    return exposure


def eai_matrix(exposure, return_periods: list[int]) -> np.ndarray:
    """Return EAI (people/yr) per (growth rate, SLR), integrated from the static flood at p = 1."""
    rps = eai_return_periods(return_periods)
    out = np.zeros((len(GROWTH_RATES), len(SLR_MM)))
    for gi, rate in enumerate(GROWTH_RATES):
        for si, slr in enumerate(SLR_MM):
            curve = np.array([[exposure((rp, int(slr)), 1.0 + rate) for rp in rps]])
            out[gi, si] = _trapezoid_eai(curve, rps)[0]
    return out


def run_checks(depths, rps, density, cells: ProductionCells, thr_cm, base, design,
               matrices) -> list[tuple[str, bool, str]]:
    checks = []
    ordered = eai_return_periods(rps)
    falls = sum(int((depths[(b, s)] < depths[(a, s)]).sum()) for s in SLR_MM for a, b in zip(ordered, ordered[1:]))
    falls += sum(int((depths[(rp, b)] < depths[(rp, a)]).sum()) for rp in ordered for a, b in zip(SLR_MM, SLR_MM[1:]))
    checks.append(("depth never falls with RP or SLR", falls == 0, f"{falls} pixel decreases"))

    gap = max(abs(float(density[d > thr_cm].sum()) - float((cells.bands[k][FLOODED] * cells.pop).sum()))
              / max(float(density[d > thr_cm].sum()), 1.0) for k, d in depths.items())
    checks.append(("undefended pixel sum == pop x production flooded band", gap < 1e-5, f"max rel diff {gap:.2e}"))

    for measure in MEASURES:
        a, b = matrices[("production", measure)], matrices[("pixel", measure)]
        gap = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1.0)))
        checks.append((f"{measure}: production == pixel count", gap < 1e-5, f"max rel diff {gap:.2e}"))

    excess = max(design.defended[k] - base.defended[k] for k in depths)
    checks.append(("protect <= baseline per event", excess <= 1e-9, f"max excess {excess:.2e}"))

    gap = max(abs(design.outside[k] - design.outside_with_defence[k]) for k in depths)
    checks.append(("retreat unchanged by keeping 2020 defences", gap < 1e-9, f"max |diff| {gap:.2e}"))

    no_growth = GROWTH_RATES <= 1e-9
    for measure, ref in (("avoid", "baseline"), ("protect_avoid", "protect")):
        a, b = matrices[("pixel", measure)][no_growth], matrices[("pixel", ref)][no_growth]
        gap = float(np.max(np.abs(a - b)))
        checks.append((f"{measure} == {ref} at growth <= 0", gap < 1e-6, f"max |diff| {gap:.2e}"))

    for measure in MEASURES:
        m = matrices[("pixel", measure)]
        drop = float(np.min(np.diff(m, axis=1)))
        checks.append((f"{measure} EAI never falls with SLR", drop >= -1e-9, f"min step {drop:,.1f} people/yr"))
        above = float(np.max(m - matrices[("pixel", "baseline")]))
        checks.append((f"{measure} <= baseline everywhere", above <= 1e-6, f"max excess {above:,.1f} people/yr"))
    return checks


def plot_setup(coast: Coast, pop: np.ndarray, depths: dict, thr_cm: int, out_path: Path) -> None:
    n = N_CELLS * CELL_PX
    km = n * PIXEL_M / 1000.0
    extent = [0, km, km, 0]
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COLUMN_MM / MM_PER_INCH, 2.6), sharey=True,
                             constrained_layout=True)

    ax = axes[0]
    z = np.ma.masked_where(coast.sea, coast.z)
    im = ax.imshow(z, extent=extent, cmap="cividis", vmin=-1.5, vmax=6.0)
    ax.imshow(np.ma.masked_where(~coast.sea, coast.sea), extent=extent, cmap=matplotlib.colors.ListedColormap([WATER_COLOR]))
    fig.colorbar(im, ax=ax, shrink=0.8, extend="both", label="Elevation (m +MSL)")
    panel_letters(ax, "a", fontsize=8)

    ax = axes[1]
    pop_masked = np.ma.masked_where(pop <= 0, pop)
    im = ax.imshow(pop_masked, extent=extent, cmap=SEQUENTIAL_CMAP, norm=matplotlib.colors.LogNorm(vmin=10, vmax=3e4))
    fig.colorbar(im, ax=ax, shrink=0.8, extend="both", label="People per cell (log scale)")
    panel_letters(ax, "b", fontsize=8)

    ax = axes[2]
    ax.imshow(np.where(coast.sea, 1, 0), extent=extent,
              cmap=matplotlib.colors.ListedColormap([LAND_COLOR, WATER_COLOR]))
    for slr, color in ((BASELINE_SLR_MM, "#E69F00"), (DESIGN_SLR_MM, "#0072B2")):
        fp = (design_depth(depths, coast.unit, slr) > thr_cm).astype(float)
        ax.contour(fp, levels=[0.5], colors=color, linewidths=0.8, extent=[0, km, 0, km], origin="upper")
    ax.axhline(km / 2, color="0.3", linestyle="--", linewidth=0.6)
    panel_letters(ax, "c", fontsize=8)

    for ax in axes:
        ax.set_xlabel("Distance east (km)")
    axes[0].set_ylabel("Distance south (km)")
    save_figure(fig, out_path)
    plt.close(fig)
    write_caption(out_path, [
        "The synthetic coast has a dune ridge, a partly subsided delta city in the protected north and a rural south.",
        "(a) Elevation (m +MSL) on 30 m pixels; the sea is blue.",
        "(b) Population per ~1 km cell; partly-sea cells hold fewer people (scaled by land share).",
        f"(c) Design floodplains (design depth > {thr_cm} cm): orange at SLR 0 (2020 protection), blue at "
        f"SLR {DESIGN_SLR_MM / 1000:.1f} m (adaptation design). Dashed: unit border, RP{UNIT_DESIGN_RP[0]} "
        f"north, RP{UNIT_DESIGN_RP[1]} south.",
        "Axes in km on a local grid; no CRS.",
    ])


def plot_embers(matrices: dict, out_path: Path) -> None:
    slr_m = SLR_MM / 1000.0
    gr = GROWTH_RATES * 100.0
    vmax = max(float(matrices[("production", m)].max()) for m in MEASURES) / 1000.0
    levels = np.linspace(0, vmax, 7)[1:-1]
    fig, axes = plt.subplots(1, 5, figsize=(DOUBLE_COLUMN_MM / MM_PER_INCH, 2.3), sharey=True,
                             constrained_layout=True)
    im = None
    for ax, (letter, measure) in zip(axes, zip("abcde", MEASURES)):
        m = matrices[("production", measure)] / 1000.0
        im = ax.pcolormesh(slr_m, gr, m, cmap=SEQUENTIAL_CMAP, vmin=0, vmax=vmax, shading="gouraud")
        ax.contour(slr_m, gr, m, levels=levels, colors="w", linewidths=0.5)
        ax.axhline(0.0, color="0.6", linestyle="--", linewidth=0.5)
        ax.set_xlabel("SLR (m)")
        panel_letters(ax, letter, fontsize=8, label=MEASURE_LABELS[measure])
    axes[0].set_ylabel("Population change (%)")
    fig.colorbar(im, ax=axes, shrink=0.9, label="EAI (thousand people/yr)")
    save_figure(fig, out_path)
    plt.close(fig)
    write_caption(out_path, [
        "Under the 30 m rules every measure lowers exposure below no adaptation, retreat most at high SLR.",
        "Expected annual exposed population per SLR and population change on the synthetic coast (design SLR "
        f"{DESIGN_SLR_MM / 1000:.1f} m); one colour scale for all panels, white isolines at equal steps.",
        "Dashed grey: 2020 population. Avoid and protect + avoid equal no adaptation and protect below it.",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[2] / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--out-dir", default=None,
                        help="output directory (default: {investigations_root}/adaptation_measures/pixel_rules)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = (Path(args.out_dir) if args.out_dir
               else Path(cfg["paths"]["investigations_root"]) / "adaptation_measures" / "pixel_rules")
    retry_transient_io(out_dir.mkdir, parents=True, exist_ok=True)
    rps = [int(rp) for rp in cfg["boundary_conditions"]["return_periods"]]
    thr_cm = int(round(float(cfg["exposure"]["exceedance_threshold_m"]) * 100))

    rng = np.random.default_rng(SEED)
    coast = build_coast(rng)
    pop = build_population(rng, coast)
    depths = simulate_depths(coast, rps)
    n_land = block_sum(coast.land)
    density = np.where(coast.land, to_pixels(np.divide(pop, n_land, out=np.zeros_like(pop), where=n_land > 0)), 0.0)

    d_base = design_depth(depths, coast.unit, BASELINE_SLR_MM)
    d_design = design_depth(depths, coast.unit, DESIGN_SLR_MM)
    base = design_sums(depths, density, coast.land, d_base, d_base, thr_cm)
    design = design_sums(depths, density, coast.land, d_design, d_base, thr_cm)

    with tempfile.TemporaryDirectory() as work:
        cells = production_cells(coast, pop, depths, rps, thr_cm, Path(work))

    matrices = {}
    for measure in MEASURES:
        matrices[("pixel", measure)] = eai_matrix(pixel_rule_exposure(measure, base, design), rps)
        matrices[("production", measure)] = eai_matrix(production_exposure(measure, cells), rps)

    print(f"Population {pop.sum():,.0f}; {int(coast.land.sum()):,} land pixels; threshold {thr_cm} cm; "
          f"RPs {rps}; design SLR {DESIGN_SLR_MM} mm; units {UNIT_DESIGN_RP}")
    print(f"Retreat moves {design.floodplain_people:,.0f} people "
          f"({design.floodplain_people / pop.sum():.1%}) out of the design floodplain")
    print("\nChecks:")
    checks = run_checks(depths, rps, density, cells, thr_cm, base, design, matrices)
    for name, ok, detail in checks:
        print(f"  {'OK  ' if ok else 'FAIL'} {name}: {detail}")

    g0 = int(np.argmin(np.abs(GROWTH_RATES)))
    g50 = int(np.argmin(np.abs(GROWTH_RATES - 0.5)))
    print("\nEAI (people/yr), production rules, at 2020 population and +50 % growth:")
    for measure in MEASURES:
        row = "".join(f"{matrices[('production', measure)][gi, si]:>12,.0f}"
                      for si, slr in enumerate(SLR_MM) if slr % 500 == 0 for gi in (g0, g50))
        print(f"  {measure:<14}{row}")

    apply_style()
    plot_setup(coast, pop, depths, thr_cm, out_dir / "pixel_rules_setup")
    plot_embers(matrices, out_dir / "pixel_rules_embers")
    print(f"\nFigures in {out_dir}")
    if not all(ok for _, ok, _ in checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
