"""Sense-check the production adaptation exposure rules on a synthetic 100 x 100 exposure grid.

Standalone diagnostic (not in the DAG). Each exposure cell holds 10 x 10 fine pixels whose depths
run through `exposure_fractions.write_exposure_fractions`; the measures use the production
formulas. EAI is the exposure at one severity level per SLR step (no RP integration); the whole
grid is one country.

Usage:
    python studies/adaptation_measures/validate_adaptation_measures.py [--config <config.yml>] [--out-dir <dir>]
"""

import argparse
import sys
import tempfile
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
    avoid_exposure, protect_exposure, relocated_exposure, retreat_amount_and_capacity,
)
from exposure_fractions import (  # noqa: E402
    FLOODED, defended_band, outside_band, read_bands, write_exposure_fractions, write_land_chunk,
)
from lake_river_surface import LAND_CODE  # noqa: E402
from merge import WATERDEPTH_NODATA_INT16  # noqa: E402
from analysis_figures import plot_burning_ember  # noqa: E402

GRID_SIZE = 100
SUB = 10  # fine pixels per exposure cell side
SEED = 42
N_SEVERITY = 31  # 50 mm SLR steps: smooth isolines
SLR_MM = np.linspace(0, 1500, N_SEVERITY)
GROWTH_RATES = np.arange(-0.5, 1.5 + 1e-9, 0.1)
THRESHOLD_CM = 10

# Ground rises inland from the coast (column 0) with smoothed relief; a flood level of
# BASE_LEVEL_M + SLR floods inland as sea level rises.
COAST_SLOPE_M_PER_PX = 0.0025
RELIEF_M, RELIEF_SIGMA_PX = 0.8, 25.0
BASE_LEVEL_M = 0.3
# The design run of protect, retreat and avoid is the flood at this severity level (SLR_MM[10] = 0.5 m);
# the baseline has no defence.
DESIGN_LEVEL = 10
NO_DEFENCE, DESIGN = "none", "design"

# Illustrative tipping point (people): white on the colour scale, blue below, increasingly red above.
TIPPING_POINT = 150_000.0
# Exposure scales multiplicatively with growth, so isolines and colours are logarithmic: an isoline
# at every factor CONTOUR_RATIO, one of them on the tipping point; values below COLOR_FLOOR (fully
# protected panels at 0) take the darkest blue.
CONTOUR_RATIO = np.sqrt(2.0)
COLOR_FLOOR = TIPPING_POINT / 8.0

MEASURES = ["baseline", "protect", "avoid", "retreat", "protect_avoid"]
MODES = ["SLR driven", "Population driven", "Mixed drivers"]

FIGURE_ROWS = [("Population driven", "Population driven"), ("SLR driven", "SLR driven"),
               ("Mixed drivers", "Combination driven")]
FIGURE_COLUMNS = {"baseline": "No adaptation", "protect": "Protect", "avoid": "Avoid", "retreat": "Retreat",
                  "protect_avoid": "Protect + Avoid"}


def generate_population(rng: np.random.Generator) -> np.ndarray:
    """Generate the fixed lognormal population grid shared by every panel."""
    return rng.lognormal(mean=3.0, sigma=1.0, size=(GRID_SIZE, GRID_SIZE))


def generate_elevation(rng: np.random.Generator) -> np.ndarray:
    """Generate fine-pixel ground elevation (m), rising inland with smoothed relief."""
    n = GRID_SIZE * SUB
    relief = ndimage.gaussian_filter(rng.standard_normal((n, n)), RELIEF_SIGMA_PX)
    relief *= RELIEF_M / relief.std()
    return COAST_SLOPE_M_PER_PX * np.arange(n)[None, :] + relief


def depth_cm(elevation_m: np.ndarray, severity: int) -> np.ndarray:
    level_m = BASE_LEVEL_M + SLR_MM[severity] / 1000.0
    return np.clip(np.round((level_m - elevation_m) * 100.0), 0, None).astype(np.int16)


def _write(path: Path, values: np.ndarray, res_deg: float, nodata) -> Path:
    with rasterio.open(path, "w", driver="GTiff", height=values.shape[0], width=values.shape[1], count=1,
                       dtype=values.dtype, crs="EPSG:4326", nodata=nodata,
                       transform=Affine(res_deg, 0, 0.0, 0, -res_deg, 0.5)) as dst:
        dst.write(values, 1)
    return path


def exposure_bands(elevation_m: np.ndarray, population: np.ndarray, work: Path) -> tuple[list[dict], np.ndarray]:
    """Write every severity's exposure fractions through the production writers; return bands and land pixels."""
    cell_deg = 1 / 120
    pop_path = _write(work / "population.tif", population.astype(np.float32), cell_deg, -99999.0)
    fine_deg = cell_deg / SUB
    mask = _write(work / "mask.tif", np.full(elevation_m.shape, LAND_CODE, np.uint8), fine_deg, None)
    events = [_write(work / f"depth_{s}.tif", depth_cm(elevation_m, s), fine_deg, WATERDEPTH_NODATA_INT16)
              for s in range(N_SEVERITY)]
    designs = {NO_DEFENCE: _write(work / "no_defence.tif", np.zeros(elevation_m.shape, np.int16), fine_deg,
                                  WATERDEPTH_NODATA_INT16),
               DESIGN: events[DESIGN_LEVEL]}
    write_land_chunk(events[0], mask, pop_path, work / "land_mask.tif", work / "land_grid.tif", block_size=512)
    bands = []
    for s, event in enumerate(events):
        write_exposure_fractions(event, designs, work / "land_mask.tif", pop_path, THRESHOLD_CM,
                                 work / f"fractions_{s}.tif", block_size=512)
        bands.append(read_bands(work / f"fractions_{s}.tif"))
    return bands, read_bands(work / "land_grid.tif")["land_pixels"]


def compute_eai_matrix(
    measure: str, mode: str, bands: list[dict], population: np.ndarray, land_pixels: np.ndarray,
) -> np.ndarray:
    """Compute the (n_growth, n_severity) EAI matrix for one (measure, mode) panel.

    baseline/protect/retreat are linear in growth, so they are scaled from growth 1; avoid and
    protect + avoid are recomputed per growth. SLR driven: growth 1 everywhere, so avoid ==
    baseline, protect + avoid == protect. Population driven: severity pinned to level 0.
    """
    growth_factors = np.ones(len(GROWTH_RATES)) if mode == "SLR driven" else 1.0 + GROWTH_RATES
    floodplain = bands[DESIGN_LEVEL][FLOODED]
    amount, capacity = retreat_amount_and_capacity(population, floodplain, land_pixels)
    share = amount.sum() / capacity.sum()
    matrix = np.zeros((len(GROWTH_RATES), N_SEVERITY))
    for s in range(N_SEVERITY):
        b = bands[0] if mode == "Population driven" else bands[s]
        outside = b[outside_band(DESIGN)]
        if measure in ("baseline", "protect"):
            design = NO_DEFENCE if measure == "baseline" else DESIGN
            matrix[:, s] = protect_exposure(b[defended_band(design)], population).sum() * growth_factors
        elif measure == "retreat":
            matrix[:, s] = relocated_exposure(outside, population, land_pixels, share).sum() * growth_factors
        else:
            existing = b[defended_band(NO_DEFENCE if measure == "avoid" else DESIGN)]
            matrix[:, s] = [avoid_exposure(existing, outside, population, land_pixels, share, g).sum()
                            for g in growth_factors]
    return matrix


def plot_conceptual_grid(
    matrices: dict[tuple[str, str], np.ndarray], out_path: Path,
    vmin: float, vcenter: float, vmax: float, contour_levels: np.ndarray,
) -> None:
    """Plot all 15 panels as one unnumbered manuscript figure (.png and .pdf)."""
    import matplotlib.colors as mcolors

    slr_x = SLR_MM / 1000.0
    gr_y = GROWTH_RATES * 100.0
    extent = [slr_x[0], slr_x[-1], gr_y[0], gr_y[-1]]
    norm = mcolors.TwoSlopeNorm(vmin=np.log10(vmin), vcenter=np.log10(vcenter), vmax=np.log10(vmax))

    fig, axes = plt.subplots(len(FIGURE_ROWS), len(FIGURE_COLUMNS), figsize=(21, 11.5),
                             sharex=True, sharey=True, gridspec_kw={"hspace": 0.12, "wspace": 0.08})
    im = None
    for r, (mode, row_label) in enumerate(FIGURE_ROWS):
        for c, (measure, col_label) in enumerate(FIGURE_COLUMNS.items()):
            ax = axes[r, c]
            matrix = matrices[(mode, measure)]
            log_matrix = np.log10(np.maximum(matrix, vmin))
            im = ax.imshow(log_matrix, origin="lower", aspect="auto", extent=extent, cmap="RdBu_r", norm=norm,
                           interpolation="bilinear")
            levels = contour_levels[(contour_levels > matrix.min()) & (contour_levels < matrix.max())]
            if levels.size:
                # Below the floor exposure drops to 0 within one SLR step: masked, so no wall of isolines.
                ax.contour(slr_x, gr_y, np.ma.masked_less(np.log10(np.maximum(matrix, 1.0)), np.log10(vmin)),
                           levels=np.log10(levels), colors="k", linewidths=1.0, alpha=0.7)
            ax.axhline(0.0, color="0.25", linestyle="--", linewidth=1.0)
            ax.set_xticks([])
            ax.set_yticks([0.0])
            ax.set_yticklabels(["0"])
            ax.tick_params(axis="y", labelsize=16, length=5)
            if r == 0:
                ax.set_title(col_label, fontsize=20, fontweight="bold", pad=12)
            if r == len(FIGURE_ROWS) - 1:
                ax.set_xlabel("Sea level rise →", fontsize=17)
            if c == 0:
                ax.set_ylabel("← Population change →", fontsize=17)
                ax.annotate(row_label, xy=(0, 0.5), xycoords="axes fraction", xytext=(-62, 0),
                            textcoords="offset points", rotation=90, ha="right", va="center",
                            fontsize=20, fontweight="bold")

    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cbar.ax.set_yscale("linear")  # bar length proportional to people, not two equal halves
    cbar.set_ticks([])
    cbar.set_label("Expected annual impact (people)", fontsize=17)
    cbar.ax.text(0.5, -0.015, "lower", transform=cbar.ax.transAxes, ha="center", va="top", fontsize=15)
    cbar.ax.text(0.5, 1.015, "higher", transform=cbar.ax.transAxes, ha="center", va="bottom", fontsize=15)

    for suffix in (".png", ".pdf"):
        fig.savefig(out_path.with_suffix(suffix), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nManuscript figure: {out_path.with_suffix('.png')} (+ .pdf)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[2] / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--out-dir", default=None,
                        help="output directory (default: {investigations_root}/adaptation_measures)")
    args = parser.parse_args()

    out_dir = (Path(args.out_dir) if args.out_dir
               else Path(load_config(args.config)["paths"]["investigations_root"]) / "adaptation_measures")
    retry_transient_io(out_dir.mkdir, parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    population = generate_population(rng)
    elevation_m = generate_elevation(rng)
    with tempfile.TemporaryDirectory() as work:
        bands, land_pixels = exposure_bands(elevation_m, population, Path(work))

    print("Flooded land share / exposed people (no defence) per severity level:")
    for s, b in list(enumerate(bands))[::5]:
        print(f"  severity {s} (SLR={SLR_MM[s]:.0f}mm): {b[FLOODED].mean():.1%} of land, "
              f"{(b[FLOODED] * population).sum():,.0f} people")

    matrices: dict[tuple[str, str], np.ndarray] = {}
    for mode in MODES:
        for measure in MEASURES:
            matrices[(mode, measure)] = compute_eai_matrix(measure, mode, bands, population, land_pixels)

    print("\nSense-check numbers (max-severity, max-growth corner):")
    for mode in MODES:
        row = {m: matrices[(mode, m)][-1, -1] for m in MEASURES}
        print(f"  {mode}: " + ", ".join(f"{m}={v:,.0f}" for m, v in row.items()))

    print("\nInvariant: baseline >= every adaptation measure, everywhere:")
    all_ok = True
    for mode in MODES:
        baseline = matrices[(mode, "baseline")]
        for measure in ("protect", "avoid", "retreat", "protect_avoid"):
            diff = matrices[(mode, measure)] - baseline
            ok = bool(np.all(diff <= 1e-6))
            all_ok &= ok
            status = "OK" if ok else f"VIOLATED (max excess={float(diff.max()):,.1f})"
            print(f"  {mode} / {measure} <= baseline: {status}")
    print("  ALL PASS" if all_ok else "  SOME INVARIANTS VIOLATED - see above")

    print("\nInvariant: at growth <= 0, avoid == baseline and protect + avoid == protect:")
    no_growth = GROWTH_RATES <= 1e-9
    for mode in MODES:
        rows = np.ones(len(GROWTH_RATES), dtype=bool) if mode == "SLR driven" else no_growth
        for measure, ref in (("avoid", "baseline"), ("protect_avoid", "protect")):
            a, b = matrices[(mode, measure)][rows], matrices[(mode, ref)][rows]
            rel = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-9)))
            ok = rel < 1e-9
            all_ok &= ok
            print(f"  {mode} / {measure} == {ref}: {'OK' if ok else f'VIOLATED (max rel diff {rel:.2%})'}")
    print("  ALL PASS" if all_ok else "  SOME INVARIANTS VIOLATED - see above")

    # One colour scale and one set of isolines for every panel: COLOR_FLOOR to the largest panel
    # value (nothing saturates), white at the tipping point.
    diverging_center = TIPPING_POINT
    data_max = max(float(m.max()) for m in matrices.values())
    global_vmax = max(np.ceil(data_max / 1000.0) * 1000.0, diverging_center + 1000.0)
    diverging_vmin = COLOR_FLOOR
    k = np.arange(np.floor(np.log(COLOR_FLOOR / diverging_center) / np.log(CONTOUR_RATIO)),
                  np.ceil(np.log(data_max / diverging_center) / np.log(CONTOUR_RATIO)) + 1)
    contour_levels = diverging_center * CONTOUR_RATIO ** k
    print(
        f"\nShared colour scale: log, floor={diverging_vmin:,.0f}, white={diverging_center:,.0f}, "
        f"vmax={global_vmax:,.0f}; isolines at x{CONTOUR_RATIO:.2f} steps"
    )

    for mode in MODES:
        for measure in MEASURES:
            safe_mode = mode.replace(" ", "_")
            out_path = out_dir / f"validation_{safe_mode}_{measure}.png"
            matrix = matrices[(mode, measure)]
            fig = plot_burning_ember(
                matrix, SLR_MM, GROWTH_RATES,
                title=f"{mode} — {measure}",
                vmax=global_vmax, dpi=150, figsize=(7, 5.5),
                fontsize=13,
                diverging_center=diverging_center,
                diverging_vmin=diverging_vmin,
                contour_levels=contour_levels[(contour_levels > matrix.min()) & (contour_levels < matrix.max())],
            )
            fig.savefig(out_path, bbox_inches="tight")
            plt.close(fig)
            print(f"  wrote {out_path.name}")

    plot_conceptual_grid(matrices, out_dir / "validation_grid_5x3.png",
                         vmin=diverging_vmin, vcenter=diverging_center, vmax=global_vmax,
                         contour_levels=contour_levels)


if __name__ == "__main__":
    main()
