"""Plot when each country's EAI exceeds a fixed number of people, per SSP and strategy.

Per country: left, the SLR x population-change space with one EAI = threshold isoline per
strategy (line style) and each SSP's median pathway (colour) at its land-motion-equivalent level
(`pathways.CountryEAI.equivalent_level`, weighted on the no-adaptation classes); right, the crossing year per
strategy, marker = p50 SLR on the reference population variant, bar = SLR p17-p83 range,
">" at the right edge = not reached by to_year. EAI along a pathway: bilinear
interpolation, linearly extrapolated in the population direction outside the matrix.
No legend by design (read off row labels and caption).

Config (visualization.tipping_points):
    countries:                [VNM, NLD, NGA]
    eai_threshold:            1000000      # people per year
    per_country_eai_threshold: {}           # e.g. {NLD: 100000}
    design_intensity:         SLR_1000     # adaptation design the strategies use
    strategies:               [baseline, protect, avoid, retreat, protect_avoid]

Usage:
    python analysis/plot_tipping_points.py --config snakemake_workflow/config/config.yml \\
        --exposure-dir <merged_results>/exposure [--out-dir <figures>]
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import LAST_SSP_YEAR, _first_crossing, _growth_matrix_path  # noqa: E402
from config_utils import load_config, load_data_catalog, retry_transient_io  # noqa: E402
from land_motion import PERCENTILE_BOUND  # noqa: E402
from pathways import CountryEAI, matrix_interpolator, slr_pathway  # noqa: E402
from population_extension import extend_growth_factors  # noqa: E402
from population_growth import (  # noqa: E402
    GROWTH_COLUMN, _build_name_to_iso, growth_basis, interpolate_growth_factor,
    load_ssp_growth_factors,
)
from analysis_figures import (  # noqa: E402
    _DEFAULT_SSP_LINESTYLES, build_growth_matrix_from_grid, load_growth_matrix_csv,
    load_slr_trajectories,
)

# "A + R": a future avoid + retreat strategy
STRATEGY_ABBREV = {"baseline": "B", "avoid": "A", "protect": "P", "retreat": "R", "protect_avoid": "P + A",
                   "avoid_retreat": "A + R"}
# Colour is reserved for SSPs, so strategies differ by line style / marker.
STRATEGY_STYLES = {"baseline": "-", "protect": "--", "avoid": ":", "retreat": "-.",
                   "protect_avoid": (0, (8, 2, 1, 2, 1, 2))}
STRATEGY_MARKERS = {"baseline": "o", "protect": "s", "avoid": "^", "retreat": "D",
                    "protect_avoid": "P", "avoid_retreat": "X"}


def main() -> None:
    """Write tipping_points.png and tipping_points.csv to --out-dir."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--exposure-dir", required=True, help="directory with exposure_*_growth_matrix.csv files")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    viz = cfg["visualization"]
    tp = viz["tipping_points"]
    countries = tp["countries"]
    default_thr = float(tp["eai_threshold"])
    thr_by_iso = {k: float(v) for k, v in (tp["per_country_eai_threshold"] or {}).items()}
    design = tp["design_intensity"]
    exp_dir = Path(args.exposure_dir)
    strategies = [s for s in tp["strategies"]
                  if _growth_matrix_path(exp_dir, s, design).exists()]
    out_dir = Path(args.out_dir or viz["output_dir"])
    retry_transient_io(out_dir.mkdir, parents=True, exist_ok=True)

    s_colors = viz["ssp_colors"]

    traj = load_slr_trajectories(viz["slr_trajectories_csv"])
    ssps = [s for s in tp["ssps"]
            if all(f"{s}_{p}" in traj.columns for p in ("p17", "p50", "p83"))]
    to_year = min(int(tp["to_year"]), int(traj.index.max()))
    years = np.arange(2020, to_year + 1)
    i2100 = int(min(LAST_SSP_YEAR, to_year) - years[0])
    slr_paths = {(s, p): slr_pathway(traj, f"{s}_{p}", years) for s in ssps for p in ("p17", "p50", "p83")}  # mm

    catalog = load_data_catalog(cfg)
    growth_df = load_ssp_growth_factors(Path(catalog.get_source("ssp_population_growth_factors").path))
    variants = (viz["extended_pathways"]["variants"] if to_year > LAST_SSP_YEAR else None) \
        or {"ssp": {"mode": "constant", "label": "SSP"}}
    ext = {v: extend_growth_factors(growth_df, spec, to_year=to_year) for v, spec in variants.items()}
    v0 = next(iter(variants))  # reference variant for the markers
    iso_to_name = {v: k for k, v in _build_name_to_iso().items()}

    grids = {s: load_growth_matrix_csv(_growth_matrix_path(exp_dir, s, design)) for s in strategies}
    # The threshold contours lie on the levels without land motion; the pathways are drawn at their
    # land-motion-equivalent level, so a pathway meets a contour about when that strategy tips.
    line_grid = grids.get("baseline") or load_growth_matrix_csv(_growth_matrix_path(exp_dir, "baseline", design))
    planes = {s: load_growth_matrix_csv(exp_dir / f"exposure_{'baseline' if s == 'baseline' else f'{s}_{design}'}"
                                                  "_growth_matrix.csv") for s in strategies}

    fs = 11
    height = 4.0 * len(countries) + 1.6
    fig, axes = plt.subplots(len(countries), 2, figsize=(15, height), sharex="col",
                             gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.12, "hspace": 0.05}, squeeze=False)
    fig.subplots_adjust(left=0.1, right=0.98, top=1 - 0.1 / height, bottom=0.5 / height)
    rows = []
    for r, iso in enumerate(countries):
        thr = thr_by_iso.get(iso, default_thr)
        ax_l, ax_r = axes[r]
        growth_paths = {(s, v): np.array([interpolate_growth_factor(ext[v], s, iso, int(y), 1.0) for y in years]) - 1.0
                        for s in ssps for v in variants}  # fraction
        g_lo = min(-0.5, min(p.min() for p in growth_paths.values()) - 0.05)
        g_hi = max(1.5, max(p.max() for p in growth_paths.values()) + 0.05)
        g_dense = np.linspace(g_lo, g_hi, 121)
        line_eai = CountryEAI(line_grid, iso)
        line_x = {(s, v): line_eai.equivalent_level(slr_paths[(s, "p50")], growth_paths[(s, v)], years)
                  for s in ssps for v in variants}  # mm

        crossings: dict[tuple[str, str], dict[tuple[str, str], float | None]] = {}
        for k, strat in enumerate(strategies):
            eai_grid, slr_mm, growth_fracs = planes[strat]
            if iso not in eai_grid.index:
                continue
            matrix = build_growth_matrix_from_grid(eai_grid.loc[[iso]], slr_mm, growth_fracs)
            interp = matrix_interpolator(matrix, slr_mm, growth_fracs)
            evaluator = CountryEAI(grids[strat], iso)
            gg, ss = np.meshgrid(g_dense, slr_mm, indexing="ij")
            dense = np.clip(interp(np.column_stack([gg.ravel(), ss.ravel()])).reshape(gg.shape), 0.0, None)
            if dense.max() >= thr:
                ax_l.contour(np.array(slr_mm) / 1000.0, g_dense * 100.0, dense, levels=[thr],
                             colors="k", linewidths=1.8, linestyles=[STRATEGY_STYLES.get(strat, "-")])
            for ssp in ssps:
                yrs = {}
                for v in variants:
                    for p, bound in PERCENTILE_BOUND.items():
                        eai = evaluator.along(slr_paths[(ssp, p)], growth_paths[(ssp, v)], years, bound,
                                              slr_paths[(ssp, "p50")])
                        yrs[(v, p)] = _first_crossing(eai, thr, years)
                    rows.append({"ISO": iso, "threshold": thr, "strategy": strat, "design_intensity": design,
                                 "ssp": ssp, GROWTH_COLUMN: growth_basis(growth_df, ssp, [iso]), "population_after_2100": v,
                                 **{f"year_{p}": yrs[(v, p)] for p in ("p17", "p50", "p83")}})
                    t = yrs[(v, "p50")]
                    if t is not None and v == v0:
                        ax_l.plot(np.interp(t, years, line_x[(ssp, v)]) / 1000.0,
                                  np.interp(t, years, growth_paths[(ssp, v)]) * 100.0,
                                  STRATEGY_MARKERS.get(strat, "o"), ms=14,
                                  mfc="w", mec=s_colors.get(ssp, "grey"), mew=2.6, zorder=7)
                crossings[(strat, ssp)] = yrs

        for ssp in ssps:
            c = s_colors.get(ssp, "grey")
            ls = _DEFAULT_SSP_LINESTYLES.get(ssp, "-")  # colour is never the only SSP cue (section 9)
            x = line_x[(ssp, v0)] / 1000.0
            y = growth_paths[(ssp, v0)] * 100.0
            ax_l.plot(x[:i2100 + 1], y[:i2100 + 1], linestyle=ls, color=c, lw=2.5, zorder=5)
            if to_year > LAST_SSP_YEAR:
                # Band edges: the variants ending lowest and highest, each at its own x.
                ends = sorted(variants, key=lambda v: growth_paths[(ssp, v)][-1])
                for v in {ends[0], ends[-1]}:
                    ax_l.plot(line_x[(ssp, v)][i2100:] / 1000.0, growth_paths[(ssp, v)][i2100:] * 100.0,
                              linestyle=ls, color=c, lw=0.8, zorder=4)
                yv = np.vstack([growth_paths[(ssp, v)][i2100:] for v in variants]) * 100.0
                ax_l.fill_between(x[i2100:], yv.min(axis=0), yv.max(axis=0), color=c, alpha=0.25, lw=0, zorder=4)
        ax_l.axhline(0, color="k", lw=0.8, ls="--", alpha=0.5)
        ax_l.set_xlim(0, 1.5)
        ax_l.set_ylim(g_lo * 100.0, g_hi * 100.0)
        ax_l.grid(alpha=0.25)
        ax_l.set_ylabel("Population change\nrelative to 2020 (%)", fontsize=fs)
        ax_l.annotate(iso_to_name.get(iso, iso), xy=(0, 0.5), xycoords="axes fraction", xytext=(-72, 0),
                      textcoords="offset points", rotation=90, ha="center", va="center", fontsize=fs + 3,
                      fontweight="bold")
        ax_l.text(0.98, 0.96, f"tipping point: EAI = {thr:,.0f} people/yr", transform=ax_l.transAxes,
                  ha="right", va="top", fontsize=fs, bbox=dict(facecolor="white", edgecolor="0.6", alpha=0.9, pad=3))
        if r == len(countries) - 1:
            ax_l.set_xlabel("Global mean sea-level rise without land motion (m)", fontsize=fs)

        offsets = np.linspace(-0.25, 0.25, len(ssps)) if len(ssps) > 1 else np.zeros(1)
        x_end = float(to_year)
        for k, strat in enumerate(strategies):
            for ssp, off in zip(ssps, offsets):
                yrs = crossings.get((strat, ssp))
                if not yrs:
                    continue
                c = s_colors.get(ssp, "grey")
                ls = _DEFAULT_SSP_LINESTYLES.get(ssp, "-")  # colour is never the only SSP cue (section 9)
                yk = k + off
                # Bar spans SLR p17-p83 x all population variants.
                all_y = [t for t in yrs.values() if t is not None]
                if all_y:
                    open_end = any(t is None for t in yrs.values())
                    ax_r.plot([min(all_y), x_end if open_end else max(all_y)], [yk, yk], linestyle=ls, color=c,
                              lw=2.5, solid_capstyle="butt")
                    if open_end:
                        ax_r.plot(x_end, yk, ">", color=c, ms=9)
                if yrs[(v0, "p50")] is not None:
                    ax_r.plot(yrs[(v0, "p50")], yk, STRATEGY_MARKERS.get(strat, "o"), color=c, ms=12,
                              mec="k", mew=0.8, zorder=5)
                elif not all_y:
                    ax_r.plot(x_end, yk, ">", mfc="none", mec=c, ms=10)
        if to_year > LAST_SSP_YEAR:
            ax_r.axvline(LAST_SSP_YEAR, color="0.4", lw=0.8, ls=":")
        ax_r.set_yticks(range(len(strategies)))
        ax_r.set_yticklabels([STRATEGY_ABBREV.get(s, s) for s in strategies], fontsize=fs + 2, fontweight="bold")
        ax_r.set_ylim(len(strategies) - 0.5, -0.5)
        ax_r.set_xlim(2020, to_year + 3)
        ax_r.grid(axis="x", alpha=0.3)
        if r == len(countries) - 1:
            ax_r.set_xlabel("Year EAI first exceeds the tipping point", fontsize=fs)

    out_png = out_dir / "tipping_points.png"
    fig.savefig(out_png, dpi=int(viz["dpi"]), bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out_dir / "tipping_points.csv", index=False)
    print(f"Written: {out_png} and tipping_points.csv")


if __name__ == "__main__":
    main()
