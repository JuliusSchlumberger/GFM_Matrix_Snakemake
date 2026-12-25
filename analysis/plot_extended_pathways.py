"""Plot SSP pathways continued beyond 2100 through the scenario-neutral growth matrices.

SLR: AR6 median trajectories (to 2150). Population: IIASA SSP projections to 2100, then
illustrative continuation variants (src/population_extension.py; assumptions, not
projections). EAI along a pathway: src/pathways.py (bilinear interpolation, linear
extrapolation outside the matrix). extended_pathways.csv holds EAI every 5 years;
ember_extended_pathways.png only with extended_pathways.ember: true, its pathways drawn at their
land-motion-equivalent level (`pathways.CountryEAI.equivalent_level`).

Usage:
    python analysis/plot_extended_pathways.py --config snakemake_workflow/config/config.yml \\
        --exposure-dir <merged_results>/exposure [--out-dir <figures>]
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import LAST_SSP_YEAR, _people, _strategy_name  # noqa: E402
from config_utils import load_config, load_data_catalog, retry_transient_io  # noqa: E402
from land_motion import land_motion_matrix_name  # noqa: E402
from pathways import CountryEAI, slr_pathway  # noqa: E402
from population_extension import extend_growth_factors  # noqa: E402
from population_growth import (  # noqa: E402
    GROWTH_COLUMN, _build_name_to_iso, growth_basis, interpolate_growth_factor,
    load_ssp_growth_factors,
)
from analysis_figures import (  # noqa: E402
    CONTINENTS, build_growth_matrix_from_grid, draw_ember_panel, iso_to_continent, load_growth_matrix_csv,
    load_slr_trajectories, ssp_rcp_label,
)
from figure_style import (  # noqa: E402
    DOUBLE_COLUMN_MM, MM_PER_INCH, apply_style, panel_letters, save_figure, write_caption,
)

VARIANT_STYLES = ["--", ":", "-."]
PROJECTION_LINESTYLE = "--"


def _nice_vmax(top: float, n: int) -> float:
    raw = max(top, 1.0) / n
    mag = 10.0 ** np.floor(np.log10(raw))
    return n * min(k * mag for k in (1, 2, 2.5, 5, 10) if k * mag >= raw)


def main() -> None:
    """Write extended_pathways.csv and the extended-pathway figures to --out-dir."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--exposure-dir", required=True, help="directory with exposure_*_growth_matrix.csv files")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    viz = cfg["visualization"]
    ep = viz["extended_pathways"]
    to_year = int(ep["to_year"])
    ssps = list(ep["ssps"])
    variants: dict[str, dict] = ep["variants"]
    labels = [l for l in ep["strategies"]
              if (Path(args.exposure_dir) / f"exposure_{l}_growth_matrix.csv").exists()]
    out_dir = Path(args.out_dir or viz["output_dir"])
    retry_transient_io(out_dir.mkdir, parents=True, exist_ok=True)
    apply_style()
    s_colors = viz["ssp_colors"]
    m_colors = viz["measure_colors"]
    rcp = viz["ssp_rcp_codes"]
    dpi = int(viz["dpi"])

    catalog = load_data_catalog(cfg)
    growth_df = load_ssp_growth_factors(Path(catalog.get_source("ssp_population_growth_factors").path))
    growth_ext = {v: extend_growth_factors(growth_df, spec, to_year=to_year) for v, spec in variants.items()}
    traj = load_slr_trajectories(viz["slr_trajectories_csv"])
    if traj.index.max() < to_year:
        raise SystemExit(f"SLR trajectories end in {traj.index.max()}, before to_year {to_year}")
    years = np.arange(2020, to_year + 1)
    slr_paths = {s: slr_pathway(traj, f"{s}_p50", years) for s in ssps}
    names = {v: k for k, v in _build_name_to_iso().items()}

    grids = {l: load_growth_matrix_csv(Path(args.exposure_dir) / f"exposure_{l}_growth_matrix.csv") for l in labels}
    # Pathway EAI with each place's land motion; the ember backgrounds show the levels without it.
    land_motion_grids = {l: load_growth_matrix_csv(Path(args.exposure_dir) / land_motion_matrix_name(l)) for l in labels}
    isos = grids[labels[0]][0].index.tolist()
    print(f"Strategies: {labels}; matrix SLR {min(grids[labels[0]][1]) / 1000:g} to {max(grids[labels[0]][1]) / 1000:g} m, "
          f"population {min(grids[labels[0]][2]) * 100:+.0f} to {max(grids[labels[0]][2]) * 100:+.0f} %")

    def growth_path(iso: str, ssp: str, variant: str) -> np.ndarray:
        g = growth_ext[variant]
        return np.array([interpolate_growth_factor(g, ssp, iso, int(y), 1.0) for y in years]) - 1.0

    eai: dict[tuple[str, str, str, str], np.ndarray] = {}
    for label in labels:
        for iso in isos:
            evaluator = CountryEAI(land_motion_grids[label], iso)
            for ssp in ssps:
                for v in variants:
                    eai[(label, iso, ssp, v)] = evaluator.along(slr_paths[ssp], growth_path(iso, ssp, v), years)
    step = years % 5 == 0
    basis = {(i, s): growth_basis(growth_df, s, [i]) for i in isos for s in ssps}
    rows = [{"strategy": l, "ISO": i, "ssp": s, GROWTH_COLUMN: basis[(i, s)], "variant": v, "year": int(y), "slr_mm": slr_paths[s][k], "EAI": e[k]}
            for (l, i, s, v), e in eai.items() for k, y in enumerate(years) if step[k]]
    pd.DataFrame(rows).to_csv(out_dir / "extended_pathways.csv", index=False)

    var_style = {v: VARIANT_STYLES[k % len(VARIANT_STYLES)] for k, v in enumerate(variants)}
    i_end = int(LAST_SSP_YEAR - years[0])

    countries = [c for c in ep["ember_countries"] if c in isos] if ep["ember"] else []
    if countries and "baseline" in grids:
        eai_grid, slr_mm, gfr = grids["baseline"]
        ncols = 3
        nrows = int(np.ceil(len(countries) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.6 * ncols, 4.6 * nrows + 0.8), squeeze=False)
        halo = [pe.Stroke(linewidth=4.0, foreground="w"), pe.Normal()]
        x_hi = max(max(slr_mm), max(p.max() for p in slr_paths.values())) / 1000.0
        for ax, iso in zip(axes.flat, countries):
            m = build_growth_matrix_from_grid(eai_grid.loc[[iso]], slr_mm, gfr)
            im = draw_ember_panel(ax, m, slr_mm, np.array(gfr), cmap=viz["cmap_ember"],
                                  vmax=_nice_vmax(float(m.max()), 5), n_contours=5, contour_labels=True,
                                  fontsize=11, label_fontsize=9)
            cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05)
            cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(_people))
            cb.ax.tick_params(labelsize=9)
            y_lo, y_hi = min(gfr) * 100, max(gfr) * 100
            evaluator = CountryEAI(land_motion_grids["baseline"], iso)
            panel_x_hi = x_hi
            for ssp in ssps:
                c = s_colors.get(ssp, "k")
                for v in variants:
                    g = growth_path(iso, ssp, v)
                    x, y = evaluator.equivalent_level(slr_paths[ssp], g, years) / 1000.0, g * 100.0
                    y_lo, y_hi = min(y_lo, y.min()), max(y_hi, y.max())
                    panel_x_hi = max(panel_x_hi, x.max())
                    ax.plot(x[i_end:], y[i_end:], linestyle=var_style[v], color=c, lw=2.0, zorder=5, path_effects=halo)
                    ax.plot(x[-1], y[-1], "s", ms=5, color=c, mec="w", mew=0.8, zorder=6)
                g = growth_path(iso, ssp, next(iter(variants)))
                x, y = evaluator.equivalent_level(slr_paths[ssp], g, years) / 1000.0, g * 100.0
                ax.plot(x[:i_end + 1], y[:i_end + 1], "-", color=c, lw=2.4, zorder=5, path_effects=halo)
                ax.plot(x[i_end], y[i_end], "o", ms=6, mfc="w", mec=c, mew=1.8, zorder=7)
            ax.set_xlim(0, panel_x_hi * 1.02)
            ax.set_ylim(y_lo - 5, y_hi + 5)
            ax.set_title(names.get(iso, iso), fontsize=13)
            ax.set_xlabel("Global mean SLR without land motion (m)", fontsize=11)
            ax.set_ylabel("Population change\nrelative to 2020 (%)", fontsize=11)
        for ax in axes.flat[len(countries):]:
            ax.set_visible(False)
        handles = [Line2D([], [], color=s_colors.get(s, "k"), lw=2.4, label=f"{ssp_rcp_label(s, rcp)} to {LAST_SSP_YEAR} (median SLR plus land motion)")
                   for s in ssps]
        handles += [Line2D([], [], color="0.3", lw=2.0, ls=var_style[v],
                           label=f"after {LAST_SSP_YEAR}: population {spec['label']}")
                    for v, spec in variants.items()]
        handles += [Line2D([], [], ls="none", marker="o", mfc="w", mec="0.3", mew=1.8, label=str(LAST_SSP_YEAR)),
                    Line2D([], [], ls="none", marker="s", color="0.3", label=str(to_year))]
        fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=10, frameon=False, bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        fig.savefig(out_dir / "ember_extended_pathways.png", dpi=dpi)
        plt.close(fig)
        print("Written: ember_extended_pathways.png")

    # Continent rows ordered by EAI in 2100.
    cont_of = iso_to_continent(isos)
    groups = {c: [i for i, k in cont_of.items() if k == c] for c in CONTINENTS}
    groups = {g: v for g, v in groups.items() if v}
    sort_label = "baseline" if "baseline" in labels else labels[0]
    end_val = {g: max(sum(eai[(sort_label, i, s, v)][i_end] for i in members) for s in ssps for v in variants)
               for g, members in groups.items()}
    order = sorted(end_val, key=end_val.get, reverse=True)
    fig_width_in = DOUBLE_COLUMN_MM / MM_PER_INCH
    fig, axes = plt.subplots(len(order), len(ssps), figsize=(fig_width_in, 1.3 * len(order) + 0.6),
                             sharex=True, sharey="row", squeeze=False)
    for row_idx, (row, g) in enumerate(zip(axes, order)):
        top = 0.0
        for col_idx, (ax, ssp) in enumerate(zip(row, ssps)):
            for label in labels:
                c = m_colors.get(label.partition("_SLR_")[0], "#444444")
                series = {v: sum(eai[(label, i, ssp, v)] for i in groups[g]) for v in variants}
                stacked = np.vstack(list(series.values()))
                ax.plot(years[:i_end + 1], stacked[0, :i_end + 1], "-", color=c, lw=1.6)
                ax.fill_between(years[i_end:], stacked[:, i_end:].min(axis=0), stacked[:, i_end:].max(axis=0),
                                color=c, alpha=0.15, lw=0)
                for s in series.values():
                    ax.plot(years[i_end:], s[i_end:], linestyle=PROJECTION_LINESTYLE, color=c, lw=1.3)
                top = max(top, stacked.max())
            ax.grid(alpha=0.3)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(_people))
            ax.yaxis.set_major_locator(plt.MaxNLocator(4))
            ax.tick_params(labelsize=7)
            letter = chr(ord("a") + row_idx * len(ssps) + col_idx)
            label_text = ssp_rcp_label(ssp, rcp) if row_idx == 0 else None
            panel_letters(ax, letter, fontsize=8, label=label_text)
        # Headroom for the legend in the first row.
        row[0].set_ylim(0, (1.7 if g == order[0] else 1.05) * top or 1.0)
        row[0].set_ylabel("EAI (people)", fontsize=7)
        row[0].annotate(g, xy=(0, 0.5), xycoords="axes fraction", xytext=(-46, 0), textcoords="offset points",
                        rotation=90, ha="center", va="center", fontsize=8, fontweight="bold")
    for ax in axes[-1]:
        ax.set_xlabel("Year", fontsize=7)
        ax.set_xticks(list(range(2025, to_year + 1, 25)))
    handles = [Patch(color=m_colors.get(l.partition("_SLR_")[0], "#444444"), label=_strategy_name(l)) for l in labels]
    handles += [Line2D([], [], color="0.3", lw=1.6, label=f"to {LAST_SSP_YEAR}: SSP population")]
    handles += [Line2D([], [], color="0.3", lw=1.3, ls=PROJECTION_LINESTYLE, label=f"after {LAST_SSP_YEAR}: projection")]
    axes[0, 0].legend(handles=handles, loc="upper left", ncol=1, fontsize=7, frameon=False,
                      handlelength=2.0, labelspacing=0.3)
    fig.subplots_adjust(left=0.12, right=0.99, top=0.98, bottom=0.07, hspace=0.3, wspace=0.25)
    out_path = out_dir / "timeseries_extended_continents.png"
    save_figure(fig, out_path)
    plt.close(fig)
    write_caption(out_path, [
        f"No-adaptation and adaptation-strategy EAI by continent, {' & '.join(ssp_rcp_label(s, rcp) for s in ssps)}, "
        f"to {LAST_SSP_YEAR} from the SSP population projection and continuing to {to_year} under the "
        "configured post-2100 population variants.",
        "Rows: continents, ordered by baseline EAI in 2100 (highest first). Columns: SSP/RCP scenario.",
        "Colour: adaptation strategy (see legend). Solid line: SSP population path to "
        f"{LAST_SSP_YEAR}; dashed lines and shaded band after {LAST_SSP_YEAR}: the configured "
        "population-continuation variants and their range.",
        "Countries without an SSP population projection stay at their 2020 population "
        f"({GROWTH_COLUMN} in extended_pathways.csv names them).",
    ])
    print(f"Written: timeseries_extended_continents.png and extended_pathways.csv -> {out_dir}")


if __name__ == "__main__":
    main()
