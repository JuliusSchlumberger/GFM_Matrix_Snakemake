"""Report the exposure and depth reliability of a flood-model run against SFINCS.

Pools the exposure_depth_pass.py tiles in --out-dir/tiles (default <base>/_analysis/exposure_depth):
`report` writes the extent agreement by population-density class, the exposed population per tile
and the exact depth reliability by SFINCS depth class; `cdf` the cumulative depth agreement (with
SF Bay CoSMoS if given). A step of the calibration's post job (generate_calibration_jobs.py).

Usage:
    python exposure_depth.py report --config <config.yml> [--all-tiles]
    python exposure_depth.py cdf --config <config.yml> [--all-tiles] [--sf-bay-cdf <csv>]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exposure_depth_pass import DENSITY_LABELS, DEPTH_EDGES, add_common_arguments, resolve_out_dir  # noqa: E402
from flood_agreement import DIFF_EDGES, SFINCS_CLASS_LABELS, diff_stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from _figure_style import apply_style, panel_letters, save_figure  # noqa: E402


FRINGE_M = 0.3  # an own-only cell shallower than this counts as fringe disagreement


def _metrics(m: float, mo: float, so: float) -> dict:
    return {"HR": m / (m + so) if m + so else np.nan, "FAR": mo / (m + mo) if m + mo else np.nan,
            "CSI": m / (m + mo + so) if m + mo + so else np.nan,
            "exposure_bias": (m + mo) / (m + so) if m + so else np.nan}


def report(args) -> None:
    tiles_dir = args.out_dir / "tiles"
    ids = pass_tile_ids(args.out_dir, args.all_tiles)
    out = _report_dir(args)
    meta, arrays = [], {}
    for tid in ids:
        info = json.loads((tiles_dir / f"{tid}.json").read_text())
        meta.append(info)
        arrays[info["tile_id"]] = dict(np.load(tiles_dir / f"{tid}.npz"))
    meta = pd.DataFrame(meta)
    run_keys = sorted(meta.run_key.unique())
    if len(run_keys) != 1:
        raise SystemExit(f"the passed tiles mix runs {run_keys}: rerun exposure_depth_pass.py stage1")
    density = pd.read_csv(args.out_dir / "tile_density.csv")
    meta = meta.merge(density[["tile_id", "density", "density_class"]].astype({"tile_id": str}), on="tile_id")

    rows = []
    for w in ("area", "pop"):
        counts = sum(a[f"counts_{w}"] for a in arrays.values())
        for c, label in enumerate(DENSITY_LABELS):
            rows.append({"weight": w, "density_class": label, "matched": counts[c, 0], "model_only": counts[c, 1],
                         "sfincs_only": counts[c, 2], **_metrics(*counts[c])})
        tot = counts.sum(axis=0)
        rows.append({"weight": w, "density_class": "all", "matched": tot[0], "model_only": tot[1],
                     "sfincs_only": tot[2], **_metrics(*tot)})
    by_density = pd.DataFrame(rows)

    per_tile = []
    for tid, a in arrays.items():
        m, mo, so = a["counts_pop"].sum(axis=0)
        per_tile.append({"tile_id": tid, "pop_sfincs": m + so, "pop_model": m + mo, **{
            f"{k}_pop": v for k, v in _metrics(m, mo, so).items()}})
    per_tile = meta.merge(pd.DataFrame(per_tile), on="tile_id")
    exposed = per_tile[(per_tile.pop_sfincs > 0) | (per_tile.pop_model > 0)]
    ratio = exposed.pop_model / exposed.pop_sfincs
    within2 = float(((ratio >= 0.5) & (ratio <= 2)).mean())

    depth_rows = []
    for w in ("area", "pop"):
        diff = sum(a[f"diff_{w}"] for a in arrays.values())
        for c, label in enumerate(SFINCS_CLASS_LABELS):
            depth_rows.append({"weight": w, "sfincs_class_m": label, **diff_stats(diff[c])})
        depth_rows.append({"weight": w, "sfincs_class_m": "all", **diff_stats(diff.sum(axis=0))})
    depth = pd.DataFrame(depth_rows)

    fringe = {}
    k = int(round(FRINGE_M / 0.1)) + 1  # bins below FRINGE_M after the < 0 catch-all
    for w in ("area", "pop"):
        for side in ("model_only", "sfincs_only"):
            h = sum(a[f"{side}_depth_{w}"] for a in arrays.values())
            fringe[f"{side}_{w}_share_below_{FRINGE_M:g}m"] = float(h[:k].sum() / h.sum()) if h.sum() else np.nan

    by_density.to_csv(out / "T3_extent_by_density_class.csv", index=False)
    per_tile.to_csv(out / "tiles_exposed_population.csv", index=False)
    depth.to_csv(out / "T4_depth_reliability_exact.csv", index=False)
    summary = {"run_key": run_keys[0], "tiles": len(arrays), "tiles_with_exposure": len(exposed),
               "share_tiles_population_within_factor_2": within2, **fringe}
    (out / "stage1_summary.json").write_text(json.dumps(summary, indent=1))
    plot_stage1(by_density, exposed, depth, out)
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 220):
        print(by_density.to_string(index=False))
        print(depth.to_string(index=False))
    print(json.dumps(summary, indent=1))


def plot_stage1(by_density: pd.DataFrame, exposed: pd.DataFrame, depth: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    d = by_density[by_density.density_class != "all"]
    for ax, metric, letter in zip(axes, ("CSI", "HR", "exposure_bias"), "abc"):
        x = np.arange(d.density_class.nunique())
        for off, w, color, label in ((-0.18, "area", "#9ecae1", "area-weighted"),
                                     (0.18, "pop", "#08519c", "population-weighted")):
            sub = d[d.weight == w]
            ax.bar(x + off, sub[metric], width=0.34, color=color, label=label)
        ax.set_xticks(x, [f"{c}" for c in d[d.weight == "pop"].density_class], fontsize=8)
        ax.set(xlabel="population density of the cell (people/km2)", ylabel=metric)
        if metric == "exposure_bias":
            ax.axhline(1, color="#525252", lw=0.8)
        else:
            ax.set_ylim(0, 1)
        panel_letters(ax, letter)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save_figure(fig, out / "X4_metrics_by_density_class.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    e = exposed[(exposed.pop_sfincs > 0) & (exposed.pop_model > 0)]
    ax.scatter(e.pop_sfincs, e.pop_model, s=12, color="#3182bd", alpha=0.7, edgecolors="none")
    lo, hi = max(1.0, min(e.pop_sfincs.min(), e.pop_model.min())), max(e.pop_sfincs.max(), e.pop_model.max())
    xs = np.array([lo, hi])
    ax.plot(xs, xs, color="#252525", lw=1)
    ax.fill_between(xs, xs / 2, xs * 2, color="#bdbdbd", alpha=0.35, label="factor 2")
    ax.set(xscale="log", yscale="log", xlabel="exposed population, SFINCS", ylabel="exposed population, eikonal",
           title=f"RP100 exposed population per tile ({len(e)} tiles)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save_figure(fig, out / "X5_exposed_population_per_tile.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    dd = depth[(depth.sfincs_class_m != "all")]
    classes = dd[dd.weight == "area"].sfincs_class_m.tolist()
    x = np.arange(len(classes))
    for off, tau, color in ((-0.27, 0.1, "#c6dbef"), (-0.09, 0.2, "#6baed6"), (0.09, 0.3, "#2171b5"),
                            (0.27, 0.5, "#08306b")):
        ax.bar(x + off, dd[dd.weight == "area"][f"within_{tau:g}m"], width=0.17, color=color,
               label=f"within {tau * 100:.0f} cm")
        ax.scatter(x + off, dd[dd.weight == "pop"][f"within_{tau:g}m"], marker="_", s=120, color="#a50f15",
                   zorder=3, label="population-weighted" if tau == 0.1 else None)
    ax.set_xticks(x, [f"{c} m" for c in classes], fontsize=8)
    ax.set(xlabel="SFINCS depth class", ylabel="share of both-wet cells within tolerance", ylim=(0, 1),
           title="Exact depth reliability by SFINCS depth class (bars: area, red: population)")
    ax.legend(frameon=False, fontsize=7, ncol=3)
    fig.tight_layout()
    save_figure(fig, out / "X2b_exact_tolerance_by_depth_class.png")
    plt.close(fig)


CDF_TAUS_M = np.round(np.arange(0.0, 1.501, 0.01), 2)
DENOMINATORS = {"both_wet": ("both flood", "#9ecae1"), "reference_wet": ("reference floods", "#08519c"),
                "either_wet": ("either floods", "#a50f15")}


def pass_tile_ids(stage1_dir: Path, all_tiles: bool) -> list[str]:
    """Tiles of the stage-1 pass to pool: the stratified subset, or every passed tile."""
    done = sorted(p.stem for p in (stage1_dir / "tiles").glob("*.npz"))
    if all_tiles:
        return done
    subset = set(pd.read_csv(stage1_dir / "subset_tiles.csv").tile_id.astype(str))
    return [t for t in done if t in subset]


def _report_dir(args) -> Path:
    out = args.out_dir / ("full" if args.all_tiles else "")
    out.mkdir(parents=True, exist_ok=True)
    return out


def sfincs_cdfs(tiles_dir: Path, ids: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Cumulative share within tau per denominator and weight: (lower, upper) bound arrays.

    Both-wet cells from the 1 cm difference histograms (bin fully within tau). A one-sided cell
    is known only by its own depth (0.1 m bins) against the other side's sub-threshold depth
    (0-0.10 m): within tau at least if its depth bin lies below tau, at most if below tau + 0.10.
    """
    acc = {}
    for tid in ids:
        for k, v in np.load(tiles_dir / f"{tid}.npz").items():
            acc[k] = acc.get(k, 0) + v
    inside = np.maximum(np.abs(DIFF_EDGES[:-1]), np.abs(DIFF_EDGES[1:]))
    upper = np.concatenate((DEPTH_EDGES, [np.inf]))
    out = {}
    for w in ("area", "pop"):
        diff = acc[f"diff_{w}"].sum(axis=0)
        both = np.array([diff[1:-1][inside <= t + 1e-9].sum() for t in CDF_TAUS_M])
        s_only, m_only = acc[f"sfincs_only_depth_{w}"], acc[f"model_only_depth_{w}"]

        def one_sided(h, extra):
            return np.array([h[upper <= t + extra + 1e-9].sum() for t in CDF_TAUS_M])
        n_both = diff.sum()
        out[f"both_wet_{w}"] = (both / n_both, both / n_both)
        n_ref = n_both + s_only.sum()
        out[f"reference_wet_{w}"] = ((both + one_sided(s_only, 0.0)) / n_ref, (both + one_sided(s_only, 0.1)) / n_ref)
        n_eit = n_ref + m_only.sum()
        out[f"either_wet_{w}"] = ((both + one_sided(s_only, 0.0) + one_sided(m_only, 0.0)) / n_eit,
                                  (both + one_sided(s_only, 0.1) + one_sided(m_only, 0.1)) / n_eit)
    return out


def cdf(args) -> None:
    """Plot the cumulative depth agreement against SFINCS and, if given, SF Bay CoSMoS."""
    ids = pass_tile_ids(args.out_dir, args.all_tiles)
    out = _report_dir(args)
    sf = sfincs_cdfs(args.out_dir / "tiles", ids)
    bay = pd.read_csv(args.sf_bay_cdf) if args.sf_bay_cdf else None
    rows = {"tau_m": CDF_TAUS_M}
    for k, (lo, hi) in sf.items():
        rows[f"{k}_low"], rows[f"{k}_high"] = lo, hi
    pd.DataFrame(rows).to_csv(out / "sfincs_depth_cdf.csv", index=False)

    panels = [("a", f"eikonal vs SFINCS ({len(ids)} tiles, same DEM and forcing)", sf)]
    if bay is not None:
        panels.append(("b", "eikonal vs CoSMoS, SF Bay (includes DEM and forcing differences)",
                       {c: (bay[c].to_numpy(), bay[c].to_numpy()) for c in bay.columns if c != "tau_m"}))
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.8), squeeze=False)
    for ax, (letter, title, curves) in zip(axes[0], panels):
        taus = CDF_TAUS_M if curves is sf else bay.tau_m.to_numpy()
        for den, (label, color) in DENOMINATORS.items():
            for w, ls in (("area", "-"), ("pop", "--")):
                lo, hi = curves[f"{den}_{w}"]
                ax.plot(taus, (lo + hi) / 2, color=color, ls=ls, lw=1.6,
                        label=f"{label}, {'area' if w == 'area' else 'population'}")
                if not np.allclose(lo, hi):
                    ax.fill_between(taus, lo, hi, color=color, alpha=0.15, lw=0)
        for t in (0.1, 0.2, 0.3, 0.5):
            ax.axvline(t, color="#d9d9d9", lw=0.8, zorder=0)
        ax.set(xlim=(0, 1.5), ylim=(0, 1), xlabel="|eikonal depth - reference depth| (m)",
               ylabel="share of cells within", title=title)
        ax.title.set_fontsize(9)
        panel_letters(ax, letter)
    axes[0][0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    save_figure(fig, out / "X1c_depth_cdf_by_denominator.png")
    plt.close(fig)
    print(f"wrote {out / 'X1c_depth_cdf_by_denominator.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["report", "cdf"])
    add_common_arguments(parser)
    parser.add_argument("--sf-bay-cdf", default=None, help="cdf: sf_bay_depth_cdf.csv of sf_bay_depth_reliability.py")
    args = parser.parse_args()
    args.out_dir = resolve_out_dir(args)
    apply_style()
    {"report": report, "cdf": cdf}[args.stage](args)


if __name__ == "__main__":
    main()
