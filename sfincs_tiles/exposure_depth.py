"""Report the exposure and depth reliability of a flood-model run against SFINCS.

Pools the exposure_depth_pass.py tiles in --out-dir/tiles (default <base>/_analysis/exposure_depth):
`report` writes the extent agreement by population-density class, the exposed population per tile
and the depth MAE, RMSE and mean error on the cells both flood, area- and population-weighted.
A step of the calibration's post job (generate_calibration_jobs.py).

Usage:
    python exposure_depth.py report --config <config.yml> [--all-tiles]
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
from exposure_depth_pass import (  # noqa: E402
    DENSITY_LABELS, PASS_ARRAYS, WEIGHTS, add_common_arguments, current_arrays, resolve_out_dir,
)
from flood_agreement import DEPTH_ERROR_KEYS, depth_errors  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from figure_style import apply_style, panel_letters, save_figure  # noqa: E402


def _metrics(m: float, mo: float, so: float) -> dict:
    return {"HR": m / (m + so) if m + so else np.nan, "FAR": mo / (m + mo) if m + mo else np.nan,
            "CSI": m / (m + mo + so) if m + mo + so else np.nan,
            "exposure_bias": (m + mo) / (m + so) if m + so else np.nan, "EB": mo / (mo + so) if mo + so else np.nan}


def depth_table(arrays: dict[str, dict[str, np.ndarray]]) -> pd.DataFrame:
    """Pool the tiles' depth error sums: per weight the area (km2) or people both flood and DEPTH_ERROR_METRICS."""
    rows = []
    for w in WEIGHTS:
        sums = dict(zip(DEPTH_ERROR_KEYS, sum(a[f"depth_error_{w}"] for a in arrays.values())))
        rows.append({"weight": w, "both_flood": sums["weight"], **depth_errors(sums)})
    return pd.DataFrame(rows)


def report(args) -> None:
    tiles_dir = args.out_dir / "tiles"
    ids = pass_tile_ids(args.out_dir, args.all_tiles)
    out = _report_dir(args)
    meta, arrays = [], {}
    for tid in ids:
        info = json.loads((tiles_dir / f"{tid}.json").read_text())
        meta.append(info)
        arrays[info["tile_id"]] = dict(np.load(tiles_dir / f"{tid}.npz"))
    stale = sorted(t for t, a in arrays.items() if not current_arrays(a))
    if stale:
        raise SystemExit(f"{len(stale)} tile(s) passed without {', '.join(PASS_ARRAYS)} or with outdated depth-error "
                         f"sums (e.g. {stale[:5]}): "
                         "rerun exposure_depth_pass.py pass")
    meta = pd.DataFrame(meta)
    run_keys = sorted(meta.run_key.unique())
    if len(run_keys) != 1:
        raise SystemExit(f"the passed tiles mix runs {run_keys}: rerun exposure_depth_pass.py pass")
    density = pd.read_csv(args.out_dir / "tile_density.csv")
    meta = meta.merge(density[["tile_id", "density", "density_class"]].astype({"tile_id": str}), on="tile_id")

    rows = []
    for w in WEIGHTS:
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
    depth = depth_table(arrays)

    by_density.to_csv(out / "T3_extent_by_density_class.csv", index=False)
    per_tile.to_csv(out / "tiles_exposed_population.csv", index=False)
    depth.to_csv(out / "T4_depth_reliability_exact.csv", index=False)
    summary = {"run_key": run_keys[0], "tiles": len(arrays), "tiles_with_exposure": len(exposed),
               "share_tiles_population_within_factor_2": within2}
    (out / "exposure_depth_summary.json").write_text(json.dumps(summary, indent=1))
    plot_report(by_density, exposed, out)
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 220):
        print(by_density.to_string(index=False))
        print(depth.to_string(index=False))
    print(json.dumps(summary, indent=1))


def plot_report(by_density: pd.DataFrame, exposed: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    d = by_density[by_density.density_class != "all"]
    for ax, metric, letter in zip(axes, ("CSI", "EB"), "ab"):
        x = np.arange(d.density_class.nunique())
        for off, w, color, label in ((-0.18, "area", "#9ecae1", "area-weighted"),
                                     (0.18, "pop", "#08519c", "population-weighted")):
            sub = d[d.weight == w]
            ax.bar(x + off, sub[metric], width=0.34, color=color, label=label)
        ax.set_xticks(x, [f"{c}" for c in d[d.weight == "pop"].density_class], fontsize=8)
        ax.set(xlabel="population density of the cell (people/km2)", ylabel={"EB": "Error bias"}.get(metric, metric))
        ax.set_ylim(0, 1)
        if metric == "EB":
            ax.axhline(0.5, color="#525252", lw=0.8, ls=":")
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


def pass_tile_ids(pass_dir: Path, all_tiles: bool) -> list[str]:
    """Tiles of the pass to pool: the stratified subset, or every passed tile."""
    done = sorted(p.stem for p in (pass_dir / "tiles").glob("*.npz"))
    if all_tiles:
        return done
    subset = set(pd.read_csv(pass_dir / "subset_tiles.csv").tile_id.astype(str))
    return [t for t in done if t in subset]


def _report_dir(args) -> Path:
    out = args.out_dir / ("full" if args.all_tiles else "")
    out.mkdir(parents=True, exist_ok=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["report"])
    add_common_arguments(parser)
    args = parser.parse_args()
    args.out_dir = resolve_out_dir(args)
    apply_style()
    report(args)


if __name__ == "__main__":
    main()
