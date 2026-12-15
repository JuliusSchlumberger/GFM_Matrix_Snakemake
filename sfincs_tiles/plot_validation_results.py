"""Plot one flood-model run against the selected connected bathtub, both vs SFINCS.

Writes <figures>/sfincs_runs/{base}/*_<run key> and {base}/_analysis/metrics_overview_table_<run key>.csv
(every selected run in the table); for a selected run also agreement_map_<variant>_best_per_tile, each
tile at the variant's best value. For a land-cover eikonal run also the CSI difference per tile, mapped and
as a histogram, against the uniform-rate eikonal of the same cap: agreement_difference_<run key> at the
selected values, agreement_difference_<variant>_vs_<variant>_best_per_tile with both at their best value
per tile.

Usage:
    python plot_validation_results.py --run-key eikonal_landcover_fsf0.25
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import matplotlib
import matplotlib.colors

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_paths import ANALYSIS_DIR, BASE_DIR_NAME, FIGURES_DIR, SELECTION_NAME  # noqa: E402
from calibration_results import DISPLAY_LABEL, best_runs, load_results, metrics_overview, run_label, tile_table  # noqa: E402
from flood_agreement import metrics_from_counts  # noqa: E402
from gfm_config import read_figures_root, read_root, tile_grid_path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from figure_style import (  # noqa: E402
    DOUBLE_COLUMN_MM, LAND_COLOR, MM_PER_INCH, MUTED, SEQUENTIAL_CMAP, apply_style, panel_letters,
    save_figure, write_caption,
)

FIG_WIDTH_IN = DOUBLE_COLUMN_MM / MM_PER_INCH

COAST_COLOR = "#b8b8b3"
HC_BATHTUB_COLOR = "#8a8a86"
EA_BATHTUB_COLOR = "#2a78d6"
LABEL = {"ref": "reference", "model": "model"}  # set in main from the two runs
UNSCORED_COLOR = "#ececec"  # lighter than the land so unscored tiles stay visible on it
DIFFERENCE_CMAP = "PuOr_r"  # diverging, colour-blind safe; orange: the land-cover run scores higher
DIFFERENCE_BOUNDS = (-0.15, -0.10, -0.05, -0.01, 0.01, 0.05, 0.10, 0.15)
MAP_ASPECT = 0.49  # height / width of the Equal Earth globe
HIST_BIN = 0.01  # CSI-difference bin of the histogram
HIST_RANGE = 0.3  # beyond this, differences fall in the outermost bins
UNSCORED_TEXT = ("Light grey tiles: no score, flooded in neither model or SFINCS, or not run in SFINCS "
                 "(no sea boundary of their own, or crossing the antimeridian).")


def _csi(matched, model_only, sfincs_only):
    # CSI = Jaccard index, same as flood_agreement.metrics_from_counts["CSI"]
    denom = matched + model_only + sfincs_only
    return np.where(denom > 0, matched / denom, np.nan)


def plot_agreement_hist(df: pd.DataFrame, out_path: Path) -> None:
    """Plot per-tile CSI histograms; print per-tile and area-weighted (pooled) CSI."""
    ref_csi = _csi(df["ref_matched_km2"], df["ref_only_km2"], df["ref_sfincs_only_km2"])
    model_csi = _csi(df["model_matched_km2"], df["model_only_km2"], df["model_sfincs_only_km2"])

    bt_mask = np.isfinite(ref_csi)
    ek_mask = np.isfinite(model_csi)

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, 3.2), layout="constrained")
    bins = np.linspace(0, 1, 26)
    bt_valid = ref_csi[bt_mask]
    ek_valid = model_csi[ek_mask]
    ax.hist(bt_valid, bins=bins, alpha=0.6, color=HC_BATHTUB_COLOR,
            label=f"{LABEL['ref']} (median={np.median(bt_valid):.2f}, n={len(bt_valid)})")
    ax.hist(ek_valid, bins=bins, alpha=0.6, color=EA_BATHTUB_COLOR,
            label=f"{LABEL['model']} (median={np.median(ek_valid):.2f}, n={len(ek_valid)})")
    ax.set_xlabel("extent agreement with SFINCS (CSI)", fontsize=7)
    ax.set_ylabel("number of tiles", fontsize=7)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, frameon=False)
    save_figure(fig, out_path)
    plt.close(fig)
    write_caption(out_path, [
        "Per-tile extent agreement with SFINCS (CSI = matched / (matched + model-only + "
        "SFINCS-only)), reference run vs model run.",
    ])
    print(f"Wrote {out_path}")

    for prefix, label, mask, valid in (
        ("ref", LABEL["ref"], bt_mask, bt_valid),
        ("model", LABEL["model"], ek_mask, ek_valid),
    ):
        pooled = metrics_from_counts(
            df[f"{prefix}_matched_km2"][mask].sum(),
            df[f"{prefix}_only_km2"][mask].sum(),
            df[f"{prefix}_sfincs_only_km2"][mask].sum(),
        )
        print(f"  {label} CSI: per-tile median={np.median(valid):.3f}, per-tile mean={np.mean(valid):.3f} "
              f"(n={len(valid)}, unweighted) | area-weighted (pooled) mean={pooled['CSI']:.3f}")


def _map_axes(fig: plt.Figure, spec) -> plt.Axes:
    ax = fig.add_subplot(spec, projection=ccrs.EqualEarth())
    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor=LAND_COLOR, edgecolor=COAST_COLOR, linewidth=0.4, zorder=1)
    ax.spines["geo"].set_edgecolor(COAST_COLOR)
    ax.spines["geo"].set_linewidth(0.6)
    return ax


def _draw_tiles(ax: plt.Axes, tiles: gpd.GeoDataFrame, values: pd.Series, cmap, norm) -> None:
    # Projected to the map's CRS so geopandas draws in data coordinates; edges in the fill colour keep the
    # smallest tiles visible at global scale.
    shown = tiles.to_crs(ax.projection.proj4_init).assign(value=tiles["tile_id"].map(values))
    unscored = shown[shown["value"].isna()]
    unscored.plot(ax=ax, facecolor=UNSCORED_COLOR, edgecolor=MUTED, linewidth=0.2, zorder=2)
    scored = shown[shown["value"].notna()]
    colors = plt.get_cmap(cmap)(norm(scored["value"].to_numpy()))
    scored.plot(ax=ax, color=colors, edgecolor=colors, linewidth=0.3, zorder=3)


def _colorbar(fig: plt.Figure, ax: plt.Axes, cmap, norm, label: str, extend: str = "neither") -> None:
    mappable = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(mappable, ax=ax, orientation="horizontal", location="bottom", fraction=0.05, pad=0.03,
                        shrink=0.5, extend=extend)
    cbar.set_label(label)


def _tile_csi(df: pd.DataFrame, prefix: str) -> pd.Series:
    csi = _csi(df[f"{prefix}_matched_km2"], df[f"{prefix}_only_km2"], df[f"{prefix}_sfincs_only_km2"])
    return pd.Series(csi, index=df["tile_id"])


def plot_tile_agreement_map(csi: pd.Series, tiles: gpd.GeoDataFrame, model: str, out_path: Path) -> None:
    """Map per-tile extent agreement (CSI, index tile_id) with SFINCS on the tile footprints."""
    fig = plt.figure(figsize=(FIG_WIDTH_IN, FIG_WIDTH_IN * (MAP_ASPECT + 0.1)), layout="constrained")
    ax = _map_axes(fig, 111)
    norm = matplotlib.colors.Normalize(0, 1)
    _draw_tiles(ax, tiles, csi, SEQUENTIAL_CMAP, norm)
    _colorbar(fig, ax, SEQUENTIAL_CMAP, norm, "CSI")
    save_figure(fig, out_path)
    plt.close(fig)
    write_caption(out_path, [
        f"Per-tile extent agreement (CSI) between {model} and SFINCS on every tile of the grid. Equal "
        "Earth projection; land shown in light grey for orientation.",
        f"Colour: CSI = matched / (matched + {model}-only + SFINCS-only), 0 (no overlap) to 1 (perfect "
        "match), over each tile's footprint.",
        UNSCORED_TEXT,
    ])
    print(f"Wrote {out_path}")


def plot_agreement_difference_map(diff: pd.Series, tiles: gpd.GeoDataFrame, model: str, compare: str,
                                  out_path: Path) -> None:
    """Map one run's CSI minus another's per tile (index tile_id); below, its histogram over the tiles."""
    fig = plt.figure(figsize=(FIG_WIDTH_IN, FIG_WIDTH_IN * (MAP_ASPECT + 0.1) + 2.0), layout="constrained")
    spec = fig.add_gridspec(2, 1, height_ratios=[FIG_WIDTH_IN * (MAP_ASPECT + 0.1), 2.0])
    cmap = plt.get_cmap(DIFFERENCE_CMAP, len(DIFFERENCE_BOUNDS) + 1)
    norm = matplotlib.colors.BoundaryNorm(DIFFERENCE_BOUNDS, cmap.N, extend="both")
    ax = _map_axes(fig, spec[0])
    _draw_tiles(ax, tiles, diff, cmap, norm)
    _colorbar(fig, ax, cmap, norm, "CSI difference", extend="both")
    panel_letters(ax, "a", fontsize=8)

    d = diff.dropna()
    ax = fig.add_subplot(spec[1])
    clipped = d.clip(-HIST_RANGE, HIST_RANGE)
    edges = np.round(np.arange(-HIST_RANGE, HIST_RANGE + HIST_BIN / 2, HIST_BIN), 3)
    counts, _ = np.histogram(clipped, bins=edges)
    centres = (edges[:-1] + edges[1:]) / 2
    ax.bar(centres, counts, width=HIST_BIN, color=cmap(norm(centres)), edgecolor=MUTED, linewidth=0.3)
    ax.set_ylabel("Number of tiles")
    ax.axvline(0, color=MUTED, linewidth=0.6, linestyle=":", zorder=1)
    ax.set_xlim(-HIST_RANGE, HIST_RANGE)
    ax.set_xlabel("CSI difference")
    panel_letters(ax, "b", fontsize=8)
    save_figure(fig, out_path)
    plt.close(fig)
    write_caption(out_path, [
        f"{model} and {compare}"
        + (" agree with SFINCS about equally on most tiles" if (d.abs() < 0.01).mean() > 0.5 else
           " differ in their agreement with SFINCS on most tiles")
        + f": their CSI differs by less than 0.01 on {(d.abs() < 0.01).mean() * 100:.0f} % of the {len(d)} scored "
        f"tiles, by more than 0.05 on {(d.abs() > 0.05).mean() * 100:.0f} %; {model} scores higher on "
        f"{(d > 0.01).mean() * 100:.0f} %, lower on {(d < -0.01).mean() * 100:.0f} %.",
        f"(a) Per tile, the CSI of {model} minus that of {compare}, CSI = matched / (matched + "
        f"model-only + SFINCS-only): orange where {model} agrees better with SFINCS, purple where it agrees "
        "worse; arrows: beyond +-0.15. Equal Earth projection; land shown in light grey.",
        f"(b) Number of tiles per {HIST_BIN:g} CSI difference, bars coloured as the classes of (a); differences beyond +-{HIST_RANGE:g} ({int((d.abs() > HIST_RANGE).sum())} tiles) are counted "
        "at the axis ends.",
        UNSCORED_TEXT,
    ])
    print(f"Wrote {out_path}")


def _best_csi(per_tile: pd.DataFrame, variant: str, global_key: str) -> pd.Series:
    # CSI per tile (index tile_id) of the variant's run with the highest CSI on that tile; NaN where none floods.
    best = best_runs(per_tile, variant, global_key).reset_index()
    return per_tile.merge(best, on=["tile_id", "run_key"]).set_index("tile_id")["CSI"]


def _selected_variant(selection: dict, key: str) -> str | None:
    return next((v for v, e in selection["variants"].items() if e["run_key"] == key), None)


def _compare_key(selection: dict, key: str) -> str | None:
    # The selected uniform-rate eikonal of the same cap as a land-cover eikonal run.
    variant = _selected_variant(selection, key)
    if variant is None or "landcover" not in variant:
        return None
    return (selection["variants"].get(variant.replace("landcover", "uniform")) or {}).get("run_key")


def main() -> None:
    """Write all validation figures and tables for one run against the connected bathtub."""
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(repo_root / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--base-dir-name", default=BASE_DIR_NAME)
    parser.add_argument("--run-key", required=True, help="the run to plot (variant_runs_per_tile.csv)")
    parser.add_argument("--compare-run-key", default=None,
                        help="run for the difference map; default: for a land-cover eikonal run, the selected "
                             "uniform-rate eikonal of the same cap")
    args = parser.parse_args()
    apply_style()

    base_dir = read_root(Path(args.config)) / args.base_dir_name
    fig_dir = read_figures_root(Path(args.config)) / FIGURES_DIR / args.base_dir_name
    fig_dir.mkdir(parents=True, exist_ok=True)
    analysis = base_dir / ANALYSIS_DIR
    selection = json.loads((analysis / SELECTION_NAME).read_text())
    key = args.run_key
    ref_key = selection["variants"]["bathtub_connected"]["run_key"]
    sfx = f"_{key}"

    compare_key = args.compare_run_key or _compare_key(selection, key)
    results = load_results(base_dir)
    LABEL.update(ref=run_label(ref_key, results), model=run_label(key, results))
    meta = pd.read_csv(analysis / "tile_selection_metadata.csv")
    runs = {"ref": ref_key, "model": key, **({"compare": compare_key} if compare_key else {})}
    df = tile_table(results, runs, meta)
    tiles = gpd.read_file(tile_grid_path(Path(args.config)))[["tile_id", "geometry"]].to_crs("EPSG:4326")
    print(f"{len(df)} tile result(s) loaded: {LABEL['model']} against {LABEL['ref']}")
    df.to_csv(fig_dir / f"validation_summary{sfx}.csv", index=False)
    print(f"Wrote {fig_dir / f'validation_summary{sfx}.csv'}")

    plot_agreement_hist(df, fig_dir / f"extent_agreement_hist{sfx}.png")
    plot_tile_agreement_map(_tile_csi(df, "model"), tiles, LABEL["model"], fig_dir / f"agreement_map{sfx}.png")
    per_tile = pd.read_csv(analysis / "variant_runs_per_tile.csv")
    variant = _selected_variant(selection, key)
    if variant:
        plot_tile_agreement_map(_best_csi(per_tile, variant, key), tiles, f"{DISPLAY_LABEL[variant]} (best value per tile)",
                                fig_dir / f"agreement_map_{variant}_best_per_tile.png")
    if compare_key:
        LABEL["compare"] = run_label(compare_key, results)
        diff = (_tile_csi(df, "model") - _tile_csi(df, "compare"))
        plot_agreement_difference_map(diff, tiles, LABEL["model"], LABEL["compare"],
                                      fig_dir / f"agreement_difference{sfx}.png")
        variants = (_selected_variant(selection, key), _selected_variant(selection, compare_key))
        if all(variants):
            best = [_best_csi(per_tile, v, selection["variants"][v]["run_key"]) for v in variants]
            model_text, compare_text = (f"{DISPLAY_LABEL[v]} (best value per tile)" for v in variants)
            plot_agreement_difference_map(best[0] - best[1], tiles, model_text, compare_text,
                                          fig_dir / f"agreement_difference_{variants[0]}_vs_{variants[1]}_best_per_tile.png")

    keys = [e["run_key"] for e in selection["variants"].values()]
    table = metrics_overview(results, keys if key in keys else [*keys, key])
    table_path = analysis / f"metrics_overview_table{sfx}.csv"
    table.to_csv(table_path, index=False)
    print(f"\nWrote {table_path}")
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 160):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
