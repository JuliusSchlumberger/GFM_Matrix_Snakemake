"""Plot validate_sf_bay.py's model-grid outputs: agreement map and model-minus-CoSMoS depth.

Same colours, land/water background and metrics box as plot_agreement_map.py.

validate_sf_bay.py calls plot_sf_bay_outputs itself when given --out-dir.

Usage:
    python validation/plot_sf_bay.py [--config path/to/config.yml] [--out-dir DIR] [--diff-range-m 1.0] \\
        [--figures-dir DIR --figure-name NAME]
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_utils import load_config, load_data_catalog, retry_transient_io  # noqa: E402
from figure_style import write_caption  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_agreement_map import (  # noqa: E402
    _draw_annotation_box,
    _draw_background,
    agreement_caption,
    axis_labels,
    crs_caption,
    plot_agreement_map,
    read_decimated,
)
from validate_sf_bay import OUTPUT_TAG  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
_GRID_ROW = "A_coarsen_to_model_grid"


def plot_depth_difference(
    diff_path: Path, gfm_catalog, permanent_water_source, permanent_water_codes,
    output_path: Path, diff_range_m: float, figsize, dpi: int, metrics: dict | None = None,
) -> None:
    """Map model minus CoSMoS depth (m), symmetric colour range +-`diff_range_m`."""
    diff, nodata, bounds, transform = read_decimated(diff_path)
    with retry_transient_io(rasterio.open, diff_path) as src:
        crs = src.crs
    fig, ax = plt.subplots(figsize=figsize)
    _draw_background(
        ax, [bounds.left, bounds.bottom, bounds.right, bounds.top], transform, diff.shape,
        gfm_catalog, permanent_water_source, permanent_water_codes, crs,
    )
    masked = np.ma.masked_invalid(diff)
    if nodata is not None:
        masked = np.ma.masked_equal(masked, nodata)
    im = ax.imshow(
        masked, extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
        cmap="RdBu_r", vmin=-diff_range_m, vmax=diff_range_m, origin="upper", zorder=1,
    )
    fig.colorbar(im, ax=ax, shrink=0.8, extend="both", label="Model - CoSMoS depth (m)")
    xlabel, ylabel = axis_labels(crs)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if metrics:
        _draw_annotation_box(ax, [
            f"RMSE={metrics['RMSE_all_m']:.2f} m  MAE={metrics['MAE_all_m']:.2f} m (all)",
            f"RMSE={metrics['RMSE_flooded_m']:.2f} m  MAE={metrics['MAE_flooded_m']:.2f} m (CoSMoS wet)",
        ])
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_sf_bay_outputs(cfg: dict, out_dir: Path, diff_range_m: float = 1.0,
                        figures_dir: Path | None = None, figure_name: str | None = None) -> None:
    """Map validate_sf_bay.py's rasters in `out_dir` as agreement and depth_diff PNGs, with captions.

    The maps go next to the rasters, or to `figures_dir` as `<figure_name>_agreement_RP100_SLR_0.png`
    and `<figure_name>_depth_diff_RP100_SLR_0.png`.
    """
    def figure_path(kind: str) -> Path:
        if figures_dir is None:
            return out_dir / f"{kind}_{OUTPUT_TAG}.png"
        retry_transient_io(figures_dir.mkdir, parents=True, exist_ok=True)
        return figures_dir / f"{figure_name}_{kind}_RP100_SLR_0.png"

    val_cfg, plots_cfg = cfg["validation"], cfg["validation"]["plots"]
    gfm_catalog = load_data_catalog(cfg)
    water = (val_cfg["permanent_water_source"], val_cfg["permanent_water_codes"])

    row = pd.read_csv(out_dir / f"metrics_{OUTPUT_TAG}.csv", index_col=0).loc[_GRID_ROW]
    extent_metrics = {"HR": row["HR"], "FAR": row["FAR"], "CSI": row["CSI"], "EB": row.get("EB"), "bias": row["bias"]}

    with retry_transient_io(rasterio.open, out_dir / f"agreement_{OUTPUT_TAG}.tif") as src:
        crs = src.crs
    agreement_png = figure_path("agreement")
    plot_agreement_map(
        {"RP100": out_dir / f"agreement_{OUTPUT_TAG}.tif"}, gfm_catalog, *water, agreement_png,
        colors=plots_cfg["agreement_colors"], figsize=tuple(plots_cfg["figsize"]), dpi=int(plots_cfg["dpi"]),
        rp_metrics={"RP100": extent_metrics},
        caption=agreement_caption("San Francisco Bay, USGS CoSMoS 100-year depth (no SLR)", ["Model RP100"],
                                  val_cfg, plots_cfg["agreement_colors"], soft_scored=False, crs=crs),
    )
    print(f"Written: {agreement_png}")

    diff_png = figure_path("depth_diff")
    plot_depth_difference(
        out_dir / f"depth_diff_{OUTPUT_TAG}.tif", gfm_catalog, *water, diff_png, diff_range_m,
        figsize=tuple(plots_cfg["figsize"]), dpi=int(plots_cfg["dpi"]), metrics=row.to_dict(),
    )
    write_caption(diff_png, [
        "Model RP100 depth minus USGS CoSMoS 100-year depth (no SLR) across San Francisco Bay.",
        f"Red: model deeper, blue: model shallower, on a symmetric scale of +-{diff_range_m} m with extend "
        "arrows; uncoloured where both are dry or outside the scored county extents; grey land and pale blue "
        "permanent water (DeltaDTM mask).",
        "RMSE and MAE are given over all scored cells and over cells CoSMoS floods; computed on the model grid.",
        crs_caption(crs),
    ])
    print(f"Written: {diff_png}")


def main() -> None:
    """Write the SF Bay plots from an earlier validate_sf_bay.py --out-dir run."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(_REPO_ROOT / "snakemake_workflow" / "config" / "config.yml"))
    parser.add_argument("--out-dir", default=None, help="default: {validation.output_dir}/USA")
    parser.add_argument("--diff-range-m", type=float, default=1.0)
    parser.add_argument("--figures-dir", default=None, help="write the maps here instead of --out-dir")
    parser.add_argument("--figure-name", default=None, help="the maps' file-name prefix in --figures-dir")
    args = parser.parse_args()
    if args.figures_dir and not args.figure_name:
        parser.error("--figures-dir needs --figure-name")

    cfg = load_config(Path(args.config))
    out_dir = Path(args.out_dir) if args.out_dir else Path(cfg["validation"]["output_dir"]) / "USA"
    plot_sf_bay_outputs(cfg, out_dir, args.diff_range_m,
                        Path(args.figures_dir) if args.figures_dir else None, args.figure_name)


if __name__ == "__main__":
    main()
