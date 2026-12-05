"""Plot world choropleth maps of EAI at selected (SSP, year) snapshots.

Reads exposure_{label}_ssp.csv from compute_exposure_analysis.py (EAI already resolved to
each SSP's SLR and population growth). Countries are drawn from the WRI geogunit_109
raster; the geogunit_109->ISO lookup is cached in the output dir.

Usage:
    python analysis/plot_world_map.py \\
        --config  snakemake_workflow/config/config.yml \\
        --exposure-dir <merged_results>/exposure \\
        [--out-dir <figures>/world_maps] \\
        [--years 2050 2100] \\
        [--ssps  SSP1 SSP2 SSP5]
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_utils import catalog_source_path, load_config, retry_transient_io  # noqa: E402
from analysis_figures import (  # noqa: E402
    build_geo109_to_iso_lookup,
    plot_world_map,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--exposure-dir", required=True)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--years", nargs="+", type=int, default=[2050, 2100])
    parser.add_argument("--ssps", nargs="+", default=None, help="default: population_growth.ssps")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.ssps is None:
        args.ssps = cfg["population_growth"]["ssps"]

    viz = cfg["visualization"]

    exp_dir = Path(args.exposure_dir)
    out_dir = Path(args.out_dir or str(
        Path(viz["output_dir"]) / "world_maps"
    ))
    retry_transient_io(out_dir.mkdir, parents=True, exist_ok=True)

    dpi = int(viz["dpi"])
    cmap = viz["cmap_ember"]

    # Forward slashes: the paths go into GDAL "netcdf:<path>:<variable>" names.
    geo109_nc = catalog_source_path(cfg, "geogunit_country_units").as_posix()
    geo107_nc = catalog_source_path(cfg, "geogunit_protection_units").as_posix()
    flopros_xlsx = catalog_source_path(cfg, "flopros_protection_standards").as_posix()
    lookup_cache = out_dir / "geo109_iso_lookup.csv"

    if lookup_cache.exists():
        cache_df = pd.read_csv(lookup_cache, index_col=0)
        geo109_to_iso = dict(zip(cache_df.index.astype(int), cache_df["ISO"].astype(str)))
    else:
        print("Building geogunit_109->ISO lookup (one-time)…")
        geo109_to_iso = build_geo109_to_iso_lookup(
            geo109_nc, geo107_nc, flopros_xlsx,
            subsample=int(viz["geo109_subsample"]),
        )
        pd.DataFrame({"ISO": geo109_to_iso}).to_csv(lookup_cache)

    eai_by_label: dict[str, pd.DataFrame] = {}
    for csv_path in sorted(exp_dir.glob("exposure_*_ssp.csv")):
        label = csv_path.stem.replace("exposure_", "").replace("_ssp", "")
        eai_by_label[label] = pd.read_csv(csv_path, index_col=0)

    if not eai_by_label:
        sys.exit(f"No exposure_*_ssp.csv files found in {exp_dir}")
    columns = [f"EAI_{ssp}_{yr}" for ssp in args.ssps for yr in args.years]
    absent = [f"{label}: {col}" for label, eai_df in eai_by_label.items() for col in columns if col not in eai_df.columns]
    if absent:
        sys.exit(f"Exposure tables in {exp_dir} lack the requested SSP/year columns: {absent}")

    # Shared vmax across all maps for a consistent colour scale.
    global_vmax = max(float(eai_df[col].max()) for eai_df in eai_by_label.values() for col in columns)

    for label, eai_df in eai_by_label.items():
        for ssp in args.ssps:
            for yr in args.years:
                col = f"EAI_{ssp}_{yr}"
                title = f"{label} | {ssp} | {yr}"
                fig = plot_world_map(
                    eai_df[col], geo109_nc, geo109_to_iso,
                    title=title, cmap=cmap, vmax=global_vmax, dpi=dpi,
                    figsize=tuple(viz["world_map_figsize"]),
                    lat_range=tuple(viz["world_map_lat_range"]),
                    downsample=int(viz["world_map_downsample"]),
                )
                fname = out_dir / f"world_map_{label}_{ssp}_{yr}.png"
                fig.savefig(fname, bbox_inches="tight")
                plt.close(fig)
                print(f"  {fname.name}")

    print(f"\nAll world maps written to: {out_dir}")


if __name__ == "__main__":
    main()
