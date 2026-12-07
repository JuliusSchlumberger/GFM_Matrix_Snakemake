"""Plot the Bangkok / Chao Phraya EAI (people) time series, one panel per SSP.

No sub-national SSP growth projection exists, so the case-polygon exposure is scaled
by Thailand's national growth factor. Each year reads the case at the global level plus the
AR6 land motion of the station nearest the polygon's centroid (src/land_motion.py).

Usage:
    python plot_bangkok_eai_timeseries.py \\
        --config snakemake_workflow/config/bangkok_chao_phraya_materialized.yml \\
        --exposure-csv <merged_outputs>/exposure/bangkok_case_exposure.csv \\
        --case-polygon-gpkg <run_root>/bangkok_chao_phraya_domain.gpkg --case-polygon-layer bangkok_tile
"""

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))
from compute_exposure_analysis import load_land_motion  # noqa: E402
from config_utils import load_config, load_data_catalog, merged_waterlevel_names, return_period_years  # noqa: E402
from exposure_analysis import STATIC_RETURN_PERIOD, _trapezoid_eai, eai_return_periods, resolve_ssp_scenario_eai  # noqa: E402
from land_motion import LAND_MOTION_COLUMN  # noqa: E402
from output_paths import STATIC_EVENT  # noqa: E402
from population_growth import load_ssp_growth_factors  # noqa: E402
from analysis_figures import load_slr_trajectories, ssp_rcp_label  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CASE_ISO = "THA"


def main() -> None:
    _default_cfg = str(_REPO_ROOT / "snakemake_workflow" / "config" / "bangkok_chao_phraya_materialized.yml")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=_default_cfg)
    parser.add_argument("--exposure-csv", required=True)
    parser.add_argument("--case-polygon-gpkg", required=True)
    parser.add_argument("--case-polygon-layer", default="bangkok_tile")
    parser.add_argument("--out-dir", default=None, help="default: visualization.output_dir")
    args = parser.parse_args()

    cfg = load_config(args.config)
    viz = cfg["visualization"]
    bc = cfg["boundary_conditions"]
    return_periods = bc["return_periods"]
    waterlevel_names = merged_waterlevel_names(bc, cfg["adaptation"])
    slr_mm_values = sorted(int(s.split("_")[1]) for s in waterlevel_names)
    slr_order = [f"SLR_{mm}" for mm in slr_mm_values]

    df = pd.read_csv(args.exposure_csv)
    df["return_period"] = [STATIC_RETURN_PERIOD if rp == STATIC_EVENT else return_period_years(rp)  # "RP100" -> 100
                           for rp in df["return_period"]]
    rps = eai_return_periods(return_periods)

    # Trapezoidal integration over 1/RP from the static flood (p = 1); columns follow slr_mm_values.
    eai_by_slr = {}
    for slr in slr_order:
        sub = df[df["waterlevel_name"] == slr].set_index("return_period").reindex(rps)
        if sub["exposed_population"].isna().any():
            raise ValueError(f"{args.exposure_csv}: {slr} has no row for return period(s) "
                             f"{list(sub.index[sub['exposed_population'].isna()])} (1 = static flood)")
        exposures = sub["exposed_population"].to_numpy(dtype=float).reshape(1, -1)
        eai_by_slr[slr] = float(_trapezoid_eai(exposures, rps)[0])
    eai_df = pd.DataFrame([eai_by_slr], index=[_CASE_ISO])[slr_order]
    print("EAI-vs-SLR (discrete, simulated points):")
    print(eai_df.to_string())

    traj_path = viz["slr_trajectories_csv"]
    traj_full = load_slr_trajectories(traj_path)
    p50_cols = {c: c.replace("_p50", "") for c in traj_full.columns if c.endswith("_p50")}
    slr_traj = traj_full[list(p50_cols)].rename(columns=p50_cols)

    catalog = load_data_catalog(cfg)
    growth_df = load_ssp_growth_factors(catalog.get_source("ssp_population_growth_factors").path)

    ssps = cfg["population_growth"]["ssps"]
    years = cfg["population_growth"]["output_years"]
    # The AR6 grid is 1 degree: one land motion for the case polygon.
    land_motion = load_land_motion(cfg, catalog, return_periods, waterlevel_names)
    centroid = gpd.read_file(args.case_polygon_gpkg, layer=args.case_polygon_layer).to_crs(4326).unary_union.centroid
    nearest = int(np.argmin(np.hypot(*(land_motion.station_lonlat - [centroid.x, centroid.y]).T)))
    rate = float(land_motion.station_mm_per_yr[nearest])
    print(f"Land motion of the case: {rate:+.2f} mm/yr of global-mean SLR (+ = sinking)")
    eai_by_class = eai_df.set_axis(pd.MultiIndex.from_tuples([(_CASE_ISO, rate)], names=["ISO", LAND_MOTION_COLUMN]))
    resolved = resolve_ssp_scenario_eai(eai_by_class, slr_mm_values, growth_df, ssps, years, slr_traj, [_CASE_ISO])
    row = resolved.loc[_CASE_ISO]

    out_dir = Path(args.out_dir) if args.out_dir else Path(viz["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    ssp_colors = viz["ssp_colors"]
    ssp_rcp_codes = viz["ssp_rcp_codes"]
    ssps_avail = [s for s in ssps if any(c.startswith(f"EAI_{s}_") for c in resolved.columns)]

    fig, axes = plt.subplots(1, len(ssps_avail), figsize=(4 * len(ssps_avail) + 2, 5), sharey=True)
    if len(ssps_avail) == 1:
        axes = [axes]

    for ax, ssp in zip(axes, ssps_avail):
        col = ssp_colors.get(ssp, "#444444")
        yrs = [yr for yr in years if f"EAI_{ssp}_{yr}" in resolved.columns]
        vals = [float(row[f"EAI_{ssp}_{yr}"]) for yr in yrs]
        ax.plot(yrs, vals, marker="o", markersize=4, linewidth=2, color=col)
        ax.set_title(ssp_rcp_label(ssp, ssp_rcp_codes), color=col, fontsize=10)
        ax.set_xlabel("Year")
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("Expected annual impacted population (people)")
    fig.suptitle("Bangkok / Chao Phraya case study: EAI over time", y=1.02)
    fig.tight_layout()

    out_path = out_dir / "bangkok_eai_timeseries.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
