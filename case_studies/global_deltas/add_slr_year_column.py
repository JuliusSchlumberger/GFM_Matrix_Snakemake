"""Add the year each row's SLR magnitude is reached to the delta flood-extent CSV.

Year = first year the `ssp_scenario` median AR6 trajectory (mm, relative to 2020;
from extract_slr_trajectories.py) plus the delta's land motion (`land_motion_mm_per_yr`,
compute_delta_flood_extent.py) reaches the row's `waterlevel_name`
(`land_motion.year_level_reached`). Targets not reached by the 2150 end of the data are NaN,
not clamped (the ssp126/ssp245 medians alone top out at 632/870 mm).

Usage:
    python add_slr_year_column.py
    python add_slr_year_column.py --csv path/to/delta_flood_extent.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from delta_paths import delta_study_dirs  # noqa: E402
from config_utils import load_config, retry_transient_io  # noqa: E402
from land_motion import LAND_MOTION_COLUMN, year_level_reached  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]


def year_for_slr(traj_df: pd.DataFrame, ssp_scenario: str, target_mm: float, ssp_rcp_codes: dict[str, int],
                 land_motion_mm_per_yr: float = 0.0) -> float:
    """Return the year the median trajectory plus land motion reaches `target_mm` (mm, rel. 2020), or NaN."""
    code = int(ssp_scenario.replace("ssp", ""))
    matches = [label for label, c in ssp_rcp_codes.items() if c == code]
    if not matches:
        return float("nan")
    col = f"{matches[0]}_p50"
    if col not in traj_df.columns:
        return float("nan")
    return year_level_reached(traj_df.index.to_numpy(dtype=float), traj_df[col].to_numpy(dtype=float), target_mm,
                              land_motion_mm_per_yr)


def add_year_column(df: pd.DataFrame, traj_df: pd.DataFrame, ssp_rcp_codes: dict[str, int]) -> pd.DataFrame:
    """Return a copy of `df` with a `year_slr_reached_median` column."""
    if LAND_MOTION_COLUMN not in df.columns:
        raise ValueError(f"no {LAND_MOTION_COLUMN} column: rerun compute_delta_flood_extent.py")
    df = df.copy()
    target_mm = df["waterlevel_name"].str.split("_").str[1].astype(float)
    df["year_slr_reached_median"] = [
        year_for_slr(traj_df, ssp, mm, ssp_rcp_codes, rate)
        for ssp, mm, rate in zip(df["ssp_scenario"], target_mm, df[LAND_MOTION_COLUMN])
    ]
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(_REPO_ROOT / "snakemake_workflow" / "config" / "deltas_ssp126_materialized.yml"),
                        help="a deltas scenario config")
    parser.add_argument("--csv", default=None, help="default: delta_flood_extent.csv one level above the deltas run roots")
    args = parser.parse_args()

    cfg = load_config(args.config)
    csv_path = Path(args.csv) if args.csv else delta_study_dirs(cfg)[0] / "delta_flood_extent.csv"
    viz = cfg["visualization"]
    traj_path = Path(viz["slr_trajectories_csv"])
    ssp_rcp_codes = viz["ssp_rcp_codes"]

    df = pd.read_csv(csv_path)
    traj_df = pd.read_csv(traj_path, index_col="year")
    print(f"{len(df)} row(s) from {csv_path}")
    print(f"SLR trajectory data: {traj_path} (years {traj_df.index.min()}-{traj_df.index.max()})")

    df = add_year_column(df, traj_df, ssp_rcp_codes)
    n_out_of_range = df["year_slr_reached_median"].isna().sum()
    print(f"{n_out_of_range}/{len(df)} row(s) have a target SLR beyond the trajectory's "
          f"{traj_df.index.max()} end-year under their own ssp_scenario median - left NaN (not clamped)")

    retry_transient_io(df.to_csv, csv_path, index=False)
    print(f"Wrote {csv_path} (added year_slr_reached_median column)")


if __name__ == "__main__":
    main()
