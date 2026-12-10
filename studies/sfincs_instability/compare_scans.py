"""Compare the overshoot of a calibration run's SFINCS runs with the return-period test's RP100 runs.

Reads two scan folders of scan_overshoot.py and the calibration run's tile centres
(<run>/_analysis/tile_selection_metadata.csv). Groups: the RP test at RP100, the calibration run's
tiles that are RP-test tiles (their RP100 runs adopted, so the same maps unless rerun), and its
other tiles. Per group: how many runs are flagged and of which kind, and the flagged and spike-run
shares by forcing peak, swing, rise and peak jump (labels: overshoot_maps, scan_overshoot). Lists the
tiles whose forcing swing exceeds HIGH_SWING_M. Writes comparison.txt and high_forcing_tiles.csv to
the calibration run's scan folder. Entry point `main()`, e.g.
``python compare_scans.py --base-dir-name sfincs_comparison``.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from instability_paths import CONFIG, SCAN_DIR_NAME, data_root, study_dir
from overshoot_maps import OVER_LIMIT_M

HIGH_SWING_M = 8.0  # above the largest real storm tides (Bay of Fundy heads ~9 m above MSL at RP100)
IMPLAUSIBLE_SWING_M = 10.0
REFERENCE = "RP test RP100"
BINS = {"forcing_peak_max_m": [-1, 1, 2, 4, 8, 30], "amp_max_m": [-1, 1, 2, 4, 8, 30],
        "rise_max_m_per_10min": [0, 0.02, 0.05, 0.1, 0.2, 0.4, 5],
        "peak_jump_max_m": [-0.01, 0.05, 0.1, 0.25, 0.5, 1, 20]}


def scan_table(scan_dir: Path, scenario: str) -> pd.DataFrame:
    """Return one row per run of `scenario`: runs.csv, features.csv and the kind of flagged runs."""
    runs = pd.read_csv(scan_dir / "runs.csv")
    features = pd.read_csv(scan_dir / "features.csv").drop(columns=["forcing_peak_max_m"])
    flagged = pd.read_csv(scan_dir / "flagged_runs.csv")[
        ["scenario", "tile_id", "kind", "n_over", "n_over_zb_ge_0", "over_dist_km_median", "over_dist_km_max",
         "over_land_pct_of_flood"]]
    t = runs.merge(features, on=["scenario", "tile_id"]).merge(flagged, on=["scenario", "tile_id"], how="left")
    t = t[t["scenario"] == scenario].copy()
    t["flagged"] = t["excess_tile_max_m"] > OVER_LIMIT_M
    t["spiky"] = t["n_spike_cells"] > 0
    return t


def group_overview(groups: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = {}
    for name, g in groups.items():
        f = g[g["flagged"]]
        rows[name] = {
            "runs": len(g), "flagged": int(f.shape[0]), "flagged %": round(100 * f.shape[0] / max(len(g), 1), 1),
            "runs with spike cells %": round(100 * g["spiky"].mean(), 1),
            "boundary spikes": int((f["kind"] == "boundary spikes").sum()),
            "spikes, >1 km": int((f["kind"] == "spikes, >1 km").sum()),
            "smooth rise": int((f["kind"] == "smooth rise").sum()),
            "over-limit cells per run, median": f["n_over"].median(),
            "distance to boundary, median km": round(f["over_dist_km_median"].median(), 2),
            "all within 1 km %": round(100 * (f["over_dist_km_max"] <= 1).mean(), 0),
            "over-limit cells on land %": round(100 * f["n_over_zb_ge_0"].sum() / max(f["n_over"].sum(), 1), 0),
            "land % of flood, median": round(f["over_land_pct_of_flood"].median(), 3),
            "runs with land > 1 % of flood": int((f["over_land_pct_of_flood"] > 1).sum()),
            "largest excess m": round(g["excess_tile_max_m"].max(), 2)}
    return pd.DataFrame(rows)


def shares_by(groups: dict[str, pd.DataFrame], col: str, flag: str) -> pd.DataFrame:
    out = {}
    for name, g in groups.items():
        s = g.groupby(pd.cut(g[col], BINS[col]), observed=False)[flag].agg(["size", "mean"])
        out[name] = [f"{m:.2f} ({n})" if n else "-" for n, m in zip(s["size"], s["mean"].fillna(0))]
        index = s.index.astype(str)
    return pd.DataFrame(out, index=index)


def high_forcing(table: pd.DataFrame, centres: pd.DataFrame, rp_test_tiles: set[int]) -> pd.DataFrame:
    t = table[table["amp_max_m"] > HIGH_SWING_M].merge(centres, on="tile_id", how="left")
    t["rp_test_tile"] = t["tile_id"].isin(rp_test_tiles)
    t["kind"] = t["kind"].fillna("not flagged")
    cols = ["tile_id", "lon", "lat", "rp_test_tile", "amp_max_m", "forcing_peak_max_m", "forcing_peak_min_m",
            "rise_max_m_per_10min", "peak_jump_max_m", "excess_tile_max_m", "n_excess_tile_gt_0.5", "kind"]
    return t[cols].sort_values("amp_max_m", ascending=False).round(2)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base-dir-name", default="sfincs_comparison")
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--scan-dir", type=Path, help="the calibration run's scan (default <study>/<base-dir-name>_scan)")
    p.add_argument("--rp-test-scan-dir", type=Path, help=f"default <study>/{SCAN_DIR_NAME}")
    p.add_argument("--scenario", default="RP100")
    args = p.parse_args()
    scan_dir = args.scan_dir or study_dir(args.config) / f"{args.base_dir_name}_scan"
    rp_dir = args.rp_test_scan_dir or study_dir(args.config) / SCAN_DIR_NAME

    run = scan_table(scan_dir, args.scenario)
    ref = scan_table(rp_dir, args.scenario)
    rp_tiles = set(pd.read_csv(rp_dir / "runs.csv")["tile_id"])
    groups = {REFERENCE: ref, "sweep: RP-test tiles": run[run["tile_id"].isin(rp_tiles)],
              "sweep: other tiles": run[~run["tile_id"].isin(rp_tiles)]}
    both = run.merge(ref, on="tile_id", suffixes=("", "_ref"))
    differ = both.loc[~np.isclose(both["excess_tile_max_m"], both["excess_tile_max_m_ref"], equal_nan=True), "tile_id"]
    centres = pd.read_csv(Path(data_root(args.config)) / args.base_dir_name / "_analysis" / "tile_selection_metadata.csv")
    high = high_forcing(run, centres, rp_tiles)
    high.to_csv(scan_dir / "high_forcing_tiles.csv", index=False)

    pd.set_option("display.width", 200)
    lines = [f"{args.base_dir_name} at {args.scenario} vs the RP test; RP-test tiles in the run {len(both)}, "
             f"excess differs on {len(differ)}: {sorted(differ)}", "", group_overview(groups).to_string()]
    for col in BINS:
        lines += ["", f"share of runs flagged (runs) by {col}:", shares_by(groups, col, "flagged").to_string()]
    lines += ["", f"forcing swing above {HIGH_SWING_M:g} m: {len(high)} tiles ({int(high['rp_test_tile'].sum())} in the "
              f"RP test), above {IMPLAUSIBLE_SWING_M:g} m: {int((high['amp_max_m'] > IMPLAUSIBLE_SWING_M).sum())}; "
              f"flagged {int((high['kind'] != 'not flagged').sum())}", high.to_string(index=False)]
    text = "\n".join(lines) + "\n"
    (scan_dir / "comparison.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
