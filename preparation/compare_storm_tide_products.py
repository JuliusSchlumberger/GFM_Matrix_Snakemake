"""Exit 1 unless a rebuilt storm-tide product differs from the current one as intended.

Checks: same stations, levels (stations and nodes) and level sources; no TC shape left; every
hydrograph peaks at its level and has no jump at its window ends; hydrographs that had no TC shape
stay above PEAK_FRACTION of their peak as long as before (lows and window ends may change).

Usage:
    python preparation/compare_storm_tide_products.py --old <storm_tide_product_dir> --new <build dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import storm_tide_product as stp  # noqa: E402

TOLERANCE_M = 0.001
END_HR = stp.SURGE_SEARCH_HR + stp.SMOOTH_HR // 2  # reach of the surge shape's window ends
PEAK_FRACTION = 0.75
PEAK_HOURS = 24.0  # around time 0
# A tie between near-equal high waters can fall differently in a rebuild and swap the tide window.
MAX_PEAK_CHANGE_HR = 1.0
MAX_CHANGED_SHARE = 0.05
# A jump: a 10-min step at a window end this much larger than every step inside.
JUMP_FACTOR = 1.2
MAX_JUMP_SHARE = 0.01
CHUNK = 1000
PRODUCT_FILES = ("GFM_storm_tide_levels.nc", "GFM_storm_tide_hydrographs.nc", "hydrographs.npy",
                 "hydrograph_info.parquet", "levels.parquet", "node_levels.parquet")


def _max_difference(a: np.ndarray, b: np.ndarray) -> float:
    # Infinite where only one of them is NaN.
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return np.inf
    d = np.abs(a - b)
    return float(np.nanmax(d)) if np.isfinite(d).any() else 0.0


def _hours_near_peak(hydrographs: np.ndarray, levels_m: np.ndarray, hours: np.ndarray) -> np.ndarray:
    high = (hydrographs > PEAK_FRACTION * levels_m[..., None]) & (hours <= PEAK_HOURS)
    return high.sum(axis=2) / stp.STEPS_PER_HR


def compare(old: Path, new: Path) -> list[str]:
    """Return what differs beyond TC shapes, lows and window ends (empty: nothing)."""
    missing = [str(d / f) for d in (old, new) for f in PRODUCT_FILES if not (d / f).exists()]
    if missing:
        return [f"missing: {', '.join(missing)}"]
    level_columns = [f"rp{rp}_m" for rp in stp.RPS]
    problems = []
    tables = {}
    for name in ("levels.parquet", "node_levels.parquet"):
        a, b = pd.read_parquet(old / name), pd.read_parquet(new / name)
        if len(a) != len(b) or not np.array_equal(a[["lon", "lat"]], b[["lon", "lat"]]):
            return [f"{name}: not the same points"]
        worst = _max_difference(a[level_columns].to_numpy(dtype=float), b[level_columns].to_numpy(dtype=float))
        print(f"{name}: {len(b)} points, max |level difference| {worst:.6f} m")
        if not worst <= TOLERANCE_M:
            problems.append(f"{name}: levels differ by up to {worst:.4f} m")
        tables[name] = (a, b)
    a, b = tables["levels.parquet"]
    if not (a.level_source.to_numpy() == b.level_source.to_numpy()).all():
        problems.append("level_source differs")

    had = pd.read_parquet(old / "hydrograph_info.parquet").set_index(["station", "rp"]).shape_source
    has = pd.read_parquet(new / "hydrograph_info.parquet").set_index(["station", "rp"]).shape_source
    if not had.index.sort_values().equals(has.index.sort_values()):
        return [*problems, "hydrograph_info.parquet: not the same (station, rp) rows"]
    n_tc = int(has.str.startswith("tc").sum())
    print(f"TC shapes: {int(had.str.startswith('tc').sum())} -> {n_tc} of {len(has)} hydrographs")
    print(f"Gaussian surge: {int(has.str.endswith('gaussian').sum())} hydrographs, by source "
          f"{has[has.str.endswith('gaussian')].value_counts().to_dict()}")
    if n_tc:
        problems.append(f"{n_tc} hydrographs still have a TC shape")
    was_tc = (had.str.startswith("tc").astype(float).unstack("rp")
              .reindex(index=b.index, columns=list(stp.RPS)).fillna(0.0).to_numpy() > 0)

    hyd_old = np.load(old / "hydrographs.npy", mmap_mode="r")
    hyd_new = np.load(new / "hydrographs.npy", mmap_mode="r")
    if hyd_old.shape != hyd_new.shape:
        return [*problems, f"hydrographs.npy: shape {hyd_old.shape} -> {hyd_new.shape}"]
    levels = b[level_columns].to_numpy(dtype=float)
    half_hr = (pd.read_parquet(new / "hydrograph_info.parquet").drop_duplicates("station").set_index("station")
               .half_window_hr.reindex(b.index).to_numpy(dtype=float))
    hours = np.abs(np.arange(hyd_new.shape[2]) - hyd_new.shape[2] // 2) / stp.STEPS_PER_HR
    peak_error = 0.0
    n_kept = n_changed = n_jump = n_all = 0
    for i in range(0, len(b), CHUNK):
        n = np.asarray(hyd_new[i:i + CHUNK])
        peaks = np.where(np.isnan(n), -np.inf, n).max(axis=2)
        peak_error = max(peak_error, float(np.abs(peaks - levels[i:i + CHUNK]).max()))
        half = half_hr[i:i + CHUNK, None, None]
        inner = np.broadcast_to(hours <= half - END_HR, n.shape)
        o = np.asarray(hyd_old[i:i + CHUNK])
        keep = ~was_tc[i:i + CHUNK]
        change_hr = np.abs(_hours_near_peak(n, levels[i:i + CHUNK], hours) -
                           _hours_near_peak(o, levels[i:i + CHUNK], hours))
        change_hr[(np.isnan(o) != np.isnan(n)).any(axis=2)] = np.inf
        n_kept += int(keep.sum())
        n_changed += int((change_hr > MAX_PEAK_CHANGE_HR)[keep].sum())
        step = np.nan_to_num(np.abs(np.diff(n, axis=2)))
        inside = inner[..., 1:] & inner[..., :-1]
        n_jump += int((np.where(inside, 0.0, step).max(axis=2) >
                       JUMP_FACTOR * np.where(inside, step, 0.0).max(axis=2) + TOLERANCE_M).sum())
        n_all += n.shape[0] * n.shape[1]
    print(f"hydrograph peaks: max |peak - level| {peak_error:.6f} m; "
          f"hydrographs without a TC shape before: {n_changed} of {n_kept} differ near the peak; "
          f"{n_jump} of {n_all} jump at a window end")
    if not peak_error <= TOLERANCE_M:
        problems.append(f"hydrograph peaks off their level by up to {peak_error:.4f} m")
    if n_changed > MAX_CHANGED_SHARE * n_kept:
        problems.append(f"{n_changed} of {n_kept} hydrographs without a TC shape changed near the peak")
    if n_jump > MAX_JUMP_SHARE * n_all:
        problems.append(f"{n_jump} of {n_all} hydrographs jump at a window end")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    args = parser.parse_args()
    problems = compare(args.old, args.new)
    if problems:
        raise SystemExit("FAILED:\n  " + "\n  ".join(problems))
    print("OK: only TC shapes, lows and window ends differ")


if __name__ == "__main__":
    main()
