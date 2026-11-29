"""Compare SFINCS over the windows of the window test, and score every calibration run against each.

Writes to {base}: window_test_tiles.csv (SFINCS flooded area and exposed people per tile and
window), window_test_runs.csv (agreement counts per tile, window and flood-model run) and
window_test_pooled.csv (scores pooled over the tiles that have every window). "reference" is the
calibration's own SFINCS run; "control" repeats its window and shows what the rebuild alone changes.
Runs under hydromt-sfincs-dev; the flood-model runs are read from the calibration.

Usage:
    python compare_window_test.py --config <resolved_config.yml> --tiles 970 1041
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flood_agreement import metrics_from_counts  # noqa: E402
from generate_window_test_jobs import WINDOWS_HR  # noqa: E402
from gfm_config import read_root  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from process_pool import available_cpus  # noqa: E402

REFERENCE = "reference"
COUNTS = [f"{k}_{u}" for u in ("km2", "pop") for k in ("matched", "model_only", "sfincs_only")]


def complete_tiles(tiles: pd.DataFrame, windows: list[str]) -> list[str]:
    """Return the tiles that have every window."""
    n = tiles[tiles["window"].isin(windows)].groupby("tile_id")["window"].nunique()
    return sorted(n[n == len(windows)].index)


def pooled_scores(runs: pd.DataFrame) -> pd.DataFrame:
    """Pool the counts of every (window, run) over tiles and score them, by area and by people."""
    keys = ["window", "variant", "parameter", "run_key"]
    out = runs.groupby(keys, dropna=False, sort=False)[COUNTS].sum().reset_index()
    for unit, suffix in (("km2", ""), ("pop", "_pop")):
        scores = [metrics_from_counts(*c) for c in out[[f"{k}_{unit}" for k in ("matched", "model_only", "sfincs_only")]].to_numpy()]
        out = out.join(pd.DataFrame(scores, index=out.index)[["HT", "FAR", "CSI", "bias"]].add_suffix(suffix))
    return out


def _score(job: tuple) -> tuple[dict, list[dict]]:
    from compute_calibration_result import compute_result

    tile_id, window, tile_dir, runs_dir, flooding, pop_path = job
    result, _, _ = compute_result(tile_dir, flooding, pop_path=pop_path, runs_dir=runs_dir)
    if not result["runs"]:
        raise ValueError(f"tile {tile_id} window {window}: no flood-model run on its SFINCS grid")
    tile = {"tile_id": tile_id, "window": window, "sfincs_km2": result["sfincs"]["flooded_km2"],
            "sfincs_exposed_pop": result["sfincs"]["exposed_pop"]}
    rows = [{"tile_id": tile_id, "window": window, "variant": r["variant"], "parameter": r["parameter"],
             "run_key": key, **{c: r["vs_sfincs"][c] for c in COUNTS}} for key, r in result["runs"].items()]
    return tile, rows


def _print_summary(tiles: pd.DataFrame, pooled: pd.DataFrame, complete: list[str], windows: list[str]) -> None:
    t = tiles[tiles["tile_id"].isin(complete)]
    area = t.pivot(index="tile_id", columns="window", values="sfincs_km2")[windows]
    people = t.pivot(index="tile_id", columns="window", values="sfincs_exposed_pop")[windows]
    print(f"\nSFINCS flooded area relative to control ({len(complete)} tile(s) with every window):")
    print(area.div(area["control"], axis=0).round(4).to_string())
    print("pooled area:  ", (area.sum() / area["control"].sum()).round(4).to_dict())
    print("pooled people:", (people.sum() / people["control"].sum()).round(4).to_dict())
    print("\nBest parameter per variant and window (pooled area CSI / population CSI):")
    for variant, g in pooled.dropna(subset=["parameter"]).groupby("variant"):
        cells = []
        for w in windows:
            h = g[g["window"] == w]
            a, p = h.loc[h["CSI"].idxmax()], h.loc[h["CSI_pop"].idxmax()]
            cells.append(f"{w} {a.parameter:g} ({a.CSI:.3f}) / {p.parameter:g} ({p.CSI_pop:.3f})")
        print(f"  {variant}: " + "; ".join(cells))


def main() -> None:
    from compute_calibration_result import DEFAULT_CATALOG, population_path

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="the calibration's resolved_config.yml")
    parser.add_argument("--source-base-dir-name", default="calibration_roughness_SFINCS")
    parser.add_argument("--base-dir-name", default="calibration_window_test")
    parser.add_argument("--tiles", nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=None, help="default: every core this process may use")
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG), help="data catalog holding the population raster")
    args = parser.parse_args()

    root = read_root(Path(args.config))
    source, base = root / args.source_base_dir_name, root / args.base_dir_name
    flooding = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))["simulation"]["flooding"]
    pop_path = population_path(Path(args.config), Path(args.catalog))
    windows = [REFERENCE, *WINDOWS_HR]
    jobs, missing = [], []
    for t in args.tiles:
        for w in windows:
            tile_dir = source / t if w == REFERENCE else base / w / t
            if (tile_dir / "sfincs_model" / "hmax_subgrid.tif").exists():
                jobs.append((t, w, tile_dir, source / t / "outputs", flooding, pop_path))
            else:
                missing.append(f"{t}/{w}")
    tile_rows, run_rows = [], []
    with ProcessPoolExecutor(args.workers or available_cpus()) as pool:
        for tile, rows in pool.map(_score, jobs):
            tile_rows.append(tile)
            run_rows += rows
            print(f"  tile {tile['tile_id']} {tile['window']}: SFINCS {tile['sfincs_km2']:.1f} km2", flush=True)
    tiles, runs = pd.DataFrame(tile_rows), pd.DataFrame(run_rows)
    tiles.to_csv(base / "window_test_tiles.csv", index=False)
    runs.to_csv(base / "window_test_runs.csv", index=False)
    complete = complete_tiles(tiles, windows)
    if complete:
        pooled = pooled_scores(runs[runs["tile_id"].isin(complete)])
        pooled.to_csv(base / "window_test_pooled.csv", index=False)
        _print_summary(tiles, pooled, complete, windows)
    print(f"Wrote window_test_*.csv in {base}")
    if missing:
        print("Missing windows:", ", ".join(missing))
        sys.exit(1)


if __name__ == "__main__":
    main()
