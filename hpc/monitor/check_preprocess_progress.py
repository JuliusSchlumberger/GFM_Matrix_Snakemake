"""Report preprocessing progress by counting per-tile input files (read-only).

Usage:
    python hpc/monitor/check_preprocess_progress.py [--config path/to/config.yml] [--watch SECONDS]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from boundaries import BOUNDARIES_FILENAME  # noqa: E402
from config_utils import load_config  # noqa: E402
from progress_report import progress_bar, run_report  # noqa: E402
from tiles import load_tile_grid  # noqa: E402


def _count_progress(inputs_root: Path, tile_ids: list[int]) -> dict:
    names = ("tile_geometry.gpkg", "model_bbox.json", "dem.tif", "mask.tif", "friction.tif",
             "first/lake_river_surface.tif", "second/lake_river_surface.tif", "lake_river_surface.tif",
             BOUNDARIES_FILENAME)
    counts = dict.fromkeys(names, 0)
    for tid in tile_ids:
        inputs_dir = inputs_root / str(tid) / "inputs"
        if not inputs_dir.is_dir():
            continue
        entries = set(p.name for p in inputs_dir.iterdir())
        for key in counts:
            if key in entries or ("/" in key and (inputs_dir / key).exists()):
                counts[key] += 1
    return {"n_tiles": len(tile_ids), "counts": counts}


def _print_report(report: dict) -> None:
    n_tiles = report["n_tiles"]
    print(f"Tile grid: {n_tiles} tiles")
    for key, n in report["counts"].items():
        pct = 100 * n / n_tiles if n_tiles else 0
        print(f"  {key:<29} [{progress_bar(n, n_tiles)}] {n:>5}/{n_tiles} ({pct:5.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _default_cfg = str(Path(__file__).resolve().parents[2] / "snakemake_workflow" / "config" / "config.yml")
    parser.add_argument("--config", default=_default_cfg, help=f"path to config.yml (default: {_default_cfg})")
    parser.add_argument("--watch", type=float, default=None, metavar="SECONDS",
                         help="re-check and reprint every SECONDS until interrupted (Ctrl+C), "
                              "instead of a single one-shot report")
    args = parser.parse_args()

    cfg = load_config(Path(args.config).resolve())
    tile_gdf = load_tile_grid(cfg["tile_grid"]["path"])
    tile_ids = sorted(tile_gdf["tile_id"].astype(int).tolist())
    inputs_root = Path(cfg["simulation"]["preprocessing_inputs_dir"] or cfg["simulation"]["model_outputs"])
    run_report(lambda: _print_report(_count_progress(inputs_root, tile_ids)), args.watch)


if __name__ == "__main__":
    main()
