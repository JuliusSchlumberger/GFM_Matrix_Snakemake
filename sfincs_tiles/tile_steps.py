"""Per-tile file chores of run_final_tile.sh: input links, kept model files, step stamps.

The tile folder keeps only what a later step reads: the linked inputs, KEPT_BUILD_FILES, the SFINCS
map and logs, hmax_subgrid.tif and outputs/; the rest of the model (sfincs_subgrid.nc, sfincs.ini,
prep rasters) exists only on node-local scratch. Each step records what it was made from in
outputs/stamps/<step>.json (input sizes and mtimes, settings) and is done only while that matches.
Runs in either env.

Usage (run_final_tile.sh):
    python tile_steps.py inputs-dir --config <cfg> --tile-id 1122
    python tile_steps.py link <src file> <dst file>
    python tile_steps.py link-same-hop --config <cfg> --tile-id 1122 --inputs-dir <tile dir>/inputs
    python tile_steps.py install <scratch model dir> <tile model dir>
    python tile_steps.py state build --tile-dir <dir> --config <cfg> [--setting KEY=VALUE ...]   # current|stale
    python tile_steps.py record build --tile-dir <dir> --config <cfg> [--setting KEY=VALUE ...]
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_paths import (  # noqa: E402
    ANALYSIS_DIR, BOUNDARIES_FILENAME, HYDROGRAPHS_NAME, LAKE_RIVER_SURFACE_NAME, RUNS_NAME, SAME_HOP_SURFACES_DIR,
    SECOND_SURFACE_DIR, calibration_return_period, calibration_waterlevel_name, run_suffix, same_hop_surfaces,
)

MODEL_DIR = "sfincs_model"
STAMPS_DIR = "outputs/stamps"
INPUT_NAMES = ("tile_geometry.gpkg", "dem.tif", "mask.tif", "friction.tif", BOUNDARIES_FILENAME)
# Build products kept in the tile folder. sfincs.msk/.ind: the grid SfincsModel reads for the
# downscale and the scoring; sfincs.bzs gzipped (SFINCS reads the plain file on scratch).
KEPT_BUILD_FILES = ("sfincs.inp", "sfincs.bnd", "sfincs.bzs.gz", "sfincs.msk", "sfincs.ind",
                    "matched_boundary_points.gpkg", HYDROGRAPHS_NAME, "subgrid/dep_subgrid.tif",
                    "subgrid/manning_subgrid.tif")
HMAX_NAME = "hmax_subgrid.tif"
STEPS = ("build", "models", "sfincs_run", "downscale", "result")
# Config entries each step depends on (dotted keys of the resolved config).
BUILD_KEYS = ("simulation.flooding.knn", "simulation.flooding.idw_power", "simulation.flooding.lake_river_surface",
              "boundary_conditions", "sfincs.coast_offset_cells", "sfincs.start_ramp_hr", "sfincs.advection")
MODEL_KEYS = ("simulation.flooding", "boundary_conditions")
RESULT_KEYS = ("simulation.flooding",)


def link_or_copy(src: Path, dst: Path) -> str:
    """Make `dst` a hardlink of `src`, or a copy (mtime kept) where linking fails; return which.

    `dst` is replaced by a rename and left alone when it already is `src` or an identical copy.
    A link follows no later change of `src` in place: production replaces its inputs (temp file +
    rename), so a regenerated input is a new file that the next link picks up.
    """
    if dst.exists():
        if os.path.samefile(src, dst):
            return "linked"
        s, d = src.stat(), dst.stat()
        if (s.st_size, s.st_mtime_ns) == (d.st_size, d.st_mtime_ns):
            return "copied"
    tmp = dst.with_name(f".{dst.name}.tmp{os.getpid()}")
    tmp.unlink(missing_ok=True)
    try:
        try:
            os.link(src, tmp)
            how = "linked"
        except OSError:
            shutil.copy2(src, tmp)
            how = "copied"
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return how


def link_same_hop_surfaces(config_path: Path, tile_id: int, inputs_dir: Path) -> list[str]:
    """Link the same-hop partners' second lake/river surfaces into `inputs_dir`; return a line per file.

    With them the tile's surface is production's (rule compute_lake_river_surface). Partners are
    `tiles.hop_partners` on the production tile grid; links of other tiles are removed. A production
    run without the tile's own second surface took no same-hop partner's either: it gets none. Raises
    FileNotFoundError where production has the tile's second surface but not a partner's.
    """
    from gfm_config import tile_grid_path, tile_inputs_root
    from tiles import hop_partners, load_tile_grid

    def second_surface(tile: int) -> Path:
        return tile_inputs_root(config_path) / str(tile) / "inputs" / SECOND_SURFACE_DIR / LAKE_RIVER_SURFACE_NAME

    lines = []
    sources = {}
    if second_surface(tile_id).exists():
        _, same = hop_partners(load_tile_grid(tile_grid_path(config_path)))
        sources = {f"{p}_{LAKE_RIVER_SURFACE_NAME}": second_surface(p) for p in same[tile_id]}
        missing = sorted(str(src) for src in sources.values() if not src.exists())
        if missing:
            raise FileNotFoundError(f"tile {tile_id}: production has its second lake/river surface but not its "
                                    f"same-hop partners' {missing}")
    else:
        lines.append(f"production has no second lake/river surface for tile {tile_id}: no same-hop partner surfaces")
    links = inputs_dir / SAME_HOP_SURFACES_DIR
    for stale in same_hop_surfaces(inputs_dir):
        if stale.name not in sources:
            stale.unlink()
            lines.append(f"{stale.name}: removed")
    if sources:
        links.mkdir(parents=True, exist_ok=True)
    lines.extend(f"{name}: {link_or_copy(src, links / name)}" for name, src in sorted(sources.items()))
    return lines


def _bitwise_equal(a, b) -> bool:
    import numpy as np

    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(
        np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8))


def _same_nodata(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is b
    return a == b or (math.isnan(a) and math.isnan(b))


def write_overview_free_geotiff(src: Path, dst: Path) -> None:
    """Write raster `src` to `dst` as GTiff zstd, tiled 512, without overviews; tags kept.

    Floats get predictor 3. Raises ValueError unless `dst` reads back bit-identical to `src`.
    """
    import numpy as np
    import rasterio

    with rasterio.open(src) as s:
        data, tags = s.read(), s.tags()
        profile = {"driver": "GTiff", "dtype": s.dtypes[0], "count": s.count, "width": s.width,
                   "height": s.height, "crs": s.crs, "transform": s.transform, "nodata": s.nodata,
                   "compress": "zstd", "predictor": 3 if np.dtype(s.dtypes[0]).kind == "f" else 1,
                   "tiled": True, "blockxsize": 512, "blockysize": 512}
    with rasterio.open(dst, "w", **profile) as d:
        d.write(data)
        d.update_tags(**tags)
    with rasterio.open(dst) as d:
        if d.overviews(1) or not _bitwise_equal(d.read(), data):
            raise ValueError(f"{dst}: rewrite of {src} is not bit-identical or has overviews")


def _same_raster(a: Path, b: Path) -> bool:
    import rasterio

    with rasterio.open(a) as ra, rasterio.open(b) as rb:
        if (ra.count, ra.dtypes, ra.shape, ra.crs, ra.transform) != (rb.count, rb.dtypes, rb.shape, rb.crs,
                                                                       rb.transform):
            return False
        return _same_nodata(ra.nodata, rb.nodata) and _bitwise_equal(ra.read(), rb.read())


def _same_npz(a: Path, b: Path) -> bool:
    import numpy as np

    with np.load(a) as fa, np.load(b) as fb:
        return sorted(fa.files) == sorted(fb.files) and all(_bitwise_equal(fa[k], fb[k]) for k in fa.files)


def _same_vector(a: Path, b: Path) -> bool:
    import geopandas as gpd

    ga, gb = gpd.read_file(a), gpd.read_file(b)
    return ga.crs == gb.crs and list(ga.columns) == list(gb.columns) and ga.to_wkb().equals(gb.to_wkb())


def same_content(a: Path, b: Path) -> bool:
    """Return whether two files hold the same data (GeoTIFF pixels, npz arrays, gpkg features, bytes).

    Format-aware because GPKG and npz record their write time.
    """
    suffix = b.suffix
    if suffix == ".tif":
        return _same_raster(a, b)
    if suffix == ".npz":
        return _same_npz(a, b)
    if suffix == ".gpkg":
        return _same_vector(a, b)
    if suffix == ".gz":
        return gzip.decompress(a.read_bytes()) == gzip.decompress(b.read_bytes())
    return a.read_bytes() == b.read_bytes()


def install_file(src: Path, dst: Path) -> bool:
    """Put `src` at `dst` (gzipped for .gz, an overview-free GeoTIFF for .tif); return whether it changed.

    Written to a temp file and renamed; an existing `dst` with the same data is kept, mtime included,
    so the steps that read it stay done.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.tmp{os.getpid()}{dst.suffix}")
    try:
        if dst.suffix == ".gz":
            with open(src, "rb") as f:
                tmp.write_bytes(gzip.compress(f.read(), mtime=0))
        elif dst.suffix == ".tif":
            write_overview_free_geotiff(src, tmp)
        else:
            shutil.copyfile(src, tmp)
        if dst.exists() and same_content(tmp, dst):
            tmp.unlink()
            return False
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return True


def install_model(build_dir: Path, model_dir: Path) -> list[str]:
    """Install the KEPT_BUILD_FILES of a model built in `build_dir` into `model_dir`; return the changed."""
    changed = []
    for name in KEPT_BUILD_FILES:
        src = build_dir / name.removesuffix(".gz")
        if not src.exists():
            raise FileNotFoundError(f"the model build wrote no {src}")
        if install_file(src, model_dir / name):
            changed.append(name)
    return changed


def _config_value(config: dict, dotted: str):
    # A key the config lacks (a calibration made before the key existed) reads as None: its steps are
    # then not current and adoption declines, instead of the comparison raising.
    value = config
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _stat(path: Path) -> list[int] | None:
    try:
        s = path.stat()
    except FileNotFoundError:
        return None
    return [s.st_size, s.st_mtime_ns]


def step_spec(step: str, tile_dir: Path, config_path: Path) -> tuple[list[Path], tuple[str, ...], list[Path]]:
    """Return a step's (input files, config keys, output files)."""
    from boundaries import static_level_inputs, storm_tide_hydrograph_path
    from config_utils import catalog_source_path, load_config

    config = load_config(config_path)
    inputs, model = tile_dir / "inputs", tile_dir / MODEL_DIR
    msl_stations = Path(static_level_inputs(config)["mdt_path"])
    build_inputs = [*(inputs / n for n in INPUT_NAMES), *same_hop_surfaces(inputs), catalog_source_path(config, "gebco"),
                    msl_stations, storm_tide_hydrograph_path(config)]
    build_files = [model / n for n in KEPT_BUILD_FILES]
    grid = [model / n for n in ("sfincs.inp", "sfincs.msk", "sfincs.ind")]
    if step == "build":
        return build_inputs, BUILD_KEYS, build_files
    if step == "models":
        files = [model / n for n in ("subgrid/dep_subgrid.tif", "subgrid/manning_subgrid.tif", HYDROGRAPHS_NAME,
                                     "matched_boundary_points.gpkg", "sfincs.inp")]
        return ([*files, *(inputs / n for n in ("dem.tif", "mask.tif", BOUNDARIES_FILENAME)),
                 *same_hop_surfaces(inputs), msl_stations], MODEL_KEYS, [tile_dir / "outputs" / RUNS_NAME])
    if step == "sfincs_run":
        return [*build_inputs, *build_files], BUILD_KEYS, [model / "sfincs_map.nc"]
    if step == "downscale":
        return ([model / "sfincs_map.nc", *grid, model / "subgrid/dep_subgrid.tif", inputs / "mask.tif"], (),
                [model / HMAX_NAME])
    if step == "result":
        outputs = tile_dir / "outputs"
        runs = sorted(outputs.glob(f"*{run_suffix(calibration_return_period(config), calibration_waterlevel_name(config))}"))
        return ([model / HMAX_NAME, *grid, model / "matched_boundary_points.gpkg", inputs / "mask.tif",
                 outputs / RUNS_NAME, *runs, tile_dir.parent / ANALYSIS_DIR / "tile_selection.gpkg",
                 catalog_source_path(config, "population")],
                RESULT_KEYS, [outputs / "calibration_result.json"])
    raise ValueError(f"unknown step {step!r} (one of {', '.join(STEPS)})")


def fingerprint(step: str, tile_dir: Path, config_path: Path, settings: dict[str, str]) -> dict:
    """Return what a step is made from: its inputs' [size, mtime_ns] (None if absent) and settings."""
    from config_utils import load_config

    inputs, keys, _ = step_spec(step, tile_dir, config_path)
    config = load_config(config_path)
    fp = {"inputs": {str(p): _stat(p) for p in inputs}, "settings": dict(sorted(settings.items())),
          "config": {k: _config_value(config, k) for k in keys}}
    return json.loads(json.dumps(fp, sort_keys=True))


def stamp_path(tile_dir: Path, step: str) -> Path:
    return tile_dir / STAMPS_DIR / f"{step}.json"


def is_current(step: str, tile_dir: Path, config_path: Path, settings: dict[str, str]) -> bool:
    """Return whether a step's outputs exist and its stamp matches what it would be made from now."""
    stamp = stamp_path(tile_dir, step)
    if not stamp.exists() or not all(p.exists() for p in step_spec(step, tile_dir, config_path)[2]):
        return False
    return json.loads(stamp.read_text(encoding="utf-8")) == fingerprint(step, tile_dir, config_path, settings)


def record(step: str, tile_dir: Path, config_path: Path, settings: dict[str, str]) -> None:
    """Write a step's stamp (temp file + rename)."""
    stamp = stamp_path(tile_dir, step)
    stamp.parent.mkdir(parents=True, exist_ok=True)
    tmp = stamp.with_name(f".{stamp.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(fingerprint(step, tile_dir, config_path, settings), indent=1), encoding="utf-8")
    os.replace(tmp, stamp)


def parse_settings(pairs: list[str]) -> dict[str, str]:
    """Parse KEY=VALUE pairs (the --setting arguments) into a dict."""
    out = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"--setting {pair!r}: need KEY=VALUE")
        out[key] = value
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inputs-dir", help="print a tile's production inputs directory")
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--tile-id", required=True)
    p = sub.add_parser("link", help="hardlink (or copy) one input into the tile folder")
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p = sub.add_parser("link-same-hop", help="link the same-hop partners' production second lake/river surfaces")
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--tile-id", required=True, type=int)
    p.add_argument("--inputs-dir", required=True, type=Path)
    p = sub.add_parser("install", help="install a scratch model's kept files into the tile folder")
    p.add_argument("build_dir", type=Path)
    p.add_argument("model_dir", type=Path)
    for name in ("state", "record"):
        p = sub.add_parser(name, help="print current|stale" if name == "state" else "write the step's stamp")
        p.add_argument("step", choices=STEPS)
        p.add_argument("--tile-dir", required=True, type=Path)
        p.add_argument("--config", required=True, type=Path)
        p.add_argument("--setting", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)

    if args.command == "inputs-dir":
        from gfm_config import tile_inputs_root

        print(tile_inputs_root(args.config) / args.tile_id / "inputs")
    elif args.command == "link":
        print(f"  {args.dst.name}: {link_or_copy(args.src, args.dst)}")
    elif args.command == "link-same-hop":
        for line in link_same_hop_surfaces(args.config, args.tile_id, args.inputs_dir):
            print(f"  {line}")
    elif args.command == "install":
        changed = install_model(args.build_dir, args.model_dir)
        print(f"  kept model files: {len(KEPT_BUILD_FILES) - len(changed)} unchanged"
              + (f", written: {', '.join(changed)}" if changed else ""))
    elif args.command == "state":
        print("current" if is_current(args.step, args.tile_dir, args.config, parse_settings(args.setting)) else "stale")
    else:
        record(args.step, args.tile_dir, args.config, parse_settings(args.setting))


if __name__ == "__main__":
    main()
