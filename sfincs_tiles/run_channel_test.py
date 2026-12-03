"""Run the lake/river channel test: SFINCS and the calibration runs per arm, then score them.

Arms (ARMS): control as the calibration (bank-derived lake/river surface floored at local MSL,
started dry); msl_wet with every lake/river flat at the 2020 local MSL and the sea-connected ones
started wet; carved with the control surface of sea-connected lakes/rivers lowered so it never
falls going upstream and the mouth at local MSL (build_elevation "carved"), started dry. Inputs are read from the calibration (--source-base-dir-name under paths.root) and
never written; everything goes to --out. Per arm the model is built, then SFINCS
(--sfincs-threads) and the flood-model runs (gfm env, --model-workers) run side by side: the runs
need the built subgrid and boundary hydrographs, not SFINCS's output. Finished steps are skipped;
a failed tile is reported and the others go on. Writes channel_test_{tiles,runs,pooled}.csv and
quicklook/. Runs in hydromt-sfincs-dev; SFINCS is --sfincs-exe or --container-cmd/--sfincs-image.

Usage:
    python run_channel_test.py --tiles 159 4 --gfm-python <gfm python> --out <dir>     (local)
    generate_channel_test_job.py writes the HPC job.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from build_elevation import build_combined_elevation, read_msl_stations, write_elevation  # noqa: E402
from build_roughness import build_manning_n  # noqa: E402
from build_sfincs_tile import build_sfincs_tile  # noqa: E402
from calibration_paths import TILE_INPUT_FILES  # noqa: E402
from compare_window_test import COUNTS, complete_tiles, pooled_scores  # noqa: E402
from compute_calibration_result import compute_result, population_path  # noqa: E402
from gfm_config import load_config, msl_inputs, read_root, resolve_catalog_path, storm_tide_hydrograph_path  # noqa: E402
from run_sfincs_tile import compute_max_inundation  # noqa: E402

# arm -> (lake_river_surface, wet_channels)
ARMS = {"control": ("filled", False), "msl_wet": ("msl", True), "carved": ("carved", False)}
COAST_OFFSET_CELLS = 3  # as run_final_tile.sh
PLACEHOLDERS = ("{root}", "{processed_inputs_dir}", "{code_root}")
PREP_RASTERS = ("elevation_combined*.tif", "manning_n*.tif")  # model build inputs, not SFINCS inputs
TILE_ERRORS = (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, RuntimeError, ValueError, KeyError)


def local_config(config_path: Path, out_root: Path) -> dict:
    """Return the merged config with input paths expanded onto paths.root and paths.root = `out_root`."""
    cfg = load_config(config_path)
    root = read_root(config_path).as_posix()
    values = {"{root}": root, "{code_root}": str(cfg["paths"].get("code_root") or _HERE.parent),
              "{processed_inputs_dir}": str(cfg["paths"]["processed_inputs_dir"]).replace("{root}", root)}

    def expand(v):
        if isinstance(v, dict):
            return {k: expand(x) for k, x in v.items()}
        if isinstance(v, list):
            return [expand(x) for x in v]
        if isinstance(v, str):
            for key in PLACEHOLDERS:
                v = v.replace(key, values[key])
        return v

    cfg = expand(cfg)
    cfg["paths"]["root"] = str(out_root)
    return cfg


def sfincs_command(sfincs_exe: Path | None, container_cmd: str | None, sfincs_image: str | None,
                   model_dir: Path) -> list[str]:
    """Return the command that runs SFINCS in `model_dir` (its cwd): the executable or the container."""
    if sfincs_exe is not None:
        return [str(sfincs_exe)]
    return [str(container_cmd), "exec", "-B", f"{model_dir}:/mnt/data", str(sfincs_image), "sfincs"]


def build_arm(tile_id: str, arm: str, source: Path, out_root: Path, config_path: Path, cfg: dict) -> Path:
    """Copy one tile's inputs and build its SFINCS model for `arm`; return the tile directory."""
    surface, wet = ARMS[arm]
    tile_dir = out_root / arm / tile_id
    inputs, sfincs_dir = tile_dir / "inputs", tile_dir / "sfincs_model"
    inputs.mkdir(parents=True, exist_ok=True)
    sfincs_dir.mkdir(parents=True, exist_ok=True)
    for name in TILE_INPUT_FILES:
        if not (inputs / name).exists():
            shutil.copy2(source / tile_id / "inputs" / name, inputs / name)
    flooding = cfg["simulation"]["flooding"]
    if not (sfincs_dir / "elevation_combined.tif").exists():
        catalog = _HERE.parent / "snakemake_workflow" / "config" / "data_catalog_gfm.yml"
        combined, info = build_combined_elevation(
            inputs / "dem.tif", inputs / "mask.tif", resolve_catalog_path(catalog, read_root(config_path), "gebco"),
            read_msl_stations(*msl_inputs(config_path)), int(flooding["knn"]), float(flooding["idw_power"]),
            {**flooding["lake_river_surface"], "method": surface})
        write_elevation(sfincs_dir / "elevation_combined.tif", combined, info)
        carved = (f", {info['n_lake_river_lowered']} of {info['n_lake_river_sea_connected']} sea-connected px lowered "
                  f"(max {info['lake_river_lowered_max_m']:.2f} m)" if "n_lake_river_sea_connected" in info else "")
        print(f"tile {tile_id} {arm}: elevation, local MSL {info['msl_m_min']:+.3f}..{info['msl_m_max']:+.3f} m, "
              f"{info['n_lake_river_at_msl']} of {info['n_lake_river_cells']} lake/river px at MSL{carved}", flush=True)
    if not (sfincs_dir / "manning_n.tif").exists():
        build_manning_n(inputs / "friction.tif", sfincs_dir / "manning_n.tif")
    if not (sfincs_dir / "sfincs.inp").exists() or not (sfincs_dir / "subgrid" / "dep_subgrid.tif").exists():
        seed_rule = {"knn": flooding["knn"], "idw_power": flooding["idw_power"],
                     "river_code": cfg["tile_generation"]["river_code"]}
        build_sfincs_tile(tile_id, out_root, base_dir_name=arm, boundary_mode="coast", seed_rule=seed_rule,
                          hydrograph_nc=storm_tide_hydrograph_path(config_path),
                          coast_offset_cells=COAST_OFFSET_CELLS, wet_channels=wet)
    return tile_dir


def run_sfincs(sfincs_dir: Path, command_for, threads: int, timeout_s: float, stage_dir: Path | None) -> None:
    """Run SFINCS on the built model, in node-local `stage_dir` if given; log to sfincs_run.log.

    `command_for(model_dir)` returns the command (`sfincs_command`). sfincs_map.nc is copied back
    under a temporary name and renamed once complete.
    """
    work = sfincs_dir
    if stage_dir is not None:
        work = stage_dir / f"sfincs_{sfincs_dir.parent.parent.name}_{sfincs_dir.parent.name}_{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(sfincs_dir, work, ignore=shutil.ignore_patterns(*PREP_RASTERS))
    # Unbuffered Fortran stdout (gfortran / Intel), so sfincs_run.log shows "% complete" as it runs.
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "APPTAINERENV_OMP_NUM_THREADS": str(threads),
           "GFORTRAN_UNBUFFERED_PRECONNECTED": "y", "APPTAINERENV_GFORTRAN_UNBUFFERED_PRECONNECTED": "y",
           "FORT_BUFFERED": "false", "APPTAINERENV_FORT_BUFFERED": "false"}
    t0 = time.monotonic()
    try:
        with open(sfincs_dir / "sfincs_run.log", "w", encoding="utf-8") as log:
            subprocess.run(command_for(work), cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
                           timeout=timeout_s, check=True)
        if work != sfincs_dir:
            shutil.copy2(work / "sfincs_map.nc", sfincs_dir / "sfincs_map.nc.part")
            (sfincs_dir / "sfincs_map.nc.part").replace(sfincs_dir / "sfincs_map.nc")
            if (work / "sfincs.log").exists():
                shutil.copy2(work / "sfincs.log", sfincs_dir / "sfincs.log")
    finally:
        if work != sfincs_dir:
            shutil.rmtree(work, ignore_errors=True)
    print(f"{sfincs_dir.parent.name} {sfincs_dir.parent.parent.name}: SFINCS ran in "
          f"{(time.monotonic() - t0) / 60:.1f} min on {threads} thread(s)", flush=True)


def run_arm(tile_id: str, arm: str, tile_dir: Path, local_cfg_path: Path, gfm_python: Path, model_workers: int | None,
            command_for, sfincs_threads: int, timeout_s: float, stage_dir: Path | None) -> None:
    """Run SFINCS and the flood-model runs of one built arm side by side, then downscale SFINCS."""
    sfincs_dir = tile_dir / "sfincs_model"
    models = [str(gfm_python), str(_HERE / "run_calibration_models.py"), "--config", str(local_cfg_path),
              "--tile-id", tile_id, "--base-dir-name", arm]
    if model_workers:
        models += ["--workers", str(model_workers)]
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(subprocess.run, models, check=True)]
        if not (sfincs_dir / "sfincs_map.nc").exists():
            jobs.append(pool.submit(run_sfincs, sfincs_dir, command_for, sfincs_threads, timeout_s, stage_dir))
        for job in jobs:
            job.result()
    if not (sfincs_dir / "hmax_subgrid.tif").exists():
        compute_max_inundation(sfincs_dir, tile_dir / "inputs" / "mask.tif")


def score(tiles: list[str], arms: list[str], out_root: Path, flooding: dict, pop_path: Path) -> None:
    """Score every flood-model run against its arm's SFINCS; write and print the comparison."""
    tile_rows, run_rows = [], []
    for t in tiles:
        for arm in arms:
            result, _, _ = compute_result(out_root / arm / t, flooding, pop_path=pop_path)
            tile_rows.append({"tile_id": t, "window": arm, "sfincs_km2": result["sfincs"]["flooded_km2"],
                              "sfincs_exposed_pop": result["sfincs"]["exposed_pop"]})
            run_rows += [{"tile_id": t, "window": arm, "variant": r["variant"], "parameter": r["parameter"],
                          "run_key": key, **{c: r["vs_sfincs"][c] for c in COUNTS}}
                         for key, r in result["runs"].items()]
    tiles_df, runs_df = pd.DataFrame(tile_rows), pd.DataFrame(run_rows)
    pooled = pooled_scores(runs_df[runs_df["tile_id"].isin(complete_tiles(tiles_df, arms))])
    for name, df in (("tiles", tiles_df), ("runs", runs_df), ("pooled", pooled)):
        df.rename(columns={"window": "arm"}).to_csv(out_root / f"channel_test_{name}.csv", index=False)

    area = tiles_df.pivot(index="tile_id", columns="window", values="sfincs_km2")[arms]
    print("\nSFINCS flooded land (km2):")
    print(area.round(3).to_string())
    print("\nBest parameter per variant and arm (pooled area CSI / population CSI):")
    for variant, g in pooled.dropna(subset=["parameter"]).groupby("variant"):
        cells = []
        for arm in arms:
            h = g[g["window"] == arm]
            a, p = h.loc[h["CSI"].idxmax()], h.loc[h["CSI_pop"].idxmax()]
            cells.append(f"{arm} {a.parameter:g} ({a.CSI:.3f}) / {p.parameter:g} ({p.CSI_pop:.3f})")
        print(f"  {variant}: " + "; ".join(cells))
    for variant, g in pooled[pooled["parameter"].isna()].groupby("variant"):
        print(f"  {variant}: " + "; ".join(f"{arm} CSI {g[g['window'] == arm]['CSI'].iloc[0]:.3f}" for arm in arms))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=_HERE.parent / "snakemake_workflow" / "config" / "config.yml")
    parser.add_argument("--source-base-dir-name", default="calibration_roughness_SFINCS")
    parser.add_argument("--out", type=Path, default=_HERE.parent / ".cleanup_baseline" / "channel_test")
    parser.add_argument("--tiles", nargs="+", required=True)
    parser.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    parser.add_argument("--gfm-python", type=Path, default=os.environ.get("GFM_PY"),
                        help="the gfm env's python (default: $GFM_PY)")
    parser.add_argument("--sfincs-exe", type=Path, default=None, help="local SFINCS (default: config paths.sfincs_exe)")
    parser.add_argument("--container-cmd", default=None, help="run SFINCS in this container runtime (HPC)")
    parser.add_argument("--sfincs-image", default=None, help="the SFINCS container image, with --container-cmd")
    parser.add_argument("--sfincs-threads", type=int, default=os.cpu_count())
    parser.add_argument("--model-workers", type=int, default=None, help="parallel flood-model solves")
    parser.add_argument("--stage-dir", type=Path, default=None, help="node-local scratch to run SFINCS in")
    parser.add_argument("--timeout-s", type=float, default=6 * 3600.0, help="per SFINCS run")
    args = parser.parse_args()
    if args.gfm_python is None:
        parser.error("--gfm-python (or $GFM_PY) is required")
    if "control" not in args.arms:
        parser.error("--arms must include control")
    if bool(args.container_cmd) != bool(args.sfincs_image):
        parser.error("--container-cmd and --sfincs-image go together")

    config_path = args.config.resolve()
    out_root = args.out.resolve()
    cfg = local_config(config_path, out_root)
    sfincs_exe = None
    if not args.container_cmd:
        sfincs_exe = args.sfincs_exe or (Path(cfg["paths"]["sfincs_exe"]) if cfg["paths"].get("sfincs_exe") else None)
        if sfincs_exe is None or not sfincs_exe.exists():
            raise SystemExit(f"no SFINCS executable at {sfincs_exe}: pass --sfincs-exe, set paths.sfincs_exe, "
                             "or use --container-cmd/--sfincs-image")

    def command_for(model_dir: Path) -> list[str]:
        return sfincs_command(sfincs_exe, args.container_cmd, args.sfincs_image, model_dir)

    source = read_root(config_path) / args.source_base_dir_name
    out_root.mkdir(parents=True, exist_ok=True)
    local_cfg_path = out_root / "local_config.yml"
    local_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    failed = {}
    for t in args.tiles:
        try:
            for arm in args.arms:
                tile_dir = build_arm(t, arm, source, out_root, config_path, cfg)
                run_arm(t, arm, tile_dir, local_cfg_path, args.gfm_python, args.model_workers, command_for,
                        args.sfincs_threads, args.timeout_s, args.stage_dir)
        except TILE_ERRORS as exc:
            failed[t] = f"{type(exc).__name__}: {exc}"
            print(f"tile {t} FAILED: {failed[t]}", file=sys.stderr, flush=True)
    done = [t for t in args.tiles if t not in failed]
    if done:
        score(done, args.arms, out_root, cfg["simulation"]["flooding"], population_path(config_path))
        subprocess.run([str(args.gfm_python), str(_HERE / "plot_channel_test.py"), "--base", str(out_root),
                        "--tiles", *done, "--arms", *args.arms], check=True)
        print(f"\nWrote channel_test_*.csv and quicklook/ in {out_root}")
    if failed:
        sys.exit("failed tile(s): " + "; ".join(f"{t} ({e})" for t, e in failed.items()))


if __name__ == "__main__":
    main()
