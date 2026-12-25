"""Rerun calibration SFINCS models locally with other numerics or forcing, and score them.

Variants of a rebuilt model (rebuild_local_models.py), all at the tile's own scenario:
- V0: the kept setup (the RP test: theta 1, advection 1; the sweep: advection 0);
- V1a: theta 0.9 (momentum smoothing, de Almeida et al. 2012);
- V1b: advection 0 (local inertia, Bates et al. 2010);
- V1c: V1a and V1b together;
- V3: each forcing point's seed capped at its stations' own level (capped_forcing), HPC numerics;
- V3c: V3 with V1c's numerics;
- V4: advection 0 on a seabed without build_elevation's 1:50 slope cap (uncapped_seabed; its
  `variants` stage runs in hydromt-sfincs-dev).
Stages: variants (run folders sharing the base model's files by hard link), run (SFINCS in each
folder, a few at once; writes run.json), evaluate (results.csv: overshoot and spikes per run against
its own forcing, flood change against the tile's V0 and V0 against the HPC run; labels: overshoot_maps).
Read-only on the RP test (<paths.root>/sfincs_rp_test) or, with --base-dir-name, on the calibration run
<paths.root>/<name>. Entry point `main()`, e.g.
``python local_numerics_test.py variants RP100/518:V0,V1a,V1b --models-dir <scratch>/models``.
"""

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from instability_paths import CONFIG, LOCAL_RUNS_DIR_NAME, data_root, parse_run, run_dirs, study_dir, tile_model_dir
from overshoot_maps import OVER_LIMIT_M, SPIKE_M, excess_above, point_spikes, read_forcing, read_peak_map

NUMERICS = {"V0": {}, "V1a": {"theta": "0.9"}, "V1b": {"advection": "0"}, "V1c": {"theta": "0.9", "advection": "0"},
            "V3": {}, "V3c": {"theta": "0.9", "advection": "0"}, "V4": {"advection": "0"}}
CAPPED_FORCING = {"V3", "V3c"}
UNCAPPED_SEABED = {"V4"}
LINKED = ("sfincs.bnd", "sfincs.msk", "sfincs.ind", "sfincs.ini", "sfincs_subgrid.nc")
REBUILD_TOLERANCE_M = 0.002


def set_inp_values(text: str, settings: dict[str, str]) -> str:
    """Return sfincs.inp `text` with `settings` replaced where present and appended otherwise."""
    lines, seen = [], set()
    for line in text.splitlines():
        key = line.split("=", 1)[0].strip() if "=" in line else None
        if key in settings:
            line = f"{key:<21}= {settings[key]}"
            seen.add(key)
        lines.append(line)
    lines += [f"{k:<21}= {v}" for k, v in settings.items() if k not in seen]
    return "\n".join(lines) + "\n"


def make_variant(run_dir: Path, scenario: str, tile: str, variant: str, models_dir: Path, config_path: str) -> Path:
    base = models_dir / f"{scenario}_{tile}" / "base"
    run = models_dir / f"{scenario}_{tile}" / variant
    if (run / "sfincs.inp").exists():
        return run
    run.mkdir(parents=True, exist_ok=True)
    if variant in UNCAPPED_SEABED:
        import shutil

        import uncapped_seabed  # needs hydromt_sfincs

        # Copies, not links: the subgrid build opens the model read-write.
        for name in ("sfincs.inp", "sfincs.msk", "sfincs.ind"):
            shutil.copy2(base / name, run / name)
        uncapped_seabed.build_uncapped_subgrid(run_dir, scenario, tile, base, run, data_root(config_path))
        for name in ("sfincs.bnd", "sfincs.ini"):
            os.link(base / name, run / name)
    else:
        for name in LINKED:
            os.link(base / name, run / name)
    (run / "sfincs.inp").write_text(set_inp_values((base / "sfincs.inp").read_text(), NUMERICS[variant]), newline="\n")
    if variant not in CAPPED_FORCING:
        os.link(base / "sfincs.bzs", run / "sfincs.bzs")
        return run
    import capped_forcing  # needs the storm-tide product the test ran with

    config = capped_forcing.scenario_config(run_dir, data_root(config_path))
    f = capped_forcing.forcing(run_dir, scenario, tile, config)
    if np.abs(f["rebuilt"] - f["bzs"][:, 1:]).max() > REBUILD_TOLERANCE_M:
        raise ValueError(f"{scenario}/{tile}: the rebuilt forcing differs from the kept sfincs.bzs")
    capped = np.where((f["seed"] > f["station_level"])[None, :], f["station_series"], f["rebuilt"])
    np.savetxt(run / "sfincs.bzs", np.column_stack([f["bzs"][:, 0], capped]), fmt="%.4f")
    print(f"{scenario}/{tile} {variant}: {int((f['seed'] > f['station_level']).sum())} of {len(f['seed'])} points "
          f"capped, peak max {f['seed'].max():.2f} -> {np.minimum(f['seed'], f['station_level']).max():.2f} m")
    return run


def _log(log_path: Path, msg: str) -> None:
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%m-%d %H:%M:%S} {msg}\n")


def sfincs_command(run_dir: Path, exe: Path | None, container_cmd: str | None, image: str | None) -> list[str]:
    """Return the command starting SFINCS in `run_dir`: the executable, or the image as run_final_tile.sh runs it."""
    if image:
        return [container_cmd or "apptainer", "exec", "-B", f"{run_dir}:/mnt/data", image, "sfincs"]
    return [str(exe)]


def run_sfincs(run_dir: Path, cmd: list[str], threads: int, log_path: Path) -> None:
    if (run_dir / "run.json").exists():
        return
    _log(log_path, f"start {run_dir.parent.name}/{run_dir.name} ({threads} threads)")
    t0 = time.time()
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    with (run_dir / "sfincs_stdout.log").open("w") as out:
        rc = subprocess.run(cmd, cwd=run_dir, env=env, stdout=out, stderr=subprocess.STDOUT).returncode
    seconds = time.time() - t0
    ok = rc == 0 and (run_dir / "sfincs_map.nc").exists()
    (run_dir / "run.json").write_text(json.dumps({"rc": rc, "seconds": round(seconds), "threads": threads, "ok": ok}))
    _log(log_path, f"{'done' if ok else 'FAILED'} {run_dir.parent.name}/{run_dir.name} in {seconds / 60:.1f} min (rc {rc})")


def score(m: dict, forcing_peak_m: float) -> dict:
    excess = excess_above(m, forcing_peak_m)
    wet_idx = np.flatnonzero(m["wet"])
    spike = np.abs(point_spikes(m["zsmax"], wet_idx)) > SPIKE_M
    over = np.nan_to_num(excess.ravel()[wet_idx], nan=-1) > OVER_LIMIT_M
    return {"forcing_peak_max_m": forcing_peak_m, "n_wet": int(wet_idx.size),
            "n_wet_land": int((m["wet"] & (m["zb"] >= 0)).sum()), "excess_max_m": float(np.nanmax(excess)),
            "n_over": int(over.sum()), "n_spikes": int(spike.sum()), "n_over_spikes": int((over & spike).sum())}


def compare(a: dict, b: dict, prefix: str) -> dict:
    """Return cells wet in `b` only (gained) or `a` only (lost) and |zsmax difference| where both are wet."""
    both = a["wet"] & b["wet"]
    d = np.abs(a["zsmax"][both] - b["zsmax"][both])
    return {f"{prefix}_gained": int((b["wet"] & ~a["wet"]).sum()), f"{prefix}_lost": int((a["wet"] & ~b["wet"]).sum()),
            f"{prefix}_dz_median_m": float(np.median(d)) if d.size else np.nan,
            f"{prefix}_dz_p99_m": float(np.quantile(d, 0.99)) if d.size else np.nan}


def evaluate(dirs: dict[str, Path], models_dir: Path) -> pd.DataFrame:
    rows = []
    for tile_dir in sorted(p for p in models_dir.iterdir() if p.is_dir()):
        scenario, tile = tile_dir.name.split("_")
        hpc_dir = tile_model_dir(dirs[scenario], tile)
        hpc = read_peak_map(hpc_dir / "sfincs_map.nc")
        v0 = read_peak_map(tile_dir / "V0" / "sfincs_map.nc") if (tile_dir / "V0" / "run.json").exists() else None
        rows.append({"tile": tile, "variant": "HPC v2.4.0",
                     **score(hpc, float(read_forcing(hpc_dir)[:, 1:].max()))})
        for run in sorted(p for p in tile_dir.iterdir() if (p / "run.json").exists()):
            meta = json.loads((run / "run.json").read_text())
            if not meta["ok"]:
                rows.append({"tile": tile, "variant": run.name, "error": f"rc {meta['rc']}"})
                continue
            m = read_peak_map(run / "sfincs_map.nc")
            row = {"tile": tile, "variant": run.name, "minutes": round(meta["seconds"] / 60, 1),
                   **score(m, float(read_forcing(run)[:, 1:].max()))}
            if v0 is not None:
                row.update(compare(v0, m, "vs_V0"))
            if run.name == "V0":
                row.update(compare(hpc, m, "vs_HPC"))
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("variants", "run", "evaluate"))
    p.add_argument("items", nargs="*", help="variants: RP100/518:V0,V1b ...; run: run folders")
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--base-dir-name", help="a calibration run under paths.root (default: the RP test)")
    p.add_argument("--sfincs-exe", type=Path, help="run: the SFINCS executable")
    p.add_argument("--sfincs-image", help="run: a SFINCS container image instead of --sfincs-exe")
    p.add_argument("--container-cmd", default="apptainer", help="run: the container runtime of --sfincs-image")
    p.add_argument("--parallel", type=int, default=2, help="run: runs at once")
    p.add_argument("--threads", type=int, default=2, help="run: OpenMP threads per run")
    p.add_argument("--out-dir", type=Path, help="evaluate: default <study>/local_runs")
    args = p.parse_args()
    dirs = run_dirs(args.config, args.base_dir_name)

    if args.stage == "variants":
        for item in args.items:
            run, variants = item.split(":")
            for v in variants.split(","):
                scenario, tile = parse_run(run)
                print(make_variant(dirs[scenario], scenario, tile, v, args.models_dir, args.config))
    elif args.stage == "run":
        if not args.sfincs_image and (args.sfincs_exe is None or not args.sfincs_exe.exists()):
            raise SystemExit("run needs --sfincs-exe pointing at the SFINCS executable, or --sfincs-image")
        log_path = args.models_dir / "queue.log"
        with ThreadPoolExecutor(args.parallel) as ex:
            list(ex.map(lambda d: run_sfincs(Path(d), sfincs_command(Path(d).resolve(), args.sfincs_exe,
                                                                     args.container_cmd, args.sfincs_image),
                                             args.threads, log_path), args.items))
        _log(log_path, "queue finished")
        failed = [d for d in args.items if not json.loads((Path(d) / "run.json").read_text())["ok"]]
        if failed:
            raise SystemExit(f"{len(failed)} runs failed: {failed}")
    else:
        out = args.out_dir or study_dir(args.config) / LOCAL_RUNS_DIR_NAME
        out.mkdir(parents=True, exist_ok=True)
        results = evaluate(dirs, args.models_dir)
        results.to_csv(out / "results.csv", index=False)
        print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
