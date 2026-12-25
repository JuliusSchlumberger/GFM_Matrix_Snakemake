"""Write the HPC jobs of the seabed slope test: V0 against V4 (local_numerics_test.py) on sweep tiles.

One job per tile (profile sfincs_tile) rebuilds the kept advection-off sweep model, builds V0 and V4,
runs both with the site's SFINCS image on node scratch and copies the tile's models to
<study>/seabed_slope/models; a tile whose two runs are there is skipped. One job after them all
writes <study>/seabed_slope/results.csv. Run on the login node (hpc/plans/seabed_slope_test.yml):
``python seabed_slope_jobs.py --submit``.
"""

import argparse
import shlex
from pathlib import Path

from instability_paths import CONFIG, REPO, study_dir

from config_utils import load_hpc_config  # noqa: E402, I001
from hpc_common import JobChain, submit_script  # noqa: E402

BASE_DIR_NAME = "sfincs_comparison"
SCENARIO = "RP100"
# The 18 tiles still flagged in the advection-off sweep, then controls: 518 and 926 without overshoot, 54, 221
# and 996 with heavy overshoot while advection was on.
TILES = (779, 844, 296, 784, 845, 1117, 373, 985, 423, 368, 541, 635, 986, 1093, 601, 310, 1054, 930,
         518, 926, 54, 221, 996)
# Local runs took up to 73 min at 2 threads (tile 116); two runs share the job's 4 cores.
TILE_TIME = "0-08:00:00"
SUBDIR = "seabed_slope"


def tile_body(tile: int, code_root: str, models_dir: str, container_cmd: str, image: str) -> list[str]:
    run = f"{SCENARIO}/{tile}"
    name = f"{SCENARIO}_{tile}"
    q = shlex.quote
    common = f"--base-dir-name {BASE_DIR_NAME} --models-dir \"$M\""
    return [
        f"cd {q(code_root)}/studies/sfincs_instability",
        f"DEST={q(models_dir)}/{name}",
        'if [[ -f $DEST/V0/run.json && -f $DEST/V4/run.json ]]; then echo "tile done earlier"; exit 0; fi',
        f'M="${{TMPDIR:-/tmp}}/seabed_slope_{tile}_${{SLURM_JOB_ID:-$$}}"',
        "trap 'rm -rf \"$M\"' EXIT",
        f'"$SFINCS_PY" rebuild_local_models.py {run} {common}',
        f'"$SFINCS_PY" local_numerics_test.py variants {run}:V0,V4 {common}',
        f'"$GFM_PY" local_numerics_test.py run "$M/{name}/V0" "$M/{name}/V4" --models-dir "$M" '
        f"--container-cmd {q(container_cmd)} --sfincs-image {q(image)} --parallel 2 --threads 2",
        # cp -a keeps the variants' hard links to base; the move publishes only a complete tile.
        f'mkdir -p {q(models_dir)}; rm -rf "$DEST.tmp" "$DEST"; cp -a "$M/{name}" "$DEST.tmp"; mv "$DEST.tmp" "$DEST"',
    ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--submit", action="store_true", help="submit the written jobs")
    args = p.parse_args()

    hpc_config = load_hpc_config(CONFIG)
    hpc = hpc_config["hpc"]
    container_cmd, image = hpc["container"]["cmd"], hpc["container"]["sfincs_image"]
    if not (container_cmd and image):
        raise SystemExit("hpc.container.cmd and hpc.container.sfincs_image must be set (config_hpc.yml)")
    code_root = hpc_config["paths"]["code_root"]
    if Path(code_root).resolve() != REPO:
        raise SystemExit(f"run from the checkout the jobs use, paths.code_root {code_root} (this is {REPO})")
    out = study_dir() / SUBDIR
    models_dir, jobs_dir = out / "models", out / "hpc_jobs"
    (jobs_dir / "logs").mkdir(parents=True, exist_ok=True)

    chain = JobChain(hpc, jobs_dir, str(jobs_dir))
    for tile in TILES:
        chain.add(f"seabed_{tile}", "sfincs_tile", tile_body(tile, code_root, str(models_dir), container_cmd, image),
                  env="sfincs", resources={"time": TILE_TIME})
    chain.add("seabed_evaluate", "default", [
        f"cd {shlex.quote(code_root)}/studies/sfincs_instability",
        f'"$GFM_PY" local_numerics_test.py evaluate --base-dir-name {BASE_DIR_NAME} '
        f"--models-dir {shlex.quote(str(models_dir))} --out-dir {shlex.quote(str(out))}",
    ], after=chain.names("seabed_"))
    submit = chain.write_submit("submit_seabed_slope.sh")
    print(f"{len(TILES)} tile jobs and the evaluation written to {jobs_dir}")
    if args.submit:
        submit_script(submit)


if __name__ == "__main__":
    main()
