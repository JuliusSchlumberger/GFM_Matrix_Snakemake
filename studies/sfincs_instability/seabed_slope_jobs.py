"""Write the HPC jobs of the seabed slope test: V0 against V4 (local_numerics_test.py) on sweep tiles.

N_JOBS jobs (profile sfincs_tile) share the tiles, packed by the sweep run's active cells per average
timestep. For each tile in turn a job rebuilds the kept advection-off sweep model, builds V0 and V4,
runs both with the site's SFINCS image on node scratch and copies the tile's models to
<study>/seabed_slope/models; a tile whose two runs are there is skipped, and a failed tile does not
stop the job's next one (the job fails at its end). One job after them writes
<study>/seabed_slope/results.csv. Run on the login node (hpc/plans/seabed_slope_test.yml):
``python seabed_slope_jobs.py --submit``.
"""

import argparse
import shlex
from pathlib import Path

import pandas as pd

from instability_paths import CONFIG, REPO, study_dir

from config_utils import load_hpc_config  # noqa: E402, I001
from hpc_common import JobChain, lpt_pack, submit_script  # noqa: E402

BASE_DIR_NAME = "sfincs_comparison"
SCENARIO = "RP100"
# The 18 tiles still flagged in the advection-off sweep, then controls: 518 and 926 without overshoot, 54, 221
# and 996 with heavy overshoot while advection was on.
TILES = (779, 844, 296, 784, 845, 1117, 373, 985, 423, 368, 541, 635, 986, 1093, 601, 310, 1054, 930,
         518, 926, 54, 221, 996)
N_JOBS = 2
# Local runs took 1-73 min at 2 threads; two runs share a job's 4 cores, about a dozen tiles per job.
JOB_TIME = "2-00:00:00"
SUBDIR = "seabed_slope"
SWEEP_SCAN = "sfincs_comparison_advection_off_scan/runs.csv"


def tile_function(code_root: str, models_dir: str, container_cmd: str, image: str) -> list[str]:
    """Return the bash function `run_tile <tile id>` of the job scripts."""
    q = shlex.quote
    common = f'--base-dir-name {BASE_DIR_NAME} --models-dir "$M"'
    return [
        f"cd {q(code_root)}/studies/sfincs_instability",
        "run_tile() (",
        "  set -e",
        f'  t=$1; name={SCENARIO}_$t; DEST={q(models_dir)}/$name',
        '  if [[ -f $DEST/V0/run.json && -f $DEST/V4/run.json ]]; then echo "tile $t: done earlier"; return 0; fi',
        '  echo "tile $t: start $(date +%F_%T)"',
        '  M="${TMPDIR:-/tmp}/seabed_slope_${t}_${SLURM_JOB_ID:-$$}"',
        "  trap 'rm -rf \"$M\"' EXIT",
        f'  "$SFINCS_PY" rebuild_local_models.py {SCENARIO}/$t {common}',
        f'  "$SFINCS_PY" local_numerics_test.py variants {SCENARIO}/$t:V0,V4 {common}',
        '  "$GFM_PY" local_numerics_test.py run "$M/$name/V0" "$M/$name/V4" --models-dir "$M" '
        f"--container-cmd {q(container_cmd)} --sfincs-image {q(image)} --parallel 2 --threads 2",
        # cp -a keeps the variants' hard links to base; the move publishes only a complete tile.
        f'  mkdir -p {q(models_dir)}; rm -rf "$DEST.tmp" "$DEST"; cp -a "$M/$name" "$DEST.tmp"; mv "$DEST.tmp" "$DEST"',
        ")",
    ]


def tile_costs(scan_csv: Path) -> dict[int, float]:
    """Return each tile's active cells per second of average timestep in the sweep run (its run time's scale)."""
    runs = pd.read_csv(scan_csv).set_index("tile_id")
    missing = sorted(set(TILES) - set(runs.index))
    if missing:
        raise SystemExit(f"{scan_csv}: no sweep run of tiles {missing}")
    return {t: float(runs.at[t, "n_active"] / runs.at[t, "avg_dt_s"]) for t in TILES}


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
    function = tile_function(code_root, str(models_dir), container_cmd, image)
    for i, tiles in enumerate(lpt_pack(tile_costs(study_dir() / SWEEP_SCAN), N_JOBS)):
        chain.add(f"seabed_tiles{i}", "sfincs_tile", [
            *function, "failed=()",
            f"for t in {' '.join(map(str, tiles))}; do run_tile \"$t\"; (( $? == 0 )) || failed+=(\"$t\"); done",
            'if (( ${#failed[@]} )); then echo "failed tiles: ${failed[*]}" >&2; exit 1; fi',
        ], env="sfincs", resources={"time": JOB_TIME}, errexit=False)
    chain.add("seabed_evaluate", "default", [
        f"cd {shlex.quote(code_root)}/studies/sfincs_instability",
        f'"$GFM_PY" local_numerics_test.py evaluate --base-dir-name {BASE_DIR_NAME} '
        f"--models-dir {shlex.quote(str(models_dir))} --out-dir {shlex.quote(str(out))}",
    ], after=chain.names("seabed_"))
    submit = chain.write_submit("submit_seabed_slope.sh")
    print(f"{len(TILES)} tiles in {N_JOBS} jobs and the evaluation written to {jobs_dir}")
    if args.submit:
        submit_script(submit)


if __name__ == "__main__":
    main()
