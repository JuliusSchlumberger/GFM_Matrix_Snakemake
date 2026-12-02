"""Write the HPC job of the lake/river channel test (run_channel_test.py) on one multi-core node.

The job's cores are split: --model-workers for the flood-model runs, the rest for SFINCS, which
run side by side per arm. Writes {root}/{base-dir-name}/resolved_config.yml and hpc_jobs/; the
calibration (--source-base-dir-name) is only read. --code-root is the checkout the job runs:
not the one a running calibration batch uses, which would pick up these edits mid-batch.

Usage (on the cluster, in the gfm env):
    python generate_channel_test_job.py --code-root /u/<user>/gfm_code_msl [--tiles 159 4] [--submit]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "src"))
from calibration_paths import TILE_INPUT_FILES, SweepGrid  # noqa: E402
from generate_calibration_jobs import (  # noqa: E402
    DEFAULT_CONFIG, _chain, _hpc_view, _slurm_hours, _submit, _write_resolved_config,
)

# Finished calibration tiles among the smallest, with the largest share of lake/river connected
# to the open sea, plus 1875 with none (both arms must agree there).
DEFAULT_TILES = ("159", "4", "1054", "1451", "914", "1855", "2058", "1875")


def generate(args: argparse.Namespace) -> str:
    """Write the job and its submit script; return the submit script's Linux path."""
    root = Path(_hpc_view(args.config, args.profile_set)["paths"]["root"])  # run on the cluster
    source, base = root / args.source_base_dir_name, root / args.base_dir_name
    if args.base_dir_name == args.source_base_dir_name:
        raise SystemExit("--base-dir-name must differ from --source-base-dir-name")
    missing = [f"{t}/inputs/{f}" for t in args.tiles for f in TILE_INPUT_FILES if not (source / t / "inputs" / f).exists()]
    if missing:
        raise SystemExit(f"missing in {source}: {', '.join(missing)}")
    base.mkdir(parents=True, exist_ok=True)
    linux_config = _write_resolved_config(Path(args.config), base, args.profile_set, SweepGrid())
    hpc = linux_config["hpc"]
    if not (hpc["container"]["cmd"] and hpc["container"]["sfincs_image"]):
        raise ValueError("hpc.container.cmd and hpc.container.sfincs_image must be set (config_hpc.yml)")
    lbase = f"{linux_config['paths']['root']}/{args.base_dir_name}"
    chain = _chain(linux_config, base / "hpc_jobs", f"{lbase}/hpc_jobs")
    chain.add("channel_test", args.profile, [
        "unset PROJ_LIB PROJ_DATA GDAL_DATA",
        f'cd "{args.code_root}/sfincs_tiles" || exit 1',
        f"MODEL_WORKERS={args.model_workers}",
        f'"$SFINCS_PY" run_channel_test.py --config "{lbase}/resolved_config.yml" '
        f'--source-base-dir-name {args.source_base_dir_name} --out "{lbase}" --tiles {" ".join(args.tiles)} '
        f'--gfm-python "$GFM_PY" --container-cmd "{hpc["container"]["cmd"]}" '
        f'--sfincs-image "{hpc["container"]["sfincs_image"]}" '
        '--sfincs-threads $((SLURM_CPUS_PER_TASK - MODEL_WORKERS)) --model-workers "$MODEL_WORKERS" '
        f'--stage-dir "${{TMPDIR:-/tmp}}" --timeout-s {hpc["sfincs_timeout_s"]}',
    ], env="sfincs", resources={"time": _slurm_hours(args.hours)})
    submit = chain.write_submit("submit_channel_test.sh")
    print(f"channel test: {len(args.tiles)} tile(s) x 2 arms, profile {args.profile} -> {chain.local_dir}")
    return submit


def main() -> None:
    from hpc_common import add_profile_set_argument

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--code-root", required=True, help="Linux checkout the job runs (not a running batch's)")
    parser.add_argument("--source-base-dir-name", default="calibration_roughness_SFINCS")
    parser.add_argument("--base-dir-name", default="calibration_channel_test")
    parser.add_argument("--tiles", nargs="+", default=list(DEFAULT_TILES))
    parser.add_argument("--profile", default="product", help="config_hpc.yml profile of the job (product: 16 cores)")
    parser.add_argument("--model-workers", type=int, default=4, help="cores for the flood-model runs; SFINCS gets the rest")
    parser.add_argument("--hours", type=int, default=24, help="--time of the job")
    parser.add_argument("--submit", action="store_true", help="run the written submit script")
    add_profile_set_argument(parser)
    args = parser.parse_args()
    submit = generate(args)
    if args.submit:
        _submit(submit)
    else:
        print(f"Submit on the cluster with: bash {submit}")


if __name__ == "__main__":
    main()
