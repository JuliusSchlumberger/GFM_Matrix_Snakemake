"""Write the SFINCS window-test jobs: finished calibration tiles rerun with longer simulated windows.

One job per tile runs every window of WINDOWS_HR (run_window_test_tile.sh), then one job compares
them (compare_window_test.py). Outputs go to {root}/calibration_window_test; the calibration is
only read.

Usage (on the cluster):
    python generate_window_test_jobs.py [--tiles 970 1041 ...] [--submit]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "src"))
from gfm_config import read_root  # noqa: E402
from generate_calibration_jobs import DEFAULT_CONFIG, _chain, _hpc_view, _slurm_hours, _submit  # noqa: E402

# Hours on the forcing time axis, storm peak at 74.5. "control" is build_sfincs_tile's default;
# 2.5 and 146.5 are the ends of the storm-tide product's series (peak -/+ 72 h).
WINDOWS_HR = {"control": (40.0, 110.0), "late_end": (40.0, 146.5), "early_start": (2.5, 110.0), "full": (2.5, 146.5)}
# Five large tiles whose flooding grows most in the last 6 h of the 70 h run, two others that still
# grow, three that do not.
DEFAULT_TILES = ("970", "1041", "932", "2213", "1148", "1005", "599", "849", "1475", "1820")


def generate(args: argparse.Namespace) -> str:
    """Write the jobs and their submit script; return the submit script's Linux path."""
    linux_config = _hpc_view(args.config, args.profile_set)
    hpc, code_root = linux_config["hpc"], linux_config["paths"]["code_root"]
    root = read_root(Path(args.config))
    if not (hpc["container"]["cmd"] and hpc["container"]["sfincs_image"]):
        raise ValueError("hpc.container.cmd and hpc.container.sfincs_image must be set (config_hpc.yml)")
    if args.base_dir_name == args.source_base_dir_name:
        raise SystemExit("--base-dir-name must differ from --source-base-dir-name")
    missing = [t for t in args.tiles
               if not (root / args.source_base_dir_name / t / "sfincs_model" / "hmax_subgrid.tif").exists()]
    if missing:
        raise SystemExit(f"no finished SFINCS run in {args.source_base_dir_name} for tile(s) {', '.join(missing)}")

    lroot = linux_config["paths"]["root"]
    chain = _chain(linux_config, root / args.base_dir_name / "hpc_jobs", f"{lroot}/{args.base_dir_name}/hpc_jobs")
    exports = {"GFM_DATA_ROOT": lroot, "GFM_CODE_ROOT": code_root, "CONTAINER_CMD": hpc["container"]["cmd"],
               "SFINCS_IMAGE": hpc["container"]["sfincs_image"], "SFINCS_TIMEOUT_S": hpc["sfincs_timeout_s"],
               "SOURCE_BASE_DIR_NAME": args.source_base_dir_name, "BASE_DIR_NAME": args.base_dir_name}
    for t in args.tiles:
        runs = [f"bash {code_root}/sfincs_tiles/run_window_test_tile.sh {t} {name} {start:g} {end:g} || rc=1"
                for name, (start, end) in WINDOWS_HR.items()]
        chain.add(f"window_{t}", "sfincs_tile", ["rc=0", *runs, "exit $rc"], errexit=False, env="sfincs",
                  exports=exports, resources={"time": _slurm_hours(args.hours)})
    chain.add("window_compare", "sfincs_post", [
        f'cd "{code_root}/sfincs_tiles" || exit 1',
        f'"$SFINCS_PY" compare_window_test.py --config {lroot}/{args.source_base_dir_name}/resolved_config.yml '
        f"--source-base-dir-name {args.source_base_dir_name} --base-dir-name {args.base_dir_name} "
        f"--tiles {' '.join(args.tiles)}",
    ], after=chain.names())
    submit = chain.write_submit("submit_window_test.sh")
    print(f"{len(args.tiles)} tile job(s) x {len(WINDOWS_HR)} windows + comparison -> {chain.local_dir}")
    return submit


def main() -> None:
    from hpc_common import add_profile_set_argument

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--source-base-dir-name", default="calibration_roughness_SFINCS")
    parser.add_argument("--base-dir-name", default="calibration_window_test")
    parser.add_argument("--tiles", nargs="+", default=list(DEFAULT_TILES))
    parser.add_argument("--hours", type=int, default=18, help="--time of each tile job")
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
