"""Write the jobs that re-solve the calibration tiles stopped at the round cap, with a higher cap.

Covers the selected capped eikonal runs, on every tile where any outer iteration's solve stopped at
the cap (variant_runs_solver.csv): an unfinished early solve blocks the cells it has not reached,
so a converged final solve does not rule out an effect. One more job compares the results
(compute_round_cap_effect.py) and plots them. The same runs are repeated at the calibration's own
cap, which records the change in the last round. Outputs go to {root}/calibration_round_cap; the
calibration is only read.

Usage (on the cluster):
    python generate_round_cap_jobs.py [--max-rounds 1000] [--n-jobs 4] [--submit]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "src"))
from calibration_paths import AT_CAP_DIR_NAME, SELECTION_NAME  # noqa: E402
from collect_solver_diagnostics import SOLVER_NAME  # noqa: E402
from flood_variants import base_variant  # noqa: E402
from generate_calibration_jobs import DEFAULT_CONFIG, _chain, _hpc_view, _slurm_hours, _submit  # noqa: E402
from gfm_config import read_root  # noqa: E402

VARIANTS = ("eikonal_uniform_cap", "eikonal_landcover_cap")


def tiles_to_resolve(solver: pd.DataFrame, selection: dict) -> dict[str, dict]:
    """Return per tile the runs to re-solve ("runs": VARIANT:PARAMETER) and their past solve seconds."""
    tiles: dict[str, dict] = {}
    for variant in VARIANTS:
        entry = selection["variants"][variant]
        stopped = solver["all_inner_converged"].astype(str) != "True"
        for r in solver[(solver["run_key"] == entry["run_key"]) & stopped].itertuples():
            t = tiles.setdefault(str(r.tile_id), {"runs": [], "solve_s": 0.0})
            t["runs"] += [f"{v}:{float(entry['parameter']):g}" for v in (base_variant(variant), variant)]
            t["solve_s"] += float(r.solve_s)
    return tiles


def generate(args: argparse.Namespace) -> str:
    """Write the jobs and their submit script; return the submit script's Linux path."""
    from hpc_common import lpt_pack

    linux_config = _hpc_view(args.config, args.profile_set)
    root = read_root(Path(args.config))
    if args.effect_dir_name == args.base_dir_name:
        raise SystemExit("--effect-dir-name must differ from --base-dir-name")
    base, effect = root / args.base_dir_name, root / args.effect_dir_name
    resolved = yaml.safe_load((base / "resolved_config.yml").read_text(encoding="utf-8"))
    caps = resolved["simulation"]["flooding"]["max_rounds"]
    if args.max_rounds <= max(caps.values()):
        raise SystemExit(f"--max-rounds must exceed the calibration's caps {caps}")
    tiles = tiles_to_resolve(pd.read_csv(base / SOLVER_NAME), json.loads((base / SELECTION_NAME).read_text()))
    if not tiles:
        raise SystemExit("no selected run stopped at the round cap")

    effect.mkdir(parents=True, exist_ok=True)
    resolved["simulation"]["flooding"]["max_rounds"] = dict.fromkeys(caps, args.max_rounds)
    (effect / "resolved_config.yml").write_text(yaml.safe_dump(resolved), encoding="utf-8", newline="\n")
    (effect / "tile_ids.txt").write_text("\n".join(sorted(tiles, key=int)) + "\n", newline="\n")

    lroot, code = linux_config["paths"]["root"], linux_config["paths"]["code_root"]
    leffect = f"{lroot}/{args.effect_dir_name}"
    chain = _chain(linux_config, effect / "hpc_jobs", f"{leffect}/hpc_jobs")
    cd = f'cd "{code}/sfincs_tiles" || exit 1'
    lbase_cfg = f"{lroot}/{args.base_dir_name}/resolved_config.yml"
    common = f"--config {leffect}/resolved_config.yml --base-dir-name {args.base_dir_name}"
    buckets = lpt_pack({t: d["solve_s"] for t, d in tiles.items()}, min(args.n_jobs, len(tiles)))
    for j, ids in enumerate(buckets):
        solves = [f'"$GFM_PY" run_calibration_models.py --config {cfg} --base-dir-name {args.base_dir_name} '
                  f"--tile-id {t} --out-dir {leffect}/{t}/{out} "
                  + " ".join(f"--run {r}" for r in tiles[t]["runs"]) + " || rc=1"
                  for t in ids
                  for cfg, out in ((lbase_cfg, AT_CAP_DIR_NAME), (f"{leffect}/resolved_config.yml", "outputs"))]
        chain.add(f"round_cap_{j:03d}", "sfincs_post", [cd, "rc=0", *solves, "exit $rc"],
                  errexit=False, resources={"time": _slurm_hours(args.hours)})
    chain.add("round_cap_compare", "sfincs_post", [
        cd, "rc=0",
        f'"$SFINCS_PY" compute_round_cap_effect.py {common} --effect-dir-name {args.effect_dir_name} || rc=1',
        f'"$GFM_PY" plot_solver_convergence.py --config {lbase_cfg} --base-dir-name {args.base_dir_name} '
        f"--effect-dir-name {args.effect_dir_name} --plot-effect || rc=1",
        f'"$GFM_PY" plot_solver_convergence.py --config {lbase_cfg} --base-dir-name {args.dedup_dir_name} '
        f"--raster-base-dir-name {args.base_dir_name} --effect-dir-name {args.effect_dir_name} || rc=1",
        "exit $rc",
    ], after=chain.names(), errexit=False)
    submit = chain.write_submit("submit_round_cap.sh")
    n_solves = sum(len(d["runs"]) // 2 for d in tiles.values())
    print(f"{n_solves} solve(s) on {len(tiles)} tile(s) over {len(buckets)} job(s), cap {args.max_rounds} rounds, "
          f"past solve time {sum(d['solve_s'] for d in tiles.values()) / 3600:.1f} h -> {chain.local_dir}")
    return submit


def main() -> None:
    from hpc_common import add_profile_set_argument

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--base-dir-name", default="calibration_roughness_SFINCS")
    parser.add_argument("--dedup-dir-name", default="calibration_roughness_SFINCS_dedup",
                        help="its figures get solver_convergence too")
    parser.add_argument("--effect-dir-name", default="calibration_round_cap")
    parser.add_argument("--max-rounds", type=int, default=1000)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--hours", type=int, default=24, help="--time of each solve job")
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
