"""Materialize scenario configs: `config/<name>.yml` -> `config/<name>_materialized.yml`.

Each output is config.yml + config_local.yml + the override, deep-merged like load_config. Point GFM_CONFIG_PATH at it. --variants adds, per scenario,
`<name>__<variant>_materialized.yml`: the scenario running a flood-model variant
(flood_variants.variant_config) at its run in a SFINCS calibration's variant_selection.json
(--selection; --calibrated: the calibration's own under paths.root), else at config.yml's
parameters, in its own run root `<paths.run>__<variant>` on the scenario's tile inputs.
`<variant>_best_per_tile` runs each tile at its own parameter, from the table write_tile_parameters.py
writes. `production` (config.yml itself) has only --variants.

Usage:
    python snakemake_workflow/scripts/materialize_configs.py              # every known scenario
    python snakemake_workflow/scripts/materialize_configs.py deltas_ssp126 bangkok_chao_phraya
    python snakemake_workflow/scripts/materialize_configs.py --out-dir <dir>  # write elsewhere (e.g. to diff)
    python snakemake_workflow/scripts/materialize_configs.py england_local_input --variants all --calibrated
    python snakemake_workflow/scripts/materialize_configs.py production --variants eikonal_landcover_best_per_tile --calibrated
"""

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO / "src"), str(_REPO / "sfincs_tiles")]
from calibration_paths import selection_path  # noqa: E402
from config_utils import load_config, materialize_config  # noqa: E402
from flood_variants import RUN_NAMES, VARIANTS, split_run_name, variant_config, variant_flooding  # noqa: E402

_CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"

# Override files (config/<name>.yml) whose materialized sibling the pipeline/launchers use.
SCENARIOS = [
    "bangkok_chao_phraya",
    "deltas_ssp126",
    "deltas_ssp245",
    "england_local_input",
    "england_global_input",
    "wales_local_input",
    "wales_global_input",
    "scotland_local_input",
    "sf_bay_local_input",
    "sf_bay_global_input",
    "sf_bay_local_cosmos",
]


def main() -> None:
    """Parse CLI arguments and write `<name>_materialized.yml` for each requested scenario."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", default=SCENARIOS, help=f"scenario names (default: {' '.join(SCENARIOS)})")
    parser.add_argument("--out-dir", default=str(_CONFIG_DIR), help="where to write (default: the config directory)")
    parser.add_argument("--variants", nargs="+", default=[], choices=["all", *RUN_NAMES],
                        help="also write each scenario running these flood-model variants")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--selection", default=None,
                        help="variant_selection.json of a SFINCS calibration; without it (or --calibrated), "
                             "--variants run at config.yml's friction_scale_factor / uniform_attenuation_m_per_km")
    source.add_argument("--calibrated", action="store_true",
                        help="--selection: the calibration's own variant_selection.json under paths.root")
    parser.add_argument("--base-variant", choices=list(VARIANTS), default=None,
                        help="with a selection: fail unless config.yml's simulation.flooding is this variant at its "
                             "run there, so the base runs are that variant")
    args = parser.parse_args()
    variants = list(VARIANTS) if "all" in args.variants else args.variants
    if "production" in args.names and not variants:
        parser.error("production is config.yml itself: give --variants")
    base = load_config(_CONFIG_DIR / "config.yml")
    if args.calibrated:
        args.selection = str(selection_path(base["paths"]["root"]))
    selection = json.loads(Path(args.selection).read_text())["variants"] if args.selection else None
    if args.base_variant:
        if selection is None:
            parser.error("--base-variant needs --selection or --calibrated")
        flooding, parameter = base["simulation"]["flooding"], selection[args.base_variant]["parameter"]
        if variant_flooding(flooding, args.base_variant, parameter) != flooding:
            raise SystemExit(f"config.yml simulation.flooding is not {args.base_variant} at its calibrated parameter "
                             f"({parameter}): the base runs would not be that variant")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        if name == "production":
            merged = materialize_config(_CONFIG_DIR / "config.yml", [])
        else:
            override_path = _CONFIG_DIR / f"{name}.yml"
            if not override_path.exists():
                raise FileNotFoundError(f"{override_path} does not exist")
            out_path = out_dir / f"{name}_materialized.yml"
            merged = materialize_config(_CONFIG_DIR / "config.yml", [override_path], out_path)
            print(f"wrote {out_path}")
        for variant in variants:
            calibrated = split_run_name(variant)[0]
            run = selection.get(calibrated) if selection is not None else None
            if run is None and selection is not None and VARIANTS[calibrated]["friction_source"] is not None:
                raise SystemExit(f"{args.selection} has no run for {variant}")
            run = run or {"parameter": None}
            v_path = out_dir / f"{name}__{variant}_materialized.yml"
            materialize_config(_CONFIG_DIR / "config.yml", [variant_config(merged, variant, run["parameter"])], v_path)
            print(f"wrote {v_path}")


if __name__ == "__main__":
    main()
