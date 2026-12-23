"""One front door onto the HPC: every job chain, check and helper of the pipelines, by scenario name.

Scenario NAME means snakemake_workflow/config/<NAME>_materialized.yml (`production`: config.yml);
`--config PATH` takes any config file instead. Generators write job scripts, a submit script and its
jobs.json, and print the submit script; `--submit` also runs it. See docs/hpc.md.

Usage (on the cluster login node, with the gfm env's python):
    python hpc/gfm_hpc.py run preprocess|simulate|postprocess|exposure|flood-totals --scenario NAME [--submit]
    python hpc/gfm_hpc.py product [--scenario NAME] [--build-dir DIR | --skip-existing | --hydrographs-only] [--submit]
    python hpc/gfm_hpc.py sfincs run|post|rerun|sweep|rp-characteristics|rp-test [...] [--submit]
    python hpc/gfm_hpc.py validate --scenario NAME [--only GROUP ...] [--submit]
    python hpc/gfm_hpc.py progress preprocess|simulate|postprocess|sfincs --scenario NAME [--watch S]
    python hpc/gfm_hpc.py failures --scenario NAME
    python hpc/gfm_hpc.py check-run --scenario NAME [--variant V]   # exit 3 while the run is incomplete
    python hpc/gfm_hpc.py config [NAME | --scenario NAME] [--variant V] [--hpc] [--key dotted.key]
"""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO / "snakemake_workflow" / "config"
for _sub in ("src", "snakemake_workflow/scripts", "sfincs_tiles"):
    sys.path.insert(0, str(REPO / _sub))

PROGRESS = {"preprocess": "hpc/monitor/check_preprocess_progress.py",
            "simulate": "hpc/monitor/check_simulation_progress.py",
            "postprocess": "hpc/monitor/check_postprocess_progress.py",
            "sfincs": "sfincs_tiles/check_calibration_progress.py"}
# check-run's exit code for an incomplete run, kept apart from the 1 of an error.
RUN_INCOMPLETE = 3


# ── scenarios and configs ─────────────────────────────────────────────────────


def scenario_config(name: str, variant: str | None = None, config_dir: Path = CONFIG_DIR) -> Path:
    """Return the config file of scenario `name` (and flood-model `variant`).

    Exits unless the materialized file is what materialize_configs.py writes from the current
    config.yml, config_local.yml and override, so no command runs on stale values.
    """
    import yaml

    if name == "production" and not variant:
        return config_dir / "config.yml"
    stem = f"{name}__{variant}" if variant else name
    path = config_dir / f"{stem}_materialized.yml"
    rerun = f"python snakemake_workflow/scripts/materialize_configs.py {name}" + (
        f" --variants {variant} --calibrated" if variant else "")
    if not path.exists():
        raise SystemExit(f"{path} not found: {rerun}")
    written = yaml.safe_load(path.read_text(encoding="utf-8"))
    changed = _changed_keys(written, _materialized_now(config_dir, name, variant, written))
    if changed:
        raise SystemExit(f"{path.name} is stale ({', '.join(changed[:5])}{', ...' if len(changed) > 5 else ''} "
                         f"differ from the current config files): {rerun}")
    return path


def _materialized_now(config_dir: Path, name: str, variant: str | None, written: dict) -> dict:
    """Return what materialize_configs.py writes for `name` (and `variant`) from the current files.

    A variant keeps the parameter `written` holds: the selection it was calibrated from is not recorded.
    """
    from config_utils import materialize_config
    from flood_variants import PARAMETER_KEY, RUN_NAMES, VARIANTS, split_run_name, variant_config

    merged = materialize_config(config_dir / "config.yml",
                                [] if name == "production" else [config_dir / f"{name}.yml"])
    if variant is None:
        return merged
    if variant not in RUN_NAMES:
        raise SystemExit(f"unknown flood-model variant {variant!r} (known: {', '.join(RUN_NAMES)})")
    source = VARIANTS[split_run_name(variant)[0]]["friction_source"]
    parameter = written["simulation"]["flooding"][PARAMETER_KEY[source]] if source else None
    return materialize_config(config_dir / "config.yml", [variant_config(merged, variant, parameter)])


def _changed_keys(old: dict, new: dict, prefix: str = "") -> list[str]:
    missing = object()
    out = []
    for key in sorted(set(old) | set(new), key=str):
        a, b = old.get(key, missing), new.get(key, missing)
        if isinstance(a, dict) and isinstance(b, dict):
            out += _changed_keys(a, b, f"{prefix}{key}.")
        elif a != b:
            out.append(f"{prefix}{key}")
    return out


def _config_from(args) -> Path:
    if getattr(args, "config", None):
        return Path(args.config)
    if getattr(args, "scenario", None):
        return scenario_config(args.scenario, getattr(args, "variant", None))
    raise SystemExit("give --scenario NAME or --config PATH")


def hpc_view(config_path: Path) -> Path:
    """Write the config as the compute nodes see it to <hpc.state_root>/configs/; return the path."""
    import yaml
    from config_utils import atomic_write, load_hpc_config

    config = load_hpc_config(config_path)
    state_root = config["hpc"]["state_root"]
    if not state_root:
        raise SystemExit("hpc.state_root is not set (config_hpc.yml)")
    out = Path(state_root) / "configs" / Path(config_path).name
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(out, lambda f: yaml.safe_dump(config, f), encoding="utf-8", newline="")
    return out


def _lookup(config: dict, dotted: str):
    value = config
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            raise SystemExit(f"{dotted}: no such key")
        value = value[part]
    return value


def _python(script: str, *args) -> None:
    subprocess.run([sys.executable, str(REPO / script), *[str(a) for a in args]], cwd=REPO, check=True)


def _finish(submit: str | None, args) -> None:
    from hpc_common import submit_script

    if submit is None:
        return
    if args.submit:
        submit_script(submit)
    else:
        print(f"Submit on the cluster with: bash {submit}")


def _inline_job(config_path: Path, name: str, profile: str, argv: list[str], profile_sets: list[str]) -> str:
    """Write a one-job chain running `gfm_hpc.py <argv>` on a compute node; return its submit script."""
    from config_utils import load_config, load_hpc_config
    from hpc_common import JobChain, apply_profile_sets

    local, linux = load_config(config_path), load_hpc_config(config_path)
    hpc = apply_profile_sets(linux["hpc"], profile_sets)
    local_dir = Path(local["hpc"]["jobs_dir"])
    (local_dir / "logs").mkdir(parents=True, exist_ok=True)
    code_root = linux["paths"]["code_root"]
    node_config = str(hpc_view(config_path))  # complete in itself, wherever config_path lives
    chain = JobChain(hpc, local_dir, hpc["jobs_dir"])
    chain.add(name, profile, [f'cd "{code_root}"', " ".join(
        ['"$GFM_PY" hpc/gfm_hpc.py', *(shlex.quote(a) for a in [*argv, "--config", node_config])])])
    return chain.write_submit(f"submit_{name}.sh")


# ── commands ──────────────────────────────────────────────────────────────────


def cmd_run(args) -> None:
    config = _config_from(args)
    sets = args.profile_set
    if args.stage != "preprocess" and (args.fuse or args.preprocess_only):
        raise SystemExit("--fuse and --preprocess-only belong to run preprocess")
    if args.resume and args.stage not in ("simulate", "postprocess", "exposure"):
        raise SystemExit("--resume belongs to run simulate|postprocess|exposure")
    if args.stage == "preprocess":
        import generate_hpc_preprocess_job as gen
        submit = gen.generate(config, fuse=args.fuse, preprocess_only=args.preprocess_only, profile_sets=sets)
    elif args.stage == "simulate":
        import generate_hpc_simulation_jobs as gen
        submit = gen.generate(config, resume=args.resume, profile_sets=sets)
    elif args.stage == "postprocess":
        import generate_hpc_postprocess_job as gen
        submit = gen.generate(config, resume=args.resume, profile_sets=sets)
    elif args.stage == "exposure":
        import generate_hpc_exposure_jobs as gen
        submit = gen.generate(config, resume=args.resume, profile_sets=sets)
    else:
        import generate_hpc_flood_totals_and_plots_job as gen
        submit = gen.generate(config, profile_sets=sets)
    _finish(submit, args)


def _product_build_config(config: Path, build_dir: str) -> Path:
    """Write `config` with its source's product directory replaced by `build_dir` (the cache stays); return its path.

    The source is boundary_conditions.storm_tide_source: gfm_product builds into storm_tide_product_dir,
    coastal_rfa into coastal_rfa.product_dir (reading the gfm product, which stays).
    """
    import yaml
    from boundaries import storm_tide_source, storm_tide_source_dir
    from config_utils import atomic_write

    view = hpc_view(config)
    cfg = yaml.safe_load(view.read_text(encoding="utf-8"))
    bc = cfg["boundary_conditions"]
    current = {storm_tide_source_dir(cfg).resolve(), Path(bc["storm_tide_product_dir"]).resolve()}
    if Path(build_dir).resolve() in current:
        raise SystemExit(f"--build-dir is the current product directory ({build_dir})")
    if storm_tide_source(cfg) == "coastal_rfa":
        bc["coastal_rfa"]["product_dir"] = build_dir
    else:
        bc["storm_tide_product_dir"] = build_dir
    out = view.with_name("storm_tide_product_build.yml")
    atomic_write(out, lambda f: yaml.safe_dump(cfg, f), encoding="utf-8", newline="")
    return out


def _product_source(view: Path) -> tuple[str, bool]:
    """Return the config's storm-tide source and whether both of its product files exist.

    A build deletes them before its first stage and writes them last. gfm_product: both in place after
    a failed build means it failed before its deletions (every derived file is the previous build's) or
    after the product, in the boundary conditions. coastal_rfa deletes them before anything else, so
    both in place means its stage finished.
    """
    import yaml
    from boundaries import PRODUCT_HYDROGRAPHS_FILENAME, PRODUCT_LEVELS_FILENAME, storm_tide_source, storm_tide_source_dir

    cfg = yaml.safe_load(view.read_text(encoding="utf-8"))
    product_dir = storm_tide_source_dir(cfg)
    complete = all((product_dir / name).exists() for name in (PRODUCT_LEVELS_FILENAME, PRODUCT_HYDROGRAPHS_FILENAME))
    return storm_tide_source(cfg), complete


def cmd_product(args) -> None:
    config = scenario_config(args.scenario) if args.scenario else CONFIG_DIR / "config.yml"
    if args.submit:
        argv = ["product", *(["--build-dir", args.build_dir] if args.build_dir else []),
                *(["--skip-existing"] if args.skip_existing else []),
                *(["--hydrographs-only"] if args.hydrographs_only else [])]
        name = "storm_tide_hydrographs" if args.hydrographs_only else "storm_tide_product"
        _finish(_inline_job(config, name, "product", argv, args.profile_set), args)
        return
    config = Path(args.config) if args.config else config
    if args.hydrographs_only:
        # The levels stay, so the boundary conditions built from them do too.
        _python("preparation/run_preparation.py", "storm_tide_product", "--hydrographs-only", "--config",
                hpc_view(config))
        return
    if args.build_dir:
        # Without --skip-existing the gfm_product step also deletes the cached coastline nodes.
        _python("preparation/run_preparation.py", "storm_tide_product", "--skip-existing",
                "--config", _product_build_config(config, args.build_dir))
        return
    view = hpc_view(config)
    source, complete = _product_source(view)
    if args.skip_existing and source == "coastal_rfa":
        # Its stage keeps no intermediates: finished, only the boundary conditions remain; else run it again.
        steps = ["boundary_conditions"] if complete else ["storm_tide_product", "boundary_conditions"]
        _python("preparation/run_preparation.py", *steps, "--config", view)
        return
    if args.skip_existing and not complete:
        _python("preparation/run_preparation.py", "storm_tide_product", "--skip-existing", "--config", view)
        # Without --skip-existing: its cached intermediates hold the levels of the product being replaced.
        _python("preparation/run_preparation.py", "boundary_conditions", "--config", view)
        return
    if args.skip_existing:
        print("both product files are in place, and a build deletes them first: nothing to resume, rebuilding")
    _python("preparation/run_preparation.py", "storm_tide_product", "boundary_conditions", "--config", view)


def cmd_sfincs(args) -> None:
    import generate_calibration_jobs as gen

    args.config = str(_config_from(args)) if (args.config or args.scenario) else str(CONFIG_DIR / "config.yml")
    submit = gen.run(args.command, args)
    if submit and not args.submit:
        print(f"Submit on the cluster with: bash {submit}")


def validation_runs(config: dict, only: list[str] | None) -> list[list[str]]:
    """Return the commands of the config's validation.runs groups (all, or the `only` ones, in order)."""
    runs = config["validation"]["runs"]
    unknown = sorted(set(only or []) - set(runs))
    if unknown:
        raise SystemExit(f"validation.runs has no group(s) {unknown} (known: {', '.join(runs)})")
    return [list(map(str, cmd)) for group, cmds in runs.items() if not only or group in only for cmd in cmds]


def expand_run(cmd: list[str], own_config: Path) -> list[str]:
    """Replace {config} (this scenario) and {config:NAME} with HPC-view config paths, {run_root:NAME}.

    {run_root:NAME} is scenario NAME's base run root as the HPC sees it, also inside an argument.
    `cmd` comes from a loaded config, so its {variant} is already filled: empty in a base config,
    "__<variant>" in a variant's (flood_variants.variant_config).
    """
    from config_utils import load_hpc_config

    def run_root(match: re.Match) -> str:
        return load_hpc_config(scenario_config(match.group(1)))["paths"]["run_root"]

    out = []
    for arg in cmd:
        if arg == "{config}":
            arg = str(hpc_view(own_config))
        elif arg.startswith("{config:") and arg.endswith("}"):
            # {variant} filled in makes NAME "<scenario>__<variant>": the check needs them apart.
            scenario, _, variant = arg[len("{config:"):-1].partition("__")
            arg = str(hpc_view(scenario_config(scenario, variant or None)))
        out.append(re.sub(r"\{run_root:(\w+)\}", run_root, arg))
    return out


def cmd_validate(args) -> None:
    from config_utils import load_hpc_config

    config = _config_from(args)
    if args.submit:
        argv = ["validate", *(["--only", *args.only] if args.only else [])]
        name = f"validate_{Path(config).stem.replace('_materialized', '')}" + "".join(f"_{g}" for g in args.only or [])
        _finish(_inline_job(config, name, "validation", argv, args.profile_set), args)
        return
    commands = validation_runs(load_hpc_config(config), args.only)
    if not commands:
        raise SystemExit(f"{config} has no validation.runs")
    for cmd in commands:
        full = expand_run(cmd, config)
        print("$ " + " ".join(full), flush=True)
        _python(*full)


def cmd_progress(args, extra: list[str]) -> None:
    config = _config_from(args) if (args.config or args.scenario) else CONFIG_DIR / "config.yml"
    _python(PROGRESS[args.pipeline], "--config", config, *(["--watch", args.watch] if args.watch else []), *extra)


def cmd_failures(args) -> None:
    _python("snakemake_workflow/scripts/collect_hpc_failures.py", "--config", _config_from(args),
            *(["--out", args.out] if args.out else []))


def cmd_config(args) -> None:
    import yaml
    from config_utils import load_config, load_hpc_config

    if args.name and args.scenario:
        raise SystemExit("config: give the scenario once, as NAME or as --scenario NAME")
    path = Path(args.config) if args.config else scenario_config(args.scenario or args.name or "production",
                                                                 args.variant)
    if args.key:
        value = _lookup((load_hpc_config if args.hpc else load_config)(path), args.key)
        if value is None:
            # Printed, "None" would pass a plan's ${VAR:?} guard as a path.
            raise SystemExit(f"{args.key} is null in {path.name}")
        print(value if not isinstance(value, (dict, list)) else yaml.safe_dump(value, sort_keys=False).rstrip())
    elif args.hpc:
        print(hpc_view(path))
    else:
        print(path)


def cmd_check_targets(args) -> None:
    """Exit 1 unless every path listed in the target files exists (the dispatch job's gate)."""
    from hpc_common import missing_paths

    paths = [line.strip() for f in args.files for line in Path(f).read_text().splitlines() if line.strip()]
    n, first = missing_paths(paths)
    if n:
        print(f"{n} of {len(paths)} preprocessing output(s) missing, e.g.:", *first, sep="\n  ", file=sys.stderr)
        raise SystemExit(1)
    print(f"all {len(paths)} preprocessing output(s) present")


def run_gaps(config: dict, *, merged: bool = True) -> list[str]:
    """Return what a finished simulate + merge-only run of `config` still lacks (empty: complete).

    Every (tile, RP, SLR) waterdepth and (tile, SLR) static flood as a final depth (a first solve
    without its update does not count), no out-of-memory marker on any of the tiles, and, unless
    `merged` is False, the merged outputs: the local-native VRT per event, or every EPSG:4326 merge chunk.
    """
    from config_utils import merged_waterlevel_names
    from hpc_common import missing_paths
    from output_paths import merged_waterdepth, tile_static_waterdepth, tile_waterdepth
    from tiles import build_chunk_grid, load_tile_grid

    tiles = load_tile_grid(config["tile_grid"]["path"])
    tile_ids = [str(int(t)) for t in tiles["tile_id"]]
    events = [(f"RP{rp}", wl) for rp in config["boundary_conditions"]["return_periods"]
              for wl in merged_waterlevel_names(config["boundary_conditions"], config["adaptation"])]
    model_outputs = Path(config["simulation"]["model_outputs"])
    merged_dir = Path(config["postprocessing"]["merged_outputs"])
    gaps = []
    oom = [t for t in tile_ids if (model_outputs / "oom_tiles" / f"{t}.txt").exists()]
    if oom:
        gaps.append(f"{len(oom)} tile(s) out of memory ({model_outputs / 'oom_tiles'}), e.g. {oom[:5]}")
    waterlevel_names = merged_waterlevel_names(config["boundary_conditions"], config["adaptation"])
    groups = {"waterdepth": [tile_waterdepth(model_outputs, t, rp, wl) for t in tile_ids for rp, wl in events],
              "static flood": [tile_static_waterdepth(model_outputs, t, wl) for t in tile_ids for wl in waterlevel_names]}
    if not merged:
        pass
    elif config["simulation"]["dem_source_manifest"]:
        groups["local-native VRT"] = [merged_dir / "local_native" / f"waterdepth_{rp}_{wl}.vrt" for rp, wl in events]
    else:
        chunk_ids = build_chunk_grid(tiles, config["postprocessing"]["chunk_size_deg"])["chunk_id"]
        groups["merged chunk"] = [merged_waterdepth(merged_dir, c, rp, wl) for c in chunk_ids for rp, wl in events]
    for what, paths in groups.items():
        n, first = missing_paths([str(p) for p in paths])
        if n:
            gaps.append(f"{n} of {len(paths)} {what} output(s) missing, e.g. " + ", ".join(first))
    return gaps


def cmd_check_run(args) -> None:
    from config_utils import load_config

    config_path = _config_from(args)
    gaps = run_gaps(load_config(config_path), merged=not args.waterdepths)
    if gaps:
        print(f"{config_path.name}: run incomplete", *gaps,
              "rerun what is missing: gfm_hpc.py run simulate --resume (same --scenario/--variant) --submit",
              sep="\n  ", file=sys.stderr)
        raise SystemExit(RUN_INCOMPLETE)
    what = "waterdepth" if args.waterdepths else "waterdepth and merged output"
    print(f"{config_path.name}: every {what} present, no out-of-memory tile")


# ── command line ──────────────────────────────────────────────────────────────


def _scenario_args(p: argparse.ArgumentParser, default: str | None = None) -> None:
    g = p.add_mutually_exclusive_group()
    g.add_argument("--scenario", default=default, help="config/<NAME>_materialized.yml; production = config.yml")
    g.add_argument("--config", default=None, help="a config file instead of a scenario name")
    p.add_argument("--variant", default=None, help="flood-model variant: config/<NAME>__<VARIANT>_materialized.yml")


def build_parser() -> argparse.ArgumentParser:
    import generate_calibration_jobs as sfincs_gen
    from hpc_common import add_profile_set_argument

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_command(name: str, help_text: str) -> argparse.ArgumentParser:
        # No prefix matching: `--reset` must not stand for `--reset-runs`.
        return sub.add_parser(name, allow_abbrev=False, help=help_text)

    p = add_command("run", "write (and --submit) a pipeline stage's job chain")
    p.add_argument("stage", choices=["preprocess", "simulate", "postprocess", "exposure", "flood-totals"])
    _scenario_args(p)
    p.add_argument("--resume", action="store_true", help="simulate/postprocess/exposure: only what is missing")
    p.add_argument("--preprocess-only", action="store_true", help="preprocess: no simulation dispatch")
    p.add_argument("--fuse", action="store_true", help="preprocess: every tile hop 0, simulate in the same job")
    p.add_argument("--submit", action="store_true")
    add_profile_set_argument(p)

    p = add_command("product", "rebuild the storm-tide product of boundary_conditions.storm_tide_source "
                               "(gfm_product or coastal_rfa) + boundary conditions (production, or --scenario)")
    p.add_argument("--config", default=None, help="run inline with this config (as the job does)")
    p.add_argument("--scenario", default=None,
                   help="config/<NAME>_materialized.yml instead of config.yml (e.g. coastal_rfa)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--build-dir", default=None,
                   help="build the product into this directory only; no boundary conditions, current files untouched")
    g.add_argument("--skip-existing", action="store_true",
                   help="resume a failed build: keep the derived files it wrote, recompute the boundary conditions")
    g.add_argument("--hydrographs-only", action="store_true",
                   help="rebuild only the hydrographs on the current levels; levels and boundary conditions stay")
    p.add_argument("--submit", action="store_true", help="as a job (profile product)")
    add_profile_set_argument(p)

    p = add_command("sfincs", "SFINCS calibration chain")
    ssub = p.add_subparsers(dest="command", required=True)
    for command in sfincs_gen.COMMANDS:
        sp = ssub.add_parser(command, allow_abbrev=False)
        _scenario_args(sp)
        sfincs_gen.add_arguments(sp, command)

    p = add_command("validate", "run the scenario's validation.runs")
    _scenario_args(p)
    p.add_argument("--only", nargs="+", default=None, help="validation.runs groups")
    p.add_argument("--submit", action="store_true", help="as a job (profile validation)")
    add_profile_set_argument(p)

    p = add_command("progress", "the progress monitors hpc/monitor/check_*_progress.py and "
                                "sfincs_tiles/check_calibration_progress.py (extra options pass through)")
    p.add_argument("pipeline", choices=list(PROGRESS))
    _scenario_args(p)
    p.add_argument("--watch", default=None, metavar="SECONDS")

    p = add_command("failures", "collect_hpc_failures.py")
    _scenario_args(p)
    p.add_argument("--out", default=None)

    p = add_command("config", "print a scenario's config path, the HPC view (--hpc) or one value")
    p.add_argument("name", nargs="?", default=None, help="the scenario, as --scenario (default: production)")
    _scenario_args(p)
    p.add_argument("--hpc", action="store_true", help="the compute nodes' view (config_hpc.yml layered)")
    p.add_argument("--key", default=None, help="dotted key, e.g. hpc.jobs_dir")

    p = add_command("check-run", f"exit {RUN_INCOMPLETE} while a scenario's simulate + merge run is incomplete")
    _scenario_args(p)
    p.add_argument("--waterdepths", action="store_true", help="only the solves, not the merged outputs")

    p = add_command("check-targets", "exit 1 unless every path in the target files exists")
    p.add_argument("files", nargs="+")
    return parser


def main(argv: list[str] | None = None) -> None:
    args, extra = build_parser().parse_known_args(argv)
    if extra and args.cmd != "progress":
        raise SystemExit(f"unrecognized arguments: {' '.join(extra)}")
    if args.cmd == "progress":
        cmd_progress(args, extra)
        return
    {"run": cmd_run, "product": cmd_product, "sfincs": cmd_sfincs,
     "validate": cmd_validate, "failures": cmd_failures, "config": cmd_config,
     "check-targets": cmd_check_targets, "check-run": cmd_check_run}[args.cmd](args)


if __name__ == "__main__":
    main()
