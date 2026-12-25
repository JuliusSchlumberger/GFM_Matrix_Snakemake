"""Run the post-simulation analysis pipeline steps enabled by config.yml analysis.*.

Each step runs in its own subprocesses, so a crash does not abort later steps unless
--fail-fast. Switches: compute_exposure, compute_flood_totals (raw per-country totals),
plot_burning_ember, plot_timeseries, plot_tipping_points, plot_extended_pathways,
plot_slr_vs_population, compute_tipping_points_summary, compute_adaptation_pathways,
plot_custom_pathways, plot_exposure_change, plot_adaptation_potential,
plot_protection_failure, plot_world_maps (slow globally). All figures and the pathway
tables go directly into --out-dir.

Usage:
    python analysis/run_analysis.py \\
        [--config snakemake_workflow/config/config.yml] \\
        [--exposure-dir <merged_results>/exposure] \\
        [--out-dir <figures>] \\
        [--fail-fast] [--only-exposure | --only-plots] [--skip-world-maps]
"""

import argparse
import sys
import time
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config_utils import load_config  # noqa: E402
from step_runner import run_step  # noqa: E402


SCRIPTS_DIR = Path(__file__).resolve().parent
PYTHON = sys.executable


class Step(NamedTuple):
    key: str
    switch: str
    kind: str
    title: str
    skip_label: str
    runs: tuple[tuple[str, tuple[str, ...]], ...]


# "compute" steps write to <exposure-dir>; "plot" steps read it and write to <out-dir>.
# A run is (script, args): every run gets --config first, and "{exposure_dir}" / "{out_dir}" in
# its args are filled in. A step's runs go in order and stop at the first failure.
_PLOT = ("--exposure-dir", "{exposure_dir}", "--out-dir", "{out_dir}")

# In run order.
_STEPS = [
    Step("exposure", "compute_exposure", "compute",
         "Exposure analysis (baseline / protect / retreat / avoid / protect + avoid)", "Exposure analysis",
         (("compute_exposure_analysis.py", ("--out-dir", "{exposure_dir}")),)),
    Step("flood_totals", "compute_flood_totals", "compute",
         "Flood totals (per-country flooded area / exposed population per RP, SLR)", "Flood totals",
         (("compute_flood_totals.py", ("--exposure-dir", "{exposure_dir}")),)),
    Step("burning_ember", "plot_burning_ember", "plot",
         "Burning-ember / impact-matrix figures", "Burning-ember plots",
         (("plot_burning_ember.py", _PLOT),)),
    Step("timeseries", "plot_timeseries", "plot",
         "EAI time-series along SSP trajectories", "Time-series plots",
         (("plot_timeseries.py", _PLOT),)),
    Step("tipping_points", "plot_tipping_points", "plot",
         "Tipping-point figure (visualization.tipping_points)", "Tipping-point figure",
         (("plot_tipping_points.py", _PLOT),)),
    Step("extended_pathways", "plot_extended_pathways", "plot",
         "Pathways beyond 2100 (visualization.extended_pathways)", "Pathways beyond 2100",
         (("plot_extended_pathways.py", _PLOT),)),
    Step("slr_vs_population", "plot_slr_vs_population", "plot",
         "SLR vs population: waterfalls + scatter (visualization.slr_vs_population)", "SLR vs population",
         (("plot_slr_vs_population.py", _PLOT),)),
    Step("tipping_point_tables", "compute_tipping_points_summary", "plot",
         "Median tipping year per strategy, design and SSP (tables)", "Tipping-point tables",
         (("compute_tipping_points_summary.py", _PLOT),)),
    Step("adaptation_pathways", "compute_adaptation_pathways", "plot",
         "Adaptation-pathway chains of up to 3 measures (tables)", "Adaptation pathways",
         (("compute_adaptation_pathways.py", _PLOT),)),
    # plot_custom_pathways.py draws SSP2 and SSP5, from the tables the two runs before it write.
    Step("custom_pathways", "plot_custom_pathways", "plot",
         "Hand-specified adaptation pathways, SSP2 and SSP5 (tables + metro maps)", "Custom pathways",
         (("compute_custom_pathways.py", _PLOT + ("--ssp", "SSP2")),
          ("compute_custom_pathways.py", _PLOT + ("--ssp", "SSP5")),
          ("plot_custom_pathways.py", ("--csv-ssp2", "{out_dir}/custom_pathways_SSP2.csv",
                                       "--csv-ssp5", "{out_dir}/custom_pathways_SSP5.csv",
                                       "--out-dir", "{out_dir}")))),
    Step("exposure_change", "plot_exposure_change", "plot",
         "Exposure change 2020-2100: coastline maps + global series", "Exposure change figure",
         (("plot_exposure_change_figure.py", _PLOT),)),
    Step("uncertainty_budget", "compute_uncertainty_budget", "plot",
         "EAI range per uncertainty source: table and figure", "Uncertainty budget",
         (("compute_uncertainty_budget.py", _PLOT),)),
    Step("adaptation_potential", "plot_adaptation_potential", "plot",
         "Adaptation potential coastline maps", "Adaptation potential figure",
         (("plot_adaptation_potential_map.py", _PLOT),)),
    Step("protection_failure", "plot_protection_failure", "plot",
         "Protection failure coastline map", "Protection failure figure",
         (("plot_protection_failure_map.py", _PLOT),)),
    Step("world_maps", "plot_world_maps", "plot",
         "World choropleth maps", "World maps",
         (("plot_world_map.py", _PLOT),)),
]


def step_commands(step: Step, config_path: Path, exposure_dir: Path, out_dir: Path) -> list[list[str]]:
    """Return the subprocess command of each of `step`'s runs, in order."""
    dirs = {"exposure_dir": str(exposure_dir), "out_dir": str(out_dir)}
    return [[PYTHON, str(SCRIPTS_DIR / script), "--config", str(config_path), *(a.format(**dirs) for a in args)]
            for script, args in step.runs]


def skip_reasons(switches: dict, args: argparse.Namespace) -> dict[str, str]:
    """Return why each skipped step is skipped (results key -> reason); steps not listed run."""
    skip_flags = {"exposure": ("--skip-exposure", args.skip_exposure),
                  "flood_totals": ("--skip-flood-totals", args.skip_flood_totals),
                  "world_maps": ("--skip-world-maps", args.skip_world_maps)}
    reasons = {}
    for step in _STEPS:
        why = [] if switches[step.switch] else [f"analysis.{step.switch} = false"]
        if args.only_exposure and step.kind == "plot":
            why.append("--only-exposure")
        if args.only_plots and step.kind == "compute":
            why.append("--only-plots")
        flag, given = skip_flags.get(step.key, (None, False))
        if given:
            why.append(flag)
        if why:
            reasons[step.key] = ", ".join(why)
    return reasons


def main() -> None:
    """Run the enabled analysis steps; exit 1 if any step failed."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    _default_cfg = str(SCRIPTS_DIR.parent / "snakemake_workflow" / "config" / "config.yml")
    parser.add_argument("--config", default=_default_cfg,
                        help=f"path to config.yml (default: {_default_cfg})")
    parser.add_argument("--exposure-dir", default=None,
                        help="exposure CSV directory (default: merged_outputs/exposure)")
    parser.add_argument("--out-dir", default=None,
                        help="figures root directory (default: visualization.output_dir)")
    parser.add_argument("--fail-fast", action="store_true",
                        help="abort on first failed step")
    only = parser.add_mutually_exclusive_group()
    only.add_argument("--only-exposure", action="store_true",
                      help="skip the plot steps; the compute steps keep their analysis.* switch")
    only.add_argument("--only-plots", action="store_true",
                      help="skip the compute steps (exposure, flood totals)")
    parser.add_argument("--skip-exposure",    action="store_true")
    parser.add_argument("--skip-flood-totals", action="store_true",
                        help="skip compute_flood_totals.py even if analysis.compute_flood_totals is true "
                             "(e.g. it already ran standalone - see analysis/compute_flood_totals.py's own "
                             "--workers for a much faster parallel run of just that step)")
    parser.add_argument("--skip-world-maps",  action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    cfg = load_config(config_path)

    viz        = cfg["visualization"]
    merged_out = cfg["postprocessing"]["merged_outputs"]

    exposure_dir = Path(args.exposure_dir or f"{merged_out}/exposure")
    out_dir = Path(args.out_dir or viz["output_dir"])

    reasons = skip_reasons(cfg["analysis"], args)

    results: dict[str, bool] = {}
    t_start = time.time()

    for step in _STEPS:
        if step.key in reasons:
            print(f"\n  [ SKIP ] {step.skip_label} ({reasons[step.key]})")
            continue
        commands = step_commands(step, config_path, exposure_dir, out_dir)
        results[step.key] = all(run_step(cmd, step.title, args.fail_fast) for cmd in commands)

    total = time.time() - t_start
    print(f"\n{'═' * 60}")
    print(f"  Analysis pipeline complete  ({total / 60:.1f} min)")
    print(f"{'═' * 60}")
    for step, ok in results.items():
        icon = "✓" if ok else "✗"
        print(f"  {icon}  {step}")
    if not all(results.values()):
        print("\n  Some steps failed — check output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
