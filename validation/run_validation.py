"""Score a run against the regulatory flood maps, diagnose the disagreement and collect the figures.

Work is grouped in cases that can run as separate jobs: one per catalog country (`gbr`, `can`:
validate_country.py with its maps, run_multi_rp_summary.py, the diagnostics of that country's
benchmarks), `england` (rescore_england_fz3.py, validate_england_fz2_band.py and the England
diagnostics), `sf_bay` (validate_sf_bay.py and its diagnostics) and `tables` (the cross-country
summary, compare_against_published.py, build_overview_table.py; run it after the others). A diagnostic
is a validation.diagnostics entry: diagnose_disagreement.py and, with a local_dem,
compare_local_inputs.py. Each step is a subprocess; a failed step skips only the steps of this run that
read its output, and the driver exits 1 if any step failed or was skipped. Every figure this run
writes under validation.output_dir is copied with its caption to {visualization.output_dir}/validation.

Usage:
    python validation/run_validation.py --config <production config> \\
        [--cases gbr can england sf_bay tables] [--skip-plots] [--skip-diagnostics] \\
        [--diagnostics NAME ...] [--fail-fast]
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config_utils import atomic_write, load_config, retry_transient_io  # noqa: E402
from step_runner import run_step  # noqa: E402
import validation as v  # noqa: E402

SCRIPTS_DIR = Path(__file__).resolve().parent
PYTHON = sys.executable
# Benchmarks too large for validate_country's whole-chunk rasterisation, with the script scoring each.
STANDALONE_SCORERS = {
    "england_ea_floodzone3_sea": "rescore_england_fz3.py",
    "england_ea_floodzone2_sea": "validate_england_fz2_band.py",
}
ENGLAND, SF_BAY, TABLES = "england", "sf_bay", "tables"
FIGURE_SUFFIXES = (".png", ".pdf")


class _Steps:
    def __init__(self, fail_fast: bool) -> None:
        self.fail_fast = fail_fast
        self.results: dict[str, bool] = {}

    def run(self, label: str, script: str, args: list[str], needs: tuple[str, ...] = ()) -> bool:
        """Run `script` unless a step of `needs` ran in this process and did not succeed."""
        missing = [n for n in needs if self.results.get(n) is False]
        if missing:
            print(f"\n  - skipped {label}: needs {', '.join(missing)}")
            self.results[label] = False
            return False
        ok = run_step([PYTHON, str(SCRIPTS_DIR / script), *args], label, self.fail_fast)
        self.results[label] = ok
        return ok


def diagnostic_case(entry: dict, bench_catalog) -> str:
    """Return the case a validation.diagnostics entry runs in."""
    if entry["benchmark"] == SF_BAY:
        return SF_BAY
    if entry["benchmark"] in STANDALONE_SCORERS:
        return ENGLAND
    return v.load_benchmark_spec(bench_catalog, entry["benchmark"]).country_iso.lower()


def _diagnostic_args(entry: dict) -> list[str]:
    if entry["benchmark"] == SF_BAY:
        where = ["--sf-bay"]
    else:
        where = ["--benchmark-key", entry["benchmark"]]
    if "bbox" in entry:
        where += ["--bbox", *(str(x) for x in entry["bbox"])]
    elif "region" in entry:
        where += ["--region", entry["region"]]
    where += ["--name", entry["name"], "--return-period", entry["return_period"]]
    if "resolution_arcsec" in entry:
        where += ["--resolution-arcsec", str(entry["resolution_arcsec"])]
    return where


def _has_multi_rp(country_iso: str, bench_catalog) -> bool:
    return any(v.load_benchmark_spec(bench_catalog, key).comparison_return_periods
               for key in v.find_benchmark_keys(bench_catalog, [country_iso]) if key not in STANDALONE_SCORERS)


def _write_summary(val_cfg: dict, countries: list[str]) -> None:
    rp, slr = val_cfg["return_period"], val_cfg["waterlevel_name"]
    frames = [pd.read_csv(p) for c in countries
              if (p := Path(val_cfg["output_dir"]) / c / f"metrics_{c}_{rp}_{slr}.csv").exists()]
    if not frames:
        print("\nNo per-country metrics CSVs found - nothing to summarize.")
        return
    summary = pd.concat(frames, ignore_index=True)
    summary_path = Path(val_cfg["output_dir"]) / f"summary_{rp}_{slr}.csv"
    retry_transient_io(summary_path.parent.mkdir, parents=True, exist_ok=True)
    atomic_write(summary_path, lambda f: summary.to_csv(f, index=False), mode="w", encoding="utf-8", newline="")
    print(f"\nCross-country summary written: {summary_path} ({len(summary)} row(s))")


def collect_figures(src: Path, dest: Path, since: float) -> list[Path]:
    """Copy the figures written under `src` since `since` (epoch s), with their captions, to `dest`."""
    copied = []
    for suffix in FIGURE_SUFFIXES:
        for fig in sorted(src.rglob(f"*{suffix}")):
            if fig.stat().st_mtime < since or dest in fig.parents:
                continue
            target = dest / fig.relative_to(src)
            retry_transient_io(target.parent.mkdir, parents=True, exist_ok=True)
            for path in (fig, fig.with_suffix(".txt")):
                if path.exists():
                    retry_transient_io(shutil.copy2, path, target.with_suffix(path.suffix))
            copied.append(target)
    return copied


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _default_cfg = str(SCRIPTS_DIR.parent / "snakemake_workflow" / "config" / "config.yml")
    parser.add_argument("--config", default=_default_cfg)
    parser.add_argument("--cases", nargs="+", default=None, help="cases to run, in this order (default: all)")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--skip-plots", action="store_true", help="metrics CSVs only, skip the country maps")
    parser.add_argument("--skip-diagnostics", action="store_true", help="scoring only")
    parser.add_argument("--diagnostics", nargs="+", default=None,
                        help="validation.diagnostics names to run (default: all of the selected cases)")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    cfg = load_config(config_path)
    val_cfg = cfg["validation"]
    out_dir = Path(val_cfg["output_dir"])
    figures_dir = Path(cfg["visualization"]["output_dir"]) / "validation"
    bench_catalog = v.load_benchmark_catalog(val_cfg)

    countries = v.coastal_benchmark_countries(bench_catalog)
    all_cases = [c.lower() for c in countries] + [ENGLAND, SF_BAY, TABLES]
    cases = args.cases or all_cases
    unknown_cases = set(cases) - set(all_cases)
    if unknown_cases:
        raise SystemExit(f"unknown case(s) {sorted(unknown_cases)} (known: {', '.join(all_cases)})")
    entries = val_cfg["diagnostics"]
    unknown = set(args.diagnostics or []) - {e["name"] for e in entries}
    if unknown:
        raise SystemExit(f"validation.diagnostics has no entries {sorted(unknown)}")
    if not args.skip_diagnostics:
        entries = [e for e in entries if args.diagnostics is None or e["name"] in args.diagnostics]
    else:
        entries = []
    print(f"Validation cases {', '.join(cases)} -> {out_dir}")

    cfg_arg = ["--config", str(config_path)]
    skip = ["--skip-benchmarks", *STANDALONE_SCORERS]
    steps = _Steps(args.fail_fast)
    t_start = time.time()

    for case in cases:
        country = case.upper()
        if country in countries:
            if steps.run(f"validate_country {country}", "validate_country.py",
                         [*cfg_arg, "--country", country, *skip]) and not args.skip_plots:
                steps.run(f"plot_agreement_map {country}", "plot_agreement_map.py", [*cfg_arg, "--country", country])
            if _has_multi_rp(country, bench_catalog):
                # multi_rp_summary.csv holds the countries of one call: one country has comparison RPs.
                steps.run("run_multi_rp_summary", "run_multi_rp_summary.py", [*cfg_arg, "--countries", country, *skip])
        elif case == ENGLAND:
            for script in STANDALONE_SCORERS.values():
                steps.run(script.removesuffix(".py"), script, cfg_arg)
        elif case == SF_BAY:
            steps.run("validate_sf_bay", "validate_sf_bay.py", [*cfg_arg, "--out-dir", str(out_dir / "USA")])
        elif case == TABLES:
            _write_summary(val_cfg, countries)
            needs = (*(f"validate_country {c}" for c in countries), "run_multi_rp_summary",
                     *(s.removesuffix(".py") for s in STANDALONE_SCORERS.values()), "validate_sf_bay")
            steps.run("compare_against_published", "compare_against_published.py", cfg_arg, needs=needs)
            steps.run("build_overview_table", "build_overview_table.py", cfg_arg, needs=needs)

        for entry in (e for e in entries if diagnostic_case(e, bench_catalog) == case):
            where = _diagnostic_args(entry)
            steps.run(f"diagnose_disagreement {entry['name']}", "diagnose_disagreement.py",
                      [*cfg_arg, *where, "--out-dir", str(out_dir / "causes")])
            if "local_dem" in entry:
                steps.run(f"compare_local_inputs {entry['name']}", "compare_local_inputs.py",
                          [*cfg_arg, *where, "--local-dem", entry["local_dem"], "--out-dir", str(out_dir / "local_inputs")])

    copied = collect_figures(out_dir, figures_dir, t_start)
    print(f"\n{len(copied)} figure(s) copied to {figures_dir}")

    print(f"\n{'═' * 60}\n  Validation complete ({(time.time() - t_start) / 60:.1f} min)\n{'═' * 60}")
    for step, ok in steps.results.items():
        print(f"  {'✓' if ok else '✗'}  {step}")
    if not all(steps.results.values()):
        print("\n  Some steps failed or were skipped - check the output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
