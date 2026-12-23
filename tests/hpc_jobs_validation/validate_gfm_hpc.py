"""hpc/gfm_hpc.py and hpc_common: profiles, packers, scenario names, the dispatch gate, rerun, validate, plan."""

import math
import re
import shlex
import sys
from argparse import Namespace
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hpc_fixture as fx  # noqa: E402

sys.path.insert(0, str(fx.REPO / "hpc"))
import gfm_hpc  # noqa: E402
import harness  # noqa: E402
import generate_calibration_jobs as sfincs  # noqa: E402
import hpc_common  # noqa: E402
from hpc_common import apply_profile_sets, even_split, lpt_pack, missing_paths, resolve_profile  # noqa: E402

HPC = {"account": "acct", "profiles": {"default": {"partition": "1vcpu", "time": "1-00:00:00", "mem": "7G",
                                                    "cpus_per_task": 1},
                                        "post": {"partition": "4vcpu", "cpus_per_task": 4, "mem": ""}}}
# The paths every config declares besides root, run and run_root (config.yml).
_OTHER_PATHS = {"processed_inputs_dir": "{root}/processed_inputs", "figures_root": "{root}/figures",
                "investigations_root": "{root}/investigations", "production_run": "main_production",
                "production_run_root": "{root}/{production_run}"}


def test_resolve_profile_layers() -> None:
    assert resolve_profile(HPC, "post") == {"account": "acct", "partition": "4vcpu", "time": "1-00:00:00",
                                            "mem": "7G", "cpus_per_task": 4}
    assert resolve_profile(HPC, "post", {"time": "0-01:00:00"})["time"] == "0-01:00:00"
    with pytest.raises(KeyError, match="hpc.profiles.nope"):
        resolve_profile(HPC, "nope")
    with pytest.raises(ValueError, match="mem"):
        resolve_profile({"account": "", "profiles": {"default": {"time": "1", "cpus_per_task": 1}, "x": {}}}, "x")


def test_profile_set() -> None:
    hpc = {"profiles": {"default": {}, "post": None}}
    apply_profile_sets(hpc, ["post.partition=16vcpu", "post.cpus_per_task=16", "default.time=2-00:00:00"])
    assert hpc["profiles"] == {"default": {"time": "2-00:00:00"}, "post": {"partition": "16vcpu", "cpus_per_task": 16}}
    for bad, msg in (("post.partition", "PROFILE.FIELD=VALUE"), ("partition=4vcpu", "PROFILE.FIELD=VALUE"),
                     ("nope.mem=1G", "unknown profile"), ("post.nodes=2", "field must be")):
        with pytest.raises(ValueError, match=msg):
            apply_profile_sets(hpc, [bad])


def test_packers() -> None:
    assert even_split(list("abcde"), 2) == [list("abc"), list("de")]
    assert even_split(list("ab"), 5) == [["a"], ["b"]]
    assert even_split([], 3) == []
    # Descending cost, ties in insertion order, least-loaded bucket with the lowest index.
    assert lpt_pack({"a": 1, "b": 5, "c": 3, "d": 3, "e": 1}, 2) == [["b", "a", "e"], ["c", "d"]]
    assert lpt_pack({"a": 1}, 3) == [["a"], [], []]


def test_scenario_names_and_stale_materialized_configs(tmp_path) -> None:
    from config_utils import materialize_config
    from flood_variants import variant_config

    flooding = {"model": "eikonal", "friction_source": "landcover", "friction_scale_factor": 0.35,
                "uniform_attenuation_m_per_km": 0.1, "volume_cap": {"enabled": False}}
    (tmp_path / "config.yml").write_text(yaml.safe_dump({
        "paths": {"root": "/r", "run": "production", "run_root": "{root}/{run}"},
        "simulation": {"model_outputs": "{run_root}/mo", "preprocessing_inputs_dir": None, "flooding": flooding},
        "validation": {"output_dir": "{run_root}/v", "runs": {}}}))
    (tmp_path / "config_local.yml").write_text(yaml.safe_dump({"paths": {"root": "/local"}}))
    (tmp_path / "s.yml").write_text(yaml.safe_dump({"paths": {"run": "case/s"}}))

    def materialize() -> None:  # as materialize_configs.py, the variant at a calibrated rate
        merged = materialize_config(tmp_path / "config.yml", [tmp_path / "s.yml"], tmp_path / "s_materialized.yml")
        materialize_config(tmp_path / "config.yml", [variant_config(merged, "eikonal_uniform", 0.25)],
                           tmp_path / "s__eikonal_uniform_materialized.yml")

    materialize()
    assert gfm_hpc.scenario_config("production", config_dir=tmp_path) == tmp_path / "config.yml"
    assert gfm_hpc.scenario_config("s", config_dir=tmp_path) == tmp_path / "s_materialized.yml"
    assert (gfm_hpc.scenario_config("s", "eikonal_uniform", config_dir=tmp_path)
            == tmp_path / "s__eikonal_uniform_materialized.yml")
    (tmp_path / "s.yml").write_text(yaml.safe_dump({"paths": {"run": "case/s"}}))  # newer, same content
    gfm_hpc.scenario_config("s", config_dir=tmp_path)
    (tmp_path / "config_local.yml").write_text(yaml.safe_dump({"paths": {"root": "/moved"}}))
    for variant in (None, "eikonal_uniform"):
        with pytest.raises(SystemExit, match=r"stale \(paths.root differ.*materialize_configs.py s"):
            gfm_hpc.scenario_config("s", variant, config_dir=tmp_path)
    materialize()
    gfm_hpc.scenario_config("s", "eikonal_uniform", config_dir=tmp_path)
    with pytest.raises(SystemExit, match="materialize_configs.py t"):
        gfm_hpc.scenario_config("t", config_dir=tmp_path)
    # Production has no override file, and its variants a run root of their own.
    run = "eikonal_uniform_best_per_tile"
    with pytest.raises(SystemExit, match=f"materialize_configs.py production --variants {run} --calibrated"):
        gfm_hpc.scenario_config("production", run, config_dir=tmp_path)
    path = tmp_path / f"production__{run}_materialized.yml"
    config = materialize_config(tmp_path / "config.yml",
                                [variant_config(materialize_config(tmp_path / "config.yml", []), run, 0.25)], path)
    assert gfm_hpc.scenario_config("production", run, config_dir=tmp_path) == path
    assert config["paths"]["run"] == f"production__{run}"


def test_config_key_refuses_a_null_value(tmp_path, capsys) -> None:
    cfg = tmp_path / "c.yml"
    cfg.write_text(yaml.safe_dump({"paths": {**_OTHER_PATHS, "root": "/r", "run": "production",
                                             "run_root": "{root}/{run}"}, "hpc": {"jobs_dir": None}}))
    gfm_hpc.main(["config", "--config", str(cfg), "--key", "paths.root"])
    assert capsys.readouterr().out.strip() == "/r"
    with pytest.raises(SystemExit, match="hpc.jobs_dir is null"):
        gfm_hpc.main(["config", "--config", str(cfg), "--key", "hpc.jobs_dir"])


def test_an_option_prefix_is_no_abbreviation() -> None:
    parse = gfm_hpc.build_parser().parse_known_args
    assert parse(["sfincs", "rerun", "--part", "models", "--reset"])[1] == ["--reset"]
    assert parse(["run", "simulate", "--scenario", "s", "--res"])[1] == ["--res"]
    assert parse(["run", "simulate", "--scenario", "s", "--resume"])[0].resume


def test_config_takes_the_scenario_as_name_or_option(monkeypatch, capsys) -> None:
    monkeypatch.setattr(gfm_hpc, "scenario_config", lambda name, variant=None: Path(f"{name}{variant or ''}.yml"))
    for argv in (["config", "s"], ["config", "--scenario", "s"]):
        gfm_hpc.main(argv)
        assert capsys.readouterr().out.strip() == "s.yml"
    gfm_hpc.main(["config", "--scenario", "s", "--variant", "_v"])
    assert capsys.readouterr().out.strip() == "s_v.yml"
    gfm_hpc.main(["config"])
    assert capsys.readouterr().out.strip() == "production.yml"
    with pytest.raises(SystemExit, match="once"):
        gfm_hpc.main(["config", "s", "--scenario", "t"])


def test_dispatch_gate_counts_missing_preprocessing_outputs(tmp_path, capsys, monkeypatch) -> None:
    import config_utils

    monkeypatch.setattr(config_utils, "path_ready", lambda p: False)  # no retry delays
    present = tmp_path / "dem.tif"
    present.write_bytes(b"x")
    targets = tmp_path / "preprocess_batch_000_targets.txt"
    targets.write_text("\n".join([str(present)] + [str(tmp_path / f"m{i}.tif") for i in range(7)]) + "\n")
    n, first = missing_paths(targets.read_text().split())
    assert (n, len(first)) == (7, 5)
    with pytest.raises(SystemExit) as exc:
        gfm_hpc.main(["check-targets", str(targets)])
    assert exc.value.code == 1
    assert "7 of 8 preprocessing output(s) missing" in capsys.readouterr().err
    targets.write_text(f"{present}\n")
    gfm_hpc.main(["check-targets", str(targets)])


# ── SFINCS rerun ──────────────────────────────────────────────────────────────


def _rerun_site(tmp_path: Path) -> tuple[Path, Path]:
    """A finished calibration: tiles 1-3 with markers, rasters and SFINCS model; tile 9 listed, absent."""
    cfg = fx.make_fixture(tmp_path)
    base = fx.add_sfincs_calibration(tmp_path)
    (base / "tile_ids.txt").write_text("1\n2\n3\n9\n")
    for t in ("1", "2", "3"):
        out = base / t / "outputs"
        out.mkdir(parents=True, exist_ok=True)
        for f in ("calibration_run.done", "calibration_run.failed", "calibration_run.step", "model_runs.json",
                  "calibration_result.json", "eikonal_solver_diagnostics.json",
                  "bathtub_waterdepth_RP100_SLR_0.tif", "eikonal_waterdepth_RP100_SLR_0_f0.25.tif"):
            (out / f).write_text("x")
        (base / t / "sfincs_model").mkdir(exist_ok=True)
        (base / t / "sfincs_model" / "sfincs.inp").write_text("x")
        (out / "stamps").mkdir(exist_ok=True)
        for step in ("build", "models", "sfincs_run", "downscale", "result"):
            (out / "stamps" / f"{step}.json").write_text("{}")
    hpc_view = yaml.safe_load(yaml.safe_dump(hpc_common_load(cfg)))
    hpc_view["paths"]["root"] = (tmp_path / "root").as_posix()
    (base / "resolved_config.yml").write_text(yaml.safe_dump(hpc_view))
    jobs = base / "_jobs" / "tiles"
    jobs.mkdir(parents=True)
    for stale in ("final_007.sbatch", "tiles_007.txt"):
        (jobs / stale).write_text("old")
    return cfg, base


def hpc_common_load(cfg: Path) -> dict:
    from config_utils import load_hpc_config

    return load_hpc_config(cfg)


def _rerun_args(cfg: Path, base: Path, **kw) -> Namespace:
    parser = gfm_hpc.build_parser()
    argv = ["sfincs", "rerun", "--config", str(cfg), "--base-dir-name", base.name, "--n-jobs", "2"]
    for k, v in kw.items():
        argv += [f"--{k.replace('_', '-')}"] + ([] if v is True else [str(v)])
    return parser.parse_args(argv)


@pytest.fixture
def submitted(monkeypatch):
    calls = []
    monkeypatch.setattr(hpc_common, "submit_script", calls.append)
    return calls


def test_rerun_models_keeps_runs_and_clears_stale_job_files(tmp_path, submitted) -> None:
    cfg, base = _rerun_site(tmp_path)
    submit = sfincs.run("rerun", _rerun_args(cfg, base, part="models", submit=True))
    out = base / "1" / "outputs"
    assert not any((out / m).exists() for m in sfincs.TILE_MARKERS)
    assert (out / "model_runs.json").exists() and (out / "bathtub_waterdepth_RP100_SLR_0.tif").exists()
    assert (base / "1" / "sfincs_model" / "sfincs.inp").exists()
    jobs = base / "_jobs" / "tiles"
    assert not (jobs / "final_007.sbatch").exists() and not (jobs / "tiles_007.txt").exists()
    assert submitted == [submit]
    names = list(fx.jobs(jobs / "submit_all.sh"))
    assert names == ["cal_final_000", "cal_final_001", "cal_post_sweep"]


def test_rerun_models_reset_runs(tmp_path, submitted) -> None:
    cfg, base = _rerun_site(tmp_path)
    sfincs.run("rerun", _rerun_args(cfg, base, part="models", reset_runs=True, no_post=True))
    out = base / "2" / "outputs"
    assert sorted(p.name for p in out.iterdir()) == ["stamps"]
    assert submitted == []  # no --submit
    assert list(fx.jobs(base / "_jobs" / "tiles" / "submit_all.sh")) == ["cal_final_000", "cal_final_001"]


def _sweep_results(cfg: Path, base: Path) -> Path:
    """Give the site's tiles eikonal and bathtub runs, and the base dir tables and figures."""
    import json

    for t in ("1", "2", "3"):
        out = base / t / "outputs"
        (out / "eikonal_landcover_fsf0.25_waterdepth_RP100_SLR_0.tif").write_text("x")
        (out / "model_runs.json").write_text(json.dumps({
            "bathtub": {"variant": "bathtub"}, "eikonal_landcover_fsf0.25": {"variant": "eikonal_landcover"}}))
    (base / "_analysis").mkdir(exist_ok=True)
    (base / "_analysis" / "variant_runs_per_tile.csv").write_text("previous")
    figures = sfincs.read_figures_root(cfg) / "sfincs_runs" / base.name
    figures.mkdir(parents=True)
    (figures / "runtime_vs_csi.png").write_text("x")
    return figures


def test_rerun_eikonal_archives_the_results_then_resets_only_the_eikonal_runs(tmp_path, submitted) -> None:
    import json

    cfg, base = _rerun_site(tmp_path)
    figures = _sweep_results(cfg, base)
    sfincs.run("rerun", _rerun_args(cfg, base, part="eikonal", archive="previous", no_post=True))
    kept = base / "_archive" / "previous"
    assert (kept / "variant_runs_per_tile.csv").read_text() == "previous"
    assert (kept / "tile_ids.txt").exists() and (base / "_analysis" / "variant_runs_per_tile.csv").exists()
    assert not figures.exists()
    assert (figures.parent / f"{base.name}_previous" / "runtime_vs_csi.png").exists()
    out = base / "1" / "outputs"
    assert (out / "bathtub_waterdepth_RP100_SLR_0.tif").exists()
    assert not (out / "eikonal_landcover_fsf0.25_waterdepth_RP100_SLR_0.tif").exists()
    assert not (out / "calibration_result.json").exists()
    assert json.loads((out / "model_runs.json").read_text()) == {"bathtub": {"variant": "bathtub"}}
    with pytest.raises(SystemExit, match="archive target"):
        sfincs.run("rerun", _rerun_args(cfg, base, part="eikonal", archive="previous", no_post=True))


def test_rerun_eikonal_dry_run_touches_nothing(tmp_path, submitted, capsys) -> None:
    cfg, base = _rerun_site(tmp_path)
    figures = _sweep_results(cfg, base)
    sfincs.run("rerun", _rerun_args(cfg, base, part="eikonal", archive="previous", dry_run=True))
    assert "would reset 3 tile(s), 3 model raster(s)" in capsys.readouterr().out
    assert figures.exists() and not (base / "_archive" / "previous").exists()
    assert (base / "1" / "outputs" / "eikonal_landcover_fsf0.25_waterdepth_RP100_SLR_0.tif").exists()


def test_lane_count_gives_each_tile_the_most_lanes_its_memory_allows() -> None:
    assert sfincs._memory_bytes("30G") == 30 * 2 ** 30
    assert sfincs._memory_bytes("30000M") == sfincs._memory_bytes("30000") == 30000 * 2 ** 20
    gib30 = 30 * 2 ** 30
    assert sfincs.lane_count(40_000_000, 4, gib30, 4) == 4
    assert sfincs.lane_count(66_000_000, 4, gib30, 4) == 2
    assert sfincs.lane_count(150_000_000, 4, gib30, 4) == 1
    assert sfincs.lane_count(40_000_000, 4, gib30, 2) == 2
    assert sfincs.lane_count(None, 4, gib30, 4) == 1


def test_rerun_with_lanes_runs_small_tiles_side_by_side(tmp_path, submitted, monkeypatch) -> None:
    cfg, base = _rerun_site(tmp_path)
    _sweep_results(cfg, base)
    cells = {"1": 40_000_000, "2": 66_000_000, "3": 20_000_000}
    monkeypatch.setattr(sfincs, "subgrid_cells", lambda tile_dir: cells.get(tile_dir.name))
    import hpc_common as hc

    profile = hc.resolve_profile
    monkeypatch.setattr(hc, "resolve_profile",
                        lambda hpc, name, *a: {**profile(hpc, name, *a), "cpus_per_task": 4, "mem": "30G"})
    sfincs.run("rerun", _rerun_args(cfg, base, part="eikonal", no_post=True, n_jobs=1, max_lanes=4))
    jobs = base / "_jobs" / "tiles"
    body = (jobs / "final_000.sbatch").read_text()
    assert "GFM_CPUS=1 GFM_MEM_MB=7680 SFINCS_THREADS=1" in body and "GFM_CPUS=2 GFM_MEM_MB=15360" in body
    assert body.count("wait") == 2 and body.index("GFM_CPUS=1") < body.index("GFM_CPUS=2")
    lanes = sorted(p.name for p in jobs.glob("tiles_000_x*.txt"))
    # tile 9 has no subgrid yet: alone, after the others
    assert lanes == ["tiles_000_x1_0.txt", "tiles_000_x2_0.txt", "tiles_000_x4_0.txt", "tiles_000_x4_1.txt"]
    assert (jobs / "tiles_000_x2_0.txt").read_text().split() == ["2"]


def test_subgrid_estimate_before_the_build_runs_small_tiles_side_by_side(tmp_path, submitted) -> None:
    import geopandas as gpd
    from shapely.geometry import box

    cfg = fx.make_fixture(tmp_path)
    base = fx.add_sfincs_calibration(tmp_path)
    # Tiles 1 and 2 ~0.1 x 0.1 deg (~0.1 Mcells at 30 m), tile 3 10 x 10 deg (~1 Gcells): none built yet.
    gpd.GeoDataFrame({"tile_id": [1, 2, 3]},
                     geometry=[box(0, 50, 0.1, 50.1), box(1, 50, 1.1, 50.1), box(2, 40, 12, 50)],
                     crs="EPSG:4326").to_file(base / "_analysis" / "tile_selection.gpkg", layer="tiles")
    cells = sfincs.estimated_subgrid_cells(base)
    assert sorted(cells) == ["1", "2", "3"]
    area = gpd.GeoSeries([box(0, 50, 0.1, 50.1)], crs="EPSG:4326").to_crs("EPSG:6933").area.iloc[0]
    assert 0 <= cells["1"] - area / 900.0 * sfincs.GRID_OVERHANG < 1  # 30 m cells, rounded up
    args = Namespace(config=str(cfg), base_dir_name=base.name, n_jobs=1, time_margin=1.5, post=False,
                     submit=False, profile_set=[], uniform_rates_m_per_km=None,
                     friction_scale_factors=None)
    sfincs.cmd_run(args)  # --max-lanes: the job's 4 cores
    jobs = base / "_jobs" / "tiles"
    assert sorted(p.name for p in jobs.glob("tiles_000*.txt")) == [
        "tiles_000_x1_0.txt", "tiles_000_x4_0.txt", "tiles_000_x4_1.txt"]
    body = (jobs / "final_000.sbatch").read_text()
    assert "GFM_CPUS=1 GFM_MEM_MB=7680 SFINCS_THREADS=1" in body
    # --time: the tiles' costs (1 and 2 in 4 lanes, 3 alone on the job's 4 cores) x the 1.5 margin.
    solves = sfincs.solves_per_family(sfincs.SweepGrid())
    minutes = sum(sfincs.tile_cost(cells[t] / 1e6, lanes, 4, solves, sfincs.TileWork())
                  for t, lanes in (("1", 4), ("2", 4), ("3", 1)))
    hours = math.ceil(minutes * 1.5 / 60)
    assert f"--time={hours // 24}-{hours % 24:02d}:00:00" in body


def test_tile_cost_spreads_serial_steps_over_lanes_and_core_minutes_over_cores() -> None:
    solves = {"bathtub": 2, "straight_line": 20, "eikonal": 40}
    serial = (sfincs.BUILD_MIN_PER_MCELL + sfincs.SCORE_MIN_PER_MCELL) * 10.0
    core = (sfincs.SFINCS_CORE_MIN_PER_MCELL + sum(sfincs.SOLVE_CORE_MIN_PER_MCELL[f] * n
                                                    for f, n in solves.items())) * 10.0
    assert sfincs.tile_cost(10.0, 1, 4, solves, sfincs.TileWork()) == pytest.approx(serial + core / 4)
    assert sfincs.tile_cost(10.0, 4, 4, solves, sfincs.TileWork()) == pytest.approx(serial / 4 + core / 4)
    eikonal_rerun = sfincs.TileWork(build=False, sfincs=False, families=("eikonal",))
    assert sfincs.tile_cost(10.0, 1, 4, solves, eikonal_rerun) == pytest.approx(
        sfincs.SCORE_MIN_PER_MCELL * 10.0 + sfincs.SOLVE_CORE_MIN_PER_MCELL["eikonal"] * 40 * 10.0 / 4)


def test_tile_cost_reproduces_the_fitted_runs_median_tile() -> None:
    # The fit's run: 36 subgrid Mcells median, 8 uniform rates and 10 friction scale factors, one tile
    # at a time on 4 cores; a tile took 36 min (median) in its step timestamps.
    grid = sfincs.SweepGrid(uniform_rates_m_per_km=tuple(0.05 * i for i in range(1, 9)),
                            friction_scale_factors=tuple(0.05 * i for i in range(2, 12)))
    minutes = sfincs.tile_cost(36.0, 1, 4, sfincs.solves_per_family(grid), sfincs.TileWork())
    assert 33.0 < minutes < 42.0


def test_solves_per_family_counts_the_calibration_runs_own_solves() -> None:
    from collections import Counter

    from flood_variants import base_variant
    from run_calibration_models import calibration_runs

    grid = sfincs.SweepGrid(uniform_rates_m_per_km=(0.1, 0.2, 0.3), friction_scale_factors=(0.2, 0.4))
    solves = {(base_variant(v), p) for v, p in calibration_runs(grid)}
    family = {"bathtub": "bathtub", "bathtub_connected": "bathtub", "straight_line": "straight_line",
              "eikonal_uniform": "eikonal", "eikonal_landcover": "eikonal"}
    assert Counter(family[v] for v, _ in solves) == sfincs.solves_per_family(grid)


def test_rerun_records_the_sweep_grid_and_sweep_changes_only_it(tmp_path, submitted) -> None:
    cfg, base = _rerun_site(tmp_path)
    sfincs.run("rerun", _rerun_args(cfg, base, part="models", no_post=True, friction_scale_factors="0.3"))
    resolved = yaml.safe_load((base / "resolved_config.yml").read_text())
    assert resolved["calibration_sweep"]["friction_scale_factors"] == [0.3]
    assert len(resolved["calibration_sweep"]["uniform_rates_m_per_km"]) == 20
    argv = ["sfincs", "sweep", "--config", str(cfg), "--base-dir-name", base.name,
            "--uniform-rates-m-per-km", "0.1", "0.05"]
    assert sfincs.run("sweep", gfm_hpc.build_parser().parse_args(argv)) is None
    after = yaml.safe_load((base / "resolved_config.yml").read_text())
    assert after.pop("calibration_sweep") == {"uniform_rates_m_per_km": [0.05, 0.1], "friction_scale_factors": [0.3]}
    resolved.pop("calibration_sweep")
    assert after == resolved


def test_rerun_takes_the_current_solver_settings(tmp_path, submitted) -> None:
    cfg, base = _rerun_site(tmp_path)
    stale = yaml.safe_load((base / "resolved_config.yml").read_text())
    stale["simulation"]["flooding"]["waterlevel_epsilon_m"] = 1.0
    (base / "resolved_config.yml").write_text(yaml.safe_dump(stale))
    sfincs.run("rerun", _rerun_args(cfg, base, part="models", no_post=True))
    resolved = yaml.safe_load((base / "resolved_config.yml").read_text())
    assert resolved["simulation"]["flooding"] == hpc_common_load(cfg)["simulation"]["flooding"]


def test_rerun_sfincs_part(tmp_path, submitted) -> None:
    cfg, base = _rerun_site(tmp_path)
    sfincs.run("rerun", _rerun_args(cfg, base, part="sfincs"))
    stamps = base / "3" / "outputs" / "stamps"
    assert sorted(p.stem for p in stamps.iterdir()) == ["models"]  # build, SFINCS run, downscale, scores redone
    assert (base / "3" / "sfincs_model" / "sfincs.inp").exists()
    assert not (base / "3" / "outputs" / "calibration_run.done").exists()
    assert (base / "3" / "outputs" / "model_runs.json").exists()
    assert not (base / "_jobs" / "tiles" / "final_007.sbatch").exists()


def test_rerun_sfincs_part_with_reset_runs_redoes_the_model_runs_too(tmp_path, submitted) -> None:
    cfg, base = _rerun_site(tmp_path)
    sfincs.run("rerun", _rerun_args(cfg, base, part="sfincs", reset_runs=True, no_post=True))
    assert not (base / "3" / "outputs" / "stamps" / "build.json").exists()
    assert sorted(p.name for p in (base / "2" / "outputs").iterdir()) == ["stamps"]


def test_run_starts_a_calibration_on_every_hop0_tile(tmp_path, submitted) -> None:
    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import box

    cfg = fx.make_fixture(tmp_path)
    grid_path = tmp_path / "root" / fx.TILE_GRID
    tiles = gpd.read_file(grid_path)
    across = gpd.GeoDataFrame({"tile_id": [6], "hop_distance": [0]}, geometry=[box(179.5, 0.0, 180.5, 1.0)],
                              crs="EPSG:4326")
    pd.concat([tiles, across], ignore_index=True).to_file(grid_path, driver="GPKG")
    argv = ["sfincs", "run", "--config", str(cfg), "--base-dir-name", "cal", "--n-jobs", "2"]
    parse = gfm_hpc.build_parser().parse_args
    sfincs.run("run", parse([*argv, "--friction-scale-factors", "0.3"]))
    base = sfincs.read_root(cfg) / "cal"
    assert (base / "tile_ids.txt").read_text().split() == ["1", "2", "3"]  # hop 0, not across the antimeridian
    assert sorted(gpd.read_file(base / "_analysis" / "tile_selection.gpkg")["tile_id"]) == [1, 2, 3]
    centres = pd.read_csv(base / "_analysis" / "tile_selection_metadata.csv").set_index("tile_id")
    assert centres.loc[1, "lon"] == pytest.approx(0.5) and centres.loc[2, "lat"] == pytest.approx(1.5)
    figure = sfincs.read_figures_root(cfg) / "sfincs_runs" / "cal" / "tile_selection_map.png"
    assert figure.exists() and figure.with_suffix(".txt").exists()
    sweep = yaml.safe_load((base / "resolved_config.yml").read_text())["calibration_sweep"]
    assert sweep["friction_scale_factors"] == [0.3] and len(sweep["uniform_rates_m_per_km"]) == 20
    assert len(list((base / "_jobs" / "tiles").glob("final_*.sbatch"))) == 2
    with pytest.raises(SystemExit, match="sweep"):
        sfincs.run("run", parse([*argv, "--friction-scale-factors", "0.4"]))
    sfincs.run("run", parse(argv))  # writes the unfinished tiles' jobs again
    assert (base / "tile_ids.txt").read_text().split() == ["1", "2", "3"]


def test_sfincs_run_says_nothing_to_do_once_every_tile_is_done(tmp_path, submitted, capsys) -> None:
    # full_rerun.yml's sfincs_resume submits the post jobs alone on this message.
    cfg = fx.make_fixture(tmp_path)
    base = fx.add_sfincs_calibration(tmp_path)
    for t in ("1", "2", "3"):
        (base / t / "outputs").mkdir(parents=True, exist_ok=True)
        (base / t / "outputs" / sfincs.DONE_MARKER).write_text("x")
    args = gfm_hpc.build_parser().parse_args(["sfincs", "run", "--config", str(cfg), "--base-dir-name", base.name,
                                              "--submit"])
    assert sfincs.run("run", args) is None and submitted == []
    assert "Nothing to do" in capsys.readouterr().out


def test_rerun_dry_run_and_guards(tmp_path, submitted, capsys) -> None:
    cfg, base = _rerun_site(tmp_path)
    assert sfincs.run("rerun", _rerun_args(cfg, base, part="models", reset_runs=True, dry_run=True)) is None
    assert "would reset 3 tile(s), 6 model raster(s) (1 listed without" in capsys.readouterr().out
    assert (base / "1" / "outputs" / "calibration_run.done").exists()
    assert (base / "_jobs" / "tiles" / "final_007.sbatch").exists()
    (base / "tile_ids.txt").unlink()
    with pytest.raises(SystemExit, match="tile_ids.txt"):
        sfincs.run("rerun", _rerun_args(cfg, base, part="models"))
    assert submitted == []


# ── validate and the plan ─────────────────────────────────────────────────────


def test_validate_runs_groups_with_config_placeholders(tmp_path, monkeypatch) -> None:
    cfg = fx.make_fixture(tmp_path)
    with open(cfg.parent / "config_local.yml", "a", encoding="utf-8") as f:
        yaml.safe_dump({"validation": {"runs": {
            "a": [["validation/x.py", "--config", "{config}", "--out", "{root}/v"]],
            "b": [["validation/y.py", "--global-config", "{config:other}", "--return-period", "RP100"]]}}}, f)
    monkeypatch.setattr(gfm_hpc, "scenario_config", lambda name, variant=None: tmp_path / f"{name}.yml")
    monkeypatch.setattr(gfm_hpc, "hpc_view", lambda path: f"/view/{Path(path).name}")
    ran = []
    monkeypatch.setattr(gfm_hpc, "_python", lambda *a: ran.append([str(x) for x in a]))
    gfm_hpc.main(["validate", "--config", str(cfg)])
    assert ran == [["validation/x.py", "--config", "/view/config.yml", "--out", f"{fx.LINUX_ROOT}/v"],
                   ["validation/y.py", "--global-config", "/view/other.yml", "--return-period", "RP100"]]
    ran.clear()
    gfm_hpc.main(["validate", "--config", str(cfg), "--only", "b"])
    assert [r[0] for r in ran] == ["validation/y.py"]
    with pytest.raises(SystemExit, match="no group"):
        gfm_hpc.main(["validate", "--config", str(cfg), "--only", "c"])


def test_validate_submit_writes_a_validation_job(tmp_path, submitted) -> None:
    cfg = fx.make_fixture(tmp_path)
    gfm_hpc.main(["validate", "--config", str(cfg), "--only", "scores", "--submit"])
    jobs = fx.jobs(fx.local_path(submitted[0], tmp_path))
    job = jobs["validate_config_scores"]
    assert (job["partition"], job["time"]) == ("4vcpu", "2-00:00:00")
    script = fx.local_path(job["script"], tmp_path)
    fx.assert_common_job_shape(script)
    view = tmp_path / "state" / "configs" / "config.yml"  # the node reads the HPC view, complete in itself
    assert view.exists()
    assert f"hpc/gfm_hpc.py validate --only scores --config {shlex.quote(str(view))}" in script.read_text()


def test_full_rerun_plan_keeps_its_step_ids() -> None:
    # A running controller's steps.json is keyed by these ids.
    plan = harness.load_plan(fx.REPO / "hpc" / "plans" / "full_rerun.yml")
    steps = {s["id"]: s for s in plan["steps"]}
    assert list(steps) == [
        "check_proj", "tile_grid", "product", "materialize", "production_preprocess", "check_production_inputs",
        "review_rp_test", "reset_sfincs", "sfincs_sweep"]
    assert steps["product"]["after"] == ["check_proj"]
    assert steps["production_preprocess"]["after"] == ["materialize", "tile_grid"]
    assert {s for s in steps if steps[s].get("destructive")} == {"tile_grid", "product", "reset_sfincs"}
    assert {s for s in steps if "resume" in steps[s]} == {"product", "production_preprocess", "sfincs_sweep"}
    assert (steps["product"]["run"], steps["product"]["resume"]) == (
        "gfm_hpc product --submit", "gfm_hpc product --skip-existing --submit")
    assert steps["review_rp_test"]["after"] == ["check_production_inputs"] and "gate" in steps["review_rp_test"]
    assert "review_rp_test" in steps["sfincs_sweep"]["after"]
    harness.load_plan(fx.REPO / "hpc" / "plans" / "smoke.yml")


def test_product_build_dir_leaves_the_current_product_alone(tmp_path, monkeypatch) -> None:
    view = tmp_path / "config.yml"
    current = tmp_path / "product"
    view.write_text(yaml.safe_dump({"boundary_conditions": {"storm_tide_product_dir": str(current),
                                                            "storm_tide_source": "gfm_product"},
                                    "storm_tide_product": {"cache_dir": str(current / "cache")}}))
    monkeypatch.setattr(gfm_hpc, "hpc_view", lambda config: view)
    calls = []
    monkeypatch.setattr(gfm_hpc, "_python", lambda script, *args: calls.append((script, *args)))
    args = gfm_hpc.build_parser().parse_args(["product", "--build-dir", str(tmp_path / "rebuild")])
    gfm_hpc.cmd_product(args)
    (_, *argv), = calls
    assert argv[:2] == ["storm_tide_product", "--skip-existing"] and "boundary_conditions" not in argv
    built = yaml.safe_load(Path(argv[-1]).read_text())
    assert built["boundary_conditions"]["storm_tide_product_dir"] == str(tmp_path / "rebuild")
    assert built["storm_tide_product"]["cache_dir"] == str(current / "cache")
    assert yaml.safe_load(view.read_text())["boundary_conditions"]["storm_tide_product_dir"] == str(current)
    args.build_dir = str(current)
    with pytest.raises(SystemExit, match="current product directory"):
        gfm_hpc.cmd_product(args)


def test_product_skip_existing_resumes_a_build_past_its_deletions_and_recomputes_the_boundaries(
        tmp_path, monkeypatch, capsys) -> None:
    from boundaries import PRODUCT_HYDROGRAPHS_FILENAME, PRODUCT_LEVELS_FILENAME

    product = tmp_path / "product"
    product.mkdir()
    view = tmp_path / "config.yml"
    view.write_text(yaml.safe_dump({"boundary_conditions": {"storm_tide_product_dir": str(product),
                                                            "storm_tide_source": "gfm_product"}}))
    monkeypatch.setattr(gfm_hpc, "hpc_view", lambda config: view)
    calls = []
    monkeypatch.setattr(gfm_hpc, "_python", lambda script, *args: calls.append([script, *args]))
    prep = "preparation/run_preparation.py"
    rebuild = [[prep, "storm_tide_product", "boundary_conditions", "--config", view]]
    resume = [[prep, "storm_tide_product", "--skip-existing", "--config", view],
              [prep, "boundary_conditions", "--config", view]]
    parse = gfm_hpc.build_parser().parse_args
    for present, skip_existing, expected in (
            ([], False, rebuild),  # the first run recomputes every derived file
            ([], True, resume),  # failed past its deletions: keep what it wrote; boundaries in full
            ([PRODUCT_LEVELS_FILENAME], True, resume),  # failed writing the hydrographs file
            ([PRODUCT_LEVELS_FILENAME, PRODUCT_HYDROGRAPHS_FILENAME], True, rebuild),  # nothing of it on disk
            ([PRODUCT_LEVELS_FILENAME, PRODUCT_HYDROGRAPHS_FILENAME], False, rebuild)):
        for p in product.iterdir():
            p.unlink()
        for name in present:
            (product / name).write_bytes(b"")
        calls.clear()
        gfm_hpc.cmd_product(parse(["product", *(["--skip-existing"] if skip_existing else [])]))
        assert calls == expected, (present, skip_existing)
        assert ("nothing to resume" in capsys.readouterr().out) == (skip_existing and expected == rebuild)
    with pytest.raises(SystemExit):
        parse(["product", "--skip-existing", "--build-dir", str(tmp_path / "rebuild")])


def _rfa_view(tmp_path: Path) -> tuple[Path, Path, Path]:
    product, rfa = tmp_path / "product", tmp_path / "rfa"
    rfa.mkdir()
    view = tmp_path / "config.yml"
    view.write_text(yaml.safe_dump({"boundary_conditions": {
        "storm_tide_product_dir": str(product), "storm_tide_source": "coastal_rfa",
        "coastal_rfa": {"product_dir": str(rfa)}}}))
    return view, product, rfa


def test_product_build_dir_with_the_coastal_rfa_source_moves_only_its_directory(tmp_path, monkeypatch) -> None:
    view, product, rfa = _rfa_view(tmp_path)
    monkeypatch.setattr(gfm_hpc, "hpc_view", lambda config: view)
    calls = []
    monkeypatch.setattr(gfm_hpc, "_python", lambda script, *args: calls.append((script, *args)))
    args = gfm_hpc.build_parser().parse_args(["product", "--build-dir", str(tmp_path / "rebuild")])
    gfm_hpc.cmd_product(args)
    (_, *argv), = calls
    bc = yaml.safe_load(Path(argv[-1]).read_text())["boundary_conditions"]
    assert bc["coastal_rfa"]["product_dir"] == str(tmp_path / "rebuild")
    assert bc["storm_tide_product_dir"] == str(product)  # the RFA source reads the gfm product it rebuilds on
    for current in (rfa, product):
        args.build_dir = str(current)
        with pytest.raises(SystemExit, match="current product directory"):
            gfm_hpc.cmd_product(args)


def test_product_skip_existing_with_the_coastal_rfa_source_reruns_only_what_did_not_finish(
        tmp_path, monkeypatch) -> None:
    from boundaries import PRODUCT_HYDROGRAPHS_FILENAME, PRODUCT_LEVELS_FILENAME

    view, _, rfa = _rfa_view(tmp_path)
    monkeypatch.setattr(gfm_hpc, "hpc_view", lambda config: view)
    calls = []
    monkeypatch.setattr(gfm_hpc, "_python", lambda script, *args: calls.append([script, *args]))
    prep = "preparation/run_preparation.py"
    full = [[prep, "storm_tide_product", "boundary_conditions", "--config", view]]
    parse = gfm_hpc.build_parser().parse_args
    for present, skip_existing, expected in (
            ([], False, full),
            ([], True, full),  # its stage keeps no intermediates: run it again
            ([PRODUCT_HYDROGRAPHS_FILENAME], True, full),  # failed before writing the levels, its last file
            ([PRODUCT_LEVELS_FILENAME, PRODUCT_HYDROGRAPHS_FILENAME], True,
             [[prep, "boundary_conditions", "--config", view]]),  # the stage finished, its boundaries did not
            ([PRODUCT_LEVELS_FILENAME, PRODUCT_HYDROGRAPHS_FILENAME], False, full)):
        for p in rfa.iterdir():
            p.unlink()
        for name in present:
            (rfa / name).write_bytes(b"")
        calls.clear()
        gfm_hpc.cmd_product(parse(["product", *(["--skip-existing"] if skip_existing else [])]))
        assert calls == expected, (present, skip_existing)


def test_product_scenario_submits_the_job_on_that_scenarios_config(tmp_path, monkeypatch) -> None:
    scenario = tmp_path / "coastal_rfa_materialized.yml"
    monkeypatch.setattr(gfm_hpc, "scenario_config", lambda name, variant=None: scenario)
    jobs = []
    monkeypatch.setattr(gfm_hpc, "_inline_job", lambda config, name, profile, argv, sets: jobs.append(
        (config, name, argv)) or "submit.sh")
    monkeypatch.setattr(gfm_hpc, "_finish", lambda submit, args: None)
    gfm_hpc.cmd_product(gfm_hpc.build_parser().parse_args(["product", "--scenario", "coastal_rfa", "--submit"]))
    assert jobs == [(scenario, "storm_tide_product", ["product"])]  # the job reads that config's view


def test_product_hydrographs_only_keeps_the_levels_and_the_boundary_conditions(tmp_path, monkeypatch) -> None:
    view = tmp_path / "config.yml"
    monkeypatch.setattr(gfm_hpc, "hpc_view", lambda config: view)
    calls, jobs = [], []
    monkeypatch.setattr(gfm_hpc, "_python", lambda script, *args: calls.append([script, *args]))
    monkeypatch.setattr(gfm_hpc, "_inline_job", lambda config, name, profile, argv, sets: jobs.append(
        (name, profile, argv)) or "submit.sh")
    monkeypatch.setattr(gfm_hpc, "_finish", lambda submit, args: None)
    parse = gfm_hpc.build_parser().parse_args
    gfm_hpc.cmd_product(parse(["product", "--hydrographs-only"]))
    assert calls == [["preparation/run_preparation.py", "storm_tide_product", "--hydrographs-only", "--config", view]]
    gfm_hpc.cmd_product(parse(["product", "--hydrographs-only", "--submit"]))
    assert jobs == [("storm_tide_hydrographs", "product", ["product", "--hydrographs-only"])]
    for other in (["--skip-existing"], ["--build-dir", str(tmp_path / "rebuild")]):
        with pytest.raises(SystemExit):
            parse(["product", "--hydrographs-only", *other])


def test_storm_tide_hydrographs_plan_runs_one_destructive_hydrograph_rebuild() -> None:
    plan = harness.load_plan(fx.REPO / "hpc" / "plans" / "storm_tide_hydrographs.yml")
    step, = plan["steps"]
    assert step["id"] == "hydrographs" and step.get("destructive") and not step.get("after")
    assert step["run"] == step["resume"] == "gfm_hpc product --hydrographs-only --submit"


def test_hydrographs_rp_test_sweep_plan_rearms_the_test_and_releases_only_the_sweep() -> None:
    import re
    plans = fx.REPO / "hpc" / "plans"
    chain = harness.load_plan(plans / "hydrographs_rp_test_sweep.yml")
    assert chain["max_cores"] == 0
    assert [(s["id"], s.get("after", [])) for s in chain["steps"]] == [
        ("hydrographs", []), ("rp_test", ["hydrographs"]), ("sfincs_sweep", ["rp_test"])]
    calls = {(s["id"], c): re.findall(r"^\s*(harness \w[\w-]*|rearm) (?:--plan )?(\S+)(.*)$", s[c], re.M)
             for s in chain["steps"] for c in ("run", "resume")}
    steps_of = {}
    for found in calls.values():
        for _, plan_path, _ in found:
            plan = harness.load_plan(fx.REPO / plan_path)
            steps_of[plan_path] = {s["id"]: s for s in plan["steps"]}
    named = [(p, sid) for found in calls.values() for verb, p, rest in found
             for sid in (rest.split() if verb == "rearm" else
                         [rest.split()[0]] if verb == "harness mark-done" else re.findall(r"--only (\S+)", rest))]
    assert named and all(sid in steps_of[p] for p, sid in named), named
    rp = "hpc/plans/rp_test.yml"
    assert ("rearm", rp, " reset_rp_test rp_test") in calls["rp_test", "run"]
    assert steps_of[rp]["reset_rp_test"].get("destructive") and "reset_rp_test" in steps_of[rp]["rp_test"]["after"]
    full = "hpc/plans/full_rerun.yml"
    assert "gate" in steps_of[full]["review_rp_test"] and "review_rp_test" in steps_of[full]["sfincs_sweep"]["after"]
    for (sid, c), found in calls.items():
        assert found and found[-1][0] == "harness run", (sid, c)
        # full_rerun's pending destructive steps (tile_grid) must never start from here.
        assert all("--allow-destructive" not in rest for _, p, rest in found if p == full), (sid, c)
        # A resume continues its plan: re-arming or releasing again would redo a reset.
        assert c == "run" or all(v == "harness run" for v, _, _ in found), (sid, c)
    assert calls["sfincs_sweep", "run"][-1] == ("harness run", full, " --only sfincs_sweep")


def test_product_job_carries_skip_existing(tmp_path, submitted, monkeypatch) -> None:
    cfg = fx.make_fixture(tmp_path)
    monkeypatch.setattr(gfm_hpc, "CONFIG_DIR", cfg.parent)
    view = tmp_path / "state" / "configs" / "config.yml"  # the node reads the HPC view, complete in itself
    for flags in ([], ["--skip-existing"]):
        submitted.clear()
        gfm_hpc.main(["product", *flags, "--submit"])
        job = fx.jobs(fx.local_path(submitted[0], tmp_path))["storm_tide_product"]
        script = fx.local_path(job["script"], tmp_path)
        fx.assert_common_job_shape(script)
        command = " ".join(["hpc/gfm_hpc.py product", *flags, "--config", shlex.quote(str(view))])
        assert command in script.read_text(), flags


def test_local_validation_plan_covers_every_case_and_group() -> None:
    plan = harness.load_plan(fx.REPO / "hpc" / "plans" / "local_validation.yml")
    steps = {s["id"]: s for s in plan["steps"]}
    assert {s for s in steps if steps[s].get("destructive")} == {"reset_production", "reset_local"}
    text = (fx.REPO / "hpc" / "plans" / "local_validation.yml").read_text()
    for name, groups in (("england_local_input", {"scores", "agreement_map", "exposure_table"}),
                         ("england_global_input", {"scores"}), ("wales_local_input", {"scores"})):
        assert name in text
        cfg = yaml.safe_load((fx.REPO / "snakemake_workflow" / "config" / f"{name}.yml").read_text())
        assert set(cfg["validation"]["runs"]) == groups
    # Wales global reuses England's production tiles, in the base run and per variant.
    assert "run_england_global" in steps["run_wales_global"]["after"]
    assert "variants_england_global" in steps["variants_wales_global"]["after"]
    # Nothing is cleared before the production run is complete, and its factors reach every fine tiling first.
    assert all("check_production" in steps[s]["after"] for s in ("reset_production", "reset_local"))
    assert all("tile_parameters" in steps[f"variants_{c}_local"]["after"] for c in ("england", "wales"))


def test_sf_bay_plan_scores_the_whole_bay_and_maps_the_global_to_local_change() -> None:
    plan = (fx.REPO / "hpc" / "plans" / "local_wales_sf_bay.yml").read_text()
    cfg = yaml.safe_load((fx.REPO / "snakemake_workflow" / "config" / "sf_bay_local_cosmos.yml").read_text())
    assert set(cfg["validation"]["runs"]) == {"scores", "global_comparison"}
    for cmd in (c for group in cfg["validation"]["runs"].values() for c in group):
        assert "--bbox" not in cmd and cmd[0].split("/")[-1] in plan
    assert "alameda" not in plan.lower()


def test_local_validation_figures_go_to_the_local_validation_figures_folder() -> None:
    for name in ("england_local_input", "england_global_input", "wales_local_input", "sf_bay_local_cosmos"):
        cfg = yaml.safe_load((fx.REPO / "snakemake_workflow" / "config" / f"{name}.yml").read_text())
        for cmd in (c for group in cfg["validation"]["runs"].values() for c in group):
            for flag in ("--out", "--figure", "--figures-dir"):
                if flag in cmd and not cmd[cmd.index(flag) + 1].endswith(".csv"):
                    assert cmd[cmd.index(flag) + 1].startswith("{figures_root}/local_validation{variant}"), (name, cmd)


def test_case_studies_plan_runs_each_case_study_behind_its_gate() -> None:
    import re

    path = fx.REPO / "hpc" / "plans" / "case_studies_rerun.yml"
    steps = {s["id"]: s for s in harness.load_plan(path)["steps"]}
    assert [s for s in steps if "gate" in steps[s]] == ["deltas", "bangkok"]
    assert {s for s in steps if steps[s].get("destructive")} == {"deltas_boundary_conditions"}

    def gate_of(sid: str) -> str:
        while "gate" not in steps[sid]:
            sid = steps[sid]["after"][0]
        return sid

    for gate, prefix in (("deltas", "deltas_"), ("bangkok", "bangkok_")):
        assert {gate_of(s) for s in steps if s.startswith(prefix) and "gate" not in steps[s]} == {gate}
    for case in ("deltas", "bangkok"):
        chain = [f"{case}_{step}" for step in ("materialize", "subset", "tile_parameters", "run", "check", "analysis")]
        assert all(a in steps[b]["after"] for a, b in zip(chain, chain[1:]))
    scripts = re.findall(r"(?:analysis|case_studies/\w+|preparation|snakemake_workflow/scripts)/\w+\.py",
                         path.read_text())
    assert {"case_studies/global_deltas/compute_delta_flood_extent.py",
            "case_studies/bangkok/plot_bangkok_case_flood_map.py"} <= set(scripts)
    assert all((fx.REPO / s).exists() for s in scripts)
    # Every run, check and analysis is of production's flood model; only the tile inputs are the base scenario's.
    for sid in steps:
        for line in "\n".join(steps[sid].get(c, "") for c in ("run", "resume")).splitlines():
            if re.search(r"gfm_hpc (run|check-run)|compute_delta_flood_extent", line):
                assert "--variant $RUN" in line, (sid, line)


def test_every_progress_monitor_path_exists() -> None:
    assert all((fx.REPO / script).is_file() for script in gfm_hpc.PROGRESS.values())


def test_preprocess_monitor_counts_one_boundaries_file_per_tile(tmp_path) -> None:
    sys.path.insert(0, str(fx.REPO / "hpc" / "monitor"))
    import check_preprocess_progress as monitor

    for tid in (1, 2):
        (tmp_path / str(tid) / "inputs").mkdir(parents=True)
        (tmp_path / str(tid) / "inputs" / "dem.tif").write_bytes(b"x")
    (tmp_path / "1" / "inputs" / "boundaries.gpkg").write_bytes(b"x")
    report = monitor._count_progress(tmp_path, [1, 2, 3])
    assert report["n_tiles"] == 3 and report["counts"]["dem.tif"] == 2 and report["counts"]["boundaries.gpkg"] == 1


def test_simulation_monitor_counts_first_solves_and_finals_per_hop(tmp_path) -> None:
    sys.path.insert(0, str(fx.REPO / "hpc" / "monitor"))
    import check_simulation_progress as monitor

    fx.make_fixture(tmp_path)
    fx.add_sim_results(tmp_path)  # both stages: tiles 1 and 4 every event, tile 2 its two SLR_0 events
    fx.add_tile_outputs(tmp_path, 3, 0, ["SLR_0"], stages=("solve",))  # first solves, not yet updated
    mo = tmp_path / "root" / fx.RUN_ROOT / "model_outputs"
    (mo / "1" / "results" / "stray.tif").write_bytes(b"x")
    (mo / "oom_tiles").mkdir()
    (mo / "oom_tiles" / "5.txt").write_text("MemoryError")
    files = {f"{prefix}{slr}.tif" for prefix in ("waterdepth_RP100_", "static_waterdepth_") for slr in ("SLR_0", "SLR_500")}
    report = monitor._count_progress(mo, {0: [1, 2, 3], 1: [4, 5]}, files)
    assert report[0] == {"n_tiles": 3, "n_tiles_complete": 1, "n_solves": 8, "n_finals": 6, "n_expected": 12, "n_oom": 0}
    assert report[1] == {"n_tiles": 2, "n_tiles_complete": 1, "n_solves": 4, "n_finals": 4, "n_expected": 8, "n_oom": 1}


def _tile_lists(base: Path, lists: dict[str, str], markers: list[tuple[str, str, str]]) -> list[Path]:
    # lists: file name -> tile ids; markers: (tile dir under base, marker, text) for run_final_tile.sh's markers.
    jobs = base / sfincs.JOBS_DIR
    jobs.mkdir(parents=True)
    for name, tiles in lists.items():
        (jobs / name).write_text(tiles)
    for tile_dir, marker, text in markers:
        (base / tile_dir / "outputs").mkdir(parents=True, exist_ok=True)
        (base / tile_dir / "outputs" / f"calibration_run.{marker}").write_text(text)
    return sorted(jobs.glob("tiles_*.txt"))


def test_sfincs_monitor_counts_a_return_period_tests_runs_per_job_and_scenario(tmp_path) -> None:
    import check_calibration_progress as monitor

    lists = _tile_lists(tmp_path, {"tiles_000_RP10.txt": "1\n2\n", "tiles_000_RP100.txt": "1\n",
                                   "tiles_001_RP10.txt": "3\n", "tiles_001_RP100_SLR_1000.txt": "3\n"},
                        [("RP10/1", "done", ""), ("RP10/2", "step", "run_sfincs\n"),
                         ("RP100/1", "failed", "first\nlast\n"), ("RP100_SLR_1000/3", "done", "")])
    report = monitor._count_progress(tmp_path, lists)
    assert report["rows"] == {"final_000": {"done": 1, "failed": 1, "running": 1, "stopped": 0, "pending": 0},
                              "final_001": {"done": 1, "failed": 0, "running": 0, "stopped": 0, "pending": 1}}
    assert report["scenarios"] == {"RP10": {"done": 1, "failed": 0, "running": 1, "stopped": 0, "pending": 1},
                                   "RP100": {"done": 0, "failed": 1, "running": 0, "stopped": 0, "pending": 0},
                                   "RP100_SLR_1000": {"done": 1, "failed": 0, "running": 0, "stopped": 0,
                                                      "pending": 0}}
    assert list(report["scenarios"]) == ["RP10", "RP100", "RP100_SLR_1000"]
    assert report["current"] == {"final_000": "RP10 2: run_sfincs"} and report["failed"] == [("RP100 1", "last")]


def test_sfincs_monitor_keeps_one_row_per_calibration_tile_list_with_tiles_in_the_base_dir(tmp_path) -> None:
    import check_calibration_progress as monitor

    lists = _tile_lists(tmp_path, {"tiles_000.txt": "1\n2\n", "tiles_001_x4_0.txt": "3\n"}, [("1", "done", "")])
    report = monitor._count_progress(tmp_path, lists)
    assert report["rows"] == {"final_000": {"done": 1, "failed": 0, "running": 0, "stopped": 0, "pending": 1},
                              "final_001_x4_0": {"done": 0, "failed": 0, "running": 0, "stopped": 0, "pending": 1}}
    assert report["scenarios"] == {}


def test_sfincs_monitor_shows_a_tile_whose_job_ended_mid_step_as_stopped(tmp_path) -> None:
    import check_calibration_progress as monitor

    lists = _tile_lists(tmp_path, {"tiles_000.txt": "1\n2\n3\n"},
                        [("1", "step", "run_sfincs job 500\n"), ("2", "step", "downscale job 501\n"),
                         ("3", "step", "run_sfincs\n")])  # a marker without its job: never shown as stopped
    report = monitor._count_progress(tmp_path, lists, live_jobs={"501"})
    assert report["rows"] == {"final_000": {"done": 0, "failed": 0, "running": 2, "stopped": 1, "pending": 0}}
    assert report["failed"] == [("1", "run_sfincs job 500 (job ended mid-step)")]
    assert monitor._count_progress(tmp_path, lists)["rows"]["final_000"]["stopped"] == 0  # no squeue: unknown


def test_failure_report_reads_every_wave_jobs_failed_items_with_their_stage(tmp_path, capsys, monkeypatch) -> None:
    import csv

    import collect_hpc_failures as failures
    from eikonal_runner import NO_UPSTREAM_FLOODING_REASON

    cfg = fx.make_fixture(tmp_path)
    run_root = tmp_path / "root" / fx.RUN_ROOT
    logs, skipped = run_root / "hpc_jobs" / "logs", run_root / "model_outputs" / "skipped_tiles"
    logs.mkdir(parents=True)
    skipped.mkdir(parents=True)
    (logs / "wave0_batch_001_update_failures.txt").write_text("3 RP100 SLR_0 update\n")
    (logs / "resume_wave2_batch_000_failures.txt").write_text("6 static SLR_500 solve\n")
    (skipped / "4_RP100_SLR_0.txt").write_text(NO_UPSTREAM_FLOODING_REASON)
    out = tmp_path / "report.csv"
    monkeypatch.setattr(sys, "argv", ["collect_hpc_failures.py", "--config", str(cfg), "--out", str(out)])
    failures.main()
    rows = {(r["category"], r["tile_id"], r["return_period"], r["waterlevel_name"], r["detail"])
            for r in csv.DictReader(out.open())}
    assert rows == {("job_error", "3", "RP100", "SLR_0", "non-zero exit from run_eikonal_cli.py --stage update"),
                    ("job_error", "6", "static", "SLR_500", "non-zero exit from run_eikonal_cli.py --stage solve"),
                    ("no_upstream_flooding", "4", "RP100", "SLR_0", NO_UPSTREAM_FLOODING_REASON)}
    assert "WARNING" not in capsys.readouterr().err


def test_variant_token_follows_the_variant(tmp_path, monkeypatch) -> None:
    from config_utils import load_config
    from flood_variants import variant_config

    runs = {"scores": [["validation/x.py", "--global-config", "{config:other{variant}}",
                        "--out", "{run_root}/validation/map.png", "--twin", "{root}/twin{variant}/validation"]]}
    base = {"paths": {**_OTHER_PATHS, "root": "/r", "run": "case/local_input", "run_root": "{root}/{run}"},
            "simulation": {"model_outputs": "{run_root}/model_outputs", "preprocessing_inputs_dir": None, "flooding": {
                "model": "eikonal", "friction_source": "landcover", "friction_scale_factor": 0.35,
                "volume_cap": {"enabled": False}}},
            "validation": {"output_dir": "{run_root}/validation", "runs": runs}}
    v = variant_config(base, "eikonal_uniform_cap")
    assert v["validation"]["runs"]["scores"][0][2:] == [
        "{config:other__eikonal_uniform_cap}", "--out", "{run_root}/validation/map.png",
        "--twin", "{root}/twin__eikonal_uniform_cap/validation"]
    assert base["validation"]["runs"] is runs and "{variant}" in runs["scores"][0][2]  # base untouched
    # The scenario and its variant reach scenario_config apart, as its staleness check needs them.
    monkeypatch.setattr(gfm_hpc, "scenario_config",
                        lambda name, variant=None: tmp_path / (f"{name}__{variant}.yml" if variant else f"{name}.yml"))
    monkeypatch.setattr(gfm_hpc, "hpc_view", lambda path: f"/view/{Path(path).name}")
    for config, suffix in ((base, ""), (v, "__eikonal_uniform_cap")):
        path = tmp_path / f"own{suffix}.yml"
        path.write_text(yaml.safe_dump(config))
        cmd, = gfm_hpc.validation_runs(load_config(path), None)
        assert gfm_hpc.expand_run(cmd, path)[2:] == [
            f"/view/other{suffix}.yml", "--out", f"/r/case/local_input{suffix}/validation/map.png",
            "--twin", f"/r/twin{suffix}/validation"]



def test_run_root_token_is_the_named_scenarios_run_root(tmp_path, monkeypatch) -> None:
    twin = tmp_path / "twin.yml"
    twin.write_text(yaml.safe_dump({"paths": {**_OTHER_PATHS, "root": "/r", "run": "case/global_input",
                                              "run_root": "{root}/{run}"},
                                    "hpc": {"python": {"gfm": "/env/bin/python"}}}))
    monkeypatch.setattr(gfm_hpc, "scenario_config", lambda name, variant=None: tmp_path / f"{name}.yml")
    cmd = ["validation/x.py", "--global-dir", "{run_root:twin}__eikonal_uniform/validation", "{run_root:twin}"]
    assert gfm_hpc.expand_run(cmd, twin) == ["validation/x.py", "--global-dir",
                                             "/r/case/global_input__eikonal_uniform/validation", "/r/case/global_input"]

def test_check_run_needs_every_output_and_no_oom(tmp_path, capsys) -> None:
    cfg = fx.make_fixture(tmp_path, merge_only=True)
    fx.add_sim_results(tmp_path)
    with pytest.raises(SystemExit) as incomplete:
        gfm_hpc.main(["check-run", "--config", str(cfg)])
    assert incomplete.value.code == gfm_hpc.RUN_INCOMPLETE  # plans resume on this code only
    err = capsys.readouterr().err
    assert "5 of 10 waterdepth output(s) missing" in err and "merged chunk" in err
    assert "5 of 10 static flood output(s) missing" in err
    run_root = tmp_path / "root" / fx.RUN_ROOT
    mo, merged = run_root / "model_outputs", run_root / "merged_results" / "chunks"
    for tid in (1, 2, 3, 4, 5):
        for n in ("SLR_0", "SLR_500"):
            (mo / str(tid) / "results").mkdir(parents=True, exist_ok=True)
            (mo / str(tid) / "results" / f"static_waterdepth_{n}.tif").write_bytes(b"x")
            if tid in (2, 3, 5):
                (mo / str(tid) / "results" / f"waterdepth_RP100_{n}.tif").write_bytes(b"x")
    merged.mkdir(parents=True)
    for c in ("N00E000", "N00E005", "N00E010", "N05E000"):
        for n in ("SLR_0", "SLR_500"):
            (merged / f"waterdepth_{c}_RP100_{n}.tif").write_bytes(b"x")
    gfm_hpc.main(["check-run", "--config", str(cfg)])
    for f in merged.iterdir():
        f.unlink()
    gfm_hpc.main(["check-run", "--waterdepths", "--config", str(cfg)])
    (mo / "oom_tiles").mkdir()
    (mo / "oom_tiles" / "3.txt").write_text("MemoryError")
    with pytest.raises(SystemExit) as oom:
        gfm_hpc.main(["check-run", "--config", str(cfg)])
    assert oom.value.code == gfm_hpc.RUN_INCOMPLETE
    assert "1 tile(s) out of memory" in capsys.readouterr().err


def test_check_run_counts_a_first_solve_without_its_update_as_a_gap(tmp_path, capsys) -> None:
    cfg = fx.make_fixture(tmp_path, merge_only=True)
    for tid, hop, _, _ in fx.TILES:
        fx.add_tile_outputs(tmp_path, tid, hop, ["SLR_0", "SLR_500"])
    gfm_hpc.main(["check-run", "--waterdepths", "--config", str(cfg)])
    results = tmp_path / "root" / fx.RUN_ROOT / "model_outputs" / "5" / "results"
    (results / "waterdepth_RP100_SLR_500.tif").unlink()
    (results / "static_waterdepth_SLR_0.tif").unlink()
    assert (results / "solve" / "waterdepth_RP100_SLR_500.tif").exists()
    with pytest.raises(SystemExit) as incomplete:
        gfm_hpc.main(["check-run", "--waterdepths", "--config", str(cfg)])
    assert incomplete.value.code == gfm_hpc.RUN_INCOMPLETE
    err = capsys.readouterr().err
    assert "1 of 10 waterdepth output(s) missing" in err and "1 of 10 static flood output(s) missing" in err


def test_a_calibration_keeps_the_return_period_it_started_with(tmp_path, submitted) -> None:
    cfg = fx.make_fixture(tmp_path)
    parse = gfm_hpc.build_parser().parse_args
    argv = ["sfincs", "run", "--config", str(cfg), "--base-dir-name", "cal_rp10", "--n-jobs", "1", "--no-post"]
    sfincs.run("run", parse([*argv, "--return-period", "10"]))
    resolved = sfincs.read_root(cfg) / "cal_rp10" / "resolved_config.yml"
    assert yaml.safe_load(resolved.read_text())["calibration_return_period"] == 10
    with pytest.raises(SystemExit, match="runs at RP10"):
        sfincs.run("run", parse([*argv, "--return-period", "500"]))
    sfincs.run("rerun", parse(["sfincs", "rerun", "--config", str(cfg), "--base-dir-name", "cal_rp10",
                               "--part", "models", "--n-jobs", "1", "--no-post"]))
    assert yaml.safe_load(resolved.read_text())["calibration_return_period"] == 10


def test_a_calibration_takes_the_sfincs_runs_of_the_rp_tests_calibration_at_its_scenario(tmp_path, submitted,
                                                                                            capsys) -> None:
    cfg = fx.make_fixture(tmp_path)
    parse = gfm_hpc.build_parser().parse_args
    root = sfincs.read_root(cfg)
    source = sfincs.rp_test_base_name(sfincs.RP_TEST_DIR_NAME, 100)
    (root / source / "1" / "outputs").mkdir(parents=True)
    (root / source / "1" / "outputs" / sfincs.DONE_MARKER).write_text("done")
    (root / source / "resolved_config.yml").write_text(yaml.safe_dump({"calibration_return_period": 100}))
    argv = ["sfincs", "run", "--config", str(cfg), "--n-jobs", "1", "--no-post"]
    script = root / sfincs.BASE_DIR_NAME / sfincs.JOBS_DIR / "final_000.sbatch"

    def estimate_and_limit() -> tuple[float, str]:
        text = script.read_text()
        return float(re.search(r"estimated ([\d.]+) h", text).group(1)), re.search(r"--time=(\S+)", text).group(1)

    sfincs.run("run", parse([*argv, "--no-adopt"]))
    assert "ADOPT_SFINCS_FROM" not in script.read_text()
    own = estimate_and_limit()
    sfincs.run("run", parse(argv))
    assert f'ADOPT_SFINCS_FROM="{source}" BASE_DIR_NAME="{sfincs.BASE_DIR_NAME}"' in script.read_text()
    assert f"1 of them done in {source}" in capsys.readouterr().out
    adopted = estimate_and_limit()
    # Tile 1 is packed without its build and SFINCS run; its job's --time still counts them.
    assert adopted[0] < own[0] and adopted[1] == own[1]

    sfincs.run("run", parse([*argv, "--base-dir-name", "cal_rp10", "--return-period", "10"]))
    assert "ADOPT_SFINCS_FROM" not in (root / "cal_rp10" / sfincs.JOBS_DIR / "final_000.sbatch").read_text()


def _rp_characteristics(top: Path) -> None:
    import pandas as pd
    from rp_test_characteristics import CHARACTERISTIC_COLUMNS, CHARACTERISTICS_NAME

    rows = []
    for k, tile in enumerate((1, 2, 3)):
        row = dict.fromkeys(CHARACTERISTIC_COLUMNS, 1.0 + k)
        row.update(tile_id=tile, lon_deg=0.5 + k, lat_deg=1.5, zone_rp10_km2=10.0, level_rise_m=0.5 + 0.3 * k)
        rows.append(row)
    (top / "_analysis").mkdir(parents=True)
    pd.DataFrame(rows).to_csv(top / "_analysis" / CHARACTERISTICS_NAME, index=False)


RP_TEST_SCENARIOS = {"RP10": (10, "SLR_0"), "RP100": (100, "SLR_0"), "RP500": (500, "SLR_0"),
                     "RP100_SLR_1000": (100, "SLR_1000")}


def test_rp_test_draws_from_the_characteristics_and_runs_phase_a_then_every_drawn_tile(tmp_path, submitted) -> None:
    cfg = fx.make_fixture(tmp_path)
    parse = gfm_hpc.build_parser().parse_args
    top = sfincs.read_root(cfg) / "rp_pilot"
    argv = ["sfincs", "rp-test", "--config", str(cfg), "--base-dir-name", "rp_pilot", "--n-jobs", "2"]
    with pytest.raises(SystemExit, match="rp-characteristics"):
        sfincs.run("rp-test", parse(argv))
    _rp_characteristics(top)
    sfincs.run("rp-test", parse([*argv, "--sample", "2", "--phase-a", "1"]))
    drawn = (top / "tile_ids.txt").read_text().split()
    assert len(drawn) == 2 and set(drawn) <= {"1", "2", "3"}
    phase_a = (top / "RP10" / "tile_ids.txt").read_text().split()
    assert len(phase_a) == 1 and set(phase_a) < set(drawn)
    for label, (rp, waterlevel_name) in RP_TEST_SCENARIOS.items():
        resolved = yaml.safe_load((top / label / "resolved_config.yml").read_text())
        assert resolved["calibration_return_period"] == rp
        assert resolved["calibration_waterlevel_name"] == waterlevel_name
        assert resolved["calibration_variants"] == list(sfincs.RP_TEST_VARIANTS)
        assert (top / label / "tile_ids.txt").read_text().split() == phase_a
    jobs_dir = top / "_jobs" / "tiles"
    jobs = fx.jobs(jobs_dir / "submit_all.sh")
    finals = [n for n in jobs if n.startswith("cal_final_")]
    assert finals and all(jobs[n]["after"] == ["cal_inputs"] and jobs[n]["needs_success"] for n in finals)
    # One post job on one core: every scenario's run tables and diagnostics, then the comparison.
    assert [n for n in jobs if n.startswith("cal_post")] == ["cal_post_rp"]
    post_job = jobs["cal_post_rp"]
    assert post_job["after"] == finals and not post_job["needs_success"]
    assert (post_job["profile"], post_job["partition"], post_job["cpus_per_task"]) == ("sfincs_summary", "1vcpu", 1)
    post = (jobs_dir / "post_rp.sbatch").read_text()
    steps = [line.split()[1] for line in post.splitlines() if line.startswith('"$GFM_PY"')]
    assert steps == [*("compute_variant_metrics.py", "collect_solver_diagnostics.py") * len(RP_TEST_SCENARIOS),
                     "compare_return_periods.py"]
    assert "--return-periods 10 100 500 --slr-scenarios RP100_SLR_1000 || rc=1" in post and post.endswith("exit $rc\n")
    assert {f.stem.split("_", 2)[2] for f in jobs_dir.glob("tiles_*.txt")} == set(RP_TEST_SCENARIOS)
    scripts = "".join(f.read_text() for f in jobs_dir.glob("final_*.sbatch"))
    # Only the RP100 runs at SLR_0, the sweep's scenario, may take the sweep's SFINCS runs.
    assert scripts.count('ADOPT_SFINCS_FROM="sfincs_comparison" BASE_DIR_NAME="rp_pilot/RP100"') == 1
    assert scripts.count("ADOPT_SFINCS_FROM") == 1

    # Phase B adds the other drawn tile; phase A's finished runs are skipped.
    for label in RP_TEST_SCENARIOS:
        done = top / label / phase_a[0] / "outputs"
        done.mkdir(parents=True)
        (done / sfincs.DONE_MARKER).write_text("done")
    sfincs.run("rp-test", parse([*argv, "--phase", "B", "--no-adopt"]))
    assert sorted((top / "RP500" / "tile_ids.txt").read_text().split(), key=int) == sorted(drawn, key=int)
    listed = {t for f in jobs_dir.glob("tiles_*_RP*.txt") for t in f.read_text().split()}
    assert listed == set(drawn) - set(phase_a)
    assert "ADOPT_SFINCS_FROM" not in "".join(f.read_text() for f in jobs_dir.glob("final_*.sbatch"))
    assert submitted == []


def test_rp_characteristics_shards_every_tile_then_merges_after_all_succeeded(tmp_path, submitted) -> None:
    cfg = fx.make_fixture(tmp_path)
    parse = gfm_hpc.build_parser().parse_args
    sfincs.run("rp-characteristics", parse(["sfincs", "rp-characteristics", "--config", str(cfg), "--n-jobs", "3"]))
    top = sfincs.read_root(cfg) / sfincs.RP_TEST_DIR_NAME
    assert yaml.safe_load((top / "characteristics_config.yml").read_text())["paths"]["root"]
    jobs = fx.jobs(top / sfincs.CHARACTERISTICS_JOBS_DIR / "submit_characteristics.sh")
    shards = [f"cal_rp_chars_{k:03d}" for k in range(3)]
    assert list(jobs) == [*shards, "cal_rp_chars_merge"]
    assert jobs["cal_rp_chars_merge"]["after"] == shards and jobs["cal_rp_chars_merge"]["needs_success"]
    shard = (top / sfincs.CHARACTERISTICS_JOBS_DIR / "characteristics_002.sbatch").read_text()
    assert "rp_test_characteristics.py" in shard and "--shard 2/3" in shard
    assert submitted == []
