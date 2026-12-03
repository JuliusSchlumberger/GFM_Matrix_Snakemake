"""Generated HPC job chains on a synthetic site: job count, tiles per job, dependencies, job shape."""

import csv
import shlex
import sys
from argparse import Namespace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hpc_fixture as fx  # noqa: E402

for _sub in ("src", "snakemake_workflow/scripts", "sfincs_tiles"):
    sys.path.insert(0, str(fx.REPO / _sub))
import generate_calibration_jobs as sfincs  # noqa: E402
import generate_hpc_exposure_jobs as exposure  # noqa: E402
import generate_hpc_postprocess_job as post  # noqa: E402
import generate_hpc_preprocess_job as pre  # noqa: E402
import generate_hpc_simulation_jobs as sim  # noqa: E402
import generate_window_test_jobs as window_test  # noqa: E402
from hpc_common import THREAD_ENV  # noqa: E402

JOBS_DIR = "model_outputs/hpc_jobs"


def _chain(tmp_path: Path, submit: str) -> dict[str, dict]:
    jobs = fx.jobs(fx.local_path(submit, tmp_path))
    for j in jobs.values():
        env = "sfincs" if j["profile"] == "sfincs_tile" else "gfm"
        fx.assert_common_job_shape(fx.local_path(j["script"], tmp_path), env)
    return jobs


def _targets_tiles(path: Path) -> set[str]:
    return {line.split("/")[-3] for line in path.read_text().split()}


def test_preprocess_batches_then_checked_dispatch(tmp_path) -> None:
    submit = pre.generate(fx.make_fixture(tmp_path))
    jobs = _chain(tmp_path, submit)
    assert list(jobs) == ["preprocess_batch_000", "preprocess_batch_001", "preprocess_lake_river_surfaces",
                          "gfm_generate_jobs_and_dispatch"]
    d = tmp_path / "root" / JOBS_DIR
    assert [_targets_tiles(d / f"preprocess_batch_00{i}_targets.txt") for i in (0, 1)] == [{"1", "2", "3"}, {"4", "5"}]
    # The hop>=1 tiles' (4, 5) lake/river surfaces wait for every batch: they root on their neighbours'.
    batch_targets = (d / "preprocess_batch_001_targets.txt").read_text()
    assert "lake_river_surface" not in batch_targets and "4/inputs/mask.tif" in batch_targets
    assert "1/inputs/lake_river_surface.tif" in (d / "preprocess_batch_000_targets.txt").read_text()
    surfaces = (d / "preprocess_lake_river_surfaces_targets.txt").read_text().split()
    assert [t.split("/")[-3:] for t in surfaces] == [["4", "inputs", "lake_river_surface.tif"],
                                                    ["5", "inputs", "lake_river_surface.tif"]]
    assert jobs["preprocess_lake_river_surfaces"]["after"] == ["preprocess_batch_000", "preprocess_batch_001"]
    assert jobs["gfm_generate_jobs_and_dispatch"]["after"] == ["preprocess_batch_000", "preprocess_batch_001",
                                                               "preprocess_lake_river_surfaces"]
    assert jobs["gfm_generate_jobs_and_dispatch"]["cpus_per_task"] == 1
    dispatch = (d / "generate_jobs_and_dispatch.sbatch").read_text()
    assert "hpc/gfm_hpc.py check-targets" in dispatch and "preprocess_batch_001_targets.txt" in dispatch
    assert dispatch.index("check-targets") < dispatch.index("run simulate")
    assert "preprocess_lake_river_surfaces_targets.txt" in dispatch
    assert submit.endswith("/submit_preprocess_and_dispatch.sh")
    assert '"$GFM_PY" -m snakemake' in (d / "submit_preprocess_and_dispatch.sh").read_text()
    batch = (d / "preprocess_batch_000.sbatch").read_text()
    assert '--cores "$SLURM_CPUS_PER_TASK"' in batch and THREAD_ENV in batch


def test_one_preprocess_batch_builds_every_lake_river_surface_itself(tmp_path) -> None:
    jobs = _chain(tmp_path, pre.generate(fx.make_fixture(tmp_path, n_nodes=1), preprocess_only=True))
    assert list(jobs) == ["preprocess_batch_000"]
    targets = (tmp_path / "root" / JOBS_DIR / "preprocess_batch_000_targets.txt").read_text()
    assert all(f"/{t}/inputs/lake_river_surface.tif" in targets for t in "12345")


def test_preprocess_only_and_fuse(tmp_path) -> None:
    cfg = fx.make_fixture(tmp_path / "a")
    assert list(_chain(tmp_path / "a", pre.generate(cfg, preprocess_only=True))) == [
        "preprocess_batch_000", "preprocess_batch_001", "preprocess_lake_river_surfaces"]
    with pytest.raises(ValueError, match="hop_distance"):
        pre.generate(cfg, fuse=True)
    cfg = fx.make_fixture(tmp_path / "b", all_hop0=True)
    submit = pre.generate(cfg, fuse=True)
    assert submit.endswith("/submit_fused_batches.sh")
    assert "SIMULATE_TARGETS" in (tmp_path / "b" / "root" / JOBS_DIR / "preprocess_batch_000.sbatch").read_text()


def _triples(path: Path) -> list[tuple[str, ...]]:
    return [tuple(r) for r in csv.reader(path.open())]


def _write_grid(tmp_path: Path, tiles: list[tuple[int, int, float, tuple]]) -> None:
    # (tile_id, hop_distance, approx_cells_M, bbox) in place of the fixture's tile grid.
    import geopandas as gpd
    from shapely.geometry import box

    gpd.GeoDataFrame({"tile_id": [t[0] for t in tiles], "hop_distance": [t[1] for t in tiles],
                      "approx_cells_M": [t[2] for t in tiles]}, geometry=[box(*t[3]) for t in tiles],
                     crs="EPSG:4326").to_file(tmp_path / "root" / "processed_inputs" / "mask" /
                                              "domain_tiles_global.gpkg", driver="GPKG")


def test_simulation_waves_keep_whole_tiles_together(tmp_path) -> None:
    jobs = _chain(tmp_path, sim.generate(fx.make_fixture(tmp_path)))
    d = tmp_path / "root" / JOBS_DIR
    tiles = {n: [r[0] for r in _triples(d / f"{n}_triples.csv")] for n in jobs if n.startswith("wave")}
    assert tiles == {"wave0_batch_000": ["1", "1", "3", "3"], "wave0_batch_001": ["2", "2"],
                     "wave1_batch_000": ["4"] * 2, "wave1_batch_001": ["5"] * 2}
    assert {r[3] for r in _triples(d / "wave1_batch_000_triples.csv")} == {"1"}  # the hop column
    assert jobs["wave0_batch_000"]["after"] == []
    assert jobs["wave1_batch_000"]["after"] == ["wave0_batch_000", "wave0_batch_001"]
    assert jobs["gfm_generate_postprocess_and_dispatch"]["after"] == [n for n in jobs if n.startswith("wave")]
    wave = (d / "wave0_batch_000.sbatch").read_text()
    assert "--workers" not in wave and THREAD_ENV in wave  # run_simulation_batch.py reads the job's cores


def test_nothing_is_merged_before_every_waterdepth_exists(tmp_path) -> None:
    sim.generate(fx.make_fixture(tmp_path))
    text = (tmp_path / "root" / JOBS_DIR / "gfm_generate_postprocess_and_dispatch.sbatch").read_text()
    check = text.index("check-run --waterdepths")
    assert "|| exit 1" in text[check:text.index("\n", check)]
    assert check < text.index("run postprocess") < text.index("bash ")


def test_postprocess_and_exposure_phases_need_the_previous_to_succeed(tmp_path) -> None:
    submit = post.generate(fx.make_fixture(tmp_path))
    jobs = _chain(tmp_path, submit)
    assert all(j["needs_success"] for j in jobs.values())
    text = fx.local_path(submit, tmp_path).read_text()
    assert "afterany" not in text and "--kill-on-invalid-dep=yes --dependency=afterok:" in text


def test_simulation_waves_do_not_need_the_previous_to_succeed(tmp_path) -> None:
    submit = sim.generate(fx.make_fixture(tmp_path))
    assert "afterok" not in fx.local_path(submit, tmp_path).read_text()


def test_resume_with_nothing_missing_still_checks_and_merges(tmp_path) -> None:
    cfg = fx.make_fixture(tmp_path)
    mo = tmp_path / "root" / "model_outputs"
    for t in range(1, 6):
        (mo / str(t) / "results").mkdir(parents=True, exist_ok=True)
        for n in ("SLR_0", "SLR_500"):
            (mo / str(t) / "results" / f"waterdepth_RP100_{n}.tif").write_bytes(b"x")
    assert list(_chain(tmp_path, sim.generate(cfg, resume=True))) == ["gfm_generate_postprocess_and_dispatch"]


def test_simulation_resume_and_tiers(tmp_path) -> None:
    cfg = fx.make_fixture(tmp_path, tiers=True)
    fx.add_sim_results(tmp_path)
    jobs = _chain(tmp_path, sim.generate(cfg, resume=True))
    d = tmp_path / "root" / JOBS_DIR
    items = {n: _triples(d / f"{n}_triples.csv") for n in jobs if n.startswith("resume_wave")}
    assert sorted(i for v in items.values() for i in v) == [
        ("2", "RP100", "SLR_500", "0"), ("3", "RP100", "SLR_0", "0"), ("3", "RP100", "SLR_500", "0"),
        ("5", "RP100", "SLR_0", "1"), ("5", "RP100", "SLR_500", "1")]
    assert jobs["resume_wave0_batch_000"]["partition"] == "24vcpu"
    assert items["resume_wave1_batch_000"] == [("5", "RP100", "SLR_0", "1"), ("5", "RP100", "SLR_500", "1")]
    assert jobs["resume_wave1_batch_000"]["after"] == ["resume_wave0_batch_000", "resume_wave0_batch_001"]


def test_hops_from_two_up_share_one_job_and_large_tiles_start_first(tmp_path) -> None:
    cfg = fx.make_fixture(tmp_path, n_nodes=1)
    _write_grid(tmp_path, [(1, 0, 5.0, (0.0, 0.0, 1.0, 1.0)), (2, 0, 50.0, (5.0, 5.0, 6.0, 6.0)),
                           (4, 1, 9.0, (0.9, 0.0, 1.9, 1.0)), (5, 2, 9.0, (1.8, 0.0, 2.8, 1.0)),
                           (6, 3, 9.0, (2.7, 0.0, 3.7, 1.0))])
    jobs = _chain(tmp_path, sim.generate(cfg))
    d = tmp_path / "root" / JOBS_DIR
    assert [n for n in jobs if n.startswith("wave")] == ["wave0_batch_000", "wave1_batch_000", "wave2_batch_000"]
    assert [r[0] for r in _triples(d / "wave0_batch_000_triples.csv")][::2] == ["2", "1"]
    assert [(r[0], r[3]) for r in _triples(d / "wave2_batch_000_triples.csv")][::2] == [("5", "2"), ("6", "3")]
    assert jobs["wave2_batch_000"]["after"] == ["wave1_batch_000"]


def test_resume_redoes_a_hop1_output_older_than_its_neighbours(tmp_path) -> None:
    import os

    cfg = fx.make_fixture(tmp_path)
    _write_grid(tmp_path, [(1, 0, 1.0, (0.0, 0.0, 1.0, 1.0)), (4, 1, 1.0, (0.9, 0.0, 1.9, 1.0))])
    mo = tmp_path / "root" / "model_outputs"
    for tid, mtime in ((1, 1_000_000.0), (4, 1_000_005.0)):  # tile 4 solved after tile 1
        (mo / str(tid) / "results").mkdir(parents=True, exist_ok=True)
        for n in ("SLR_0", "SLR_500"):
            path = mo / str(tid) / "results" / f"waterdepth_RP100_{n}.tif"
            path.write_bytes(b"x")
            os.utime(path, (mtime, mtime))
    # Tile 1's SLR_0 solved again afterwards: tile 4's SLR_0 was seeded from the old one.
    os.utime(mo / "1" / "results" / "waterdepth_RP100_SLR_0.tif", (1_000_010.0, 1_000_010.0))
    jobs = _chain(tmp_path, sim.generate(cfg, resume=True))
    items = [i for n in jobs if n.startswith("resume_wave")
             for i in _triples(tmp_path / "root" / JOBS_DIR / f"{n}_triples.csv")]
    assert items == [("4", "RP100", "SLR_0", "1")]


def test_wave_packing_sizes_jobs_from_solve_count() -> None:
    packing = {"solve_minutes": 2.0, "target_hours": 2.0}
    assert sim.packed_batch_count(1200, 600, packing, 4) == 5  # 40 core-hours / 8 per job
    assert sim.packed_batch_count(3, 3, packing, 4) == 1
    assert sim.packed_batch_count(10_000, 4, packing, 4) == 4  # never more jobs than tiles


def test_simulation_wave_packing_overrides_tiers(tmp_path) -> None:
    packing = {"solve_minutes": 120.0, "target_hours": 1.0, "profile": "simulate_packed"}
    cfg = fx.make_fixture(tmp_path, tiers=True, overrides={"hpc": {"wave_packing": packing}})
    jobs = _chain(tmp_path, sim.generate(cfg))
    waves = {n: j for n, j in jobs.items() if n.startswith("wave")}
    # wave 0: 3 tiles x 2 solves x 2 h / (4 cores x 1 h) -> 3 jobs; wave 1: 2 tiles -> 2 jobs
    assert sorted(waves) == ["wave0_batch_000", "wave0_batch_001", "wave0_batch_002",
                             "wave1_batch_000", "wave1_batch_001"]
    assert {(j["partition"], j["cpus_per_task"], j["mem"], j["time"]) for j in waves.values()} == {
        ("4vcpu", 4, "30G", "0-08:00:00")}


def test_postprocess_native_merge_chunk_batches_then_vrt(tmp_path) -> None:
    cfg = fx.make_fixture(tmp_path, merge_only=True, overrides={
        "simulation": {"dem_source_manifest": "{root}/manifest.csv"},
        "postprocessing": {"native_chunk_m": 20000, "native_merge_jobs": 3}})
    jobs = _chain(tmp_path, post.generate(cfg))
    for slr in ("SLR_0", "SLR_500"):
        merges = [f"postprocess_local_native_merge_RP100_{slr}_batch_{k:03d}" for k in range(3)]
        assert all(jobs[m]["after"] == [] and jobs[m]["cpus_per_task"] == 1 for m in merges)
        assert jobs[f"postprocess_local_native_vrt_RP100_{slr}"]["after"] == merges
    d = tmp_path / "root" / JOBS_DIR
    assert "--batch 2 --n-batches 3" in (d / "postprocess_local_native_merge_RP100_SLR_0_batch_002.sbatch").read_text()
    assert "--vrt" in (d / "postprocess_local_native_vrt_RP100_SLR_0.sbatch").read_text()
    assert len(jobs) == 8


def test_postprocess_per_chunk_then_exposure_then_flood_totals(tmp_path) -> None:
    jobs = _chain(tmp_path, post.generate(fx.make_fixture(tmp_path)))
    chunk_jobs = [n for n in jobs if n.startswith("postprocess_postprocess_chunks")]
    assert len(chunk_jobs) == 2
    d = tmp_path / "root" / JOBS_DIR
    chunks = [{line.split("flood_fraction_")[1][:7] for line in (d / f"{n}_targets.txt").read_text().split()}
              for n in chunk_jobs]
    assert chunks[0].isdisjoint(chunks[1]) and chunks[0] | chunks[1] == {"N00E000", "N00E005", "N00E010", "N05E000"}
    assert jobs["exposure_pass1_batch_000"]["after"] == chunk_jobs
    assert jobs["exposure_reduce_write"]["after"] == ["exposure_pass2_batch_000", "exposure_pass2_batch_001"]
    assert jobs["flood_totals_and_plots"]["after"] == ["exposure_reduce_write"]
    assert jobs["flood_totals_and_plots"]["cpus_per_task"] == 24
    pass1 = (d / "exposure" / "exposure_pass1_batch_000.sbatch").read_text()
    assert 'stage_configfile_locally' in pass1 and '--config "$LOCAL_CONFIGFILE"' in pass1


def test_postprocess_three_phases_chain(tmp_path) -> None:
    jobs = _chain(tmp_path, post.generate(fx.make_fixture(tmp_path, n_nodes=5), flood_totals=False))
    phase = {p: [n for n in jobs if n.startswith(f"postprocess_postprocess_{p}_")]
             for p in ("merge", "exposure_grid", "flood_fraction")}
    assert all(phase.values())
    assert all(jobs[n]["after"] == phase["merge"] for n in phase["exposure_grid"])
    assert all(jobs[n]["after"] == phase["exposure_grid"] for n in phase["flood_fraction"])
    assert "flood_totals_and_plots" not in jobs


def test_postprocess_batches_may_not_rebuild_tile_results(tmp_path) -> None:
    from snakemake import get_argument_parser

    post.generate(fx.make_fixture(tmp_path, n_nodes=5), flood_totals=False)
    batch = (tmp_path / "root" / JOBS_DIR / "postprocess_postprocess_merge_batch_000.sbatch").read_text()
    line = next(x for x in batch.splitlines() if "run_snakemake_with_retry" in x and "-m snakemake" in x)
    argv = shlex.split(line.split("-m snakemake", 1)[1].replace('"${TARGETS[@]}"', "a.tif b.tif"))
    args = get_argument_parser().parse_args([a.replace("$SLURM_CPUS_PER_TASK", "1") for a in argv])
    assert args.target == ["a.tif", "b.tif"]
    assert "merge_chunk" in args.allowed_rules and set(args.allowed_rules) == set(post.postprocessing_rules())
    assert not {"run_eikonal", "extract_dem", "extract_tile_geometry"} & set(args.allowed_rules)


def test_simulation_solve_timeout_from_config(tmp_path) -> None:
    sim.generate(fx.make_fixture(tmp_path / "a"))
    assert "--timeout-min 20 " in (tmp_path / "a" / "root" / JOBS_DIR / "wave0_batch_000.sbatch").read_text()
    sim.generate(fx.make_fixture(tmp_path / "b", overrides={"hpc": {"solve_timeout_min": 120}}))
    assert "--timeout-min 120 " in (tmp_path / "b" / "root" / JOBS_DIR / "wave0_batch_000.sbatch").read_text()


def test_exposure_standalone(tmp_path) -> None:
    cfg = fx.make_fixture(tmp_path)
    ff = tmp_path / "root" / "merged_results" / "chunks" / "flood_fraction"
    ff.mkdir(parents=True)
    for cid in ("N00E000", "N05E000"):
        (ff / f"flood_fraction_{cid}_RP100_SLR_0.tif").write_bytes(b"x")
        (ff.parent / f"exposure_population_grid_{cid}.tif").write_bytes(b"x")
    jobs = _chain(tmp_path, exposure.generate(cfg))
    assert len(jobs) == 6 and jobs["exposure_pass1_batch_000"]["after"] == []


def test_sfincs_stage2_lpt_and_post(tmp_path) -> None:
    cfg = fx.make_fixture(tmp_path)
    base = fx.add_sfincs_stage2(tmp_path)
    args = Namespace(config=str(cfg), base_dir_name=base.name, n_jobs=2, boundary_mode="coast",
                     overhead_min=35.0, sfincs_min_per_mcell=12.5, eikonal_min_per_mcell=10.0,
                     time_margin=1.5, post=True, submit=False, profile_set=["sfincs_post.mem=120G"], post_shards=4)
    jobs = _chain(tmp_path, sfincs.cmd_stage2(args))
    shards = [f"cal_post_sweep_shard{k}" for k in range(4)]
    assert list(jobs) == ["cal_final_000", "cal_final_001", *shards, "cal_post_sweep"]
    out = base / "hpc_jobs_stage2"
    assert [(out / f"tiles_00{j}.txt").read_text().split() for j in (0, 1)] == [["3"], ["1", "2"]]
    assert all(jobs[s]["after"] == ["cal_final_000", "cal_final_001"] for s in shards)
    assert jobs["cal_post_sweep"]["after"] == shards
    assert jobs["cal_post_sweep"]["mem"] == "120G"
    shard2 = (out / "post_sweep_shard2.sbatch").read_text()
    assert "compute_tile_drivers.py" in shard2 and "--shard 2/4" in shard2 and "dedup" not in shard2
    final = (out / "final_000.sbatch").read_text()
    assert "SFINCS_THREADS" not in final and THREAD_ENV in final  # run_final_tile.sh: the job's cores
    for var in ("GFM_DATA_ROOT", "GFM_CODE_ROOT", "CONTAINER_CMD", "SFINCS_IMAGE", "SFINCS_TIMEOUT_S"):
        assert f"export {var}=" in final


def test_sfincs_post_reruns_the_drivers_and_the_analysis_only(tmp_path) -> None:
    cfg = fx.make_fixture(tmp_path)
    base = fx.add_sfincs_stage2(tmp_path)
    args = Namespace(config=str(cfg), base_dir_name=base.name, submit=False, profile_set=[], post_shards=2,
                     rescore=False)
    jobs = _chain(tmp_path, sfincs.cmd_post(args))
    out = base / "hpc_jobs_stage2"
    scripts = "".join(f.read_text() for f in out.glob("post_*.sbatch"))
    assert list(jobs) == ["cal_post_sweep_shard0", "cal_post_sweep_shard1", "cal_post_sweep"]
    assert "compute_calibration_result.py" not in scripts and "dedup" not in scripts


def test_sfincs_post_rescore_scores_each_shard_before_its_drivers(tmp_path) -> None:
    cfg = fx.make_fixture(tmp_path)
    base = fx.add_sfincs_stage2(tmp_path)
    args = Namespace(config=str(cfg), base_dir_name=base.name, submit=False, profile_set=[], post_shards=2,
                     rescore=True)
    _chain(tmp_path, sfincs.cmd_post(args))
    shard1 = (base / "hpc_jobs_stage2" / "post_sweep_shard1.sbatch").read_text()
    rescore = shard1.index("compute_calibration_result.py")
    assert "--shard 1/2 || exit 1" in shard1[rescore:].splitlines()[0]
    assert rescore < shard1.index("compute_tile_drivers.py")


def test_sfincs_window_test_runs_every_window_per_tile_then_compares(tmp_path) -> None:
    cfg = fx.make_fixture(tmp_path)
    for t in ("1", "2"):
        (tmp_path / "root" / "calibration_roughness_SFINCS" / t / "sfincs_model").mkdir(parents=True)
        (tmp_path / "root" / "calibration_roughness_SFINCS" / t / "sfincs_model" / "hmax_subgrid.tif").write_bytes(b"x")
    args = Namespace(config=str(cfg), source_base_dir_name="calibration_roughness_SFINCS",
                     base_dir_name="calibration_window_test", tiles=["1", "2"], hours=18, submit=False, profile_set=[])
    jobs = _chain(tmp_path, window_test.generate(args))
    assert list(jobs) == ["window_1", "window_2", "window_compare"]
    assert jobs["window_compare"]["after"] == ["window_1", "window_2"]
    text = (tmp_path / "root" / "calibration_window_test" / "hpc_jobs" / "window_1.sbatch").read_text()
    calls = [line for line in text.splitlines() if "run_window_test_tile.sh" in line]
    assert len(calls) == len(window_test.WINDOWS_HR) and "full -72 72" in text
    assert "|| rc=1" in calls[0]  # a failed window must not stop the others
    with pytest.raises(SystemExit):
        window_test.generate(Namespace(**{**vars(args), "tiles": ["1", "99"]}))
