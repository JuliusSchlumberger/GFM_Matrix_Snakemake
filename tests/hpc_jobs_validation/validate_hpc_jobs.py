"""Generated HPC job chains on a synthetic site: job count, tiles per job, dependencies, job shape."""

import csv
import os
import shlex
import shutil
import subprocess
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
from hpc_common import THREAD_ENV, env_lines  # noqa: E402

JOBS_DIR = f"{fx.RUN_ROOT}/hpc_jobs"


def _chain(tmp_path: Path, submit: str) -> dict[str, dict]:
    jobs = fx.jobs(fx.local_path(submit, tmp_path))
    for j in jobs.values():
        env = "sfincs" if j["profile"] == "sfincs_tile" else "gfm"
        fx.assert_common_job_shape(fx.local_path(j["script"], tmp_path), env)
    return jobs


def _targets_tiles(path: Path) -> set[str]:
    return {line.split("/inputs/")[0].rsplit("/", 1)[-1] for line in path.read_text().split()}


def test_preprocess_batches_then_checked_dispatch(tmp_path) -> None:
    submit = pre.generate(fx.make_fixture(tmp_path))
    jobs = _chain(tmp_path, submit)
    lake = "preprocess_lake_river_surfaces"
    assert list(jobs) == ["preprocess_batch_000", "preprocess_batch_001", lake, "gfm_generate_jobs_and_dispatch"]
    d = tmp_path / "root" / JOBS_DIR
    assert [_targets_tiles(d / f"preprocess_batch_00{i}_targets.txt") for i in (0, 1)] == [{"1", "2", "3"}, {"4", "5"}]
    # A batch builds its hop-0 tiles' first lake/river surfaces; every surface waits for every batch: it
    # roots on its neighbours' first and final ones.
    batch_targets = (d / "preprocess_batch_001_targets.txt").read_text()
    assert "lake_river_surface" not in batch_targets and "4/inputs/mask.tif" in batch_targets
    first_batch = (d / "preprocess_batch_000_targets.txt").read_text().split()
    assert [t.split("/")[-4:] for t in first_batch if "lake_river_surface" in t] == [
        [t, "inputs", "first", "lake_river_surface.tif"] for t in "123"]
    # One surfaces job for every tile, in hop order, on its own profile.
    surfaces = (d / f"{lake}_targets.txt").read_text().split()
    assert [t.split("/")[-3:] for t in surfaces] == [[t, "inputs", "lake_river_surface.tif"] for t in "12345"]
    assert jobs[lake]["after"] == ["preprocess_batch_000", "preprocess_batch_001"]
    assert jobs[lake]["profile"] == "lake_river_surfaces" and jobs[lake]["cpus_per_task"] == 16
    assert jobs["gfm_generate_jobs_and_dispatch"]["after"] == ["preprocess_batch_000", "preprocess_batch_001", lake]
    assert jobs["gfm_generate_jobs_and_dispatch"]["cpus_per_task"] == 1
    dispatch = (d / "generate_jobs_and_dispatch.sbatch").read_text()
    assert "hpc/gfm_hpc.py check-targets" in dispatch and "preprocess_batch_001_targets.txt" in dispatch
    assert dispatch.index("check-targets") < dispatch.index("run simulate")
    assert f"{lake}_targets.txt" in dispatch
    assert submit.endswith("/submit_preprocess_and_dispatch.sh")
    assert '"$GFM_PY" -m snakemake' in (d / "submit_preprocess_and_dispatch.sh").read_text()
    batch = (d / "preprocess_batch_000.sbatch").read_text()
    assert '--cores "$SLURM_CPUS_PER_TASK"' in batch and THREAD_ENV in batch


def test_a_best_per_tile_case_study_preprocesses_into_the_base_run_and_simulates_in_its_own(tmp_path) -> None:
    import yaml
    from config_utils import materialize_config
    from flood_variants import variant_config

    cfg = fx.make_fixture(tmp_path)
    case = {"paths": {"run": "case_studies/deltas"}, "simulation": {"preprocessing_inputs_dir": None}}
    merged = materialize_config(cfg, [case])
    path = cfg.parent / "case__best_materialized.yml"
    materialize_config(cfg, [variant_config(merged, "eikonal_landcover_best_per_tile", 0.25)], path)
    run = "case_studies/deltas__eikonal_landcover_best_per_tile"
    _chain(tmp_path, pre.generate(path))
    jobs_dir = tmp_path / "root" / run / "hpc_jobs"
    targets = [t for f in jobs_dir.glob("preprocess_*_targets.txt") for t in f.read_text().split()]
    assert targets and all(t.startswith(f"{fx.LINUX_ROOT}/case_studies/deltas/model_outputs/") for t in targets)
    resolved = yaml.safe_load((jobs_dir / "resolved_config.yml").read_text())
    assert resolved["simulation"]["model_outputs"] == f"{fx.LINUX_ROOT}/{run}/model_outputs"
    assert resolved["simulation"]["flooding"]["tile_parameters"] == f"{fx.LINUX_ROOT}/{run}/tile_parameters.csv"


def test_one_lake_river_surface_job_follows_every_batch(tmp_path) -> None:
    jobs = _chain(tmp_path, pre.generate(fx.make_fixture(tmp_path, n_nodes=3), preprocess_only=True))
    d = tmp_path / "root" / JOBS_DIR
    assert _targets_tiles(d / "preprocess_lake_river_surfaces_targets.txt") == set("12345")
    batches = ["preprocess_batch_000", "preprocess_batch_001", "preprocess_batch_002"]
    assert list(jobs) == [*batches, "preprocess_lake_river_surfaces"]
    assert jobs["preprocess_lake_river_surfaces"]["after"] == batches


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
    # All hop 0 over two batches: partners 2-5 and 3-4 would each be split between them.
    with pytest.raises(ValueError, match="partner"):
        pre.generate(fx.make_fixture(tmp_path / "b", all_hop0=True), fuse=True)
    submit = pre.generate(fx.make_fixture(tmp_path / "c", all_hop0=True, n_nodes=1), fuse=True)
    assert submit.endswith("/submit_fused_batches.sh")
    assert "SIMULATE_TARGETS" in (tmp_path / "c" / "root" / JOBS_DIR / "preprocess_batch_000.sbatch").read_text()


def _triples(path: Path) -> list[tuple[str, ...]]:
    return [tuple(r) for r in csv.reader(path.open())]


def _write_grid(tmp_path: Path, tiles: list[tuple[int, int, float, tuple]]) -> None:
    # (tile_id, hop_distance, approx_cells_M, bbox) in place of the fixture's tile grid, one component.
    import geopandas as gpd
    from shapely.geometry import box

    gpd.GeoDataFrame({"tile_id": [t[0] for t in tiles], "hop_distance": [t[1] for t in tiles],
                      "approx_cells_M": [t[2] for t in tiles], "component_id": [1] * len(tiles)},
                     geometry=[box(*t[3]) for t in tiles],
                     crs="EPSG:4326").to_file(tmp_path / "root" / fx.TILE_GRID, driver="GPKG")


def _items(tmp_path: Path, jobs: dict[str, dict], prefix: str) -> list[tuple[str, ...]]:
    # Every (tile, event, SLR, hop, stage) item of the jobs named `prefix`..., in job order.
    return [i for n in jobs if n.startswith(prefix) for i in _triples(tmp_path / "root" / JOBS_DIR / f"{n}_triples.csv")]


def test_simulation_waves_keep_whole_tiles_together(tmp_path) -> None:
    jobs = _chain(tmp_path, sim.generate(fx.make_fixture(tmp_path)))
    d = tmp_path / "root" / JOBS_DIR
    tiles = {n: [r[0] for r in _triples(d / f"{n}_triples.csv")] for n in jobs if n.startswith("wave")}
    assert tiles == {f"wave{w}_batch_{b}_{stage}": ids for stage in ("solve", "update") for w, b, ids in (
        (0, "000", ["1"] * 4 + ["3"] * 4), (0, "001", ["2"] * 4), (1, "000", ["4"] * 4), (1, "001", ["5"] * 4))}
    assert _triples(d / "wave1_batch_000_update_triples.csv") == [  # each RP event, then the static flood
        ("4", "RP100", "SLR_0", "1", "update"), ("4", "RP100", "SLR_500", "1", "update"),
        ("4", "static", "SLR_0", "1", "update"), ("4", "static", "SLR_500", "1", "update")]
    assert {r[3:] for r in _triples(d / "wave1_batch_000_solve_triples.csv")} == {("1", "solve")}  # hop, stage
    assert jobs["gfm_generate_postprocess_and_dispatch"]["after"] == [n for n in jobs if n.startswith("wave")]
    wave = (d / "wave0_batch_000_solve.sbatch").read_text()
    assert "--workers" not in wave and THREAD_ENV in wave  # run_simulation_batch.py reads the job's cores


def test_a_hops_updates_wait_for_all_its_first_solves_and_the_next_hop_for_its_updates(tmp_path) -> None:
    jobs = _chain(tmp_path, sim.generate(fx.make_fixture(tmp_path)))
    waves = [[f"wave{w}_batch_{b}_{stage}" for b in ("000", "001")] for w in (0, 1) for stage in ("solve", "update")]
    assert [n for n in jobs if n.startswith("wave")] == [n for wave in waves for n in wave]
    for before, wave in zip([[], *waves], waves):
        assert all(jobs[n]["after"] == before for n in wave)


def test_nothing_is_merged_before_every_waterdepth_exists(tmp_path) -> None:
    sim.generate(fx.make_fixture(tmp_path))
    text = (tmp_path / "root" / JOBS_DIR / "gfm_generate_postprocess_and_dispatch.sbatch").read_text()
    check = text.index("check-run --waterdepths")
    assert "|| exit 1" in text[check:text.index("\n", check)]
    assert check < text.index("run postprocess") < text.index("bash ")


def test_dispatch_jobs_read_a_staged_tile_grid_and_do_not_pass_it_on(tmp_path) -> None:
    pre.generate(fx.make_fixture(tmp_path))
    sim.generate(fx.make_fixture(tmp_path / "sim"))
    for text in ((tmp_path / "root" / JOBS_DIR / "generate_jobs_and_dispatch.sbatch").read_text(),
                 (tmp_path / "sim" / "root" / JOBS_DIR / "gfm_generate_postprocess_and_dispatch.sbatch").read_text()):
        stage = text.index("stage_tile_grid_locally \"")
        assert stage < text.index("hpc/gfm_hpc.py")
        assert text.index("unset GFM_TILE_GRID_SOURCE GFM_TILE_GRID_COPY") < text.index('bash "')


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
    for tid, hop, _, _ in fx.TILES:
        fx.add_tile_outputs(tmp_path, tid, hop, ["SLR_0", "SLR_500"])
    assert list(_chain(tmp_path, sim.generate(cfg, resume=True))) == ["gfm_generate_postprocess_and_dispatch"]


def test_simulation_resume_and_tiers(tmp_path) -> None:
    cfg = fx.make_fixture(tmp_path, tiers=True)
    fx.add_sim_results(tmp_path)  # tiles 1 and 4 done, tile 2 for SLR_0 only
    jobs = _chain(tmp_path, sim.generate(cfg, resume=True))
    d = tmp_path / "root" / JOBS_DIR
    items = {n: _triples(d / f"{n}_triples.csv") for n in jobs if n.startswith("resume_wave")}
    every = [(event, slr) for event in ("RP100", "static") for slr in ("SLR_0", "SLR_500")]
    slr500 = [(event, slr) for event, slr in every if slr == "SLR_500"]

    def expected(tid: str, hop: str, stage: str, events: list) -> list[tuple[str, ...]]:
        return [(tid, event, slr, hop, stage) for event, slr in events]

    assert sorted(i for v in items.values() for i in v) == sorted(
        expected("2", "0", "solve", slr500) + expected("3", "0", "solve", every)
        # tile 1 updates from tile 2's SLR_500 first solves; tile 4 is first solved from tile 3's finals.
        + expected("1", "0", "update", slr500) + expected("2", "0", "update", slr500)
        + expected("3", "0", "update", every)
        + [i for tid in ("4", "5") for stage in ("solve", "update") for i in expected(tid, "1", stage, every)])
    assert jobs["resume_wave0_batch_000_solve"]["partition"] == "24vcpu"
    assert items["resume_wave1_batch_000_solve"] == expected("4", "1", "solve", every)
    assert jobs["resume_wave1_batch_000_solve"]["after"] == ["resume_wave0_batch_000_update",
                                                            "resume_wave0_batch_001_update"]


def test_hops_from_two_up_share_one_job_and_large_tiles_start_first(tmp_path) -> None:
    cfg = fx.make_fixture(tmp_path, n_nodes=1)
    _write_grid(tmp_path, [(1, 0, 5.0, (0.0, 0.0, 1.0, 1.0)), (2, 0, 50.0, (5.0, 5.0, 6.0, 6.0)),
                           (4, 1, 9.0, (1.0, 0.0, 2.0, 1.0)), (5, 2, 9.0, (2.0, 0.0, 3.0, 1.0)),
                           (6, 3, 9.0, (3.0, 0.0, 4.0, 1.0))])
    jobs = _chain(tmp_path, sim.generate(cfg))
    d = tmp_path / "root" / JOBS_DIR
    assert [n for n in jobs if n.startswith("wave")] == [
        "wave0_batch_000_solve", "wave0_batch_000_update", "wave1_batch_000_solve", "wave1_batch_000_update",
        "wave2_batch_000"]
    assert [r[0] for r in _triples(d / "wave0_batch_000_solve_triples.csv")][::4] == ["2", "1"]
    # Both stages of hops 2 and 3 in one job; run_simulation_batch.py orders them by hop, then stage.
    assert [(r[0], r[3], r[4]) for r in _triples(d / "wave2_batch_000_triples.csv")][::4] == [
        ("5", "2", "solve"), ("6", "3", "solve"), ("5", "2", "update"), ("6", "3", "update")]
    assert jobs["wave2_batch_000"]["after"] == ["wave1_batch_000_update"]


def test_resume_solves_again_a_hop1_tile_seeded_from_an_older_lower_hop_final(tmp_path) -> None:
    import os

    cfg = fx.make_fixture(tmp_path)
    _write_grid(tmp_path, [(1, 0, 1.0, (0.0, 0.0, 1.0, 1.0)), (4, 1, 1.0, (1.0, 0.0, 2.0, 1.0))])
    fx.add_tile_outputs(tmp_path, 1, 0, ["SLR_0", "SLR_500"])
    fx.add_tile_outputs(tmp_path, 4, 1, ["SLR_0", "SLR_500"])
    # Tile 1's RP100 SLR_0 and static SLR_500 finals written again afterwards: tile 4's were seeded from the old ones.
    newer = (fx.STAGE_MTIMES[(1, "update")] + 1,) * 2
    os.utime(tmp_path / "root" / fx.RUN_ROOT / "model_outputs" / "1" / "results" / "waterdepth_RP100_SLR_0.tif", newer)
    os.utime(tmp_path / "root" / fx.RUN_ROOT / "model_outputs" / "1" / "results" / "static_waterdepth_SLR_500.tif", newer)
    jobs = _chain(tmp_path, sim.generate(cfg, resume=True))
    assert [n for n in jobs if n.startswith("resume_wave")] == ["resume_wave1_batch_000_solve",
                                                                "resume_wave1_batch_000_update"]
    assert _items(tmp_path, jobs, "resume_wave") == [
        ("4", "RP100", "SLR_0", "1", "solve"), ("4", "static", "SLR_500", "1", "solve"),
        ("4", "RP100", "SLR_0", "1", "update"), ("4", "static", "SLR_500", "1", "update")]


def test_resume_updates_again_the_same_hop_partners_of_a_newer_first_solve(tmp_path) -> None:
    import os

    cfg = fx.make_fixture(tmp_path)
    for tid, hop, _, _ in fx.TILES:
        fx.add_tile_outputs(tmp_path, tid, hop, ["SLR_0", "SLR_500"])
    # Tile 2's first solve written after the hop-0 updates: tiles 1 and 2 update again, so tile 5
    # (one hop up from 2) is solved and updated again; tiles 3 and 4 are untouched.
    newer = (fx.STAGE_MTIMES[(1, "update")] + 1,) * 2
    os.utime(tmp_path / "root" / fx.RUN_ROOT / "model_outputs" / "2" / "results" / "solve" / "waterdepth_RP100_SLR_0.tif",
             newer)
    jobs = _chain(tmp_path, sim.generate(cfg, resume=True))
    assert _items(tmp_path, jobs, "resume_wave") == [
        ("1", "RP100", "SLR_0", "0", "update"), ("2", "RP100", "SLR_0", "0", "update"),
        ("5", "RP100", "SLR_0", "1", "solve"), ("5", "RP100", "SLR_0", "1", "update")]
    assert jobs["resume_wave1_batch_000_solve"]["after"] == ["resume_wave0_batch_000_update",
                                                            "resume_wave0_batch_001_update"]


def test_resume_runs_only_the_update_of_an_event_whose_first_solve_is_current(tmp_path) -> None:
    cfg = fx.make_fixture(tmp_path)
    for tid, hop, _, _ in fx.TILES:
        fx.add_tile_outputs(tmp_path, tid, hop, ["SLR_0", "SLR_500"])
    (tmp_path / "root" / fx.RUN_ROOT / "model_outputs" / "3" / "results" / "static_waterdepth_SLR_0.tif").unlink()
    jobs = _chain(tmp_path, sim.generate(cfg, resume=True))
    assert _items(tmp_path, jobs, "resume_wave") == [  # and tile 4, one hop up, from its new final depth
        ("3", "static", "SLR_0", "0", "update"), ("4", "static", "SLR_0", "1", "solve"),
        ("4", "static", "SLR_0", "1", "update")]


def test_a_packed_profile_without_cores_takes_the_default_profiles() -> None:
    hpc_cfg = {"account": "", "n_nodes": 1, "wave_tiers": [],
               "wave_packing": {"solve_minutes": 6.0, "target_hours": 1.0, "profile": "packed"},
               "profiles": {"default": {"partition": "p", "time": "0-01:00:00", "mem": "8G", "cpus_per_task": 8},
                            "packed": {"cpus_per_task": None}}}
    batches, profile, resources = sim._wave_batches(0, 160, 160, hpc_cfg)
    assert (batches, profile, resources) == (sim.packed_batch_count(160, 160, hpc_cfg["wave_packing"], 8), "packed", None)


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
    # wave 0: 3 tiles x 2 solves x 2 h / (4 cores x 1 h) -> 3 jobs per stage; wave 1: 2 tiles -> 2 jobs per stage
    assert sorted(waves) == sorted(f"wave{w}_batch_{b:03d}_{stage}" for w, n in ((0, 3), (1, 2)) for b in range(n)
                                   for stage in ("solve", "update"))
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
    chunks = [{line.split("exposure_fractions_")[1][:7] for line in (d / f"{n}_targets.txt").read_text().split()}
              for n in chunk_jobs]
    assert chunks[0].isdisjoint(chunks[1]) and chunks[0] | chunks[1] == {"N00E000", "N00E005", "N00E010", "N05E000"}
    assert jobs["exposure_pass1_batch_000"]["after"] == chunk_jobs
    assert jobs["exposure_reduce_write"]["after"] == ["exposure_pass2_batch_000", "exposure_pass2_batch_001"]
    assert jobs["flood_totals_and_plots"]["after"] == ["exposure_reduce_write"]
    assert jobs["flood_totals_and_plots"]["cpus_per_task"] == 24
    pass1 = (d / "exposure" / "exposure_pass1_batch_000.sbatch").read_text()
    assert 'stage_configfile_locally' in pass1 and '--config "$LOCAL_CONFIGFILE"' in pass1


def test_postprocess_four_phases_chain(tmp_path) -> None:
    jobs = _chain(tmp_path, post.generate(fx.make_fixture(tmp_path, n_nodes=5)))
    phase = {p: [n for n in jobs if n.startswith(f"postprocess_postprocess_{p}_")]
             for p in ("merge", "exposure_grid", "design", "exposure_fractions")}
    assert all(phase.values())
    assert all(jobs[n]["after"] == phase["merge"] for n in phase["exposure_grid"])
    assert all(jobs[n]["after"] == phase["exposure_grid"] for n in phase["design"])
    assert all(jobs[n]["after"] == phase["design"] for n in phase["exposure_fractions"])
    assert jobs["exposure_pass1_batch_000"]["after"] == phase["exposure_fractions"]


def test_postprocess_batches_may_not_rebuild_tile_results(tmp_path) -> None:
    from snakemake import get_argument_parser

    post.generate(fx.make_fixture(tmp_path, n_nodes=5))
    batch = (tmp_path / "root" / JOBS_DIR / "postprocess_postprocess_merge_batch_000.sbatch").read_text()
    line = next(x for x in batch.splitlines() if "-m snakemake" in x)
    argv = shlex.split(line.split("-m snakemake", 1)[1].replace('"${TARGETS[@]}"', "a.tif b.tif"))
    args = get_argument_parser().parse_args([a.replace("$SLURM_CPUS_PER_TASK", "1") for a in argv])
    assert args.target == ["a.tif", "b.tif"]
    assert "merge_chunk" in args.allowed_rules and set(args.allowed_rules) == set(post.postprocessing_rules())
    assert not {"run_eikonal", "extract_dem", "extract_tile_geometry"} & set(args.allowed_rules)


def test_simulation_solve_timeout_from_config(tmp_path) -> None:
    sim.generate(fx.make_fixture(tmp_path / "a"))
    assert "--timeout-min 20 " in (tmp_path / "a" / "root" / JOBS_DIR / "wave0_batch_000_solve.sbatch").read_text()
    sim.generate(fx.make_fixture(tmp_path / "b", overrides={"hpc": {"solve_timeout_min": 120}}))
    assert "--timeout-min 120 " in (tmp_path / "b" / "root" / JOBS_DIR / "wave0_batch_000_update.sbatch").read_text()


def test_exposure_standalone(tmp_path) -> None:
    cfg = fx.make_fixture(tmp_path)
    ff = tmp_path / "root" / fx.RUN_ROOT / "merged_results" / "chunks" / "exposure_fractions"
    ff.mkdir(parents=True)
    for cid in ("N00E000", "N05E000"):
        (ff / f"exposure_fractions_{cid}_RP100_SLR_0.tif").write_bytes(b"x")
        (ff.parent / f"exposure_population_grid_{cid}.tif").write_bytes(b"x")
    jobs = _chain(tmp_path, exposure.generate(cfg))
    assert len(jobs) == 6 and jobs["exposure_pass1_batch_000"]["after"] == []



def test_exposure_dispatch_replaces_the_previous_dispatchs_parts(tmp_path) -> None:
    import yaml

    cfg = fx.make_fixture(tmp_path, n_nodes=3)
    ff = tmp_path / "root" / fx.RUN_ROOT / "merged_results" / "chunks" / "exposure_fractions"
    ff.mkdir(parents=True)
    for cid in ("N00E000", "N05E000", "N00E005"):
        (ff / f"exposure_fractions_{cid}_RP100_SLR_0.tif").write_bytes(b"x")
        (ff.parent / f"exposure_population_grid_{cid}.tif").write_bytes(b"x")
    d = tmp_path / "root" / JOBS_DIR / "exposure"
    exposure.generate(cfg)
    for b in ("000", "001", "002"):  # the first dispatch's outputs
        (d / f"pass1_batch_{b}.json").write_text("{}")
        (d / f"pass2_batch_{b}.pkl").write_bytes(b"x")
    (d / "shares_by_intensity.json").write_text("{}")
    local = cfg.parent / "config_local.yml"
    values = yaml.safe_load(local.read_text())
    values["hpc"]["n_nodes"] = 2
    local.write_text(yaml.safe_dump(values))
    exposure.generate(cfg)
    assert sorted(q.name for q in d.glob("batch_*_chunks.txt")) == ["batch_000_chunks.txt", "batch_001_chunks.txt"]
    assert not list(d.glob("pass*_batch_*")) and not (d / "shares_by_intensity.json").exists()
    for name, suffix in (("exposure_reduce_shares", "json"), ("exposure_reduce_write", "pkl")):
        text = (d / f"{name}.sbatch").read_text()
        assert "batch_001." + suffix in text and "batch_002" not in text and "*" not in text.split("--parts")[1]


def _sfincs_run(tmp_path: Path, **kw) -> tuple[Path, dict[str, dict]]:
    cfg = fx.make_fixture(tmp_path)
    base = fx.add_sfincs_calibration(tmp_path)
    args = Namespace(**{**dict(config=str(cfg), base_dir_name=base.name, n_jobs=2, max_lanes=1, time_margin=1.5,
                               post=True, submit=False, profile_set=[],
                               uniform_rates_m_per_km=None, friction_scale_factors=None), **kw})
    return base, _chain(tmp_path, sfincs.cmd_run(args))


def test_sfincs_run_lpt_and_post(tmp_path) -> None:
    base, jobs = _sfincs_run(tmp_path, profile_set=["sfincs_post.mem=120G"])
    assert list(jobs) == ["cal_final_000", "cal_final_001", "cal_post_sweep"]
    out = base / "_jobs" / "tiles"
    assert [(out / f"tiles_00{j}.txt").read_text().split() for j in (0, 1)] == [["3"], ["1", "2"]]
    assert jobs["cal_post_sweep"]["after"] == ["cal_final_000", "cal_final_001"]
    assert jobs["cal_post_sweep"]["mem"] == "120G"
    analysis = (out / "post_models_sweep.sbatch").read_text()
    steps = ["run_calibration_sweep_analysis.py", "exposure_depth_pass.py select --config",
             "exposure_depth_pass.py pass --all-tiles", "exposure_depth.py report --all-tiles"]
    assert [analysis.index(s) for s in steps] == sorted(analysis.index(s) for s in steps)
    assert "--fsf" not in analysis
    assert f'--config "{fx.LINUX_ROOT}/{base.name}/resolved_config.yml" --base-dir-name "{base.name}"' in analysis
    # The analysis computes the tile drivers on the post job's own cores.
    assert "--shard" not in analysis and "dedup" not in analysis
    final = (out / "final_000.sbatch").read_text()
    assert "SFINCS_THREADS" not in final and THREAD_ENV in final  # run_final_tile.sh: the job's cores
    for var in ("GFM_DATA_ROOT", "GFM_CODE_ROOT", "CONTAINER_CMD", "SFINCS_IMAGE", "SFINCS_TIMEOUT_S"):
        assert f"export {var}=" in final
    # The tiles run the job's node-local copy of the code, not the checkout a pull may change.
    assert f'stage_code_locally "{fx.LINUX_CODE}" || exit 1' in final and "stage_code_locally() {" in final
    assert final.index("stage_code_locally \"") < final.index('cd "$GFM_CODE_ROOT/sfincs_tiles"') < final.index("while read")
    assert 'bash "$GFM_CODE_ROOT/sfincs_tiles/run_final_tile.sh" "$TILE"' in final
    assert f'done < "{fx.LINUX_ROOT}/{base.name}/_jobs/tiles/tiles_000.txt"' in final


# Stand-ins for the steps of a generated job: an interpreter logs "<script> <first arg>" to $STEP_LOG and
# fails where that matches the glob $FAIL, the analysis writing $SELECTION first; run_final_tile.sh marks its tile done, failed ($FAILED_TILES)
# or nothing ($DEAD_TILES: a tile that died before recording its failure).
JOB_STUBS = r"""
cd() { :; }
py_step() {
  echo "$1 $2" >> "$STEP_LOG"
  if [[ "$1" == run_calibration_sweep_analysis.py && -n "$SELECTION" ]]; then
    echo "{}" > "$SELECTION" && touch -d "@$(( $(date +%s) + 60 ))" "$SELECTION"
  fi
  [[ -z "$FAIL" || "$1 $2" != $FAIL ]]
}
bash() {
  local out="$GFM_DATA_ROOT/$BASE_DIR_NAME/$2/outputs"
  mkdir -p "$out"
  case " $DEAD_TILES " in *" $2 "*) return 0 ;; esac
  case " $FAILED_TILES " in *" $2 "*) echo x > "$out/calibration_run.failed"; return 0 ;; esac
  echo x > "$out/calibration_run.done"
}
"""


def _run_job(script: Path, tmp_path: Path, fail: str = "", failed_tiles: str = "",
             dead_tiles: str = "", selection: Path | None = None) -> tuple[int, list[str], str]:
    """Run a generated job script in bash on the local fixture; return its exit code, steps run and stderr."""
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on PATH")
    text = (script.read_text().replace(fx.LINUX_ROOT, (tmp_path / "root").as_posix())
            .replace("stage_code_locally() {", 'stage_code_locally() { export GFM_CODE_ROOT="$1"; }\n_staged_code() {')
            .replace(f'export GFM_PY="{fx.GFM_PY}"', "export GFM_PY=py_step")
            .replace(f'export SFINCS_PY="{fx.SFINCS_PY}"', "export SFINCS_PY=py_step"))
    log = tmp_path / "steps.log"
    log.unlink(missing_ok=True)
    env = {**os.environ, "STEP_LOG": log.as_posix(), "FAIL": fail, "FAILED_TILES": failed_tiles,
           "DEAD_TILES": dead_tiles, "SLURM_JOB_ID": "1", "SELECTION": selection.as_posix() if selection else ""}
    res = subprocess.run([bash, "-c", JOB_STUBS + text], env=env, capture_output=True, text=True)
    return res.returncode, log.read_text().splitlines() if log.exists() else [], res.stderr


def test_sfincs_tile_job_fails_after_its_loop_when_a_tile_is_not_done(tmp_path) -> None:
    base, _ = _sfincs_run(tmp_path)
    final = base / "_jobs" / "tiles" / "final_001.sbatch"  # tiles 1 and 2

    def outcome(**kw) -> tuple[int, str, dict[str, list[str]]]:
        for t in ("1", "2"):
            shutil.rmtree(base / t, ignore_errors=True)
        rc, _, err = _run_job(final, tmp_path, **kw)
        return rc, err, {t: sorted(p.name for p in (base / t / "outputs").iterdir()) for t in ("1", "2")}

    rc, err, markers = outcome()
    assert rc == 0 and markers == {"1": ["calibration_run.done"], "2": ["calibration_run.done"]}, err
    rc, err, markers = outcome(failed_tiles="1")
    assert rc == 1 and "tile(s) not done: 1 " in err and markers["2"] == ["calibration_run.done"]  # loop went on
    rc, err, _ = outcome(dead_tiles="2")
    assert rc == 1 and "tile(s) not done: 2 " in err


def test_sfincs_tile_job_fails_without_running_a_tile_when_its_tile_list_is_missing(tmp_path) -> None:
    base, _ = _sfincs_run(tmp_path)
    jobs = base / "_jobs" / "tiles"
    for t in ("1", "2"):
        shutil.rmtree(base / t, ignore_errors=True)
    (jobs / "tiles_001.txt").unlink()  # tiles 1 and 2
    rc, _, err = _run_job(jobs / "final_001.sbatch", tmp_path)
    assert rc == 1 and "tiles_001.txt is missing or empty" in err
    assert not (base / "1").exists() and not (base / "2").exists()


def test_sfincs_post_jobs_run_every_step_and_fail_at_the_end_when_one_failed(tmp_path) -> None:
    base, _ = _sfincs_run(tmp_path)
    post = base / "_jobs" / "tiles" / "post_models_sweep.sbatch"
    every = ["check_calibration_progress.py --config", "run_calibration_sweep_analysis.py --config",
             "exposure_depth_pass.py select", "exposure_depth_pass.py pass", "exposure_depth.py report"]
    selection = base / "_analysis" / "variant_selection.json"
    assert _run_job(post, tmp_path, selection=selection)[:2] == (0, every)
    for fail in ("check_calibration_progress.py*", "exposure_depth_pass.py select", "exposure_depth.py report"):
        assert _run_job(post, tmp_path, fail=fail, selection=selection)[:2] == (1, every), fail
    # The exposure/depth steps read the analysis's variant_selection.json: they run when the analysis
    # wrote it, also when it failed afterwards (a figure), and not on an earlier run's.
    analysis = "run_calibration_sweep_analysis.py*"
    assert _run_job(post, tmp_path, fail=analysis, selection=selection)[:2] == (1, every)
    os.utime(selection, (0, 0))
    rc, steps, err = _run_job(post, tmp_path, fail=analysis)
    assert (rc, steps) == (1, every[:2]) and "exposure/depth steps skipped" in err

    sfincs.cmd_post(Namespace(config=str(tmp_path / "config" / "config.yml"), base_dir_name=base.name,
                              submit=False, profile_set=[], rescore=True))
    rescored = ["compute_calibration_result.py --config", *every]
    assert _run_job(post, tmp_path, selection=selection)[:2] == (0, rescored)
    assert _run_job(post, tmp_path, fail="compute_calibration_result.py*", selection=selection)[:2] == (1, rescored)


def test_sfincs_post_reruns_the_drivers_and_the_analysis_only(tmp_path) -> None:
    cfg = fx.make_fixture(tmp_path)
    base = fx.add_sfincs_calibration(tmp_path)
    args = Namespace(config=str(cfg), base_dir_name=base.name, submit=False, profile_set=[], rescore=False)
    jobs = _chain(tmp_path, sfincs.cmd_post(args))
    out = base / "_jobs" / "tiles"
    scripts = "".join(f.read_text() for f in out.glob("post_*.sbatch"))
    assert list(jobs) == ["cal_post_sweep"]
    assert "compute_calibration_result.py" not in scripts and "dedup" not in scripts


def test_sfincs_post_rescore_scores_every_tile_before_the_analysis(tmp_path) -> None:
    cfg = fx.make_fixture(tmp_path)
    base = fx.add_sfincs_calibration(tmp_path)
    args = Namespace(config=str(cfg), base_dir_name=base.name, submit=False, profile_set=[], rescore=True)
    assert list(_chain(tmp_path, sfincs.cmd_post(args))) == ["cal_post_sweep"]
    post = (base / "_jobs" / "tiles" / "post_models_sweep.sbatch").read_text()
    rescore = post.index("compute_calibration_result.py")
    assert post[rescore:].splitlines()[0].endswith(f'--base-dir-name "{base.name}" || rc=1') and "--shard" not in post
    assert rescore < post.index("run_calibration_sweep_analysis.py")


def test_snakemake_jobs_keep_the_shared_tile_grid_and_the_profile_triggers(tmp_path) -> None:
    # A per-job tile grid path in the config would differ in every job's inputs and params, so
    # Snakemake's params/input triggers (profiles/default) would rerun everything.
    for name, generate in (("pre", pre.generate), ("post", post.generate), ("sim", sim.generate)):
        generate(fx.make_fixture(tmp_path / name))
        scripts = list((tmp_path / name / "root" / JOBS_DIR).glob("*.sbatch"))
        assert scripts
        for script in scripts:
            text = script.read_text()
            assert "--rerun-triggers" not in text and '["tile_grid"]["path"] =' not in text, script.name
            assert "LOCAL_TILE_GRID" not in text, script.name


def test_tile_grid_staging_reads_the_source_size_on_every_attempt(tmp_path) -> None:
    from hpc_common import stage_tile_grid_lines

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on PATH")
    seed, shared = tmp_path / "seed.gpkg", tmp_path / "shared.gpkg"
    seed.write_bytes(b"x" * 100)
    # The shared copy turns up while the first attempt waits: a blip that hid it.
    script = "\n".join(stage_tile_grid_lines()).replace('sleep "$delay"', f'cp "{seed.as_posix()}" "$src"')
    res = subprocess.run([bash, "-c", f'{script}\nstage_tile_grid_locally "{shared.as_posix()}" && echo staged'],
                         env={**os.environ, "TMPDIR": (tmp_path / "node").as_posix()}, capture_output=True, text=True)
    assert res.stdout.strip() == "staged", res.stderr


def test_a_wave_tier_without_hops_is_an_error() -> None:
    with pytest.raises(KeyError, match="hops"):
        sim._resolve_wave_tier(0, [{"n_nodes": 2, "partition": "24vcpu"}])


def test_staged_tile_grid_is_read_in_place_of_the_shared_one(tmp_path, monkeypatch) -> None:
    import geopandas as gpd
    from shapely.geometry import box

    from hpc_common import stage_tile_grid_lines
    from tiles import load_tile_grid

    shared, other = tmp_path / "shared.gpkg", tmp_path / "other.gpkg"
    for path, tile_id in ((shared, 1), (other, 3)):
        gpd.GeoDataFrame({"tile_id": [tile_id]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326").to_file(path)
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on PATH")
    script = "\n".join([*stage_tile_grid_lines(), f'stage_tile_grid_locally "{shared.as_posix()}" || exit 1',
                        'echo "$GFM_TILE_GRID_SOURCE"',
                        # Git Bash on Windows prints its TMPDIR as /tmp/...: the Windows path for Python.
                        'cygpath -m "$GFM_TILE_GRID_COPY" 2>/dev/null || echo "$GFM_TILE_GRID_COPY"'])
    res = subprocess.run([bash, "-c", script], env={**os.environ, "TMPDIR": (tmp_path / "node").as_posix()},
                         capture_output=True, text=True, check=True)
    source, copy = res.stdout.split("\n")[:2]
    assert source == shared.as_posix() and Path(copy).read_bytes() == shared.read_bytes()
    Path(copy).unlink()  # to_file into an existing gpkg adds a layer
    gpd.GeoDataFrame({"tile_id": [2]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326").to_file(copy)
    monkeypatch.setenv("GFM_TILE_GRID_SOURCE", source)
    monkeypatch.setenv("GFM_TILE_GRID_COPY", copy)
    assert load_tile_grid(shared)["tile_id"].tolist() == [2]
    assert load_tile_grid(other)["tile_id"].tolist() == [3]


def test_each_interpreter_runs_with_its_own_envs_proj_and_gdal_data() -> None:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on PATH")
    root = f"/tmp/gfm_env_data_{os.getpid()}"
    cfg = {"python": {"gfm": f"{root}/envs/gfm/bin/python", "sfincs": f"{root}/envs/sfincs/bin/python"},
           "job_env": ["unset PROJ_LIB PROJ_DATA GDAL_DATA"]}  # a site line cannot undo them
    fake = 'echo "$1 $PROJ_DATA $GDAL_DATA"'
    script = "\n".join([
        "set -euo pipefail",
        *(f'mkdir -p {root}/envs/{e}/bin && printf \'#!/bin/bash\\n{fake}\\n\' > {root}/envs/{e}/bin/python'
          f' && chmod +x {root}/envs/{e}/bin/python' for e in ("gfm", "sfincs")),
        *env_lines(cfg, "sfincs"),
        '"$GFM_PY" gfm', '"$SFINCS_PY" sfincs', 'echo "job $PROJ_DATA"', f"rm -rf {root} \"$GFM_ENV_BIN\""])
    res = subprocess.run([bash, "-c", script], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert res.stdout.splitlines() == [
        f"gfm {root}/envs/gfm/share/proj {root}/envs/gfm/share/gdal",
        f"sfincs {root}/envs/sfincs/share/proj {root}/envs/sfincs/share/gdal",
        f"job {root}/envs/sfincs/share/proj"]


def test_staged_code_holds_the_tracked_files_and_configs_and_not_later_edits(tmp_path) -> None:
    bash, git = shutil.which("bash"), shutil.which("git")
    if bash is None or git is None:
        pytest.skip("no bash or git on PATH")
    from hpc_common import stage_code_lines

    repo = tmp_path / "code"
    (repo / "snakemake_workflow" / "config").mkdir(parents=True)
    (repo / "sfincs_tiles").mkdir()
    (repo / "sfincs_tiles" / "step.py").write_text("v1\n")
    (repo / "snakemake_workflow" / "config" / "config.yml").write_text("a: 1\n")
    (repo / "notes.txt").write_text("untracked\n")
    subprocess.run([git, "init", "-q", str(repo)], check=True)
    subprocess.run([git, "-C", str(repo), "add", "sfincs_tiles", "snakemake_workflow"], check=True)
    (repo / "snakemake_workflow" / "config" / "config_hpc.yml").write_text("site: 1\n")  # gitignored on the HPC
    script = "\n".join(["set -euo pipefail", *stage_code_lines(), f'export TMPDIR="{tmp_path.as_posix()}"',
                        f'stage_code_locally "{repo.as_posix()}"', f'echo v2 > "{repo.as_posix()}/sfincs_tiles/step.py"',
                        'cd "$GFM_CODE_ROOT" && find . -type f | sort && cat sfincs_tiles/step.py'])
    res = subprocess.run([bash, "-c", script], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert res.stdout.split() == ["./sfincs_tiles/step.py", "./snakemake_workflow/config/config.yml",
                                  "./snakemake_workflow/config/config_hpc.yml", "v1"]
