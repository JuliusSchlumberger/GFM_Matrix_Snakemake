"""The HPC harness: sbatch arguments, core counts, budgeted release, dependencies, site values, plans."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "hpc"))
import harness  # noqa: E402
from harness import Controller, enqueue, job_cores, load_tasks, parse_dependency, split_sbatch_args  # noqa: E402

SITE = {"paths": {"code_root": "/code"},
        "hpc": {"state_root": "/state/", "account": "",
                "profiles": {"default": {"partition": "1vcpu", "time": "1-00:00:00", "mem": "7G", "cpus_per_task": 1},
                             "post": {"partition": "4vcpu", "cpus_per_task": 4, "mem": "30G"}}}}


def _script(tmp_path: Path, name: str, partition: str, cpus: int = 1) -> Path:
    p = tmp_path / name
    p.write_text(f"#!/bin/bash\n#SBATCH --partition={partition}\n#SBATCH --cpus-per-task={cpus}\n\necho hi\n")
    return p


def test_split_sbatch_args() -> None:
    opts, script, rest = split_sbatch_args(["--parsable", "--dependency=afterany:1:2", "-p", "4vcpu", "job.sbatch", "x"])
    assert opts == {"--parsable": True, "--dependency": "afterany:1:2", "--partition": "4vcpu"}
    assert (script, rest) == ("job.sbatch", ["x"])


def test_job_cores_counts_the_partition_node() -> None:
    assert job_cores({"--partition": "24vcpu", "--cpus-per-task": "1"}, {}) == 24
    assert job_cores({"--partition": "4vcpu", "--cpus-per-task": "4"}, {}) == 4
    assert job_cores({"--partition": "big", "--cpus-per-task": "8", "--ntasks": "2"}, {}) == 16
    assert job_cores({"--partition": "big"}, {"big": 32}) == 32


def test_parse_dependency() -> None:
    assert parse_dependency("afterok:1:2,afterany:3") == [("afterok", ["1", "2"]), ("afterany", ["3"])]


def _controller(tmp_path: Path, max_cores: int) -> Controller:
    plan = {"name": "t", "max_cores": max_cores, "state_dir": tmp_path / "state", "steps": [{"id": "s", "run": "true"}]}
    return Controller(plan, None, False, 0)


def test_release_respects_the_budget_and_translates_dependencies(tmp_path, monkeypatch) -> None:
    ctl = _controller(tmp_path, 10)
    q = ctl.queue_dir
    small = _script(tmp_path, "small.sbatch", "4vcpu", 4)
    a = enqueue(["--parsable", str(small)], q, "s", {})
    b = enqueue(["--parsable", str(small)], q, "s", {})
    c = enqueue(["--parsable", f"--dependency=afterany:{a}:{b}", str(small)], q, "s", {})
    d = enqueue(["--parsable", f"--dependency=afterok:{a}", str(small)], q, "s", {})
    submitted = []
    monkeypatch.setattr(harness, "submit", lambda t, dep: submitted.append((t.id, dep)) or str(100 + len(submitted)))

    ctl.release(load_tasks(q))
    assert [s[0] for s in submitted] == [a, b]  # 8 of 10 cores; c and d wait on them

    tasks = {t.id: t for t in load_tasks(q)}
    tasks[a].state, tasks[b].state = "FAILED", "COMPLETED"
    for t in (tasks[a], tasks[b]):
        harness.save_task(t, q)
    ctl.release(load_tasks(q))
    assert submitted[-1] == (c, None)  # afterany met by ended jobs: submitted with no dependency left
    assert {t.id: t.state for t in load_tasks(q)}[d] == "DEP_NEVER"  # afterok on a failed job


def test_too_big_job_is_refused(tmp_path, monkeypatch) -> None:
    ctl = _controller(tmp_path, 10)
    big = _script(tmp_path, "big.sbatch", "24vcpu")
    tid = enqueue([str(big)], ctl.queue_dir, "s", {})
    monkeypatch.setattr(harness, "submit", lambda t, dep: "1")
    ctl.release(load_tasks(ctl.queue_dir))
    assert {t.id: t.state for t in load_tasks(ctl.queue_dir)}[tid] == "TOO_BIG"


def test_step_is_done_once_its_command_and_jobs_end(tmp_path, monkeypatch) -> None:
    ctl = _controller(tmp_path, 10)
    ctl.states["s"] = {"status": "running", "job_task": "x"}
    small = _script(tmp_path, "small.sbatch", "1vcpu")
    tid = enqueue([str(small)], ctl.queue_dir, "s", {})
    tasks = load_tasks(ctl.queue_dir)
    tasks[0].id = "x"
    tasks[0].state = "RUNNING"
    ctl.update_steps(tasks)
    assert ctl.states["s"]["status"] == "running"
    tasks[0].state = "COMPLETED"
    ctl.update_steps(tasks)
    assert ctl.states["s"]["status"] == "done" and tid


def test_restart_keeps_following_a_step_whose_command_ended(tmp_path) -> None:
    plan = {"name": "t", "max_cores": 4, "state_dir": tmp_path / "state",
            "steps": [{"id": "ended", "run": "true"}, {"id": "cut", "run": "true"}]}
    plan["state_dir"].mkdir()
    harness.save_step_states(plan, {"ended": {"status": "running", "command_rc": 0},
                                    "cut": {"status": "running"}})
    ctl = Controller(plan, None, False, 0)
    assert (ctl.states["ended"]["status"], ctl.states["cut"]["status"]) == ("running", "interrupted")
    tid = enqueue([str(_script(tmp_path, "j.sbatch", "1vcpu"))], ctl.queue_dir, "ended", {})
    tasks = load_tasks(ctl.queue_dir)
    ctl.update_steps(tasks)
    assert ctl.states["ended"]["status"] == "running"  # its job is still queued
    tasks[0].state = "COMPLETED"
    ctl.update_steps(tasks)
    assert ctl.states["ended"]["status"] == "done" and tid


def test_a_retried_step_counts_only_its_new_jobs(tmp_path, capsys) -> None:
    ctl = _controller(tmp_path, 10)
    script = str(_script(tmp_path, "j.sbatch", "1vcpu"))
    enqueue([script], ctl.queue_dir, "s", {})
    old = load_tasks(ctl.queue_dir)[0]
    old.state = "FAILED"
    harness.save_task(old, ctl.queue_dir)
    ctl.states["s"] = {"status": "running", "command_rc": 0, "started": old.queued_at + 1}
    new = harness.Task(id="new", step="s", argv=[script], cwd=".", env={}, cores=1,
                       queued_at=old.queued_at + 2, state="COMPLETED")
    harness.save_task(new, ctl.queue_dir)
    ctl.update_steps(load_tasks(ctl.queue_dir))
    assert ctl.states["s"]["status"] == "done"  # the earlier attempt's failure does not count
    harness.save_step_states(ctl.plan, ctl.states)
    harness.print_status(ctl.plan)
    assert "COMPLETED 1  (previous runs: FAILED 1)" in capsys.readouterr().out


def _two_step_plan(tmp_path: Path) -> dict:
    return {"name": "t", "max_cores": 4, "state_dir": tmp_path / "state",
            "steps": [{"id": "a", "run": "true"}, {"id": "b", "after": ["a"], "run": "true"},
                      {"id": "c", "run": "true"}]}


def test_a_failed_job_fails_its_step_and_stops_the_dependants(tmp_path, monkeypatch, capsys) -> None:
    ctl = Controller(_two_step_plan(tmp_path), None, False, 0)
    script = _script(tmp_path, "wave.sbatch", "1vcpu")
    ctl.states["a"] = {"status": "running", "command_rc": 0, "started": 0.0}
    for state, task_id in (("COMPLETED", "1"), ("FAILED", "2")):
        harness.save_task(harness.Task(id=task_id, step="a", argv=[str(script)], cwd=".", env={}, cores=1, queued_at=1.0,
                                       state=state, real_id=f"90{task_id}"), ctl.queue_dir)
    ctl.update_steps(load_tasks(ctl.queue_dir))
    assert ctl.states["a"]["status"] == "failed" and ctl.states["a"]["n_failed_jobs"] == 1
    out = capsys.readouterr().out
    assert "wave.sbatch FAILED job 902" in out and "retry --plan <plan> a" in out and "job 901" not in out
    started = []
    monkeypatch.setattr(ctl, "start_step", lambda s: started.append(s["id"]))
    ctl.start_ready_steps()
    assert started == ["c"]  # b waits on the failed step; c does not depend on it
    assert harness.waiting_on(ctl.plan, ctl.states, {"a"}) == ["b"]


class _Ended:
    """A launcher command that has ended with `rc`."""

    def __init__(self, rc: int):
        self.rc = rc

    def poll(self) -> int:
        return self.rc


def _resume_plan(tmp_path: Path) -> dict:
    return {"name": "t", "max_cores": 4, "state_dir": tmp_path / "state",
            "steps": [{"id": "a", "run": "submit_all", "resume": "submit_missing"},
                      {"id": "b", "after": ["a"], "run": "true"}]}


def _launches(monkeypatch, rc: int = 0) -> list[str]:
    # Launcher commands end at once with `rc`; returns the scripts they started.
    scripts = []
    monkeypatch.setattr(harness.subprocess, "Popen", lambda argv, **kw: scripts.append(argv[-1]) or _Ended(rc))
    return scripts


def _attempt_ended(ctl: Controller, step: str, *states: str) -> None:
    # Jobs queued by the step's current attempt, ended in `states`.
    started = ctl.states[step]["started"]
    for k, state in enumerate(states):
        harness.save_task(harness.Task(id=f"{step}{int(started)}{k}", step=step, argv=["wave.sbatch"], cwd=".", env={},
                                       cores=1, queued_at=started + 1 + k, state=state, real_id=f"9{k}"), ctl.queue_dir)


def test_a_step_whose_job_timed_out_runs_its_resume_command_once(tmp_path, monkeypatch, capsys) -> None:
    ctl = Controller(_resume_plan(tmp_path), None, False, 0)
    scripts = _launches(monkeypatch)
    ctl.start_step(ctl.plan["steps"][0])
    ctl.states["a"]["started"] = 1000.0  # its jobs come after it, the resume after them
    _attempt_ended(ctl, "a", "COMPLETED", "TIMEOUT", "FAILED")  # a wave out of time, the check after it failed
    ctl.update_steps(load_tasks(ctl.queue_dir))
    st = ctl.states["a"]
    assert (st["status"], st["command"]) == ("running", "resume") and scripts[-1].endswith("submit_missing")
    assert "1 job(s) cut off (time limit, node failure or preemption); resuming it once" in capsys.readouterr().out
    _attempt_ended(ctl, "a", "TIMEOUT")
    ctl.update_steps(load_tasks(ctl.queue_dir))
    assert ctl.states["a"]["status"] == "failed" and len(scripts) == 2  # a second timeout: no third attempt
    assert "retry --plan <plan> a (its resume command)" in capsys.readouterr().out
    ctl.start_ready_steps()
    assert ctl.states["b"]["status"] == "pending" and len(scripts) == 2


def test_a_node_failure_or_preemption_resumes_the_step_like_a_timeout(tmp_path, monkeypatch) -> None:
    for state in ("NODE_FAIL", "PREEMPTED"):
        ctl = Controller(_resume_plan(tmp_path / state), None, False, 0)
        scripts = _launches(monkeypatch)
        ctl.start_step(ctl.plan["steps"][0])
        ctl.states["a"]["started"] = 1000.0
        _attempt_ended(ctl, "a", "COMPLETED", state)
        ctl.update_steps(load_tasks(ctl.queue_dir))
        assert (ctl.states["a"]["status"], ctl.states["a"]["command"]) == ("running", "resume")
        assert scripts[-1].endswith("submit_missing")


def test_a_timeout_without_resume_or_after_a_failed_launcher_fails_the_step(tmp_path, monkeypatch) -> None:
    for resume, rc in ((False, 0), (True, 1)):
        plan = _resume_plan(tmp_path / f"{resume}{rc}")
        if not resume:
            del plan["steps"][0]["resume"]
        ctl = Controller(plan, None, False, 0)
        scripts = _launches(monkeypatch, rc)
        ctl.start_step(plan["steps"][0])
        ctl.states["a"]["started"] = 1000.0
        _attempt_ended(ctl, "a", "TIMEOUT")
        ctl.update_steps(load_tasks(ctl.queue_dir))
        assert ctl.states["a"]["status"] == "failed" and len(scripts) == 1, (resume, rc)


def test_a_timed_out_job_step_resumes_in_a_new_job(tmp_path) -> None:
    resources = {"account": "", "partition": "1vcpu", "time": "0-01:00:00", "mem": "1G", "cpus_per_task": 1}
    plan = {"name": "t", "max_cores": 4, "state_dir": tmp_path / "state",
            "steps": [{"id": "j", "job": {"profile": "default"}, "resources": resources,
                       "run": "build_all", "resume": "build_missing"}]}
    ctl = Controller(plan, None, False, 0)
    ctl.start_step(plan["steps"][0])
    first = ctl.states["j"]["job_task"]
    assert (plan["state_dir"] / "steps" / "j.sbatch").read_text().rstrip().endswith("build_all")
    job = next(t for t in load_tasks(ctl.queue_dir) if t.id == first)
    ctl.states["j"]["started"], job.queued_at, job.state = 1000.0, 1001.0, "TIMEOUT"
    harness.save_task(job, ctl.queue_dir)
    ctl.update_steps(load_tasks(ctl.queue_dir))
    st = ctl.states["j"]
    assert (st["status"], st["command"]) == ("running", "resume") and st["job_task"] != first
    assert (plan["state_dir"] / "steps" / "j.sbatch").read_text().rstrip().endswith("build_missing")


def test_retry_reruns_a_step_with_its_resume_command_then_its_dependants(tmp_path, monkeypatch, capsys) -> None:
    plan = _resume_plan(tmp_path)
    ctl = Controller(plan, None, False, 0)
    ctl.states["a"] = {"status": "failed"}
    harness.save_step_states(plan, ctl.states)
    harness.retry(plan, "a")
    assert "step a: pending, to resume" in capsys.readouterr().out
    assert harness.pending_requests(plan) == {"a": "resume"}
    scripts = _launches(monkeypatch)
    ctl.apply_requests()
    assert ctl.start_ready_steps() == 1 and scripts[-1].endswith("submit_missing")
    ctl.update_steps(load_tasks(ctl.queue_dir))  # the command ended and queued no job
    assert ctl.states["a"]["status"] == "done"
    ctl.start_ready_steps()
    assert ctl.states["b"]["status"] == "running" and scripts[-1].endswith("true")


def test_full_rerun_product_resumes_with_skip_existing_after_a_timeout_and_on_retry(tmp_path, monkeypatch) -> None:
    plan = harness.load_plan(Path(harness.__file__).parent / "plans" / "full_rerun.yml")
    plan["state_dir"] = tmp_path / "state"
    product = next(s for s in plan["steps"] if s["id"] == "product")
    ctl = Controller(plan, {"product"}, True, 0)
    ctl.states["check_proj"] = {"status": "done"}
    scripts = _launches(monkeypatch)
    assert ctl.start_ready_steps() == 1 and scripts[-1].endswith("\ngfm_hpc product --submit")
    ctl.states["product"]["started"] = 1000.0
    _attempt_ended(ctl, "product", "TIMEOUT")
    ctl.update_steps(load_tasks(ctl.queue_dir))
    assert ctl.states["product"]["command"] == "resume" and scripts[-1].endswith(f"\n{product['resume']}")
    ctl.states["product"] = {"status": "failed"}
    harness.save_step_states(plan, ctl.states)
    harness.retry(plan, "product")
    ctl.apply_requests()
    assert ctl.start_ready_steps() == 1 and scripts[-1].endswith("\ngfm_hpc product --skip-existing --submit")


def test_resume_goes_with_run(tmp_path) -> None:
    import pytest
    plan = tmp_path / "p.yml"
    plan.write_text(f"name: t\nmax_cores: 1\nstate_dir: {tmp_path.as_posix()}\nsteps: [{{id: g, gate: x, resume: 'true'}}]\n")
    with pytest.raises(SystemExit, match="either"):
        harness.load_plan(plan)


def test_old_state_with_failed_jobs_counts_as_failed(tmp_path) -> None:
    plan = _two_step_plan(tmp_path)
    plan["state_dir"].mkdir()
    harness.save_step_states(plan, {"a": {"status": "done_with_failed_jobs"}})
    assert Controller(plan, None, False, 0).states["a"]["status"] == "failed"


def test_retry_reaches_a_running_controller_and_defaults_to_every_failed_step(tmp_path, capsys) -> None:
    plan = _two_step_plan(tmp_path)
    ctl = Controller(plan, None, False, 0)
    ctl.states.update(a={"status": "failed"}, b={"status": "done"}, c={"status": "interrupted"})
    harness.save_step_states(plan, ctl.states)
    harness.retry(plan, None)
    assert "not rerun by this: b" in capsys.readouterr().out
    ctl.apply_requests()
    assert [ctl.states[s]["status"] for s in "abc"] == ["pending", "done", "pending"]
    assert harness.pending_requests(plan) == {}
    assert harness.load_step_states(plan)["a"]["status"] == "pending"


def test_a_request_waits_for_a_running_step(tmp_path) -> None:
    plan = _two_step_plan(tmp_path)
    ctl = Controller(plan, None, False, 0)
    ctl.states["a"] = {"status": "running"}
    harness.request_status(plan, "a", "pending")
    ctl.apply_requests()
    assert ctl.states["a"]["status"] == "running" and harness.pending_requests(plan) == {"a": "pending"}


def test_marking_a_gate_done_waits_for_the_steps_it_follows(tmp_path) -> None:
    plan = {"name": "t", "max_cores": 2, "state_dir": tmp_path / "state",
            "steps": [{"id": "a", "run": "true"}, {"id": "g", "after": ["a"], "gate": "review a"},
                      {"id": "b", "after": ["g"], "run": "true"}]}
    ctl = Controller(plan, None, False, 0)
    ctl.states["a"] = {"status": "running"}
    harness.request_status(plan, "g", "done")
    ctl.apply_requests()
    assert ctl.states["g"]["status"] == "pending" and harness.pending_requests(plan) == {"g": "done"}
    ctl.states["a"] = {"status": "done"}
    ctl.apply_requests()
    assert ctl.states["g"]["status"] == "done" and harness.pending_requests(plan) == {}


def test_controller_starts_a_waiting_step_before_it_stops(tmp_path, monkeypatch) -> None:
    plan = {"name": "t", "max_cores": 2, "state_dir": tmp_path / "state",
            "steps": [{"id": "a", "run": "true"}, {"id": "b", "after": ["a"], "run": "true"}]}
    ctl = Controller(plan, None, False, 0)
    started, seen = [], set()
    monkeypatch.setattr(ctl, "start_step", lambda s: started.append(s["id"]) or ctl.states.update(
        {s["id"]: {"status": "running"}}))

    def update_steps(tasks):  # a step ends one poll after it started, in a poll that starts nothing
        for sid, st in ctl.states.items():
            if st["status"] == "running":
                if sid in seen:
                    st["status"] = "done"
                seen.add(sid)

    monkeypatch.setattr(ctl, "update_steps", update_steps)
    monkeypatch.setattr(harness.time, "sleep", lambda s: None)
    monkeypatch.setattr(harness, "print_status", lambda plan: None)
    ctl.run()
    assert started == ["a", "b"]


def test_gate_stops_its_dependants_and_the_run_exits_nonzero(tmp_path, monkeypatch) -> None:
    import pytest
    plan = {"name": "t", "max_cores": 2, "state_dir": tmp_path / "state",
            "steps": [{"id": "g", "gate": "choose the caps"}, {"id": "b", "after": ["g"], "run": "true"}]}
    ctl = Controller(plan, None, False, 0)
    monkeypatch.setattr(harness, "print_status", lambda plan: None)
    with pytest.raises(SystemExit, match="g awaiting_decision"):
        ctl.run()
    assert ctl.states["b"]["status"] == "pending"


def test_failed_step_makes_the_run_exit_nonzero(tmp_path, monkeypatch) -> None:
    import pytest
    plan = {"name": "t", "max_cores": 2, "state_dir": tmp_path / "state", "steps": [{"id": "a", "run": "true"}]}
    ctl = Controller(plan, None, False, 0)
    ctl.states["a"] = {"status": "failed"}
    monkeypatch.setattr(harness, "print_status", lambda plan: None)
    with pytest.raises(SystemExit, match="a failed"):
        ctl.run()


def test_step_needs_run_or_gate(tmp_path) -> None:
    import pytest
    plan = tmp_path / "p.yml"
    plan.write_text(f"name: t\nmax_cores: 1\nstate_dir: {tmp_path.as_posix()}\nsteps: [{{id: a, gate: x, run: 'true'}}]\n")
    with pytest.raises(SystemExit, match="either"):
        harness.load_plan(plan)


def test_progress_takes_monitor_arguments_and_status_runs_them_for_running_steps_only(
        tmp_path, monkeypatch, capsys) -> None:
    import pytest
    plan = tmp_path / "p.yml"
    plan.write_text(f"name: t\nmax_cores: 1\nstate_dir: {tmp_path.as_posix()}\n"
                    "steps: [{id: a, run: 'true', progress: {x: 1}}]\n")
    with pytest.raises(SystemExit, match="progress"):
        harness.load_plan(plan)
    plan.write_text(f"name: t\nmax_cores: 1\nstate_dir: {tmp_path.as_posix()}\n"
                    "steps: [{id: a, run: 'true', progress: sfincs}, {id: b, run: 'true', progress: [sfincs]}]\n")
    loaded = harness.load_plan(plan)
    harness.save_step_states(loaded, {"a": {"status": "running"}, "b": {"status": "done"}})
    asked = []
    monkeypatch.setattr(harness, "step_progress", lambda p, s: asked.append(s["id"]) or "12 of 50 tiles done")
    harness.print_status(loaded, progress=True)
    assert asked == ["a"] and "      12 of 50 tiles done" in capsys.readouterr().out


def test_missing_required_file_stops_the_run(tmp_path) -> None:
    import pytest
    (tmp_path / "here.sh").write_text("")
    plan = {"name": "t", "cwd": str(tmp_path), "requires": ["here.sh"]}
    harness.check_requires(plan)
    plan["requires"].append("site_env.sh")
    with pytest.raises(SystemExit, match="site_env.sh"):
        harness.check_requires(plan)


def test_plan_paths_must_be_absolute(tmp_path) -> None:
    import pytest
    plan = tmp_path / "p.yml"
    plan.write_text("name: t\nmax_cores: 1\nstate_dir: ${SURELY_UNSET_VAR_XYZ}/x\nsteps: []\n")
    with pytest.raises(SystemExit):
        harness.load_plan(plan)


def test_state_dir_and_cwd_default_to_the_site(tmp_path) -> None:
    import pytest
    path = tmp_path / "p.yml"
    path.write_text("name: t\nmax_cores: 1\nsteps: [{id: a, run: 'true'}]\n")
    plan = harness.load_plan(path, SITE)
    assert (plan["state_dir"], plan["cwd"]) == (Path("/state/t"), "/code")
    path.write_text(f"name: t\nmax_cores: 1\ncwd: {tmp_path.as_posix()}\nsteps: [{{id: a, run: 'true'}}]\n")
    assert harness.load_plan(path, SITE)["cwd"] == tmp_path.as_posix()  # the plan's own value wins
    with pytest.raises(SystemExit, match="state_root is not set"):
        harness.load_plan(path, {**SITE, "hpc": {**SITE["hpc"], "state_root": ""}})


def test_job_step_takes_its_profile_and_counts_its_cores(tmp_path) -> None:
    path = tmp_path / "p.yml"
    path.write_text(f"name: t\nmax_cores: 8\nstate_dir: {(tmp_path / 'state').as_posix()}\n"
                    "steps: [{id: j, job: {profile: post, time: '0-01:00:00'}, run: 'true'}]\n")
    plan = harness.load_plan(path, SITE)
    step = plan["steps"][0]
    assert step["resources"] == {"account": "", "partition": "4vcpu", "time": "0-01:00:00", "mem": "30G",
                                 "cpus_per_task": 4}
    (plan["state_dir"] / "steps").mkdir(parents=True)
    text = harness.job_script(plan, step).read_text()
    assert all(f"#SBATCH --{o}\n" in text for o in ("partition=4vcpu", "cpus-per-task=4", "mem=30G", "time=0-01:00:00"))
    assert "--account" not in text and "--profile" not in text
    tid = enqueue([str(plan["state_dir"] / "steps" / "j.sbatch")], tmp_path / "q", "j", {})
    assert {t.id: t.cores for t in load_tasks(tmp_path / "q")}[tid] == 4


def test_job_step_names_a_profile_and_no_site_values(tmp_path) -> None:
    import pytest
    path = tmp_path / "p.yml"
    for job, match in (("{partition: 4vcpu, cpus_per_task: 4}", "profile"),
                       ("{profile: post, partition: 24vcpu}", "partition"),
                       ("{profile: nope}", "hpc.profiles.nope")):
        path.write_text(f"name: t\nmax_cores: 1\nstate_dir: {tmp_path.as_posix()}\n"
                        f"steps: [{{id: j, job: {job}, run: 'true'}}]\n")
        with pytest.raises(SystemExit, match=match):
            harness.load_plan(path, SITE)


def test_a_task_file_that_does_not_parse_stops_the_controller(tmp_path) -> None:
    import pytest
    q = tmp_path / "queue"
    enqueue([str(_script(tmp_path, "j.sbatch", "1vcpu"))], q, "s", {})
    (q / "123.json").write_text('{"id": "123", "step": ')
    with pytest.raises(ValueError, match="123.json: not a harness task"):
        load_tasks(q)
    (q / "123.json").write_text('{"id": "123", "unknown_field": 1}')
    with pytest.raises(ValueError, match="123.json"):
        load_tasks(q)


def test_cancel_fails_when_scancel_does(tmp_path, monkeypatch, capsys) -> None:
    import subprocess

    import pytest
    ctl = _controller(tmp_path, 4)
    harness.save_task(harness.Task(id="1", step="s", argv=["j.sbatch"], cwd=".", env={}, cores=1, queued_at=1.0,
                                   state="RUNNING", real_id="901"), ctl.queue_dir)
    calls = []
    for rc in (0, 1):
        monkeypatch.setattr(harness.subprocess, "run", lambda cmd, rc=rc, **kw: calls.append(cmd)
                            or subprocess.CompletedProcess(cmd, rc))
        if rc:
            with pytest.raises(SystemExit, match="scancel exited 1"):
                harness.cancel(ctl.plan)
        else:
            harness.cancel(ctl.plan)
            assert capsys.readouterr().out.strip() == "cancelled 1 job(s)"
    assert calls == [["scancel", "901"]] * 2


def test_a_failed_sacct_is_logged(monkeypatch, capsys) -> None:
    import subprocess
    monkeypatch.setattr(harness.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a, 1, "", "sacct: error: slurmdbd unreachable"))
    assert harness.slurm_states(["1"]) == {}
    out = capsys.readouterr().out
    assert "sacct exited 1" in out and "slurmdbd unreachable" in out


PLANS = sorted((Path(harness.__file__).parent / "plans").glob("*.yml"))


def test_every_plan_of_the_repo_loads() -> None:
    assert PLANS
    for path in PLANS:
        harness.load_plan(path)


def test_every_plan_step_parses_as_bash() -> None:
    import shutil
    import subprocess

    import pytest
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on PATH")
    for path in PLANS:
        plan = harness.load_plan(path)
        # Each run and resume command as a function: the preamble and the command, as the controller runs them.
        script = "\n".join(f"step_{i}_{c}() {{\n{plan.get('preamble', '')}\n{s[c]}\n}}"
                           for i, s in enumerate(plan["steps"]) for c in ("run", "resume") if c in s)
        res = subprocess.run([bash, "-n"], input=f"{harness.STEP_SHELL}\n{script}", capture_output=True, text=True)
        assert res.returncode == 0, f"{path.name}: {res.stderr}"


def test_every_plan_preamble_runs_under_the_step_shell(tmp_path) -> None:
    import os
    import shutil
    import subprocess

    import pytest
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on PATH")
    for path in PLANS:
        plan = harness.load_plan(path)
        # The interpreter (and so gfm_hpc) prints a directory; only the preamble's own lines run.
        script = "\n".join([harness.STEP_SHELL, f'stub_python() {{ echo "{tmp_path.as_posix()}"; }}',
                            plan.get("preamble", ""), "echo preamble done"])
        res = subprocess.run([bash, "-c", script], env={**os.environ, "GFM_HARNESS_PYTHON": "stub_python"},
                             cwd=tmp_path, capture_output=True, text=True)
        assert res.returncode == 0 and res.stdout.endswith("preamble done\n"), f"{path.name}: {res.stderr}"


def test_every_plan_resolves_against_the_example_site(tmp_path) -> None:
    import shutil
    shutil.copy(harness.CONFIG, tmp_path / "config.yml")
    shutil.copy(harness.CONFIG.parent / "config_hpc.example.yml", tmp_path / "config_hpc.yml")
    site = harness.site_config(tmp_path / "config.yml")
    for path in PLANS:
        plan = harness.load_plan(path, site)
        assert plan["state_dir"] == Path(site["hpc"]["state_root"]) / plan["name"]
        assert plan["cwd"] == site["paths"]["code_root"]
        for s in plan["steps"]:
            if "job" in s:
                assert s["resources"]["partition"] and s["resources"]["cpus_per_task"], (path.name, s["id"])


def test_run_missing_resumes_only_an_incomplete_run() -> None:
    import os
    import shutil
    import subprocess

    import pytest
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on PATH")
    for name in ("local_rerun.yml",):
        plan = harness.load_plan(Path(harness.__file__).parent / "plans" / name)
        for rc, resumed, ok in ((0, False, True), (3, True, True), (1, False, False)):
            # The plan's own functions, with a gfm_hpc that only says how it was called.
            script = "\n".join([harness.STEP_SHELL, plan["preamble"],
                                f'gfm_hpc() {{ echo "gfm_hpc $*"; [ "$1" != check-run ] || return {rc}; }}',
                                "run_missing --scenario s", "echo finished"])
            res = subprocess.run([bash, "-c", script], env={**os.environ, "GFM_HARNESS_PYTHON": "python"},
                                 capture_output=True, text=True)
            assert ((res.returncode == 0) == ok and ("run simulate --resume" in res.stdout) == resumed
                    and ("finished" in res.stdout) == ok), (name, rc, res.stdout, res.stderr)


def _config_table(plan_names: list[str], variants: list[str], root: Path) -> str:
    """One "<scenario> <variant or -> <dotted key> <value>" line per path the plans ask gfm_hpc config for."""
    sys.path.insert(0, str(harness.CONFIG.parents[2] / "src"))
    from config_utils import load_config, materialize_config
    from flood_variants import variant_config

    local = root / "config_local.yml"
    local.write_text(f"paths:\n  root: {root.as_posix()}\n", encoding="utf-8")
    lines = []
    for name in plan_names:
        override = [] if name == "production" else [harness.CONFIG.parent / f"{name}.yml"]
        merged = materialize_config(harness.CONFIG, [*override, local])
        for variant in ["-", *variants]:
            path = root / f"{name}_{variant}.yml"
            materialize_config(harness.CONFIG, [merged if variant == "-" else variant_config(merged, variant, 0.25)], path)
            cfg = load_config(path)
            for key in ("paths.run_root", "simulation.model_outputs", "postprocessing.merged_outputs",
                        "validation.output_dir", "hpc.jobs_dir"):
                section, leaf = key.split(".")
                lines.append(f"{name} {variant} {key} {cfg[section][leaf]}")
    return "\n".join(lines) + "\n"


def test_local_validation_resets_never_touch_the_production_run(tmp_path) -> None:
    import os
    import re
    import shutil
    import subprocess

    import pytest
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on PATH")
    plan = harness.load_plan(Path(harness.__file__).parent / "plans" / "local_validation.yml")
    steps = {s["id"]: s for s in plan["steps"]}
    best = "eikonal_landcover_best_per_tile"
    scenarios = " ".join(re.findall(r'^(?:LOCAL|GLOBAL)="([^"]+)"', plan["preamble"], re.M)).split()
    variants = re.search(r'^VARIANTS="([^"]+)"', plan["preamble"], re.M).group(1).replace("$BEST", best).split()
    table = _config_table(["production", *scenarios], variants, tmp_path)
    (tmp_path / "table.txt").write_text(table, encoding="utf-8", newline="\n")
    paths = {tuple(line.split()[:3]): Path(line.split()[3]) for line in table.splitlines()}
    assert all(p.is_relative_to(tmp_path) for p in paths.values())
    for (_, _, key), path in paths.items():
        out = path / "7" / "results" / "waterdepth.tif" if key == "simulation.model_outputs" else path / "file.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("")
    production = tmp_path / f"main_production__{best}"
    (production / "tile_parameters.csv").write_text("")
    kept = sorted(p for p in production.rglob("*") if p.is_file())
    assert paths["england_global_input", best, "simulation.model_outputs"] == production / "model_outputs"

    stub = f"""gfm_hpc() {{
      local s="$2" v=-
      [ "$3" != --variant ] || v="$4"
      awk -v k="$s $v ${{@: -1}}" '$1" "$2" "$3 == k {{print $4}}' '{(tmp_path / "table.txt").as_posix()}'
    }}"""
    for sid in ("reset_production", "reset_local"):
        script = "\n".join([harness.STEP_SHELL, plan["preamble"], stub, steps[sid]["run"]])
        res = subprocess.run([bash, "-c", script], env={**os.environ, "GFM_HARNESS_PYTHON": "python"},
                             capture_output=True, text=True)
        assert res.returncode == 0, res.stdout + res.stderr
    assert sorted(p for p in production.rglob("*") if p.is_file()) == kept
    # Everything else the runs of this plan write again is gone, a capped variant's global results included.
    left = {key for key, path in paths.items() if key[2] != "paths.run_root" and key[:2] != ("production", best)
            and path != production / "model_outputs" and not (key[0] == "production" and key[2] == "validation.output_dir")
            and not (key[0] == "production" and key[1] != "-") and any(p.is_file() for p in path.rglob("*"))}
    assert left == set()


def test_local_validation_only_merges_the_production_runs_tiles(tmp_path) -> None:
    import os
    import shutil
    import subprocess

    import pytest
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on PATH")
    plan = harness.load_plan(Path(harness.__file__).parent / "plans" / "local_validation.yml")
    best = "eikonal_landcover_best_per_tile"
    for call in ("run_variants", "resume_variants"):
        for scenario, stage in (("wales_local_input", "simulate"), ("wales_global_input", "postprocess")):
            script = "\n".join([harness.STEP_SHELL, plan["preamble"],
                                'gfm_hpc() { [ "$1" != check-run ] || return 3; echo "$*"; }', f"{call} {scenario}"])
            res = subprocess.run([bash, "-c", script], env={**os.environ, "GFM_HARNESS_PYTHON": "python"},
                                 capture_output=True, text=True)
            assert res.returncode == 0, res.stderr
            runs = {line.split("--variant ")[1].split()[0]: line.split()[1] for line in res.stdout.splitlines()}
            assert runs.pop(best) == stage and set(runs.values()) == {"simulate"}, (call, scenario, res.stdout)


def test_production_eikonal_starts_on_the_calibrated_values_and_stops_without_them(tmp_path) -> None:
    import json
    import os
    import shutil
    import subprocess

    import pytest
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on PATH")
    plan = harness.load_plan(Path(harness.__file__).parent / "plans" / "production_eikonal.yml")
    wait = next(s for s in plan["steps"] if s["id"] == "wait_for_sweep")
    state = tmp_path / "full_rerun" / "steps.json"
    selection = tmp_path / "sfincs_comparison" / "_analysis" / "variant_selection.json"
    state.parent.mkdir()
    selection.parent.mkdir(parents=True)
    root = f"gfm_hpc() {{ echo '{tmp_path.as_posix()}'; }}"
    # What changes during the first sleep: the post job writes the selection, or the sweep ends without it.
    for change, code, said in (
            (f"echo '{{}}' > '{selection.as_posix()}'", 0, "sfincs_sweep is running"),
            (f"cp '{(tmp_path / 'failed.json').as_posix()}' '{state.as_posix()}'", 1, "sfincs_sweep is failed")):
        selection.unlink(missing_ok=True)
        state.write_text(json.dumps({"sfincs_sweep": {"status": "running"}}))
        (tmp_path / "failed.json").write_text(json.dumps({"sfincs_sweep": {"status": "failed"}}))
        script = "\n".join([harness.STEP_SHELL, plan["preamble"], root, f"sleep() {{ {change}; }}", wait["run"]])
        env = {**os.environ, "GFM_HARNESS_PYTHON": Path(sys.executable).as_posix(),
               "GFM_HARNESS_STATE_DIR": (tmp_path / "production_eikonal").as_posix()}
        res = subprocess.run([bash, "-c", script], env=env, capture_output=True, text=True, timeout=60)
        assert res.returncode == code and said in res.stdout, res.stdout + res.stderr


def test_sfincs_resume_runs_the_post_jobs_alone_once_every_tile_is_done(tmp_path) -> None:
    import os
    import shutil
    import subprocess

    import pytest
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on PATH")
    plan = harness.load_plan(Path(harness.__file__).parent / "plans" / "full_rerun.yml")
    calls = tmp_path / "calls"
    # The interpreter stands in for gfm_hpc.py: it logs each call; `sfincs run` says $RUN_SAYS.
    stub = 'stub_python() { shift; echo "$*" >> "$CALLS"; [ "$1 $2" != "sfincs run" ] || echo "$RUN_SAYS"; }'
    for says, expected in (("Nothing to do: 3 tile(s) already done.", ["sfincs run --submit", "sfincs post --submit"]),
                           ("submitted cal_final_000 -> job 1", ["sfincs run --submit"])):
        calls.unlink(missing_ok=True)
        script = "\n".join([harness.STEP_SHELL, stub, plan["preamble"], "sfincs_resume --submit"])
        env = {**os.environ, "GFM_HARNESS_PYTHON": "stub_python", "CALLS": calls.as_posix(), "RUN_SAYS": says}
        res = subprocess.run([bash, "-c", script], env=env, capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        assert calls.read_text().splitlines()[1:] == expected  # after the preamble's own `config` call


def test_a_failed_step_removed_from_the_plan_neither_stops_the_run_nor_is_retried(tmp_path, monkeypatch) -> None:
    import pytest
    plan = {"name": "t", "max_cores": 2, "state_dir": tmp_path / "state", "steps": [{"id": "a", "run": "true"}]}
    ctl = Controller(plan, None, False, 0)
    ctl.states.update(a={"status": "done"}, gone={"status": "failed"}, gone_running={"status": "running"})
    harness.save_step_states(plan, ctl.states)
    monkeypatch.setattr(harness, "print_status", lambda plan: None)

    def no_more_polling(s):
        raise AssertionError("still polling")

    monkeypatch.setattr(harness.time, "sleep", no_more_polling)
    ctl.run()
    assert harness.load_step_states(plan)["gone"] == {"status": "failed"}
    with pytest.raises(SystemExit, match="no failed"):
        harness.retry(plan, None)


def test_an_option_prefix_is_no_abbreviation() -> None:
    import pytest
    parse = harness.build_parser().parse_intermixed_args
    assert parse(["run", "--plan", "p.yml", "--allow-destructive"]).allow_destructive
    with pytest.raises(SystemExit):
        parse(["run", "--plan", "p.yml", "--a"])


def test_only_takes_space_separated_steps() -> None:
    args = harness.build_parser().parse_intermixed_args(["run", "--plan", "p.yml", "--only", "a", "b"])
    assert (args.only, args.step) == (["a", "b"], None)
    args = harness.build_parser().parse_intermixed_args(["retry", "s", "--plan", "p.yml"])
    assert (args.step, args.only) == ("s", None)


def test_check_proj_accepts_a_proj_that_reads_its_database(capsys) -> None:
    import check_proj

    check_proj.main()
    assert capsys.readouterr().out.startswith("PROJ ok")
