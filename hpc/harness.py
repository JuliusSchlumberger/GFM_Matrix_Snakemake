"""Run a plan of HPC steps under one core budget; every `sbatch` of a step is queued and released here.

A step runs its shell command on the controller host, or as a job (`job: {profile: NAME}`: the
resources of hpc.profiles.NAME, of which the step may change time, mem and cpus_per_task). While
it runs, and in every job it starts, `hpc/bin/sbatch` stands first on PATH: it queues the
submission and answers with a placeholder job id, so existing generators, submit scripts and
self-submitting jobs work unchanged. The controller submits a queued job once its dependencies have ended and its cores
fit the budget (partition `<N>vcpu` counts N, else cpus-per-task x ntasks), translating
placeholder ids. A step is done when its command and every job it queued have succeeded; with one that
did not, it has failed, its dependants do not start, and the rest of the plan goes on. The plan's
`preamble` (shell) runs before every step's command. A `gate:` step runs nothing: it stops its
dependants with its message until `mark-done`. `run` exits non-zero while a step is failed,
interrupted or awaiting a decision. A step's optional `progress:` (arguments of `gfm_hpc progress`, one
string or a list) is what `status --progress` runs for it while it runs.

A step's optional `resume` command does what its `run` command left undone. When a job of the step
ends in TIMEOUT, NODE_FAIL or PREEMPTED (cut off, not failed by its own work), the controller runs
`resume` once, after every job of the step has ended; such an end of that attempt, one without
`resume`, or any other failure fails the step. `retry` reruns a
step with `resume` when it has one, else with `run`.

The site values come from config.yml as the compute nodes see it (config_local.yml and
config_hpc.yml layered): a plan's state lives in <hpc.state_root>/<plan name> ($GFM_HARNESS_STATE_DIR
in its steps), and its steps run in paths.code_root, unless the plan sets `state_dir` or `cwd`.

Usage (on the cluster login node, in tmux; GFM_REAL_SBATCH if sbatch is not /usr/bin/sbatch):
    python hpc/harness.py run --plan hpc/plans/full_rerun.yml [--allow-destructive] [--only STEP ...]
    python hpc/harness.py status --plan hpc/plans/full_rerun.yml [--progress]
    python hpc/harness.py retry --plan ... [<step>]     # this step, or every failed/interrupted one, again
    python hpc/harness.py mark-done --plan ... <step>   # accept a step without rerunning it
`retry` and `mark-done` also work while `run` is going: it picks them up at its next poll.
    python hpc/harness.py cancel --plan ...             # scancel every live job of the plan
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME.parent / "src"))
CONFIG = HOME.parent / "snakemake_workflow" / "config" / "config.yml"
# A job step may change these of its profile; partition and account are site values (config_hpc.yml).
JOB_OVERRIDES = ("time", "mem", "cpus_per_task")
FAKE_ID_MIN = 10**11  # SLURM job ids are 32-bit, so anything this large is a placeholder
# Every step's shell, on the controller host or in its job: a misspelt variable is an error, not "".
STEP_SHELL = "set -euo pipefail"
LIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "REQUEUED", "RESIZING", "SUSPENDED", "SUBMITTED"}
# Ends that cut a job off rather than fail its work: the step resumes once.
CUT_OFF_STATES = {"TIMEOUT", "NODE_FAIL", "PREEMPTED"}
NO_VALUE_OPTIONS = {"--parsable", "--hold", "--exclusive", "--wait", "--requeue", "--no-requeue", "--test-only",
                    "--quiet", "-Q", "-H", "-W", "--overcommit", "-O", "--contiguous", "--spread-job",
                    "--use-min-nodes", "--ignore-pbs", "--no-kill", "-k"}
SHORT_VALUE_OPTIONS = {"-p": "--partition", "-c": "--cpus-per-task", "-n": "--ntasks", "-N": "--nodes",
                       "-d": "--dependency", "-J": "--job-name", "-t": "--time", "-o": "--output", "-e": "--error",
                       "-A": "--account", "-D": "--chdir", "-a": "--array"}


# ── sbatch arguments ──────────────────────────────────────────────────────────


def split_sbatch_args(argv: list[str]) -> tuple[dict[str, str | bool], str | None, list[str]]:
    """Split an sbatch command line into (options by long name, script, script args)."""
    opts: dict[str, str | bool] = {}
    i = 0
    while i < len(argv):
        a = argv[i]
        if not a.startswith("-"):
            return opts, a, argv[i + 1:]
        if a.startswith("--") and "=" in a:
            k, v = a.split("=", 1)
            opts[k] = v
        elif a in NO_VALUE_OPTIONS:
            opts[a] = True
        else:
            opts[SHORT_VALUE_OPTIONS.get(a, a)] = argv[i + 1]
            i += 1
        i += 1
    return opts, None, []


def script_options(script: Path) -> dict[str, str | bool]:
    """Return the #SBATCH options of a job script (command-line options override them)."""
    lines = []
    for line in script.read_text().splitlines():
        if line.startswith("#SBATCH"):
            lines += shlex.split(line[len("#SBATCH"):])
        elif line.strip() and not line.startswith("#"):
            break
    return split_sbatch_args(lines + ["script"])[0]


def job_cores(opts: dict, partition_cores: dict[str, int]) -> int:
    """Cores a job holds: its partition's node size when known, else cpus-per-task x ntasks."""
    cpus = int(opts.get("--cpus-per-task", 1)) * int(opts.get("--ntasks", 1))
    partition = str(opts.get("--partition", ""))
    if partition in partition_cores:
        return max(cpus, partition_cores[partition])
    m = re.fullmatch(r"(\d+)vcpu", partition)
    return max(cpus, int(m.group(1))) if m else cpus


def parse_dependency(spec: str) -> list[tuple[str, list[str]]]:
    """Parse a --dependency value into [(type, [job ids])]; singleton and ?-alternatives kept as types."""
    out = []
    for part in re.split(r"[,?]", spec):
        if not part:
            continue
        kind, *ids = part.split(":")
        out.append((kind, [i.split("+")[0] for i in ids]))
    return out


# ── queue (shared by the sbatch stand-in on any node and the controller) ──────


@dataclass
class Task:
    id: str
    step: str
    argv: list[str]
    cwd: str
    env: dict[str, str]
    cores: int
    queued_at: float
    state: str = "QUEUED"  # QUEUED, SUBMITTED, then a SLURM state; DEP_NEVER for an unmet afterok
    real_id: str | None = None
    submitted_at: float | None = None
    error: str | None = None

    def path(self, queue_dir: Path) -> Path:
        return queue_dir / f"{self.id}.json"


def _write_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def save_task(task: Task, queue_dir: Path) -> None:
    _write_json(task.path(queue_dir), task.__dict__)


def load_tasks(queue_dir: Path) -> list[Task]:
    """Return every queued task; a file that does not read (after transient retries) or parse raises.

    A task file is replaced whole (_write_json), so a skipped one would be a job missing from its
    step's outcome.
    """
    from config_utils import retry_transient_io

    tasks = []
    for p in sorted(queue_dir.glob("*.json")):
        text = retry_transient_io(p.read_text)
        try:
            tasks.append(Task(**json.loads(text)))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{p}: not a harness task: {exc}") from exc
    return tasks


def enqueue(argv: list[str], queue_dir: Path, step: str, partition_cores: dict[str, int],
            env: dict[str, str] | None = None, cwd: str | None = None) -> str:
    """Queue one sbatch call with the caller's environment and directory; return its placeholder id."""
    cwd = cwd or os.getcwd()
    opts, script, _ = split_sbatch_args(argv)
    if script is None:
        raise SystemExit("hpc/bin/sbatch: no job script (stdin and --wrap are not supported)")
    script_path = Path(script) if Path(script).is_absolute() else Path(cwd) / script
    all_opts = {**script_options(script_path), **opts}
    queue_dir.mkdir(parents=True, exist_ok=True)
    while True:
        fake = str(random.randrange(FAKE_ID_MIN, 10 * FAKE_ID_MIN))
        if not (queue_dir / f"{fake}.json").exists():
            break
    task = Task(id=fake, step=step, argv=argv, cwd=cwd, env=dict(env if env is not None else os.environ),
                cores=job_cores(all_opts, partition_cores), queued_at=time.time())
    save_task(task, queue_dir)
    return fake


# ── SLURM ─────────────────────────────────────────────────────────────────────


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def real_sbatch() -> str:
    """Return the real sbatch: GFM_REAL_SBATCH, else the first on PATH that is not the stand-in."""
    if os.environ.get("GFM_REAL_SBATCH"):
        return os.environ["GFM_REAL_SBATCH"]
    path = os.pathsep.join(d for d in os.environ.get("PATH", "").split(os.pathsep)
                           if Path(d).resolve() != (HOME / "bin").resolve())
    return shutil.which("sbatch", path=path) or "/usr/bin/sbatch"


def slurm_states(ids: list[str]) -> dict[str, str]:
    """Return {job id: state} from sacct (base job rows only)."""
    if not ids:
        return {}
    res = subprocess.run(["sacct", "-n", "-P", "-X", "-o", "JobID,State", "-j", ",".join(ids)],
                         capture_output=True, text=True)
    if res.returncode:
        log(f"sacct exited {res.returncode} (jobs keep their last state until the next poll): {res.stderr.strip()}")
    out = {}
    for line in res.stdout.splitlines():
        jid, _, state = line.partition("|")
        if jid in ids:
            out[jid] = state.split()[0] if state else "PENDING"
    return out


def dependency_ready(task: Task, by_id: dict[str, Task]) -> tuple[bool, str | None, bool]:
    """Return (ready, dependency string to pass on, never satisfiable)."""
    opts, _, _ = split_sbatch_args(task.argv)
    spec = opts.get("--dependency")
    if not spec:
        return True, None, False
    keep = []
    for kind, ids in parse_dependency(str(spec)):
        real_ids = []
        for jid in ids:
            dep = by_id.get(jid)
            if dep is None:  # a real job outside the harness: SLURM keeps the dependency
                real_ids.append(jid)
                continue
            if dep.state in ("QUEUED",) or dep.state in LIVE:
                return False, None, False
            failed = dep.state != "COMPLETED"
            if (kind == "afterok" and failed) or (kind == "afternotok" and not failed):
                return False, None, True
        if real_ids:
            keep.append(":".join([kind, *real_ids]))
    return True, ",".join(keep) or None, False


def submit(task: Task, dependency: str | None) -> str:
    """Submit a queued task to SLURM with its own environment and directory; return the job id."""
    opts, script, script_args = split_sbatch_args(task.argv)
    cmd = [real_sbatch(), "--parsable"]
    for k, v in opts.items():
        if k in ("--parsable", "--dependency"):
            continue
        cmd += [k] if v is True else [f"{k}={v}"]
    if dependency:
        cmd.append(f"--dependency={dependency}")
    cmd += [script, *script_args]
    res = subprocess.run(cmd, cwd=task.cwd, env=task.env, capture_output=True, text=True, check=True)
    return res.stdout.strip().split(";")[0]


# ── plan and controller ───────────────────────────────────────────────────────


def site_config(config_path: Path = CONFIG) -> dict:
    """Return `config_path` as the compute nodes see it (config_local.yml, config_hpc.yml layered)."""
    from config_utils import load_hpc_config

    try:
        return load_hpc_config(config_path)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"harness: {exc}") from exc


def load_plan(path: Path, site: dict | None = None) -> dict:
    """Read and check a plan; with `site` (`site_config()`), fill in its site values.

    state_dir defaults to <hpc.state_root>/<plan name>, cwd to paths.code_root, and each job
    step gets the resources of its profile in `resources`.
    """
    plan = yaml.safe_load(Path(path).read_text())
    defaults = {"state_dir": ("hpc", "state_root"), "cwd": ("paths", "code_root")}
    for key, (section, site_key) in defaults.items():
        if key not in plan and site is not None:
            value = (site.get(section) or {}).get(site_key)
            if not value:
                raise SystemExit(f"{path}: no {key}: {section}.{site_key} is not set (config_hpc.yml)")
            plan[key] = f"{str(value).rstrip('/')}/{plan['name']}" if key == "state_dir" else value
        if key not in plan:
            continue
        value = os.path.expandvars(str(plan[key]))
        # Every step, job and the sbatch stand-in run in other directories: a relative or
        # half-expanded path would put the queue somewhere the controller does not look.
        if "$" in value or not value.startswith("/") and not Path(value).is_absolute():
            raise SystemExit(f"{path}: {key} {value!r} must be an absolute path (unset variable?)")
        plan[key] = Path(value) if key == "state_dir" else value
    ids = [s["id"] for s in plan["steps"]]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{path}: duplicate step ids")
    for s in plan["steps"]:
        missing = [a for a in s.get("after", []) if a not in ids]
        if missing:
            raise SystemExit(f"{path}: step {s['id']} waits for unknown step(s) {missing}")
        if ("gate" in s) == ("run" in s) or "gate" in s and ("job" in s or "resume" in s):
            raise SystemExit(f"{path}: step {s['id']} needs either `run` (optionally with `job` and `resume`) "
                             f"or `gate`")
        progress = s.get("progress", [])
        if not isinstance(progress, (str, list)) or isinstance(progress, list) and not all(
                isinstance(p, str) for p in progress):
            raise SystemExit(f"{path}: step {s['id']}: `progress` takes `gfm_hpc progress` arguments, "
                             "one string or a list of them")
        if "job" in s:
            s["resources"] = job_resources(path, s, site)
    return plan


def job_resources(path: Path, step: dict, site: dict | None) -> dict | None:
    """Return the resources of a job step's profile (None without `site`); refuse site values."""
    from hpc_common import resolve_profile

    job = step["job"]
    if not isinstance(job, dict) or "profile" not in job:
        raise SystemExit(f"{path}: step {step['id']}: give the job's resources as {{profile: <hpc.profiles entry>}}")
    other = sorted(set(job) - {"profile", *JOB_OVERRIDES})
    if other:
        raise SystemExit(f"{path}: step {step['id']}: job keys {other}: a step may change only "
                         f"{', '.join(JOB_OVERRIDES)} of its profile (partition and account: config_hpc.yml)")
    if site is None:
        return None
    try:
        return resolve_profile(site["hpc"], job["profile"], {k: v for k, v in job.items() if k != "profile"})
    except (KeyError, ValueError) as exc:
        raise SystemExit(f"{path}: step {step['id']}: {exc.args[0]}") from exc


def check_requires(plan: dict) -> None:
    # Checked before anything is queued: a job missing a file fails only after its queue wait.
    cwd = Path(plan.get("cwd", "."))
    missing = [r for r in plan.get("requires", []) if not (cwd / r).exists()]
    if missing:
        raise SystemExit(f"plan {plan['name']}: missing under {cwd}: {', '.join(missing)}")


def _state_path(plan: dict) -> Path:
    return plan["state_dir"] / "steps.json"


def load_step_states(plan: dict) -> dict[str, dict]:
    p = _state_path(plan)
    states = json.loads(p.read_text()) if p.exists() else {}
    for st in states.values():
        if st["status"] == "done_with_failed_jobs":  # state files of controllers that let it pass
            st["status"] = "failed"
    return states


def _requests_dir(plan: dict) -> Path:
    return plan["state_dir"] / "requests"


def request_status(plan: dict, step: str, status: str) -> None:
    """Ask the controller (running, or the next one) to set a step to `status`."""
    _requests_dir(plan).mkdir(parents=True, exist_ok=True)
    (_requests_dir(plan) / step).write_text(status)


def pending_requests(plan: dict) -> dict[str, str]:
    d = _requests_dir(plan)
    return {p.name: p.read_text() for p in sorted(d.iterdir())} if d.exists() else {}


def save_step_states(plan: dict, states: dict) -> None:
    _write_json(_state_path(plan), states)


def step_env(plan: dict, step_id: str) -> dict[str, str]:
    env = dict(os.environ)
    env.update({k: os.path.expandvars(str(v)) for k, v in (plan.get("env") or {}).items()})
    env.update({"PATH": f"{HOME / 'bin'}:{env.get('PATH', '')}", "GFM_HARNESS_QUEUE": str(plan["state_dir"] / "queue"),
                "GFM_HARNESS_STATE_DIR": str(plan["state_dir"]),
                "GFM_HARNESS_STEP": step_id, "GFM_HARNESS_PYTHON": sys.executable,
                "GFM_HARNESS_PARTITION_CORES": json.dumps(plan.get("partition_cores") or {}),
                "GFM_REAL_SBATCH": real_sbatch()})
    return env


def job_script(plan: dict, step: dict, command: str = "run") -> Path:
    """Write the sbatch wrapper running a `job:` step's `command` ("run" or "resume") on its profile."""
    from hpc_common import THREAD_ENV, sbatch_header

    logs = plan["state_dir"] / "logs"
    lines = sbatch_header(f"h_{step['id']}", step["resources"], f"{logs}/{step['id']}")
    lines += [STEP_SHELL, THREAD_ENV, plan.get("preamble", ""), step[command]]
    path = plan["state_dir"] / "steps" / f"{step['id']}.sbatch"
    path.write_text("\n".join(lines) + "\n")
    return path


class Controller:
    def __init__(self, plan: dict, only: set[str] | None, allow_destructive: bool, poll_s: float):
        self.plan, self.only, self.allow_destructive, self.poll_s = plan, only, allow_destructive, poll_s
        self.max_cores = int(plan["max_cores"]) - int(plan.get("reserve_cores", 0))
        self.queue_dir = plan["state_dir"] / "queue"
        for d in ("queue", "logs", "steps"):
            (plan["state_dir"] / d).mkdir(parents=True, exist_ok=True)
        self.states = load_step_states(plan)
        self.procs: dict[str, subprocess.Popen] = {}
        for s in plan["steps"]:
            st = self.states.setdefault(s["id"], {"status": "pending"})
            # A command that ended before the restart left only its queued jobs, which this
            # controller keeps following; one that had not ended died with the controller.
            if st["status"] == "running" and s.get("job") is None and "command_rc" not in st:
                st["status"] = "interrupted"  # retry or mark-done

    def apply_requests(self) -> None:
        """Apply the retry / mark-done requests; one for a running step waits until it has ended.

        A request is the step's next status: "pending", "done", or "resume" (pending, to start
        with its `resume` command). Marking a gate done also waits until the steps it follows are
        done, since its dependants wait only on the gate.
        """
        steps = {s["id"]: s for s in self.plan["steps"]}
        for step, request in pending_requests(self.plan).items():
            if self.states.get(step, {}).get("status") == "running":
                continue
            if request == "done" and "gate" in steps.get(step, {}) and any(
                    self.states.get(a, {}).get("status") != "done" for a in steps[step].get("after", [])):
                continue
            resume = request == "resume"
            self.states[step] = {"status": "pending", "command": "resume"} if resume else {"status": request}
            save_step_states(self.plan, self.states)
            (_requests_dir(self.plan) / step).unlink()
            log(f"step {step} set to {request} on request")

    def start_step(self, step: dict) -> None:
        """Start a step: its `run` command, or `resume` when its pending state asks for it."""
        sid, started = step["id"], time.time()
        if "gate" in step:
            self.states[sid] = {"status": "awaiting_decision", "started": started}
            log(f"DECISION NEEDED at step {sid}: {step['gate'].strip()}\n"
                f"    then: python hpc/harness.py mark-done --plan <plan> {sid}")
            return
        pending = self.states.get(sid, {})
        command = "resume" if pending.get("command") == "resume" and "resume" in step else "run"
        state = {"status": "running", "started": started, "command": command,
                 **({"timeout_resumed": True} if pending.get("timeout_resumed") else {})}
        env = step_env(self.plan, sid)
        cwd = os.path.expandvars(self.plan.get("cwd", "."))
        if step.get("job"):
            script = job_script(self.plan, step, command)
            fake = enqueue([str(script)], self.queue_dir, sid, self.plan.get("partition_cores") or {}, env, cwd)
            self.states[sid] = {**state, "job_task": fake}
        else:
            log_file = open(self.plan["state_dir"] / "logs" / f"{sid}.log", "a")
            script = "\n".join([STEP_SHELL, self.plan.get("preamble", ""), step[command]])
            self.procs[sid] = subprocess.Popen(["bash", "-c", script], env=env, cwd=cwd,
                                               stdout=log_file, stderr=subprocess.STDOUT)
            self.states[sid] = state
        log(f"step {sid} started" + (" with its resume command" if command == "resume" else ""))

    def poll_tasks(self) -> list[Task]:
        tasks = load_tasks(self.queue_dir)
        live = [t for t in tasks if t.real_id and (t.state in LIVE)]
        states = slurm_states([t.real_id for t in live])
        for t in live:
            new = states.get(t.real_id, t.state)
            if new != t.state:
                t.state = new
                save_task(t, self.queue_dir)
        return tasks

    def release(self, tasks: list[Task]) -> None:
        by_id = {t.id: t for t in tasks}
        used = sum(t.cores for t in tasks if t.state in LIVE)
        order = {s["id"]: k for k, s in enumerate(self.plan["steps"])}
        waiting = sorted((t for t in tasks if t.state == "QUEUED"), key=lambda t: (order.get(t.step, 1e9), t.queued_at))
        patience = float(self.plan.get("backfill_patience_min", 30)) * 60
        for t in waiting:
            if t.cores > self.max_cores:
                t.state, t.error = "TOO_BIG", f"needs {t.cores} cores, budget {self.max_cores}"
                save_task(t, self.queue_dir)
                continue
            ready, dependency, never = dependency_ready(t, by_id)
            if never:
                t.state = "DEP_NEVER"
                save_task(t, self.queue_dir)
                continue
            if not ready:
                continue
            if used + t.cores > self.max_cores:
                if time.time() - t.queued_at > patience:
                    break  # stop backfilling so this one gets the next free cores
                continue
            try:
                t.real_id = submit(t, dependency)
                t.state, t.submitted_at = "SUBMITTED", time.time()
                used += t.cores
                log(f"submitted {t.step}: {Path(split_sbatch_args(t.argv)[1]).name} -> {t.real_id} "
                    f"({t.cores} cores, {used}/{self.max_cores} in use)")
            except subprocess.CalledProcessError as exc:
                t.state, t.error = "SUBMIT_FAILED", (exc.stderr or str(exc)).strip()
                log(f"submit failed {t.step} {t.argv}: {t.error}")
            save_task(t, self.queue_dir)

    def update_steps(self, tasks: list[Task]) -> None:
        by_step: dict[str, list[Task]] = {}
        for t in tasks:
            by_step.setdefault(t.step, []).append(t)
        for s in self.plan["steps"]:
            sid, st = s["id"], self.states[s["id"]]
            if st["status"] != "running":
                continue
            # Jobs of an earlier attempt still hold the step while live, but only this
            # attempt's decide its outcome.
            everything = by_step.get(sid, [])
            mine, _ = split_attempt(st, everything)
            if sid in self.procs:
                rc = self.procs[sid].poll()
                if rc is None:
                    continue
                del self.procs[sid]
                st["command_rc"] = rc
            elif "job_task" in st:
                job = next((t for t in everything if t.id == st["job_task"]), None)
                if job is None or job.state == "QUEUED" or job.state in LIVE:
                    continue
                st["command_rc"] = 0 if job.state == "COMPLETED" else 1
            if any(t.state == "QUEUED" or t.state in LIVE for t in everything):
                continue
            failed = [t for t in mine if t.state != "COMPLETED"]
            timed_out = [t for t in failed if t.state in CUT_OFF_STATES]
            # A job step's command_rc is its job's; a launcher's own failure is no timeout.
            launcher_failed = st["command_rc"] and "job_task" not in st
            if timed_out and not launcher_failed and "resume" in s and not st.get("timeout_resumed"):
                log("\n".join([f"step {sid}: {len(timed_out)} job(s) cut off (time limit, node failure or "
                               "preemption); resuming it once",
                               *(f"    {describe_job(t)}" for t in timed_out[:10])]))
                self.states[sid] = {"status": "pending", "command": "resume", "timeout_resumed": True}
                self.start_step(s)
                continue
            st.update(status="failed" if st["command_rc"] or failed else "done",
                      ended=time.time(), n_jobs=len(mine), n_failed_jobs=len(failed))
            log(f"step {sid} {st['status']} ({len(mine)} job(s), {len(failed)} not COMPLETED)")
            if st["status"] == "failed":
                again = " (its resume command)" if "resume" in s else ""
                log("\n".join([f"FAILED step {sid}: its dependants do not start. "
                               f"Rerun with: python hpc/harness.py retry --plan <plan> {sid}{again}",
                               *(f"    {describe_job(t)}" for t in failed[:10]),
                               *([f"    ... and {len(failed) - 10} more"] if len(failed) > 10 else [])]))
            log_path = self.plan["state_dir"] / "logs" / f"{sid}.log"
            if st["command_rc"] and log_path.exists():
                tail = log_path.read_text(errors="replace").splitlines()[-10:]
                log(f"FAILED step {sid}, end of {log_path}:\n" + "\n".join(f"    {line}" for line in tail))

    def start_ready_steps(self) -> int:
        """Start every pending step whose waits are met; return how many started.

        With --only, a wait on a step outside the selection counts as met unless it is pending.
        """
        started = 0
        for s in self.plan["steps"]:
            sid, st = s["id"], self.states[s["id"]]
            if st["status"] != "pending" or (self.only and sid not in self.only):
                continue
            if s.get("destructive") and not self.allow_destructive:
                continue
            after = [self.states[a]["status"] for a in s.get("after", [])
                     if not self.only or a in self.only or self.states[a]["status"] != "pending"]
            if all(a == "done" for a in after):
                self.start_step(s)
                started += 1
        return started

    def run(self) -> None:
        while True:
            self.apply_requests()
            self.start_ready_steps()
            tasks = self.poll_tasks()
            self.release(tasks)
            self.update_steps(load_tasks(self.queue_dir))
            save_step_states(self.plan, self.states)
            states = plan_states(self.plan, self.states)
            if not any(st["status"] == "running" for st in states.values()) and not self.start_ready_steps():
                print_status(self.plan)
                blocked = {sid: st["status"] for sid, st in states.items()
                           if st["status"] in ("failed", "interrupted", "awaiting_decision")
                           and (not self.only or sid in self.only)}
                if blocked:
                    log(f"never started: {', '.join(waiting_on(self.plan, self.states, set(blocked))) or 'none'}")
                    raise SystemExit("STOPPED: " + ", ".join(f"{sid} {status}" for sid, status in blocked.items())
                                     + " (retry or mark-done, then run again)")
                log("nothing left to run (steps still pending wait on a destructive step)")
                return
            time.sleep(self.poll_s)


def describe_job(task: Task) -> str:
    """Return one line on a failed job: script, state, SLURM id, log."""
    opts, script, _ = split_sbatch_args(task.argv)
    script_path = Path(script) if Path(script).is_absolute() else Path(task.cwd) / script
    try:
        opts = {**script_options(script_path), **opts}
    except OSError:
        pass
    out = str(opts.get("--output", "")).replace("%j", task.real_id or "%j")
    return " ".join([script_path.name, task.state, *([f"job {task.real_id}"] if task.real_id else []),
                     *([task.error] if task.error else []), *([f"log {out}"] if out and task.real_id else [])])


def plan_states(plan: dict, states: dict) -> dict[str, dict]:
    """Return the states of the plan's steps; steps.json also keeps steps removed from the plan."""
    ids = {s["id"] for s in plan["steps"]}
    return {sid: st for sid, st in states.items() if sid in ids}


def waiting_on(plan: dict, states: dict, blocked: set[str]) -> list[str]:
    """Return the pending steps that wait, directly or not, on a `blocked` step."""
    out: list[str] = []
    for s in plan["steps"]:
        if states[s["id"]]["status"] == "pending" and (set(s.get("after", [])) & (blocked | set(out))):
            out.append(s["id"])
    return out


def dependants(plan: dict, step: str) -> list[str]:
    """Return the steps that wait, directly or not, on `step`."""
    out: list[str] = []
    for s in plan["steps"]:
        if set(s.get("after", [])) & {step, *out}:
            out.append(s["id"])
    return out


def retry(plan: dict, step: str | None) -> None:
    """Request a rerun of `step`, or of every failed or interrupted step: `resume` if it has one, else `run`."""
    states = plan_states(plan, load_step_states(plan))
    if step is not None and step not in states:
        raise SystemExit(f"unknown or never-started step {step!r}")
    steps = [step] if step else [sid for sid, st in states.items() if st["status"] in ("failed", "interrupted")]
    if not steps:
        raise SystemExit("no failed or interrupted step")
    by_id = {s["id"]: s for s in plan["steps"]}
    for sid in steps:
        command = "resume" if "resume" in by_id[sid] else "run"
        request_status(plan, sid, "resume" if command == "resume" else "pending")
        print(f"step {sid}: pending, to {command} (picked up by the running controller, or by the next `run`)")
        stale = [d for d in dependants(plan, sid) if states.get(d, {}).get("status") == "done"]
        if stale:
            print(f"    WARNING: built on its earlier result and not rerun by this: {', '.join(stale)}")


def cancel(plan: dict) -> None:
    """scancel every live job of the plan; exit non-zero when scancel does."""
    ids = [t.real_id for t in load_tasks(plan["state_dir"] / "queue") if t.real_id and t.state in LIVE]
    if ids:
        res = subprocess.run(["scancel", *ids])
        if res.returncode:
            raise SystemExit(f"scancel exited {res.returncode} for {len(ids)} job(s) (its message above)")
    print(f"cancelled {len(ids)} job(s)")


def split_attempt(state: dict, tasks: list[Task]) -> tuple[list[Task], list[Task]]:
    """Split a step's jobs into those of its current attempt and those of earlier ones."""
    started = state.get("started")
    if started is None:
        return [], tasks
    return [t for t in tasks if t.queued_at >= started], [t for t in tasks if t.queued_at < started]


def _state_counts(tasks: list[Task]) -> str:
    counts: dict[str, int] = {}
    for t in tasks:
        counts[t.state] = counts.get(t.state, 0) + 1
    return ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))


def step_progress(plan: dict, step: dict) -> str:
    """Return the output of a step's `progress` monitors (`gfm_hpc progress <args>`, after the preamble)."""
    specs = [step["progress"]] if isinstance(step["progress"], str) else step["progress"]
    lines = [STEP_SHELL, plan.get("preamble", ""),
             *(f'gfm_hpc progress {spec} || echo "(gfm_hpc progress {spec} exited $?)"' for spec in specs)]
    res = subprocess.run(["bash", "-c", "\n".join(lines)], cwd=os.path.expandvars(plan.get("cwd", ".")),
                         env=step_env(plan, step["id"]), capture_output=True, text=True, timeout=900)
    return res.stdout + (res.stderr if res.returncode else "")


def print_status(plan: dict, progress: bool = False) -> None:
    """Print every step's state and job counts; with `progress`, the monitors of the running steps."""
    states = load_step_states(plan)
    tasks = load_tasks(plan["state_dir"] / "queue")
    live = sum(t.cores for t in tasks if t.state in LIVE)
    print(f"{plan['name']}: {live}/{plan['max_cores']} cores in use, {sum(t.state == 'QUEUED' for t in tasks)} "
          f"job(s) queued")
    requests = pending_requests(plan)
    for s in plan["steps"]:
        st = states.get(s["id"], {"status": "pending"})
        current, previous = split_attempt(st, [t for t in tasks if t.step == s["id"]])
        jobs = _state_counts(current)
        if previous:
            jobs += f"{'  ' if jobs else ''}(previous runs: {_state_counts(previous)})"
        flag = " [destructive]" if s.get("destructive") else ""
        if st.get("command") == "resume":
            flag += " [resume]"
        if s["id"] in requests:
            flag += f" [requested: {requests[s['id']]}]"
        print(f"  {s['id']:<28} {st['status']:<22} {jobs}{flag}")
        if progress and st["status"] == "running" and s.get("progress"):
            print("\n".join(f"      {line}" for line in step_progress(plan, s).rstrip().splitlines()))
        if st["status"] == "awaiting_decision":
            print(f"      DECISION NEEDED: {s['gate'].strip()}")


def build_parser() -> argparse.ArgumentParser:
    # No prefix matching: `--a` must not stand for `--allow-destructive`.
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("command", choices=["run", "status", "retry", "mark-done", "cancel"])
    parser.add_argument("step", nargs="?")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--only", nargs="+", default=None, metavar="STEP",
                        help="run: only these steps (their own order and waits)")
    parser.add_argument("--allow-destructive", action="store_true", help="run: also run steps marked destructive")
    parser.add_argument("--poll-s", type=float, default=60.0)
    parser.add_argument("--progress", action="store_true",
                        help="status: also run the `progress` monitors of the running steps")
    return parser


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "enqueue":  # the sbatch stand-in
        argv = sys.argv[3:] if sys.argv[2:3] == ["--"] else sys.argv[2:]
        fake = enqueue(argv, Path(os.environ["GFM_HARNESS_QUEUE"]), os.environ.get("GFM_HARNESS_STEP", "?"),
                       json.loads(os.environ.get("GFM_HARNESS_PARTITION_CORES") or "{}"))
        print(fake if "--parsable" in argv else f"Submitted batch job {fake}")
        return
    args = build_parser().parse_intermixed_args()  # `retry --plan p.yml step` as well as `retry step --plan p.yml`
    plan = load_plan(Path(args.plan), site_config())
    if args.command == "run":
        check_requires(plan)
        Controller(plan, set(args.only) if args.only else None, args.allow_destructive, args.poll_s).run()
    elif args.command == "status":
        print_status(plan, args.progress)
    elif args.command == "retry":
        retry(plan, args.step)
    elif args.command == "mark-done":
        if args.step not in load_step_states(plan):
            raise SystemExit(f"unknown or never-started step {args.step!r}")
        request_status(plan, args.step, "done")
        print(f"step {args.step}: done (picked up by the running controller, or by the next `run`)")
    else:
        cancel(plan)


if __name__ == "__main__":
    main()
