"""Process pools sized to the cores this process may use (on the HPC: the job's allocation)."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

_blas_limits = None


def available_cpus() -> int:
    """Return the number of cores this process may run on (under SLURM: the job's cores).

    GFM_CPUS (a share of the job, e.g. one of several tile loops in it) comes first, then
    SLURM_CPUS_PER_TASK: without CPU binding the affinity mask is the whole node.
    """
    if os.environ.get("GFM_CPUS"):
        return int(os.environ["GFM_CPUS"])
    if os.environ.get("SLURM_CPUS_PER_TASK"):
        return int(os.environ["SLURM_CPUS_PER_TASK"])
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # no affinity API outside Linux
        return os.cpu_count() or 1


def available_memory_bytes() -> int | None:
    """Return the memory this process may use (under SLURM: the job's), None when unknown.

    GFM_MEM_MB (a share of the job) first, then SLURM_MEM_PER_NODE (MB); else the free physical
    memory (Linux), None elsewhere.
    """
    if os.environ.get("GFM_MEM_MB"):
        return int(os.environ["GFM_MEM_MB"]) * 1024 * 1024
    if os.environ.get("SLURM_MEM_PER_NODE"):
        return int(os.environ["SLURM_MEM_PER_NODE"]) * 1024 * 1024
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):  # no sysconf outside POSIX
        return None


def workers_for_memory(n_tasks: int, worker_bytes: int, reserved_bytes: int = 0, fill: float = 0.85) -> int:
    """Return how many of `n_tasks` can run at once on the cores and in `fill` of the memory.

    `worker_bytes` is one task's peak, `reserved_bytes` what the parent holds; at least 1.
    """
    workers = min(available_cpus(), n_tasks)
    memory = available_memory_bytes()
    if memory is not None:
        workers = min(workers, int((fill * memory - reserved_bytes) // worker_bytes))
    return max(1, workers)


def _single_blas_thread() -> None:
    # threadpoolctl (a scikit-learn dependency) resizes BLAS pools already started in a forked
    # worker, where OMP_NUM_THREADS no longer has an effect. numpy is imported first so a
    # spawned worker (Windows) has its BLAS loaded before the limit is set.
    import numpy  # noqa: F401
    from threadpoolctl import threadpool_limits

    global _blas_limits
    _blas_limits = threadpool_limits(1)


def _init_worker(initializer, initargs: tuple) -> None:
    _single_blas_thread()
    if initializer is not None:
        initializer(*initargs)


def process_pool(workers: int | None = None, initializer=None, initargs: tuple = ()) -> ProcessPoolExecutor:
    """Return a pool of `workers` processes (default: `available_cpus()`), one BLAS thread each.

    One BLAS thread per worker keeps N workers on N cores rather than N workers times N threads.
    `initializer(*initargs)` then runs once per worker, e.g. to hand it large shared inputs.
    """
    return ProcessPoolExecutor(workers or available_cpus(), initializer=_init_worker,
                               initargs=(initializer, initargs))
