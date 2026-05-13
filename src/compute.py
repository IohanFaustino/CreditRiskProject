"""Compute-budget helpers.

Picks safe ``n_jobs`` values for sklearn / joblib parallel work so the
pipeline does not oversubscribe the host. Replaces the original
``n_jobs=-1`` calls that spawned 28 workers per call and, when nested
inside ``GridSearchCV``, oversubscribed the box at 28x28 = 784 logical
workers.

Public API:
    - ``available_cores()``: cgroup/affinity-aware logical-CPU count.
    - ``available_memory_gb()``: best-effort host/container memory.
    - ``optimal_n_jobs(...)``: single-level worker budget.
    - ``nested_n_jobs(...)``: ``(outer, inner)`` for nested parallelism.

Override knobs (env vars):
    MAX_JOBS        Hard cap on any returned value. ``0`` disables cap.
    JOBS_FRACTION   Fraction of detected cores to use (default 0.5).
    JOBS_RESERVE    Cores reserved for OS/MLflow/Docker (default 2).
    MEM_PER_JOB_GB  RAM per worker for memory-aware capping (default 1.5).
"""

from __future__ import annotations

import math
import os
from functools import lru_cache


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@lru_cache(maxsize=1)
def available_cores() -> int:
    """Logical CPUs the current process may use.

    Honors cgroup CPU quotas (Docker ``--cpus``) and affinity masks
    before falling back to ``os.cpu_count()``.
    """
    # cgroup v2: cpu.max -> "<quota> <period>" or "max <period>"
    try:
        with open("/sys/fs/cgroup/cpu.max") as fh:
            quota_s, period_s = fh.read().split()
        if quota_s != "max":
            quota = int(quota_s) / int(period_s)
            if quota > 0:
                return max(1, math.floor(quota))
    except (OSError, ValueError):
        pass

    # cgroup v1
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as fh:
            quota = int(fh.read())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as fh:
            period = int(fh.read())
        if quota > 0 and period > 0:
            return max(1, math.floor(quota / period))
    except (OSError, ValueError):
        pass

    # Affinity mask (taskset / numactl)
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass

    return max(1, os.cpu_count() or 1)


@lru_cache(maxsize=1)
def available_memory_gb() -> float:
    """Best-effort total memory in GiB visible to this process."""
    # cgroup v2
    try:
        with open("/sys/fs/cgroup/memory.max") as fh:
            raw = fh.read().strip()
        if raw != "max":
            return int(raw) / (1024**3)
    except (OSError, ValueError):
        pass

    # cgroup v1
    try:
        with open("/sys/fs/cgroup/memory/memory.limit_in_bytes") as fh:
            limit = int(fh.read())
        # cgroup v1 returns a sentinel near 2**63 when unbounded
        if 0 < limit < 2**62:
            return limit / (1024**3)
    except (OSError, ValueError):
        pass

    # /proc/meminfo MemTotal
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kib = int(line.split()[1])
                    return kib / (1024**2)
    except (OSError, ValueError):
        pass

    return 8.0  # conservative fallback


def optimal_n_jobs(
    reserve: int | None = None,
    fraction: float | None = None,
    mem_per_job_gb: float | None = None,
    cap: int | None = None,
    minimum: int = 1,
) -> int:
    """Pick a safe single-level ``n_jobs`` for sklearn/joblib.

    Algorithm:
        1. Start from ``available_cores()``.
        2. Subtract ``reserve`` (OS / MLflow / Docker overhead).
        3. Multiply by ``fraction`` (leave headroom for the system).
        4. Cap by RAM: ``available_memory_gb / mem_per_job_gb``.
        5. Cap by ``MAX_JOBS`` env or explicit ``cap``.
        6. Floor at ``minimum``.

    All parameters fall back to env vars (see module docstring) when
    ``None``, then to sane defaults.
    """
    reserve = _env_int("JOBS_RESERVE", 2) if reserve is None else reserve
    fraction = _env_float("JOBS_FRACTION", 0.5) if fraction is None else fraction
    mem_per_job_gb = (
        _env_float("MEM_PER_JOB_GB", 1.5) if mem_per_job_gb is None else mem_per_job_gb
    )
    env_cap = _env_int("MAX_JOBS", 0)
    hard_cap = cap if cap is not None else (env_cap if env_cap > 0 else None)

    cores = available_cores()
    usable = max(minimum, cores - max(0, reserve))
    scaled = max(minimum, math.floor(usable * fraction))

    if mem_per_job_gb > 0:
        mem_cap = max(minimum, math.floor(available_memory_gb() / mem_per_job_gb))
        scaled = min(scaled, mem_cap)

    if hard_cap is not None:
        scaled = min(scaled, max(minimum, hard_cap))

    return max(minimum, scaled)


def nested_n_jobs(
    outer_bias: float = 1.0,
    inner_min: int = 1,
    **kwargs,
) -> tuple[int, int]:
    """Pick ``(outer, inner)`` for nested parallel work (e.g. GridSearchCV
    of an already-parallel estimator like ``RandomForestClassifier``).

    Avoids the n*n oversubscription trap: ``outer * inner`` stays under
    the single-level budget. By default, gives the outer loop the full
    budget and pins inner workers to ``inner_min`` (sklearn's
    recommendation when the outer search is parallel).

    ``outer_bias`` in (0, 1] shrinks the outer split so some workers
    remain for the inner estimator. ``outer_bias=1.0`` => inner=1.
    """
    budget = optimal_n_jobs(**kwargs)
    if budget <= 1:
        return 1, 1

    if outer_bias >= 1.0:
        return budget, max(1, inner_min)

    outer = max(1, math.floor(math.sqrt(budget) * outer_bias * math.sqrt(budget)))
    outer = min(outer, budget)
    inner = max(inner_min, budget // max(1, outer))
    # Final guard: never exceed the budget.
    while outer * inner > budget and inner > inner_min:
        inner -= 1
    return outer, inner
