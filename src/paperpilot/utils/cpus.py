"""How many CPUs this process may use: the container's CPU quota, not the host's core count.

A container (Docker, Cloud Run) sees every core of the host in `os.cpu_count()`, but its cgroup
quota may allow far fewer; torch sizes its thread pool from the former, so the serving process
caps its threads at `container_cpus()` (Part 9).
"""

import math
import os
from pathlib import Path

CGROUP_ROOT = Path("/sys/fs/cgroup")
# cgroup v1 mounts the cpu controller as `cpu` or the combined `cpu,cpuacct`.
CGROUP_V1_DIRS = ("cpu", "cpu,cpuacct")


def _quota_cpus(quota: int, period: int) -> int | None:
    """CPUs of a quota (rounded up: 0.5 CPU is still one thread's worth); None if unlimited."""
    if quota <= 0 or period <= 0:
        return None
    return max(1, math.ceil(quota / period))


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def cgroup_v2_cpus(root: Path = CGROUP_ROOT) -> int | None:
    """CPUs from cgroup v2 `cpu.max` ("<quota> <period>" or "max <period>"); None when the file
    is missing, unreadable, malformed or unlimited."""
    text = _read(root / "cpu.max")
    if text is None:
        return None
    parts = text.split()
    if len(parts) != 2 or parts[0] == "max":
        return None
    try:
        return _quota_cpus(int(parts[0]), int(parts[1]))
    except ValueError:
        return None


def cgroup_v1_cpus(root: Path = CGROUP_ROOT) -> int | None:
    """CPUs from cgroup v1 `cpu.cfs_quota_us` / `cpu.cfs_period_us` (quota -1: unlimited);
    None when missing, malformed or unlimited."""
    for name in CGROUP_V1_DIRS:
        quota = _read(root / name / "cpu.cfs_quota_us")
        period = _read(root / name / "cpu.cfs_period_us")
        if quota is None or period is None:
            continue
        try:
            return _quota_cpus(int(quota), int(period))
        except ValueError:
            continue  # malformed here: try the other mount
    return None


def available_cpus() -> int:
    """CPUs this process may be scheduled on: its CPU affinity where the OS has one (Linux),
    else `os.cpu_count()`; at least 1."""
    getaffinity = getattr(os, "sched_getaffinity", None)
    if getaffinity is not None:
        try:
            return max(1, len(getaffinity(0)))
        except OSError:
            pass
    return os.cpu_count() or 1


def container_cpus(root: Path = CGROUP_ROOT, cpu_count: int | None = None) -> int:
    """The CPUs this process may use: the cgroup v2 quota, else the cgroup v1 quota, else
    `cpu_count` (default `available_cpus()`), never more than `cpu_count` and at least 1."""
    count = cpu_count if cpu_count is not None else available_cpus()
    quota = cgroup_v2_cpus(root)
    if quota is None:
        quota = cgroup_v1_cpus(root)
    return max(1, min(quota, count) if quota is not None else count)
