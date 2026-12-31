"""The container CPU count from fake cgroup files (v2 cpu.max, v1 cfs quota, fallback)."""

from pathlib import Path

import pytest

from paperpilot.utils import cpus
from paperpilot.utils.cpus import cgroup_v1_cpus, cgroup_v2_cpus, container_cpus


def v2(root: Path, text: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "cpu.max").write_text(text)
    return root


def v1(root: Path, quota: str, period: str = "100000", folder: str = "cpu") -> Path:
    (root / folder).mkdir(parents=True, exist_ok=True)
    (root / folder / "cpu.cfs_quota_us").write_text(quota + "\n")
    (root / folder / "cpu.cfs_period_us").write_text(period + "\n")
    return root


@pytest.mark.parametrize(
    ("text", "cpus"),
    [
        ("200000 100000\n", 2),
        ("100000 100000", 1),
        ("50000 100000", 1),  # half a CPU is still one thread
        ("150000 100000", 2),  # rounded up
        ("max 100000", None),  # unlimited
        ("garbage", None),
        ("x 100000", None),
        ("0 100000", None),
    ],
)
def test_cgroup_v2(tmp_path: Path, text: str, cpus: int | None) -> None:
    assert cgroup_v2_cpus(v2(tmp_path, text)) == cpus


def test_cgroup_v1(tmp_path: Path) -> None:
    assert cgroup_v1_cpus(v1(tmp_path / "a", "300000")) == 3
    assert cgroup_v1_cpus(v1(tmp_path / "b", "-1")) is None  # unlimited
    assert cgroup_v1_cpus(v1(tmp_path / "c", "200000", folder="cpu,cpuacct")) == 2
    assert cgroup_v1_cpus(v1(tmp_path / "d", "nan")) is None
    assert cgroup_v1_cpus(tmp_path / "none") is None
    # malformed under cpu/: the combined cpu,cpuacct/ mount is still read
    both = v1(v1(tmp_path / "e", "junk"), "200000", folder="cpu,cpuacct")
    assert cgroup_v1_cpus(both) == 2


def test_container_cpus_prefers_v2_then_v1_then_the_cpu_count(tmp_path: Path) -> None:
    both = v1(v2(tmp_path / "both", "100000 100000"), "400000")
    assert container_cpus(both, cpu_count=8) == 1
    unlimited_v2 = v1(v2(tmp_path / "v1", "max 100000"), "400000")
    assert container_cpus(unlimited_v2, cpu_count=8) == 4
    assert container_cpus(tmp_path / "missing", cpu_count=8) == 8
    assert container_cpus(tmp_path / "missing", cpu_count=0) == 1  # never below 1


def test_container_cpus_never_exceeds_the_cpu_count(tmp_path: Path) -> None:
    assert container_cpus(v2(tmp_path, "1600000 100000"), cpu_count=4) == 4


def test_container_cpus_defaults_to_the_available_cpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cpus, "available_cpus", lambda: 6)
    assert container_cpus(tmp_path / "missing") == 6
    assert container_cpus(v2(tmp_path, "200000 100000")) == 2


def test_available_cpus_prefers_the_affinity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("os.cpu_count", lambda: 64)
    monkeypatch.setattr("os.sched_getaffinity", lambda pid: {0, 3}, raising=False)
    assert cpus.available_cpus() == 2

    def broken(pid: int) -> set[int]:
        raise OSError("no affinity")

    monkeypatch.setattr("os.sched_getaffinity", broken, raising=False)
    assert cpus.available_cpus() == 64
    monkeypatch.delattr("os.sched_getaffinity", raising=False)
    assert cpus.available_cpus() == 64
    monkeypatch.setattr("os.cpu_count", lambda: None)
    assert cpus.available_cpus() == 1
