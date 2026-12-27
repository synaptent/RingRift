"""A full disk or full memory holds back every new process; processor load does not.

Made-up measurements only: no process is started.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.utils import resource_guard
from scripts.p2p.orchestrators import job_orchestrator
from scripts.p2p.orchestrators.job_orchestrator import JobOrchestrator

BOTH = pytest.mark.parametrize("reason", ["training-hex8_2p", "gpu-selfplay-hex8-2p"])


@pytest.fixture(autouse=True)
def no_queue_length(monkeypatch):
    """Not the queue database of the computer that runs the tests."""
    queue = SimpleNamespace(get_status=lambda _: None)
    monkeypatch.setattr(job_orchestrator, "get_queue_monitor", lambda: queue)


@pytest.fixture
def machine(monkeypatch):
    """A machine with little to do; the tests change its figures."""
    figures = {"disk": 40.0, "memory": 40.0, "processor": 10.0}
    monkeypatch.setattr(job_orchestrator, "get_disk_usage", lambda: (figures["disk"], 1.0, 1.0))
    monkeypatch.setattr(job_orchestrator, "get_memory_usage", lambda: (figures["memory"], 1.0, 1.0))
    monkeypatch.setattr(resource_guard, "get_cpu_usage", lambda: (figures["processor"], 9.0, 1))
    return figures


@BOTH
def test_processor_load_alone_holds_back_nothing(machine, reason) -> None:
    machine["processor"] = 100.0

    assert JobOrchestrator(SimpleNamespace()).can_spawn_process(reason) == (True, "All safeguards passed")


@BOTH
@pytest.mark.parametrize(("what", "just_below", "limit"), [("disk", 90.2, 90.3), ("memory", 85.4, 85.6)])
def test_a_full_disk_or_memory_holds_back_every_new_process(machine, reason, what, just_below, limit) -> None:
    jobs = JobOrchestrator(SimpleNamespace())

    machine.update({what: just_below, "processor": 100.0})
    assert jobs.can_spawn_process(reason)[0] is True

    machine.update({what: limit, "processor": 0.0})
    can_spawn, explanation = jobs.can_spawn_process(reason)
    assert can_spawn is False
    assert f"{what} {limit}% used" in explanation

    machine[what] = 50.0  # measured anew: free again as soon as there is room
    assert jobs.can_spawn_process(reason)[0] is True


@BOTH
def test_a_missing_measurement_holds_back_nothing(monkeypatch, reason) -> None:
    def fails(*_):
        raise OSError("can't be read")

    monkeypatch.setattr(resource_guard.shutil, "disk_usage", fails)
    monkeypatch.setattr("psutil.virtual_memory", fails)

    assert JobOrchestrator(SimpleNamespace()).can_spawn_process(reason)[0] is True
