"""No new self-play while the training queue is full; training is not affected.

A temporary queue database and stand-ins only: no process is started.
"""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest

from app.coordination.queue_monitor import QueueMonitor, QueueType
from app.coordination.selfplay.node_targeting import NodeTargetingMixin
from scripts.p2p.orchestrators import job_orchestrator
from scripts.p2p.orchestrators.job_orchestrator import JobOrchestrator

FULL = 500_000  # hard limit of the training queue
OVER_SOFT_LIMIT = 100_000  # one in four may start


@pytest.fixture(autouse=True)
def room_on_the_machine(monkeypatch):
    """Not the disk and memory of the computer that runs the tests."""
    monkeypatch.setattr(job_orchestrator, "get_disk_usage", lambda: (40.0, 1.0, 1.0))
    monkeypatch.setattr(job_orchestrator, "get_memory_usage", lambda: (40.0, 1.0, 1.0))


@pytest.fixture
def queue(monkeypatch, tmp_path):
    monitor = QueueMonitor(tmp_path / "queue.db")
    monkeypatch.setattr(job_orchestrator, "get_queue_monitor", lambda: monitor)
    yield monitor
    monitor.close()


@pytest.mark.parametrize(
    ("length", "chance", "reason", "allowed", "words"),
    [
        (None, 0.5, "selfplay", True, "All safeguards passed"),
        (FULL, 0.0, "gpu-selfplay-hex8-2p", False, "training queue at STOP level"),
        (OVER_SOFT_LIMIT, 0.5, "selfplay", False, "throttled"),
        (OVER_SOFT_LIMIT, 0.2, "selfplay", True, "All safeguards passed"),
        (FULL, 0.5, "training-hex8_2p", True, "All safeguards passed"),
        (OVER_SOFT_LIMIT, 0.5, "training-hex8_2p", True, "All safeguards passed"),
    ],
)
def test_new_process(queue, monkeypatch, length, chance, reason, allowed, words) -> None:
    if length is not None:
        queue.report_depth(QueueType.TRAINING_DATA, length)
    monkeypatch.setattr(job_orchestrator.random, "random", lambda: chance)

    can_spawn, explanation = JobOrchestrator(SimpleNamespace()).can_spawn_process(reason)

    assert can_spawn is allowed
    assert words in explanation


def test_an_old_queue_length_is_not_used(queue, caplog) -> None:
    queue.report_depth(QueueType.TRAINING_DATA, FULL)
    jobs = JobOrchestrator(SimpleNamespace())
    conn = queue._get_connection()

    conn.execute("UPDATE queue_status SET last_updated = last_updated - 3500")
    assert jobs.can_spawn_process("selfplay")[0] is False

    conn.execute("UPDATE queue_status SET last_updated = last_updated - 200")
    assert jobs.can_spawn_process("selfplay")[0] is True
    assert jobs.can_spawn_process("selfplay")[0] is True
    assert caplog.text.count("more than an hour old") == 1


def test_an_unreadable_queue_database_does_not_raise(monkeypatch, caplog) -> None:
    def locked():
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(job_orchestrator, "get_queue_monitor", locked)

    assert JobOrchestrator(SimpleNamespace()).can_spawn_process("selfplay")[0] is True
    assert "database is locked" in caplog.text


def test_no_jobs_for_a_node_while_the_queue_is_full() -> None:
    asked = []
    scheduler = NodeTargetingMixin()
    scheduler._is_emergency_active_fn = None
    scheduler._should_stop_production_fn = lambda queue: asked.append(queue) or True
    scheduler._verbose = False

    assert scheduler.get_target_jobs_for_node(SimpleNamespace(node_id="node", memory_gb=64)) == 0
    assert asked == [QueueType.TRAINING_DATA]
