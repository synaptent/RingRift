"""No new process while the training queue is full or the machine is overloaded.

Stand-ins only: no process is started and no real load is read.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.coordination.queue_monitor import QueueType
from app.coordination.selfplay.node_targeting import NodeTargetingMixin
from scripts.p2p.orchestrators import job_orchestrator
from scripts.p2p.orchestrators.job_orchestrator import JobOrchestrator


@pytest.fixture
def set_load(monkeypatch):
    def set_to(stop: bool = False, throttle: float | None = None, level: int = 0) -> None:
        monkeypatch.setattr(job_orchestrator, "should_stop_production", lambda _: stop)
        monkeypatch.setattr(job_orchestrator, "should_throttle_production", lambda _: throttle is not None)
        monkeypatch.setattr(job_orchestrator, "get_throttle_factor", lambda _: throttle)
        monkeypatch.setattr(job_orchestrator, "get_degradation_level", lambda: level)
        monkeypatch.setattr(job_orchestrator.random, "random", lambda: 0.5)

    return set_to


@pytest.mark.parametrize(
    ("load", "reason", "allowed", "words"),
    [
        ({}, "selfplay", True, "All safeguards passed"),
        ({"stop": True}, "selfplay", False, "training queue at STOP level"),
        ({"stop": True}, "training", True, "All safeguards passed"),
        ({"throttle": 0.25}, "selfplay", False, "throttled"),
        ({"throttle": 0.75}, "selfplay", True, "All safeguards passed"),
        ({"level": 2}, "training", True, "All safeguards passed"),
        ({"level": 3}, "training", False, "heavy resource pressure"),
        ({"level": 4}, "training", False, "critical resource pressure"),
    ],
)
def test_new_process(set_load, load, reason, allowed, words) -> None:
    set_load(**load)

    can_spawn, explanation = JobOrchestrator(SimpleNamespace()).can_spawn_process(reason)

    assert can_spawn is allowed
    assert words in explanation


def test_no_jobs_for_a_node_while_the_queue_is_full() -> None:
    asked = []
    scheduler = NodeTargetingMixin()
    scheduler._is_emergency_active_fn = None
    scheduler._should_stop_production_fn = lambda queue: asked.append(queue) or True
    scheduler._verbose = False

    assert scheduler.get_target_jobs_for_node(SimpleNamespace(node_id="node", memory_gb=64)) == 0
    assert asked == [QueueType.TRAINING_DATA]
