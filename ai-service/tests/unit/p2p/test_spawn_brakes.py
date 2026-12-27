"""No new self-play while the training queue is full; training is not affected.

Stand-ins only: no process is started and no real queue is read.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.coordination.queue_monitor import QueueType
from app.coordination.selfplay.node_targeting import NodeTargetingMixin
from scripts.p2p.orchestrators import job_orchestrator
from scripts.p2p.orchestrators.job_orchestrator import JobOrchestrator


@pytest.mark.parametrize(
    ("stop", "throttle", "reason", "allowed", "words"),
    [
        (False, None, "selfplay", True, "All safeguards passed"),
        (True, None, "gpu-selfplay-hex8-2p", False, "training queue at STOP level"),
        (False, 0.25, "selfplay", False, "throttled"),
        (False, 0.75, "selfplay", True, "All safeguards passed"),
        (True, None, "training-hex8_2p", True, "All safeguards passed"),
        (False, 0.25, "training-hex8_2p", True, "All safeguards passed"),
    ],
)
def test_new_process(monkeypatch, stop, throttle, reason, allowed, words) -> None:
    monkeypatch.setattr(job_orchestrator, "should_stop_production", lambda _: stop)
    monkeypatch.setattr(job_orchestrator, "should_throttle_production", lambda _: throttle is not None)
    monkeypatch.setattr(job_orchestrator, "get_throttle_factor", lambda _: throttle)
    monkeypatch.setattr(job_orchestrator.random, "random", lambda: 0.5)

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
