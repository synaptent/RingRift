"""Queued self-play is claimed by the nodes themselves; the leader doesn't push it.

A made-up queue and stand-ins only: no node, daemon or self-play is started.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.work_queue import WorkItem, WorkQueue, WorkStatus, WorkType
from scripts.p2p.loops.job_loops import WorkerPullLoop
from scripts.p2p.orchestrators.job_orchestrator import JobOrchestrator

NODE = "gh200-1"
JOB = {"board_type": "hex8", "num_players": 2, "engine_mode": "gumbel-mcts"}


@pytest.fixture
def queue(tmp_path):
    queue = WorkQueue(db_path=tmp_path / "queue.db", use_raft=False)
    queue.policy_manager = None
    with (
        patch("app.config.node_roles.node_allows_work_type", return_value=True),
        patch("app.coordination.work_queue.get_work_queue", return_value=queue),
    ):
        yield queue


def add(queue, work_type, priority=50):
    return queue.add_work(WorkItem(work_type=work_type, priority=priority, config=dict(JOB)))


async def push(queue, allowed, dispatched=True):
    """Run the leader's push once, with one strong node idle for two minutes."""
    peer = SimpleNamespace(
        node_id=NODE, is_alive=lambda: True, retired=False, has_gpu=True,
        gpu_name="NVIDIA GH200", gpu_percent=0.0, training_jobs=0, selfplay_jobs=0,
    )
    dispatch = AsyncMock(return_value=dispatched)
    p2p = SimpleNamespace(
        node_id="leader", peers={NODE: peer}, peers_lock=threading.RLock(),
        job_coordination_manager=SimpleNamespace(dispatch_queued_work=dispatch),
        start_work_distributed=queue.start_work,
        claim_work_distributed=lambda node_id, allowed: (
            item.to_dict() if (item := queue.claim_work(node_id, allowed)) else None
        ),
    )
    setattr(p2p, f"_wq_idle_since_{NODE}", time.time() - 120)
    policies = MagicMock()
    policies.get_allowed_work_types.return_value = set(allowed)
    with patch("app.coordination.node_policies.get_policy_manager", return_value=policies):
        count = await JobOrchestrator(p2p).auto_rebalance_from_work_queue()
    return count, [call.args[1]["work_id"] for call in dispatch.await_args_list]


@pytest.mark.asyncio
async def test_push_leaves_selfplay_in_the_queue(queue):
    work_id = add(queue, WorkType.SELFPLAY)

    assert await push(queue, {"selfplay", "training", "tournament"}) == (0, [])

    item = queue.items[work_id]
    assert (item.status, item.attempts, item.claimed_by) == (WorkStatus.PENDING, 0, "")


@pytest.mark.asyncio
async def test_push_still_sends_other_work(queue):
    selfplay = add(queue, WorkType.SELFPLAY, priority=90)
    tournament = add(queue, WorkType.TOURNAMENT, priority=10)

    assert await push(queue, {"selfplay", "tournament"}) == (1, [tournament])

    assert queue.items[tournament].status == WorkStatus.RUNNING
    assert queue.items[selfplay].status == WorkStatus.PENDING


@pytest.mark.asyncio
async def test_node_that_may_only_play_is_not_pushed_anything(queue):
    """The queue reads an empty list of work types as "any work"."""
    work_ids = [add(queue, WorkType.SELFPLAY), add(queue, WorkType.TOURNAMENT)]

    assert await push(queue, {"selfplay"}) == (0, [])

    assert {queue.items[work_id].status for work_id in work_ids} == {WorkStatus.PENDING}


@pytest.mark.asyncio
async def test_idle_node_gets_selfplay_by_its_own_request(queue):
    """One round of the node's own loop claims, runs and reports the item."""
    work_id = add(queue, WorkType.SELFPLAY)
    ran = []

    async def claim(capabilities):
        item = queue.claim_work(NODE, capabilities)
        return item.to_dict() if item else None

    async def execute(work):
        ran.append(work)
        return True

    async def report(work, success):
        assert success
        queue.complete_work(work["work_id"])

    loop = WorkerPullLoop(
        is_leader=lambda: False,
        get_leader_id=lambda: "leader",
        get_self_metrics=lambda: {
            "has_gpu": True, "gpu_percent": 0.0, "selfplay_jobs": 0, "max_selfplay_slots": 16,
        },
        claim_work_from_leader=claim,
        execute_work=execute,
        report_work_result=report,
    )
    # Sooner than the push, which waited for a full minute of idling
    assert loop.interval <= 10

    await loop._run_once()
    await loop._run_once()

    assert [work["work_id"] for work in ran] == [work_id]
    assert ran[0]["config"]["engine_mode"] == "gumbel-mcts"
    item = queue.items[work_id]
    assert (item.status, item.attempts) == (WorkStatus.COMPLETED, 1)
