"""Self-play that keeps failing at its start is paused, and its failure is reported.

Stand-ins only: no process, daemon or network is started.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qsl

import pytest

from app.coordination.work_queue import WorkItem, WorkQueue, WorkType
from scripts.p2p.handlers.work_queue import WorkQueueHandlersMixin
from scripts.p2p.managers.job_manager import JobManager
from scripts.p2p.managers.worker_pull_controller import WorkerPullController
from scripts.p2p.orchestrators.process_spawner_orchestrator import ProcessSpawnerOrchestrator
from scripts.p2p.selfplay_pauses import SelfplayPauses, pause_key, selfplay_pauses
from scripts.p2p.work_executors import selfplay_executor

KEY = "hex8:2:gumbel-mcts"
JOB = {"board_type": "hex8", "num_players": 2, "engine_mode": "gumbel-mcts"}


@pytest.fixture(autouse=True)
def clock():
    """A clock that moves only when a test says so."""
    now = SimpleNamespace(value=1000.0)
    with patch.object(SelfplayPauses, "now", lambda *_: now.value):
        yield now


def fail(pauses, clock, times=1):
    for _ in range(times):
        started = clock.value
        clock.value += 5
        pauses.record(KEY, started, succeeded=False)


def test_pauses_grow_to_a_maximum_and_log_one_error_each(clock, caplog):
    pauses = SelfplayPauses()
    fail(pauses, clock, 2)
    assert pauses.remaining(KEY) == 0
    lengths = []
    with caplog.at_level(logging.ERROR):
        for _ in range(7):
            fail(pauses, clock)
            lengths.append(pauses.remaining(KEY))
            clock.value += lengths[-1]
            assert pauses.remaining(KEY) == 0
    assert lengths == [300, 600, 1200, 2400, 3600, 3600, 3600]
    assert len(caplog.records) == len(lengths)


def test_jobs_started_together_lead_to_one_pause(clock, caplog):
    """A node with 8 graphics cards starts 8 jobs at once."""
    pauses = SelfplayPauses()
    clock.value += 5
    for _ in range(8):
        pauses.record(KEY, clock.value - 5, succeeded=False)
        clock.value += 0.1
    assert 299 < pauses.remaining(KEY) < 300
    assert len(caplog.records) == 1


@pytest.mark.parametrize("seconds, succeeded", [(5, True), (3000, True), (61, False)])
def test_a_good_or_long_job_clears_the_count(clock, seconds, succeeded):
    pauses = SelfplayPauses()
    fail(pauses, clock, 2)
    pauses.record(KEY, clock.value - seconds, succeeded)
    fail(pauses, clock, 2)
    assert pauses.remaining(KEY) == 0
    fail(pauses, clock)
    assert pauses.remaining(KEY) == 300  # and the first pause is a short one again


def test_only_the_failing_combination_is_paused(clock):
    pauses = SelfplayPauses()
    fail(pauses, clock, 3)
    assert pauses.active() == [KEY]
    for other in (("hex8", 2, "heuristic-only"), ("hex8", 3, "gumbel-mcts"), ("square8", 2, "gumbel-mcts")):
        assert pauses.remaining(pause_key(*other)) == 0


# The queue's jobs and the jobs of the /selfplay/start address


@pytest.fixture
def manager(tmp_path):
    manager = JobManager(
        ringrift_path=str(tmp_path),
        node_id="node",
        peers={},
        peers_lock=MagicMock(),
        active_jobs={},
        jobs_lock=MagicMock(),
    )
    with (
        patch.object(manager, "_get_script_path", return_value=str(Path(__file__))),
        patch.object(manager, "_check_disk_space", return_value=(True, "")),
        patch.object(manager, "_engine_mode_requires_gpu", return_value=False),
        patch.object(manager, "_should_use_gpu_tree", return_value=False),
        patch.object(manager, "_emit_task_event"),
    ):
        yield manager


def process(returncode, clock=None, seconds=0):
    async def communicate():
        if clock:
            clock.value += seconds
        return b"", b"checksum"

    return SimpleNamespace(returncode=returncode, pid=1, communicate=communicate)


async def run(manager):
    return await manager.run_gpu_selfplay_job(job_id="job", num_games=1, **JOB)


@pytest.mark.asyncio
async def test_job_manager_pauses_after_three_failures(manager, clock):
    with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=process(1))) as start:
        for _ in range(5):
            assert await run(manager) is False
        assert start.call_count == 3
        clock.value += 300
        start.return_value = process(0)
        assert await run(manager) is True
        assert await run(manager) is True
        assert start.call_count == 5


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", ["no script", "disk full", "cannot start", "unexpected error"])
async def test_a_job_that_never_starts_counts_too(manager, cause, tmp_path):
    with patch("asyncio.create_subprocess_exec", AsyncMock(side_effect=OSError("no memory"))):
        if cause == "no script":
            manager._get_script_path.return_value = str(tmp_path / "missing.py")
        elif cause == "disk full":
            manager._check_disk_space.return_value = (False, "disk full")
        elif cause == "unexpected error":
            manager._check_disk_space.side_effect = KeyError("unexpected")
        for _ in range(3):
            with pytest.raises(KeyError) if cause == "unexpected error" else nullcontext():
                assert await run(manager) is False
    assert selfplay_pauses.active() == [KEY]


@pytest.mark.asyncio
async def test_a_late_failure_does_not_pause(manager, clock):
    with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=process(1, clock, 90))) as start:
        for _ in range(5):
            assert await run(manager) is False
    assert start.call_count == 5


@pytest.mark.asyncio
@pytest.mark.parametrize("result", ["fails", "raises", "ends well", "keeps running", "paused"])
async def test_the_queue_learns_of_a_failure_at_the_start(result, clock, monkeypatch):
    """Every job used to be reported as completed when it had only been started."""
    never = asyncio.Event()

    async def job(**_):
        if result == "raises":
            raise RuntimeError("broken")
        if result == "keeps running":
            await never.wait()
        return result != "fails"

    if result == "paused":
        fail(selfplay_pauses, clock, 3)
    manager = SimpleNamespace(run_gpu_selfplay_job=MagicMock(side_effect=job))
    monkeypatch.setattr(selfplay_executor, "START_WATCH_SECONDS", 0.05)
    work = {"work_id": "w", "error": ""}
    with patch("scripts.p2p.managers.work_discovery_manager._is_selfplay_enabled_for_node", return_value=True):
        ok = await selfplay_executor.execute_selfplay_work(work, JOB, manager, MagicMock())
    never.set()
    assert ok is (result in ("ends well", "keeps running"))
    assert (KEY in work["error"]) is not ok
    assert manager.run_gpu_selfplay_job.called is (result != "paused")


# The leader leaves paused work to other nodes


@pytest.fixture
def queue(tmp_path):
    queue = WorkQueue(db_path=tmp_path / "queue.db")
    queue.policy_manager = None
    for work_type, config in (
        (WorkType.SELFPLAY, JOB),
        (WorkType.SELFPLAY, JOB | {"num_players": 3}),
        (WorkType.TOURNAMENT, JOB),
    ):
        queue.add_work(WorkItem(work_type=work_type, config=dict(config)))
    with patch("app.config.node_roles.node_allows_work_type", return_value=True):
        yield queue


async def claim(queue, node, batch, leader):
    """Claim until nothing is left, with the address the node really sends."""
    query = dict(parse_qsl(WorkerPullController._capabilities_param(["selfplay", "tournament"])))
    items = []
    for _ in range(4):
        if leader == "old":  # It knows nothing of pauses
            capabilities = query["capabilities"].split(",")
            found = queue.claim_work_batch(node, 5, capabilities) if batch else [queue.claim_work(node, capabilities)]
            items += [item.to_dict() for item in found if item]
            continue
        handler = WorkQueueHandlersMixin()
        handler.is_leader = True
        handler._is_unknown_node = lambda _: False
        handler._check_code_version = lambda _: None
        handler._check_node_capacity = MagicMock(return_value=(True, ""))
        handle = handler.handle_work_claim_batch if batch else handler.handle_work_claim
        with patch("scripts.p2p.handlers.work_queue.get_work_queue", return_value=queue):
            response = await handle(SimpleNamespace(query=query | {"node_id": node}))
        answer = json.loads(response.body)
        assert answer["status"] in ("claimed", "no_work_available")
        assert "selfplay" in [call.args[1] for call in handler._check_node_capacity.call_args_list]
        items += answer.get("items", []) + ([answer["work"]] if "work" in answer else [])
    return sorted((item["work_type"], item["config"]["num_players"], item["attempts"]) for item in items)


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize(
    "leader, claimed, left",
    [
        ("new", [("selfplay", 3, 1), ("tournament", 2, 1)], [("selfplay", 2, 1)]),
        ("old", [("tournament", 2, 1)], [("selfplay", 2, 1), ("selfplay", 3, 1)]),
    ],
)
async def test_a_paused_node_uses_up_no_attempts(queue, clock, batch, leader, claimed, left):
    """An old leader ignores the list, so it must not see a wish for self-play at all."""
    fail(selfplay_pauses, clock, 3)
    assert await claim(queue, "paused", batch, leader) == claimed
    selfplay_pauses.clear()
    assert await claim(queue, "healthy", batch, leader) == left  # each on its first attempt


# Jobs that the node starts for itself


@pytest.mark.asyncio
@pytest.mark.parametrize("starter", ["selfplay", "cpu_selfplay", "gpu_selfplay", "hybrid_selfplay", "gumbel_selfplay"])
async def test_the_nodes_own_jobs_pause_too(starter, tmp_path):
    p2p = MagicMock(ringrift_path=str(tmp_path), node_id="node", local_jobs={}, job_coordination_manager=None)
    p2p._get_ai_service_path.return_value = str(tmp_path)
    p2p._load_distributed_hosts.return_value = {}
    p2p.selfplay_scheduler.get_config_elo.return_value = 1500.0
    p2p.jobs.spawn_and_track_job.return_value = (SimpleNamespace(), MagicMock(poll=lambda: 1))
    spawner = ProcessSpawnerOrchestrator(p2p)
    options = {"job_id": "job", "job_type": starter, "board_type": "hex8", "num_players": 2}
    if starter in ("selfplay", "cpu_selfplay", "hybrid_selfplay"):
        options["engine_mode"] = "heuristic-only"
    if starter in ("gpu_selfplay", "hybrid_selfplay", "gumbel_selfplay"):
        options["cuda_visible_devices"] = "0"
    if starter == "gumbel_selfplay":
        options["simulation_budget"] = 64
    with (
        patch.object(spawner, "_local_selfplay_allowed", return_value=True),
        patch.object(spawner, "_monitor_selfplay_process", AsyncMock()),
    ):
        for attempt in range(5):
            job = await getattr(spawner, f"_start_{starter}_job")(**options)
            assert (job is not None) is (attempt < 3)
            await asyncio.sleep(0)  # lets the watcher see that the process has ended
    assert p2p.jobs.spawn_and_track_job.call_count == 3
