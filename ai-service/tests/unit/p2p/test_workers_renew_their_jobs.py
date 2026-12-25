"""A worker says that it starts a job and that it still has it; only then may a job take long.

A made-up queue and stand-ins only: no node, daemon, game or training is started.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.coordination.job_reaper import JobReaperDaemon
from app.coordination.work_queue import WorkItem, WorkQueue, WorkStatus, WorkType
from app.coordination.work_queue_backends import RaftBackend
from app.utils.candidate_names import new_candidate_name
from scripts.p2p.handlers.work_queue import WorkQueueHandlersMixin
from scripts.p2p.loops.job_loops import WorkerPullConfig, WorkerPullLoop
from scripts.p2p.managers.worker_pull_controller import WorkerPullController

HOUR = 3600


@pytest.fixture
def queue(tmp_path):
    return make_queue(tmp_path)


def make_queue(tmp_path):
    queue = WorkQueue(db_path=tmp_path / "queue.db", use_raft=False)
    queue.policy_manager = None
    return queue


def add(queue, work_id="job", **changes):
    queue.add_work(WorkItem(work_id=work_id, work_type=WorkType.TRAINING, **changes), force=True)


def pass_time(queue, hours):
    """As if everything that the queue has noted had happened longer ago."""
    for item in queue.items.values():
        for name in ("created_at", "claimed_at", "started_at", "completed_at", "last_try_ended_at"):
            if getattr(item, name):
                setattr(item, name, getattr(item, name) - hours * HOUR)
        queue._save_item(item)


async def look_after(queue):
    """Everything that takes jobs away from workers."""
    queue.check_timeouts()
    queue.cleanup_stale_items()
    queue._inline_cleanup()
    reaper = JobReaperDaemon.__new__(JobReaperDaemon)
    reaper.work_queue, reaper.job_timeouts = queue, {"training": HOUR}
    reaper.stats = MagicMock()
    for job in await reaper._get_timed_out_jobs():
        queue.timeout_work(job["work_id"])


# ----------------------------------------------------------------- the queue


@pytest.mark.asyncio
async def test_a_job_may_take_long_while_its_worker_reports(queue):
    add(queue, timeout_seconds=HOUR)
    queue.claim_work("a")

    for _ in range(12):
        assert queue.renew_work("job", "a") == "held"
        pass_time(queue, hours=0.5)
        await look_after(queue)

    item = queue.items["job"]
    assert (item.status, item.claimed_by, item.attempts) == (WorkStatus.RUNNING, "a", 1)
    assert queue.complete_work("job", {"node_id": "a"})


@pytest.mark.asyncio
@pytest.mark.parametrize("started", [False, True])
async def test_a_dead_worker_loses_its_job(queue, started):
    add(queue, timeout_seconds=HOUR)
    queue.claim_work("a")
    assert queue.renew_work("job", "a", started=started) == "held"
    pass_time(queue, hours=0.9)
    await look_after(queue)
    assert queue.items["job"].claimed_by == "a"

    pass_time(queue, hours=0.2)
    queue.check_timeouts()

    assert queue.items["job"].status == WorkStatus.PENDING
    assert queue.renew_work("job", "a") == "lost"
    assert queue.claim_work("b").work_id == "job"
    assert queue.renew_work("job", "a") == "lost"
    assert queue.renew_work("job", "b") == "held"


def test_a_result_counts_while_the_job_waits_for_another_node(queue, tmp_path, caplog):
    """The leader was away for longer than the limit, and the worker went on."""
    add(queue, timeout_seconds=HOUR)
    queue.claim_work("a")
    pass_time(queue, hours=2)
    queue.check_timeouts()
    assert queue.items["job"].status == WorkStatus.PENDING

    assert queue.complete_work("job", {"node_id": "a", "games": 1})
    assert not queue.complete_work("job", {"node_id": "a", "games": 2})
    assert queue.claim_work("b") is None
    assert (queue.items["job"].status, queue.items["job"].result["games"]) == (WorkStatus.COMPLETED, 1)
    with closing(sqlite3.connect(tmp_path / "queue.db")) as db:
        status, result = db.execute("SELECT status, result FROM work_items WHERE work_id = 'job'").fetchone()
    assert (status, json.loads(result)["games"]) == ("completed", 1)
    assert make_queue(tmp_path).claim_work("b") is None


def test_a_job_that_nobody_tried_has_no_result(queue):
    add(queue)
    assert not queue.complete_work("job", {"node_id": "a"})
    assert queue.items["job"].status == WorkStatus.PENDING


@pytest.mark.parametrize("raft_is_there", [True, False])
def test_without_raft_its_replacement_renews(queue, raft_is_there):
    add(queue)
    queue.claim_work("a")
    raft = RaftBackend(queue._get_backend_impl(), lambda: MagicMock() if raft_is_there else None)
    assert raft.renew_item("job", "a", 1.0).success is not raft_is_there


@pytest.mark.asyncio
async def test_a_waiting_job_is_renewed_without_a_start(queue):
    """It waits on its node for the jobs that the node took with it."""
    add(queue, timeout_seconds=10 * HOUR)
    queue.claim_work("a")
    for _ in range(4):
        assert queue.renew_work("job", "a", started=False) == "held"
        pass_time(queue, hours=0.9)
        await look_after(queue)

    assert (queue.items["job"].status, queue.items["job"].started_at) == (WorkStatus.CLAIMED, 0.0)


def test_a_renewal_outlasts_a_restart_of_the_queue(queue, tmp_path):
    add(queue, timeout_seconds=HOUR)
    queue.claim_work("a")
    pass_time(queue, hours=0.9)
    queue.renew_work("job", "a")
    pass_time(queue, hours=0.9)

    queue = make_queue(tmp_path)

    assert queue.check_timeouts() == []
    assert queue.renew_work("job", "a") == "held"


def test_a_second_try_starts_anew(queue):
    """The first start must not count for it, or a dead second worker would keep the job."""
    add(queue, timeout_seconds=10 * HOUR)
    queue.claim_work("a")
    queue.renew_work("job", "a")
    queue.fail_work("job", "error", "a")
    queue.claim_work("b")
    assert queue.items["job"].started_at == 0.0
    assert queue._get_backend_impl().get_item("job")["started_at"] == 0.0

    pass_time(queue, hours=1.1)

    assert queue.cleanup_stale_items()["reset_stale_claimed"] == 1


def test_answers_about_other_jobs(queue):
    add(queue)
    assert queue.renew_work("job", "a") == "lost"  # Never claimed
    assert queue.renew_work("missing", "a") == "unknown"
    queue.claim_work("a")
    queue.cancel_work("job")
    assert queue.renew_work("job", "a") == "lost"


@pytest.fixture
def handed_out_twice(queue):
    """Node a was silent for too long, so node b has its job now."""
    add(queue, timeout_seconds=HOUR)
    queue.claim_work("a")
    queue.renew_work("job", "a")
    pass_time(queue, hours=1.1)
    queue.check_timeouts()
    queue.claim_work("b")
    queue.renew_work("job", "b")
    return queue


@pytest.mark.parametrize("first, second", [("a", "b"), ("b", "a")])
@pytest.mark.parametrize("end", ["has a result", "fails"])
def test_the_first_result_stays(handed_out_twice, tmp_path, caplog, first, second, end):
    queue = handed_out_twice
    assert queue.complete_work("job", {"node_id": first, "loss": 1.5})

    with caplog.at_level(logging.WARNING):
        if end == "fails":
            assert not queue.fail_work("job", "late error", second)
        else:
            assert not queue.complete_work("job", {"node_id": second, "loss": 2.5})

    stored = queue._get_backend_impl().get_item("job")
    for status, result in [
        (queue.items["job"].status, queue.items["job"].result), (stored["status"], stored["result"]),
    ]:
        assert (status, result) == ("completed", {"node_id": first, "loss": 1.5})
    message = caplog.messages[-1]
    assert "job" in message and f"from {second}" in message
    assert ("late error" if end == "fails" else "2.5") in message


def test_a_failure_of_the_old_node_leaves_the_new_one_alone(handed_out_twice):
    queue = handed_out_twice

    assert not queue.fail_work("job", "error", "a")
    assert (queue.items["job"].status, queue.items["job"].claimed_by) == (WorkStatus.RUNNING, "b")

    assert queue.fail_work("job", "error", "b")
    assert queue.items["job"].status == WorkStatus.PENDING


# ---------------------------------------------------------------- the worker


def job(work_id):
    return {"work_id": work_id, "work_type": "training"}


def make_loop(execute, answer="held", batch=(), single=None, **config):
    """A worker's loop whose leader answers renewals with answer(work_id, started)."""
    renew = AsyncMock(side_effect=answer if callable(answer) else lambda *_: answer)
    report = AsyncMock()
    loop = WorkerPullLoop(
        is_leader=lambda: False,
        get_leader_id=lambda: "leader",
        get_self_metrics=lambda: {"has_gpu": True, "gpu_percent": 0.0, "max_selfplay_slots": 8},
        claim_work_from_leader=AsyncMock(return_value=single),
        claim_work_batch_from_leader=AsyncMock(return_value=list(batch)),
        execute_work=execute,
        report_work_result=report,
        renew_work=renew,
        config=WorkerPullConfig(renew_interval_seconds=0.02, **config),
    )
    return loop, renew, report


def reported(report):
    return [(call.args[0]["work_id"], call.args[1]) for call in report.await_args_list]


@pytest.mark.asyncio
async def test_the_worker_reports_the_start_and_renews_all_its_jobs():
    renewals_at_start = []

    async def execute(work):
        renewals_at_start.append([call.args for call in renew.await_args_list])
        await asyncio.sleep(0.1)
        return True

    loop, renew, report = make_loop(execute, batch=[job("one"), job("two")])
    await loop._run_once()

    assert renewals_at_start[0] == [("one", True)]
    during_first = renewals_at_start[1]
    assert during_first.count(("one", True)) > 1
    assert ("two", False) in during_first
    assert during_first[-1] == ("two", True)
    assert reported(report) == [("one", True), ("two", True)]

    calls = renew.await_count
    await asyncio.sleep(0.06)
    assert renew.await_count == calls  # Nothing is renewed after the end


@pytest.mark.asyncio
async def test_a_job_that_was_taken_back_is_not_started():
    execute = AsyncMock(return_value=True)
    loop, _, report = make_loop(
        execute, answer=lambda work_id, started: "lost" if work_id == "one" else "held",
        batch=[job("one"), job("two")],
    )
    await loop._run_once()

    assert [call.args[0]["work_id"] for call in execute.await_args_list] == ["two"]
    assert reported(report) == [("two", True)]
    assert loop.get_pull_stats()["work_lost"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [None, "unknown", OSError("no route")])
async def test_without_a_clear_answer_the_job_runs(answer):
    def reply(*_):
        if isinstance(answer, Exception):
            raise answer
        return answer

    loop, _, report = make_loop(AsyncMock(return_value=True), answer=reply, single=job("one"))
    await loop._run_once()

    assert reported(report) == [("one", True)]


@pytest.mark.asyncio
async def test_a_job_that_is_taken_back_later_goes_on(caplog):
    async def execute(work):
        await asyncio.sleep(0.1)
        return True

    answers = iter(["held"])
    loop, renew, report = make_loop(execute, answer=lambda *_: next(answers, "lost"), single=job("one"))
    with caplog.at_level(logging.WARNING):
        await loop._run_once()

    assert renew.await_count == 2  # The start, and the renewal that found out
    assert reported(report) == [("one", True)]
    assert "taken work one back" in caplog.text


@pytest.mark.asyncio
async def test_a_job_that_takes_too_long_counts_as_failed():
    async def execute(work):
        await asyncio.sleep(10 if work["work_id"] == "one" else 0)
        return True

    first = job("one")
    loop, _, report = make_loop(execute, batch=[first, job("two")], max_job_seconds=0.05)
    await loop._run_once()

    assert reported(report) == [("one", False), ("two", True)]
    assert first["error"].startswith("job_timeout")


def test_a_round_has_time_for_all_its_jobs():
    """The usual limit of 5 minutes cut off training, which then never reported a result."""
    loop, _, _ = make_loop(AsyncMock())
    config = loop.config
    assert config.max_job_seconds > 4 * HOUR  # Training on large boards stops itself then
    assert loop.run_timeout > config.batch_claim_max_items * config.max_job_seconds


# --------------------------------------------------- between worker and leader


class Leader(WorkQueueHandlersMixin):
    is_leader, node_id, leader_id = True, "leader", "leader"
    _queue_populator = None


class Session:
    """Hands the worker's requests to the leader's handlers, without a network."""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    def post(self, url, json, headers):
        return Answer(url, json)


class Answer:
    def __init__(self, url, body):
        self.handler = getattr(Leader(), "handle_work_" + url.rsplit("/", 1)[1])
        self.request = MagicMock(json=AsyncMock(return_value=body))

    async def __aenter__(self):
        response = await self.handler(self.request)
        return SimpleNamespace(status=response.status, json=AsyncMock(return_value=json.loads(response.body)))

    async def __aexit__(self, *_):
        return False


def worker(node_id):
    controller = WorkerPullController()
    controller._get_leader_id = lambda: "leader"
    controller._get_node_id = lambda: node_id
    controller._get_leader_peer = lambda: SimpleNamespace(host="leader", port=1)
    return controller


@pytest.mark.asyncio
async def test_worker_and_leader_understand_each_other(handed_out_twice, caplog):
    queue = handed_out_twice
    queue.items["job"].config = {"board_type": "hex8", "num_players": 2}
    model_a, model_b = (f"models/{new_candidate_name('hex8_2p', work_id='job')}" for _ in range(2))
    with (
        patch("scripts.p2p.handlers.work_queue.get_work_queue", return_value=queue),
        patch("scripts.p2p.handlers.work_queue._event_bridge", MagicMock(emit=AsyncMock())) as events,
        patch("scripts.p2p.connection_pool.get_client_session", lambda timeout: Session()),
        patch.object(Leader, "_write_training_marker", MagicMock(), create=True),
        patch.object(Leader, "_sync_then_emit_training_completed", AsyncMock(), create=True) as fetch,
    ):
        assert await worker("a").renew_work("job", True) == "lost"
        assert await worker("b").renew_work("job", True) == "held"
        assert await worker("b").renew_work("missing", True) == "unknown"

        # The old node fails: the job stays with the new one
        await worker("a").report_work_result({"work_id": "job", "error": "error"}, success=False)
        assert queue.items["job"].status == WorkStatus.RUNNING
        assert "didn't use the report on work job" in caplog.text
        caplog.clear()

        # The old node has the first result, so the model is fetched from there
        await worker("a").report_work_result({"work_id": "job", "result": {"model_path": model_a}}, success=True)
        assert "didn't use the report" not in caplog.text
        await worker("b").report_work_result({"work_id": "job", "result": {"model_path": model_b}}, success=True)
        assert "didn't use the report on work job" in caplog.text
        await asyncio.sleep(0)

    assert queue.items["job"].result == {"model_path": model_a, "node_id": "a"}
    assert [call.args[1]["node_id"] for call in events.emit.await_args_list] == ["a"]
    assert [call.kwargs["node_id"] for call in fetch.call_args_list] == ["a"]


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [{"work_id": "job"}, {"node_id": "a"}])
async def test_a_renewal_names_job_and_node(queue, body):
    with patch("scripts.p2p.handlers.work_queue.get_work_queue", return_value=queue):
        response = await Leader().handle_work_renew(MagicMock(json=AsyncMock(return_value=body)))
    assert response.status == 400
