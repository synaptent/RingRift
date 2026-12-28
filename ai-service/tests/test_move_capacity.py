"""Per-process move admission holds the seat until native workers actually stop."""

import asyncio
import threading
from uuid import uuid4

import pytest
from fastapi import HTTPException, Response

from app import main
from app.ai.inference_evidence import record_no_search
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state


class Worker:
    def __init__(self, block=True):
        self.started = threading.Event()
        self.done = threading.Event()
        self.release = threading.Event()
        self.calls = 0
        if not block:
            self.release.set()

    def select_move(self, state):
        self.calls += 1
        self.started.set()
        assert self.release.wait(5), "test did not release worker"
        self.done.set()
        return GameEngine.get_valid_moves(state, 1)[0]

    def evaluate_position(self, state):
        return 0.0


def request():
    # Hexagonal level 7 is a cached search (MCTS) that needs no network file.
    state = create_initial_state(BoardType.HEXAGONAL, 2)
    state.id = str(uuid4())
    return main.MoveRequest(game_state=state, player_number=1, difficulty=7)


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["cancel", "timeout"])
async def test_no_reuse_or_second_worker_while_abandoned_search_finishes(
    monkeypatch, end
):
    first = Worker()
    next_worker = Worker(block=False)
    workers = iter((first, next_worker))
    monkeypatch.setattr(
        main, "_create_ai_instance", lambda *args, **kwargs: next(workers)
    )
    monkeypatch.setattr(main, "ai_instances", {})
    req = request()
    # Only the abandoned search should time out early. The replacement
    # worker must have its normal budget to produce a legal move.
    with monkeypatch.context() as initial:
        if end == "timeout":
            initial.setattr(main, "_selection_timeout", lambda _: 0.25)
        work = asyncio.create_task(main.get_ai_move(req, Response()))
        try:
            assert await asyncio.to_thread(first.started.wait, 2)
            if end == "cancel":
                work.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await work
            else:
                with pytest.raises(HTTPException) as timeout:
                    await asyncio.wait_for(work, 1.5)
                assert timeout.value.status_code == 504
            assert not main.ai_instances
            with pytest.raises(HTTPException) as busy:
                await main.get_ai_move(req, Response())
            assert busy.value.status_code == 503
            assert busy.value.detail == "ai_turn_in_progress"
            assert first.calls == 1
            assert next_worker.calls == 0
        finally:
            first.release.set()
            await asyncio.gather(work, return_exceptions=True)
    assert await asyncio.to_thread(first.done.wait, 2)
    for _ in range(100):
        try:
            result = await main.get_ai_move(req, Response())
            break
        except HTTPException as exc:
            assert exc.detail == "ai_turn_in_progress"
            await asyncio.sleep(0.01)
    else:
        pytest.fail("released worker never returned capacity")
    assert result.move is not None and next_worker.calls == 1


@pytest.mark.asyncio
async def test_saturation_rejects_other_games_without_blocking_the_event_loop(
    monkeypatch,
):
    from app.ai.move_capacity import MoveCapacity

    monkeypatch.setattr(main, "_move_capacity", MoveCapacity(1))
    monkeypatch.setattr(main, "ai_instances", {})
    worker = Worker()
    monkeypatch.setattr(main, "_create_ai_instance", lambda *args, **kwargs: worker)
    first = request()
    work = asyncio.create_task(main.get_ai_move(first, Response()))
    try:
        assert await asyncio.to_thread(worker.started.wait, 2)
        for req, detail in [
            (first, "ai_turn_in_progress"),
            (request(), "ai_capacity_exhausted"),
        ]:
            with pytest.raises(HTTPException) as busy:
                await asyncio.wait_for(main.get_ai_move(req, Response()), 0.5)
            assert busy.value.detail == detail
            assert busy.value.status_code == 503
        assert worker.calls == 1
    finally:
        worker.release.set()
        await work
    assert (await main.get_ai_move(request(), Response())).move is not None


@pytest.mark.asyncio
async def test_late_post_move_evaluation_is_missing_not_a_draw_or_a_reusable_tree(
    monkeypatch,
):
    worker = Worker(block=False)
    release = threading.Event()
    done = threading.Event()

    def stalled(state):
        assert release.wait(3)
        done.set()
        return 0.75

    monkeypatch.setattr(worker, "evaluate_position", stalled)
    monkeypatch.setattr(main, "_create_ai_instance", lambda *args, **kwargs: worker)
    monkeypatch.setattr(main, "AI_OPERATION_TIMEOUT", 0.15)
    monkeypatch.setattr(main, "ai_instances", {})
    req = request()
    try:
        result = await main.get_ai_move(req, Response())
        assert result.move is not None and result.evaluation is None
        assert result.fallback_reason is None
        assert not main.ai_instances
        with pytest.raises(HTTPException) as busy:
            await main.get_ai_move(req, Response())
        assert busy.value.detail == "ai_turn_in_progress"
    finally:
        release.set()
        assert await asyncio.to_thread(done.wait, 2)


@pytest.mark.asyncio
async def test_move_without_search_leaves_the_seat_free_for_the_next_decision(monkeypatch):
    """Scoring it could load the network for seconds after the reply was sent."""
    worker = Worker(block=False)
    choose = worker.select_move

    def at_random(state):
        record_no_search("random move")
        return choose(state)

    monkeypatch.setattr(worker, "select_move", at_random)
    monkeypatch.setattr(worker, "evaluate_position", lambda _: pytest.fail("scored"))
    monkeypatch.setattr(main, "_create_ai_instance", lambda *args, **kwargs: worker)
    monkeypatch.setattr(main, "ai_instances", {})
    req = request()
    for _ in range(2):
        result = await main.get_ai_move(req, Response())
        assert result.move is not None and result.evaluation is None
        assert result.fallback_reason is None
    assert worker.calls == 2 and len(main.ai_instances) == 1  # the same player, kept


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["timeout", "cancel"])
async def test_batch_reserves_every_seat_until_worker_exits(monkeypatch, end):
    from app.ai.move_capacity import MoveBusy, MoveCapacity
    from app.ai.tensor_gumbel_tree import MultiTreeMCTS
    from app.ai.turn_budget import decision_expired

    capacity = MoveCapacity(2)
    monkeypatch.setattr(main, "_move_capacity", capacity)
    first, second = request(), request()
    states = [first.game_state, second.game_state]
    pair = main.BatchMoveRequest(
        game_states=states, player_numbers=[1, 1], device="cpu", mode="tensor",
    )
    started, check, stopped, release = (threading.Event() for _ in range(4))

    def slow(*args):
        started.set()
        assert check.wait(5)
        if decision_expired():
            stopped.set()
        assert release.wait(5)
        return [], []

    monkeypatch.setattr(MultiTreeMCTS, "search_batch", slow)
    monkeypatch.setattr(main, "AI_OPERATION_TIMEOUT", .1 if end == "timeout" else 5.)
    task = asyncio.create_task(main.get_ai_moves_batch(pair))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        if end == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(HTTPException) as timeout:
                await task
            assert timeout.value.status_code == 504

        check.set()
        for state in states:
            with pytest.raises(MoveBusy, match="ai_turn_in_progress"):
                capacity.reserve(state.id, 1)
        with pytest.raises(HTTPException) as busy:
            await main.get_ai_moves_batch(pair)
        assert busy.value.status_code == 503
        assert busy.value.headers["Retry-After"]
        # One native batch worker counts as one, even when it owns two seats.
        free = capacity.reserve("another-game", 1)
        with pytest.raises(MoveBusy, match="ai_capacity_exhausted"):
            capacity.reserve("over-capacity", 1)
        free.close()
        assert await asyncio.to_thread(stopped.wait, 1)
        assert not decision_expired()
    finally:
        check.set()
        release.set()
        await asyncio.to_thread(capacity.executor.shutdown)
    for state in states:
        capacity.reserve(state.id, 1).close()


@pytest.mark.asyncio
async def test_cancellation_visible_to_single_search_but_not_next_request(monkeypatch):
    from app.ai.move_capacity import MoveCapacity
    from app.ai.turn_budget import decision_expired

    capacity = MoveCapacity(1)
    slot = capacity.reserve("first", 1)
    started, check, stopped = (threading.Event() for _ in range(3))

    def wait():
        started.set()
        assert check.wait(3)
        if decision_expired():
            stopped.set()

    work = asyncio.create_task(slot.run(wait))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        work.cancel()
        with pytest.raises(asyncio.CancelledError):
            await work
        check.set()
        assert await asyncio.to_thread(stopped.wait, 1)
        assert not await slot.run(decision_expired)
    finally:
        check.set()
        slot.close()
        await asyncio.to_thread(capacity.executor.shutdown)


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [False, True])
async def test_http_disconnect_signals_worker_but_preserves_seat_until_exit(monkeypatch, batch):
    """Exercise the ASGI boundary, including disconnect after a full body."""
    import time

    from app.ai.move_capacity import MoveBusy, MoveCapacity
    from app.ai.turn_budget import search_cancelled

    capacity = MoveCapacity(1)
    monkeypatch.setattr(main, "_move_capacity", capacity)
    started, stopped, release = (threading.Event() for _ in range(3))
    first = request()

    def wait_for_cancel(*_):
        started.set()
        deadline = time.monotonic() + 4
        while not release.wait(0.005) and time.monotonic() < deadline:
            if search_cancelled():
                stopped.set()
                release.wait(4)  # Emulate the last non-interruptible native operation.
                break
        return GameEngine.get_valid_moves(first.game_state, 1)[0]

    if batch:
        path = "/ai/moves_batch"
        payload = main.BatchMoveRequest(
            game_states=[first.game_state], player_numbers=[1], device="cpu", mode="tensor",
        )
        monkeypatch.setattr(main, "_select_batch", wait_for_cancel)
    else:
        path = "/ai/move"
        payload = first
        player = Worker(block=False)
        player.select_move = wait_for_cancel
        monkeypatch.setattr(main, "_create_ai_instance", lambda *_a, **_k: player)

    incoming = asyncio.Queue()
    sent = []
    body = payload.model_dump_json(by_alias=True).encode()
    incoming.put_nowait({"type": "http.request", "body": body[:15], "more_body": True})
    incoming.put_nowait({"type": "http.request", "body": body[15:], "more_body": False})
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "scheme": "http",
        "method": "POST", "path": path, "raw_path": path.encode(), "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "server": ("127.0.0.1", 80), "client": ("127.0.0.1", 5000),
    }

    async def send(message):
        sent.append(message)

    work = asyncio.create_task(main.app(scope, incoming.get, send))
    try:
        assert await asyncio.to_thread(started.wait, 2), sent
        incoming.put_nowait({"type": "http.disconnect"})
        assert await asyncio.to_thread(stopped.wait, 1), "disconnect never reached worker"
        await asyncio.wait_for(work, 1)
        assert [m["status"] for m in sent if m["type"] == "http.response.start"] == [499]
        with pytest.raises(MoveBusy, match="ai_turn_in_progress"):
            capacity.reserve(first.game_state.id, 1)
    finally:
        release.set()
        await asyncio.gather(work, return_exceptions=True)
        capacity.executor.shutdown(wait=True)
    assert capacity._requests == 0
    assert not capacity._active


@pytest.mark.asyncio
async def test_service_forwards_a_think_deadline_only_during_selection(monkeypatch):
    import time

    from app.ai.turn_budget import active_deadline

    seen = []
    worker = Worker(block=False)
    select = worker.select_move

    def record(state):
        seen.append((active_deadline(), time.monotonic()))
        return select(state)

    def evaluate(state):
        seen.append((active_deadline(), time.monotonic()))
        return 0.0

    worker.select_move = record
    worker.evaluate_position = evaluate
    monkeypatch.setattr(main, "_create_ai_instance", lambda *args, **kwargs: worker)
    monkeypatch.setattr(main, "ai_instances", {})
    await main.get_ai_move(request(), Response())
    deadline, start = seen[0]
    assert deadline is not None and 0 < deadline - start < 30
    assert seen[1][0] is None and active_deadline() is None


def test_probe_waits_for_abandoned_worker_before_next_game():
    capacity = main.MoveCapacity(1)
    assert capacity.wait_until_idle(0)
    slot = capacity.reserve("probe", 1)
    try:
        assert not capacity.wait_until_idle(0)
    finally:
        slot.close()
    assert capacity.wait_until_idle(0)
