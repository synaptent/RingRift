"""Regression tests for non-blocking, thread-safe GameReplayDB init in replay routes."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock

import pytest

from app.routes import replay


def test_replay_routes_offload_get_replay_db_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First-request GameReplayDB initialization must not block the asyncio event loop."""
    entered = threading.Event()
    release = threading.Event()
    observed: dict[str, object] = {}

    fake_db = MagicMock()
    fake_db.get_stats.return_value = {
        "total_games": 0,
        "games_by_board_type": {},
        "games_by_status": {},
        "games_by_termination": {},
        "total_moves": 0,
        "schema_version": 18,
    }

    def slow_get_replay_db():
        observed["thread_id"] = threading.get_ident()
        entered.set()
        observed["unblocked_by_event_loop"] = release.wait(timeout=0.15)
        return fake_db

    monkeypatch.setattr(replay, "get_replay_db", slow_get_replay_db)

    async def _driver() -> tuple[object, int]:
        loop_thread_id = threading.get_ident()
        task = asyncio.create_task(replay.get_stats())

        async def _unblock() -> None:
            for _ in range(200):
                if entered.is_set():
                    release.set()
                    return
                await asyncio.sleep(0.002)

        unblocker = asyncio.create_task(_unblock())
        try:
            result = await task
        finally:
            release.set()
            await unblocker
        return result, loop_thread_id

    result, loop_thread_id = asyncio.run(_driver())
    assert observed["unblocked_by_event_loop"] is True
    assert observed["thread_id"] != loop_thread_id
    assert result.totalGames == 0


def test_get_replay_db_concurrent_init_creates_single_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent callers must construct GameReplayDB once rather than leaking duplicates."""
    replay.reset_replay_db()
    created: list[MagicMock] = []
    start_barrier = threading.Barrier(4)
    init_entered = threading.Event()
    allow_finish = threading.Event()

    def slow_ctor(_db_path: str) -> MagicMock:
        inst = MagicMock()
        created.append(inst)
        init_entered.set()
        allow_finish.wait(timeout=0.2)
        return inst

    monkeypatch.setattr(replay, "GameReplayDB", slow_ctor)

    def _worker():
        start_barrier.wait()
        return replay.get_replay_db()

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(_worker) for _ in range(4)]
            assert init_entered.wait(timeout=1.0)
            # Let competing threads reach get_replay_db() before ctor finishes.
            threading.Event().wait(0.05)
            allow_finish.set()
            results = [f.result(timeout=2.0) for f in futures]
    finally:
        replay.reset_replay_db()

    assert len(created) == 1
    assert all(r is created[0] for r in results)
