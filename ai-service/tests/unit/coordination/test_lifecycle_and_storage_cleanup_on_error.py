"""Regression tests for error-path cleanup in HandlerBase, SyncPushDaemon, and LocalFileStorage."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest


def test_handler_base_rolls_back_state_and_subscriptions_when_on_start_fails() -> None:
    from app.coordination.contracts import CoordinatorStatus
    from app.coordination.handler_base import HandlerBase

    class _FlakyStartHandler(HandlerBase):
        def __init__(self) -> None:
            super().__init__(name="flaky_start_test", cycle_interval=1.0)
            self.attempts = 0
            self.subscribed = 0
            self.unsubscribed = 0

        def _subscribe_to_events(self) -> None:
            self.subscribed += 1

        def _unsubscribe_from_events(self) -> None:
            self.unsubscribed += 1

        async def _on_start(self) -> None:
            self.attempts += 1
            if self.attempts == 1:
                raise RuntimeError("startup dependency unavailable")

        async def _run_cycle(self) -> None:
            pass

    async def _run() -> None:
        handler = _FlakyStartHandler()
        with pytest.raises(RuntimeError, match="startup dependency unavailable"):
            await handler.start()

        assert handler.is_running is False
        assert handler._status == CoordinatorStatus.ERROR
        assert handler.subscribed == 1
        assert handler.unsubscribed == 1

        # Subsequent start() after rollback must succeed instead of silently no-oping
        await handler.start()
        try:
            assert handler.attempts == 2
            assert handler.is_running is True
            assert handler._status == CoordinatorStatus.RUNNING
        finally:
            await handler.stop()

    asyncio.run(_run())


def test_sync_push_daemon_closes_session_when_discover_coordinator_fails(
    monkeypatch,
) -> None:
    from app.coordination import sync_push_daemon as mod

    class _FakeSession:
        def __init__(self, **_kwargs) -> None:
            self.closed = False

        async def close(self) -> None:
            self.closed = True

    sessions: list[_FakeSession] = []

    def fake_session(**kwargs):
        sess = _FakeSession(**kwargs)
        sessions.append(sess)
        return sess

    monkeypatch.setattr(mod.aiohttp, "ClientSession", fake_session)
    monkeypatch.setattr(mod, "get_cluster_manifest", lambda: object())

    daemon = mod.SyncPushDaemon(config=mod.SyncPushConfig(enabled=True))

    async def fail_discover() -> None:
        raise RuntimeError("coordinator lookup failed")

    monkeypatch.setattr(daemon, "_discover_coordinator", fail_discover)

    async def _run() -> None:
        with pytest.raises(RuntimeError, match="coordinator lookup failed"):
            await daemon._on_start()

    asyncio.run(_run())
    assert len(sessions) == 1
    assert sessions[0].closed is True
    assert daemon._session is None


def test_local_file_storage_close_closes_file_even_when_flush_raises(
    monkeypatch, tmp_path: Path
) -> None:
    from app.training.cloud_storage import LocalFileStorage

    out_path = tmp_path / "samples.jsonl"
    storage = LocalFileStorage(path=out_path, compress=False, buffer_size=10)
    storage.write_line('{"sample": 1}')

    def fail_flush() -> None:
        raise OSError("no space left on device")

    monkeypatch.setattr(storage, "flush", fail_flush)

    with pytest.raises(OSError, match="no space left on device"):
        storage.close()

    assert storage._file.closed is True
