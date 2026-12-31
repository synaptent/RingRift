"""Regression tests for FastAPI lifespan shutdown in app.main."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from app import main
from app.coordination.coordinator_base import CoordinatorRegistry
from app.coordination.daemon_manager import DaemonManager
from app.routes import replay


@pytest.fixture(autouse=True)
def _clean_singletons(monkeypatch: pytest.MonkeyPatch):
    """Isolate global singletons and default to inference-only mode."""
    monkeypatch.delenv("RINGRIFT_ORCHESTRATION", raising=False)
    monkeypatch.delenv("RINGRIFT_INFERENCE_ONLY", raising=False)
    monkeypatch.delenv("RINGRIFT_NODE_ROLE", raising=False)
    monkeypatch.delenv("RINGRIFT_START_DAEMONS", raising=False)
    monkeypatch.setattr(main, "HAS_EVENT_HELPERS", False)
    monkeypatch.setattr(main, "HAS_MODEL_CACHE", False)
    monkeypatch.setattr(main, "HAS_DB_UTILS", False)

    saved_dm = dict(DaemonManager._instances)
    saved_cr = CoordinatorRegistry._instance
    DaemonManager._instances.clear()
    CoordinatorRegistry._instance = None
    replay.reset_replay_db()
    try:
        yield
    finally:
        replay.reset_replay_db()
        DaemonManager._instances.clear()
        DaemonManager._instances.update(saved_dm)
        CoordinatorRegistry._instance = saved_cr


def test_inference_only_shutdown_creates_no_daemon_manager_or_coordinator_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[str] = []

    def _forbid_dm_init(self, *args, **kwargs):
        created.append("DaemonManager")
        raise RuntimeError("DaemonManager must not be created during inference-only shutdown")

    def _forbid_cr_init(self, *args, **kwargs):
        created.append("CoordinatorRegistry")
        raise RuntimeError("CoordinatorRegistry must not be created during inference-only shutdown")

    monkeypatch.setattr(DaemonManager, "__init__", _forbid_dm_init)
    monkeypatch.setattr(CoordinatorRegistry, "__init__", _forbid_cr_init)

    async def _run() -> None:
        async with main.lifespan(main.app):
            pass

    asyncio.run(_run())
    assert created == []
    assert not DaemonManager.has_instance()
    assert CoordinatorRegistry._instance is None


def test_lifespan_shutdown_closes_open_replay_db_without_creating_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "replay.db"
    monkeypatch.setenv("GAME_REPLAY_DB_PATH", str(db_path))

    # 1. When replay routes were never used, shutdown must not create a DB file.
    async def _run_unused() -> None:
        async with main.lifespan(main.app):
            pass

    asyncio.run(_run_unused())
    assert replay._db_instance is None
    assert not db_path.exists()

    # 2. When replay routes opened the DB, shutdown must close and clear it.
    closed: list[bool] = []

    async def _run_used() -> None:
        async with main.lifespan(main.app):
            db = replay.get_replay_db()
            real_close = db.close

            def _wrapped_close() -> None:
                closed.append(True)
                real_close()

            monkeypatch.setattr(db, "close", _wrapped_close)

    asyncio.run(_run_used())
    assert closed == [True]
    assert replay._db_instance is None


def test_lifespan_shutdown_still_shuts_down_existing_daemon_manager() -> None:
    manager = MagicMock(shutdown=AsyncMock())
    DaemonManager._instances[DaemonManager] = manager

    async def _run() -> None:
        async with main.lifespan(main.app):
            pass

    asyncio.run(_run())
    manager.shutdown.assert_awaited_once()
