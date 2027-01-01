"""Unit tests for AI service cache release, reload invalidation, and DB cleanup."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from app import main as app_main


def _fake_entry(seat: tuple[str, int] | None = ("game-1", 1)) -> app_main.CachedAIInstance:
    return app_main.CachedAIInstance(
        ai=SimpleNamespace(last_root=object()),
        created_at=100.0,
        last_access=100.0,
        seat=seat,
    )


@pytest.mark.asyncio
async def test_clear_ai_cache_releases_idle_trees_and_skips_active_seat() -> None:
    """DELETE /ai/cache must release idle search trees without tearing down an active seat."""
    idle_entry = _fake_entry(("game-idle", 1))
    active_entry = _fake_entry(("game-active", 2))
    released: list[object] = []

    with (
        patch.dict(app_main.ai_instances, {"idle": idle_entry, "active": active_entry}, clear=True),
        patch.object(app_main._move_capacity, "is_active", side_effect=lambda seat: seat == ("game-active", 2)),
        patch.object(app_main, "release_player", side_effect=released.append),
    ):
        result = await app_main.clear_ai_cache()

    assert result["instances_removed"] == 2
    assert len(app_main.ai_instances) == 0
    assert released == [idle_entry.ai]


@pytest.mark.asyncio
async def test_reload_models_releases_trees_resets_gauge_and_clears_probe_cache() -> None:
    """POST /ai/reload_models must release idle AI trees, reset cache gauge, and clear _probe_cache."""
    idle_entry = _fake_entry(("game-reload", 1))
    released: list[object] = []
    probe_key = ("hex8", 2, 5, "mcts", "m1", Path("m1.pth"), "abc", None, "nn", False)

    app_main.AI_INSTANCE_CACHE_SIZE.set(7)
    with (
        patch.dict(app_main.ai_instances, {"k1": idle_entry}, clear=True),
        patch.dict(app_main._probe_cache, {probe_key: (1234.0, True)}, clear=True),
        patch.object(app_main._move_capacity, "is_active", return_value=False),
        patch.object(app_main, "release_player", side_effect=released.append),
        patch.object(app_main, "ADMIN_API_KEY", "test-secret"),
    ):
        result = await app_main.ai_reload_models(x_admin_key="test-secret")
        probe_after = dict(app_main._probe_cache)

    assert result["status"] == "ok"
    assert result["ai_instances_cleared"] == 1
    assert released == [idle_entry.ai]
    assert app_main.AI_INSTANCE_CACHE_SIZE._value.get() == 0.0
    assert probe_after == {}


@pytest.mark.asyncio
async def test_admin_velocity_closes_sqlite_connection_on_query_error(tmp_path: Path) -> None:
    """GET /admin/velocity must close its SQLite connection when a query fails."""
    fake_db = tmp_path / "unified_elo.db"
    fake_db.write_bytes(b"")

    fake_conn = MagicMock()
    fake_cursor = MagicMock()
    fake_cursor.execute.side_effect = sqlite3.OperationalError("no such table: elo_ratings")
    fake_conn.cursor.return_value = fake_cursor

    with (
        patch("sqlite3.connect", return_value=fake_conn),
        patch.object(Path, "exists", return_value=True),
        pytest.raises(HTTPException) as exc_info,
    ):
        await app_main.admin_velocity_dashboard(_=True)

    assert exc_info.value.status_code == 500
    fake_conn.close.assert_called_once()
