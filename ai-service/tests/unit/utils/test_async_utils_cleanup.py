"""Regression tests for SQLite closing and subprocess cancellation cleanup in async_utils."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.utils.async_utils import (
    SubprocessTimeoutError,
    async_sqlite_execute,
    async_sqlite_executemany,
    async_subprocess_run,
    async_subprocess_shell,
)


@pytest.mark.asyncio
async def test_async_sqlite_execute_and_executemany_close_connections(tmp_path: Path) -> None:
    """async_sqlite_execute and async_sqlite_executemany must close SQLite connections on exit."""
    db_path = tmp_path / "test.db"
    opened_conns: list[MagicMock] = []
    real_connect = sqlite3.connect

    def tracking_connect(*args, **kwargs):
        real_conn = real_connect(*args, **kwargs)
        wrapper = MagicMock(wraps=real_conn)
        wrapper.__enter__.side_effect = lambda: real_conn.__enter__()
        wrapper.__exit__.side_effect = lambda *exc: real_conn.__exit__(*exc)
        wrapper.closed = False

        def _close() -> None:
            wrapper.closed = True
            real_conn.close()

        wrapper.close.side_effect = _close
        opened_conns.append(wrapper)
        return wrapper

    with patch("app.utils.async_utils.sqlite3.connect", side_effect=tracking_connect):
        await async_sqlite_execute(
            db_path, "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)"
        )
        await async_sqlite_executemany(
            db_path,
            "INSERT INTO items (name) VALUES (?)",
            [("a",), ("b",)],
        )
        res = await async_sqlite_execute(db_path, "SELECT COUNT(*) FROM items")

    assert res.scalar == 2
    assert len(opened_conns) == 3
    assert all(c.closed for c in opened_conns), "Leaked open SQLite connection(s)"


@pytest.mark.asyncio
async def test_async_subprocess_run_kills_and_reaps_on_cancellation() -> None:
    """Cancelling async_subprocess_run must kill and reap the running child process."""
    proc = MagicMock()
    proc.returncode = None
    proc.kill = MagicMock()
    proc.wait = AsyncMock(return_value=-9)
    proc.communicate = AsyncMock(side_effect=asyncio.CancelledError)

    with (
        patch("app.utils.async_utils.asyncio.create_subprocess_exec", AsyncMock(return_value=proc)),
        pytest.raises(asyncio.CancelledError),
    ):
        await async_subprocess_run(["sleep", "60"], timeout=30.0)

    proc.kill.assert_called_once()
    proc.wait.assert_awaited_once()


@pytest.mark.asyncio
async def test_async_subprocess_shell_kills_and_reaps_on_cancellation() -> None:
    """Cancelling async_subprocess_shell must kill and reap the running child process."""
    proc = MagicMock()
    proc.returncode = None
    proc.kill = MagicMock()
    proc.wait = AsyncMock(return_value=-9)
    proc.communicate = AsyncMock(side_effect=asyncio.CancelledError)

    with (
        patch("app.utils.async_utils.asyncio.create_subprocess_shell", AsyncMock(return_value=proc)),
        pytest.raises(asyncio.CancelledError),
    ):
        await async_subprocess_shell("sleep 60", timeout=30.0)

    proc.kill.assert_called_once()
    proc.wait.assert_awaited_once()


@pytest.mark.asyncio
async def test_async_subprocess_run_handles_process_lookup_error_on_timeout() -> None:
    """A race where the child exits before kill() on timeout must still raise SubprocessTimeoutError."""
    proc = MagicMock()
    proc.returncode = None
    proc.kill = MagicMock(side_effect=ProcessLookupError)
    proc.wait = AsyncMock(return_value=0)
    proc.communicate = AsyncMock(side_effect=asyncio.TimeoutError)

    with (
        patch("app.utils.async_utils.asyncio.create_subprocess_exec", AsyncMock(return_value=proc)),
        pytest.raises(SubprocessTimeoutError),
    ):
        await async_subprocess_run(["sleep", "60"], timeout=0.01)

    proc.kill.assert_called_once()
    proc.wait.assert_awaited_once()
