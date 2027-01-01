"""Regression tests for SQLite connection leaks during PRAGMA/DDL setup.

Verifies that coordination modules close freshly opened SQLite connections if
PRAGMA or schema initialization fails (e.g. locked, read-only, or damaged DB).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest

from app.coordination import error_metrics
from app.coordination.export_coordinator import ExportCoordinator
from app.coordination.sync_mutex import SyncMutex
from app.coordination.work_queue_storage import WorkQueueStorageMixin


class _TrackedConnection:
    """Proxy over a real sqlite3.Connection that records close() calls."""

    def __init__(self, conn: sqlite3.Connection, fail_on_sql: str | None = None, fail_exc: Exception | None = None):
        self._conn = conn
        self._fail_on_sql = fail_on_sql
        self._fail_exc = fail_exc
        self.closed = False

    def __getattr__(self, name: str):
        return getattr(self._conn, name)

    @property
    def row_factory(self):
        return self._conn.row_factory

    @row_factory.setter
    def row_factory(self, value) -> None:
        self._conn.row_factory = value

    def execute(self, sql: str, *args, **kwargs):
        if self._fail_on_sql and self._fail_on_sql in sql:
            assert self._fail_exc is not None
            raise self._fail_exc
        return self._conn.execute(sql, *args, **kwargs)

    def close(self) -> None:
        self.closed = True
        self._conn.close()


def test_export_coordinator_closes_connection_when_pragma_fails(tmp_path: Path) -> None:
    db_path = tmp_path / "export_locks.db"
    coord = ExportCoordinator(db_path=db_path, max_concurrent=2)
    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(
            real_connect(*args, **kwargs),
            fail_on_sql="PRAGMA journal_mode=WAL",
            fail_exc=sqlite3.OperationalError("database is locked"),
        )
        opened.append(wrapped)
        return wrapped

    with patch("app.coordination.export_coordinator.sqlite3.connect", side_effect=tracking_connect):
        # try_acquire fails open (returns True) on DB error, and release logs a warning;
        # neither may leak its opened SQLite connection.
        assert coord.try_acquire("hex8_2p", pid=12345) is True
        coord.release("hex8_2p", pid=12345)

    assert len(opened) == 2
    assert all(conn.closed for conn in opened)


def test_error_metrics_closes_connection_when_setup_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "error_metrics.db"
    monkeypatch.setattr(error_metrics, "_DB_PATH", db_path)
    monkeypatch.setattr(error_metrics, "_conn", None)
    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(
            real_connect(*args, **kwargs),
            fail_on_sql="PRAGMA journal_mode=WAL",
            fail_exc=sqlite3.OperationalError("attempt to write a readonly database"),
        )
        opened.append(wrapped)
        return wrapped

    with patch("app.coordination.error_metrics.sqlite3.connect", side_effect=tracking_connect):
        error_metrics.record_error("test_daemon", RuntimeError("boom"))
        assert error_metrics.get_error_rates() == {}

    assert len(opened) == 2
    assert all(conn.closed for conn in opened)
    assert error_metrics._conn is None


def test_work_queue_storage_closes_connection_when_pragma_fails(tmp_path: Path) -> None:
    class _DummyStorage(WorkQueueStorageMixin):
        def __init__(self, path: Path) -> None:
            self.db_path = path
            self._db_initialized = True

        def _ensure_db(self) -> None:
            return None

    storage = _DummyStorage(tmp_path / "work_queue.db")
    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    # Primary branch: OperationalError during PRAGMA setup must close conn.
    def fail_operational(*args, **kwargs):
        wrapped = _TrackedConnection(
            real_connect(*args, **kwargs),
            fail_on_sql="PRAGMA journal_mode=WAL",
            fail_exc=sqlite3.OperationalError("database is locked"),
        )
        opened.append(wrapped)
        return wrapped

    with (
        patch("app.coordination.work_queue_storage.sqlite3.connect", side_effect=fail_operational),
        pytest.raises(sqlite3.OperationalError, match="database is locked"),
    ):
        storage._get_connection()

    assert len(opened) == 1
    assert opened[0].closed

    # Retry branch: first raises ProgrammingError("closed database"), retry fails during PRAGMA.
    retry_opened: list[_TrackedConnection] = []
    call_count = 0

    def fail_closed_then_locked(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        exc = (
            sqlite3.ProgrammingError("Cannot operate on a closed database.")
            if call_count == 1
            else sqlite3.OperationalError("database is locked")
        )
        wrapped = _TrackedConnection(
            real_connect(*args, **kwargs),
            fail_on_sql="PRAGMA journal_mode=WAL",
            fail_exc=exc,
        )
        retry_opened.append(wrapped)
        return wrapped

    with (
        patch("app.coordination.work_queue_storage.sqlite3.connect", side_effect=fail_closed_then_locked),
        pytest.raises(sqlite3.OperationalError, match="database is locked"),
    ):
        storage._get_connection()

    assert len(retry_opened) == 2
    assert all(conn.closed for conn in retry_opened)


def test_sync_mutex_closes_connection_when_pragma_fails(tmp_path: Path) -> None:
    db_path = tmp_path / "sync_mutex.db"
    mutex = SyncMutex(db_path=db_path)
    try:
        # Force a fresh connection attempt via _get_connection().
        mutex.close()
        real_connect = sqlite3.connect
        opened: list[_TrackedConnection] = []

        def tracking_connect(*args, **kwargs):
            wrapped = _TrackedConnection(
                real_connect(*args, **kwargs),
                fail_on_sql="PRAGMA journal_mode=WAL",
                fail_exc=sqlite3.OperationalError("database is locked"),
            )
            opened.append(wrapped)
            return wrapped

        with (
            patch("app.coordination.sync_mutex.sqlite3.connect", side_effect=tracking_connect),
            pytest.raises(sqlite3.OperationalError, match="database is locked"),
        ):
            mutex._get_connection()

        assert len(opened) == 1
        assert opened[0].closed
        assert getattr(mutex._local, "conn", None) is None
    finally:
        mutex.close()
