"""Regression tests for SQLite PRAGMA/DDL setup leaks in durability and fallback modules.

Verifies that EphemeralDataGuard._get_connection(), EventFallbackQueue._ensure_initialized(),
and sync_durability.ConnectionPool._create_connection() close freshly opened SQLite handles
and do not cache broken connections if PRAGMA or schema setup raises on a corrupt database.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

from app.coordination.ephemeral_data_guard import EphemeralDataGuard
from app.coordination.event_fallback_queue import EventFallbackQueue, FallbackQueueConfig
from app.coordination.sync_durability import ConnectionPool


class _TrackedConnection:
    """Proxy over a real sqlite3.Connection that records close() calls."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self.closed = False

    def __getattr__(self, name: str):
        return getattr(self._conn, name)

    @property
    def row_factory(self):
        return self._conn.row_factory

    @row_factory.setter
    def row_factory(self, value) -> None:
        self._conn.row_factory = value

    def close(self) -> None:
        self.closed = True
        self._conn.close()


def _make_corrupt_db(path: Path) -> Path:
    path.write_bytes(b"not a valid sqlite database file" * 16)
    return path


def test_ephemeral_data_guard_closes_and_clears_on_corrupt_db_pragma_error(tmp_path: Path) -> None:
    corrupt_db = _make_corrupt_db(tmp_path / "ephemeral_guard.db")
    guard = EphemeralDataGuard.__new__(EphemeralDataGuard)
    guard.db_path = corrupt_db
    guard._local = threading.local()

    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(real_connect(*args, **kwargs))
        opened.append(wrapped)
        return wrapped

    with (
        patch("app.coordination.ephemeral_data_guard.sqlite3.connect", side_effect=tracking_connect),
        pytest.raises(sqlite3.DatabaseError, match="not a database"),
    ):
        guard._get_connection()

    assert len(opened) == 1
    assert opened[0].closed
    assert getattr(guard._local, "conn", None) is None


def test_event_fallback_queue_closes_and_clears_on_corrupt_db_init_error(tmp_path: Path) -> None:
    corrupt_db = _make_corrupt_db(tmp_path / "fallback_queue.db")
    queue = EventFallbackQueue(FallbackQueueConfig(db_path=corrupt_db))

    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(real_connect(*args, **kwargs))
        opened.append(wrapped)
        return wrapped

    with (
        patch("app.coordination.event_fallback_queue.sqlite3.connect", side_effect=tracking_connect),
        pytest.raises(sqlite3.DatabaseError, match="not a database"),
    ):
        queue._ensure_initialized()

    assert len(opened) == 1
    assert opened[0].closed
    assert queue._conn is None
    assert queue._initialized is False


def test_sync_durability_connection_pool_closes_on_corrupt_db_pragma_error(tmp_path: Path) -> None:
    corrupt_db = _make_corrupt_db(tmp_path / "sync_wal.db")
    pool = ConnectionPool(db_path=corrupt_db)

    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(real_connect(*args, **kwargs))
        opened.append(wrapped)
        return wrapped

    with (
        patch("app.coordination.sync_durability.sqlite3.connect", side_effect=tracking_connect),
        pytest.raises(sqlite3.DatabaseError, match="not a database"),
    ):
        pool._create_connection()

    assert len(opened) == 1
    assert opened[0].closed
    assert pool._connections_created == 0
