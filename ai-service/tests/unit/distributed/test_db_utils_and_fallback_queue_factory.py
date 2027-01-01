"""Regression tests for kept-connection factory=sqlite3.Connection in db_utils pools and EventFallbackQueue.

Verifies that ThreadLocalConnectionPool, DatabaseManager, and EventFallbackQueue
pass factory=sqlite3.Connection when opening kept/pooled SQLite connections so
scripts/p2p_orchestrator.py's _AutoClosingConnection replacement never closes
them when exiting ``with conn:``.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.coordination.event_fallback_queue import EventFallbackQueue, FallbackQueueConfig
from app.distributed.db_utils import DatabaseRegistry, ThreadLocalConnectionPool


def _install_auto_closing_patch(monkeypatch: pytest.MonkeyPatch) -> None:
    real_connect = sqlite3.connect

    class _AutoClosingConnection(sqlite3.Connection):
        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
            try:
                return super().__exit__(exc_type, exc_val, exc_tb)
            finally:
                self.close()

    def _patched_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs.setdefault("factory", _AutoClosingConnection)
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", _patched_connect)


def test_thread_local_connection_pool_survives_two_writes_under_auto_closing_patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_auto_closing_patch(monkeypatch)

    # 1. File-backed pool: two consecutive writes on the cached connection
    pool = ThreadLocalConnectionPool(tmp_path / "pool.db")
    try:
        conn = pool.get_connection()
        with conn:
            conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, val TEXT)")
            conn.execute("INSERT INTO items VALUES (1, 'first')")
        with conn:
            conn.execute("INSERT INTO items VALUES (2, 'second')")
        assert conn.execute("SELECT COUNT(*) FROM items").fetchone()[0] == 2
        assert pool.get_connection() is conn
    finally:
        pool.close_connection()

    # 2. In-memory pool: closing the connection would wipe the schema
    mem_pool = ThreadLocalConnectionPool(":memory:")
    try:
        with mem_pool.get_connection() as mconn:
            mconn.execute("CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT)")
            mconn.execute("INSERT INTO kv VALUES ('a', '1')")
        with mem_pool.get_connection() as mconn:
            mconn.execute("INSERT INTO kv VALUES ('b', '2')")
        assert mem_pool.execute("SELECT COUNT(*) FROM kv").fetchone()[0] == 2
    finally:
        mem_pool.close_connection()


def test_database_registry_pooled_connection_survives_two_writes_under_auto_closing_patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_auto_closing_patch(monkeypatch)

    db_path = str(tmp_path / "metrics.db")
    registry = DatabaseRegistry()
    try:
        with registry.connection(db_path) as conn, conn:
            conn.execute("CREATE TABLE rows_t (id INTEGER PRIMARY KEY)")
            conn.execute("INSERT INTO rows_t VALUES (1)")
        with registry.connection(db_path) as conn, conn:
            conn.execute("INSERT INTO rows_t VALUES (2)")
        assert (
            registry.get_connection(db_path)
            .execute("SELECT COUNT(*) FROM rows_t")
            .fetchone()[0]
            == 2
        )
    finally:
        registry.close_all()


def test_event_fallback_queue_survives_two_writes_under_auto_closing_patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_auto_closing_patch(monkeypatch)

    queue = EventFallbackQueue(
        FallbackQueueConfig(db_path=tmp_path / "fallback_queue.db")
    )
    try:
        assert queue.queue_event("EVENT_A", {"step": 1}, source="test") is True
        assert queue._conn is not None
        with queue._conn:
            queue._conn.execute("SELECT 1")
        assert queue.queue_event("EVENT_B", {"step": 2}, source="test") is True
        assert (
            queue._conn.execute("SELECT COUNT(*) FROM queued_events").fetchone()[0]
            == 2
        )
    finally:
        queue.close()
