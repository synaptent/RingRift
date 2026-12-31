"""Regression tests for SQLite connection leaks in DataManifest (unified_manifest.py).

Verifies that:
- DataManifest._connection() closes the connection and leaves self._conn as None
  if PRAGMA setup raises.
- DataManifest read/write/stats/queue/history/dead-letter methods close their
  SQLite connections via contextlib.closing() even when SQL queries raise.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest

from app.distributed.unified_manifest import DataManifest


class _TrackedConnection:
    """Proxy over a real sqlite3.Connection that records close() calls."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        fail_on_sql: str | None = None,
        fail_exc: Exception | None = None,
    ) -> None:
        self._conn = conn
        self._fail_on_sql = fail_on_sql
        self._fail_exc = fail_exc
        self.closed = False

    def __getattr__(self, name: str):
        return getattr(self._conn, name)

    def execute(self, sql: str, *args, **kwargs):
        if self._fail_on_sql and self._fail_on_sql in sql:
            assert self._fail_exc is not None
            raise self._fail_exc
        return self._conn.execute(sql, *args, **kwargs)

    def close(self) -> None:
        self.closed = True
        self._conn.close()


def test_unified_manifest_connection_closes_and_clears_on_pragma_failure(tmp_path: Path) -> None:
    db_path = tmp_path / "data_manifest.db"
    manifest = DataManifest(db_path=db_path)
    manifest.close()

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
        patch("app.distributed.unified_manifest.sqlite3.connect", side_effect=tracking_connect),
        pytest.raises(sqlite3.OperationalError, match="database is locked"),
        manifest._connection(),
    ):
        pass

    assert len(opened) == 1
    assert opened[0].closed
    assert manifest._conn is None


def test_unified_manifest_methods_close_connections_on_sql_errors(tmp_path: Path) -> None:
    db_path = tmp_path / "data_manifest.db"
    manifest = DataManifest(db_path=db_path)
    manifest.close()

    # Drop tables so subsequent manifest queries raise sqlite3.OperationalError.
    with sqlite3.connect(str(db_path)) as conn:
        for table in (
            "synced_games",
            "sync_priority_queue",
            "host_states",
            "sync_history",
            "dead_letter_queue",
        ):
            conn.execute(f"DROP TABLE {table}")
        conn.commit()
    conn.close()

    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(real_connect(*args, **kwargs))
        opened.append(wrapped)
        return wrapped

    with patch("app.distributed.unified_manifest.sqlite3.connect", side_effect=tracking_connect):
        for fn in (
            lambda: manifest.get_high_quality_games(),
            lambda: manifest.get_quality_distribution(),
            lambda: manifest.get_priority_queue_stats(),
            lambda: manifest.load_all_host_states(),
            lambda: manifest.get_recent_syncs(),
            lambda: manifest.get_dead_letter_entries(),
            lambda: manifest.get_stats(),
            lambda: manifest.cleanup_old_history(),
        ):
            with pytest.raises(sqlite3.OperationalError):
                fn()

    assert len(opened) == 8
    assert all(c.closed for c in opened)
