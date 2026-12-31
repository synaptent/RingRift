"""Regression test for ThreadLocalConnectionPool PRAGMA setup leak in db_utils.py."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest

from app.distributed.db_utils import ThreadLocalConnectionPool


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


def test_thread_local_connection_pool_closes_and_clears_on_corrupt_db_pragma_error(tmp_path: Path) -> None:
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"not a valid sqlite database file" * 16)

    pool = ThreadLocalConnectionPool(db_path=corrupt_db, profile="standard")
    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(real_connect(*args, **kwargs))
        opened.append(wrapped)
        return wrapped

    with (
        patch("app.distributed.db_utils.sqlite3.connect", side_effect=tracking_connect),
        pytest.raises(sqlite3.DatabaseError, match="not a database"),
    ):
        pool.get_connection()

    assert len(opened) == 1
    assert opened[0].closed
    assert getattr(pool._local, "conn", None) is None
