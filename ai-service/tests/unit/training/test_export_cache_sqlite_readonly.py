"""Regression tests for read-only SQLite access and connection closing in export_cache."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.training import export_cache
from app.utils import sqlite_utils


class _TrackingConnection(sqlite3.Connection):
    """SQLite connection subclass recording explicit close() calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def _install_tracker(monkeypatch: pytest.MonkeyPatch) -> list[_TrackingConnection]:
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _tracking_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        assert isinstance(conn, _TrackingConnection)
        opened.append(conn)
        return conn

    monkeypatch.setattr(export_cache.sqlite3, "connect", _tracking_connect)
    monkeypatch.setattr(sqlite_utils.sqlite3, "connect", _tracking_connect)
    return opened


def test_get_db_stats_closes_connection_on_error_and_preserves_pending_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Schema-less DB triggers sqlite3.OperationalError ("no such table: games")
    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch)
    stats = export_cache._get_db_stats(str(broken_db))
    assert stats["exists"] is True
    assert stats["game_count"] == -1
    assert len(opened) == 1
    assert opened[0].closed_by_caller, "Leaked SQLite connection on _get_db_stats error"

    # Empty DB beside non-empty -wal must not delete or truncate the -wal sidecar
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-wal-data")

    wal_stats = export_cache._get_db_stats(str(empty_db))
    assert wal_stats["game_count"] == -1
    assert wal.exists() and wal.read_bytes() == b"pending-wal-data"


def test_get_game_ids_from_db_closes_connection_on_error_and_preserves_pending_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken_db = tmp_path / "broken_ids.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch)
    ids, max_id = export_cache._get_game_ids_from_db(str(broken_db))
    assert ids == []
    assert max_id == 0
    assert len(opened) == 1
    assert opened[0].closed_by_caller, "Leaked SQLite connection on _get_game_ids_from_db error"

    empty_db = tmp_path / "pending_ids.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending_ids.db-wal"
    wal.write_bytes(b"pending-wal-data")

    wal_ids, wal_max = export_cache._get_game_ids_from_db(str(empty_db))
    assert wal_ids == []
    assert wal_max == 0
    assert wal.exists() and wal.read_bytes() == b"pending-wal-data"


def test_export_cache_helpers_read_valid_db_and_close_connections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "valid.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE games (game_id TEXT, board_type TEXT, num_players INTEGER, completed INTEGER)"
    )
    conn.execute("INSERT INTO games VALUES ('g-10', 'hex8', 2, 1)")
    conn.execute("INSERT INTO games VALUES ('g-25', 'hex8', 2, 0)")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch)

    stats = export_cache._get_db_stats(str(db_path))
    assert stats["exists"] is True
    assert stats["game_count"] == 2

    ids, max_id = export_cache._get_game_ids_from_db(
        str(db_path),
        board_type="hex8",
        num_players=2,
        require_completed=True,
    )
    assert ids == ["g-10"]
    assert max_id == 10
    assert len(opened) == 2
    assert all(c.closed_by_caller for c in opened)
