"""Regression tests for WAL preservation and SQLite connection closure in wal_sync_utils."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import patch

from app.coordination.wal_sync_utils import (
    checkpoint_database,
    prepare_db_for_sync,
    validate_synced_database,
)


class _TrackingConnection(sqlite3.Connection):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def _create_wal_games_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO games VALUES ('g1')")
        conn.commit()
    finally:
        conn.close()


def test_wal_sync_functions_preserve_pending_wal_beside_empty_db(tmp_path: Path) -> None:
    """checkpoint/prepare/validate must never delete a -wal file beside a 0-byte DB."""
    db_path = tmp_path / "pending.db"
    wal_path = Path(f"{db_path}-wal")
    db_path.write_bytes(b"")
    wal_bytes = b"pending-wal-sync-frames-do-not-delete"
    wal_path.write_bytes(wal_bytes)

    assert checkpoint_database(db_path) is False
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    ok_prep, _msg = prepare_db_for_sync(db_path)
    assert ok_prep is False
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    ok_val, errors = validate_synced_database(db_path, require_move_data=False)
    assert ok_val is False
    assert errors
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes


def test_wal_sync_functions_close_sqlite_connections(tmp_path: Path) -> None:
    """All SQLite connections opened by wal_sync_utils must be closed before return."""
    db_path = tmp_path / "valid.db"
    _create_wal_games_db(db_path)

    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _recording_connect(*args, **kwargs):
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    with patch("sqlite3.connect", side_effect=_recording_connect):
        assert checkpoint_database(db_path) is True
        ok_prep, _msg = prepare_db_for_sync(db_path)
        assert ok_prep is True
        ok_val, errors = validate_synced_database(db_path, require_move_data=False)
        assert ok_val is True
        assert errors == []

    assert len(opened) >= 3
    assert all(conn.closed_by_caller for conn in opened)
