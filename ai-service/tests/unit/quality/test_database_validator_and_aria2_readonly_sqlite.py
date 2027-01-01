"""Regression tests for read-only SQLite safety and handle closing in DatabaseValidator and aria2_data_sync."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from app.quality.validators.database import DatabaseValidator
from scripts import aria2_data_sync


class _TrackingConn:
    """Wrapper around a real sqlite3.Connection that records close() calls."""

    def __init__(self, real_conn: sqlite3.Connection) -> None:
        self._real = real_conn
        self.closed = False

    def cursor(self):
        return self._real.cursor()

    def execute(self, *args, **kwargs):
        return self._real.execute(*args, **kwargs)

    def close(self) -> None:
        self.closed = True
        self._real.close()

    def __getattr__(self, name: str):
        return getattr(self._real, name)


def _create_valid_game_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "CREATE TABLE games (game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER, winner INTEGER)"
        )
        conn.execute(
            "CREATE TABLE moves (game_id TEXT, move_number INTEGER)"
        )
        conn.execute(
            "INSERT INTO games VALUES ('g1', 'hex8', 2, 1)"
        )
        for idx in range(6):
            conn.execute("INSERT INTO moves VALUES ('g1', ?)", (idx,))
        conn.commit()
    finally:
        conn.close()


def _create_empty_db_with_wal(db_path: Path) -> Path:
    db_path.write_bytes(b"")
    wal_path = Path(f"{db_path}-wal")
    wal_path.write_bytes(b"pending-wal-bytes")
    return wal_path


def test_database_validator_preserves_wal_beside_empty_db(tmp_path: Path) -> None:
    db_path = tmp_path / "empty_pending.db"
    wal_path = _create_empty_db_with_wal(db_path)

    validator = DatabaseValidator()
    result = validator._validate_file(db_path)

    assert result.is_valid is False
    assert wal_path.exists()
    assert wal_path.read_bytes() == b"pending-wal-bytes"


def test_database_validator_closes_connection_on_query_error(
    monkeypatch, tmp_path: Path
) -> None:
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"not a sqlite file at all")

    tracked: list[_TrackingConn] = []
    real_connect = sqlite3.connect

    def spy_connect(*args, **kwargs):
        wrapped = _TrackingConn(real_connect(*args, **kwargs))
        tracked.append(wrapped)
        return wrapped

    monkeypatch.setattr("app.utils.sqlite_utils.sqlite3.connect", spy_connect)
    monkeypatch.setattr("app.quality.validators.database.sqlite3.connect", spy_connect)

    validator = DatabaseValidator()
    result = validator._validate_file(corrupt_db)

    assert result.is_valid is False
    assert len(tracked) >= 1
    assert all(conn.closed for conn in tracked)


def test_get_database_stats_preserves_wal_and_closes_on_error(
    monkeypatch, tmp_path: Path
) -> None:
    empty_db = tmp_path / "empty_stats.db"
    wal_path = _create_empty_db_with_wal(empty_db)

    validator = DatabaseValidator()
    empty_stats = validator.get_database_stats(empty_db)
    assert empty_stats["valid"] is False
    assert wal_path.exists()
    assert wal_path.read_bytes() == b"pending-wal-bytes"

    no_tables_db = tmp_path / "no_tables.db"
    conn = sqlite3.connect(str(no_tables_db))
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    tracked: list[_TrackingConn] = []
    real_connect = sqlite3.connect

    def spy_connect(*args, **kwargs):
        wrapped = _TrackingConn(real_connect(*args, **kwargs))
        tracked.append(wrapped)
        return wrapped

    monkeypatch.setattr("app.utils.sqlite_utils.sqlite3.connect", spy_connect)
    monkeypatch.setattr("app.quality.validators.database.sqlite3.connect", spy_connect)

    bad_stats = validator.get_database_stats(no_tables_db)
    assert bad_stats["valid"] is False
    assert len(tracked) >= 1
    assert all(c.closed for c in tracked)


def test_database_validator_reads_valid_db(tmp_path: Path) -> None:
    db_path = tmp_path / "valid.db"
    _create_valid_game_db(db_path)

    validator = DatabaseValidator()
    result = validator.validate(db_path)
    stats = validator.get_database_stats(db_path)

    assert result.is_valid is True
    assert result.metadata["game_count"] == 1
    assert result.metadata["move_count"] == 6
    assert stats["valid"] is True
    assert stats["game_count"] == 1
    assert stats["move_count"] == 6


def test_aria2_count_games_preserves_wal_does_not_create_missing_and_closes_on_error(
    monkeypatch, tmp_path: Path
) -> None:
    missing_db = tmp_path / "missing.db"
    assert aria2_data_sync.count_games_in_db(missing_db) == 0
    assert not missing_db.exists()

    empty_db = tmp_path / "empty_aria2.db"
    wal_path = _create_empty_db_with_wal(empty_db)
    assert aria2_data_sync.count_games_in_db(empty_db) == 0
    assert wal_path.exists()
    assert wal_path.read_bytes() == b"pending-wal-bytes"

    no_games_db = tmp_path / "no_games.db"
    conn = sqlite3.connect(str(no_games_db))
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    tracked: list[_TrackingConn] = []
    real_connect = sqlite3.connect

    def spy_connect(*args, **kwargs):
        wrapped = _TrackingConn(real_connect(*args, **kwargs))
        tracked.append(wrapped)
        return wrapped

    monkeypatch.setattr("app.utils.sqlite_utils.sqlite3.connect", spy_connect)
    monkeypatch.setattr("scripts.aria2_data_sync.sqlite3.connect", spy_connect)

    assert aria2_data_sync.count_games_in_db(no_games_db) == 0
    assert len(tracked) >= 1
    assert all(c.closed for c in tracked)

    valid_db = tmp_path / "valid_aria2.db"
    _create_valid_game_db(valid_db)
    assert aria2_data_sync.count_games_in_db(valid_db) == 1
