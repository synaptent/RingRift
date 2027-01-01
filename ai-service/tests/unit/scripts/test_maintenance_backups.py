"""Maintenance commands must keep a usable copy before changing SQLite rows."""
from __future__ import annotations

import sqlite3
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pytest

from app.utils.sqlite_utils import backup_sqlite
from scripts import (
    archive_stale_elo_entries as archive,
    cleanup_phantom_elo_entries as cleanup,
    migrate_game_db as migration,
)


def _rows(copy: Path):
    # Read only the one file an operator would take to another machine.
    with closing(sqlite3.connect(f"{copy.as_uri()}?immutable=1", uri=True)) as conn:
        return conn.execute("SELECT move_number FROM game_moves ORDER BY move_number").fetchall()


def _backup(script, path, monkeypatch):
    if script is migration:
        return Path(migration.create_backup(str(path)))
    if script is cleanup:
        return cleanup.backup_database(path)
    monkeypatch.setattr(sys, "argv", ["archive", "--db", str(path), "--execute"])
    monkeypatch.setattr(archive, "get_stale_elo_entries", lambda *args, **kwargs: [])
    monkeypatch.setattr(archive, "show_statistics", lambda conn: None)
    before = set(path.parent.iterdir())
    archive.main()
    (new,) = set(path.parent.iterdir()) - before
    return new


@pytest.mark.parametrize("script", [migration, cleanup, archive])
def test_backup_includes_committed_wal_only(script, tmp_path, monkeypatch):
    path = tmp_path / "legacy_#1.db"
    with closing(sqlite3.connect(path)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE game_moves(move_number INTEGER)")
        writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        writer.execute("INSERT INTO game_moves VALUES (1)")
        writer.commit()
        writer.execute("INSERT INTO game_moves VALUES (2)")
        assert _rows(path) == []
        copy = _backup(script, path, monkeypatch)
        assert _rows(copy) == [(1,)]
        assert writer.in_transaction
        writer.rollback()
    assert _rows(path) == [(1,)]


@pytest.mark.parametrize("script", [migration, cleanup, archive])
def test_same_second_retry_retains_both_snapshots(script, tmp_path, monkeypatch):
    class FixedTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 2, 3, 4, 5, tzinfo=tz)

    monkeypatch.setattr(script, "datetime", FixedTime)
    path = tmp_path / "legacy.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as writer:
        writer.execute("CREATE TABLE game_moves(move_number INTEGER)")
        first = _backup(script, path, monkeypatch)
        writer.execute("INSERT INTO game_moves VALUES (1)")
        second = _backup(script, path, monkeypatch)
    assert first != second
    assert _rows(first) == []
    assert _rows(second) == [(1,)]


def test_unreadable_source_does_not_publish_a_backup(tmp_path):
    path = tmp_path / "legacy.db"
    path.write_bytes(b"damaged database")
    with pytest.raises(sqlite3.DatabaseError):
        migration.create_backup(str(path))
    assert list(tmp_path.iterdir()) == [path]


def test_dry_run_reports_actual_target_without_writing(tmp_path, capsys):
    path = tmp_path / "legacy.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE games(game_id TEXT)")
    before = path.read_bytes()
    assert migration.run_migration(str(path), dry_run=True)
    output = capsys.readouterr().out
    assert f"Update schema_version to {migration.SCHEMA_VERSION}" in output
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == before


def test_existing_side_file_reserves_a_backup_name(tmp_path):
    path = tmp_path / "legacy.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE game_moves(move_number INTEGER)")
    destination = tmp_path / "backup.db"
    wal = tmp_path / "backup.db-wal"
    wal.write_bytes(b"unrecovered")
    copy = backup_sqlite(path, destination)
    assert copy != destination and copy.suffix == ".db"
    assert not destination.exists()
    assert wal.read_bytes() == b"unrecovered"
    assert _rows(copy) == []


def test_empty_file_with_wal_is_never_opened_for_migration(tmp_path):
    path = tmp_path / "legacy.db"
    path.touch()
    wal = tmp_path / "legacy.db-wal"
    wal.write_bytes(b"unrecovered")
    assert not migration.run_migration(str(path))
    assert wal.read_bytes() == b"unrecovered"
    assert set(tmp_path.iterdir()) == {path, wal}


def test_backup_failure_stops_before_schema_changes(tmp_path, monkeypatch):
    path = tmp_path / "legacy.db"
    path.touch()

    def fail_link(*args):
        raise OSError("disk full")

    monkeypatch.setattr("os.link", fail_link)
    assert not migration.run_migration(str(path))
    assert path.stat().st_size == 0
    assert list(tmp_path.iterdir()) == [path]


def test_empty_database_can_still_be_initialized(tmp_path):
    path = tmp_path / "legacy.db"
    path.touch()
    assert migration.run_migration(str(path))
    assert migration.get_db_schema_version(str(path)) == migration.SCHEMA_VERSION
    (backup,) = tmp_path.glob("legacy.db.backup.*")
    assert migration.get_db_schema_version(str(backup)) == 0


def test_future_schema_is_not_reported_as_a_successful_migration(tmp_path):
    path = tmp_path / "legacy.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.execute("CREATE TABLE schema_metadata (key TEXT, value INTEGER)")
        conn.execute("INSERT INTO schema_metadata VALUES ('schema_version', ?)", (migration.SCHEMA_VERSION + 1,))
    assert not migration.run_migration(str(path))
    assert list(tmp_path.iterdir()) == [path]


def test_migration_keeps_committed_pre_upgrade_schema_in_backup(tmp_path):
    path = tmp_path / "legacy.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE schema_metadata (key TEXT PRIMARY KEY, value TEXT)")
        writer.execute("CREATE TABLE games (board_type, game_status, termination_reason)")
        writer.execute("CREATE TABLE game_moves(move_number INTEGER)")
        writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        writer.execute("INSERT INTO schema_metadata VALUES ('schema_version', '17')")
        writer.execute("INSERT INTO game_moves VALUES (1)")
        assert migration.run_migration(str(path))
    (backup,) = tmp_path.glob("legacy.db.backup.*")
    assert _rows(backup) == [(1,)]
    assert migration.get_db_schema_version(str(backup)) == 17
    assert "heuristic_features" not in migration.get_db_stats(str(backup))["game_moves_columns"]
    assert migration.get_db_schema_version(str(path)) == migration.SCHEMA_VERSION
    assert "heuristic_features" in migration.get_db_stats(str(path))["game_moves_columns"]
