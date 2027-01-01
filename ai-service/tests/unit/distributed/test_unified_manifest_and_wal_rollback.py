"""Regression tests for SQLite transaction rollback in DataManifest and UnifiedWAL.

Verifies:
1. DataManifest._connection() rolls back uncommitted transactions on both
   sqlite3.Error and non-SQLite exceptions so the persistent connection never
   leaks conn.in_transaction == True or orphaned uncommitted rows.
2. unified_wal.ConnectionPool.get_connection() rolls back uncommitted
   transactions on non-SQLite exceptions instead of returning a dirty
   connection to the pool.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app.distributed.unified_manifest import DataManifest
from app.distributed.unified_wal import ConnectionPool


class TestDataManifestConnectionRollback:
    """DataManifest._connection() must roll back on any exception."""

    def test_sqlite_error_rolls_back_persistent_connection(
        self, tmp_path: Path
    ) -> None:
        manifest = DataManifest(db_path=tmp_path / "manifest.db")
        try:
            with manifest._connection() as conn, conn:
                conn.execute(
                    """
                    CREATE TRIGGER fail_insert_synced_games
                    BEFORE INSERT ON synced_games
                    BEGIN
                        SELECT RAISE(ABORT, 'injected write failure');
                    END;
                    """
                )

            with (
                pytest.raises(sqlite3.IntegrityError, match="injected write failure"),
                manifest._connection() as conn,
            ):
                conn.execute(
                    """
                    INSERT INTO synced_games (game_id, source_host, source_db, synced_at)
                    VALUES ('game-1', 'host-1', 'selfplay.db', 1.0)
                    """
                )

            assert manifest._conn is not None
            assert manifest._conn.in_transaction is False
        finally:
            manifest.close()

    def test_non_sqlite_error_rolls_back_uncommitted_write(
        self, tmp_path: Path
    ) -> None:
        manifest = DataManifest(db_path=tmp_path / "manifest.db")
        try:
            with (
                pytest.raises(RuntimeError, match="caller failure"),
                manifest._connection() as conn,
            ):
                conn.execute(
                    """
                    INSERT INTO synced_games (game_id, source_host, source_db, synced_at)
                    VALUES ('ghost-game', 'host-1', 'selfplay.db', 1.0)
                    """
                )
                raise RuntimeError("caller failure")

            assert manifest._conn is not None
            assert manifest._conn.in_transaction is False
            assert manifest.is_game_synced("ghost-game") is False
        finally:
            manifest.close()


class TestUnifiedWALConnectionPoolRollback:
    """unified_wal.ConnectionPool must roll back on non-SQLite exceptions."""

    def test_non_sqlite_error_rolls_back_uncommitted_write(
        self, tmp_path: Path
    ) -> None:
        pool = ConnectionPool(db_path=tmp_path / "wal.db")
        try:
            with pool.get_connection() as conn, conn:
                conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, v TEXT)")

            with (
                pytest.raises(RuntimeError, match="caller failure"),
                pool.get_connection() as conn,
            ):
                conn.execute("INSERT INTO items (v) VALUES ('uncommitted')")
                raise RuntimeError("caller failure")

            with pool.get_connection() as conn:
                assert conn.in_transaction is False
                count = conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
                assert count == 0
        finally:
            pool.close_all()
