"""Regression tests for SQLite transaction rollback and pool cleanup.

Verifies:
1. UnifiedEloDatabase write methods (register_participant, update_rating,
   reset_pinned_baselines) roll back cleanly on sqlite3.Error instead of
   leaving conn.in_transaction True on the thread-local connection (and
   reset_pinned_baselines rolls back earlier updates atomically).
2. sync_durability.ConnectionPool rolls back uncommitted transactions when a
   non-sqlite3.Error exception interrupts a checkout, and close_all() closes
   pooled connections opened on worker threads as well as the caller thread.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

import pytest

from app.coordination.sync_durability import ConnectionPool
from app.tournament.unified_elo_db import EloDatabase, UnifiedEloRating


def _install_abort_trigger(
    conn: sqlite3.Connection,
    name: str,
    event: str,
    table: str,
    when_clause: str = "",
    message: str = "injected write failure",
) -> None:
    """Install a real SQLite BEFORE trigger that aborts DML statements."""
    when_sql = f"WHEN {when_clause}" if when_clause else ""
    with conn:
        conn.execute(
            f"""
            CREATE TRIGGER {name}
            BEFORE {event} ON {table}
            {when_sql}
            BEGIN
                SELECT RAISE(ABORT, '{message}');
            END;
            """
        )


class TestUnifiedEloDatabaseTransactionRollback:
    """UnifiedEloDatabase writes must roll back cleanly on sqlite3.Error."""

    def test_register_participant_and_update_rating_roll_back_on_error(
        self, tmp_path: Path
    ) -> None:
        db = EloDatabase(db_path=tmp_path / "elo.db")
        try:
            conn = db._get_connection()

            _install_abort_trigger(
                conn, "fail_insert_participants", "INSERT", "participants"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                db.register_participant("model-a")
            assert conn.in_transaction is False

            _install_abort_trigger(
                conn, "fail_insert_elo_ratings", "INSERT", "elo_ratings"
            )
            rating = UnifiedEloRating(
                participant_id="model-a",
                board_type="hex8",
                num_players=2,
                rating=1520.0,
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                db.update_rating(rating)
            assert conn.in_transaction is False
        finally:
            db.close()

    def test_reset_pinned_baselines_rolls_back_atomically_on_second_update_error(
        self, tmp_path: Path
    ) -> None:
        db = EloDatabase(db_path=tmp_path / "elo.db")
        try:
            conn = db._get_connection()
            now = time.time()
            # Insert two drifted pinned baselines so reset_pinned_baselines updates both.
            with conn:
                conn.execute(
                    """
                    INSERT INTO elo_ratings
                    (participant_id, board_type, num_players, rating, games_played,
                     wins, losses, draws, rating_deviation, peak_rating, last_update)
                    VALUES
                        ('random', 'hex8', 2, 999.0, 5, 1, 4, 0, 200.0, 999.0, ?),
                        ('heuristic', 'hex8', 2, 1999.0, 5, 4, 1, 0, 200.0, 1999.0, ?)
                    """,
                    (now, now),
                )

            _install_abort_trigger(
                conn,
                "fail_second_baseline_reset",
                "UPDATE",
                "elo_ratings",
                when_clause="OLD.participant_id = 'heuristic'",
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                db.reset_pinned_baselines()

            assert conn.in_transaction is False
            random_rating = conn.execute(
                "SELECT rating FROM elo_ratings WHERE participant_id = 'random'"
            ).fetchone()[0]
            assert random_rating == 999.0
        finally:
            db.close()


class TestSyncDurabilityConnectionPool:
    """ConnectionPool must roll back on non-SQLite errors and close all threads."""

    def test_get_connection_rolls_back_on_non_sqlite_error(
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

    def test_close_all_closes_worker_thread_connections(self, tmp_path: Path) -> None:
        pool = ConnectionPool(db_path=tmp_path / "wal.db")
        worker_conns: list[sqlite3.Connection] = []

        def _worker() -> None:
            with pool.get_connection() as conn:
                conn.execute("SELECT 1")
                worker_conns.append(conn)

        thread = threading.Thread(target=_worker)
        thread.start()
        thread.join(timeout=5.0)
        assert not thread.is_alive()
        assert len(worker_conns) == 1

        pool.close_all()

        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            worker_conns[0].execute("SELECT 1")

    def test_two_writes_in_a_row_survive_auto_closing_connect_patch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _AutoClosingConnection(sqlite3.Connection):
            def __exit__(self, exc_type, exc_val, exc_tb):
                try:
                    if exc_type is None:
                        self.commit()
                    else:
                        self.rollback()
                finally:
                    self.close()
                return False

        original_connect = sqlite3.connect

        def _patched_connect(*args, **kwargs):
            kwargs.setdefault("factory", _AutoClosingConnection)
            return original_connect(*args, **kwargs)

        monkeypatch.setattr(sqlite3, "connect", _patched_connect)

        db = EloDatabase(db_path=tmp_path / "elo_auto.db")
        try:
            db.register_participant("m1")
            db.register_participant("m2")
            db.update_rating(UnifiedEloRating("m1", "hex8", 2, 1510.0))
            db.update_rating(UnifiedEloRating("m2", "hex8", 2, 1520.0))
            assert db.get_participant("m2") is not None
        finally:
            db.close()

        pool = ConnectionPool(db_path=tmp_path / "wal_auto.db")
        try:
            with pool.get_connection() as conn, conn:
                conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, v TEXT)")
                conn.execute("INSERT INTO items (v) VALUES ('one')")
            with pool.get_connection() as conn, conn:
                conn.execute("INSERT INTO items (v) VALUES ('two')")
            with pool.get_connection() as conn:
                assert conn.execute("SELECT COUNT(*) FROM items").fetchone()[0] == 2
        finally:
            pool.close_all()
