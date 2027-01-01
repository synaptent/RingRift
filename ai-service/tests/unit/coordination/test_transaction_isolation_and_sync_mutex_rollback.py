"""Regression tests for SQLite transaction rollback in TransactionIsolation and SyncMutex.

Verifies:
1. TransactionIsolation thread-local SQLite writes roll back cleanly on
   sqlite3.Error (no leaked conn.in_transaction == True, and
   cleanup_old_transactions rolls back operations DELETE atomically if the
   transactions DELETE fails).
2. SyncMutex release, _cleanup_expired, and cleanup_crashed_locks roll back
   non-Operational sqlite3.Error failures cleanly instead of leaving
   conn.in_transaction == True on the thread-local connection.
"""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from app.coordination.sync_mutex import SyncMutex
from app.coordination.transaction_isolation import TransactionIsolation


def _install_abort_trigger(
    conn: sqlite3.Connection,
    name: str,
    event: str,
    table: str,
    message: str = "injected write failure",
) -> None:
    """Install a real SQLite BEFORE trigger that aborts DML statements."""
    with conn:
        conn.execute(
            f"""
            CREATE TRIGGER {name}
            BEFORE {event} ON {table}
            BEGIN
                SELECT RAISE(ABORT, '{message}');
            END;
            """
        )


class TestTransactionIsolationRollback:
    """TransactionIsolation thread-local writes must roll back cleanly."""

    def test_write_methods_roll_back_on_error(self, tmp_path: Path) -> None:
        iso = TransactionIsolation(
            db_path=tmp_path / "txn.db",
            backup_dir=tmp_path / "backups",
            wal_dir=tmp_path / "wal",
        )
        conn = iso._get_conn()
        try:
            txn_id = iso.begin_transaction("host-1", "host-2", "games")
            dest_file = tmp_path / "dest.db"
            dest_file.write_text("v1")
            op_id = iso.add_operation(txn_id, "add", str(dest_file))

            _install_abort_trigger(
                conn, "fail_insert_transactions", "INSERT", "transactions"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                iso.begin_transaction("host-1", "host-2", "games")
            assert conn.in_transaction is False

            _install_abort_trigger(
                conn, "fail_insert_operations", "INSERT", "operations"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                iso.add_operation(txn_id, "add", str(dest_file))
            assert conn.in_transaction is False

            _install_abort_trigger(
                conn, "fail_update_operations", "UPDATE", "operations"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                iso.complete_operation(txn_id, op_id)
            assert conn.in_transaction is False

            _install_abort_trigger(
                conn, "fail_update_transactions", "UPDATE", "transactions"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                iso.prepare_commit(txn_id)
            assert conn.in_transaction is False
        finally:
            conn.close()

    def test_cleanup_old_transactions_rolls_back_operations_when_transactions_delete_fails(
        self, tmp_path: Path
    ) -> None:
        iso = TransactionIsolation(
            db_path=tmp_path / "txn.db",
            backup_dir=tmp_path / "backups",
            wal_dir=tmp_path / "wal",
        )
        conn = iso._get_conn()
        try:
            old_iso = (datetime.now() - timedelta(days=30)).isoformat()
            with conn:
                cursor = conn.execute(
                    """
                    INSERT INTO transactions
                    (source_host, dest_host, merge_type, state, created_at, updated_at)
                    VALUES ('host-1', 'host-2', 'games', 'committed', ?, ?)
                    """,
                    (old_iso, old_iso),
                )
                txn_id = cursor.lastrowid
                conn.execute(
                    """
                    INSERT INTO operations
                    (transaction_id, operation_type, dest_path, created_at, completed_at)
                    VALUES (?, 'add', '/tmp/dest.db', ?, ?)
                    """,
                    (txn_id, old_iso, old_iso),
                )

            _install_abort_trigger(
                conn, "fail_delete_transactions", "DELETE", "transactions"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                iso.cleanup_old_transactions(max_age_days=7)

            assert conn.in_transaction is False
            assert conn.execute("SELECT COUNT(*) FROM operations").fetchone()[0] == 1
            assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 1
        finally:
            conn.close()


class TestSyncMutexRollback:
    """SyncMutex delete paths must roll back on any sqlite3.Error."""

    def test_release_and_cleanup_roll_back_on_integrity_error(
        self, tmp_path: Path
    ) -> None:
        mutex = SyncMutex(db_path=tmp_path / "locks.db")
        conn = mutex._get_connection()
        try:
            assert mutex.acquire("host-1", operation="rsync", timeout=60.0) is True
            # Backdate lock so expired/crashed cleanups attempt to DELETE it.
            with conn:
                conn.execute(
                    "UPDATE sync_locks SET timeout_at = ?, last_heartbeat = ?, acquired_at = ?",
                    (time.time() - 600.0, time.time() - 600.0, time.time() - 600.0),
                )

            _install_abort_trigger(
                conn, "fail_delete_sync_locks", "DELETE", "sync_locks"
            )

            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                mutex.release("host-1")
            assert conn.in_transaction is False

            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                mutex._cleanup_expired(conn)
            assert conn.in_transaction is False

            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                mutex.cleanup_crashed_locks()
            assert conn.in_transaction is False
        finally:
            conn.close()


class TestKeptConnectionsSurviveAutoClosingConnectPatch:
    """Kept thread-local connections must survive consecutive writes under _AutoClosingConnection."""

    def test_two_writes_in_a_row_survive_auto_closing_connect_patch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_connect = sqlite3.connect

        class _AutoClosingConnection(sqlite3.Connection):
            def __exit__(self, exc_type, exc_val, exc_tb):
                try:
                    return super().__exit__(exc_type, exc_val, exc_tb)
                finally:
                    self.close()

        def _patched_connect(*args, **kwargs):
            kwargs.setdefault("factory", _AutoClosingConnection)
            return real_connect(*args, **kwargs)

        monkeypatch.setattr(sqlite3, "connect", _patched_connect)

        # 1. TransactionIsolation
        iso = TransactionIsolation(
            db_path=tmp_path / "txn_auto_close.db",
            backup_dir=tmp_path / "backups_ac",
            wal_dir=tmp_path / "wal_ac",
        )
        try:
            txn_1 = iso.begin_transaction("host-1", "host-2", "games")
            txn_2 = iso.begin_transaction("host-1", "host-3", "games")
            assert txn_1 != txn_2
            assert (
                iso._get_conn()
                .execute("SELECT COUNT(*) FROM transactions")
                .fetchone()[0]
                == 2
            )
        finally:
            iso._get_conn().close()

        # 2. SyncMutex
        mutex = SyncMutex(db_path=tmp_path / "locks_auto_close.db")
        try:
            assert mutex.acquire("host-1", operation="rsync", timeout=60.0) is True
            assert mutex.release("host-1") is True
            assert mutex.acquire("host-2", operation="rsync", timeout=60.0) is True
            assert mutex.release("host-2") is True
            assert (
                mutex._get_connection()
                .execute("SELECT COUNT(*) FROM sync_locks")
                .fetchone()[0]
                == 0
            )
        finally:
            mutex._get_connection().close()
