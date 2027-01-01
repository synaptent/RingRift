"""Regression tests for SQLite rollback and kept-connection safety in TrainingCoordinator and ClusterManifest.

Verifies:
1. TrainingCoordinator / TrainingProtocolMixin write methods roll back cleanly
   and atomically on sqlite3.Error (no leaked conn.in_transaction == True, and
   multi-statement complete_training / _cleanup_stale_jobs roll back
   training_history inserts when training_jobs deletes fail).
2. ClusterManifest._connection() rolls back uncommitted transactions on error,
   closes newly opened connections if PRAGMA initialization fails, and leaves
   self._conn as None on init failure.
3. Kept connections in both stores pass factory=sqlite3.Connection so two
   writes in a row survive when sqlite3.connect defaults to _AutoClosingConnection.
"""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.coordination.training_coordinator import (
    HEARTBEAT_INTERVAL_SECONDS,
    TrainingCoordinator,
)
from app.distributed.cluster_manifest import ClusterManifest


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


def _make_coordinator(db_path: Path) -> TrainingCoordinator:
    with (
        patch.object(TrainingCoordinator, "_get_db_path", return_value=db_path),
        patch.object(TrainingCoordinator, "_get_node_ip", return_value="127.0.0.1"),
    ):
        return TrainingCoordinator(use_nfs=False)


def _insert_active_job(
    conn: sqlite3.Connection,
    job_id: str,
    board_type: str = "square8",
    num_players: int = 2,
    status: str = "running",
    last_heartbeat: float | None = None,
) -> None:
    now = time.time()
    hb = now if last_heartbeat is None else last_heartbeat
    with conn:
        conn.execute(
            """
            INSERT INTO training_jobs
            (job_id, board_type, num_players, node_name, node_ip, pid,
             started_at, last_heartbeat, status, model_version,
             epochs_completed, best_val_loss, before_elo, current_elo, metadata)
            VALUES (?, ?, ?, 'host-1', '192.0.2.10', ?, ?, ?, ?, 'v1', 3, 0.5, 1500.0, 1520.0, '{}')
            """,
            (job_id, board_type, num_players, os.getpid(), now - 60.0, hb, status),
        )


class TestTrainingCoordinatorTransactionRollback:
    """TrainingCoordinator and TrainingProtocolMixin writes must roll back cleanly."""

    def test_complete_training_rolls_back_history_when_delete_fails(
        self, tmp_path: Path
    ) -> None:
        coord = _make_coordinator(tmp_path / "training_coord.db")
        try:
            conn = coord._get_connection()
            _insert_active_job(conn, "job-complete-1")
            _install_abort_trigger(
                conn, "fail_delete_training_jobs", "DELETE", "training_jobs"
            )

            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                coord.complete_training("job-complete-1", status="completed")

            assert conn.in_transaction is False
            assert (
                conn.execute("SELECT COUNT(*) FROM training_history").fetchone()[0] == 0
            )
            assert conn.execute("SELECT COUNT(*) FROM training_jobs").fetchone()[0] == 1
        finally:
            coord.close()

    def test_cleanup_stale_jobs_rolls_back_history_when_delete_fails(
        self, tmp_path: Path
    ) -> None:
        coord = _make_coordinator(tmp_path / "training_stale.db")
        try:
            conn = coord._get_connection()
            stale_hb = time.time() - (HEARTBEAT_INTERVAL_SECONDS * 10)
            _insert_active_job(conn, "job-stale-1", last_heartbeat=stale_hb)
            _install_abort_trigger(
                conn, "fail_delete_stale_jobs", "DELETE", "training_jobs"
            )

            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                coord._cleanup_stale_jobs()

            assert conn.in_transaction is False
            assert (
                conn.execute("SELECT COUNT(*) FROM training_history").fetchone()[0] == 0
            )
            assert conn.execute("SELECT COUNT(*) FROM training_jobs").fetchone()[0] == 1
        finally:
            coord.close()

    def test_update_pause_resume_and_elo_roll_back_on_write_error(
        self, tmp_path: Path
    ) -> None:
        coord = _make_coordinator(tmp_path / "training_updates.db")
        try:
            conn = coord._get_connection()
            _insert_active_job(conn, "job-upd-1")
            with conn:
                conn.execute(
                    """
                    INSERT INTO training_history
                    (job_id, board_type, num_players, node_name, started_at,
                     completed_at, status, final_val_loss, final_elo,
                     epochs_completed, before_elo, metadata)
                    VALUES ('job-hist-1', 'square8', 2, 'host-1', 100.0, 200.0,
                            'completed', 0.4, 1500.0, 5, 1480.0, '{}')
                    """
                )

            _install_abort_trigger(
                conn, "fail_update_training_jobs", "UPDATE", "training_jobs"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                coord.update_progress("job-upd-1", epochs_completed=5)
            assert conn.in_transaction is False

            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                coord._pause_training_for_config("square8_2p", reason="regression")
            assert conn.in_transaction is False

            with conn:
                conn.execute("DROP TRIGGER fail_update_training_jobs")
            assert coord._pause_training_for_config("square8_2p", reason="regression") is True
            _install_abort_trigger(
                conn, "fail_resume_training_jobs", "UPDATE", "training_jobs"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                coord._resume_training_for_config("square8_2p")
            assert conn.in_transaction is False

            _install_abort_trigger(
                conn, "fail_update_training_history", "UPDATE", "training_history"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                coord.update_training_final_elo("square8", 2, final_elo=1600.0)
            assert conn.in_transaction is False
        finally:
            coord.close()


class TestClusterManifestTransactionRollback:
    """ClusterManifest._connection must roll back on error and close on PRAGMA failure."""

    def test_failed_write_rolls_back_persistent_connection(
        self, tmp_path: Path
    ) -> None:
        manifest = ClusterManifest(db_path=tmp_path / "manifest.db")
        try:
            manifest.register_torrent("a" * 40, "data/g1.db", "data/g1.torrent")
            with manifest._connection() as conn:
                _install_abort_trigger(
                    conn, "fail_update_torrent", "UPDATE", "torrent_metadata"
                )

            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                manifest.add_seeder("a" * 40, "host-2")

            assert manifest._conn is not None
            assert manifest._conn.in_transaction is False
        finally:
            manifest.close()

    def test_pragma_failure_closes_connection_and_clears_slot(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        manifest = ClusterManifest(db_path=tmp_path / "manifest_pragma.db")
        closed_flags: list[bool] = []

        class _FailingPragmaConn(sqlite3.Connection):
            def execute(self, sql, *args, **kwargs):
                if "PRAGMA journal_mode" in sql:
                    raise sqlite3.OperationalError("simulated pragma failure")
                return super().execute(sql, *args, **kwargs)

            def close(self) -> None:
                closed_flags.append(True)
                super().close()

        real_connect = sqlite3.connect

        def _connect_with_pragma_fail(*args, **kwargs):
            kwargs["factory"] = _FailingPragmaConn
            return real_connect(*args, **kwargs)

        monkeypatch.setattr(sqlite3, "connect", _connect_with_pragma_fail)
        try:
            with (
                pytest.raises(sqlite3.OperationalError, match="simulated pragma failure"),
                manifest._connection(),
            ):
                pass
            assert closed_flags == [True]
            assert manifest._conn is None
        finally:
            manifest.close()


class TestKeptConnectionsSurviveAutoClosingConnectPatch:
    """Kept connections must survive consecutive writes under _AutoClosingConnection."""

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

        # 1. TrainingCoordinator kept thread-local connection
        coord = _make_coordinator(tmp_path / "training_auto_close.db")
        try:
            conn = coord._get_connection()
            _insert_active_job(conn, "job-ac-1")
            assert coord.update_progress("job-ac-1", epochs_completed=4) is True
            assert coord.update_progress("job-ac-1", epochs_completed=5) is True
            with patch(
                "app.coordination.training_protocol._create_distributed_lock"
            ) as mock_lock_factory:
                mock_lock_factory.return_value = MagicMock()
                assert coord.complete_training("job-ac-1", status="completed") is True
            assert (
                coord._get_connection()
                .execute("SELECT COUNT(*) FROM training_history")
                .fetchone()[0]
                == 1
            )
        finally:
            coord.close()

        # 2. ClusterManifest kept persistent connection
        manifest = ClusterManifest(db_path=tmp_path / "manifest_auto_close.db")
        try:
            manifest.register_torrent("b" * 40, "data/g1.db", "data/g1.torrent")
            with manifest._connection() as mconn, mconn:
                mconn.execute("SELECT 1")
            manifest.register_torrent("c" * 40, "data/g2.db", "data/g2.torrent")
            assert (
                manifest._conn is not None
                and manifest._conn.execute(
                    "SELECT COUNT(*) FROM torrent_metadata"
                ).fetchone()[0]
                == 2
            )
        finally:
            manifest.close()
