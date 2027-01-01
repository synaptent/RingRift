"""Regression tests for SQLite transaction rollback on write errors.

Verifies that reused thread-local SQLite connections in TaskRegistry,
LoadForecaster, and TransferVerifier roll back cleanly (conn.in_transaction
is False, and multi-statement cleanup is atomic) when a write fails with
sqlite3.Error.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from app.coordination.load_forecaster import LoadForecaster
from app.coordination.task_coordinator import TaskInfo, TaskRegistry
from app.coordination.transfer_verification import TransferVerifier
from app.coordination.types import TaskType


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


class TestTaskRegistryTransactionRollback:
    """TaskRegistry thread-local SQLite writes must not leak open transactions."""

    def test_register_task_rolls_back_on_error(self, tmp_path: Path) -> None:
        registry = TaskRegistry(tmp_path / "tasks.db")
        try:
            _install_abort_trigger(registry.conn, "fail_insert_tasks", "INSERT", "tasks")
            task = TaskInfo(
                task_id="task-1",
                task_type=TaskType.SELFPLAY,
                node_id="host-1",
                started_at=time.time(),
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                registry.register_task(task)
            assert registry.conn.in_transaction is False
        finally:
            registry.close()

    def test_unregister_task_rolls_back_on_error(self, tmp_path: Path) -> None:
        registry = TaskRegistry(tmp_path / "tasks.db")
        try:
            task = TaskInfo(
                task_id="task-1",
                task_type=TaskType.SELFPLAY,
                node_id="host-1",
                started_at=time.time(),
            )
            registry.register_task(task)
            _install_abort_trigger(registry.conn, "fail_delete_tasks", "DELETE", "tasks")
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                registry.unregister_task("task-1")
            assert registry.conn.in_transaction is False
        finally:
            registry.close()

    def test_update_task_status_and_heartbeat_roll_back_on_error(
        self, tmp_path: Path
    ) -> None:
        registry = TaskRegistry(tmp_path / "tasks.db")
        try:
            task = TaskInfo(
                task_id="task-1",
                task_type=TaskType.SELFPLAY,
                node_id="host-1",
                started_at=time.time(),
            )
            registry.register_task(task)
            _install_abort_trigger(registry.conn, "fail_update_tasks", "UPDATE", "tasks")

            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                registry.update_task_status("task-1", "completed")
            assert registry.conn.in_transaction is False

            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                registry.update_heartbeat("task-1")
            assert registry.conn.in_transaction is False
        finally:
            registry.close()

    def test_log_spawn_cleanup_and_set_state_roll_back_on_error(
        self, tmp_path: Path
    ) -> None:
        registry = TaskRegistry(tmp_path / "tasks.db")
        try:
            old_task = TaskInfo(
                task_id="old-task",
                task_type=TaskType.SELFPLAY,
                node_id="host-1",
                started_at=time.time() - 7200,
            )
            registry.register_task(old_task)

            _install_abort_trigger(
                registry.conn, "fail_insert_spawn_log", "INSERT", "spawn_log"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                registry.log_spawn_attempt(TaskType.SELFPLAY, "host-1", True, "ok")
            assert registry.conn.in_transaction is False

            _install_abort_trigger(
                registry.conn, "fail_delete_tasks", "DELETE", "tasks"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                registry.cleanup_stale_tasks(max_age_hours=1.0)
            assert registry.conn.in_transaction is False

            _install_abort_trigger(
                registry.conn, "fail_insert_state", "INSERT", "coordinator_state"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                registry.set_state("k", "v")
            assert registry.conn.in_transaction is False
        finally:
            registry.close()


class TestLoadForecasterTransactionRollback:
    """LoadForecaster thread-local writes must roll back cleanly and atomically."""

    def test_record_load_snapshot_rolls_back_on_error(self, tmp_path: Path) -> None:
        forecaster = LoadForecaster(db_path=tmp_path / "forecaster.db")
        try:
            conn = forecaster._get_connection()
            _install_abort_trigger(
                conn, "fail_insert_hourly_load", "INSERT", "hourly_load"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                forecaster.record_load_snapshot(
                    active_jobs=2, busy_hosts=1, total_hosts=4, gpu_hosts=2
                )
            assert conn.in_transaction is False
        finally:
            forecaster.close()

    def test_cleanup_old_data_rolls_back_first_delete_when_second_fails(
        self, tmp_path: Path
    ) -> None:
        forecaster = LoadForecaster(db_path=tmp_path / "forecaster.db")
        try:
            conn = forecaster._get_connection()
            old_ts = time.time() - (120 * 86400)
            with conn:
                conn.execute(
                    """
                    INSERT INTO hourly_load (
                        hour_timestamp, active_jobs, busy_hosts, total_hosts, gpu_hosts,
                        gpu_utilization, cpu_utilization, jobs_completed, jobs_failed,
                        day_of_week, hour_of_day
                    ) VALUES (?, 1, 1, 2, 1, 0.5, 0.5, 1, 0, 0, 0)
                    """,
                    (old_ts,),
                )
                conn.execute(
                    """
                    INSERT INTO throughput_samples (
                        task_type, timestamp, jobs_completed, jobs_failed, window_seconds
                    ) VALUES ('selfplay', ?, 1, 0, 3600)
                    """,
                    (old_ts,),
                )

            _install_abort_trigger(
                conn,
                "fail_delete_throughput_samples",
                "DELETE",
                "throughput_samples",
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                forecaster.cleanup_old_data(max_age_days=90)

            assert conn.in_transaction is False
            remaining_hourly = conn.execute(
                "SELECT COUNT(*) FROM hourly_load"
            ).fetchone()[0]
            remaining_throughput = conn.execute(
                "SELECT COUNT(*) FROM throughput_samples"
            ).fetchone()[0]
            assert remaining_hourly == 1
            assert remaining_throughput == 1
        finally:
            forecaster.close()


class TestTransferVerifierTransactionRollback:
    """TransferVerifier thread-local SQLite writes must roll back cleanly on error."""

    def test_all_write_methods_roll_back_on_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "app.coordination.transfer_verification.QUARANTINE_DIR",
            tmp_path / "quarantine",
        )
        verifier = TransferVerifier(db_path=tmp_path / "transfers.db")
        conn = verifier._get_connection()
        try:
            # 1. compute_batch_checksum
            _install_abort_trigger(
                conn, "fail_insert_batch", "INSERT", "batch_checksums"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                verifier.compute_batch_checksum(['{"game_id": "g1"}'], "batch-1")
            assert conn.in_transaction is False

            # 2. record_transfer
            _install_abort_trigger(
                conn, "fail_insert_transfer", "INSERT", "transfer_records"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                verifier.record_transfer("src.db", "dst.db", "abc123")
            assert conn.in_transaction is False

            # Drop insert trigger so we can insert a valid transfer for verify_transfer.
            with conn:
                conn.execute("DROP TRIGGER fail_insert_transfer")
            dest_file = tmp_path / "dest.bin"
            dest_file.write_bytes(b"payload")
            checksum = verifier.compute_checksum(dest_file)
            transfer_id = verifier.record_transfer("src.bin", str(dest_file), checksum)

            # 3. verify_transfer
            _install_abort_trigger(
                conn, "fail_update_transfer", "UPDATE", "transfer_records"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                verifier.verify_transfer(transfer_id, dest_file)
            assert conn.in_transaction is False

            # 4. quarantine
            bad_file = tmp_path / "bad.bin"
            bad_file.write_bytes(b"corrupt")
            _install_abort_trigger(
                conn, "fail_insert_quarantine", "INSERT", "quarantine_records"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                verifier.quarantine(bad_file, reason="checksum mismatch")
            assert conn.in_transaction is False
        finally:
            conn.close()
