"""Regression tests for SQLite rollback and atomicity in duration, queue, and ephemeral stores.

Verifies that remaining thread-local SQLite write methods in DurationScheduler,
QueueMonitor, and EphemeralDataGuard roll back cleanly on sqlite3.Error (no
leaked conn.in_transaction == True, and multi-statement writes in
DurationScheduler.record_completion and QueueMonitor.report_depth roll back
atomically).
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from app.coordination.duration_scheduler import DurationScheduler
from app.coordination.ephemeral_data_guard import EphemeralDataGuard
from app.coordination.queue_monitor import QueueMonitor, QueueType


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


class TestDurationSchedulerTransactionRollback:
    """DurationScheduler writes must roll back cleanly and atomically."""

    def test_record_completion_rolls_back_history_when_running_delete_fails(
        self, tmp_path: Path
    ) -> None:
        scheduler = DurationScheduler(db_path=tmp_path / "duration.db")
        try:
            conn = scheduler._get_connection()
            now = time.time()
            with conn:
                conn.execute(
                    """
                    INSERT INTO running_tasks
                    (task_id, task_type, host, started_at, expected_end, pid, metadata)
                    VALUES ('t1', 'selfplay', 'host-1', ?, ?, 123, '{}')
                    """,
                    (now - 60.0, now + 60.0),
                )

            _install_abort_trigger(
                conn, "fail_delete_running_tasks", "DELETE", "running_tasks"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                scheduler.record_completion(
                    task_type="selfplay",
                    host="host-1",
                    started_at=now - 60.0,
                    completed_at=now,
                    success=True,
                )

            assert conn.in_transaction is False
            assert (
                conn.execute("SELECT COUNT(*) FROM duration_history").fetchone()[0] == 0
            )
            assert conn.execute("SELECT COUNT(*) FROM running_tasks").fetchone()[0] == 1
        finally:
            scheduler.close()

    def test_register_unregister_cancel_and_cleanup_roll_back_on_error(
        self, tmp_path: Path
    ) -> None:
        scheduler = DurationScheduler(db_path=tmp_path / "duration.db")
        try:
            conn = scheduler._get_connection()
            scheduler.register_running("t1", "selfplay", "host-1", expected_duration=60.0)
            scheduler.schedule_task(
                task_id="sched-1",
                task_type="selfplay",
                host="host-1",
                scheduled_start=time.time() + 60.0,
            )
            scheduler.record_completion(
                task_type="selfplay",
                host="host-1",
                started_at=time.time() - 120 * 86400,
                completed_at=time.time() - 120 * 86400 + 60.0,
            )

            _install_abort_trigger(
                conn, "fail_insert_running", "INSERT", "running_tasks"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                scheduler.register_running("t2", "selfplay", "host-1", expected_duration=60.0)
            assert conn.in_transaction is False

            _install_abort_trigger(
                conn, "fail_delete_running", "DELETE", "running_tasks"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                scheduler.unregister_running("t1")
            assert conn.in_transaction is False

            _install_abort_trigger(
                conn, "fail_delete_scheduled", "DELETE", "scheduled_tasks"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                scheduler.cancel_scheduled("sched-1")
            assert conn.in_transaction is False

            _install_abort_trigger(
                conn, "fail_delete_history", "DELETE", "duration_history"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                scheduler.cleanup_old_records(max_age_days=90)
            assert conn.in_transaction is False
        finally:
            scheduler.close()


class TestQueueMonitorTransactionRollback:
    """QueueMonitor writes must roll back cleanly and atomically."""

    def test_report_depth_rolls_back_metrics_and_status_when_event_insert_fails(
        self, tmp_path: Path
    ) -> None:
        monitor = QueueMonitor(db_path=tmp_path / "queue.db")
        try:
            conn = monitor._get_connection()
            callback_calls: list[object] = []
            monitor.register_callback(
                QueueType.TRAINING_DATA, lambda level: callback_calls.append(level)
            )
            _install_abort_trigger(
                conn,
                "fail_insert_backpressure_events",
                "INSERT",
                "backpressure_events",
            )

            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                monitor.report_depth(QueueType.TRAINING_DATA, depth=60000, host="host-1")

            assert conn.in_transaction is False
            assert conn.execute("SELECT COUNT(*) FROM queue_metrics").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM queue_status").fetchone()[0] == 0
            assert callback_calls == []
        finally:
            monitor.close()

    def test_cleanup_rolls_back_on_error(self, tmp_path: Path) -> None:
        monitor = QueueMonitor(db_path=tmp_path / "queue.db")
        try:
            conn = monitor._get_connection()
            with conn:
                conn.execute(
                    "INSERT INTO queue_metrics (queue_type, depth, host, timestamp) VALUES (?, ?, ?, ?)",
                    (QueueType.TRAINING_DATA.value, 10, "host-1", time.time() - 999999),
                )
            _install_abort_trigger(
                conn, "fail_delete_queue_metrics", "DELETE", "queue_metrics"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                monitor.cleanup(max_age_hours=1)
            assert conn.in_transaction is False
        finally:
            monitor.close()


class TestEphemeralDataGuardTransactionRollback:
    """EphemeralDataGuard thread-local writes must not leak open transactions."""

    def test_checkpoint_write_through_and_evacuation_roll_back_on_error(
        self, tmp_path: Path
    ) -> None:
        guard = EphemeralDataGuard(db_path=tmp_path / "ephemeral.db")
        try:
            conn = guard._get_connection()
            guard.queue_write_through("g1", "host-1", "/tmp/g1.db")
            evac_id = guard.request_evacuation("host-1")

            _install_abort_trigger(
                conn, "fail_insert_checkpoints", "INSERT", "host_checkpoints"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                guard.checkpoint(host="host-1", games_generated=5, games_synced=2)
            assert conn.in_transaction is False

            _install_abort_trigger(
                conn, "fail_insert_wt", "INSERT", "write_through_queue"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                guard.queue_write_through("g2", "host-1", "/tmp/g2.db")
            assert conn.in_transaction is False

            _install_abort_trigger(
                conn, "fail_update_wt", "UPDATE", "write_through_queue"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                guard.mark_write_through_complete("g1")
            assert conn.in_transaction is False

            _install_abort_trigger(
                conn, "fail_insert_evac", "INSERT", "evacuation_history"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                guard.request_evacuation("host-1")
            assert conn.in_transaction is False

            _install_abort_trigger(
                conn, "fail_update_evac", "UPDATE", "evacuation_history"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
                guard.complete_evacuation(evac_id, games_recovered=3, success=True)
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

        # 1. DurationScheduler
        scheduler = DurationScheduler(db_path=tmp_path / "duration_auto_close.db")
        try:
            scheduler.register_running("t1", "selfplay", "host-1", expected_duration=60.0)
            scheduler.register_running("t2", "selfplay", "host-1", expected_duration=60.0)
            assert (
                scheduler._get_connection()
                .execute("SELECT COUNT(*) FROM running_tasks")
                .fetchone()[0]
                == 2
            )
        finally:
            scheduler.close()

        # 2. QueueMonitor
        monitor = QueueMonitor(db_path=tmp_path / "queue_auto_close.db")
        try:
            monitor.report_depth(QueueType.TRAINING_DATA, depth=10, host="host-1")
            monitor.report_depth(QueueType.TRAINING_DATA, depth=20, host="host-1")
            assert (
                monitor._get_connection()
                .execute("SELECT COUNT(*) FROM queue_metrics")
                .fetchone()[0]
                == 2
            )
        finally:
            monitor.close()

        # 3. EphemeralDataGuard
        guard = EphemeralDataGuard(db_path=tmp_path / "ephemeral_auto_close.db")
        try:
            guard.queue_write_through("g1", "host-1", "/tmp/g1.db")
            guard.queue_write_through("g2", "host-1", "/tmp/g2.db")
            assert (
                guard._get_connection()
                .execute("SELECT COUNT(*) FROM write_through_queue")
                .fetchone()[0]
                == 2
            )
        finally:
            guard._get_connection().close()
