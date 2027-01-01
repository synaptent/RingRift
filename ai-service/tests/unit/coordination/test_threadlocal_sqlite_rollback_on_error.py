"""Regression tests ensuring caught sqlite3 write errors roll back thread-local transactions."""

from __future__ import annotations

from pathlib import Path


def test_model_registry_add_tag_rolls_back_on_duplicate_integrity_error(tmp_path: Path) -> None:
    from app.training.model_registry import RegistryDatabase

    db = RegistryDatabase(tmp_path / "registry.db")
    try:
        conn = db.conn
        conn.execute(
            "INSERT INTO models (model_id, name, description, model_type, created_at, updated_at) "
            "VALUES ('m1', 'm1', '', 'nn', '2026-01-01', '2026-01-01')"
        )
        conn.execute(
            "INSERT INTO versions (model_id, version, stage, file_path, file_hash, file_size_bytes, "
            "metrics_json, training_config_json, created_at, updated_at) "
            "VALUES ('m1', 1, 'dev', 'm1.pth', 'abc', 10, '{}', '{}', '2026-01-01', '2026-01-01')"
        )
        conn.commit()

        db.add_tag("m1", 1, "prod")
        assert db.conn.in_transaction is False

        # Duplicate insert triggers sqlite3.IntegrityError; must NOT leave conn.in_transaction True
        db.add_tag("m1", 1, "prod")
        assert db.conn.in_transaction is False
    finally:
        db.close()


def test_duration_scheduler_schedule_task_rolls_back_on_sqlite_error(tmp_path: Path) -> None:
    from app.coordination.duration_scheduler import DurationScheduler

    scheduler = DurationScheduler(db_path=tmp_path / "duration.db")
    try:
        conn = scheduler._get_connection()
        conn.execute(
            "CREATE TRIGGER fail_sched BEFORE INSERT ON scheduled_tasks "
            "BEGIN SELECT RAISE(ABORT, 'simulated write error'); END"
        )
        conn.commit()

        ok = scheduler.schedule_task("t1", "selfplay", "host-1")
        assert ok is False
        assert conn.in_transaction is False
    finally:
        scheduler.close()


def test_queue_monitor_cleanup_old_metrics_rolls_back_on_sqlite_error(tmp_path: Path) -> None:
    from app.coordination.queue_monitor import QueueMonitor

    monitor = QueueMonitor(db_path=tmp_path / "queue.db")
    try:
        conn = monitor._get_connection()
        conn.execute(
            "INSERT INTO queue_metrics (queue_type, depth, host, timestamp) "
            "VALUES ('training', 1, 'host-1', 1.0)"
        )
        conn.execute(
            "CREATE TRIGGER fail_cleanup BEFORE DELETE ON queue_metrics "
            "BEGIN SELECT RAISE(ABORT, 'simulated delete error'); END"
        )
        conn.commit()

        monitor._cleanup_old_metrics(max_age_days=1)
        assert conn.in_transaction is False
    finally:
        monitor.close()


def test_ephemeral_data_guard_record_emergency_sync_rolls_back_on_sqlite_error(
    tmp_path: Path,
) -> None:
    from app.coordination.ephemeral_data_guard import EphemeralDataGuard

    guard = EphemeralDataGuard(db_path=tmp_path / "ephemeral.db")
    try:
        conn = guard._get_connection()
        conn.execute(
            "CREATE TRIGGER fail_evac BEFORE INSERT ON evacuation_history "
            "BEGIN SELECT RAISE(ABORT, 'simulated insert error'); END"
        )
        conn.commit()

        guard.record_emergency_sync("host-1", files_synced=1, files_failed=0, files_skipped=0)
        assert conn.in_transaction is False
    finally:
        conn.close()
