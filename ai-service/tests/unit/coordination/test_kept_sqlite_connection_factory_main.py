"""Regression tests for kept SQLite connections under _AutoClosingConnection patch.

scripts/p2p_orchestrator.py monkey-patches sqlite3.connect with
kwargs.setdefault("factory", _AutoClosingConnection) whose __exit__ closes
the connection. Any store that caches/reuses a connection must pass
factory=sqlite3.Connection so `with conn:` commits/rolls back without closing
the cached handle.

Tests two writes in a row with that replacement active (without importing or
starting p2p_orchestrator) across db_utils.get_db_connection and all 12
kept-connection stores on main.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from app.coordination.duration_scheduler import DurationScheduler
from app.coordination.ephemeral_data_guard import EphemeralDataGuard
from app.coordination.event_router import CrossProcessEventQueue
from app.coordination.load_forecaster import LoadForecaster
from app.coordination.queue_monitor import QueueMonitor, QueueType
from app.coordination.task_coordinator import TaskInfo, TaskRegistry
from app.coordination.transfer_verification import TransferVerifier
from app.coordination.types import TaskType
from app.distributed.db_utils import get_db_connection
from app.distributed.unified_manifest import DataManifest
from app.distributed.unified_wal import ConnectionPool
from app.training.evaluation_status import EvaluationStatus, EvaluationStatusTracker
from app.training.gauntlet_results_db import GauntletResultsDB
from app.training.model_registry import (
    ModelMetrics,
    ModelStage,
    ModelType,
    RegistryDatabase,
    TrainingConfig,
)


class _AutoClosingConnection(sqlite3.Connection):
    """Exact behavioral twin of scripts.p2p_orchestrator._AutoClosingConnection."""

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            if exc_type is None:
                self.commit()
            else:
                self.rollback()
        finally:
            self.close()
        return False


@pytest.fixture
def auto_closing_sqlite(monkeypatch: pytest.MonkeyPatch):
    """Activate the p2p_orchestrator sqlite3.connect default factory replacement."""
    original_connect = sqlite3.connect

    def _patched_connect(*args, **kwargs):
        kwargs.setdefault("factory", _AutoClosingConnection)
        return original_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", _patched_connect)
    yield


def test_get_db_connection_factory_keeps_connection_open_across_two_writes(
    tmp_path: Path, auto_closing_sqlite
) -> None:
    conn = get_db_connection(tmp_path / "direct.db", factory=sqlite3.Connection)
    try:
        with conn:
            conn.execute("CREATE TABLE t (x INTEGER)")
            conn.execute("INSERT INTO t VALUES (1)")
        with conn:
            conn.execute("INSERT INTO t VALUES (2)")
        assert conn.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 2
    finally:
        conn.close()


def test_model_registry_two_writes_under_auto_closing_patch(
    tmp_path: Path, auto_closing_sqlite
) -> None:
    db = RegistryDatabase(tmp_path / "registry.db")
    try:
        db.create_model("m1", "Model 1", ModelType.POLICY_VALUE)
        db.create_version(
            "m1",
            1,
            ModelStage.DEVELOPMENT,
            "models/m1_v1.pth",
            "abc123",
            128,
            ModelMetrics(),
            TrainingConfig(),
        )
        db.add_tag("m1", 1, "tag-a")
        db.add_tag("m1", 1, "tag-b")
        assert len(db.search_by_tag("tag-b")) == 1
    finally:
        db.close()


def test_duration_queue_ephemeral_two_writes_under_auto_closing_patch(
    tmp_path: Path, auto_closing_sqlite
) -> None:
    now = time.time()

    scheduler = DurationScheduler(db_path=tmp_path / "duration.db")
    try:
        assert scheduler.schedule_task("s1", "selfplay", "host-1", now + 60) is True
        assert scheduler.schedule_task("s2", "selfplay", "host-1", now + 120) is True
        assert len(scheduler.get_scheduled_tasks()) == 2
    finally:
        scheduler.close()

    monitor = QueueMonitor(db_path=tmp_path / "queue.db")
    try:
        monitor.report_depth(QueueType.TRAINING_DATA, depth=10, host="host-1")
        monitor._cleanup_old_metrics()
        monitor._cleanup_old_metrics()
        assert monitor.get_status(QueueType.TRAINING_DATA) is not None
    finally:
        monitor.close()

    guard = EphemeralDataGuard(db_path=tmp_path / "ephemeral.db")
    conn = guard._get_connection()
    try:
        guard.record_emergency_sync("host-1", files_synced=3, files_failed=0, files_skipped=0)
        guard.record_emergency_sync("host-1", files_synced=4, files_failed=0, files_skipped=0)
        assert conn.execute("SELECT COUNT(*) FROM evacuation_history").fetchone()[0] == 2
    finally:
        conn.close()


def test_task_load_transfer_two_writes_under_auto_closing_patch(
    tmp_path: Path, auto_closing_sqlite, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = time.time()

    registry = TaskRegistry(tmp_path / "tasks.db")
    try:
        registry.register_task(TaskInfo("t1", TaskType.SELFPLAY, "host-1", now))
        registry.register_task(TaskInfo("t2", TaskType.SELFPLAY, "host-1", now))
        assert len(registry.get_all_running_tasks()) == 2
    finally:
        registry.close()

    forecaster = LoadForecaster(db_path=tmp_path / "load.db")
    try:
        forecaster.record_load_snapshot(active_jobs=1, busy_hosts=1, total_hosts=2, gpu_hosts=1)
        forecaster.record_load_snapshot(active_jobs=2, busy_hosts=2, total_hosts=2, gpu_hosts=1)
        assert forecaster._get_connection().execute("SELECT COUNT(*) FROM hourly_load").fetchone()[0] == 2
    finally:
        forecaster.close()

    monkeypatch.setattr(
        "app.coordination.transfer_verification.QUARANTINE_DIR",
        tmp_path / "quarantine",
    )
    verifier = TransferVerifier(db_path=tmp_path / "transfers.db")
    conn = verifier._get_connection()
    try:
        t1 = verifier.record_transfer("a.db", "b.db", "chk1")
        t2 = verifier.record_transfer("c.db", "d.db", "chk2")
        assert t2 > t1
    finally:
        conn.close()


def test_gauntlet_eval_events_two_writes_under_auto_closing_patch(
    tmp_path: Path, auto_closing_sqlite
) -> None:
    gauntlet_db = GauntletResultsDB(db_path=tmp_path / "gauntlet.db")
    with gauntlet_db._get_conn() as conn:
        try:
            gauntlet_db.store_result("m1", "hex8", 2, "random", wins=6, losses=4)
            gauntlet_db.store_result("m1", "hex8", 2, "random", wins=7, losses=3)
            assert conn.execute("SELECT COUNT(*) FROM gauntlet_matches").fetchone()[0] == 2
        finally:
            conn.close()

    tracker = EvaluationStatusTracker(db_path=tmp_path / "eval_status.db")
    try:
        sha1 = "1" * 64
        sha2 = "2" * 64
        tracker.register_model("models/m1.pth", "hex8", 2, model_sha256=sha1)
        tracker.register_model("models/m2.pth", "hex8", 2, model_sha256=sha2)
        assert tracker.update_status(sha1, "hex8", 2, "default", EvaluationStatus.FAILED, "err1") is True
        assert tracker.update_status(sha2, "hex8", 2, "default", EvaluationStatus.FAILED, "err2") is True
    finally:
        tracker.close()

    queue = CrossProcessEventQueue(db_path=tmp_path / "events.db", maintenance_publish_interval=0)
    try:
        s1 = queue.subscribe("w1")
        s2 = queue.subscribe("w2")
        queue.unsubscribe(s1)
        queue.unsubscribe(s2)
        assert type(queue._get_connection()) is sqlite3.Connection
    finally:
        queue.close()


def test_unified_wal_and_manifest_two_writes_under_auto_closing_patch(
    tmp_path: Path, auto_closing_sqlite
) -> None:
    pool = ConnectionPool(db_path=tmp_path / "wal.db")
    try:
        with pool.get_connection() as conn, conn:
            conn.execute("CREATE TABLE t (x INTEGER)")
            conn.execute("INSERT INTO t VALUES (1)")
        with pool.get_connection() as conn, conn:
            conn.execute("INSERT INTO t VALUES (2)")
        with pool.get_connection() as conn:
            assert conn.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 2
    finally:
        pool.close_all()

    manifest = DataManifest(db_path=tmp_path / "manifest.db")
    try:
        with manifest._connection() as conn, conn:
            conn.execute(
                "INSERT INTO synced_games (game_id, source_host, source_db, synced_at) VALUES ('g1', 'h1', 'a.db', 1.0)"
            )
        with manifest._connection() as conn, conn:
            conn.execute(
                "INSERT INTO synced_games (game_id, source_host, source_db, synced_at) VALUES ('g2', 'h1', 'a.db', 2.0)"
            )
        assert manifest.is_game_synced("g2") is True
    finally:
        manifest.close()
