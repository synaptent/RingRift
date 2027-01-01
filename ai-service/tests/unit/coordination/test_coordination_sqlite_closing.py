"""Regression tests proving coordination SQLite stores close connections after every call."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import patch

from app.coordination.delivery_ledger import DeliveryLedger
from app.coordination.training_watchdog_daemon import (
    TrainingWatchdogConfig,
    TrainingWatchdogDaemon,
)
from app.coordination.work_queue import WorkQueue


class _TrackingConnection(sqlite3.Connection):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def test_delivery_ledger_closes_sqlite_connections(tmp_path: Path) -> None:
    """Every DeliveryLedger DB operation must close its SQLite connection before returning."""
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _recording_connect(*args, **kwargs):
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    with patch("sqlite3.connect", side_effect=_recording_connect):
        ledger = DeliveryLedger(db_path=tmp_path / "delivery_ledger.db")
        rec = ledger.record_delivery_started(
            data_type="model",
            data_path="models/test.pth",
            target_node="node-1",
        )
        ledger.record_delivery_transferred(rec.delivery_id, checksum="abc123")
        ledger.record_delivery_verified(rec.delivery_id, verified_checksum="abc123")
        assert ledger.get_delivery(rec.delivery_id) is not None
        assert ledger.get_overall_status()["total_deliveries"] == 1

    assert len(opened) >= 5
    assert all(conn.closed_by_caller for conn in opened)


def test_training_watchdog_daemon_closes_sqlite_connections(tmp_path: Path) -> None:
    """TrainingWatchdogDaemon persistence calls must close their SQLite connections."""
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _recording_connect(*args, **kwargs):
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    config = TrainingWatchdogConfig(db_path=tmp_path / "watchdog.db")
    with patch("sqlite3.connect", side_effect=_recording_connect):
        daemon = TrainingWatchdogDaemon(config=config)
        daemon.register_training_process(
            config_key="hex8_2p",
            pid=999999,
            node_id="node-1",
        )
        assert daemon.heartbeat("hex8_2p", 999999, node_id="node-1") is True
        assert len(daemon.get_active_training_processes()) == 1
        daemon.mark_completed("hex8_2p", node_id="node-1")

    assert len(opened) >= 5
    assert all(conn.closed_by_caller for conn in opened)


def test_work_queue_storage_closes_init_and_backpressure_connections(tmp_path: Path) -> None:
    """WorkQueueStorageMixin init and backpressure persistence must close SQLite connections."""
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _recording_connect(*args, **kwargs):
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    with patch("sqlite3.connect", side_effect=_recording_connect):
        wq = WorkQueue(db_path=tmp_path / "work_queue.db")
        wq._init_db()
        wq._db_initialized = True
        wq._persist_backpressure_state()
        wq._load_backpressure_state()

    assert len(opened) >= 3
    assert all(conn.closed_by_caller for conn in opened)
