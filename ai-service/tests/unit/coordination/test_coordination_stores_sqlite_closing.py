"""Regression tests for SQLite connection closing and WAL preservation in coordination stores."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import patch

from app.coordination.job_scheduler import get_config_game_counts
from app.coordination.orchestrator_registry import OrchestratorRegistry
from app.coordination.subscription_store import SubscriptionStore
from app.coordination.training_trigger_daemon import (
    ConfigTrainingState,
    TrainingTriggerConfig,
    TrainingTriggerDaemon,
)


class _TrackingConnection(sqlite3.Connection):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def test_subscription_store_closes_sqlite_connections(tmp_path: Path) -> None:
    """SubscriptionStore operations must close every SQLite connection before returning."""
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _recording_connect(*args, **kwargs):
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    with patch("sqlite3.connect", side_effect=_recording_connect):
        store = SubscriptionStore(db_path=tmp_path / "subscriptions.db")
        store.register_subscription(
            subscriber_name="TestSubscriber",
            event_type="DATA_SYNC_COMPLETED",
            handler_path="tests:handler",
            pid=12345,
        )
        assert len(store.get_active_subscriptions()) == 1
        assert isinstance(store.get_stats(), dict)

    assert len(opened) >= 4
    assert all(conn.closed_by_caller for conn in opened)


def test_training_trigger_daemon_closes_state_db_connections(tmp_path: Path) -> None:
    """TrainingTriggerDaemon state persistence must close every SQLite connection."""
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _recording_connect(*args, **kwargs):
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    with patch("sqlite3.connect", side_effect=_recording_connect):
        daemon = TrainingTriggerDaemon(config=TrainingTriggerConfig())
        daemon._state_db_path = tmp_path / "trigger_state.db"
        daemon._init_state_db()
        daemon._training_states["hex8_2p"] = ConfigTrainingState(
            config_key="hex8_2p",
            board_type="hex8",
            num_players=2,
        )
        daemon._save_state()
        daemon._training_states.clear()
        daemon._load_state()

    assert len(opened) >= 3
    assert all(conn.closed_by_caller for conn in opened)


def test_orchestrator_registry_init_db_closes_connection(tmp_path: Path) -> None:
    """OrchestratorRegistry._init_db must close its SQLite connection before returning."""
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _recording_connect(*args, **kwargs):
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    with patch("sqlite3.connect", side_effect=_recording_connect):
        registry = OrchestratorRegistry.__new__(OrchestratorRegistry)
        registry._db_path = tmp_path / "orchestrator_registry.db"
        registry._init_db()

    assert len(opened) >= 1
    assert all(conn.closed_by_caller for conn in opened)


def test_job_scheduler_get_config_game_counts_preserves_wal_and_closes(tmp_path: Path) -> None:
    """get_config_game_counts must preserve pending -wal beside 0-byte DB and close connections."""
    empty_db = tmp_path / "pending_elo.db"
    wal_path = Path(f"{empty_db}-wal")
    empty_db.write_bytes(b"")
    wal_bytes = b"pending-job-scheduler-elo-wal"
    wal_path.write_bytes(wal_bytes)

    assert get_config_game_counts(empty_db) == {}
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    real_db = tmp_path / "elo.db"
    conn = sqlite3.connect(str(real_db))
    try:
        conn.execute(
            "CREATE TABLE match_history (board_type TEXT, num_players INTEGER)"
        )
        conn.execute("INSERT INTO match_history VALUES ('hex8', 2)")
        conn.execute("INSERT INTO match_history VALUES ('hex8', 2)")
        conn.commit()
    finally:
        conn.close()

    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _recording_connect(*args, **kwargs):
        kwargs.setdefault("factory", _TrackingConnection)
        c = real_connect(*args, **kwargs)
        opened.append(c)
        return c

    with patch("sqlite3.connect", side_effect=_recording_connect):
        counts = get_config_game_counts(real_db)

    assert counts == {"hex8_2p": 2}
    assert opened
    assert all(c.closed_by_caller for c in opened)
