"""Regression tests for read-only/closing SQLite handles in MetricsDatabase."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.monitoring import training_dashboard
from app.utils import sqlite_utils


class _TrackingConnection(sqlite3.Connection):
    """SQLite connection subclass recording explicit close() calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def _install_tracker(monkeypatch: pytest.MonkeyPatch) -> list[_TrackingConnection]:
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _tracking_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        assert isinstance(conn, _TrackingConnection)
        opened.append(conn)
        return conn

    monkeypatch.setattr(training_dashboard.sqlite3, "connect", _tracking_connect)
    monkeypatch.setattr(sqlite_utils.sqlite3, "connect", _tracking_connect)
    return opened


def test_metrics_database_closes_connections_on_query_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "metrics.db"
    db = training_dashboard.MetricsDatabase(db_path)

    # Drop tables so all 4 query methods raise sqlite3.OperationalError
    conn = sqlite3.connect(db_path)
    for table in ("training_metrics", "elo_snapshots", "cluster_metrics", "alerts"):
        conn.execute(f"DROP TABLE {table}")
    conn.commit()
    conn.close()

    opened = _install_tracker(monkeypatch)

    for fn in (
        db.get_training_metrics,
        db.get_elo_history,
        db.get_cluster_metrics,
        db.get_alerts,
    ):
        with pytest.raises(sqlite3.Error):
            fn()

    assert len(opened) == 4
    leaked = [c for c in opened if not c.closed_by_caller]
    assert leaked == [], f"Leaked {len(leaked)}/{len(opened)} MetricsDatabase SQLite connections on error"


def test_metrics_database_reads_preserve_pending_wal_beside_empty_db(
    tmp_path: Path,
) -> None:
    db = training_dashboard.MetricsDatabase.__new__(training_dashboard.MetricsDatabase)
    empty_db = tmp_path / "pending_metrics.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending_metrics.db-wal"
    wal.write_bytes(b"pending-wal-data")
    db.db_path = empty_db

    with pytest.raises(sqlite3.OperationalError):
        db.get_training_metrics()

    assert wal.exists() and wal.read_bytes() == b"pending-wal-data"


def test_metrics_database_write_and_read_roundtrip_closes_all_connections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened = _install_tracker(monkeypatch)
    db = training_dashboard.MetricsDatabase(tmp_path / "metrics_ok.db")

    db.insert_training_metrics(
        training_dashboard.TrainingMetrics(
            timestamp="2026-12-31T00:00:00Z",
            epoch=1,
            step=10,
            loss=0.5,
            policy_loss=0.3,
            value_loss=0.2,
            accuracy=0.8,
            learning_rate=1e-3,
            batch_size=32,
            samples_per_second=100.0,
        )
    )
    db.insert_elo_snapshot(
        training_dashboard.EloSnapshot(
            timestamp="2026-12-31T00:00:00Z",
            model_id="m1",
            elo=1520.0,
            games_played=20,
            win_rate=0.6,
            board_type="hex8",
            num_players=2,
        )
    )
    db.insert_cluster_metrics(
        training_dashboard.ClusterMetrics(
            timestamp="2026-12-31T00:00:00Z",
            host_name="host-1",
            cpu_percent=50.0,
            memory_percent=40.0,
        )
    )
    db.insert_selfplay_metrics(
        training_dashboard.SelfPlayMetrics(
            timestamp="2026-12-31T00:00:00Z",
            board_type="hex8",
            num_players=2,
            games_completed=10,
            games_per_hour=5.0,
            avg_game_length=40.0,
            draw_rate=0.05,
            first_player_win_rate=0.52,
        )
    )
    db.insert_alert(
        training_dashboard.Alert(
            timestamp="2026-12-31T00:00:00Z",
            severity="info",
            category="test",
            message="ok",
        )
    )

    assert len(db.get_training_metrics()) == 1
    assert len(db.get_elo_history()) == 1
    assert len(db.get_cluster_metrics()) == 1
    assert len(db.get_alerts()) == 1

    assert len(opened) == 10
    assert all(c.closed_by_caller for c in opened)
