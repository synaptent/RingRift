"""Regression tests for read-only/closing SQLite handles in UnifiedClusterMonitor."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.monitoring import unified_cluster_monitor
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

    monkeypatch.setattr(unified_cluster_monitor.sqlite3, "connect", _tracking_connect)
    monkeypatch.setattr(sqlite_utils.sqlite3, "connect", _tracking_connect)
    return opened


def test_unified_cluster_monitor_closes_connections_on_schema_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    training_db = tmp_path / "training.db"
    conn = sqlite3.connect(training_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    # Older games DB without parity_status / quality_score triggers OperationalError mid-method
    games_db = tmp_path / "games.db"
    conn = sqlite3.connect(games_db)
    conn.execute("CREATE TABLE games (game_id TEXT, created_at TEXT)")
    conn.execute("INSERT INTO games VALUES ('g1', datetime('now'))")
    conn.commit()
    conn.close()

    monitor = unified_cluster_monitor.UnifiedClusterMonitor()
    monitor._training_db = training_db
    monitor._games_db = games_db

    opened = _install_tracker(monkeypatch)

    asyncio.run(monitor._get_training_status())
    quality = asyncio.run(monitor._get_data_quality())
    assert quality.total_games == 1

    assert len(opened) == 2
    leaked = [c for c in opened if not c.closed_by_caller]
    assert leaked == [], f"Leaked {len(leaked)}/{len(opened)} UnifiedClusterMonitor SQLite connections"


def test_unified_cluster_monitor_reads_preserve_pending_wal_beside_empty_db(
    tmp_path: Path,
) -> None:
    empty_training = tmp_path / "empty_training.db"
    empty_training.write_bytes(b"")
    training_wal = tmp_path / "empty_training.db-wal"
    training_wal.write_bytes(b"pending-training-wal")

    empty_games = tmp_path / "empty_games.db"
    empty_games.write_bytes(b"")
    games_wal = tmp_path / "empty_games.db-wal"
    games_wal.write_bytes(b"pending-games-wal")

    monitor = unified_cluster_monitor.UnifiedClusterMonitor()
    monitor._training_db = empty_training
    monitor._games_db = empty_games

    asyncio.run(monitor._get_training_status())
    asyncio.run(monitor._get_data_quality())

    assert training_wal.exists() and training_wal.read_bytes() == b"pending-training-wal"
    assert games_wal.exists() and games_wal.read_bytes() == b"pending-games-wal"
