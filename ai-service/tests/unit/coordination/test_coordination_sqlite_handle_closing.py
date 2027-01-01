"""Regression tests for closing SQLite handles and read-only opens in app/coordination."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.coordination import (
    quality_feedback_handler,
    selfplay_upload_daemon,
    sync_durability,
)
from app.utils import sqlite_utils


class _TrackingConnection(sqlite3.Connection):
    """SQLite connection subclass recording explicit close() calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def _install_tracker(monkeypatch: pytest.MonkeyPatch, *modules: Any) -> list[_TrackingConnection]:
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _tracking_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        assert isinstance(conn, _TrackingConnection)
        opened.append(conn)
        return conn

    for mod in (*modules, sqlite_utils):
        if hasattr(mod, "sqlite3"):
            monkeypatch.setattr(mod.sqlite3, "connect", _tracking_connect)
    return opened


def test_sync_durability_init_db_closes_connections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened = _install_tracker(monkeypatch, sync_durability)

    sync_durability.SyncWAL(db_path=tmp_path / "sync_wal.db")
    sync_durability.DeadLetterQueue(db_path=tmp_path / "dlq.db")

    assert len(opened) == 2
    assert all(c.closed_by_caller for c in opened), (
        "with sqlite3.connect(...) only manages transactions and does not close the connection"
    )


def test_quality_feedback_handler_closes_handle_and_preserves_pending_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good_db = tmp_path / "games.db"
    conn = sqlite3.connect(good_db)
    try:
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT,
                game_status TEXT,
                winner INTEGER,
                termination_reason TEXT,
                total_moves INTEGER,
                created_at REAL
            )
            """
        )
        conn.execute(
            "INSERT INTO games VALUES ('g1', 'finished', 1, 'ring_elimination', 30, 1700000000.0)"
        )
        conn.commit()
    finally:
        conn.close()

    handler = quality_feedback_handler.QualityFeedbackHandler.__new__(
        quality_feedback_handler.QualityFeedbackHandler
    )
    opened = _install_tracker(monkeypatch, quality_feedback_handler)
    score = handler._assess_selfplay_quality(str(good_db), games_count=500)
    assert 0.0 <= score <= 1.0
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control: empty DB beside pending -wal preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-qfh-wal")
    with pytest.raises(sqlite3.OperationalError):
        handler._assess_selfplay_quality(str(empty_db), games_count=100)
    assert wal.exists() and wal.read_bytes() == b"pending-qfh-wal"


def test_selfplay_upload_daemon_get_database_info_closes_handle_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good_db = tmp_path / "selfplay.db"
    conn = sqlite3.connect(good_db)
    try:
        conn.execute(
            "CREATE TABLE games (game_id TEXT, winner INTEGER, board_type TEXT, num_players INTEGER, created_at REAL)"
        )
        conn.execute("INSERT INTO games VALUES ('g1', 1, 'hex8', 2, 1700000000.0)")
        conn.commit()
    finally:
        conn.close()

    daemon = selfplay_upload_daemon.SelfplayUploadDaemon.__new__(
        selfplay_upload_daemon.SelfplayUploadDaemon
    )
    opened = _install_tracker(monkeypatch, selfplay_upload_daemon)
    info = daemon._get_database_info_sync(good_db)
    assert info is not None
    assert info["config_key"] == "hex8_2p"
    assert info["game_count"] == 1
    assert len(opened) == 1 and opened[0].closed_by_caller

    # Negative control: empty DB beside pending -wal returns None and preserves -wal
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-upload-daemon-wal")
    assert daemon._get_database_info_sync(empty_db) is None
    assert wal.exists() and wal.read_bytes() == b"pending-upload-daemon-wal"
