"""Regression tests for read-only SQLite reads in quality_monitor, quality_feedback, and training_freshness."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest

from app.coordination.feedback.quality_feedback import QualityFeedbackMixin
from app.coordination.quality_monitor_daemon import (
    QualityMonitorConfig,
    QualityMonitorDaemon,
)
from app.coordination.training_freshness import TrainingFreshnessChecker


class _TrackingConnection(sqlite3.Connection):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


class _DummyQualityFeedback(QualityFeedbackMixin):
    pass


def _create_games_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                game_status TEXT NOT NULL,
                winner INTEGER,
                termination_reason TEXT,
                total_moves INTEGER,
                created_at TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO games VALUES (?, ?, ?, ?, ?, ?)",
            ("g1", "complete", 1, "territory", 42, "2026-12-31T00:00:00Z"),
        )
        conn.commit()
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_quality_monitor_preserves_wal_and_closes_connection(tmp_path: Path) -> None:
    """QualityMonitorDaemon must preserve pending -wal beside a 0-byte DB and close connections."""
    games_dir = tmp_path / "games"
    games_dir.mkdir()

    empty_db = games_dir / "selfplay_hex8_2p.db"
    wal_path = Path(f"{empty_db}-wal")
    empty_db.write_bytes(b"")
    wal_bytes = b"pending-quality-monitor-wal"
    wal_path.write_bytes(wal_bytes)

    daemon = QualityMonitorDaemon(
        config=QualityMonitorConfig(
            data_dir=str(games_dir),
            database_pattern="*.db",
        )
    )
    await daemon._get_current_quality()
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    empty_db.unlink()
    wal_path.unlink()

    real_db = games_dir / "selfplay_square8_2p.db"
    _create_games_db(real_db)

    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _recording_connect(*args, **kwargs):
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    with patch("sqlite3.connect", side_effect=_recording_connect):
        result = await daemon._get_current_quality()

    assert result.sample_count == 1
    assert opened
    assert all(conn.closed_by_caller for conn in opened)


def test_quality_feedback_preserves_wal_closes_connection_and_handles_row_error(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """QualityFeedbackMixin must preserve -wal, return 0.3 on damaged DBs, close connections, and not crash on sqlite3.Row."""
    mixin = _DummyQualityFeedback()

    empty_db = tmp_path / "empty.db"
    wal_path = Path(f"{empty_db}-wal")
    empty_db.write_bytes(b"")
    wal_bytes = b"pending-quality-feedback-wal"
    wal_path.write_bytes(wal_bytes)

    score_empty = mixin._assess_selfplay_quality(str(empty_db), games_count=1000)
    assert score_empty == 0.3
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    damaged_db = tmp_path / "damaged.db"
    damaged_db.write_bytes(b"not-a-valid-sqlite-database-header")
    with caplog.at_level("WARNING"):
        score_damaged = mixin._assess_selfplay_quality(str(damaged_db), games_count=1000)
    assert score_damaged == 0.3
    assert any("damaged.db" in rec.message for rec in caplog.records)

    real_db = tmp_path / "real.db"
    _create_games_db(real_db)

    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _recording_connect(*args, **kwargs):
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    with (
        patch("sqlite3.connect", side_effect=_recording_connect),
        patch(
            "app.quality.unified_quality.compute_game_quality_from_params",
            side_effect=ValueError("bad game payload"),
        ),
    ):
        # Must not crash with AttributeError: 'sqlite3.Row' object has no attribute 'get'
        score = mixin._assess_selfplay_quality(str(real_db), games_count=10)

    assert 0.0 <= score <= 1.0
    assert opened
    assert all(conn.closed_by_caller for conn in opened)


def test_training_freshness_preserves_wal_avoids_missing_db_creation_and_closes(
    tmp_path: Path,
) -> None:
    """TrainingFreshness DB helpers must not create missing files, preserve -wal, and close connections."""
    checker = TrainingFreshnessChecker()

    missing_db = tmp_path / "missing.db"
    assert checker._get_db_game_count(missing_db) == 0
    assert not missing_db.exists()
    assert checker._get_db_newest_game_time(missing_db) is None
    assert not missing_db.exists()

    empty_db = tmp_path / "pending.db"
    wal_path = Path(f"{empty_db}-wal")
    empty_db.write_bytes(b"")
    wal_bytes = b"pending-freshness-wal"
    wal_path.write_bytes(wal_bytes)

    assert checker._get_db_game_count(empty_db) == 0
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    assert checker._get_db_newest_game_time(empty_db) is None
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    real_db = tmp_path / "real.db"
    _create_games_db(real_db)

    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _recording_connect(*args, **kwargs):
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    with patch("sqlite3.connect", side_effect=_recording_connect):
        assert checker._get_db_game_count(real_db) == 1
        assert checker._get_db_newest_game_time(real_db) is not None

    assert len(opened) >= 2
    assert all(conn.closed_by_caller for conn in opened)
