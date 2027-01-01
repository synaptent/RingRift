"""Regression tests proving rotating_disk_pool and orphan_detection_daemon close SQLite connections."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import patch

from app.coordination.orphan_detection_daemon import (
    OrphanDetectionConfig,
    OrphanDetectionDaemon,
    OrphanInfo,
)
from app.coordination.rotating_disk_pool import RotatingDiskPoolManager, RotatingPoolConfig


class _TrackingConnection(sqlite3.Connection):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def test_rotating_disk_pool_closes_sqlite_connections(tmp_path: Path) -> None:
    """RotatingDiskPoolManager DB operations must close every SQLite connection."""
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _recording_connect(*args, **kwargs):
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    sample_file = tmp_path / "data" / "games" / "synced" / "sample.db"
    sample_file.parent.mkdir(parents=True, exist_ok=True)
    sample_file.write_bytes(b"0123456789")

    with patch("sqlite3.connect", side_effect=_recording_connect):
        mgr = RotatingDiskPoolManager(root_path=tmp_path, config=RotatingPoolConfig())
        mgr.mark_data_for_rotation(sample_file, config_key="hex8_2p")
        assert mgr.get_pool_usage_bytes() == 10
        stats = mgr.get_pool_stats()
        assert stats.file_count == 1
        assert mgr.cleanup_missing_entries() == 0

    assert len(opened) >= 5
    assert all(conn.closed_by_caller for conn in opened)


def test_orphan_detection_failed_orphans_db_closes_sqlite_connections(tmp_path: Path) -> None:
    """OrphanDetectionDaemon failed-orphans DB persistence must close every SQLite connection."""
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _recording_connect(*args, **kwargs):
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    orphan = OrphanInfo(
        path=tmp_path / "broken.db",
        game_count=5,
        file_size_bytes=1024,
        modified_time=1700000000.0,
        board_type="hex8",
        num_players=2,
    )

    with patch("sqlite3.connect", side_effect=_recording_connect):
        daemon = OrphanDetectionDaemon(config=OrphanDetectionConfig())
        daemon._failed_orphans_db = tmp_path / "failed_orphans.db"
        daemon._init_failed_orphans_db()
        daemon._persist_failed_orphan(orphan, "test failure")
        daemon._clear_failed_orphan(orphan.path)

    assert len(opened) >= 3
    assert all(conn.closed_by_caller for conn in opened)
