"""Regression tests proving ModelDeduplicator closes every SQLite cache connection."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from unittest.mock import patch

from app.utils.model_deduplicator import ModelDeduplicator, UniqueModel


class _TrackingConnection(sqlite3.Connection):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def test_model_deduplicator_closes_all_sqlite_connections(tmp_path: Path) -> None:
    """Every cache DB operation in ModelDeduplicator must close its SQLite connection."""
    opened: list[_TrackingConnection] = []
    real_connect = sqlite3.connect

    def _recording_connect(*args, **kwargs):
        kwargs.setdefault("factory", _TrackingConnection)
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    sample_file = tmp_path / "model.pth"
    sample_file.write_bytes(b"weights")
    stat = sample_file.stat()

    with patch("sqlite3.connect", side_effect=_recording_connect):
        dedup = ModelDeduplicator(cache_db=tmp_path / "dedup.db")
        assert dedup._get_cached_checksum(sample_file, stat.st_size, stat.st_mtime) is None
        dedup._cache_checksum(sample_file, "abc123", stat.st_size, stat.st_mtime)
        assert dedup._get_cached_checksum(sample_file, stat.st_size, stat.st_mtime) == "abc123"
        model = UniqueModel(
            sha256="abc123",
            canonical_path=sample_file,
            all_paths=[sample_file],
            board_type="square8",
            num_players=2,
            model_family="nn",
            file_size=stat.st_size,
            architecture="v2",
            first_seen=time.time(),
        )
        dedup._save_to_db([model])
        loaded = dedup.load_from_db()

    assert len(loaded) == 1
    assert loaded[0].sha256 == "abc123"
    assert len(opened) >= 6
    assert all(conn.closed_by_caller for conn in opened)
