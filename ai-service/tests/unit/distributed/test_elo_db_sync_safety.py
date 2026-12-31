"""Regression tests for read-only SQLite and stalled-peer timeouts in scripts/elo_db_sync.py."""

from __future__ import annotations

import sqlite3
import threading
import time
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from scripts import elo_db_sync


def test_readonly_queries_preserve_pending_wal_beside_empty_db(tmp_path: Path) -> None:
    """Read-only helpers in elo_db_sync must never unlink a pending -wal sidecar next to an empty DB."""
    db_path = tmp_path / "unified_elo.db"
    wal_path = tmp_path / "unified_elo.db-wal"
    wal_payload = b"pending-elo-wal-frames" * 4
    db_path.write_bytes(b"")
    wal_path.write_bytes(wal_payload)

    with pytest.raises(sqlite3.OperationalError):
        elo_db_sync.get_db_hash(db_path)
    assert wal_path.exists(), "get_db_hash deleted -wal sidecar"
    assert wal_path.read_bytes() == wal_payload

    with pytest.raises(sqlite3.OperationalError):
        elo_db_sync.get_new_matches(db_path, 0.0)
    assert wal_path.exists(), "get_new_matches deleted -wal sidecar"
    assert wal_path.read_bytes() == wal_payload

    with patch.object(elo_db_sync, "get_all_sync_targets", return_value=[]):
        elo_db_sync.cluster_sync_status(db_path)
    assert wal_path.exists(), "cluster_sync_status deleted -wal sidecar"
    assert wal_path.read_bytes() == wal_payload


def test_get_db_hash_closes_connection_on_query_error(tmp_path: Path) -> None:
    """get_db_hash must close its SQLite connection even when match_history is missing."""
    db_path = tmp_path / "unrelated.db"
    init = sqlite3.connect(str(db_path))
    init.execute("CREATE TABLE other (id INTEGER)")
    init.commit()
    init.close()

    fake_conn = MagicMock()
    fake_cursor = MagicMock()
    fake_cursor.execute.side_effect = sqlite3.OperationalError("no such table: match_history")
    fake_conn.cursor.return_value = fake_cursor

    with (
        patch.object(elo_db_sync, "open_readonly_sqlite", return_value=fake_conn, create=True),
        patch.object(elo_db_sync.sqlite3, "connect", return_value=fake_conn),
        pytest.raises(sqlite3.OperationalError),
    ):
        elo_db_sync.get_db_hash(db_path)

    fake_conn.close.assert_called_once()


def test_cluster_sync_status_returns_fast_nodes_when_peer_stalls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cluster_sync_status must return reachable peers without crashing or blocking on a stalled peer."""
    release_slow = threading.Event()
    targets = [
        {"name": "fast-peer", "ip": "192.0.2.1", "port": 8766},
        {"name": "slow-peer", "ip": "192.0.2.2", "port": 8766},
    ]

    class _FakeResp(BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def fake_urlopen(req, timeout=None):
        if "192.0.2.1" in req.full_url:
            return _FakeResp(b'{"matches": 10, "models": 2, "db_hash": "abc"}')
        release_slow.wait(timeout=3.0)
        return _FakeResp(b'{"matches": 0, "models": 0, "db_hash": "late"}')

    real_as_completed = elo_db_sync.as_completed

    def short_as_completed(fs, timeout=None):
        return real_as_completed(fs, timeout=0.1)

    monkeypatch.setattr(elo_db_sync, "get_all_sync_targets", lambda: targets)
    monkeypatch.setattr(elo_db_sync.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(elo_db_sync, "as_completed", short_as_completed)

    start = time.monotonic()
    try:
        status = elo_db_sync.cluster_sync_status(tmp_path / "missing.db")
        elapsed = time.monotonic() - start
    finally:
        release_slow.set()

    names = [node["name"] for node in status["nodes"]]
    assert "fast-peer" in names
    assert elapsed < 0.8, f"cluster_sync_status blocked for {elapsed:.2f}s on stalled peer"


def test_cluster_sync_push_saves_timestamp_when_one_peer_stalls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cluster_sync_push must keep completed pushes and save timestamp even if one peer stalls."""
    release_slow = threading.Event()
    saved_timestamps: list[float] = []
    targets = [
        {"name": "fast-peer", "ip": "192.0.2.1", "port": 8766},
        {"name": "slow-peer", "ip": "192.0.2.2", "port": 8766},
    ]

    class _FakeResp(BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def fake_urlopen(req, timeout=None):
        if "192.0.2.1" in req.full_url:
            return _FakeResp(b'{"inserted": 1}')
        release_slow.wait(timeout=3.0)
        return _FakeResp(b'{"inserted": 0}')

    real_as_completed = elo_db_sync.as_completed

    def short_as_completed(fs, timeout=None):
        return real_as_completed(fs, timeout=0.1)

    monkeypatch.setattr(elo_db_sync, "get_all_sync_targets", lambda: targets)
    monkeypatch.setattr(elo_db_sync, "get_last_sync_timestamp", lambda: 0.0)
    monkeypatch.setattr(elo_db_sync, "get_new_matches", lambda db, ts: [{"id": "m1"}])
    monkeypatch.setattr(elo_db_sync, "save_sync_timestamp", saved_timestamps.append)
    monkeypatch.setattr(elo_db_sync.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(elo_db_sync, "as_completed", short_as_completed)

    start = time.monotonic()
    try:
        elo_db_sync.cluster_sync_push(tmp_path / "dummy.db")
        elapsed = time.monotonic() - start
    finally:
        release_slow.set()

    assert len(saved_timestamps) == 1
    assert elapsed < 0.8, f"cluster_sync_push blocked for {elapsed:.2f}s on stalled peer"
