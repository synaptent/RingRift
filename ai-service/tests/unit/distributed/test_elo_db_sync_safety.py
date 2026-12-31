"""Regression tests for read-only SQLite and stalled-peer timeouts in scripts/elo_db_sync.py."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
import threading
import time
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from scripts import elo_db_sync


def _make_hot_journal_elo_db(db_path: Path) -> Path:
    """Create a DELETE-mode Elo DB with a genuine hot -journal left by a crash."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute(
            "CREATE TABLE match_history ("
            "id TEXT PRIMARY KEY, participant_ids TEXT, winner_id TEXT, "
            "board_type TEXT, num_players INTEGER, timestamp REAL, "
            "game_length INTEGER, duration_sec REAL, tournament_id TEXT, "
            "harness_type TEXT, metadata TEXT)"
        )
        conn.execute(
            "CREATE TABLE elo_ratings (participant_id TEXT PRIMARY KEY, rating REAL)"
        )
        conn.execute("CREATE TABLE pad (id INTEGER PRIMARY KEY, payload TEXT)")
        conn.execute(
            "INSERT INTO match_history VALUES ("
            "'m-committed', '[\"p1\", \"p2\"]', 'p1', 'square8', 2, 100.0, "
            "20, 1.5, 't1', 'gumbel', '{}')"
        )
        conn.execute("INSERT INTO elo_ratings VALUES ('p1', 1520.0), ('p2', 1480.0)")
        conn.executemany(
            "INSERT INTO pad VALUES (?, ?)", [(i, "a" * 2000) for i in range(100)]
        )
        conn.commit()
    finally:
        conn.close()

    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os, sqlite3\n"
                f"conn = sqlite3.connect({str(db_path)!r})\n"
                "conn.execute('PRAGMA cache_size=5')\n"
                "conn.execute('PRAGMA cache_spill=1')\n"
                "conn.execute('BEGIN EXCLUSIVE')\n"
                "conn.execute("
                "\"INSERT INTO match_history VALUES ("
                "'m-uncommitted', '[\\\"p1\\\", \\\"p2\\\"]', 'p2', 'square8', 2, 200.0, "
                "10, 1.0, 't1', 'gumbel', '{}')\""
                ")\n"
                "conn.execute('UPDATE pad SET payload = ?', ('b' * 2000,))\n"
                "os._exit(0)\n"
            ),
        ],
        check=True,
    )
    journal_path = db_path.with_name(db_path.name + "-journal")
    assert journal_path.exists() and journal_path.stat().st_size > 0
    return journal_path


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


def test_readonly_queries_recover_delete_mode_hot_journal(tmp_path: Path) -> None:
    """A DELETE-mode Elo DB with a hot -journal left by a crash must still be readable."""
    hash_db = tmp_path / "hot_hash.db"
    _make_hot_journal_elo_db(hash_db)
    digest = elo_db_sync.get_db_hash(hash_db)
    assert len(digest) == 32

    matches_db = tmp_path / "hot_matches.db"
    _make_hot_journal_elo_db(matches_db)
    matches = elo_db_sync.get_new_matches(matches_db, 0.0)
    assert [m["game_id"] for m in matches] == ["m-committed"]

    status_db = tmp_path / "hot_status.db"
    _make_hot_journal_elo_db(status_db)
    with patch.object(elo_db_sync, "get_all_sync_targets", return_value=[]):
        status = elo_db_sync.cluster_sync_status(status_db)
    assert status["local"]["matches"] == 1
    assert status["local"]["models"] == 2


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


def test_cluster_sync_status_reports_stalled_peer_unreachable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Timed-out peers must appear as reachable=False instead of being omitted from status counts."""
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

    by_name = {node["name"]: node for node in status["nodes"]}
    assert by_name["fast-peer"]["reachable"] is True
    assert by_name["slow-peer"]["reachable"] is False
    assert elapsed < 0.8, f"cluster_sync_status blocked for {elapsed:.2f}s on stalled peer"

    elo_db_sync.print_cluster_status(status)
    out = capsys.readouterr().out
    assert "Reachable nodes: 1/2" in out


def test_cluster_sync_push_names_stalled_peer_and_saves_timestamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """cluster_sync_push must name timed-out peers and still save timestamp for completed pushes."""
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

    out = capsys.readouterr().out
    assert "slow-peer: timed out" in out
    assert "Synced to 1/2 nodes" in out
    assert len(saved_timestamps) == 1
    assert elapsed < 0.8, f"cluster_sync_push blocked for {elapsed:.2f}s on stalled peer"


def test_cluster_sync_catches_distinct_py310_futures_timeout_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """On Python 3.10 concurrent.futures.TimeoutError is distinct from built-in TimeoutError."""

    class _Py310FuturesTimeoutError(Exception):
        pass

    targets = [
        {"name": "fast-peer", "ip": "192.0.2.1", "port": 8766},
        {"name": "slow-peer", "ip": "192.0.2.2", "port": 8766},
    ]

    class _FakeResp(BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr(elo_db_sync, "FuturesTimeoutError", _Py310FuturesTimeoutError)
    monkeypatch.setattr(elo_db_sync, "get_all_sync_targets", lambda: targets)
    monkeypatch.setattr(
        elo_db_sync.urllib.request,
        "urlopen",
        lambda req, timeout=None: _FakeResp(b'{"matches": 1, "models": 1, "db_hash": "h", "inserted": 1}'),
    )

    def fake_as_completed(fs, timeout=None):
        iterator = iter(fs)
        first = next(iterator)
        first.result()
        yield first
        raise _Py310FuturesTimeoutError("1 (of 2) futures unfinished")

    monkeypatch.setattr(elo_db_sync, "as_completed", fake_as_completed)

    status = elo_db_sync.cluster_sync_status(tmp_path / "missing.db")
    by_name = {node["name"]: node for node in status["nodes"]}
    assert by_name["fast-peer"]["reachable"] is True
    assert by_name["slow-peer"]["reachable"] is False

    saved: list[float] = []
    monkeypatch.setattr(elo_db_sync, "get_last_sync_timestamp", lambda: 0.0)
    monkeypatch.setattr(elo_db_sync, "get_new_matches", lambda db, ts: [{"id": "m1"}])
    monkeypatch.setattr(elo_db_sync, "save_sync_timestamp", saved.append)

    elo_db_sync.cluster_sync_push(tmp_path / "dummy.db")
    out = capsys.readouterr().out
    assert "slow-peer: timed out" in out
    assert len(saved) == 1
