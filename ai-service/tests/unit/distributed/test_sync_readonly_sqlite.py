"""Regression tests for read-only/closing SQLite DB scans in gossip_sync and p2p_sync_client."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.distributed import gossip_sync, p2p_sync_client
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
        monkeypatch.setattr(mod.sqlite3, "connect", _tracking_connect)
    return opened


def test_gossip_sync_scans_close_connections_on_error_and_preserve_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken_db = tmp_path / "canonical_broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    empty_db = tmp_path / "canonical_pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "canonical_pending.db-wal"
    wal.write_bytes(b"pending-gossip-wal")

    daemon = gossip_sync.GossipSyncDaemon.__new__(gossip_sync.GossipSyncDaemon)
    daemon.data_dir = tmp_path
    daemon.state = gossip_sync.GossipSyncState(node_id="host-1")

    opened = _install_tracker(monkeypatch, gossip_sync)

    daemon._load_known_games()
    games = daemon._get_games_data(["g1"])
    assert games == []

    assert wal.exists() and wal.read_bytes() == b"pending-gossip-wal"
    assert len(opened) >= 2
    leaked = [c for c in opened if not c.closed_by_caller]
    assert leaked == [], f"Leaked {len(leaked)}/{len(opened)} GossipSyncDaemon SQLite connections"


def test_p2p_sync_client_count_local_games_closes_on_error_and_preserves_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken_db = tmp_path / "broken.db"
    conn = sqlite3.connect(broken_db)
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()

    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    wal = tmp_path / "pending.db-wal"
    wal.write_bytes(b"pending-p2p-wal")

    valid_db = tmp_path / "valid.db"
    conn = sqlite3.connect(valid_db)
    conn.execute("CREATE TABLE games (game_id TEXT)")
    conn.execute("INSERT INTO games VALUES ('g1')")
    conn.commit()
    conn.close()

    syncer = p2p_sync_client.P2PFallbackSync()
    opened = _install_tracker(monkeypatch, p2p_sync_client)

    count = syncer._count_games_in_dir(tmp_path)
    assert count == 1
    assert wal.exists() and wal.read_bytes() == b"pending-p2p-wal"
    assert len(opened) >= 2
    leaked = [c for c in opened if not c.closed_by_caller]
    assert leaked == [], f"Leaked {len(leaked)}/{len(opened)} P2PSyncClient SQLite connections"
