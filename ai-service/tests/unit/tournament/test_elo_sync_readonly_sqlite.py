"""Regression tests for read-only/closing SQLite source opens in EloSyncManager."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app.tournament.elo_sync_manager import EloSyncManager


def test_elo_sync_manager_reads_preserve_pending_wal_beside_empty_db(tmp_path: Path) -> None:
    empty_local = tmp_path / "empty_local.db"
    empty_local.write_bytes(b"")
    local_wal = tmp_path / "empty_local.db-wal"
    local_wal.write_bytes(b"pending-local-elo-wal")

    mgr = EloSyncManager(db_path=empty_local)
    mgr._update_local_stats()
    assert local_wal.exists() and local_wal.read_bytes() == b"pending-local-elo-wal"

    with pytest.raises(sqlite3.OperationalError):
        mgr._copy_database(tmp_path / "snapshot.db")
    assert local_wal.exists() and local_wal.read_bytes() == b"pending-local-elo-wal"

    empty_remote = tmp_path / "empty_remote.db"
    empty_remote.write_bytes(b"")
    remote_wal = tmp_path / "empty_remote.db-wal"
    remote_wal.write_bytes(b"pending-remote-elo-wal")

    with pytest.raises(sqlite3.OperationalError):
        mgr._merge_databases_sync(empty_remote)
    assert remote_wal.exists() and remote_wal.read_bytes() == b"pending-remote-elo-wal"
