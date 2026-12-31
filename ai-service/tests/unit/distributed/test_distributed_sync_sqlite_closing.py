"""Regression tests for SQLite connection leaks and read-only safety in distributed sync modules.

Verifies that:
- ManifestReplicator opens local manifest DBs read-only with closing() during
  recovery checks and external/replica verification, preserving pending -wal
  sidecars beside 0-byte files and closing handles on SQL errors.
- ContentDeduplicator closes SQLite connections via closing() across read and
  write methods even when SQL queries raise.
"""

from __future__ import annotations

import asyncio
import sqlite3
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.distributed.content_deduplication import ContentDeduplicator
from app.distributed.manifest_replication import ManifestReplicator, ReplicaHost


class _TrackedConnection:
    """Proxy over a real sqlite3.Connection that tracks close() calls."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self.closed = False

    def __getattr__(self, name: str):
        return getattr(self._conn, name)

    def close(self) -> None:
        self.closed = True
        self._conn.close()


def test_manifest_replicator_preserves_empty_db_wal_and_closes_on_invalid_recovery(tmp_path: Path) -> None:
    local_db = tmp_path / "data_manifest.db"
    local_db.write_bytes(b"")
    wal_path = Path(f"{local_db}-wal")
    wal_bytes = b"pending-manifest-wal-frames"
    wal_path.write_bytes(wal_bytes)

    replicator = ManifestReplicator(
        local_manifest_path=local_db,
        replica_hosts=[],
    )

    # recover_if_needed inspects local_path before checking replicas; opening read-write
    # would delete local_db-wal.
    recovered = asyncio.run(replicator.recover_if_needed())
    assert recovered is False
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    # External backup missing synced_games table must still close its SQLite handle
    # before returning False.
    bad_ext = tmp_path / "external_bad.db"
    with sqlite3.connect(str(bad_ext)) as seed:
        seed.execute("CREATE TABLE unrelated (id INTEGER)")
        seed.commit()
    seed.close()

    replicator_ext = ManifestReplicator(
        local_manifest_path=tmp_path / "recovered_manifest.db",
        replica_hosts=[],
        external_backup_path=bad_ext,
    )

    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(real_connect(*args, **kwargs))
        opened.append(wrapped)
        return wrapped

    with patch("sqlite3.connect", side_effect=tracking_connect):
        assert asyncio.run(replicator_ext.recover_from_external_drive()) is False

    assert len(opened) == 1
    assert opened[0].closed


def test_manifest_replicator_recover_if_needed_counts_rows_with_hot_journal(tmp_path: Path) -> None:
    hot_db = tmp_path / "hot_manifest.db"
    journal_path = Path(f"{hot_db}-journal")

    with sqlite3.connect(str(hot_db)) as seed:
        seed.execute("PRAGMA journal_mode=DELETE")
        seed.execute("CREATE TABLE synced_games (game_id TEXT PRIMARY KEY)")
        seed.execute("CREATE TABLE pad (id INTEGER PRIMARY KEY, payload TEXT)")
        seed.execute("INSERT INTO synced_games VALUES ('g1')")
        seed.executemany("INSERT INTO pad VALUES (?, ?)", [(i, "a" * 2000) for i in range(100)])
        seed.commit()
    seed.close()

    helper = (
        "import os, sqlite3, sys\n"
        "conn = sqlite3.connect(sys.argv[1])\n"
        "conn.execute('PRAGMA cache_size=5')\n"
        "conn.execute('PRAGMA cache_spill=1')\n"
        "conn.execute('BEGIN EXCLUSIVE')\n"
        "conn.execute(\"INSERT INTO synced_games VALUES ('g2_uncommitted')\")\n"
        "conn.execute('UPDATE pad SET payload = ?', ('b' * 2000,))\n"
        "os._exit(0)\n"
    )
    proc = subprocess.run([sys.executable, "-c", helper, str(hot_db)], check=False)
    assert proc.returncode == 0
    assert journal_path.exists() and journal_path.stat().st_size > 0

    replicator = ManifestReplicator(
        local_manifest_path=hot_db,
        replica_hosts=[ReplicaHost(name="replica-1", ssh_host="192.0.2.20")],
    )

    recover_mock = AsyncMock(return_value=True)
    with (
        patch.object(
            replicator,
            "_get_remote_manifest_info",
            new=AsyncMock(return_value=("older-checksum", 0.0, 1)),
        ),
        patch.object(replicator, "_recover_from_host", new=recover_mock),
    ):
        recovered = asyncio.run(replicator.recover_if_needed())

    assert recovered is False
    recover_mock.assert_not_awaited()


def test_content_deduplicator_closes_connections_on_sql_errors(tmp_path: Path) -> None:
    db_path = tmp_path / "content_fingerprints.db"
    dedup = ContentDeduplicator(db_path=db_path, enable_near_duplicate=True)

    # Drop tables to force sqlite3.OperationalError on subsequent read/write calls.
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("DROP TABLE game_fingerprints")
        conn.execute("DROP TABLE duplicate_log")
        conn.commit()
    conn.close()

    real_connect = sqlite3.connect
    opened: list[_TrackedConnection] = []

    def tracking_connect(*args, **kwargs):
        wrapped = _TrackedConnection(real_connect(*args, **kwargs))
        opened.append(wrapped)
        return wrapped

    with patch("app.distributed.content_deduplication.sqlite3.connect", side_effect=tracking_connect):
        with pytest.raises(sqlite3.OperationalError):
            dedup.get_statistics()

        with pytest.raises(sqlite3.OperationalError):
            dedup.clear_old_entries(days=7)

        dedup._cache_loaded = True
        with pytest.raises(sqlite3.OperationalError):
            dedup.check_duplicate({"board_type": "hex8", "num_players": 2, "moves": []})

    assert len(opened) == 3
    assert all(c.closed for c in opened)
