"""Regression tests for pending-WAL file-loss guards in P2P WalCleanupLoop and db_helpers."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from scripts.p2p import db_helpers
from scripts.p2p.loops.maintenance_loops import WalCleanupConfig, WalCleanupLoop


def test_wal_cleanup_refuses_empty_db_with_pending_wal_and_checkpoints_real_wal(
    tmp_path: Path,
) -> None:
    loop = WalCleanupLoop(config=WalCleanupConfig(enabled=True), ai_service_root=str(tmp_path))

    # Positive control: real WAL-mode database with uncheckpointed writes checkpoints cleanly
    real_db = tmp_path / "real.db"
    conn = sqlite3.connect(str(real_db))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA wal_autocheckpoint=0")
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, payload TEXT)")
        conn.executemany(
            "INSERT INTO items VALUES (?, ?)",
            [(i, "x" * 200) for i in range(50)],
        )
        conn.commit()

        wal_path = Path(f"{real_db}-wal")
        assert wal_path.exists() and wal_path.stat().st_size > 0

        ok_res = loop._checkpoint_database(real_db)
        assert ok_res["success"] is True
        assert ok_res["error"] is None
        assert ok_res["wal_size_before"] > 0
        assert ok_res["wal_size_after"] == 0
        assert ok_res["bytes_reclaimed"] > 0
    finally:
        conn.close()

    verify_conn = sqlite3.connect(str(real_db))
    assert verify_conn.execute("SELECT COUNT(*) FROM items").fetchone()[0] == 50
    verify_conn.close()

    # Negative control: 0-byte DB beside pending -wal MUST NOT delete -wal or report success
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    pending_wal = Path(f"{empty_db}-wal")
    pending_wal.write_bytes(b"pending-unflushed-wal-bytes")

    bad_res = loop._checkpoint_database(empty_db)
    assert bad_res["success"] is False
    assert bad_res["error"]
    assert pending_wal.exists() and pending_wal.read_bytes() == b"pending-unflushed-wal-bytes"


def test_p2p_db_helpers_query_readonly_and_guard_empty_db_beside_pending_wal(
    tmp_path: Path,
) -> None:
    # Positive control: valid DB works for both p2p_db_connection (write) and p2p_db_query (read)
    valid_db = tmp_path / "valid.db"
    with db_helpers.p2p_db_connection(valid_db) as conn:
        conn.execute("CREATE TABLE peers (node_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO peers VALUES ('host-1')")
        conn.commit()

    rows = db_helpers.p2p_db_query(valid_db, "SELECT node_id FROM peers")
    assert rows == [("host-1",)]

    # Negative control: 0-byte DB beside pending -wal preserves -wal on both read and write opens
    empty_db = tmp_path / "pending.db"
    empty_db.write_bytes(b"")
    pending_wal = Path(f"{empty_db}-wal")
    pending_wal.write_bytes(b"pending-p2p-helper-wal")

    with pytest.raises(sqlite3.OperationalError):
        db_helpers.p2p_db_query(empty_db, "SELECT 1")
    assert pending_wal.exists() and pending_wal.read_bytes() == b"pending-p2p-helper-wal"

    with pytest.raises(sqlite3.OperationalError), db_helpers.p2p_db_connection(empty_db):
        pass
    assert pending_wal.exists() and pending_wal.read_bytes() == b"pending-p2p-helper-wal"
