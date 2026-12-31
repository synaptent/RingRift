"""Regression tests for read-only SQLite and YAML safety in app.training.elo_reconciliation."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from app.training.elo_reconciliation import EloReconciler


def _make_hot_journal_ratings_db(db_path: Path) -> Path:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute(
            "CREATE TABLE elo_ratings ("
            "participant_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER, rating REAL)"
        )
        conn.execute("CREATE TABLE pad (id INTEGER PRIMARY KEY, payload TEXT)")
        conn.execute("INSERT INTO elo_ratings VALUES ('committed', 'hex8', 2, 1600.0)")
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
                "conn.execute(\"INSERT INTO elo_ratings VALUES ('uncommitted', 'hex8', 2, 1900.0)\")\n"
                "conn.execute('UPDATE pad SET payload = ?', ('b' * 2000,))\n"
                "os._exit(0)\n"
            ),
        ],
        check=True,
    )
    journal_path = db_path.with_name(db_path.name + "-journal")
    assert journal_path.exists() and journal_path.stat().st_size > 0
    return journal_path


def test_get_ratings_preserves_pending_wal_beside_empty_db(tmp_path: Path) -> None:
    """_get_ratings must never delete a pending -wal sidecar next to an empty DB."""
    db_path = tmp_path / "empty_elo.db"
    wal_path = tmp_path / "empty_elo.db-wal"
    wal_payload = b"pending-wal-frame-bytes" * 4
    db_path.write_bytes(b"")
    wal_path.write_bytes(wal_payload)

    reconciler = EloReconciler(local_db_path=db_path)
    with pytest.raises(sqlite3.OperationalError):
        reconciler._get_ratings(db_path)

    assert wal_path.exists(), "_get_ratings deleted -wal sidecar"
    assert wal_path.read_bytes() == wal_payload


def test_get_ratings_recovers_delete_mode_hot_journal(tmp_path: Path) -> None:
    """_get_ratings must still recover a crashed DELETE-mode DB with a hot -journal."""
    db_path = tmp_path / "hot_elo.db"
    _make_hot_journal_ratings_db(db_path)

    reconciler = EloReconciler(local_db_path=db_path)
    ratings = reconciler._get_ratings(db_path, board_type="hex8", num_players=2)
    assert ratings == {"committed": 1600.0}


def test_load_p2p_hosts_raises_naming_file_on_damaged_yaml(tmp_path: Path) -> None:
    """_load_p2p_hosts must raise ValueError naming the file on bad YAML, bad UTF-8, or non-dict."""
    bad_yaml = tmp_path / "distributed_hosts.yaml"
    reconciler = EloReconciler(local_db_path=tmp_path / "elo.db", remote_hosts_config=bad_yaml)

    bad_yaml.write_text("hosts: [unterminated\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"distributed_hosts\.yaml"):
        reconciler._load_p2p_hosts()

    bad_yaml.write_bytes(b"\xff\xfe\x00not-utf8")
    with pytest.raises(ValueError, match=r"distributed_hosts\.yaml"):
        reconciler._load_p2p_hosts()

    bad_yaml.write_text("- not-a-mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"distributed_hosts\.yaml"):
        reconciler._load_p2p_hosts()

    bad_yaml.write_text("hosts:\n  - not-a-mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"distributed_hosts\.yaml"):
        reconciler._load_p2p_hosts()
