"""Regression tests for SQLite URI encoding and read-only source copying in Elo tools."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

from app.training import elo_merge, elo_rebuild


def _make_elo_db(path: Path, *, wal: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    try:
        if wal:
            conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "CREATE TABLE match_history ("
            "game_id TEXT PRIMARY KEY, participant_a TEXT, participant_b TEXT, "
            "winner TEXT, board_type TEXT, num_players INTEGER, timestamp REAL)"
        )
        conn.execute(
            "CREATE TABLE elo_ratings ("
            "participant_id TEXT, board_type TEXT, num_players INTEGER, "
            "rating REAL, games_played INTEGER, wins INTEGER, losses INTEGER, "
            "draws INTEGER, last_update REAL, "
            "PRIMARY KEY (participant_id, board_type, num_players))"
        )
        conn.execute(
            "INSERT INTO match_history VALUES ('g1', 'm1', 'm2', 'm1', 'hex8', 2, 1000.0)"
        )
        conn.execute(
            "INSERT INTO elo_ratings VALUES ('m1', 'hex8', 2, 1516.0, 1, 1, 0, 0, 1000.0)"
        )
        conn.execute(
            "INSERT INTO elo_ratings VALUES ('m2', 'hex8', 2, 1484.0, 1, 0, 1, 0, 1000.0)"
        )
        conn.commit()
        if wal:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    if wal:
        for suffix in ("-wal", "-shm"):
            sidecar = path.with_name(path.name + suffix)
            if sidecar.exists():
                sidecar.unlink()


def test_copy_database_handles_special_uri_chars_and_readonly_source(tmp_path: Path) -> None:
    src = tmp_path / "run#1?test%20" / "source.db"
    dst = tmp_path / "copy.db"
    _make_elo_db(src, wal=False)
    os.chmod(src, 0o444)
    try:
        elo_rebuild.copy_database(src, dst)
    finally:
        os.chmod(src, 0o644)

    conn = sqlite3.connect(str(dst))
    try:
        rows = conn.execute("SELECT game_id FROM match_history").fetchall()
    finally:
        conn.close()
    assert rows == [("g1",)]


def test_copy_database_reads_closed_wal_db_with_special_uri_chars(tmp_path: Path) -> None:
    src = tmp_path / "wal#1" / "closed_wal.db"
    dst = tmp_path / "copy_wal.db"
    _make_elo_db(src, wal=True)

    elo_rebuild.copy_database(src, dst)

    conn = sqlite3.connect(str(dst))
    try:
        rows = conn.execute("SELECT game_id FROM match_history").fetchall()
    finally:
        conn.close()
    assert rows == [("g1",)]


def test_copy_database_reads_readonly_source_without_special_chars(tmp_path: Path) -> None:
    src = tmp_path / "readonly.db"
    dst = tmp_path / "copy_ro.db"
    _make_elo_db(src, wal=False)
    os.chmod(src, 0o444)
    try:
        elo_rebuild.copy_database(src, dst)
    finally:
        os.chmod(src, 0o644)

    conn = sqlite3.connect(str(dst))
    try:
        rows = conn.execute("SELECT game_id FROM match_history").fetchall()
    finally:
        conn.close()
    assert rows == [("g1",)]


def test_copy_database_recovers_delete_mode_hot_journal(tmp_path: Path) -> None:
    src = tmp_path / "crash#1" / "hot_journal.db"
    _make_elo_db(src, wal=False)

    # Seed enough pages so an abrupt crash mid-UPDATE leaves a real hot -journal.
    conn = sqlite3.connect(str(src))
    try:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.executemany(
            "INSERT INTO match_history VALUES (?, 'm1', 'm2', 'm1', 'hex8', 2, 1001.0)",
            [(f"committed-{i:04d}-" + "a" * 2000,) for i in range(100)],
        )
        conn.commit()
    finally:
        conn.close()

    crash_writer = (
        "import os, sqlite3, sys\n"
        "conn = sqlite3.connect(sys.argv[1], isolation_level=None)\n"
        "conn.execute('PRAGMA cache_size=5')\n"
        "conn.execute('PRAGMA cache_spill=1')\n"
        "conn.execute('BEGIN EXCLUSIVE')\n"
        "conn.execute(\"UPDATE match_history SET winner = 'uncommitted' WHERE game_id LIKE 'committed-%'\")\n"
        "os._exit(0)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", crash_writer, str(src)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    journal = src.with_name(src.name + "-journal")
    assert journal.exists() and journal.stat().st_size > 0

    dst = tmp_path / "recovered_copy.db"
    elo_rebuild.copy_database(src, dst)

    out = sqlite3.connect(str(dst))
    try:
        winners = {row[0] for row in out.execute("SELECT DISTINCT winner FROM match_history")}
    finally:
        out.close()
    assert winners == {"m1"}


def test_take_in_database_handles_special_uri_chars_in_received_path(tmp_path: Path) -> None:
    received = tmp_path / "recv#1?foo" / "received.db"
    target = tmp_path / "local.db"
    _make_elo_db(received, wal=False)

    result = elo_merge.take_in_database(target, received)
    assert result["added"] == 1
    assert target.exists()
