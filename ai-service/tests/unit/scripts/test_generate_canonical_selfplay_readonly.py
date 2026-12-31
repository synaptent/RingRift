"""Read-only SQLite and WAL-sidecar safety tests for generate_canonical_selfplay."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from scripts.generate_canonical_selfplay import _count_games_in_db_ro, collect_db_stats


def _create_minimal_replay_db(db_path: Path, *, wal_mode: bool = False) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        if wal_mode:
            conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                game_status TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE game_moves (
                game_id TEXT,
                move_number INTEGER,
                move_type TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO games (game_id, game_status) VALUES (?, ?)",
            ("g1", "completed"),
        )
        conn.execute(
            "INSERT INTO game_moves (game_id, move_number, move_type) VALUES (?, ?, ?)",
            ("g1", 0, "place_ring"),
        )
        conn.execute(
            "INSERT INTO game_moves (game_id, move_number, move_type) VALUES (?, ?, ?)",
            ("g1", 1, "swap_sides"),
        )
        conn.commit()
        if wal_mode:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    if wal_mode:
        for suffix in ("-wal", "-shm"):
            sidecar = db_path.with_name(db_path.name + suffix)
            if sidecar.exists():
                sidecar.unlink()


def test_count_games_in_db_ro_preserves_wal_beside_empty_db(tmp_path: Path) -> None:
    db_path = tmp_path / "canonical.db"
    wal_path = tmp_path / "canonical.db-wal"
    db_path.write_bytes(b"")
    wal_bytes = b"pending-wal-frames"
    wal_path.write_bytes(wal_bytes)

    assert _count_games_in_db_ro(db_path) is None
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes


def test_collect_db_stats_preserves_wal_beside_empty_db(tmp_path: Path) -> None:
    db_path = tmp_path / "canonical.db"
    wal_path = tmp_path / "canonical.db-wal"
    db_path.write_bytes(b"")
    wal_bytes = b"pending-wal-frames"
    wal_path.write_bytes(wal_bytes)

    stats = collect_db_stats(db_path)
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes
    assert stats["error"] == "failed_to_open_db"


def test_count_games_and_collect_stats_handle_closed_wal_and_hash_path(tmp_path: Path) -> None:
    subdir = tmp_path / "run#1"
    subdir.mkdir()
    db_path = subdir / "canonical.db"
    _create_minimal_replay_db(db_path, wal_mode=True)
    # Cleanly closed WAL database has no -wal or -shm sidecars on disk.
    assert not (subdir / "canonical.db-wal").exists()
    assert not (subdir / "canonical.db-shm").exists()

    assert _count_games_in_db_ro(db_path) == 1
    stats = collect_db_stats(db_path)
    assert stats == {
        "games_total": 1,
        "games_completed": 1,
        "moves_total": 2,
        "swap_sides": {"moves": 1, "games": 1},
    }


def test_collect_db_stats_reads_readonly_database_without_write_permission(tmp_path: Path) -> None:
    readonly_dir = tmp_path / "ro_dir"
    readonly_dir.mkdir()
    db_path = readonly_dir / "canonical.db"
    _create_minimal_replay_db(db_path, wal_mode=False)

    os.chmod(db_path, 0o444)
    os.chmod(readonly_dir, 0o555)
    try:
        assert _count_games_in_db_ro(db_path) == 1
        stats = collect_db_stats(db_path)
        assert stats["games_total"] == 1
        assert stats["games_completed"] == 1
        assert stats["moves_total"] == 2
        assert stats["swap_sides"] == {"moves": 1, "games": 1}
    finally:
        os.chmod(readonly_dir, 0o755)
        os.chmod(db_path, 0o644)
