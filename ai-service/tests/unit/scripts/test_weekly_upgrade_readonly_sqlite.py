"""Regression tests for read-only SQLite opens and WAL safety in weekly_gauntlet and upgrade_phase_annotations."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from scripts import upgrade_phase_annotations, weekly_gauntlet


def _create_empty_db_with_wal(tmp_path: Path, name: str) -> tuple[Path, Path, bytes]:
    db_path = tmp_path / name
    db_path.write_bytes(b"")
    wal_path = Path(f"{db_path}-wal")
    wal_bytes = b"uncheckpointed-wal-payload-do-not-clobber"
    wal_path.write_bytes(wal_bytes)
    return db_path, wal_path, wal_bytes


def test_weekly_gauntlet_readonly_sqlite_preserves_wal_and_reads_elo(tmp_path: Path) -> None:
    empty_db, wal_path, wal_bytes = _create_empty_db_with_wal(tmp_path, "empty_elo.db")
    with pytest.raises(sqlite3.OperationalError):
        weekly_gauntlet.get_elo_data(empty_db)
    assert wal_path.read_bytes() == wal_bytes
    with pytest.raises(sqlite3.OperationalError):
        weekly_gauntlet.get_elo_history(empty_db, days=7)
    assert wal_path.read_bytes() == wal_bytes

    good_db = tmp_path / "elo.db"
    now = time.time()
    old_ts = now - 10 * 86400
    with sqlite3.connect(good_db) as conn:
        conn.execute(
            """
            CREATE TABLE elo_ratings (
                participant_id TEXT,
                board_type TEXT,
                num_players INTEGER,
                rating REAL,
                games_played INTEGER,
                last_update REAL
            )
            """
        )
        conn.executemany(
            "INSERT INTO elo_ratings VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("canonical_hex8_2p", "hex8", 2, 1812.5, 42, now),
                ("canonical_hex8_2p_prev", "hex8", 2, 1740.0, 20, old_ts),
                ("other_model", "hex8", 2, 2200.0, 100, now),
            ],
        )
    good_db.chmod(0o444)
    try:
        current = weekly_gauntlet.get_elo_data(good_db)
        history = weekly_gauntlet.get_elo_history(good_db, days=7)
    finally:
        good_db.chmod(0o644)

    assert current == {"hex8_2p": {"rating": 1812.5, "games": 62}}
    assert history == {"hex8_2p": {"rating": 1740.0, "games": 20}}


def test_upgrade_phase_annotations_readonly_dry_run_and_wal_guard(tmp_path: Path) -> None:
    missing_db = tmp_path / "missing_upgrade.db"
    with pytest.raises(sqlite3.OperationalError):
        upgrade_phase_annotations.run_upgrade(missing_db, dry_run=True)
    assert not missing_db.exists()

    empty_db, wal_path, wal_bytes = _create_empty_db_with_wal(tmp_path, "empty_upgrade.db")
    with pytest.raises(sqlite3.OperationalError):
        upgrade_phase_annotations.run_upgrade(empty_db, dry_run=True)
    assert wal_path.read_bytes() == wal_bytes

    with pytest.raises(sqlite3.OperationalError):
        upgrade_phase_annotations.run_upgrade(empty_db, dry_run=False)
    assert wal_path.read_bytes() == wal_bytes

    good_db = tmp_path / "upgrade_ok.db"
    with sqlite3.connect(good_db) as conn:
        conn.execute(
            """
            CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                parity_status TEXT,
                created_at TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO games VALUES (?, ?, ?)",
            ("clean-game-1", "passed", "2026-12-31T00:00:00Z"),
        )
    good_db.chmod(0o444)
    try:
        summary = upgrade_phase_annotations.run_upgrade(good_db, dry_run=True)
    finally:
        good_db.chmod(0o644)

    assert summary.total_games == 0
    assert summary.failed == 0
