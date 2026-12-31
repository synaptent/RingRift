"""Read-only SQLite, WAL-sidecar, and connection-cleanup tests for scripts/auto_promote.py."""

from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from scripts import auto_promote


def _create_elo_db(db_path: Path, *, wal_mode: bool = False) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        if wal_mode:
            conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """
            CREATE TABLE elo_ratings (
                participant_id TEXT,
                rating REAL,
                games_played INTEGER
            )
            """
        )
        conn.execute(
            "INSERT INTO elo_ratings VALUES (?, ?, ?)",
            ("candidate_strong", 2100.0, 200),
        )
        conn.execute(
            "INSERT INTO elo_ratings VALUES (?, ?, ?)",
            ("baseline_random", 2200.0, 200),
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


def test_get_production_candidates_preserves_wal_beside_empty_db(tmp_path: Path) -> None:
    """Querying an empty Elo DB beside a -wal file must not delete the -wal sidecar."""
    db_path = tmp_path / "unified_elo.db"
    wal_path = tmp_path / "unified_elo.db-wal"
    db_path.write_bytes(b"")
    wal_bytes = b"pending-elo-wal-frames"
    wal_path.write_bytes(wal_bytes)

    with pytest.raises(sqlite3.OperationalError):
        auto_promote.get_production_candidates(db_path)

    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes


def test_get_production_candidates_closes_connection_on_query_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """SQLite connection must be closed even when the SELECT raises OperationalError."""
    db_path = tmp_path / "unified_elo.db"
    db_path.write_bytes(b"placeholder")

    fake_conn = MagicMock()
    fake_conn.execute.side_effect = sqlite3.OperationalError("no such table: elo_ratings")
    monkeypatch.setattr(auto_promote, "open_readonly_sqlite", lambda _p: fake_conn, raising=False)
    monkeypatch.setattr(auto_promote.sqlite3, "connect", lambda *_a, **_kw: fake_conn)

    with pytest.raises(sqlite3.OperationalError):
        auto_promote.get_production_candidates(db_path)

    fake_conn.close.assert_called_once()


def test_main_closest_candidates_preserves_wal_beside_empty_db(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The closest-candidates fallback in main() must not delete a -wal beside an empty DB."""
    db_path = tmp_path / "unified_elo.db"
    wal_path = tmp_path / "unified_elo.db-wal"
    db_path.write_bytes(b"")
    wal_bytes = b"pending-elo-wal-frames"
    wal_path.write_bytes(wal_bytes)

    monkeypatch.setattr(auto_promote, "get_production_candidates", lambda _p: [])
    monkeypatch.setattr(sys, "argv", ["auto_promote.py", "--dry-run", "--db", str(db_path)])

    auto_promote.main()

    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes


def test_get_production_candidates_reads_closed_wal_and_readonly_dir(tmp_path: Path) -> None:
    """Positive control: reads closed WAL and read-only DELETE-mode Elo databases."""
    wal_db = tmp_path / "wal_elo.db"
    _create_elo_db(wal_db, wal_mode=True)
    candidates = auto_promote.get_production_candidates(wal_db)
    assert candidates == [{"model_id": "candidate_strong", "rating": 2100.0, "games": 200}]

    ro_dir = tmp_path / "ro"
    ro_dir.mkdir()
    ro_db = ro_dir / "ro_elo.db"
    _create_elo_db(ro_db, wal_mode=False)
    os.chmod(ro_db, 0o444)
    os.chmod(ro_dir, 0o555)
    try:
        ro_candidates = auto_promote.get_production_candidates(ro_db)
        assert ro_candidates == [{"model_id": "candidate_strong", "rating": 2100.0, "games": 200}]
    finally:
        os.chmod(ro_dir, 0o755)
        os.chmod(ro_db, 0o644)
