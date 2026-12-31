"""Regression tests for read-only and WAL-sidecar safety in DB integrity checkers."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

from app.db.integrity import check_database_integrity
from scripts import check_database_integrity as script_checker


def _make_closed_wal_replay_db(path: Path) -> Path:
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(
            """
            CREATE TABLE games(game_id TEXT);
            CREATE TABLE game_moves(game_id TEXT, move_number INTEGER, move_type TEXT, move_json TEXT);
            INSERT INTO games VALUES ('g1');
            INSERT INTO game_moves VALUES ('g1', 0, 'place_ring', '{"to":{"x":1,"y":2}}');
            """
        )
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    for suffix in ("-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)
    return path


@pytest.mark.parametrize("mode", ["cli", "direct", "interrupt"])
def test_app_check_database_integrity_missing_file_fails_without_creating_file(
    tmp_path: Path, mode: str
) -> None:
    """Checking a nonexistent path must report unhealthy and never create an empty file."""
    missing = tmp_path / f"missing_{mode}.db"

    if mode == "cli":
        ok, msg = check_database_integrity(missing, timeout_seconds=10.0)
    elif mode == "direct":
        ok, msg = check_database_integrity(missing, timeout_seconds=0)
    else:
        with patch("app.db.integrity.subprocess.run", side_effect=FileNotFoundError):
            ok, msg = check_database_integrity(missing, timeout_seconds=10.0)

    assert ok is False, f"expected failure for missing DB, got ok=True ({msg})"
    assert not missing.exists(), "check_database_integrity created a phantom empty file"


@pytest.mark.parametrize("mode", ["cli", "direct", "interrupt"])
def test_app_check_database_integrity_preserves_pending_wal_beside_empty_db(
    tmp_path: Path, mode: str
) -> None:
    """A 0-byte main DB beside a pending -wal file must fail closed without deleting -wal."""
    empty_db = tmp_path / f"empty_{mode}.db"
    empty_db.write_bytes(b"")
    wal_file = Path(f"{empty_db}-wal")
    wal_bytes = b"uncheckpointed-wal-frames"
    wal_file.write_bytes(wal_bytes)

    if mode == "cli":
        ok, _msg = check_database_integrity(empty_db, timeout_seconds=10.0)
    elif mode == "direct":
        ok, _msg = check_database_integrity(empty_db, timeout_seconds=0)
    else:
        with patch("app.db.integrity.subprocess.run", side_effect=FileNotFoundError):
            ok, _msg = check_database_integrity(empty_db, timeout_seconds=10.0)

    assert ok is False
    assert wal_file.exists(), "check_database_integrity deleted pending -wal sidecar"
    assert wal_file.read_bytes() == wal_bytes


def test_app_check_database_integrity_handles_closed_wal_db_without_sidecars(
    tmp_path: Path,
) -> None:
    """A cleanly checkpointed WAL DB with no -wal/-shm sidecars must pass integrity checks."""
    db_path = _make_closed_wal_replay_db(tmp_path / "closed_wal.db")

    ok, msg = check_database_integrity(db_path, timeout_seconds=10.0)

    assert ok is True, f"closed WAL DB failed integrity check: {msg}"
    assert msg == "ok"


def test_script_check_database_integrity_preserves_pending_wal_beside_empty_db(
    tmp_path: Path,
) -> None:
    """CLI move-integrity check must refuse a 0-byte DB without deleting its pending -wal."""
    empty_db = tmp_path / "empty.db"
    empty_db.write_bytes(b"")
    wal_file = Path(f"{empty_db}-wal")
    wal_bytes = b"pending-script-wal"
    wal_file.write_bytes(wal_bytes)

    report = script_checker.check_database_integrity(str(empty_db))

    assert not report.is_clean
    assert report.issues[0].issue_type == "check_failed"
    assert wal_file.exists(), "check_database_integrity.py deleted pending -wal sidecar"
    assert wal_file.read_bytes() == wal_bytes


def test_script_check_database_integrity_reads_closed_wal_db_without_sidecars(
    tmp_path: Path,
) -> None:
    """CLI move-integrity check must read a checkpointed WAL DB with no -wal/-shm sidecars."""
    db_path = _make_closed_wal_replay_db(tmp_path / "closed_wal_cli.db")

    report = script_checker.check_database_integrity(str(db_path))

    assert report.is_clean is True, f"unexpected issues: {report.issues}"
    assert report.total_games == 1
    assert report.total_moves == 1
