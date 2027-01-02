"""Regression tests for read-only and WAL-sidecar safety in DB integrity checkers."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

from app.db.integrity import (
    check_and_repair_databases,
    check_database_integrity,
    get_database_stats,
)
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


def _make_hot_journal_db(path: Path) -> Path:
    """Create a valid DB left with a hot rollback -journal after an abrupt process exit."""
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, payload TEXT)")
        conn.executemany(
            "INSERT INTO items (payload) VALUES (?)",
            [(f"committed-{i}-" + "a" * 2000,) for i in range(200)],
        )

    crash_writer = (
        "import os, sqlite3, sys\n"
        "conn = sqlite3.connect(sys.argv[1], isolation_level=None)\n"
        "conn.execute('PRAGMA cache_size=5')\n"
        "conn.execute('PRAGMA cache_spill=1')\n"
        "conn.execute('BEGIN EXCLUSIVE')\n"
        "conn.executemany('UPDATE items SET payload = ? WHERE id = ?', "
        "[(f'aborted-{i}-' + 'b' * 2000, i) for i in range(1, 201)])\n"
        "os._exit(0)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", crash_writer, str(path)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    journal = Path(f"{path}-journal")
    assert journal.exists() and journal.stat().st_size > 0, "expected hot -journal file"
    return path


@pytest.mark.parametrize("mode", ["cli", "direct", "interrupt"])
def test_app_check_database_integrity_recovers_hot_journal_as_healthy(
    tmp_path: Path, mode: str
) -> None:
    """A healthy DB with a hot rollback -journal must open mode=rw so SQLite rolls back and reports ok."""
    db_path = _make_hot_journal_db(tmp_path / f"hot_journal_{mode}.db")

    if mode == "cli":
        ok, msg = check_database_integrity(db_path, timeout_seconds=10.0)
    elif mode == "direct":
        ok, msg = check_database_integrity(db_path, timeout_seconds=0)
    else:
        with patch("app.db.integrity.subprocess.run", side_effect=FileNotFoundError):
            ok, msg = check_database_integrity(db_path, timeout_seconds=10.0)

    assert ok is True, f"hot -journal DB wrongly flagged unhealthy ({mode}): {msg}"
    assert msg == "ok"
    with closing(sqlite3.connect(db_path)) as conn:
        first_payload = conn.execute("SELECT payload FROM items WHERE id = 1").fetchone()[0]
    assert first_payload.startswith("committed-0-")


def test_get_database_stats_missing_file_returns_none_without_creating_file(
    tmp_path: Path,
) -> None:
    """Missing paths must return None and must not leave a 0-byte file on disk."""
    missing = tmp_path / "missing_stats.db"

    stats = get_database_stats(missing)

    assert stats is None
    assert not missing.exists(), "get_database_stats created a phantom empty file"


def test_get_database_stats_preserves_pending_wal_beside_empty_db(tmp_path: Path) -> None:
    """A 0-byte DB beside a pending -wal sidecar must return None without deleting -wal."""
    empty_db = tmp_path / "empty_stats.db"
    empty_db.write_bytes(b"")
    wal_file = Path(f"{empty_db}-wal")
    wal_bytes = b"uncheckpointed-wal-frames"
    wal_file.write_bytes(wal_bytes)

    stats = get_database_stats(empty_db)

    assert stats is None
    assert wal_file.exists(), "get_database_stats deleted pending -wal sidecar"
    assert wal_file.read_bytes() == wal_bytes


def test_get_database_stats_accepts_str_path_and_reads_closed_wal_db(tmp_path: Path) -> None:
    """String paths (as documented in app/db/README.md) and closed WAL DBs must work."""
    db_path = _make_closed_wal_replay_db(tmp_path / "closed_wal_stats.db")

    stats = get_database_stats(str(db_path))

    assert stats is not None
    assert stats["path"] == str(db_path)
    assert stats["tables"]["games"] == 1
    assert stats["tables"]["game_moves"] == 1


@pytest.mark.parametrize("mode", ["cli", "direct", "interrupt"])
def test_app_check_database_integrity_recovers_hot_journal_beside_symlink_target(
    tmp_path: Path, mode: str
) -> None:
    """Symlink to a DB with a hot target-side -journal must recover via mode=rw."""
    target_dir = tmp_path / "target"
    link_dir = tmp_path / "link"
    target_dir.mkdir()
    link_dir.mkdir()

    real_db = _make_hot_journal_db(target_dir / f"real_{mode}.db")
    alias = link_dir / f"alias_{mode}.db"
    alias.symlink_to(real_db)

    if mode == "cli":
        ok, msg = check_database_integrity(alias, timeout_seconds=10.0)
    elif mode == "direct":
        ok, msg = check_database_integrity(alias, timeout_seconds=0)
    else:
        with patch("app.db.integrity.subprocess.run", side_effect=FileNotFoundError):
            ok, msg = check_database_integrity(alias, timeout_seconds=10.0)

    assert ok is True, f"target-side hot -journal failed via symlink ({mode}): {msg}"
    assert msg == "ok"
    with closing(sqlite3.connect(real_db)) as conn:
        first_payload = conn.execute("SELECT payload FROM items WHERE id = 1").fetchone()[0]
    assert first_payload.startswith("committed-0-")


def test_check_and_repair_databases_skips_directories_named_db(tmp_path: Path) -> None:
    """Subdirectories matching *.db must be skipped, not counted or archived as corrupted databases."""
    fake_db_dir = tmp_path / "subdir.db"
    fake_db_dir.mkdir()
    marker = fake_db_dir / "keep.txt"
    marker.write_text("do not move", encoding="utf-8")

    results = check_and_repair_databases(tmp_path, auto_repair=False, min_size_bytes=0)

    assert results["checked"] == 0
    assert results["corrupted"] == 0
    assert fake_db_dir.is_dir()
    assert marker.read_text(encoding="utf-8") == "do not move"


@pytest.mark.parametrize("bad_timeout", [float("nan"), float("inf"), float("-inf"), True, False])
def test_check_database_integrity_rejects_non_finite_or_bool_timeout(
    tmp_path: Path, bad_timeout
) -> None:
    db_path = tmp_path / "valid.db"
    with closing(sqlite3.connect(db_path)):
        pass

    with pytest.raises(ValueError, match="timeout_seconds"):
        check_database_integrity(db_path, timeout_seconds=bad_timeout)
