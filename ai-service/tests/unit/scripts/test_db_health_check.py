"""Tests verifying scripts/db_health_check.py is report-only and preserves all DB files."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

from scripts import db_health_check


def _create_valid_db(db_path: Path, *, wal_mode: bool = False) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        if wal_mode:
            conn.execute("PRAGMA journal_mode=WAL")
        for table in db_health_check.REQUIRED_TABLES:
            if table == "games":
                conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
            else:
                conn.execute(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO games VALUES ('g-1')")
        conn.execute("INSERT INTO games VALUES ('g-2')")
        conn.commit()
        if wal_mode:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    if wal_mode:
        wal = Path(f"{db_path}-wal")
        assert not wal.exists() or wal.stat().st_size == 0
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{db_path}{suffix}")
            if sidecar.exists():
                sidecar.unlink()


def test_destructive_methods_removed_and_api_refuses_repair_or_quarantine(tmp_path: Path) -> None:
    """DBHealthChecker must not expose repair/quarantine mutators and must refuse those flags."""
    assert not hasattr(db_health_check.DBHealthChecker, "attempt_repair")
    assert not hasattr(db_health_check.DBHealthChecker, "quarantine_db")

    corrupt_db = tmp_path / "corrupt.db"
    corrupt_bytes = b"not a valid sqlite database"
    corrupt_db.write_bytes(corrupt_bytes)

    backup_path = tmp_path / "corrupt.db.bak"
    backup_bytes = b"earlier precious backup"
    backup_path.write_bytes(backup_bytes)

    checker = db_health_check.DBHealthChecker()

    with pytest.raises(ValueError, match="report-only"):
        checker.check_database(corrupt_db, repair=True)
    with pytest.raises(ValueError, match="report-only"):
        checker.check_database(corrupt_db, quarantine=True)
    with pytest.raises(ValueError, match="report-only"):
        checker.check_all_databases(tmp_path, repair=True)
    with pytest.raises(ValueError, match="report-only"):
        checker.check_all_databases(tmp_path, quarantine=True)

    assert corrupt_db.read_bytes() == corrupt_bytes
    assert backup_path.read_bytes() == backup_bytes


@pytest.mark.parametrize("flag", ["--repair", "--quarantine"])
def test_cli_refuses_repair_and_quarantine_flags_without_touching_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: str,
) -> None:
    """CLI refuses --repair and --quarantine up front with a clear message and leaves files intact."""
    corrupt_db = tmp_path / "damaged.db"
    corrupt_bytes = b"corrupted bytes"
    corrupt_db.write_bytes(corrupt_bytes)

    backup_db = tmp_path / "damaged.db.bak"
    backup_bytes = b"do not overwrite me"
    backup_db.write_bytes(backup_bytes)

    monkeypatch.setattr(sys, "argv", ["db_health_check.py", "--db", str(corrupt_db), flag])

    with pytest.raises(SystemExit) as exc_info:
        db_health_check.main()

    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert "report-only" in (captured.err + captured.out).lower()
    assert corrupt_db.exists() and corrupt_db.read_bytes() == corrupt_bytes
    assert backup_db.exists() and backup_db.read_bytes() == backup_bytes
    assert sorted(p.name for p in tmp_path.iterdir()) == ["damaged.db", "damaged.db.bak"]


def test_zero_byte_db_with_nonempty_wal_preserves_wal_and_reports_sidecar(tmp_path: Path) -> None:
    """A 0-byte .db with a non-empty -wal beside it must not be called empty or have its -wal deleted."""
    db_path = tmp_path / "active.db"
    wal_path = Path(f"{db_path}-wal")
    db_path.write_bytes(b"")
    wal_bytes = b"\x37\x7f\x06\x82" + b"\xab" * 128
    wal_path.write_bytes(wal_bytes)

    checker = db_health_check.DBHealthChecker()
    result = checker.check_database(db_path)

    assert result["exists"] is True
    assert result["healthy"] is False
    assert "-wal" in result["message"].lower()
    assert result["message"].lower() != "empty file"
    assert db_path.exists() and db_path.read_bytes() == b""
    assert wal_path.exists() and wal_path.read_bytes() == wal_bytes


def test_zero_byte_db_without_sidecars_reported_and_preserved(tmp_path: Path) -> None:
    """A 0-byte .db without sidecars is reported as empty and left in place."""
    db_path = tmp_path / "fresh.db"
    db_path.write_bytes(b"")

    checker = db_health_check.DBHealthChecker()
    result = checker.check_database(db_path)

    assert result["exists"] is True
    assert result["healthy"] is False
    assert "empty" in result["message"].lower()
    assert db_path.exists() and db_path.read_bytes() == b""
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fresh.db"]


def test_healthy_closed_wal_db_checked_readonly_without_creating_sidecars(tmp_path: Path) -> None:
    """Checking a closed WAL database reports healthy, counts games, and leaves no -wal/-shm behind."""
    db_path = tmp_path / "healthy_wal.db"
    _create_valid_db(db_path, wal_mode=True)
    # Closed cleanly, so no -wal or -shm should exist before or after check
    assert not Path(f"{db_path}-wal").exists()
    assert not Path(f"{db_path}-shm").exists()
    before_bytes = db_path.read_bytes()

    checker = db_health_check.DBHealthChecker()
    result = checker.check_database(db_path)

    assert result["healthy"] is True
    assert result["game_count"] == 2
    assert result["schema_valid"] is True
    assert db_path.read_bytes() == before_bytes
    assert not Path(f"{db_path}-wal").exists()
    assert not Path(f"{db_path}-shm").exists()


def test_corrupted_db_reported_only_and_left_untouched(tmp_path: Path) -> None:
    """Scanning a directory with healthy and corrupted DBs reports both and mutates neither."""
    good_db = tmp_path / "good.db"
    _create_valid_db(good_db, wal_mode=False)
    good_bytes = good_db.read_bytes()

    bad_db = tmp_path / "bad.db"
    bad_bytes = b"SQLite format 3\x00" + b"\xff" * 200
    bad_db.write_bytes(bad_bytes)

    checker = db_health_check.DBHealthChecker()
    results = checker.check_all_databases(tmp_path)

    assert results[str(good_db)]["healthy"] is True
    assert results[str(good_db)]["game_count"] == 2
    assert results[str(bad_db)]["healthy"] is False

    report = checker.generate_report()
    assert "UNHEALTHY DATABASES:" in report
    assert str(bad_db) in report
    assert str(good_db) in report

    assert good_db.read_bytes() == good_bytes
    assert bad_db.read_bytes() == bad_bytes
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bad.db", "good.db"]


def test_database_opened_during_the_check_is_read_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Damage or counts read while a program opens the database must not be reported."""
    db_path = tmp_path / "active.db"
    _create_valid_db(db_path, wal_mode=True)
    real_check = db_health_check.DBHealthChecker.check_integrity
    writers: list[sqlite3.Connection] = []

    def check_while_a_program_starts_writing(self, path: Path, *, in_use: bool = False) -> tuple[bool, str]:
        if not writers:
            writers.append(sqlite3.connect(str(path)))
            writers[0].execute("INSERT INTO games VALUES ('g-3')")
            writers[0].commit()
            return False, "Database error: database disk image is malformed"
        assert in_use
        return real_check(self, path, in_use=in_use)

    monkeypatch.setattr(db_health_check.DBHealthChecker, "check_integrity", check_while_a_program_starts_writing)
    try:
        result = db_health_check.DBHealthChecker().check_database(db_path)
    finally:
        writers[0].close()

    assert result["healthy"] is True, result
    assert result["game_count"] == 3


def test_unfinished_write_is_not_called_damage(tmp_path: Path) -> None:
    """A journal left by a crash needs a recovery, which this read-only check must not start."""
    source = tmp_path / "source.db"
    _create_valid_db(source)
    conn = sqlite3.connect(str(source))
    conn.execute("PRAGMA cache_size=1")
    conn.execute("PRAGMA cache_spill=1")
    conn.executemany("INSERT INTO games VALUES (?)", [(f"new-{i}" + "x" * 500,) for i in range(500)])
    crashed = tmp_path / "crashed.db"
    crashed.write_bytes(source.read_bytes())
    journal = Path(f"{crashed}-journal")
    journal.write_bytes(Path(f"{source}-journal").read_bytes())
    conn.rollback()
    conn.close()
    before = crashed.read_bytes(), journal.read_bytes()

    result = db_health_check.DBHealthChecker().check_database(crashed)

    assert result["healthy"] is False
    assert "needs recovery, not checked" in result["message"]
    assert (crashed.read_bytes(), journal.read_bytes()) == before


def test_one_unreadable_or_vanished_database_does_not_stop_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "folder.db").mkdir()
    for name in ("healthy.db", "vanishes.db"):
        _create_valid_db(tmp_path / name)
    inspect = db_health_check.DBHealthChecker._inspect

    def inspect_while_a_file_is_moved(self, db_path: Path, **kwargs):
        checked = inspect(self, db_path, **kwargs)
        if db_path.name == "vanishes.db":
            db_path.rename(tmp_path / "moved")
        return checked

    monkeypatch.setattr(db_health_check.DBHealthChecker, "_inspect", inspect_while_a_file_is_moved)

    results = db_health_check.DBHealthChecker().check_all_databases(tmp_path)

    messages = {Path(path).name: result["message"] for path, result in results.items()}
    assert messages["folder.db"].startswith("Error: ")
    assert messages["vanishes.db"] == "Gone during the check"
    assert messages["healthy.db"].startswith("Healthy (")
    assert [Path(path).name for path, result in results.items() if result["healthy"]] == ["healthy.db"]


def test_get_db_size_errors_are_caught_and_report_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Errors or vanished files inside get_db_size() get a message instead of stopping the scan."""
    for name in ("a_vanishes.db", "b_denied.db", "c_healthy.db"):
        _create_valid_db(tmp_path / name)

    real_get_db_size = db_health_check.DBHealthChecker.get_db_size

    def flaky_get_db_size(self, db_path: Path) -> int:
        if db_path.name == "a_vanishes.db":
            raise FileNotFoundError(str(db_path))
        if db_path.name == "b_denied.db":
            raise PermissionError("permission denied")
        return real_get_db_size(self, db_path)

    monkeypatch.setattr(db_health_check.DBHealthChecker, "get_db_size", flaky_get_db_size)

    checker = db_health_check.DBHealthChecker()
    results = checker.check_all_databases(tmp_path)

    messages = {Path(path).name: result["message"] for path, result in results.items()}
    assert messages["a_vanishes.db"] == "Gone during the check"
    assert "permission denied" in messages["b_denied.db"]
    assert messages["c_healthy.db"].startswith("Healthy (")
    assert [Path(path).name for path, result in results.items() if result["healthy"]] == ["c_healthy.db"]


def test_vanishing_folder_during_scan_gets_message_and_report_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A subdirectory vanishing mid-scan is reported and does not abort checking later folders."""
    import shutil

    sub_a = tmp_path / "a_first"
    sub_vanish = tmp_path / "b_vanish"
    sub_z = tmp_path / "c_last"
    for folder in (sub_a, sub_vanish, sub_z):
        folder.mkdir()

    _create_valid_db(sub_a / "first.db")
    _create_valid_db(sub_vanish / "gone.db")
    _create_valid_db(sub_z / "last.db")

    real_check = db_health_check.DBHealthChecker.check_database

    def check_and_remove_next_folder(self, db_path: Path, **kwargs):
        result = real_check(self, db_path, **kwargs)
        if db_path.name == "first.db" and sub_vanish.exists():
            shutil.rmtree(sub_vanish)
        return result

    monkeypatch.setattr(db_health_check.DBHealthChecker, "check_database", check_and_remove_next_folder)

    checker = db_health_check.DBHealthChecker()
    results = checker.check_all_databases(tmp_path)

    healthy_names = sorted(Path(path).name for path, result in results.items() if result["healthy"])
    assert healthy_names == ["first.db", "last.db"]
    assert any("b_vanish" in msg for msg in checker.scan_errors)
    report = checker.generate_report()
    assert "SCAN WARNINGS:" in report
    assert "b_vanish" in report

