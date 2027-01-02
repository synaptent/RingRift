"""Regression tests for cyclic symlinks, symlinked sidecars, and quarantine scope in scripts/db_health_check.py."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

from scripts import db_health_check


def _create_valid_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        for table in db_health_check.REQUIRED_TABLES:
            if table == "games":
                conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
            else:
                conn.execute(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO games VALUES ('g-1')")
        conn.commit()
    finally:
        conn.close()


def test_cyclic_symlink_does_not_abort_check_all_databases(tmp_path: Path) -> None:
    """A cyclic .db symlink must be reported as an error without stopping the rest of the scan."""
    loop_a = tmp_path / "a_loop.db"
    loop_b = tmp_path / "b_loop.db"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)

    healthy = tmp_path / "c_healthy.db"
    _create_valid_db(healthy)

    checker = db_health_check.DBHealthChecker()
    results = checker.check_all_databases(tmp_path)

    assert str(healthy) in results
    assert results[str(healthy)]["healthy"] is True
    assert str(loop_a) in results
    assert results[str(loop_a)]["healthy"] is False
    assert results[str(loop_a)]["message"].startswith("Error: ")


def test_symlink_zero_byte_db_detects_target_wal_sidecar(tmp_path: Path) -> None:
    """A symlink to a 0-byte DB with a non-empty -wal beside the target must report the -wal sidecar."""
    target = tmp_path / "real_target.db"
    target_wal = Path(f"{target}-wal")
    target.write_bytes(b"")
    target_wal.write_bytes(b"\x37\x7f\x06\x82" + b"\xab" * 64)

    alias = tmp_path / "canonical_alias.db"
    alias.symlink_to(target)

    checker = db_health_check.DBHealthChecker()
    result = checker.check_database(alias)

    assert result["exists"] is True
    assert result["healthy"] is False
    assert "-wal" in result["message"].lower()
    assert "empty file" not in result["message"].lower()


def test_symlink_unfinished_journal_reports_needs_recovery(tmp_path: Path) -> None:
    """A symlink to a DB with a hot rollback -journal beside the target must report unfinished write."""
    source = tmp_path / "source.db"
    _create_valid_db(source)
    conn = sqlite3.connect(str(source))
    conn.execute("PRAGMA cache_size=1")
    conn.execute("PRAGMA cache_spill=1")
    conn.executemany("INSERT INTO games VALUES (?)", [(f"new-{i}" + "x" * 500,) for i in range(500)])
    crashed = tmp_path / "crashed_target.db"
    crashed.write_bytes(source.read_bytes())
    journal = Path(f"{crashed}-journal")
    journal.write_bytes(Path(f"{source}-journal").read_bytes())
    conn.rollback()
    conn.close()

    alias = tmp_path / "alias_crashed.db"
    alias.symlink_to(crashed)

    result = db_health_check.DBHealthChecker().check_database(alias)

    assert result["healthy"] is False
    assert "needs recovery, not checked" in result["message"]


def test_quarantine_filter_scopes_to_data_dir_relative_path(tmp_path: Path) -> None:
    """A parent directory above data_dir containing 'quarantine' must not hide DBs inside data_dir."""
    data_dir = tmp_path / "quarantine_test_parent" / "games"
    data_dir.mkdir(parents=True)
    healthy = data_dir / "good.db"
    _create_valid_db(healthy)

    # Negative control: a quarantine subdir INSIDE data_dir is still skipped.
    q_dir = data_dir / "quarantine"
    q_dir.mkdir()
    skipped = q_dir / "ignored.db"
    _create_valid_db(skipped)

    checker = db_health_check.DBHealthChecker()
    results = checker.check_all_databases(data_dir)

    assert str(healthy) in results
    assert results[str(healthy)]["healthy"] is True
    assert str(skipped) not in results


def test_cli_json_stdout_is_valid_json_without_log_pollution(tmp_path: Path) -> None:
    """Running scripts/db_health_check.py --data-dir ... --json must emit pure JSON on stdout."""
    data_dir = tmp_path / "quarantine_host" / "games"
    data_dir.mkdir(parents=True)
    good = data_dir / "ok.db"
    _create_valid_db(good)
    loop = data_dir / "loop.db"
    loop.symlink_to(loop)

    proc = subprocess.run(
        [sys.executable, "scripts/db_health_check.py", "--data-dir", str(data_dir), "--json"],
        cwd=str(db_health_check.AI_SERVICE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc.stdout)
    assert parsed[str(good)]["healthy"] is True
    assert parsed[str(loop)]["healthy"] is False
    assert parsed[str(loop)]["message"].startswith("Error: ")
