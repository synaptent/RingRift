"""Regression tests for symlinked DB sidecar handling in app/utils/sqlite_utils.py."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

from app.utils.sqlite_utils import (
    has_nonempty_sqlite_journal,
    has_sqlite_sidecar,
    open_readonly_sqlite,
    sqlite_effective_mtime,
    write_sqlite_snapshot_file,
)


def _create_small_db(db_path: Path) -> None:
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO games VALUES ('g1')")
        conn.commit()


def test_open_readonly_sqlite_refuses_symlink_to_empty_db_beside_target_wal(tmp_path: Path) -> None:
    """A symlink to a 0-byte DB beside a target -wal must refuse even with allow_empty=True and preserve -wal."""
    target = tmp_path / "real_target.db"
    target.touch()
    wal = target.with_name(target.name + "-wal")
    wal.write_bytes(b"pending wal frames")

    alias = tmp_path / "canonical_alias.db"
    alias.symlink_to(target)

    assert has_sqlite_sidecar(alias) is True
    with (
        patch("app.utils.sqlite_utils.sqlite3.connect") as mock_connect,
        pytest.raises(sqlite3.OperationalError, match=r"real_target\.db-wal"),
    ):
        open_readonly_sqlite(alias, allow_empty=True)

    mock_connect.assert_not_called()
    assert wal.exists() and wal.read_bytes() == b"pending wal frames"


def test_open_readonly_sqlite_recovers_hot_journal_through_symlink(tmp_path: Path) -> None:
    """recover_hot_journal=True must detect a hot -journal beside the symlink target and roll it back."""
    source = tmp_path / "source.db"
    _create_small_db(source)
    conn = sqlite3.connect(str(source))
    conn.execute("PRAGMA cache_size=1")
    conn.execute("PRAGMA cache_spill=1")
    conn.executemany("INSERT INTO games VALUES (?)", [(f"k-{i}" + "x" * 500,) for i in range(500)])

    crashed = tmp_path / "crashed_target.db"
    crashed.write_bytes(source.read_bytes())
    journal = crashed.with_name(crashed.name + "-journal")
    journal.write_bytes(source.with_name(source.name + "-journal").read_bytes())
    conn.rollback()
    conn.close()

    alias = tmp_path / "alias_crashed.db"
    alias.symlink_to(crashed)

    with closing(open_readonly_sqlite(alias, recover_hot_journal=True)) as ro_conn:
        assert ro_conn.execute("SELECT COUNT(*) FROM games").fetchone() == (1,)


def test_journal_detection_mtime_and_snapshot_space_include_symlink_target_wal(tmp_path: Path) -> None:
    """has_nonempty_sqlite_journal, sqlite_effective_mtime, and write_sqlite_snapshot_file must see target -wal."""
    target = tmp_path / "wal_target.db"
    _create_small_db(target)
    wal = target.with_name(target.name + "-wal")
    wal.write_bytes(b"\x00" * 4096)

    old_mtime = target.stat().st_mtime - 100.0
    new_mtime = target.stat().st_mtime + 200.0
    os.utime(target, (old_mtime, old_mtime))
    os.utime(wal, (new_mtime, new_mtime))

    alias = tmp_path / "alias_wal.db"
    alias.symlink_to(target)

    assert has_nonempty_sqlite_journal(alias) is True
    assert sqlite_effective_mtime(alias) == pytest.approx(new_mtime, abs=1.0)

    # Space check must include target.db-wal bytes (4096) in required_bytes.
    dst = tmp_path / "out.db"
    db_size = target.stat().st_size
    fake_usage = type("Usage", (), {"total": db_size + 1000, "used": 0, "free": db_size + 1000})()
    with (
        patch("app.utils.sqlite_utils.shutil.disk_usage", return_value=fake_usage),
        pytest.raises(OSError, match="Insufficient space"),
    ):
        write_sqlite_snapshot_file(alias, dst, free_space_margin_bytes=0)
