"""Regression tests for read-only SQLite handling in training utility scripts."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from scripts import (
    build_canonical_training_pool_db as pool,
    train_all_nnue_models as train_all,
)


def _make_empty_db_with_wal(tmp_path: Path, name: str) -> tuple[Path, Path]:
    db_path = tmp_path / name
    db_path.write_bytes(b"")
    wal_path = db_path.with_name(db_path.name + "-wal")
    wal_path.write_bytes(b"pending-wal-data")
    return db_path, wal_path


def _make_closed_wal_games_db(db_path: Path) -> None:
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "CREATE TABLE games ("
            "game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER, "
            "game_status TEXT, source TEXT, metadata_json TEXT, "
            "excluded_from_training INTEGER)"
        )
        conn.execute(
            "INSERT INTO games VALUES ("
            "'g1', 'square8', 2, 'completed', 'selfplay', '{}', 0)"
        )
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    for suffix in ("-wal", "-shm"):
        sidecar = db_path.with_name(db_path.name + suffix)
        if sidecar.exists():
            sidecar.unlink()


def _make_hot_journal_games_db(db_path: Path) -> Path:
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute(
            "CREATE TABLE games ("
            "game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER, "
            "game_status TEXT, source TEXT, metadata_json TEXT, "
            "excluded_from_training INTEGER)"
        )
        conn.execute("CREATE TABLE pad (id INTEGER PRIMARY KEY, payload TEXT)")
        conn.execute(
            "INSERT INTO games VALUES ("
            "'committed-1', 'square8', 2, 'completed', 'selfplay', '{}', 0)"
        )
        conn.executemany("INSERT INTO pad VALUES (?, ?)", [(i, "a" * 2000) for i in range(100)])
        conn.commit()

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
                "conn.execute("
                "\"INSERT INTO games VALUES ("
                "'uncommitted-crash', 'square8', 2, 'completed', 'selfplay', '{}', 0)\""
                ")\n"
                "conn.execute('UPDATE pad SET payload = ?', ('b' * 2000,))\n"
                "os._exit(0)\n"
            ),
        ],
        check=True,
    )
    journal_path = db_path.with_name(db_path.name + "-journal")
    assert journal_path.exists() and journal_path.stat().st_size > 0
    return journal_path


def test_train_all_get_game_counts_preserves_wal_and_closes_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_db, wal_path = _make_empty_db_with_wal(tmp_path, "empty.db")
    assert train_all.get_game_counts([str(empty_db)]) == {}
    assert wal_path.exists()
    assert wal_path.read_bytes() == b"pending-wal-data"

    bad_db = tmp_path / "no_games.db"
    with closing(sqlite3.connect(str(bad_db))) as conn:
        conn.execute("CREATE TABLE other (id INTEGER PRIMARY KEY)")
        conn.commit()

    opened: list[sqlite3.Connection] = []
    real_connect = sqlite3.connect

    def _tracking_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    monkeypatch.setattr(sqlite3, "connect", _tracking_connect)
    assert train_all.get_game_counts([str(bad_db)]) == {}
    assert len(opened) >= 1
    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")


def test_train_all_get_game_counts_recovers_delete_mode_hot_journal(tmp_path: Path) -> None:
    hot_db = tmp_path / "hot.db"
    _make_hot_journal_games_db(hot_db)

    assert train_all.get_game_counts([str(hot_db)]) == {("square8", 2): 1}


def test_pool_connect_readonly_preserves_wal_reads_closed_wal_and_recovers_hot_journal(
    tmp_path: Path,
) -> None:
    empty_db, wal_path = _make_empty_db_with_wal(tmp_path, "empty_pool.db")
    with pytest.raises(sqlite3.OperationalError):
        pool._connect_sqlite(empty_db, readonly=True)
    assert wal_path.exists()
    assert wal_path.read_bytes() == b"pending-wal-data"

    closed_wal = tmp_path / "closed_wal.db"
    _make_closed_wal_games_db(closed_wal)
    listed = pool._list_games(
        closed_wal, board_type="square8", num_players=2, require_completed=True
    )
    assert list(listed.keys()) == ["g1"]

    hot_db = tmp_path / "hot_pool.db"
    _make_hot_journal_games_db(hot_db)
    listed_hot = pool._list_games(
        hot_db, board_type="square8", num_players=2, require_completed=True
    )
    assert list(listed_hot.keys()) == ["committed-1"]
