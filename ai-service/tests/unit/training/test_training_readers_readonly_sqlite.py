"""Regression tests for read-only SQLite opens and connection closing in training readers."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from app.training import dynamic_export
from app.training.hot_data_buffer import HotDataBuffer
from app.training.streaming_pipeline import DatabasePoller


def _make_empty_db_with_wal(tmp_path: Path, name: str) -> tuple[Path, Path]:
    db_path = tmp_path / name
    db_path.write_bytes(b"")
    wal_path = db_path.with_name(db_path.name + "-wal")
    wal_path.write_bytes(b"pending-wal-data")
    return db_path, wal_path


def _make_hot_journal_db(db_path: Path) -> Path:
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute(
            "CREATE TABLE games ("
            "game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER, "
            "winner INTEGER, total_moves INTEGER, game_status TEXT, status TEXT, "
            "termination_reason TEXT, source TEXT, created_at TEXT, completed_at TEXT, "
            "move_history TEXT, excluded_from_training INTEGER, quality_score REAL)"
        )
        conn.execute("CREATE TABLE pad (id INTEGER PRIMARY KEY, payload TEXT)")
        conn.execute(
            "INSERT INTO games VALUES ("
            "'committed-1', 'square8', 2, 1, 20, 'completed', 'completed', "
            "'ring_elimination', 'selfplay', '2026-12-30T00:00:00Z', '2026-12-30T00:01:00Z', "
            "'[]', 0, 0.9)"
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
                "'uncommitted-crash', 'square8', 2, 2, 20, 'completed', 'completed', "
                "'ring_elimination', 'selfplay', '2026-12-30T00:02:00Z', '2026-12-30T00:03:00Z', "
                "'[]', 0, 0.9)\""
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


def test_dynamic_export_count_games_preserves_wal_closes_on_error_and_recovers_hot_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_db, wal_path = _make_empty_db_with_wal(tmp_path, "empty_dyn.db")
    assert dynamic_export.count_games_in_db(str(empty_db)) == 0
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
    assert dynamic_export.count_games_in_db(str(bad_db)) == 0
    assert len(opened) >= 1
    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")

    hot_db = tmp_path / "hot_dyn.db"
    _make_hot_journal_db(hot_db)
    assert dynamic_export.count_games_in_db(str(hot_db), "square8", 2) == 1


def test_hot_data_buffer_load_from_db_preserves_wal_and_closes_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    buf = HotDataBuffer(max_size=100)
    empty_db, wal_path = _make_empty_db_with_wal(tmp_path, "empty_hot.db")
    assert buf.load_from_db(empty_db, board_type="square8", num_players=2) == 0
    assert wal_path.exists()
    assert wal_path.read_bytes() == b"pending-wal-data"

    hot_db = tmp_path / "hot_buf.db"
    _make_hot_journal_db(hot_db)

    opened: list[sqlite3.Connection] = []
    real_connect = sqlite3.connect

    def _tracking_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    monkeypatch.setattr(sqlite3, "connect", _tracking_connect)
    loaded = buf.load_from_db(hot_db, board_type="square8", num_players=2)
    assert loaded >= 0
    assert len(opened) >= 1
    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")


def test_database_poller_preserves_wal_and_recovers_hot_journal(
    tmp_path: Path,
) -> None:
    empty_poll, wal_poll = _make_empty_db_with_wal(tmp_path, "empty_poll.db")
    poller = DatabasePoller(empty_poll, board_type="square8", num_players=2)
    assert poller.get_new_games() == []
    assert wal_poll.exists()
    assert wal_poll.read_bytes() == b"pending-wal-data"

    hot_poll = tmp_path / "hot_poll.db"
    _make_hot_journal_db(hot_poll)
    poller_hot = DatabasePoller(hot_poll, board_type="square8", num_players=2)
    games = poller_hot.get_new_games()
    assert [g["game_id"] for g in games] == ["committed-1"]
