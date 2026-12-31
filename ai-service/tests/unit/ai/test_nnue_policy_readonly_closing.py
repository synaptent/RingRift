"""Regression tests for read-only SQLite opens and connection closing in nnue_policy."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from app.ai import nnue_policy
from app.ai.nnue_policy import NNUEPolicyDataset, NNUEPolicyDatasetConfig, _process_game_batch


def _make_empty_db_with_wal(tmp_path: Path, name: str) -> tuple[Path, Path]:
    db_path = tmp_path / name
    db_path.write_bytes(b"")
    wal_path = db_path.with_name(db_path.name + "-wal")
    wal_path.write_bytes(b"pending-wal-data")
    return db_path, wal_path


def _make_empty_schema_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE unrelated (id INTEGER PRIMARY KEY)")
        conn.commit()
    finally:
        conn.close()


def _uninit_dataset() -> NNUEPolicyDataset:
    ds = object.__new__(NNUEPolicyDataset)
    ds.config = NNUEPolicyDatasetConfig(allow_unchecked_games=True, min_game_length=1)
    ds.max_samples = None
    ds.num_workers = 2
    ds.board_size = 8
    ds.samples = []
    ds.unreadable_games = {}
    return ds


def test_nnue_policy_extractors_preserve_wal_beside_empty_db(tmp_path: Path) -> None:
    ds = _uninit_dataset()
    config_dict = {
        "board_type": ds.config.board_type.value,
        "num_players": ds.config.num_players,
        "min_game_length": 1,
        "allow_unchecked_games": True,
    }

    for name, fn in (
        ("single.db", lambda p: ds._extract_from_db(str(p))),
        ("parallel.db", lambda p: ds._extract_from_db_parallel(str(p))),
        ("worker.db", lambda p: _process_game_batch(str(p), ["g1"], config_dict, 8)),
    ):
        db_path, wal_path = _make_empty_db_with_wal(tmp_path, name)
        with pytest.raises(sqlite3.OperationalError):
            fn(db_path)
        assert wal_path.exists(), f"{name}: -wal sidecar was deleted"
        assert wal_path.read_bytes() == b"pending-wal-data"


def test_nnue_policy_extractors_close_connection_on_query_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "no_games_table.db"
    _make_empty_schema_db(db_path)

    opened: list[sqlite3.Connection] = []
    real_connect = sqlite3.connect

    def _tracking_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    monkeypatch.setattr(sqlite3, "connect", _tracking_connect)

    ds = _uninit_dataset()
    config_dict = {
        "board_type": ds.config.board_type.value,
        "num_players": ds.config.num_players,
        "min_game_length": 1,
        "allow_unchecked_games": True,
    }

    with pytest.raises(sqlite3.OperationalError):
        ds._extract_from_db(str(db_path))
    with pytest.raises(sqlite3.OperationalError):
        ds._extract_from_db_parallel(str(db_path))
    with pytest.raises(sqlite3.OperationalError):
        _process_game_batch(str(db_path), ["g1"], config_dict, 8)

    assert len(opened) >= 3
    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")
    assert nnue_policy is not None


def _make_hot_journal_policy_db(db_path: Path) -> Path:
    """Create a DELETE-mode DB left with a real hot rollback -journal after a crash."""
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute(
            "CREATE TABLE games ("
            "game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER, "
            "winner INTEGER, total_moves INTEGER, game_status TEXT, "
            "source TEXT, metadata_json TEXT, excluded_from_training INTEGER)"
        )
        conn.execute(
            "CREATE TABLE game_initial_state ("
            "game_id TEXT PRIMARY KEY, initial_state_json TEXT, compressed INTEGER DEFAULT 0)"
        )
        conn.execute(
            "CREATE TABLE game_moves ("
            "game_id TEXT, move_number INTEGER, phase TEXT, move_type TEXT, move_json TEXT)"
        )
        conn.execute("CREATE TABLE pad (id INTEGER PRIMARY KEY, payload TEXT)")
        conn.execute(
            "INSERT INTO games VALUES ("
            "'committed-1', 'square8', 2, 1, 10, 'completed', 'selfplay', '{}', 0)"
        )
        conn.executemany(
            "INSERT INTO pad VALUES (?, ?)", [(i, "a" * 2000) for i in range(100)]
        )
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
                "'uncommitted-crash', 'square8', 2, 2, 10, 'completed', 'selfplay', '{}', 0)\""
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


def test_nnue_policy_extractors_recover_delete_mode_hot_journal(tmp_path: Path) -> None:
    ds = _uninit_dataset()
    config_dict = {
        "board_type": ds.config.board_type.value,
        "num_players": ds.config.num_players,
        "min_game_length": 1,
        "allow_unchecked_games": True,
        "sample_every_n_moves": 1,
    }

    single_db = tmp_path / "hot_single.db"
    _make_hot_journal_policy_db(single_db)
    # Recovers hot journal cleanly instead of failing with SQLITE_READONLY_ROLLBACK.
    assert ds._extract_from_db(str(single_db)) == []
    with closing(sqlite3.connect(str(single_db))) as conn:
        ids = [row[0] for row in conn.execute("SELECT game_id FROM games")]
    assert ids == ["committed-1"]

    worker_db = tmp_path / "hot_worker.db"
    _make_hot_journal_policy_db(worker_db)
    samples, _unreadable = _process_game_batch(str(worker_db), ["committed-1"], config_dict, 8)
    assert samples == []
    with closing(sqlite3.connect(str(worker_db))) as conn:
        ids = [row[0] for row in conn.execute("SELECT game_id FROM games")]
    assert ids == ["committed-1"]

    parallel_db = tmp_path / "hot_parallel.db"
    _make_hot_journal_policy_db(parallel_db)
    ds_parallel = _uninit_dataset()
    ds_parallel.num_workers = 1
    assert ds_parallel._extract_from_db_parallel(str(parallel_db)) == []
    with closing(sqlite3.connect(str(parallel_db))) as conn:
        ids = [row[0] for row in conn.execute("SELECT game_id FROM games")]
    assert ids == ["committed-1"]
