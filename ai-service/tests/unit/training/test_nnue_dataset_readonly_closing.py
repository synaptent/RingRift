"""Regression tests for read-only SQLite handling and connection closing in nnue_dataset."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from app.training import nnue_dataset
from app.utils.sqlite_utils import open_readonly_sqlite


def _make_empty_db_with_wal(tmp_path: Path, name: str) -> tuple[Path, Path]:
    db_path = tmp_path / name
    db_path.write_bytes(b"")
    wal_path = db_path.with_name(db_path.name + "-wal")
    wal_path.write_bytes(b"pending-wal-data")
    return db_path, wal_path


def _make_minimal_nnue_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "CREATE TABLE games ("
            "game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER, "
            "winner INTEGER, total_moves INTEGER, game_status TEXT, "
            "schema_version INTEGER, source TEXT, metadata_json TEXT, "
            "excluded_from_training INTEGER)"
        )
        conn.execute(
            "CREATE TABLE game_state_snapshots ("
            "game_id TEXT, move_number INTEGER, state_json TEXT)"
        )
        conn.execute(
            "CREATE TABLE game_moves ("
            "game_id TEXT, move_number INTEGER, move_json TEXT)"
        )
        conn.execute(
            "INSERT INTO games VALUES ("
            "'g1', 'square8', 2, 1, 12, 'completed', 5, 'selfplay', '{}', 0)"
        )
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    for suffix in ("-wal", "-shm"):
        sidecar = db_path.with_name(db_path.name + suffix)
        if sidecar.exists():
            sidecar.unlink()


def test_validate_database_for_nnue_preserves_wal_beside_empty_db(tmp_path: Path) -> None:
    db_path, wal_path = _make_empty_db_with_wal(tmp_path, "empty_validate.db")

    is_valid, _stats = nnue_dataset.validate_database_integrity(str(db_path))

    assert is_valid is False
    assert wal_path.exists()
    assert wal_path.read_bytes() == b"pending-wal-data"


def test_list_and_count_preserve_wal_beside_empty_db(tmp_path: Path) -> None:
    db_path, wal_path = _make_empty_db_with_wal(tmp_path, "empty_list.db")
    cfg = nnue_dataset.NNUEDatasetConfig()

    games = nnue_dataset.list_training_games([str(db_path)], cfg)
    counts = nnue_dataset.count_available_samples([str(db_path)], cfg)

    assert games == []
    assert counts["total"] == 0
    assert wal_path.exists()
    assert wal_path.read_bytes() == b"pending-wal-data"


def test_validate_and_dataset_extractors_close_sqlite_connections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "closed_wal.db"
    _make_minimal_nnue_db(db_path)

    opened: list[sqlite3.Connection] = []
    real_connect = sqlite3.connect

    def _tracking_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    monkeypatch.setattr(sqlite3, "connect", _tracking_connect)

    is_valid, stats = nnue_dataset.validate_database_integrity(str(db_path))
    assert is_valid is True
    assert stats["total_games"] == 1

    cfg = nnue_dataset.NNUEDatasetConfig(
        allow_unchecked_games=True, min_game_length=1, require_canonical_schema=False
    )
    ds = nnue_dataset.NNUESQLiteDataset([str(db_path)], cfg)
    assert ds is not None

    assert len(opened) >= 2
    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")


def test_list_training_games_reads_legacy_schema_without_alter_table(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "CREATE TABLE games ("
            "game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER, "
            "winner INTEGER, total_moves INTEGER, game_status TEXT, "
            "schema_version INTEGER, source TEXT, metadata_json TEXT)"
        )
        conn.execute(
            "INSERT INTO games VALUES ("
            "'legacy-1', 'square8', 2, 1, 12, 'completed', 5, 'selfplay', '{}')"
        )
        conn.commit()
    finally:
        conn.close()

    cfg = nnue_dataset.NNUEDatasetConfig(
        allow_unchecked_games=True, min_game_length=1, require_canonical_schema=False
    )
    assert nnue_dataset.list_training_games([str(db_path)], cfg) == ["legacy-1"]

    check = sqlite3.connect(str(db_path))
    try:
        cols = {row[1] for row in check.execute("PRAGMA table_info(games)")}
    finally:
        check.close()
    assert "excluded_from_training" not in cols


def _make_hot_journal_nnue_db(db_path: Path) -> Path:
    """Create a DELETE-mode NNUE DB left with a real hot rollback -journal after a crash."""
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute(
            "CREATE TABLE games ("
            "game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER, "
            "winner INTEGER, total_moves INTEGER, game_status TEXT, "
            "schema_version INTEGER, source TEXT, metadata_json TEXT, "
            "excluded_from_training INTEGER)"
        )
        conn.execute(
            "CREATE TABLE game_state_snapshots ("
            "game_id TEXT, move_number INTEGER, state_json TEXT, compressed INTEGER DEFAULT 0)"
        )
        conn.execute(
            "CREATE TABLE game_moves ("
            "game_id TEXT, move_number INTEGER, move_json TEXT)"
        )
        conn.execute("CREATE TABLE pad (id INTEGER PRIMARY KEY, payload TEXT)")
        conn.execute(
            "INSERT INTO games VALUES ("
            "'committed-1', 'square8', 2, 1, 12, 'completed', 5, 'selfplay', '{}', 0)"
        )
        conn.execute(
            "INSERT INTO game_moves VALUES ('committed-1', 0, '{}')"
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
                "'uncommitted-crash', 'square8', 2, 2, 12, 'completed', 5, 'selfplay', '{}', 0)\""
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


def test_open_readonly_sqlite_recovers_hot_journal_only_when_requested(tmp_path: Path) -> None:
    db_path = tmp_path / "hot_helper.db"
    journal_path = _make_hot_journal_nnue_db(db_path)

    # Default stays strictly read-only and leaves the hot journal intact.
    with pytest.raises(sqlite3.OperationalError):
        open_readonly_sqlite(db_path)
    assert journal_path.exists() and journal_path.stat().st_size > 0

    # Opt-in hot-journal recovery rolls back uncommitted crash state and stays query_only.
    with closing(open_readonly_sqlite(db_path, recover_hot_journal=True)) as conn:
        ids = [row[0] for row in conn.execute("SELECT game_id FROM games ORDER BY game_id")]
        assert ids == ["committed-1"]
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM games")

    # Empty DB beside -wal is still rejected even when recover_hot_journal=True.
    empty_db, wal_path = _make_empty_db_with_wal(tmp_path, "empty_recover.db")
    with pytest.raises(sqlite3.OperationalError):
        open_readonly_sqlite(empty_db, recover_hot_journal=True)
    assert wal_path.exists()
    assert wal_path.read_bytes() == b"pending-wal-data"


def test_nnue_dataset_recovers_and_reads_delete_mode_hot_journal(tmp_path: Path) -> None:
    cfg = nnue_dataset.NNUEDatasetConfig(
        allow_unchecked_games=True, min_game_length=1, require_canonical_schema=False
    )

    validate_db = tmp_path / "hot_validate.db"
    _make_hot_journal_nnue_db(validate_db)
    is_valid, stats = nnue_dataset.validate_database_integrity(str(validate_db))
    assert is_valid is True
    assert stats["total_games"] == 1
    assert stats["completed_games"] == 1

    list_db = tmp_path / "hot_list.db"
    _make_hot_journal_nnue_db(list_db)
    assert nnue_dataset.list_training_games([str(list_db)], cfg) == ["committed-1"]

    count_db = tmp_path / "hot_count.db"
    _make_hot_journal_nnue_db(count_db)
    counts = nnue_dataset.count_available_samples([str(count_db)], cfg)
    assert counts[str(count_db)] == 12
    assert counts["total"] == 12

    stream_db = tmp_path / "hot_stream.db"
    _make_hot_journal_nnue_db(stream_db)
    stream_ds = nnue_dataset.NNUEStreamingDataset([str(stream_db)], cfg)
    assert [g[0] for g in stream_ds._games[str(stream_db)]] == ["committed-1"]
