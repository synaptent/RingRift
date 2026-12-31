"""Regression tests for read-only SQLite handling and connection closing in nnue_dataset."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app.training import nnue_dataset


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
