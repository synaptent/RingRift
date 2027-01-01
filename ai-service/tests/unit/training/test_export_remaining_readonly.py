"""Regression tests for open_readonly_sqlite in training_exclusions and replay_export."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.db.move_data_validator import MoveDataValidationError, MoveDataValidator
from app.models import BoardType
from app.training import replay_export, training_exclusions


def _make_closed_wal_games_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "CREATE TABLE games ("
            "game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER, "
            "source TEXT, metadata_json TEXT, excluded_from_training INTEGER)"
        )
        conn.execute(
            "INSERT INTO games VALUES ('human-1', 'square8', 2, 'human_vs_ai', '{}', 1)"
        )
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    for suffix in ("-wal", "-shm"):
        sidecar = db_path.with_name(db_path.name + suffix)
        if sidecar.exists():
            sidecar.unlink()


def _make_orphan_games_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "CREATE TABLE games ("
            "game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER, "
            "total_moves INTEGER, source TEXT, metadata_json TEXT, "
            "excluded_from_training INTEGER)"
        )
        conn.execute(
            "CREATE TABLE game_moves ("
            "game_id TEXT, move_number INTEGER, move_json TEXT)"
        )
        conn.execute(
            "INSERT INTO games VALUES ('orphan-1', 'square8', 2, 10, 'selfplay', '{}', 0)"
        )
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    for suffix in ("-wal", "-shm"):
        sidecar = db_path.with_name(db_path.name + suffix)
        if sidecar.exists():
            sidecar.unlink()


def test_reserved_in_sources_reads_closed_wal_db(tmp_path: Path) -> None:
    wal_db = tmp_path / "closed_wal.db"
    _make_closed_wal_games_db(wal_db)

    reserved = training_exclusions.reserved_in_sources([wal_db])
    assert reserved == {"human-1"}


def test_replay_export_orphan_lookup_opens_source_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orphan_db = tmp_path / "orphans.db"
    _make_orphan_games_db(orphan_db)

    real_get_orphans = MoveDataValidator.get_games_without_moves
    checked_readonly: list[bool] = []

    def _check_readonly(conn: sqlite3.Connection, min_moves: int = 1):
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("CREATE TABLE should_not_write (x INT)")
        checked_readonly.append(True)
        return real_get_orphans(conn, min_moves)

    monkeypatch.setattr(MoveDataValidator, "get_games_without_moves", staticmethod(_check_readonly))

    with pytest.raises(MoveDataValidationError) as exc:
        replay_export.export_replay_dataset_multi(
            [str(orphan_db)],
            BoardType.SQUARE8,
            2,
            str(tmp_path / "out.npz"),
            fail_on_orphans=True,
            register_with_manifest=False,
            readers={str(orphan_db): MagicMock()},
        )

    assert checked_readonly == [True]
    assert exc.value.game_ids == ["orphan-1"]
