"""Regression tests for read-only SQLite opens and WAL preservation in extract/fixtures/ensemble scripts."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from scripts import ensemble_models, extract_hex_late_game, generate_territory_fixtures


def _make_empty_db_with_wal(path: Path) -> tuple[Path, Path, bytes]:
    path.write_bytes(b"")
    wal = Path(f"{path}-wal")
    payload = b"UNCOMMITTED-WAL-DATA-PRESERVE" * 8
    wal.write_bytes(payload)
    return path, wal, payload


def test_extract_hex_late_game_preserves_wal_and_extracts_valid_positions(tmp_path: Path) -> None:
    empty_db, wal_path, wal_bytes = _make_empty_db_with_wal(tmp_path / "empty_hex.db")
    assert extract_hex_late_game.get_late_game_positions(empty_db, min_move_number=10) == []
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    # Positive control: valid DB extracts exact late-game positions
    valid_db = tmp_path / "valid_hex.db"
    with sqlite3.connect(valid_db) as conn:
        conn.execute(
            "CREATE TABLE games (game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER, winner INTEGER, total_moves INTEGER)"
        )
        conn.execute(
            "CREATE TABLE game_moves (game_id TEXT, move_number INTEGER, player INTEGER, move_type TEXT)"
        )
        conn.execute("INSERT INTO games VALUES ('g-1', 'hex8', 2, 1, 15)")
        conn.execute("INSERT INTO game_moves VALUES ('g-1', 5, 1, 'place_ring')")
        conn.execute("INSERT INTO game_moves VALUES ('g-1', 12, 2, 'move_stack')")
        conn.commit()

    positions = extract_hex_late_game.get_late_game_positions(valid_db, min_move_number=10)
    assert len(positions) == 1
    assert positions[0]["game_id"] == "g-1"
    assert positions[0]["move_number"] == 12
    assert positions[0]["move_type"] == "move_stack"


def test_generate_territory_fixtures_preserves_wal_and_reads_valid_moves(tmp_path: Path) -> None:
    empty_db, wal_path, wal_bytes = _make_empty_db_with_wal(tmp_path / "empty_terr.db")

    assert generate_territory_fixtures.get_territory_moves(empty_db) == []
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    with pytest.raises(sqlite3.OperationalError):
        generate_territory_fixtures.get_game_board_type(empty_db, "g-1")
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    # Positive control: valid DB returns exact territory move and board type
    valid_db = tmp_path / "valid_terr.db"
    with sqlite3.connect(valid_db) as conn:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, board_type TEXT)")
        conn.execute(
            "CREATE TABLE game_moves (game_id TEXT, move_number INTEGER, move_type TEXT, move_json TEXT)"
        )
        conn.execute("INSERT INTO games VALUES ('g-1', 'hex8')")
        conn.execute(
            "INSERT INTO game_moves VALUES ('g-1', 7, 'process_territory_region', '{\"type\":\"process_territory_region\"}')"
        )
        conn.commit()

    moves = generate_territory_fixtures.get_territory_moves(valid_db)
    assert moves == [("g-1", 7, "process_territory_region", '{"type":"process_territory_region"}')]
    assert generate_territory_fixtures.get_game_board_type(valid_db, "g-1") == "hex8"


def test_ensemble_models_preserves_wal_and_returns_top_models(tmp_path: Path) -> None:
    empty_db, wal_path, wal_bytes = _make_empty_db_with_wal(tmp_path / "empty_ens.db")

    with pytest.raises(sqlite3.OperationalError):
        ensemble_models.get_top_models_from_db(str(empty_db), "hex8", 2)
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    # Positive control: valid DB returns existing top models sorted by Elo descending
    m1 = tmp_path / "m1.pt"
    m2 = tmp_path / "m2.pt"
    m1.write_bytes(b"weights-1")
    m2.write_bytes(b"weights-2")

    valid_db = tmp_path / "valid_ens.db"
    with sqlite3.connect(valid_db) as conn:
        conn.execute(
            "CREATE TABLE training_history (board_type TEXT, num_players INTEGER, model_path TEXT, elo REAL)"
        )
        conn.execute("INSERT INTO training_history VALUES ('hex8', 2, ?, 1520.0)", (str(m1),))
        conn.execute("INSERT INTO training_history VALUES ('hex8', 2, ?, 1680.0)", (str(m2),))
        conn.commit()

    top = ensemble_models.get_top_models_from_db(str(valid_db), "hex8", 2, top_n=5)
    assert top == [(str(m2), 1680.0), (str(m1), 1520.0)]
