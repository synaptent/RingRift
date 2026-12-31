"""Regression tests for read-only SQLite opens and WAL preservation in fuzz parity and weak-model pruning scripts."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from scripts import fuzz_parity_matrix, prune_weak_models


def _make_empty_db_with_wal(path: Path) -> tuple[Path, Path, bytes]:
    path.write_bytes(b"")
    wal = Path(f"{path}-wal")
    payload = b"UNCOMMITTED-WAL-DATA-PRESERVE" * 8
    wal.write_bytes(payload)
    return path, wal, payload


def test_fuzz_parity_matrix_preserves_wal_and_handles_hash_path(tmp_path: Path) -> None:
    empty_db, wal_path, wal_bytes = _make_empty_db_with_wal(tmp_path / "empty_fuzz.db")

    with pytest.raises(sqlite3.OperationalError):
        fuzz_parity_matrix._game_rows(empty_db)
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    with pytest.raises(sqlite3.OperationalError):
        fuzz_parity_matrix.compute_coverage(empty_db)
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    # Positive control: path containing '#' returns exact rows and coverage counts
    tricky_dir = tmp_path / "cell#1"
    tricky_dir.mkdir()
    valid_db = tricky_dir / "fuzz.db"
    with sqlite3.connect(valid_db) as conn:
        conn.execute(
            "CREATE TABLE games (game_id TEXT PRIMARY KEY, total_moves INTEGER, game_status TEXT, termination_reason TEXT)"
        )
        conn.execute(
            "CREATE TABLE game_moves (game_id TEXT, player INTEGER, move_type TEXT, turn_number INTEGER, move_number INTEGER)"
        )
        conn.execute("INSERT INTO games VALUES ('g-1', 2, 'completed', 'status:completed:territory')")
        conn.execute("INSERT INTO game_moves VALUES ('g-1', 1, 'overtaking_capture', 1, 0)")
        conn.execute("INSERT INTO game_moves VALUES ('g-1', 1, 'continue_capture_segment', 1, 1)")
        conn.commit()

    assert fuzz_parity_matrix._game_rows(valid_db) == [("g-1", 2)]
    cov = fuzz_parity_matrix.compute_coverage(valid_db)
    assert cov["chain_capture"]["chains"] == 1
    assert cov["chain_capture"]["chains_len_ge2"] == 1
    assert cov["endings_by_victory_type"] == {"territory": 1}


def test_prune_weak_models_preserves_wal_and_loads_valid_ratings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_db, wal_path, wal_bytes = _make_empty_db_with_wal(tmp_path / "empty_elo.db")
    monkeypatch.setattr(prune_weak_models, "ELO_DB", empty_db)

    with pytest.raises(sqlite3.OperationalError):
        prune_weak_models.load_elo_ratings()
    assert wal_path.exists()
    assert wal_path.read_bytes() == wal_bytes

    # Positive control: valid Elo DB loads exact MAX(rating) and SUM(games_played)
    valid_db = tmp_path / "valid_elo.db"
    with sqlite3.connect(valid_db) as conn:
        conn.execute(
            "CREATE TABLE elo_ratings (participant_id TEXT, rating REAL, games_played INTEGER)"
        )
        conn.execute("INSERT INTO elo_ratings VALUES ('model_a', 1100.0, 20)")
        conn.execute("INSERT INTO elo_ratings VALUES ('model_a', 1150.0, 15)")
        conn.execute("INSERT INTO elo_ratings VALUES ('model_b', 1420.0, 40)")
        conn.commit()

    monkeypatch.setattr(prune_weak_models, "ELO_DB", valid_db)
    ratings = prune_weak_models.load_elo_ratings()
    assert ratings == {
        "model_a": {"elo": 1150.0, "games": 35},
        "model_b": {"elo": 1420.0, "games": 40},
    }
