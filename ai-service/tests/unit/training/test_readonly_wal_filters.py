"""Regression tests for open_readonly_sqlite handling in equal_games and replay_filter."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app.db import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType, GameState, Move
from app.training import equal_games, replay_filter
from app.training.initial_state import create_initial_state


def _play_short_game() -> tuple[GameState, GameState, list[Move]]:
    initial = state = create_initial_state(BoardType.SQUARE8, num_players=2)
    moves: list[Move] = []
    for _ in range(6):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        if legal:
            move = legal[0]
        else:
            req = GameEngine.get_phase_requirement(state, state.current_player)
            move = GameEngine.synthesize_bookkeeping_move(req, state)
        moves.append(move)
        state = GameEngine.apply_move(state, move)
    return initial, state, moves


def _make_closed_wal_db(db_path: Path, game_id: str, initial: GameState, final: GameState, moves: list[Move]) -> None:
    with GameReplayDB(str(db_path), journal_mode="WAL") as db:
        db.store_game(
            game_id=game_id,
            initial_state=initial,
            final_state=final,
            moves=moves,
            metadata={"source": "selfplay"},
            store_history_entries=False,
        )
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    for suffix in ("-wal", "-shm"):
        sidecar = db_path.with_name(db_path.name + suffix)
        if sidecar.exists():
            sidecar.unlink()


def test_evaluation_keys_reads_closed_wal_db(tmp_path: Path) -> None:
    initial, final, moves = _play_short_game()
    wal_db = tmp_path / "eval_closed_wal.db"
    _make_closed_wal_db(wal_db, "eval-wal-1", initial, final, moves)

    keys = equal_games.evaluation_keys([wal_db], {"eval-wal-1"}, BoardType.SQUARE8, 2)
    assert len(keys) == 1


def test_stored_game_problem_reads_closed_wal_and_preserves_empty_wal(tmp_path: Path) -> None:
    initial, final, moves = _play_short_game()
    wal_db = tmp_path / "closed_wal.db"
    _make_closed_wal_db(wal_db, "g-wal", initial, final, moves)

    problem = replay_filter.stored_game_problem(wal_db, "g-wal", initial, moves)
    assert problem is None or isinstance(problem, str)

    empty_db = tmp_path / "empty.db"
    empty_wal = tmp_path / "empty.db-wal"
    wal_bytes = b"pending-wal-frames"
    empty_db.write_bytes(b"")
    empty_wal.write_bytes(wal_bytes)
    with pytest.raises(sqlite3.Error):
        replay_filter.stored_game_problem(empty_db, "g-wal", initial, moves)
    assert empty_wal.exists()
    assert empty_wal.read_bytes() == wal_bytes
