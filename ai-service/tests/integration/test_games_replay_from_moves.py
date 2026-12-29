"""A stored Gumbel or mixed game is complete without the position before and after every move.

Each game is played to its end by players that draw lots, without a search or a network.
It is stored as the programs store it, read back, and replayed from its moves alone.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest

from app.ai.random_ai import RandomAI
from app.db.game_replay import GameReplayDB
from app.db.replay_serialization import _deserialize_state
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType, GameStatus
from app.training.mixed_opponent_selfplay import MixedOpponentSelfplayRunner
from app.training.replay_filter import _pieces, stored_game_problem
from app.training.selfplay_config import SelfplayConfig
from scripts import generate_gumbel_selfplay as gumbel
from tests.integration.test_gumbel_game_records import play

pytestmark = pytest.mark.timeout(180)

BOARDS = [(BoardType.SQUARE8, 2), (BoardType.HEX8, 3)]


def _rows(path, table: str, game_id: str) -> list[tuple]:
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute(f"SELECT * FROM {table} WHERE game_id = ? ORDER BY move_number", (game_id,)).fetchall()


def _what(moves) -> list[tuple]:
    return [(move.type, move.player, move.from_pos, move.to, move.placement_count) for move in moves]


def _check(path, game_id: str, end) -> None:
    """The stored game replays from its first position and its moves to the same end."""
    assert end.game_status == GameStatus.COMPLETED
    assert _rows(path, "game_history_entries", game_id) == []

    db = GameReplayDB(str(path))
    start, moves = db.get_initial_state(game_id), db.get_moves(game_id)
    assert not start.move_history
    assert _what(moves) == _what(end.move_history)

    state = start
    for move in moves:
        assert state.game_status == GameStatus.ACTIVE
        state = GameEngine.apply_move(state, move, trace_mode=True)
    assert (state.game_status, state.winner) == (GameStatus.COMPLETED, end.winner)
    assert _pieces(state) == _pieces(end)

    # The check of the training export: every move is legal, and the saved positions agree
    assert stored_game_problem(path, game_id, start, moves) is None

    # If the moves are ever lost, the last saved position still holds them all
    with closing(sqlite3.connect(path)) as conn:
        ((number, text),) = conn.execute(
            "SELECT move_number, state_json FROM game_state_snapshots WHERE game_id = ? "
            "ORDER BY move_number DESC LIMIT 1",
            (game_id,),
        ).fetchall()
    assert number == len(moves) - 1
    assert _what(_deserialize_state(text).move_history) == _what(moves)


@pytest.fixture
def gumbel_game(monkeypatch):
    monkeypatch.setattr(gumbel, "STALEMATE_THRESHOLD", 10_000)
    return play


@pytest.mark.parametrize("board, players", BOARDS)
def test_a_gumbel_game_replays_from_its_moves(board, players, tmp_path, gumbel_game):
    result = gumbel_game(board, players)
    path = tmp_path / "games.db"
    gumbel.save_game_to_db(result, GameReplayDB(str(path)))
    _check(path, result.game_id, result.final_state)


# A game with the search's probabilities is stored in another way than one without
@pytest.mark.parametrize("rules", ["classic", "standard"])
@pytest.mark.parametrize("probabilities", [True, False])
@pytest.mark.parametrize("board, players", BOARDS)
def test_a_mixed_game_replays_from_its_moves(board, players, probabilities, rules, tmp_path, monkeypatch):
    path = tmp_path / "games.db"
    config = SelfplayConfig(
        board_type=board.value, num_players=players, seed=7, record_db=str(path), rules=rules,
        store_history_entries=False,  # What --lean-db sets
    )
    runner = MixedOpponentSelfplayRunner(config, opponent_mix={"random": 1.0})
    monkeypatch.setattr(runner, "_get_pfsp_context", lambda: (None, None))
    monkeypatch.setattr(runner, "_register_game_location", lambda *_: None)
    first, others = (RandomAI(player, AIConfig(difficulty=1, rng_seed=player)) for player in (1, 2))
    chosen = []

    def select_move(state):
        chosen[:] = [first.select_move(state)]
        return chosen[0]

    runner._network_mcts = SimpleNamespace(
        select_move=select_move, get_visit_distribution=lambda: (chosen, [1.0]) if probabilities else ([], []),
    )
    runner._random_ai = others
    runner._engine = GameEngine
    runner._db = GameReplayDB(str(path))

    result = runner.run_game(0)
    assert any(result.move_probs) is probabilities
    assert (result.final_state.rules_options or {}).get("scoring") == ("multiplier" if rules == "standard" else None)
    runner._save_game_to_db(result)
    _check(path, result.game_id, result.final_state)


def test_a_game_that_was_stored_before_keeps_its_positions(tmp_path, gumbel_game):
    earlier = gumbel_game(BoardType.SQUARE8)
    path = tmp_path / "games.db"
    GameReplayDB(str(path)).store_game(
        game_id=earlier.game_id, initial_state=earlier.initial_state, final_state=earlier.final_state,
        moves=earlier.final_state.move_history, metadata={"source": "test"}, store_history_entries=True,
    )
    tables = ("game_history_entries", "game_state_snapshots", "game_moves")
    before = {table: _rows(path, table, earlier.game_id) for table in tables}
    assert len(before["game_history_entries"]) == earlier.num_moves

    later = replace(earlier, game_id="later")
    gumbel.save_game_to_db(later, GameReplayDB(str(path)))

    assert {table: _rows(path, table, earlier.game_id) for table in tables} == before
    assert _rows(path, "game_history_entries", "later") == []
