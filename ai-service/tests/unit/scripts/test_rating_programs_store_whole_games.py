"""The rating programs count a game that can't be stored, and leave no part of it in the database."""

from __future__ import annotations

import sqlite3

import pytest

from app.db.game_replay import GameReplayDB
from app.db.move_data_validator import MIN_MOVES_REQUIRED
from app.db.unified_recording import RecordingConfig
from app.game_engine import GameEngine
from app.models import BoardType, GameStatus
from app.training.initial_state import create_initial_state
from scripts import (
    run_distributed_tournament as tournament,
    two_stage_gauntlet as two_stage,
)

ERRORS = [sqlite3.OperationalError("disk I/O error"), RuntimeError("closed"), TypeError("not JSON")]
STEPS = ["__init__", "_store_initial_state_conn", "_store_move_conn", "_store_history_entry_conn", "_finalize_game_conn"]


@pytest.fixture
def database(monkeypatch, tmp_path):
    path = tmp_path / "games.db"
    GameReplayDB(str(path)).close()
    monkeypatch.setattr(RecordingConfig, "get_db_path", lambda _self: str(path))
    monkeypatch.setattr("app.db.unified_recording.is_recording_enabled", lambda: True)
    return path


def _fail(monkeypatch, step, error):
    """Let one step fail. Of the moves only the third does: the later ones could be stored again."""
    work = getattr(GameReplayDB, step)

    def attempt(self, *args, **details):
        if details.get("move_number", 2) == 2:
            raise error
        return work(self, *args, **details)

    monkeypatch.setattr(GameReplayDB, step, attempt)


def _stored(path):
    with sqlite3.connect(path) as connection:
        games = connection.execute("SELECT game_id, total_moves FROM games").fetchall()
        return games, connection.execute("SELECT COUNT(*) FROM game_moves").fetchone()[0]


def _tournament_game(**options):
    return tournament.run_single_game(
        "D1", "D1", BoardType.SQUARE8, seed=7, max_moves=MIN_MOVES_REQUIRED, **options)


def test_a_tournament_game_is_stored_under_its_own_name(database):
    result = _tournament_game()
    assert _stored(database) == ([(result.game_id, MIN_MOVES_REQUIRED)], MIN_MOVES_REQUIRED)


@pytest.mark.parametrize("error", ERRORS, ids=lambda error: type(error).__name__)
@pytest.mark.parametrize("step", STEPS)
def test_a_tournament_game_that_cannot_be_stored_has_the_same_result(monkeypatch, database, caplog, step, error):
    expected = _tournament_game(record_replay_db=False)
    _fail(monkeypatch, step, error)

    result = _tournament_game(fail_fast=True)  # An error in storing isn't one of the game

    assert (result.winner, result.game_length) == (expected.winner, MIN_MOVES_REQUIRED)
    assert _stored(database) == ([], 0)
    assert sum("The result counts, but the game isn't stored" in m for m in caplog.messages) == 1


def test_a_tournament_game_without_a_quality_score_counts_and_is_stored(monkeypatch, database, caplog):
    def fail(_game):
        raise ZeroDivisionError("made up")

    monkeypatch.setattr("app.quality.compute_game_quality", fail)
    result = _tournament_game(fail_fast=True)
    assert result.game_length == MIN_MOVES_REQUIRED
    assert _stored(database) == ([(result.game_id, MIN_MOVES_REQUIRED)], MIN_MOVES_REQUIRED)
    assert "without its quality score: ZeroDivisionError: made up" in caplog.text


def _record_two_stage_game(database):
    state = start = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    moves = []
    for _ in range(MIN_MOVES_REQUIRED):
        before, legal = state, GameEngine.get_valid_moves(state, state.current_player)
        move = legal[0] if legal else GameEngine.synthesize_bookkeeping_move(
            GameEngine.get_phase_requirement(state, state.current_player), state)
        state = GameEngine.apply_move(state, move)
        moves.append((move, before, state))
    two_stage._record_game(str(database), start, state, moves, "my_network", "nn", "random", 1, 1)


def test_a_two_stage_game_is_stored_whole(database):
    _record_two_stage_game(database)
    [(_, total)], moves = _stored(database)
    assert total == moves == MIN_MOVES_REQUIRED


@pytest.mark.parametrize("error", ERRORS, ids=lambda error: type(error).__name__)
@pytest.mark.parametrize("step", STEPS)
def test_a_two_stage_game_that_cannot_be_stored_leaves_nothing(monkeypatch, database, step, error):
    _fail(monkeypatch, step, error)
    with pytest.raises(type(error), match=str(error)):
        _record_two_stage_game(database)
    assert _stored(database) == ([], 0)


@pytest.mark.parametrize("error", ERRORS, ids=lambda error: type(error).__name__)
def test_a_two_stage_result_counts_without_being_stored(monkeypatch, database, capsys, error):
    won = create_initial_state(board_type=BoardType.SQUARE8, num_players=2).model_copy(
        update={"game_status": GameStatus.COMPLETED, "winner": 1})
    monkeypatch.setattr("app.training.generate_data.create_initial_state", lambda **_: won)
    monkeypatch.setattr("app.main._create_ai_instance", lambda *_: None)
    _fail(monkeypatch, "__init__", error)

    assert two_stage.play_game("my_network.pth", "nn", "random", BoardType.SQUARE8, db_path=str(database)) == 1
    assert f"isn't stored: {type(error).__name__}: {error}" in capsys.readouterr().out
