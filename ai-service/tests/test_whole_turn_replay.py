"""Cross-check the hosted turn boundary even when the last stack disappears."""

import json
from pathlib import Path

import pytest

from app.game_engine import GameEngine
from app.models import BoardType, GamePhase, GameStatus, Move
from app.training.initial_state import create_initial_state

SOURCE = (
    Path(__file__).resolve().parents[2]
    / "tests/fixtures/py-differential/whole-turn.json"
)


@pytest.mark.parametrize(
    "game", json.loads(SOURCE.read_text()), ids=lambda g: str(g["seed"])
)
@pytest.mark.parametrize("trace", [False, True])
def test_whole_turn(game: dict, trace: bool) -> None:
    state = create_initial_state(
        board_type=BoardType(game["board"]), num_players=game["players"]
    )
    for index, row in enumerate(game["moves"], 1):
        assert state.game_status == GameStatus.ACTIVE, index
        assert state.current_player == row["player"]
        assert state.current_phase.value == row["phase"]
        assert index == row["moveNumber"]
        move = Move.model_validate(
            {
                **row,
                "id": str(index),
                "timestamp": "2026-01-01T00:00:00Z",
                "thinkTime": 0,
            }
        )
        state = GameEngine.apply_move(
            state, move, trace_mode=trace, recorded_replay=True
        )
        if index == game["cut"]:
            assert state.game_status == GameStatus.ACTIVE, index
            assert state.winner is None
            phase = (
                GamePhase.MOVEMENT
                if row["type"] == "place_ring"
                else GamePhase.LINE_PROCESSING
            )
            assert state.current_phase == phase
    if game["seed"] == 4034:
        # Seat 4 is the last with rings here, and still needs three rounds (R172).
        assert (state.game_status, state.winner) == (GameStatus.ACTIVE, None)
        assert state.current_phase == GamePhase.RING_PLACEMENT
        assert state.current_player == game["winner"]
        return
    assert state.game_status == GameStatus.COMPLETED
    assert state.current_phase == GamePhase.GAME_OVER
    assert state.current_player == state.winner == game["winner"]
